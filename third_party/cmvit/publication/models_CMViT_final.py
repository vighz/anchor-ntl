import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed, Block
from functools import partial
from util.pos_embed import get_2d_sincos_pos_embed
import matplotlib.pyplot as plt
import torchvision
from matplotlib import cm
import numpy as np
from torch.utils.checkpoint import checkpoint_sequential
import torch.nn.functional as F
import math

# ──────────────────────────────────────────────────────────────────────────────
# 1) IMPORT & PATCH: flash‐attention into timm’s Attention
# ──────────────────────────────────────────────────────────────────────────────
from timm.models.vision_transformer import Attention as TimmAttention

def flash_attention_forward(self, x):
    B, N, C = x.shape
    qkv = self.qkv(x) \
        .reshape(B, N, 3, self.num_heads, C // self.num_heads) \
        .permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    attn_out = F.scaled_dot_product_attention(
        q, k, v,
        dropout_p=self.attn_drop.p,
        is_causal=False
    )

    attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
    x = self.proj(attn_out)
    x = self.proj_drop(x)
    return x

TimmAttention.forward = flash_attention_forward
# ──────────────────────────────────────────────────────────────────────────────


class MaskedAutoencoderViT(nn.Module):
    """
    Approach 1:
      • x1: masked stream goes through encoder (standard MAE).
      • x2: auxiliary full stream, embedded directly at decoder dim (no encoder).
      • Decoder order:
          1) rebuild x1 patch tokens (no CLS),
          2) element-wise add x2 tokens,
          3) element-wise add decoder positional embeddings (patch tokens only),
          4) prepend CLS (x2 never touches CLS).
    """
    def __init__(self, img_size=224, patch_size=2, in_chans=2,
                 embed_dim=8, depth=8, num_heads=2,
                 decoder_embed_dim=32, decoder_depth=4, decoder_num_heads=2,
                 mlp_ratio=2., norm_layer=nn.LayerNorm, norm_pix_loss=False,
                 x2_channel_index=1):
        super().__init__()

        self.pred_chans = 1
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.norm_pix_loss = norm_pix_loss
        self.x2_channel_index = x2_channel_index

        # ── Encoder (x1 path)
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim),
                                      requires_grad=False)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for _ in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

        # ── x2 auxiliary path (direct to decoder dim)
        self.patch_embed_x2_dec = PatchEmbed(img_size, patch_size, in_chans=1, embed_dim=decoder_embed_dim)
        self.x2_ln = norm_layer(decoder_embed_dim)

        # ── Decoder
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False
        )
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * self.pred_chans, bias=True)

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1],
            int(self.patch_embed.num_patches**.5),
            cls_token=True
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1],
            int(self.patch_embed.num_patches**.5),
            cls_token=True
        )
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        w2 = self.patch_embed_x2_dec.proj.weight.data
        torch.nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))

        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs_1ch):
        # imgs_1ch: [N, 1, H, W]
        p = self.patch_embed.patch_size[0]
        assert imgs_1ch.shape[2] == imgs_1ch.shape[3] and imgs_1ch.shape[2] % p == 0
        h = w = imgs_1ch.shape[2] // p
        x = imgs_1ch.reshape(imgs_1ch.shape[0], 1, h, p, w, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(imgs_1ch.shape[0], h * w, p * p * 1)
        return x
    
    def unpatchify(self, x):
        # x: [N, L, p*p*1]
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(x.shape[0], h, w, p, p, 1)
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(x.shape[0], 1, h * p, h * p)
        return imgs

    def simulated_cloud_masking(self, x, imgs, mask_ratio, seed=33, pixel_coord=None):
        N, L, D = x.shape
        _, _, H, W = imgs.shape

        p = self.patch_size
        nh, nw = H // p, W // p
        assert nh * nw == L, "Patch count mismatch"

        imgs_primary = imgs[:, :1, :, :]
        patches = imgs_primary.unfold(2, p, p).unfold(3, p, p)
        patches = patches.contiguous().view(N, 1, nh, nw, p*p)
        nan_mask = torch.isnan(patches).any(dim=(1, 4))
        nan_flat = nan_mask.view(N, L)
        nan_count = nan_flat.sum(dim=1)

        if seed is not None:
            gen = torch.Generator(device=x.device).manual_seed(seed)
            noise = torch.rand(N, 1, nh, nw, generator=gen, device=x.device)
        else:
            noise = torch.rand(N, 1, nh, nw, device=x.device)

        k = 11
        avg_kernel = torch.ones(1, 1, k, k, device=x.device) / (k * k)
        pad = k // 2
        noise_padded = F.pad(noise, (pad, pad, pad, pad), mode='reflect')
        smooth = F.conv2d(noise_padded, avg_kernel)
        flat = smooth.view(N, L)

        target_mask = int(mask_ratio * L)
        add_count = (target_mask - nan_count).clamp(min=0)
        max_add = int(add_count.max().item())
        cloud_flat = torch.zeros_like(flat, dtype=torch.bool)

        safe_scores = flat.clone()
        safe_scores[nan_flat] = -float('inf')
        topk = torch.topk(safe_scores, max_add, dim=1)
        idx = topk.indices

        arange = torch.arange(max_add, device=x.device).unsqueeze(0).expand(N, max_add)
        to_take = arange < add_count.unsqueeze(1)
        row_idx = torch.arange(N, device=x.device).unsqueeze(1).expand(N, max_add)
        abs_idx = row_idx[to_take] * L + idx[to_take]
        cloud_flat.view(-1)[abs_idx] = True

        # # ====== PATCH UNMASKING AROUND pixel_coord (if provided) ======
        # if pixel_coord is not None:
        #     r_pix, c_pix = pixel_coord
        #     patch_r = r_pix // p
        #     patch_c = c_pix // p
        #     neighbors = [(patch_r + dr, patch_c + dc) 
        #                  for dr in [-1, 0, 1] 
        #                  for dc in [-1, 0, 1] 
        #                  if 0 <= patch_r + dr < nh and 0 <= patch_c + dc < nw]
            
        #     for i in range(N):
        #         for pr, pc in neighbors:
        #             patch_idx = pr * nw + pc
        #             if nan_flat[i, patch_idx] == 0 and cloud_flat[i, patch_idx] == 1:
        #                 cloud_flat[i, patch_idx] = 0  # Unmask this patch

        final_mask = (nan_flat | cloud_flat).float()
        mask = final_mask

        ids_restore = []
        x_visible = []
        for i in range(N):
            ids_all = torch.arange(L, device=x.device)
            keep_i = ids_all[mask[i] == 0]
            mask_i = ids_all[mask[i] == 1]
            shuffle = torch.cat([keep_i, mask_i], dim=0)
            ids_restore.append(torch.argsort(shuffle))
            x_visible.append(x[i, keep_i])

        max_keep = max(v.shape[0] for v in x_visible)
        for j, v in enumerate(x_visible):
            if v.shape[0] < max_keep:
                pad_len = max_keep - v.shape[0]
                pad_tensor = torch.zeros(pad_len, D, device=x.device)
                x_visible[j] = torch.cat([v, pad_tensor], dim=0)

        x_visible = torch.stack(x_visible, dim=0)
        ids_restore = torch.stack(ids_restore, dim=0)
        return x_visible, mask, ids_restore
    
    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, C, H, W]    (may contain NaNs)
        pred: [N, L, p*p*C]
        mask: [N, L]
        """
        weight = 0.9

        # ---- shapes & channel-0 ----
        imgs_ch0 = imgs[:, :1, :, :]                         # [N,1,H,W]
        N, _, H, W = imgs_ch0.shape
        p = self.patch_size
        ph, pw = H // p, W // p

        # ---- build target on ch0 (same as before) ----
        target = F.unfold(imgs_ch0, kernel_size=p, stride=p).transpose(1, 2)  # [N,L,p*p]
        # if self.norm_pix_loss:
        #     mean = torch.nanmean(target, dim=-1, keepdim=True)
        #     var  = torch.nanvar(target, dim=-1, keepdim=True)
        #     target = (target - mean) / torch.sqrt(var + 1e-6)

        # sanitize before folding to kill all-NaN-patch issues
        target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        target_img = F.fold(target.transpose(1, 2), (H, W), kernel_size=p, stride=p)  # [N,1,H,W]

        # ---- predictions, ch0 only ----
        pred_img = self.unpatchify(pred)[:, :1, :, :]        # [N,1,H,W]

        # ---- valid where original ch0 is finite ----
        valid_mask = ~torch.isnan(imgs_ch0)                  # [N,1,H,W]

        # ---- expand patch mask to pixel mask ----
        patch_mask = mask.reshape(N, ph, pw).to(torch.bool)  # [N,ph,pw]
        mask_img = (patch_mask.unsqueeze(1)
                            .repeat_interleave(p, dim=2)
                            .repeat_interleave(p, dim=3))  # [N,1,H,W]

        unmasked_pixels = valid_mask & (~mask_img)
        masked_pixels   = valid_mask &   mask_img

        # Sanitize before sigmoid
        B = torch.sigmoid(torch.nan_to_num(imgs_ch0, nan=0.0, posinf=0.0, neginf=0.0))  # [N,1,H,W]

        # ---- gather pixels (sanitize pred/target too) ----
        pred_img = torch.nan_to_num(pred_img,   nan=0.0, posinf=0.0, neginf=0.0)
        target_img = torch.nan_to_num(target_img, nan=0.0, posinf=0.0, neginf=0.0)

        pred_unmasked = pred_img [unmasked_pixels]
        tgt_unmasked  = target_img[unmasked_pixels]
        w_un          = B        [unmasked_pixels]

        pred_masked   = pred_img [masked_pixels]
        tgt_masked    = target_img[masked_pixels]
        w_ma          = B        [masked_pixels]

        def safe_weighted_mse(pred_v, tgt_v, w_v):
            if pred_v.numel() == 0:
                return torch.zeros((), device=pred_v.device, dtype=pred_v.dtype)
            num   = (w_v * (pred_v - tgt_v) ** 2).sum()
            denom = w_v.sum()
            if (denom <= 0) or (not torch.isfinite(denom)) or (not torch.isfinite(num)):
                return torch.zeros((), device=pred_v.device, dtype=pred_v.dtype)
            return num / denom

        loss_unmasked = safe_weighted_mse(pred_unmasked, tgt_unmasked, w_un)
        loss_masked   = safe_weighted_mse(pred_masked,   tgt_masked,   w_ma)
        return (1 - weight) * loss_unmasked + weight * loss_masked
    

    def forward_encoder(self, x, mask_ratio, seed, pixel_coord=None):
        imgs = x.clone()
        x = torch.nan_to_num(x, nan=-1.0)

        x = self.patch_embed(x)                # [N, L, E]
        x = x + self.pos_embed[:, 1:, :]       # add pos to patch tokens only

        x, mask, ids_restore = self.simulated_cloud_masking(x, imgs, mask_ratio, seed, pixel_coord)

        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = checkpoint_sequential(self.blocks, 4, x)
        x = self.norm(x)

        return x, mask, ids_restore, imgs
    
    def build_x2_tokens_decoder_space(self, imgs):
        """
        imgs: [N, C, H, W]
        returns: x2_dec_tokens [N, L, D_dec], no CLS, no pos
        Assumes x2 has no missing values.
        """
        assert self.in_chans >= self.x2_channel_index + 1, \
            f"x2_channel_index={self.x2_channel_index} out of range for in_chans={self.in_chans}"

        x2 = imgs[:, self.x2_channel_index:self.x2_channel_index+1, :, :]  # [N,1,H,W]
        x2_tokens = self.patch_embed_x2_dec(x2)  # [N, L, D_dec]
        x2_tokens = self.x2_ln(x2_tokens)        # keep for scale alignment before addition
        return x2_tokens


    def forward_decoder(self, x, ids_restore, imgs):
        """
        Steps (Approach 1):
          1) Project encoder tokens to decoder dim.
          2) Create full-length x1 patch sequence (no CLS), in original order, with mask tokens filled in.
          3) Element-wise add x2 tokens (decoder-space) to x1 patch tokens.
          4) Element-wise add decoder positional embeddings (patch tokens only).
          5) Prepare decoder CLS by adding its positional embedding.
          6) Prepend CLS.
          7) Decode and predict; drop CLS for output.
        """
        x_dec = self.decoder_embed(x)  # [N, 1 + N_vis, D_dec]

        need = ids_restore.shape[1] + 1 - x_dec.shape[1]
        mask_tokens = self.mask_token.repeat(x_dec.shape[0], need, 1)

        x1_visible = x_dec[:, 1:, :]
        x1_aug = torch.cat([x1_visible, mask_tokens], dim=1)   # [N, N_vis + need, D_dec]

        x1_full = torch.gather(
            x1_aug,
            dim=1,
            index=ids_restore.unsqueeze(-1).repeat(1, 1, x_dec.shape[2])
        )  # [N, L, D_dec]

        x2_full = self.build_x2_tokens_decoder_space(imgs)     # [N, L, D_dec]

        x_fused = x1_full + x2_full                            # add x2
        x_fused = x_fused + self.decoder_pos_embed[:, 1:, :]   # add pos (patches only)

        cls_dec = x_dec[:, :1, :] + self.decoder_pos_embed[:, :1, :]
        x_dec_in = torch.cat([cls_dec, x_fused], dim=1)

        x_dec_in = checkpoint_sequential(self.decoder_blocks, 2, x_dec_in)
        x_dec_in = self.decoder_norm(x_dec_in)

        x_pred = self.decoder_pred(x_dec_in)
        x_pred = x_pred[:, 1:, :]
        return x_pred

    def forward(self, imgs, mask_ratio, seed=33, pixel_coord=None):
        latent, mask, ids_restore, raw_imgs = self.forward_encoder(imgs, mask_ratio, seed, pixel_coord)
        pred = self.forward_decoder(latent, ids_restore, raw_imgs)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask


def CMViT_orry_huang(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=2, embed_dim=8, depth=8, num_heads=2,
        decoder_embed_dim=32, decoder_depth=4, decoder_num_heads=2,
        mlp_ratio=2., norm_layer=partial(nn.LayerNorm, eps=1e-6),
        in_chans=2, **kwargs
    )
    return model

def CMViT_wide(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=2, embed_dim=8, depth=8, num_heads=2,
        decoder_embed_dim=64, decoder_depth=4, decoder_num_heads=2,
        mlp_ratio=2., norm_layer=partial(nn.LayerNorm, eps=1e-6),
        in_chans=2, **kwargs
    )
    return model

def CMViT_deep(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=2, embed_dim=8, depth=8, num_heads=2,
        decoder_embed_dim=32, decoder_depth=6, decoder_num_heads=2,
        mlp_ratio=2., norm_layer=partial(nn.LayerNorm, eps=1e-6),
        in_chans=2, **kwargs
    )
    return model

def CMViT_wide_deep(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=2, embed_dim=8, depth=8, num_heads=2,
        decoder_embed_dim=64, decoder_depth=4, decoder_num_heads=2,
        mlp_ratio=2., norm_layer=partial(nn.LayerNorm, eps=1e-6),
        in_chans=2, **kwargs
    )
    return model

CMViT_NTL = CMViT_orry_huang
CMViT_NTL_wide = CMViT_wide
CMViT_NTL_deep = CMViT_deep
CMViT_NTL_wide_deep = CMViT_wide_deep