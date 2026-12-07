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
    # 1) project to Q,K,V and reshape
    qkv = self.qkv(x) \
        .reshape(B, N, 3, self.num_heads, C // self.num_heads) \
        .permute(2, 0, 3, 1, 4)   # (3, B, heads, N, head_dim)
    q, k, v = qkv[0], qkv[1], qkv[2]

    # 2) flash‐attention (identical math, fused kernel)
    attn_out = F.scaled_dot_product_attention(
        q, k, v,
        dropout_p=self.attn_drop.p,
        is_causal=False
    )  # → (B, heads, N, head_dim)

    # 3) back to (B, N, C)
    attn_out = attn_out.transpose(1, 2).reshape(B, N, C)

    # 4) final proj + dropout (same as original)
    x = self.proj(attn_out)
    x = self.proj_drop(x)
    return x

# Monkey‐patch timm’s Attention class
TimmAttention.forward = flash_attention_forward
# ──────────────────────────────────────────────────────────────────────────────


class MaskedAutoencoderViT(nn.Module):
    def __init__(self, img_size=224, patch_size=2, in_chans=1,
                 embed_dim=8, depth=8, num_heads=2,
                 decoder_embed_dim=32, decoder_depth=4, decoder_num_heads=2,
                 mlp_ratio=2., norm_layer=nn.LayerNorm, norm_pix_loss=False):
        super().__init__()

        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.in_chans = in_chans
        self.patch_size = patch_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)  # fixed sin-cos embedding

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)  # fixed sin-cos embedding

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True) # decoder to patch
        # --------------------------------------------------------------------------

        self.norm_pix_loss = norm_pix_loss

        self.initialize_weights()

    def initialize_weights(self):
        # initialization
        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_embed.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], self.in_chans, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * self.in_chans))
        return x

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 * in_chans)
        imgs: (N, in_chans, H, W)
        """
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]
        
        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.in_chans))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], self.in_chans, h * p, h * p))
        return imgs

    def simulated_cloud_masking(self, x, imgs, mask_ratio, seed=33, pixel_coord = None):
        N, L, D = x.shape
        _, _, H, W = imgs.shape
        
        p = self.patch_size
        nh, nw = H // p, W // p
        assert nh * nw == L, "Patch count mismatch"

        # 1) NaN‐based mask
        patches = imgs.unfold(2, p, p).unfold(3, p, p)                # [N, C, nh, nw, p, p]
        patches = patches.contiguous().view(N, imgs.shape[1], nh, nw, p*p)
        nan_mask = torch.isnan(patches).any(dim=(1,4))                # [N, nh, nw]

        # flatten
        nan_flat = nan_mask.view(N, L)                               # [N, L]

        # count how many NaNs per sample
        nan_count = nan_flat.sum(dim=1)                              # [N]

        # 2) build smooth “cloud” scores (using reflect padding so edges are treated the same)
        # noise = torch.rand(N, 1, nh, nw, device=x.device)            # per‐patch noise
        # …
        # create a local RNG if seed is given
        if seed is not None:
            gen = torch.Generator(device=x.device).manual_seed(seed)
            noise = torch.rand(N, 1, nh, nw, generator=gen, device=x.device)
        else:
            noise = torch.rand(N, 1, nh, nw, device=x.device)
            
        k = 11                                                       # blob size
        avg_kernel = torch.ones(1, 1, k, k, device=x.device) / (k*k)

        pad = k // 2
        # reflect‐pad so border patches see a full neighborhood
        noise_padded = F.pad(noise, (pad, pad, pad, pad), mode='reflect')  
        smooth = F.conv2d(noise_padded, avg_kernel)                  # [N,1,nh,nw]

        flat   = smooth.view(N, L)                                   # [N, L]

        # 3) figure out how many _additional_ patches to mask for each sample
        target_mask = int(mask_ratio * L)
        add_count = (target_mask - nan_count).clamp(min=0)           # [N]

        # if no additional needed, we'll just skip picking any
        max_add = int(add_count.max().item())
        cloud_flat = torch.zeros_like(flat, dtype=torch.bool)        # [N, L]

        safe_scores = flat.clone()
        safe_scores[nan_flat] = -float('inf')

        # pick top‐max_add candidates per sample
        topk = torch.topk(safe_scores, max_add, dim=1)
        idx   = topk.indices                                    # [N, max_add]

        # build a mask of “use this index” for the first add_count[i] entries
        arange = torch.arange(max_add, device=x.device).unsqueeze(0).expand(N, max_add)
        to_take = arange < add_count.unsqueeze(1)               # [N, max_add]

        # scatter those into cloud_flat
        row_idx = torch.arange(N, device=x.device).unsqueeze(1).expand(N, max_add)
        abs_idx = row_idx[to_take]*L + idx[to_take]             # flatten index
        cloud_flat.view(-1)[abs_idx] = True

        # ====== PATCH UNMASKING AROUND pixel_coord (if provided) ======
        if pixel_coord is not None:
            r_pix, c_pix = pixel_coord
            patch_r = r_pix // p
            patch_c = c_pix // p
            neighbors = [(patch_r + dr, patch_c + dc) 
                         for dr in [-1, 0, 1] 
                         for dc in [-1, 0, 1] 
                         if 0 <= patch_r + dr < nh and 0 <= patch_c + dc < nw]
            
            for i in range(N):
                for pr, pc in neighbors:
                    patch_idx = pr * nw + pc
                    if nan_flat[i, patch_idx] == 0 and cloud_flat[i, patch_idx] == 1:
                        cloud_flat[i, patch_idx] = 0  # Unmask this patch

        # 4) combine & reshape
        final_mask = (nan_flat | cloud_flat).float()                # [N, L]
        mask = final_mask                                          # [N, L]

        # —— now your existing loop to build ids_restore and x_visible ——  
        ids_restore = []
        x_visible  = []
        for i in range(N):
            ids_all    = torch.arange(L, device=x.device)
            keep_i     = ids_all[mask[i]==0]
            mask_i     = ids_all[mask[i]==1]
            shuffle    = torch.cat([keep_i, mask_i], dim=0)
            ids_restore.append(torch.argsort(shuffle))
            x_visible .append(x[i, keep_i])

        # pad to same length
        max_keep = max(v.shape[0] for v in x_visible)
        for j,v in enumerate(x_visible):
            if v.shape[0] < max_keep:
                pad = torch.zeros(max_keep-v.shape[0], D, device=x.device)
                x_visible[j] = torch.cat([v, pad], dim=0)

        x_visible   = torch.stack(x_visible, dim=0)   # [N, max_keep, D]
        ids_restore = torch.stack(ids_restore, dim=0) # [N, L]
        return x_visible, mask, ids_restore
    
    
    def forward_encoder(self, x, mask_ratio, seed, pixel_coord = None):
        # Keep a copy of original for masking
        imgs = x.clone()

        # Replace NaNs with -1 for safe processing
        x = torch.nan_to_num(x, nan=-1.0)

        # Patch embedding
        x = self.patch_embed(x)          # → [N, L, D]
        x = x + self.pos_embed[:, 1:, :] # add positional embeddings

        # Build mask based on original imgs (still has NaNs)
        x, mask, ids_restore = self.simulated_cloud_masking(x, imgs, mask_ratio, seed, pixel_coord)

        # Add class token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Transformer blocks with activation checkpointing
        # Split the block list into 4 segments for checkpointing
        x = checkpoint_sequential(self.blocks, 4, x)

        # Final normalization
        x = self.norm(x)
        return x, mask, ids_restore
    

    def forward_decoder(self, x, ids_restore):
        # Embed decoder input
        x = self.decoder_embed(x)

        # Prepare mask tokens and restore order
        mask_tokens = self.mask_token.repeat(
            x.shape[0],
            ids_restore.shape[1] + 1 - x.shape[1],
            1
        )
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(
            x_,
            dim=1,
            index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2])
        )
        x = torch.cat([x[:, :1, :], x_], dim=1)

        # Add positional embeddings
        x = x + self.decoder_pos_embed

        # Decoder blocks with activation checkpointing
        # Split the decoder block list into 2 segments
        x = checkpoint_sequential(self.decoder_blocks, 2, x)

        # Final norm and prediction
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        x = x[:, 1:, :]
        return x
    

    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, C, H, W]    (may contain NaNs)
        pred: [N, L, p*p*C]   (network output)
        mask: [N, L]          binary patch‐mask (1=masked, 0=visible)
        """
        
        weight = 0.9

        # 1) patchify / optionally normalize
        target = self.patchify(imgs)           # [N, L, p*p*C]
        if self.norm_pix_loss:
            mean = torch.nanmean(target, dim=-1, keepdim=True)
            var  = torch.nanvar (target, dim=-1, keepdim=True)
            target = (target - mean) / torch.sqrt(var + 1e-6)

        # 2) unpatchify back to image space
        pred_img   = self.unpatchify(pred)     # [N, C, H, W]
        target_img = self.unpatchify(target)   # [N, C, H, W]

        # 3) boolean mask of originally valid (non-NaN) pixels
        valid_mask = ~torch.isnan(imgs)        # [N, C, H, W]

        # valid_mask: [N, C, H, W]  (True = non-NaN, False = NaN)

        # 4) build a pixel-level mask for “randomly masked” patches
        N, C, H, W = imgs.shape
        p = self.patch_size                    # patch height/width
        ph = H // p
        pw = W // p
        # reshape patch‐mask to [N, ph, pw]
        patch_mask = mask.reshape(N, ph, pw).to(torch.bool)
        mask_img = patch_mask.unsqueeze(1)                        # [N, 1, ph, pw]
        mask_img = mask_img.repeat_interleave(p, dim=2)           # [N, 1, ph*p, pw]
        mask_img = mask_img.repeat_interleave(p, dim=3)           # [N, 1, ph*p, pw*p] == [N,1,H,W]

        # 2) broadcast to all channels
        mask_img = mask_img.expand(-1, C, -1, -1)                 # [N, C, H, W]
        # patch_mask: [N, ph, pw]  (torch.bool)

        # 5) split valid pixels into “unmasked” vs “masked”
        unmasked_pixels = valid_mask & (~mask_img)
        masked_pixels   = valid_mask &   mask_img

        # 6) gather preds & targets for each group
        pred_unmasked = pred_img  [unmasked_pixels]
        tgt_unmasked  = target_img[unmasked_pixels]
        pred_masked   = pred_img  [masked_pixels]
        tgt_masked    = target_img[masked_pixels]

        # 7) sigmoid‐weighted MSE for each (guard against empty sets),
        #    normalized by sum of weights and by pixel count
        B    = torch.sigmoid(target_img)                 # [N, C, H, W]
        B_un = B[unmasked_pixels]                        # weights for unmasked pixels
        B_ma = B[masked_pixels]                          # weights for masked pixels

        err_un = pred_unmasked - tgt_unmasked
        err_ma = pred_masked   - tgt_masked

        num_un = B_un.numel()
        num_ma = B_ma.numel()

        if num_un > 0:
            loss_unmasked = (B_un * err_un**2).sum() / B_un.sum() 
        else:
            loss_unmasked = 0.0

        if num_ma > 0:
            loss_masked = (B_ma * err_ma**2).sum() / B_ma.sum()  
        else:
            loss_masked = 0.0

        # 8) weighted sum
        loss =  (1 - weight) * loss_unmasked + weight * loss_masked

        return loss


    def forward(self, imgs, mask_ratio, seed = 33, pixel_coord = None):
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio, seed, pixel_coord)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask
    

def mae_vit_orry_huang(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=2, embed_dim=8, depth=8, num_heads=2,
        decoder_embed_dim=32, decoder_depth=4, decoder_num_heads=2,
        mlp_ratio=2., norm_layer=partial(nn.LayerNorm, eps=1e-6), in_chans=1, **kwargs)
    return model

def mae_vit_shallow(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=2, embed_dim=4, depth=4, num_heads=2,
        decoder_embed_dim=16, decoder_depth=2, decoder_num_heads=2,
        mlp_ratio=1., norm_layer=partial(nn.LayerNorm, eps=1e-6), in_chans=1, **kwargs)
    return model

def mae_vit_deep(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=2, embed_dim=16, depth=16, num_heads=4,
        decoder_embed_dim=64, decoder_depth=8, decoder_num_heads=4,
        mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=1e-6), in_chans=1, **kwargs)
    return model

mae_vit_NTL = mae_vit_orry_huang
mae_vit_NTL_shallow = mae_vit_shallow
mae_vit_NTL_deep = mae_vit_deep