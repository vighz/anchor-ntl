"""Shared two-channel input, single-channel reconstruction helpers."""

import torch

import models_CMViT_final
from util.misc import load_checkpoint


def prepare_model(model_source=models_CMViT_final, chkpt_dir=None, arch='CMViT_NTL', device='cpu'):
    model = getattr(model_source, arch)()
    if chkpt_dir is not None:
        model.load_state_dict(load_checkpoint(chkpt_dir)['model'], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def reconstruct_image(img, model, mask_ratio, seed=33, pixel_coord=None):
    """Reconstruct normalized (H, W, 2) input; return loss and CPU images.

    The four images are original primary NTL, masked primary NTL, prediction,
    and primary NTL with only its missing pixels filled. Each is (H, W, 1).
    Missing primary observations must be NaN; the auxiliary channel must be finite.
    """
    image = torch.as_tensor(img, dtype=torch.float32)
    if image.ndim != 3 or image.shape[-1] != 2:
        raise ValueError('Expected an image shaped (H, W, 2): primary NTL and auxiliary NTL.')
    if torch.isinf(image[..., 0]).any() or not torch.isfinite(image[..., 1]).all():
        raise ValueError('Primary NTL may contain NaNs but not infinities; auxiliary NTL must be finite.')
    device = next(model.parameters()).device
    x = image.permute(2, 0, 1).unsqueeze(0).to(device)
    was_training = model.training
    model.eval()
    try:
        loss, predictions, mask = model(x, mask_ratio=mask_ratio, seed=seed, pixel_coord=pixel_coord)
        reconstructed = model.unpatchify(predictions)
    finally:
        model.train(was_training)
    if reconstructed.shape != (1, 1, image.shape[0], image.shape[1]):
        raise ValueError('Expected the model to reconstruct one primary NTL channel.')

    p = model.patch_embed.patch_size[0]
    h, w = image.shape[:2]
    patch_mask = mask.reshape(h // p, w // p)
    patch_mask = patch_mask.repeat_interleave(p, 0).repeat_interleave(p, 1).bool().cpu().unsqueeze(-1)
    original = image[..., :1].detach().cpu()
    prediction = reconstructed[0].permute(1, 2, 0).detach().cpu()
    masked = torch.where(patch_mask, float('nan'), original)
    filled = torch.where(torch.isnan(original), prediction, original)
    return loss.item(), (original, masked, prediction, filled)


def run_one_image(img, model, mask_ratio, seed=33, pixel_coord=None):
    """Return four (H, W, 1) images from a two-channel (H, W, 2) input."""
    _, images = reconstruct_image(img, model, mask_ratio, seed=seed, pixel_coord=pixel_coord)
    return images
