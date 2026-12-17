import torch
import torch.nn as nn
import torch.nn.functional as F

from .pixelate import RandomPixelate


class EmbeddingAugmentation(nn.Module):
    """Batched GPU augmentation for the query side of embedding training.

    Input/output: (B, 3, H, W) float in [0, 1]. Each image gets its own random values.
    Pipeline: resize -> crop -> pixelate -> contrast -> brightness -> translation (reflect padding).

    crop_area: smallest share of the image area that stays visible. The crop keeps the aspect
        ratio, lies at a random position and is resized back, so the card looks zoomed in.
        1.0 turns it off.
    size_range, small_share, small_size, antialias_prob: pixelate settings, see RandomPixelate.
    """

    def __init__(
        self,
        size_range=(20, 224),
        crop_area=0.7,
        antialias_prob=0.5,
        small_share=0.0,
        small_size=34,
        input_shape=(224, 224),
        contrast=0.1,
        brightness=0.1,
        translation=0.1,
    ):
        super().__init__()
        if not 0 < crop_area <= 1:
            raise ValueError("crop_area must be in (0, 1]")
        self.input_shape = tuple(input_shape)
        self.crop_area = crop_area
        self.pixelate = RandomPixelate(size_range, antialias_prob, small_share, small_size)
        self.contrast = contrast
        self.brightness = brightness
        self.translation = translation

    def _uniform(self, n, bound, x):
        return torch.empty(n, 1, 1, 1, device=x.device, dtype=x.dtype).uniform_(-bound, bound)

    def _affine(self, x, scale, shift, padding_mode):
        """Sample x through a per-image scale (B,) and shift (B, 2) in grid units ([-1, 1] = full size)."""
        theta = torch.zeros(x.shape[0], 2, 3, device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = scale
        theta[:, 1, 1] = scale
        theta[:, :, 2] = shift
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode=padding_mode, align_corners=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b = x.shape[0]

        if tuple(x.shape[-2:]) != self.input_shape:
            x = F.interpolate(x, size=self.input_shape, mode="bilinear", align_corners=False)

        # crop: side = sqrt(visible area), placed anywhere inside the image
        if self.crop_area < 1:
            side = torch.empty(b, device=x.device, dtype=x.dtype).uniform_(self.crop_area, 1).sqrt()
            shift = (torch.rand(b, 2, device=x.device, dtype=x.dtype) * 2 - 1) * (1 - side)[:, None]
            x = self._affine(x, side, shift, "border")

        x = self.pixelate(x)

        # contrast: (x - mean) * factor + mean, mean per image and channel (keras RandomContrast)
        if self.contrast > 0:
            factor = 1 + self._uniform(b, self.contrast, x)
            mean = x.mean(dim=(-2, -1), keepdim=True)
            x = ((x - mean) * factor + mean).clamp(0, 1)

        # brightness: add delta in [-b, b] of the value range (keras RandomBrightness)
        if self.brightness > 0:
            x = (x + self._uniform(b, self.brightness, x)).clamp(0, 1)

        # translation up to +-10% of height/width, reflect fill (keras RandomTranslation)
        if self.translation > 0:
            # grid coords span [-1, 1], so a shift of t * size is 2 * t
            shift = torch.empty(b, 2, device=x.device, dtype=x.dtype).uniform_(-2 * self.translation, 2 * self.translation)
            x = self._affine(x, torch.ones(b, device=x.device, dtype=x.dtype), shift, "reflection")

        return x.squeeze(0) if squeeze else x
