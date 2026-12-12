import torch
import torch.nn as nn
import torch.nn.functional as F

from .pixelate import RandomPixelate


class EmbeddingAugmentation(nn.Module):
    """Batched GPU augmentation. PyTorch port of data.augmentation.tf.EmbeddingAugmentation.

    Input/output: (B, 3, H, W) float in [0, 1]. Each image gets its own random values.
    Pipeline: resize -> pixelate -> contrast -> brightness -> translation (reflect padding).
    """

    def __init__(
        self,
        min_ratio=0.5,
        max_ratio=1.0,
        input_shape=(224, 224),
        contrast=0.1,
        brightness=0.1,
        translation=0.1,
    ):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.pixelate = RandomPixelate((min_ratio, max_ratio))
        self.contrast = contrast
        self.brightness = brightness
        self.translation = translation

    def _uniform(self, n, bound, x):
        return torch.empty(n, 1, 1, 1, device=x.device, dtype=x.dtype).uniform_(-bound, bound)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b = x.shape[0]

        if tuple(x.shape[-2:]) != self.input_shape:
            x = F.interpolate(x, size=self.input_shape, mode="bilinear", align_corners=False)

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
            theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
            theta[:, 0, 0] = 1
            theta[:, 1, 1] = 1
            # grid coords span [-1, 1], so a shift of t * size is 2 * t
            theta[:, :, 2] = torch.empty(b, 2, device=x.device, dtype=x.dtype).uniform_(
                -2 * self.translation, 2 * self.translation
            )
            grid = F.affine_grid(theta, list(x.shape), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

        return x.squeeze(0) if squeeze else x
