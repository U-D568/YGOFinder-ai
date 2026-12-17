import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RandomPixelate(nn.Module):
    """Downscale to a random size, then upscale back: simulates cards shown small on screen.

    size_range=(20, 224) shrinks the longer side to 20~224 px (224 = the input size = unchanged).
    Sizes are drawn on a log scale, so small sizes come up as often as large ones in ratio terms
    (20->40 px is as likely as 112->224 px). The draw is stratified over the batch: every batch
    covers the whole range, including the smallest sizes.

    small_share, small_size: share of every batch drawn only from min_size ~ small_size px, to
    train more on small cards. small_share=0.3 with 16 images: 5 small ones + 11 from the whole range.

    antialias_prob: share of images shrunk with antialiasing (smooth, like a browser) instead of
    plain bilinear sampling (blocky, like a cheap resize).
    """

    def __init__(
        self,
        size_range: Tuple[int, int],
        antialias_prob: float = 0.5,
        small_share: float = 0.0,
        small_size: int = 34,
    ):
        super().__init__()
        self.min_size = min(size_range)
        self.max_size = max(size_range)
        if self.min_size < 1:
            raise ValueError("size_range must be at least 1 px")
        if not 0 <= small_share <= 1:
            raise ValueError("small_share must be in [0, 1]")
        self.antialias_prob = antialias_prob
        self.small_share = small_share
        self.small_size = min(max(small_size, self.min_size), self.max_size)

    @staticmethod
    def _log_stratified(n, low, high):
        """n values from n equal slices of [low, high] on a log scale."""
        u = (torch.arange(n) + torch.rand(n)) / n
        return torch.exp(math.log(low) + u * (math.log(high) - math.log(low)))

    def sample_sizes(self, n: int) -> torch.Tensor:
        """n sizes in px in random order: the small share first, the rest over the whole range."""
        n_small = round(n * self.small_share)
        sizes = torch.cat(
            [
                self._log_stratified(n_small, self.min_size, self.small_size),
                self._log_stratified(n - n_small, self.min_size, self.max_size),
            ]
        )
        return sizes[torch.randperm(n)].round()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() in (3, 4), "tensor's dim have to 3 or 4"
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)

        h, w = x.shape[-2:]
        sizes = self.sample_sizes(x.shape[0]).tolist()
        antialias = (torch.rand(x.shape[0]) < self.antialias_prob).tolist()
        out = []
        for img, size, smooth in zip(x, sizes, antialias):
            ratio = size / max(h, w)
            if ratio >= 1:  # original size
                out.append(img[None])
                continue
            small = (max(1, round(h * ratio)), max(1, round(w * ratio)))
            img = F.interpolate(img[None], size=small, mode="bilinear", align_corners=False, antialias=smooth)
            img = F.interpolate(img, size=(h, w), mode="bilinear", align_corners=False)
            out.append(img)
        out = torch.cat(out, dim=0).clamp(0, 1)
        return out.squeeze(0) if squeeze else out
