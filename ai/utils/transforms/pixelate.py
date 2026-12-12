from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RandomPixelate(nn.Module):
    """Downscale by a random ratio, then upscale back: simulates low-resolution cards.

    factor=(0.1, 0.4) shrinks each image to 10%~40% of its size before restoring it.
    The ratio is drawn per image (the TF version drew one ratio per batch).
    """

    def __init__(self, factor: Tuple[float, float]):
        super().__init__()
        self.minval = min(factor)
        self.maxval = max(factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() in (3, 4), "tensor's dim have to 3 or 4"
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)

        h, w = x.shape[-2:]
        ratios = torch.empty(x.shape[0]).uniform_(self.minval, self.maxval).tolist()
        out = []
        for img, ratio in zip(x, ratios):
            small = (max(1, round(h * ratio)), max(1, round(w * ratio)))
            img = F.interpolate(img[None], size=small, mode="bilinear", align_corners=False)
            img = F.interpolate(img, size=(h, w), mode="bilinear", align_corners=False)
            out.append(img)
        out = torch.cat(out, dim=0)
        return out.squeeze(0) if squeeze else out
