"""The embedding model and its preprocessing, for inference only.

Must give the same result as ai/models/embedding.py and ai/utils/datasets/embedding.py,
which are used for training.
"""

import math

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

INPUT_SIZE = (224, 224)  # width, height
# Pendulum artworks are taller: only the upper part is visible on the real card
PENDULUM_RATIO = 908 / 712  # height / width
PENDULUM_VISIBLE = 528 / 908  # visible part of the height


class EmbeddingModel(nn.Module):
    """EfficientNetV2-B0 and a 256-d head, L2-normalized output. Input: (B, 3, H, W) in [0, 1]."""

    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("tf_efficientnetv2_b0", pretrained=False, num_classes=0)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.num_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
        )
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        x = (x - self.mean) / self.std
        return F.normalize(self.head(self.backbone(x)).float(), p=2, dim=-1)


class Embedder:
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = EmbeddingModel()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def embed(self, images: list[Image.Image]) -> np.ndarray:
        """One 256-d vector per image."""
        batch = torch.stack([preprocess(image) for image in images])
        return self.model(batch.to(self.device)).cpu().numpy()


def preprocess(image: Image.Image) -> torch.Tensor:
    width, height = image.size
    box = None  # whole image
    if math.isclose(height / width, PENDULUM_RATIO, rel_tol=0.05):
        box = (0, 0, width, height * PENDULUM_VISIBLE)
    resized = image.resize(INPUT_SIZE, Image.BILINEAR, box=box)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)
