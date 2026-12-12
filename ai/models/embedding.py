import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingModel(nn.Module):
    """EfficientNetV2-B0 backbone + MLP head, L2-normalized output.

    PyTorch port of models.tf.EmbeddingModel.
    Input: float tensor (B, 3, H, W) in [0, 1]. ImageNet normalization is done here,
    so callers feed the same [0, 1] images the TF pipeline produced.
    """

    def __init__(
        self,
        embedding_size: int = 256,
        backbone: str = "tf_efficientnetv2_b0",
        pretrained: bool = True,
    ):
        super().__init__()
        self.embedding_size = embedding_size
        # num_classes=0: pooled 1280-d features instead of the 1000 ImageNet logits
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.num_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embedding_size),
        )

        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        out = self.head(self.backbone(x))
        return F.normalize(out.float(), p=2, dim=-1)

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path, map_location="cpu"):
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
        if "model" in state_dict:  # full training checkpoint (last.pt)
            state_dict = state_dict["model"]
        self.load_state_dict(state_dict)
        return self
