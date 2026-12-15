"""Export the embedding model to ONNX for the Chrome extension (frontend/).

The exported model takes the raw pixels of an image of any size and does the resizing
itself, so the extension only has to crop the illustration.

    input  "image":     uint8 (height, width, 4), RGBA as in the browser's ImageData
    output "embedding": float32 (1, 256), L2-normalized

Run from ai/:

    python -m scripts.export_onnx
    python -m scripts.export_onnx -w runs/embedding/best.pt -o ../frontend/model/embedding.onnx
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.embedding import EmbeddingModel
from paths import AI_ROOT, RUNS_DIR
from utils.env import get_env_ints


class ImageEmbedding(nn.Module):
    """RGBA pixels -> embedding, with the same resizing as EmbeddingDataset (PIL bilinear)."""

    def __init__(self, model: EmbeddingModel, input_size: tuple[int, int]):
        super().__init__()
        self.model = model
        self.input_size = input_size

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image[:, :, :3].permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False, antialias=True)
        return self.model(x)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-w", "--weights", default=str(RUNS_DIR / "embedding" / "best.pt"))
    p.add_argument("-o", "--output", default=str(AI_ROOT.parent / "frontend" / "model" / "embedding.onnx"))
    return p.parse_args()


def main():
    args = parse_args()
    model = EmbeddingModel(pretrained=False).load(args.weights).eval()
    wrapper = ImageEmbedding(model, get_env_ints("EMBEDDING_INPUT_SIZE", 2)).eval()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(300, 200, 4, dtype=torch.uint8)
    torch.onnx.export(
        wrapper,
        (example,),
        str(output),
        input_names=["image"],
        output_names=["embedding"],
        dynamic_shapes={"image": {0: torch.export.Dim("height", min=8), 1: torch.export.Dim("width", min=8)}},
        opset_version=18,  # antialiased Resize
        external_data=False,  # one file, so the extension can load it directly
    )
    print(f"{args.weights} -> {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
