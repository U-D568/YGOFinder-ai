import math
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from paths import CARD_IMAGE_DIR
from utils.env import get_env_ints


class EmbeddingDataset(Dataset):
    """Illustrations downloaded by scripts/download_images.py, resized to the model input.

    __getitem__ returns (image, index): image is float32 (3, H, W) in [0, 1].

    Most images are already just the illustration. Pendulum artworks are taller: their
    lower part is hidden behind the text box on the real card, so only the visible area
    is used. They are recognized by aspect ratio, because the card type is not reliable
    (some pendulum cards are typed "Spirit Monster", some images are already cropped).

    Sizes come from .env (see .env.example):
        EMBEDDING_INPUT_SIZE  height,width of the model input
        PENDULUM_IMAGE_SIZE   height,width of a full pendulum artwork
        PENDULUM_BOX          y1,x1,y2,x2 of the visible area in that artwork
    """

    @staticmethod
    def load(path, image_dir=CARD_IMAGE_DIR):
        df = pd.read_csv(path)
        return EmbeddingDataset([os.path.join(image_dir, f"{card_id}.jpg") for card_id in df["id"]])

    def __init__(self, img_path):
        self.img_path = list(img_path)
        self.input_size = get_env_ints("EMBEDDING_INPUT_SIZE", 2)

        h, w = get_env_ints("PENDULUM_IMAGE_SIZE", 2)
        y1, x1, y2, x2 = get_env_ints("PENDULUM_BOX", 4)
        if not (0 <= y1 < y2 <= h and 0 <= x1 < x2 <= w):
            raise ValueError("PENDULUM_BOX must lie inside PENDULUM_IMAGE_SIZE")
        self.pendulum_ratio = h / w
        self.pendulum_box = (y1 / h, x1 / w, y2 / h, x2 / w)  # normalized

    def __len__(self):
        return len(self.img_path)

    def __add__(self, other):
        return EmbeddingDataset(self.img_path + other.img_path)

    def __getitem__(self, index):
        return self.get_image(index), index

    def get_image(self, index) -> torch.Tensor:
        with Image.open(self.img_path[index]) as image:
            return self.preprocess(image.convert("RGB"))

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        w, h = image.size
        box = None  # whole image
        if math.isclose(h / w, self.pendulum_ratio, rel_tol=0.05):
            y1, x1, y2, x2 = self.pendulum_box
            box = (x1 * w, y1 * h, x2 * w, y2 * h)

        out_h, out_w = self.input_size
        resized = image.resize((out_w, out_h), Image.BILINEAR, box=box)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()
