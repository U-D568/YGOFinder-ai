import numpy as np
import torch

from utils.transforms.deck import make_square_shape
from utils.transforms.preprocess import detector_preprocessing
from inference.result import DetectionResult
from models.detector import Detector


class Predictor:
    """Deck image -> card boxes + embeddings with the distilled student. No database access."""

    def __init__(self, model_path, device=None, input_size=640):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.input_size = input_size
        self.model = Detector()
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, rgb_image: np.ndarray) -> DetectionResult:
        """rgb_image: (H, W, 3) uint8 RGB."""
        inputs, _, _ = make_square_shape(rgb_image, self.input_size)
        inputs = detector_preprocessing(inputs.copy())[None].to(self.device)
        pred_det, pred_embed = self.model(inputs)
        return self.model.postprocess(pred_det, pred_embed, inputs.shape[2:4], rgb_image[None])[0]
