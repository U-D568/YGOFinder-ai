import torch
import torch.nn.functional as F


def cosine_distance(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    return 1 - F.cosine_similarity(x1, x2, dim=-1)


def contrastive_loss(anchor, pred, y, margin=0.5):
    """y=0: positive pair (pull together), y=1: negative pair (push beyond margin)."""
    distances = cosine_distance(anchor, pred)
    margin_distances = torch.clamp(margin - distances, min=0)
    return (1 - y) * distances + y * margin_distances


def square_norm(x1, x2):
    return torch.sum((x1 - x2) ** 2, dim=-1)


def triplet_loss(anchor, positive, negative, margin=0.5):
    distance_positive = square_norm(anchor, positive)
    distance_negative = square_norm(anchor, negative)
    return torch.clamp(distance_positive - distance_negative + margin, min=0)
