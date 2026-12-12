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


def info_nce_loss(query, gallery, query_ids, gallery_ids, temperature=0.07):
    """Cross entropy of picking the right card out of the gallery, one value per query.

    query (B, D) and gallery (M, D) with M >= B; gallery[i] is the positive of query[i] and
    every other row is a negative. Rows showing the same card as the query (same id) but not
    at its position are ignored, so a card is never pushed away from itself.
    """
    logits = F.normalize(query, dim=-1) @ F.normalize(gallery, dim=-1).T / temperature  # (B, M)
    targets = torch.arange(len(query), device=query.device)
    same_card = query_ids[:, None] == gallery_ids[None, :]
    same_card[targets, targets] = False  # keep the positive itself
    logits = logits.masked_fill(same_card, float("-inf"))
    return F.cross_entropy(logits, targets, reduction="none")
