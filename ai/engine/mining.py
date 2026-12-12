import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


class EmbeddingMatrix:
    """Embeddings of every card in the dataset, used to pick negatives.

    PyTorch port of structures.tf.EmbeddingMatrix. Negative selection is vectorized
    over the whole batch instead of one anchor at a time.
    """

    def __init__(self, model, dataset, batch_size=64, num_workers=4, device=None):
        self.model = model
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device or next(model.parameters()).device
        self.matrix = None  # (N, D), L2-normalized

    @torch.no_grad()
    def update_matrix(self, autocast_dtype=None):
        was_training = self.model.training
        self.model.eval()
        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        matrix = []
        for images, _ in loader:
            images = images.to(self.device, non_blocking=True)
            with torch.autocast(
                self.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None
            ):
                embeds = self.model(images)
            matrix.append(embeds.float())
        self.matrix = F.normalize(torch.cat(matrix, dim=0), dim=-1)
        self.model.train(was_training)

    @torch.no_grad()
    def get_hard_negatives(self, anchors: torch.Tensor, anchor_indices: torch.Tensor) -> torch.Tensor:
        """For each anchor, the index of the closest *other* card (cosine distance)."""
        assert self.matrix is not None, "call update_matrix() first"
        anchors = F.normalize(anchors.float().to(self.matrix.device), dim=-1)
        anchor_indices = anchor_indices.to(self.matrix.device)
        distances = 1 - anchors @ self.matrix.T  # (B, N)
        distances[torch.arange(len(anchors), device=distances.device), anchor_indices] = float("inf")
        return distances.argmin(dim=1).cpu()

    def get_random_negatives(self, anchor_indices: torch.Tensor) -> torch.Tensor:
        """A uniformly random index different from each anchor's own."""
        anchor_indices = anchor_indices.cpu()
        n = len(self.dataset)
        targets = torch.randint(0, n - 1, anchor_indices.shape)
        return targets + (targets >= anchor_indices).long()  # skip the anchor itself
