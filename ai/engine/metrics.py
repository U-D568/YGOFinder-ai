import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def topk_accuracy(queries, gallery, targets, ks=(1, 5), chunk_size=1024):
    """Share of queries whose target gallery row is among the k most similar rows.

    queries (Q, D) and gallery (N, D) are L2-normalized; targets (Q,) are gallery row indices.
    Returns {k: accuracy in [0, 1]}.
    """
    hits = {k: 0 for k in ks}
    for q, t in zip(queries.split(chunk_size), targets.split(chunk_size)):
        ranked = (q @ gallery.T).topk(max(ks), dim=1).indices  # (chunk, max k), best first
        match = ranked == t[:, None]
        for k in ks:
            hits[k] += match[:, :k].any(dim=1).sum().item()
    return {k: hits[k] / len(queries) for k in ks}


@torch.no_grad()
def evaluate_retrieval(
    model, dataset, augmentations, distractors, ks=(1, 5), batch_size=64, num_workers=4, autocast_dtype=None, seed=0
):
    """Search an augmented (low quality) version of every card in dataset among clean cards.

    augmentations: {name: augmentation}; each makes its own set of queries.
    The gallery is the clean cards of dataset plus distractors, (M, D) embeddings of other
    cards made by the same model. The augmentations are seeded, so every call uses the same queries.
    Returns {name: {k: accuracy}}.
    """
    device = distractors.device
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    was_training = model.training
    model.eval()
    clean, queries = [], {name: [] for name in augmentations}
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                clean.append(model(images))
                for name, augmentation in augmentations.items():
                    queries[name].append(model(augmentation(images)))
    model.train(was_training)

    gallery = torch.cat([*clean, distractors])
    targets = torch.arange(len(dataset), device=device)
    return {name: topk_accuracy(torch.cat(q), gallery, targets, ks) for name, q in queries.items()}
