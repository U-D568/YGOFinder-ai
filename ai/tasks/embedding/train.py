"""Train the card-illustration embedding model (PyTorch).

Each step: anchor (clean card) / positive (augmented anchor) / negative (another card).
InfoNCE loss: the positive must find its anchor among all anchors and negatives of the batch.
Negatives are random until --hard-select, then the closest other card in an embedding matrix
that is refreshed every epoch.

Positives are augmented: cropped (--crop-area of the image stays visible) and shrunk to
--min-size ~ --max-size px, drawn on a log scale so every batch has small cards.
--small-share of every batch is drawn only from --min-size ~ --small-size px.

After every epoch the augmented valid cards are searched among all train + valid cards;
best.pt is the epoch with the highest top-1 accuracy. Top-1 at each --eval-sizes size
(with the same crop) is logged as well.

Run from ai/:

    python -m tasks.embedding.train
    python -m tasks.embedding.train --loss contrastive                # previous loss, for comparison
    python -m tasks.embedding.train --weights runs/embedding/best.pt  # fine-tune
    python -m tasks.embedding.train --resume runs/embedding/last.pt   # continue a run
"""

import argparse
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.datasets import EmbeddingDataset
from utils.transforms import EmbeddingAugmentation
from engine import logger
from engine.metrics import evaluate_retrieval
from engine.mining import EmbeddingMatrix
from engine.scheduler import warmup_cosine_scheduler
from losses.embedding import contrastive_loss, info_nce_loss
from models import EmbeddingModel
from paths import CARD_IMAGE_DIR, DATASET_DIR, RUNS_DIR


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", default=str(DATASET_DIR / "train.csv"))
    p.add_argument("--valid-csv", default=str(DATASET_DIR / "valid.csv"))
    p.add_argument("--image-dir", default=str(CARD_IMAGE_DIR))
    p.add_argument("--save-dir", default=str(RUNS_DIR / "embedding"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--hard-select", type=int, default=0, help="epoch to start hard negative mining")
    p.add_argument("--loss", choices=("infonce", "contrastive"), default="infonce")
    p.add_argument("--temperature", type=float, default=0.07, help="infonce: lower = focus on the hardest negatives")
    p.add_argument("--margin", type=float, default=0.2, help="contrastive: distance to push negatives beyond")
    p.add_argument("--min-size", type=int, default=20, help="pixelate: smallest size in px")
    p.add_argument("--max-size", type=int, default=224, help="pixelate: largest size in px (input size = unchanged)")
    p.add_argument("--small-share", type=float, default=0.3, help="pixelate: share of each batch drawn small only")
    p.add_argument("--small-size", type=int, default=34, help="pixelate: largest size in px of that small share")
    p.add_argument("--antialias-prob", type=float, default=0.5, help="pixelate: share shrunk smoothly")
    p.add_argument("--crop-area", type=float, default=0.7, help="crop: smallest visible share of the image (1 = off)")
    p.add_argument("--eval-sizes", default="27,56", help="extra valid top-1 at these fixed sizes in px")
    p.add_argument("--weights", help="initial model weights (.pt) to fine-tune from")
    p.add_argument("--resume", help="checkpoint (last.pt) to resume training from")
    p.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights for the backbone")
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast (CUDA only)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_images(dataset, indices):
    return torch.stack([dataset.get_image(int(i)) for i in indices])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    args = parse_args()
    seed_everything(args.seed)
    log = logger.TrainLogger()

    def report(msg):
        log.info(msg)
        print(msg, flush=True)

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if args.amp and device.type == "cuda" else None

    # data
    train_dataset = EmbeddingDataset.load(args.train_csv, image_dir=args.image_dir)
    valid_dataset = EmbeddingDataset.load(args.valid_csv, image_dir=args.image_dir)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    def make_augmentation(min_size, max_size):
        return EmbeddingAugmentation(
            size_range=(min_size, max_size),
            crop_area=args.crop_area,
            antialias_prob=args.antialias_prob,
            small_share=args.small_share,
            small_size=args.small_size,
            input_shape=train_dataset.input_size,
        )

    augmentation = make_augmentation(args.min_size, args.max_size)
    eval_augmentations = {"all": augmentation}
    for size in (int(v) for v in args.eval_sizes.split(",") if v.strip()):
        eval_augmentations[f"{size}px"] = make_augmentation(size, size)

    # model / optimizer
    model = EmbeddingModel(pretrained=not (args.no_pretrained or args.weights or args.resume))
    if args.weights:
        model.load(args.weights)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = warmup_cosine_scheduler(optimizer, args.warmup_epochs, args.epochs, len(train_loader))

    start_epoch, best_top1 = 0, -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_top1 = ckpt["epoch"] + 1, ckpt["best_top1"]
        report(f"resumed from {args.resume} (epoch {ckpt['epoch']})")

    train_matrix = EmbeddingMatrix(model, train_dataset, num_workers=args.num_workers, device=device)

    report(
        f"train samples: {len(train_dataset)}, valid samples: {len(valid_dataset)}, "
        f"steps/epoch: {len(train_loader)}, loss: {args.loss}, device: {device}"
    )
    train_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        use_hard = epoch >= args.hard_select
        if use_hard and train_matrix.matrix is None:  # later epochs reuse the one made for validation
            train_matrix.update_matrix(autocast_dtype=amp_dtype)

        model.train()
        train_loss = 0.0
        for anchor_img, indices in train_loader:
            anchor_img = anchor_img.to(device, non_blocking=True)
            batch_size = anchor_img.shape[0]

            # select negatives with the current model (no grad, eval mode like the matrix)
            if use_hard:
                model.eval()
                with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    anchor_embeds = model(anchor_img)
                model.train()
                negative_index = train_matrix.get_hard_negatives(anchor_embeds, indices)
            else:
                negative_index = train_matrix.get_random_negatives(indices)

            negative_img = load_images(train_dataset, negative_index).to(device, non_blocking=True)
            positive_img = augmentation(anchor_img)
            if args.loss == "contrastive":
                negative_img = augmentation(negative_img)
            # infonce: negatives stay clean like the anchors, otherwise blur alone would give them away

            # one forward pass for anchor / positive / negative
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                embeds = model(torch.cat([anchor_img, positive_img, negative_img], dim=0))
            pred_anchor, pred_positive, pred_negative = embeds.split(batch_size, dim=0)

            if args.loss == "infonce":
                gallery = torch.cat([pred_anchor, pred_negative])
                gallery_ids = torch.cat([indices, negative_index]).to(device)
                loss = info_nce_loss(
                    pred_positive, gallery, gallery_ids[:batch_size], gallery_ids, args.temperature
                ).mean()
            else:
                pos_loss = contrastive_loss(pred_anchor, pred_positive, 0, args.margin)
                neg_loss = contrastive_loss(pred_anchor, pred_negative, 1, args.margin)
                loss = (pos_loss + neg_loss).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss += loss.item() * batch_size

        train_loss /= len(train_dataset)

        # validation: the fresh train embeddings are distractors here and the mining matrix of the next epoch
        train_matrix.update_matrix(autocast_dtype=amp_dtype)
        results = evaluate_retrieval(
            model,
            valid_dataset,
            eval_augmentations,
            train_matrix.matrix,
            num_workers=args.num_workers,
            autocast_dtype=amp_dtype,
            seed=args.seed,
        )
        accuracy = results["all"]

        # logging
        epoch_time = time.time() - epoch_start
        report(f"epoch: {epoch} {datetime.now().strftime('%Y-%m-%dT %H:%M:%S')}")
        report(f"\ttrain loss: {train_loss:.6f} (lr {scheduler.get_last_lr()[0]:.2e}, {'hard' if use_hard else 'random'} negatives)")
        report(f"\tvalid top-1: {accuracy[1]:.2%}, top-5: {accuracy[5]:.2%}")
        sized = [f"{name} {acc[1]:.2%}" for name, acc in results.items() if name != "all"]
        if sized:
            report(f"\tvalid top-1 by size: {', '.join(sized)}")
        report(f"\tprocessing time: {int(epoch_time) // 60}m {epoch_time % 60:.3f}s")

        # best.pt: model weights only / last.pt: full checkpoint for --resume
        if accuracy[1] > best_top1:
            best_top1 = accuracy[1]
            model.save(os.path.join(args.save_dir, "best.pt"))
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_top1": best_top1,
            },
            os.path.join(args.save_dir, "last.pt"),
        )

    total_time = time.time() - train_start
    report(f"best valid top-1: {best_top1:.2%}")
    report(f"total time: {int(total_time) // 60}m {total_time % 60:.3f}s")


if __name__ == "__main__":
    main()
