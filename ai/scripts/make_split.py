"""Split the usable cards into ai/datasets/{train,valid,test}.csv (7:2:1).

Excluded: tokens, skill cards, cards without a konami_id (not in the official database)
and cards whose image has not been downloaded. Run download_images first.

Run from the repository root:

    python -m ai.scripts.make_split
    python -m ai.scripts.make_split --force    # replace the existing CSVs
"""

import argparse
import random
import sys

import pandas as pd

from paths import DATASET_DIR
from scripts.download_images import fetch_cards, is_downloaded

EXCLUDED_TYPES = {"Token", "Skill Card"}
RATIOS = {"train": 7, "valid": 2, "test": 1}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="overwrite existing CSVs")
    return p.parse_args()


def konami_id(card):
    return (card.get("misc_info") or [{}])[0].get("konami_id")


def select_cards(cards):
    """Usable cards as CSV rows sorted by id, and how many were dropped for each reason."""
    rows = []
    dropped = {"token / skill card": 0, "no konami_id": 0, "no image": 0}
    for card in cards:
        if card["type"] in EXCLUDED_TYPES:
            dropped["token / skill card"] += 1
        elif not konami_id(card):
            dropped["no konami_id"] += 1
        elif not is_downloaded(card["id"]):
            dropped["no image"] += 1
        else:
            rows.append(
                {"id": card["id"], "konami_id": konami_id(card), "en_name": card["name"], "type": card["type"]}
            )
    return sorted(rows, key=lambda row: row["id"]), dropped


def split_rows(rows, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    total = sum(RATIOS.values())
    train_end = round(len(rows) * RATIOS["train"] / total)
    valid_end = round(len(rows) * (RATIOS["train"] + RATIOS["valid"]) / total)
    return {"train": rows[:train_end], "valid": rows[train_end:valid_end], "test": rows[valid_end:]}


def main():
    args = parse_args()
    paths = {name: DATASET_DIR / f"{name}.csv" for name in RATIOS}
    existing = [path.name for path in paths.values() if path.exists()]
    if existing and not args.force:
        sys.exit(f"{', '.join(existing)} already exist. Use --force to replace them.")

    cards = fetch_cards("?misc=yes")
    rows, dropped = select_cards(cards)
    if not rows:
        sys.exit("no usable cards: run `python -m ai.scripts.download_images` first")

    print(f"cards: {len(cards)}, usable: {len(rows)}")
    for reason, count in dropped.items():
        print(f"  excluded, {reason}: {count}")
    for name, part in split_rows(rows, args.seed).items():
        pd.DataFrame(part).to_csv(paths[name], index=False, encoding="utf-8", lineterminator="\n")
        print(f"{name}: {len(part)} ({len(part) / len(rows):.1%}) -> {paths[name]}")


if __name__ == "__main__":
    main()
