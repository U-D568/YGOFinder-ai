"""Find the cards in a deck image: student detector + Chroma search.

Run from the repository root:

    python -m ai.scripts.predict -i deck.png -m ai/runs/distillation/best.pt
"""

import argparse
import time

import cv2

from inference.predictor import Predictor
from backend.db import ChromaDBConnection  # TODO: search a local index file instead of backend's Chroma


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--image", dest="image", required=True)
    parser.add_argument("-m", "--model-path", dest="model_path", required=True)
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("-o", "--output", default="result.png")
    return parser.parse_args()


def main():
    args = parse_args()
    start = time.time()
    chroma_db = ChromaDBConnection()
    predictor = Predictor(args.model_path)

    image = cv2.imread(args.image)[:, :, ::-1]
    det = predictor(image)

    card_names, card_ids = [], []
    for embed in det.embeds:
        res = chroma_db.search_by_embed(embed.tolist(), args.top_k)[0]
        card_names.append([x["name"] for x in res])
        card_ids.append([x["id"] for x in res])
    det.names = card_names
    det.ids = card_ids
    det.save(args.output)

    print(card_names)
    print(f"{time.time() - start:.3f}s")


if __name__ == "__main__":
    main()
