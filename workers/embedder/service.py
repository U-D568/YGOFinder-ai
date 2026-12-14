"""Embed the cards that are in MySQL but not in Chroma."""

from itertools import batched

from images import ImageStore
from model import Embedder
from repository import CardRepository, VectorRepository

BATCH_SIZE = 64


class CardEmbeddingService:
    def __init__(self, cards: CardRepository, vectors: VectorRepository, images: ImageStore, embedder: Embedder):
        self.cards = cards
        self.vectors = vectors
        self.images = images
        self.embedder = embedder

    def embed_missing_cards(self):
        """Saved after every batch, so an interrupted run continues where it stopped."""
        konami_ids = self.cards.find_konami_ids()
        missing = sorted(konami_ids.keys() - self.vectors.find_ids())
        print(f"cards: {len(konami_ids)}, missing in Chroma: {len(missing)}")

        done = added = 0
        for card_ids in batched(missing, BATCH_SIZE):
            images = {card_id: self.images.load(card_id) for card_id in card_ids}
            images = {card_id: image for card_id, image in images.items() if image is not None}
            if images:
                vectors = self.embedder.embed(list(images.values()))
                self.vectors.save({card_id: konami_ids[card_id] for card_id in images}, vectors)
            done += len(card_ids)
            added += len(images)
            print(f"{done}/{len(missing)}")
        print(f"added: {added}, skipped: {len(missing) - added}")
