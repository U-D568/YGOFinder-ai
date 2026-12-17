"""Embed the cards that are in MySQL but not in Chroma, or all of them again (--reembed)."""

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

    def embed_cards(self, reembed: bool = False):
        """Without reembed: only the cards missing in Chroma, saved after every batch, so an
        interrupted run continues where it stopped. With reembed: every card, replacing the
        stored vectors; an interrupted run starts over.
        """
        konami_ids = self.cards.find_konami_ids()
        if reembed:
            todo = sorted(konami_ids)
            print(f"cards: {len(konami_ids)}, to embed again: {len(todo)}")
        else:
            todo = sorted(konami_ids.keys() - self.vectors.find_ids())
            print(f"cards: {len(konami_ids)}, missing in Chroma: {len(todo)}")

        done = added = 0
        for card_ids in batched(todo, BATCH_SIZE):
            images = {card_id: self.images.load(card_id) for card_id in card_ids}
            images = {card_id: image for card_id, image in images.items() if image is not None}
            if images:
                vectors = self.embedder.embed(list(images.values()))
                self.vectors.save({card_id: konami_ids[card_id] for card_id in images}, vectors)
            done += len(card_ids)
            added += len(images)
            print(f"{done}/{len(todo)}")
        print(f"embedded: {added}, skipped: {len(todo) - added}")
