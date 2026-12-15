from dataclasses import dataclass

from card_db import Card
from repository import CardRepository, VectorRepository


@dataclass
class SearchResult:
    similarity: float
    card: Card


class CardSearchService:
    def __init__(self, cards: CardRepository, vectors: VectorRepository):
        self.cards = cards
        self.vectors = vectors

    def search(self, embedding: list[float], limit: int) -> list[SearchResult]:
        """The closest cards, closest first."""
        nearest = self.vectors.find_nearest(embedding, limit)
        cards = self.cards.find_by_konami_ids([konami_id for konami_id, _ in nearest])
        # a vector can outlive its card in MySQL until the embedder runs again
        return [
            SearchResult(similarity, cards[konami_id])
            for konami_id, similarity in nearest
            if konami_id in cards
        ]
