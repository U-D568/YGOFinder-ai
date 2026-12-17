from dataclasses import dataclass

from card_db import Card
from repository import CardRepository, VectorRepository


@dataclass
class SearchResult:
    similarity: float
    card: Card
    image_url: str


class CardSearchService:
    def __init__(self, cards: CardRepository, vectors: VectorRepository, card_image_url: str):
        self.cards = cards
        self.vectors = vectors
        self.card_image_url = card_image_url  # <card_image_url><cards.id>.jpg, uploaded by workers/synchronizer

    def search(self, embedding: list[float], limit: int) -> list[SearchResult]:
        """The closest cards, closest first."""
        nearest = self.vectors.find_nearest(embedding, limit)
        cards = self.cards.find_by_konami_ids([konami_id for konami_id, _ in nearest])

        return [
            SearchResult(similarity, cards[konami_id], self.image_url(cards[konami_id]))
            for konami_id, similarity in nearest
            if konami_id in cards
        ]

    def image_url(self, card: Card) -> str:
        return f"{self.card_image_url}{card.id}.jpg"
