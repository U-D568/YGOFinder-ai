import chromadb
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from card_db import Card


class CardRepository:
    def __init__(self, session: Session):
        self.session = session

    def find_by_konami_ids(self, konami_ids: list[int]) -> dict[int, Card]:
        """The cards with their texts in every language, by konami_id."""
        cards = self.session.scalars(
            select(Card).where(Card.konami_id.in_(konami_ids)).options(selectinload(Card.texts))
        )
        return {card.konami_id: card for card in cards}


class VectorRepository:
    """Vectors saved by workers/embedder."""

    def __init__(self, client: chromadb.ClientAPI, collection: str):
        self.collection = client.get_collection(collection, embedding_function=None)

    def find_nearest(self, embedding: list[float], limit: int) -> list[tuple[int, float]]:
        """(konami_id, cosine similarity) of the closest vectors, closest first."""
        result = self.collection.query(
            query_embeddings=[embedding], n_results=limit, include=["metadatas", "distances"]
        )
        # the collection uses cosine distance, which is 1 - cosine similarity
        return [
            (metadata["konami_id"], 1 - distance)
            for metadata, distance in zip(result["metadatas"][0], result["distances"][0])
        ]
