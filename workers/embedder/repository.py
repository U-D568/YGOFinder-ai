"""Access to the cards in MySQL and their vectors in Chroma."""

import chromadb
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from card_db import Card


class CardRepository:
    def __init__(self, session: Session):
        self.session = session

    def find_konami_ids(self) -> dict[int, int]:
        """{id: konami_id} of the cards that have a text. Without one there is nothing to show."""
        return dict(self.session.execute(select(Card.id, Card.konami_id).where(Card.texts.any())).all())


class VectorRepository:
    """Vectors are stored under the card id, with the konami_id to look up the card."""

    def __init__(self, client: chromadb.ClientAPI, collection: str):
        self.collection = client.get_or_create_collection(
            collection,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # vectors are computed here, not by Chroma
        )

    def find_ids(self) -> set[int]:
        return {int(card_id) for card_id in self.collection.get(include=[])["ids"]}

    def save(self, konami_ids: dict[int, int], vectors: np.ndarray):
        """`konami_ids`: {id: konami_id}, in the order of the vectors."""
        self.collection.upsert(
            ids=[str(card_id) for card_id in konami_ids],
            embeddings=vectors,
            metadatas=[{"konami_id": konami_id} for konami_id in konami_ids.values()],
        )
