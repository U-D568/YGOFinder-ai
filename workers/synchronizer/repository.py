"""Database access for the card_db models. Committing is up to the service."""

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from card_db import Card, CardText


class CardRepository:
    def __init__(self, session: Session):
        self.session = session

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(Card))

    def find_konami_ids(self) -> dict[int, int | None]:
        """{id: konami_id} of every card."""
        return dict(self.session.execute(select(Card.id, Card.konami_id)).all())

    def find_all(self) -> dict[int, Card]:
        """{konami_id: card}"""
        return {card.konami_id: card for card in self.session.scalars(select(Card))}

    def add_all(self, cards: list[Card]):
        self.session.add_all(cards)

    def delete_by_ids(self, card_ids: list[int]):
        """Their texts are deleted by the database (ON DELETE CASCADE)."""
        self.session.execute(delete(Card).where(Card.id.in_(card_ids)))


class CardTextRepository:
    def __init__(self, session: Session):
        self.session = session

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(CardText))

    def find_all(self) -> dict[tuple[int, str], CardText]:
        """{(konami_id, lang): text}"""
        return {(text.konami_id, text.lang): text for text in self.session.scalars(select(CardText))}

    def add_all(self, texts: list[CardText]):
        self.session.add_all(texts)
