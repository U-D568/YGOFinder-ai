"""Table definitions. After a change here, create a migration (see workers/migrator/README.md)."""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, MetaData, SmallInteger, String, Text, text
from sqlalchemy.dialects.mysql import INTEGER
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    # fixed constraint names, so later migrations can refer to them
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


def created_column():
    return mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"))


def updated_column():
    return mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"))


class Card(Base):
    """Values that do not depend on the language, from ygoprodeck."""

    __tablename__ = "cards"
    __table_args__ = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}

    id: Mapped[int] = mapped_column(INTEGER(unsigned=True), primary_key=True, autoincrement=False)
    konami_id: Mapped[int | None] = mapped_column(INTEGER(unsigned=True), unique=True)
    type: Mapped[str] = mapped_column(String(64))  # "Effect Monster", "Spell Card", "Synchro Tuner Monster" ...
    frame_type: Mapped[str] = mapped_column(String(32)) # normal, effect, fusion, ...

    # spell/trap: "Continuous", "Quick-Play", ...
    # monster: "Dragon", "Spellcaster", ...
    race: Mapped[str | None] = mapped_column(String(32))
    archetype: Mapped[str | None] = mapped_column(String(128)) # Blue-Eyes, Sky Striker, Toon, ...

    # monsters only columns
    # spell or trap cards will have null.
    attribute: Mapped[str | None] = mapped_column(String(16)) # Dark, Light, Earth, ...
    level: Mapped[int | None] = mapped_column(SmallInteger)  # level or rank
    atk: Mapped[int | None] = mapped_column(SmallInteger)  # -1 = "?"
    def_: Mapped[int | None] = mapped_column("def", SmallInteger)  # -1 = "?"
    link_value: Mapped[int | None] = mapped_column(SmallInteger)
    pendulum_scale: Mapped[int | None] = mapped_column(SmallInteger)

    created_at: Mapped[datetime] = created_column()
    updated_at: Mapped[datetime] = updated_column()

    texts: Mapped[list["CardText"]] = relationship(
        back_populates="card", cascade="all, delete-orphan", passive_deletes=True
    )


class CardText(Base):
    """Name and effect of a card in one language, from yaml-yugi."""

    __tablename__ = "card_texts"
    __table_args__ = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}

    konami_id: Mapped[int] = mapped_column(ForeignKey("cards.konami_id", ondelete="CASCADE"), primary_key=True)
    lang: Mapped[str] = mapped_column(String(16), primary_key=True)  # "ko", "en", "ja", "ja_romaji", ...
    name: Mapped[str] = mapped_column(String(512))
    effect: Mapped[str | None] = mapped_column(Text)
    pendulum_effect: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = created_column()
    updated_at: Mapped[datetime] = updated_column()

    card: Mapped[Card] = relationship(back_populates="texts")
