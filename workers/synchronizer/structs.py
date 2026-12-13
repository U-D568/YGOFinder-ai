"""Rows to save. Field names match the attributes of the card_db models."""

import re
from dataclasses import dataclass

RUBY = re.compile(r"<ruby>(.*?)<rt>.*?</rt></ruby>", re.DOTALL)


@dataclass(frozen=True)
class CardRow:
    id: int
    konami_id: int
    type: str
    frame_type: str
    race: str | None
    archetype: str | None
    attribute: str | None
    level: int | None
    atk: int | None
    def_: int | None
    link_value: int | None
    pendulum_scale: int | None

    @classmethod
    def from_ygoprodeck(cls, card: dict, konami_id: int) -> "CardRow":
        is_link = card["frameType"] == "link"
        return cls(
            id=card["id"],
            konami_id=konami_id,
            type=card["type"],
            frame_type=card["frameType"],
            race=card.get("race") or None,
            archetype=card.get("archetype") or None,
            attribute=card.get("attribute") or None,
            level=None if is_link else card.get("level"),  # ygoprodeck has 0 for some link monsters
            atk=card.get("atk"),
            def_=card.get("def"),
            link_value=card.get("linkval"),
            pendulum_scale=card.get("scale"),
        )


@dataclass(frozen=True)
class CardTextRow:
    konami_id: int
    lang: str
    name: str
    effect: str | None
    pendulum_effect: str | None

    @classmethod
    def from_yaml_yugi(cls, entry: dict) -> list["CardTextRow"]:
        """One row per language that has a name."""
        effects = entry.get("text") or {}
        pendulum_effects = entry.get("pendulum_effect") or {}
        return [
            cls(
                konami_id=entry["konami_id"],
                lang=lang,
                name=clean(name),
                effect=clean(effects.get(lang)),
                pendulum_effect=clean(pendulum_effects.get(lang)),
            )
            for lang, name in entry["name"].items()
            if clean(name)
        ]


def clean(text: str | None) -> str | None:
    """Remove the readings: "<ruby>融<rt>ゆう</rt></ruby>" -> "融". Other <...> is part of card names."""
    return RUBY.sub(r"\1", text or "").strip() or None
