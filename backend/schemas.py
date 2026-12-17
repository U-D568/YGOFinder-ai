from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

EMBEDDING_SIZE = 256
MAX_LIMIT = 10


class SearchRequest(BaseModel):
    embedding: Annotated[list[FiniteFloat], Field(min_length=EMBEDDING_SIZE, max_length=EMBEDDING_SIZE)]
    limit: Annotated[int, Field(ge=1, le=MAX_LIMIT)] = 3  # how many candidates, closest first


class CardTextResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    lang: str
    name: str
    effect: str | None
    pendulum_effect: str | None


class CardResponse(BaseModel):
    """Built from card_db.Card."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    konami_id: int
    type: str
    frame_type: str
    race: str | None
    archetype: str | None
    attribute: str | None
    level: int | None
    atk: int | None
    def_: int | None = Field(serialization_alias="def")
    link_value: int | None
    pendulum_scale: int | None
    texts: list[CardTextResponse]


class SearchResultResponse(BaseModel):
    """Built from service.SearchResult."""

    model_config = ConfigDict(from_attributes=True)

    similarity: float  # cosine similarity of the illustrations: 1 is identical, not a probability
    card: CardResponse
    image_url: str  # whole card image of the card; 404 if not uploaded yet


class SearchResponse(BaseModel):
    results: list[SearchResultResponse]  # closest first; empty if nothing is stored
