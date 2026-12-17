import os
from contextlib import asynccontextmanager
from typing import Annotated

import chromadb
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from card_db import database_url
from repository import CardRepository, VectorRepository
from schemas import SearchRequest, SearchResponse
from service import CardSearchService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Connections shared by all requests."""
    load_dotenv()
    chroma_client = chromadb.HttpClient(os.environ["CHROMA_HOST"], int(os.environ["CHROMA_PORT"]))
    app.state.vector_repo = VectorRepository(chroma_client, os.environ["CHROMA_COLLECTION"])
    app.state.engine = create_engine(database_url(), pool_pre_ping=True)  # reconnect if MySQL restarted
    app.state.card_image_url = os.environ["CARD_IMAGE_URL"]
    yield
    app.state.engine.dispose()


app = FastAPI(title="YGOFinder", lifespan=lifespan)


def get_search_service(request: Request):
    """A service with its own database session for each request."""
    with Session(request.app.state.engine) as session:
        yield CardSearchService(
            CardRepository(session), request.app.state.vector_repo, request.app.state.card_image_url
        )


@app.post("/cards/search", response_model=SearchResponse)
def search_cards(body: SearchRequest, service: Annotated[CardSearchService, Depends(get_search_service)]):
    """The cards whose illustrations are closest to the embedding, closest first."""
    return {"results": service.search(body.embedding, body.limit)}
