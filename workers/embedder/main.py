"""Embed new cards and save the vectors to Chroma, then exit. See README.md."""

import os

import chromadb
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from card_db import database_url
from images import ImageStore
from model import Embedder
from repository import CardRepository, VectorRepository
from service import CardEmbeddingService


def main():
    load_dotenv()

    # constants
    CHROMA_COLLECTION = os.environ["CHROMA_COLLECTION"]
    CHROMA_HOST = os.environ["CHROMA_HOST"]
    CHROMA_PORT = int(os.environ["CHROMA_PORT"])

    chroma_client = chromadb.HttpClient(CHROMA_HOST, CHROMA_PORT)

    with Session(create_engine(database_url())) as session:
        # repositories
        card_repo = CardRepository(session)
        vector_repo = VectorRepository(chroma_client, CHROMA_COLLECTION)

        # service
        service = CardEmbeddingService(
            card_repo,
            vector_repo,
            ImageStore(os.environ["IMAGE_DOWNLOAD_URL"], os.environ["IMAGE_DIR"]),
            Embedder(os.environ["MODEL_PATH"]),
        )
        service.embed_missing_cards()


if __name__ == "__main__":
    main()
