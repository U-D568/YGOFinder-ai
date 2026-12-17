import argparse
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


def parse_args():
    p = argparse.ArgumentParser(description="Embed the cards of MySQL into Chroma.")
    p.add_argument(
        "--reembed",
        action="store_true",
        help="embed every card again, replacing the stored vectors (e.g. after a model update)",
    )
    return p.parse_args()


def main():
    args = parse_args()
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
        service.embed_cards(reembed=args.reembed)


if __name__ == "__main__":
    main()
