"""Copy card data from ygoprodeck and yaml-yugi to MySQL, then exit. See README.md."""

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from card_db import database_url
from service import CardSyncService
from utils import load_card_rows, load_text_rows


def main():
    load_dotenv()
    with Session(create_engine(database_url())) as session:
        service = CardSyncService(session)
        service.sync_card_metadata(load_card_rows())
        service.sync_card_desc(load_text_rows())  # needs the cards saved above


if __name__ == "__main__":
    main()
