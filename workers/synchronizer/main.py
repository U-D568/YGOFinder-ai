"""Copy card data from ygoprodeck and yaml-yugi to MySQL and card images to Garage, then exit. See README.md."""

import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from card_db import database_url
from images import CardImageBucket, CardImageDownloader
from service import CardSyncService
from utils import load_card_rows, load_text_rows


def main():
    load_dotenv()
    with Session(create_engine(database_url())) as session:
        service = CardSyncService(session)
        service.sync_card_metadata(load_card_rows())
        service.sync_card_desc(load_text_rows())  # needs the cards saved above

        # cropped image
        endpoint = os.environ["S3_ENDPOINT"]
        bucket_name = os.environ["S3_BUCKET"]
        crop_prefix = os.environ["CROPPED_IMAGE_PREFIX"]
        crop_bucket = CardImageBucket(endpoint, bucket_name, crop_prefix)
        crop_downloader = CardImageDownloader(os.environ["CROPPED_IMAGE_URL"])
        service.sync_card_images("cropped image", crop_downloader, crop_bucket)

        # card image
        card_prefix = os.environ["CARD_IMAGE_PREFIX"]
        card_bucket = CardImageBucket(endpoint, bucket_name, card_prefix)
        card_downloader = CardImageDownloader(os.environ["CARD_IMAGE_SOURCE_URL"])
        service.sync_card_images("card image", card_downloader, card_bucket)


if __name__ == "__main__":
    main()
