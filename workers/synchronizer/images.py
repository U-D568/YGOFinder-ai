"""Whole card images (with the card frame): downloaded from ygoprodeck, stored in a Garage bucket."""

import time

import boto3
import requests
from botocore.config import Config
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

DOWNLOAD_INTERVAL = 0.1  # seconds; ygoprodeck blocks more than 20 requests per second
CACHE_CONTROL = "public, max-age=31536000, immutable"  # a card's image does not change


class CardImageDownloader:
    """ygoprodeck card images: <base_url>/<card id>.jpg"""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.http = requests.Session()
        retry = Retry(total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504))
        self.http.mount("https://", HTTPAdapter(max_retries=retry))

    def download(self, card_id: int) -> bytes | None:
        """The JPEG, or None if ygoprodeck has no image for the card."""
        time.sleep(DOWNLOAD_INTERVAL)
        response = self.http.get(f"{self.base_url}/{card_id}.jpg", timeout=(10, 30))
        if response.status_code == 404:
            return None
        response.raise_for_status()  # e.g. 403 or 429 when blocked: stop instead of trying every card
        if not response.headers.get("Content-Type", "").startswith("image/"):
            raise RuntimeError(f"{card_id}: not an image ({response.headers.get('Content-Type')})")
        return response.content


class CardImageBucket:
    """Objects <prefix><card id>.jpg in an S3 bucket. The key comes from AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY."""

    def __init__(self, endpoint: str, bucket: str, prefix: str):
        self.bucket = bucket
        self.prefix = prefix
        self.s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="garage",  # s3_region in deploy/garage/garage.toml
            config=Config(
                s3={"addressing_style": "path"},
                # only the checksums S3 requires: newer boto3 adds others by default
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    def stored_ids(self) -> set[int]:
        ids = set()
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix):
            for item in page.get("Contents", []):
                name = item["Key"].removeprefix(self.prefix).removesuffix(".jpg")
                if name.isdigit():
                    ids.add(int(name))
        return ids

    def upload(self, card_id: int, data: bytes):
        self.s3.put_object(
            Bucket=self.bucket,
            Key=f"{self.prefix}{card_id}.jpg",
            Body=data,
            ContentType="image/jpeg",
            CacheControl=CACHE_CONTROL,
        )
