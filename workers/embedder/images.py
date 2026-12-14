"""Card illustrations from ygoprodeck, kept in a local folder."""

import os
import time
from pathlib import Path

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

DOWNLOAD_INTERVAL = 0.1  # seconds; ygoprodeck blocks more than 20 requests per second


class ImageStore:
    def __init__(self, base_url: str, image_dir: str):
        self.base_url = base_url.rstrip("/")
        self.image_dir = Path(image_dir)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.http = requests.Session()
        retry = Retry(total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504))
        self.http.mount("https://", HTTPAdapter(max_retries=retry))

    def load(self, card_id: int) -> Image.Image | None:
        """The illustration, downloaded if needed. None if it does not exist or is broken."""
        path = self.image_dir / f"{card_id}.jpg"
        if not path.is_file() and not self._download(card_id, path):
            print(f"{card_id}: no image")
            return None
        try:
            with Image.open(path) as image:
                return image.convert("RGB")
        except OSError as error:
            print(f"{card_id}: broken image, delete {path} to download it again ({error})")
            return None

    def _download(self, card_id, path) -> bool:
        time.sleep(DOWNLOAD_INTERVAL)
        response = self.http.get(f"{self.base_url}/{card_id}.jpg", timeout=(10, 30))
        if response.status_code == 404:
            return False
        response.raise_for_status()  # e.g. 403 or 429 when blocked: stop instead of trying every card
        # rename when complete, so an interrupted run never leaves half a file
        part = path.with_name(path.name + ".part")
        part.write_bytes(response.content)
        os.replace(part, path)
        return True
