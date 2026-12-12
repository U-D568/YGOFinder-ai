import os
import shutil
import urllib.request
from pathlib import Path

import dotenv

from paths import CARD_IMAGE_DIR as IMAGE_DIR, ENV_FILE

URL_ENV_KEY = "IMAGE_DOWNLOAD_URL"
USER_AGENT = "Mozilla/5.0 (compatible; card-image-downloader/1.0)"


def get_base_url() -> str:
    """IMAGE_DOWNLOAD_URL from the environment, falling back to the project's .env."""
    url = os.environ.get(URL_ENV_KEY) or dotenv.dotenv_values(ENV_FILE).get(URL_ENV_KEY)
    if not url:
        raise KeyError(f"{URL_ENV_KEY} is not set (environment or {ENV_FILE})")
    return url


def card_image_path(card_id) -> Path:
    return IMAGE_DIR / f"{card_id}.jpg"


def download_card_image(card_id, timeout: float = 10.0) -> Path:
    """Save the card's image to datasets/images/{card_id}.jpg and return the path.

    An existing file is reused without downloading. The image is written to a
    ".part" file first and renamed on success, so a failed download never leaves
    a broken {card_id}.jpg. Raises urllib.error.URLError / HTTPError on failure.
    """
    path = card_image_path(card_id)
    if path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{get_base_url().rstrip('/')}/{card_id}.jpg"
    tmp_path = path.with_name(path.name + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp_path, "wb") as f:
            shutil.copyfileobj(response, f)
            expected = response.headers.get("Content-Length")
        if tmp_path.stat().st_size == 0:
            raise IOError(f"empty response from {url}")
        if expected is not None and tmp_path.stat().st_size != int(expected):
            raise IOError(f"truncated response from {url}")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True) # delete temporary file
    return path
