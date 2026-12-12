"""Download the cropped illustration of every card into ai/datasets/images/{id}.jpg.

Card ids come from CARD_LIST_URL and images from IMAGE_DOWNLOAD_URL (both in ai/.env).
Images that already exist are skipped, so run it again to resume or to fetch new cards.

Run from the repository root:

    python -m ai.scripts.download_images
    python -m ai.scripts.download_images --limit 10    # quick check
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import dotenv

from utils.download import USER_AGENT, card_image_path, download_card_image
from paths import CARD_IMAGE_DIR, ENV_FILE

LIST_ENV_KEY = "CARD_LIST_URL"
BLOCKED_STATUS = (403, 429)  # rate limited / banned: more requests only make it worse


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=float, default=10.0, help="max requests per second (ygoprodeck blocks above 20)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--retries", type=int, default=3, help="attempts per image")
    p.add_argument("--limit", type=int, help="download at most N missing images")
    args = p.parse_args()
    if args.rate <= 0 or args.workers < 1 or args.retries < 1:
        p.error("--rate, --workers and --retries must be positive")
    return args


class RateLimiter:
    """Spaces out requests evenly across all threads."""

    def __init__(self, rate):
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self):
        with self.lock:
            slot = max(time.monotonic(), self.next_time)
            self.next_time = slot + self.interval
        time.sleep(max(0.0, slot - time.monotonic()))


def fetch_cards(query="", timeout=60.0):
    """All card objects from CARD_LIST_URL, e.g. fetch_cards("?misc=yes") to include konami_id."""
    url = os.environ.get(LIST_ENV_KEY) or dotenv.dotenv_values(ENV_FILE).get(LIST_ENV_KEY)
    if not url:
        raise KeyError(f"{LIST_ENV_KEY} is not set (environment or {ENV_FILE})")
    request = urllib.request.Request(url + query, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["data"]


def is_downloaded(card_id):
    path = card_image_path(card_id)
    return path.is_file() and path.stat().st_size > 0


def download(card_id, limiter, retries, stop):
    """Download one image, retrying temporary errors. Returns False if stopped early."""
    for attempt in range(1, retries + 1):
        limiter.wait()
        if stop.is_set():
            return False
        try:
            download_card_image(card_id)
            return True
        except urllib.error.HTTPError as e:
            if e.code in BLOCKED_STATUS:
                stop.set()
                raise
            if e.code < 500 or attempt == retries:  # e.g. 404: retrying does not help
                raise
        except OSError:  # URLError, timeout, connection reset, truncated response
            if attempt == retries:
                raise
        time.sleep(2**attempt)


def main():
    args = parse_args()

    card_ids = sorted({int(card["id"]) for card in fetch_cards()})
    missing = [card_id for card_id in card_ids if not is_downloaded(card_id)]
    print(f"cards: {len(card_ids)}, already downloaded: {len(card_ids) - len(missing)}, missing: {len(missing)}")
    if args.limit is not None:
        missing = missing[: args.limit]

    limiter = RateLimiter(args.rate)
    stop = threading.Event()
    done, failed = 0, {}
    start = time.monotonic()

    pool = ThreadPoolExecutor(args.workers)
    futures = {pool.submit(download, card_id, limiter, args.retries, stop): card_id for card_id in missing}
    try:
        for i, future in enumerate(as_completed(futures), 1):
            try:
                done += future.result()
            except Exception as e:
                failed[futures[future]] = e
            if stop.is_set():
                break
            if i % 100 == 0 or i == len(missing):
                print(f"{i}/{len(missing)} ({i / (time.monotonic() - start):.1f}/s, failed: {len(failed)})", flush=True)
    except KeyboardInterrupt:
        stop.set()
        print("interrupted: run again to resume")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    print(f"downloaded: {done}, failed: {len(failed)} -> {CARD_IMAGE_DIR}")
    for card_id, error in sorted(failed.items()):
        print(f"  {card_id}: {error}")
    if any(getattr(e, "code", None) in BLOCKED_STATUS for e in failed.values()):
        print("The server refused the requests (rate limit). Wait about an hour, then run again with a lower --rate.")
    sys.exit(1 if failed or stop.is_set() else 0)


if __name__ == "__main__":
    main()
