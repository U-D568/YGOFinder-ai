"""Download the cards of ygoprodeck and yaml-yugi and convert them to table rows."""

import os

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from structs import CardRow, CardTextRow

EXCLUDED_FRAMES = {"token", "skill"}


def fetch_json(url):
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(url, timeout=(10, 120))
        response.raise_for_status()
        return response.json()


def load_card_rows() -> list[CardRow]:
    """Download ygoprodeck: one row per card."""
    cards = ygoprodeck_cards(fetch_json(os.environ["YGOPRODECK_URL"])["data"])
    return [CardRow.from_ygoprodeck(card, konami_id) for konami_id, card in cards.items()]


def load_text_rows() -> list[CardTextRow]:
    """Download yaml-yugi: one row per card and language."""
    entries = yaml_yugi_entries(fetch_json(os.environ["YAML_YUGI_URL"]))
    return [row for entry in entries.values() for row in CardTextRow.from_yaml_yugi(entry)]


def ygoprodeck_cards(cards):
    """{konami_id: card} without tokens, skill cards and cards that have no konami_id."""
    result = {}
    # lowest id first: prerelease cards have temporary ids above 100,000,000
    for card in sorted(cards, key=lambda card: card["id"]):
        konami_id = (card.get("misc_info") or [{}])[0].get("konami_id")
        if konami_id and card["frameType"] not in EXCLUDED_FRAMES:
            result.setdefault(konami_id, card)
    return result


def yaml_yugi_entries(entries):
    """{konami_id: entry}. Some cards have one entry per illustration: the oldest page is the main one."""
    result = {}
    for entry in sorted(entries, key=lambda entry: entry["yugipedia_page_id"]):
        if entry["konami_id"]:
            result.setdefault(entry["konami_id"], entry)
    return result
