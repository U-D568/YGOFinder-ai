"""Rules for synchronizing the downloaded cards with the database."""

from dataclasses import asdict

from sqlalchemy.orm import Session

from card_db import Card, CardText
from images import CardImageBucket, CardImageDownloader
from repository import CardRepository, CardTextRepository
from structs import CardRow, CardTextRow

MIN_RATIO = 0.9  # fewer rows than this compared to the DB: the download is probably broken


class CardSyncService:
    def __init__(self, session: Session):
        self.session = session
        self.cards = CardRepository(session)
        self.texts = CardTextRepository(session)

    def sync_card_metadata(self, card_rows: list[CardRow]):
        """Add new cards and update changed ones. Nothing is written if it fails."""
        with self.session.begin():
            check_row_count("cards", len(card_rows), self.cards.count())
            self._delete_reused_ids(card_rows)
            self._save_cards(card_rows)

    def sync_card_desc(self, text_rows: list[CardTextRow]):
        """Add new texts and update changed ones, only for stored cards. Nothing is written if it fails."""
        with self.session.begin():
            konami_ids = set(self.cards.find_konami_ids().values())
            text_rows = [row for row in text_rows if row.konami_id in konami_ids]
            check_row_count("card_texts", len(text_rows), self.texts.count())
            self._save_texts(text_rows)

    def sync_card_images(self, name: str, downloader: CardImageDownloader, bucket: CardImageBucket):
        """Upload the image of every stored card that has none in the bucket (name: for the log).
        Each image is uploaded at once, so an interrupted run continues where it stopped."""
        with self.session.begin():
            card_ids = set(self.cards.find_konami_ids())  # {id: konami_id}: the keys are cards.id
        missing = sorted(card_ids - bucket.stored_ids())
        print(f"{name}: {len(card_ids) - len(missing)} stored, {len(missing)} to upload")

        uploaded, not_found = 0, []
        for done, card_id in enumerate(missing, start=1):
            data = downloader.download(card_id)
            if data is None:
                not_found.append(card_id)  # tried again next run
            else:
                bucket.upload(card_id, data)
                uploaded += 1
            if done % 500 == 0:
                print(f"{name}: {done}/{len(missing)}")
        print(f"{name}: {uploaded} uploaded, {len(not_found)} not found on ygoprodeck")
        if not_found:
            print(f"{name}: not found {not_found}")

    def _delete_reused_ids(self, card_rows):
        """Delete cards whose id now belongs to another card, so that the id can be saved multiple times."""
        konami_ids = {row.id: row.konami_id for row in card_rows}
        reused = [
            card_id
            for card_id, konami_id in self.cards.find_konami_ids().items()
            if konami_ids.get(card_id, konami_id) != konami_id
        ]
        if reused:
            self.cards.delete_by_ids(reused)
            print(f"cards: {len(reused)} deleted (id used by another card): {reused}")

    def _save_cards(self, card_rows):
        stored = self.cards.find_all()
        new, updated = [], 0
        for row in card_rows:
            card = stored.get(row.konami_id)
            if card is None:
                new.append(Card(**asdict(row)))
            else:
                updated += update_fields(card, row)
        self.cards.add_all(new)
        print_result("cards", len(card_rows), len(new), updated)

    def _save_texts(self, text_rows):
        stored = self.texts.find_all()
        new_card_text = []
        updated = 0
        for row in text_rows:
            text = stored.get((row.konami_id, row.lang))
            if text is None:
                new_card_text.append(CardText(**asdict(row)))
            else:
                updated += update_fields(text, row) # change text if content is changed.
        self.texts.add_all(new_card_text) # saves new card texts
        print_result("card_texts", len(text_rows), len(new_card_text), updated)


def check_row_count(table, downloaded, stored):
    if downloaded == 0 or downloaded < stored * MIN_RATIO:
        raise RuntimeError(f"{table}: only {downloaded} rows downloaded, but {stored} are stored")


def update_fields(entity, row) -> bool:
    """Set the values that differ and return whether there were any. The session saves them on commit."""
    changed = {name: value for name, value in asdict(row).items() if getattr(entity, name) != value}
    for name, value in changed.items():
        setattr(entity, name, value)
    return bool(changed)


def print_result(table, total, added, updated):
    print(f"{table}: {added} added, {updated} updated, {total - added - updated} unchanged")
