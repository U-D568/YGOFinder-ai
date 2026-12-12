from .embedding import EmbeddingDataset


def __getattr__(name):
    # deck.py needs opencv; import it only when DecklistDataset is used
    if name == "DecklistDataset":
        from .deck import DecklistDataset

        return DecklistDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
