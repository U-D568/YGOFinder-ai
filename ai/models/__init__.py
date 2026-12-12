from .embedding import EmbeddingModel


def __getattr__(name):
    # detector.py needs ultralytics; import it only when Detector/YoloDetector is used
    if name in ("Detector", "YoloDetector"):
        from . import detector

        return getattr(detector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
