"""Finds Even speech in field recordings, transcribes it and saves the result as an ELAN file."""

from importlib import import_module

__version__ = "1.0.0"
__all__ = ["Fragment", "Pipeline", "load_audio", "write_eaf"]
_PLACES = {"Fragment": "pipeline", "Pipeline": "pipeline", "load_audio": "audio", "write_eaf": "elan"}


def __getattr__(name):
    """PyTorch takes a few seconds to import, so it is imported on first use: `even-asr --help` answers at once."""
    if name in _PLACES:
        return getattr(import_module(f".{_PLACES[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
