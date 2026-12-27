from typing import NamedTuple


class Symbol(NamedTuple):
    """A phoneme, a pause (``sil``) or a word boundary (``<wb>``)."""

    phoneme: str
    label: str
    """``accent0``/``accent1`` (Japanese: the mora's low or high pitch), ``tone1`` to
    ``tone5`` (Mandarin), or ``<none>``. English has the stress in the phoneme."""
    language: str
    """``en``, ``ja`` or ``zh``. Mandarin text can have English words in it."""
