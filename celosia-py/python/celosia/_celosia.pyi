from collections.abc import Sequence
from typing import final

from ._symbol import Symbol

__version__: str

@final
class Phonemizer:
    """Turns text into phonemes. Loading takes a while, so keep it and reuse it.

    It can be shared between threads, and releases the GIL while it works. It can't be
    pickled: make one in each worker process.
    """

    def __new__(
        cls,
        language: str,
        *,
        word_boundaries: bool = True,
        leading_sil: bool = True,
    ) -> Phonemizer:
        """``language`` is ``en``, ``ja`` or ``zh``.

        ``word_boundaries`` separates words (accent phrases in Japanese) that no pause
        separates with a ``<wb>``, and ``leading_sil`` starts with a ``sil``. There is
        always a ``sil`` at the end.

        The first ``ja`` one unpacks a dictionary of 108 MB into the user's cache
        directory.
        """

    @property
    def language(self) -> str: ...
    def phonemize(self, text: str) -> list[Symbol]:
        """The symbols of one text. Raises ``ValueError`` if it can't be phonemized."""

    def phonemize_batch(self, texts: Sequence[str], *, threads: int = 1) -> list[list[Symbol]]:
        """The symbols of each text, the same as :meth:`phonemize` gives.

        Each thread needs its own copy of the models, which stays loaded: about 130 MB for
        English and 60 MB for Mandarin.
        """
