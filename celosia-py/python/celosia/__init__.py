"""Phonemizer for English, Japanese and Mandarin text.

>>> import celosia
>>> phonemizer = celosia.Phonemizer("zh")
>>> [symbol.phoneme for symbol in phonemizer.phonemize("你好")]
['sil', 'n', 'i', 'h', 'ao', 'sil']
"""

from ._celosia import Phonemizer, __version__
from ._symbol import Symbol

__all__ = ["Phonemizer", "Symbol", "__version__"]
