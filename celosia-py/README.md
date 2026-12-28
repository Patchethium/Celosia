# celosia

Python bindings for [Celosia](https://github.com/Patchethium/Celosia), a phonemizer for English, Japanese and Mandarin. They give the same phonemes as the Rust crate.

```python
from celosia import Phonemizer

phonemizer = Phonemizer("zh")  # or "en", "ja"
phonemizer.phonemize("买iPhone")
# [Symbol(phoneme='sil', label='<none>', language='zh'),
#  Symbol(phoneme='m', label='<none>', language='zh'),
#  Symbol(phoneme='ai', label='tone3', language='zh'), ...]

# for a corpus
phonemizer.phonemize_batch(texts, threads=8)
```

Letters that the English and Mandarin frontends can't read, such as "д", and hanzi without a known reading are left out with a warning. The warnings go to Python's `logging`, under the logger `celosia`.

## Build

This needs Rust 1.90, a C compiler and network access, to download the Japanese dictionary. From this directory:

```bash
pip install .
```

`maturin build` makes a wheel in `../target/wheels`, which works with Python 3.10 and newer.

The wheel contains data derived from CC-CEDICT, which is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Whoever distributes it has to credit CC-CEDICT. The licences of the dictionaries and models are in the wheel, in `celosia-*.dist-info/licenses/third_party`.
