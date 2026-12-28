import pickle
from concurrent.futures import ThreadPoolExecutor

import celosia
import pytest
from celosia import Phonemizer, Symbol

TEXTS = {
    "en": ["Hello, my world!", "The FBI paid $20.", "", "A celosian flower; really."],
    "ja": ["今日は雨。", "Rustで書く", "", "箸と橋"],
    "zh": ["你好，再见。", "买iPhone", "", "他长得很长"],
}


@pytest.fixture(scope="module", params=TEXTS)
def phonemizer(request):
    return Phonemizer(request.param)


def format(symbols):
    return " ".join(p if label == "<none>" else f"{p}:{label}" for p, label, _ in symbols)


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "Hello, my world!", "sil hh ax l ow1 sil m ay1 <wb> w er1 l d sil"),
        (
            "ja",
            "今日は雨。",
            "sil ky:accent1 o:accent1 o:accent0 w:accent0 a:accent0 <wb> a:accent1 m:accent0 e:accent0 sil",
        ),
        ("zh", "你好。", "sil n i:tone2 h ao:tone3 sil"),
    ],
)
def test_phonemize(language, text, expected):
    phonemizer = Phonemizer(language)
    assert phonemizer.language == language
    assert format(phonemizer.phonemize(text)) == expected


def test_symbols():
    symbols = Phonemizer("zh").phonemize("买iPhone")
    assert symbols[1] == Symbol("m", "<none>", "zh")
    assert [s.phoneme for s in symbols if s.language == "en"] == ["ay1", "f", "ow2", "n"]
    assert pickle.loads(pickle.dumps(symbols)) == symbols


def test_options():
    phonemizer = Phonemizer("en", word_boundaries=False, leading_sil=False)
    assert format(phonemizer.phonemize("Hi you")) == "hh ay1 y uw1 sil"
    assert repr(phonemizer) == "Phonemizer('en', word_boundaries=False, leading_sil=False)"


def test_batch(phonemizer):
    texts = TEXTS[phonemizer.language] * 5
    expected = [phonemizer.phonemize(text) for text in texts]
    assert phonemizer.phonemize_batch(texts) == expected
    assert phonemizer.phonemize_batch(texts, threads=3) == expected
    assert phonemizer.phonemize_batch([], threads=3) == []


def test_shared_between_threads(phonemizer):
    texts = TEXTS[phonemizer.language] * 5
    expected = [phonemizer.phonemize(text) for text in texts]
    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(phonemizer.phonemize, texts)) == expected


def test_odd_text(phonemizer):
    """Nothing here may raise, let alone crash the interpreter."""
    odd = ["\0", " \n\t", "😀👍🏽", "\u200b", "ａＢ１", "Ωмир안녕", "\U0010ffff", "'", "x" * 3000, "9" * 400, "好" * 3000]
    phonemizer.phonemize_batch(odd, threads=2)


def test_errors():
    with pytest.raises(ValueError, match="unknown language 'fr'"):
        Phonemizer("fr")
    phonemizer = Phonemizer("ja")
    with pytest.raises(ValueError, match="threads"):
        phonemizer.phonemize_batch(["雨"], threads=0)
    with pytest.raises(TypeError):
        phonemizer.phonemize(None)


def test_version():
    assert celosia.__version__


def test_warnings_go_to_logging(caplog):
    phonemizer = Phonemizer("en")
    phonemizer.phonemize_batch(["a жук plays"] * 8, threads=4)
    records = [r for r in caplog.records if r.name.startswith("celosia")]
    assert len(records) == 8
    assert all(r.levelname == "WARNING" and "жук" in r.getMessage() for r in records)
