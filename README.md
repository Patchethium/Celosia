<div align="center">

# Celosia

**Fast and accurate phonemizer[^1], built in Rust**

</div>

`Celosia` (/siːˈloʊʃiə/ see-LOH-shee-ə) is a Rust crate that turns a sentence of natural language into its phoneme transcript automatically, with language-specific data (stress, accent and tones). It is meant as the text frontend of a text-to-speech system, both for local inference in desktop apps and, through [Python bindings](celosia-py), for preparing training data.

> [!NOTE]
> This is a dogfooding project: I write it for my own text-to-speech system, and that decides what goes into it. You are welcome to use it, but the interface and the phonemes may change without notice, and I may turn down feature requests. **Bug fixes and additions to the dictionaries are welcome**, see [Contributing](#contributing).

## Status

| Language | Phonemes | Status |
| --- | --- | --- |
| English | ARPAbet with stress (`amepd`) | Works |
| Japanese | romaji with pitch accent | Works, with the `ja` feature |
| Mandarin Chinese | pinyin with tones | Works, with the `zh` feature. English words in the text get English phonemes |
| French, German | `prosodylab` | G2P[^2] training only, no phonemizer yet |

The [Python bindings](celosia-py) cover all three languages that work.

## Usage

The crate isn't published yet, so depend on the repository (Rust 1.88 or newer):

```toml
[dependencies]
celosia = { git = "https://github.com/Patchethium/Celosia.git" }
```

```rust
use celosia::en::Phonemizer;

fn main() {
  // loading takes a while, so keep the instance and reuse it
  let mut phonemizer = Phonemizer::default();
  println!("{:?}", phonemizer.phonemize("Hello, world!"));
  // [["hh", "ax", "l", "ow1"], [], ["w", "er1", "l", "d"], []]
}
```

There is one list of phonemes per word, and an empty one per punctuation mark. `phonemize_symbols` returns a flat list with pauses and word boundaries instead, like the languages below. The dictionary and the models are embedded in the crate (about 6 MB), so nothing is downloaded at runtime.

Japanese needs the `ja` feature, which downloads its dictionary (17 MB) at build time and embeds it.
English words in the text are read in katakana by [e2k](https://github.com/Patchethium/e2k). It needs
Rust 1.90:

```rust
use celosia::ja::Phonemizer;

fn main() -> anyhow::Result<()> {
  let mut phonemizer = Phonemizer::new()?;
  for symbol in phonemizer.phonemize("今日は雨。")? {
    print!("{}:{} ", symbol.phoneme, symbol.label);
  }
  // sil:<none> ky:accent1 o:accent1 o:accent0 w:accent0 a:accent0 <wb>:<none> a:accent1 m:accent0 e:accent0 sil:<none>
  Ok(())
}
```

Letters and characters that the English and Mandarin phonemizers can't read are left out, with a warning through the [`log`](https://crates.io/crates/log) crate.

Mandarin needs the `zh` feature, and has the same interface: `celosia::zh::Phonemizer`. Its data
includes a table derived from CC-CEDICT, which is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), so an app that ships it has to credit
CC-CEDICT, see [third_party/cedict.txt](third_party/cedict.txt). English words in the text are read by
the English phonemizer, and `symbol.language` tells the two apart.

From Python, see [celosia-py](celosia-py) for how to build it. The wheel has all three languages:

```python
from celosia import Phonemizer

Phonemizer("en").phonemize("Hello, world!")
```

There is also a small [GUI demo](examples/demo-en): `cargo run -p demo-en --release`.

## Overview

This section briefly introduces the phonemization pipeline for each language.

#### English

1. Spell out numbers, dates, money and abbreviations with `zyphra-textnorm`, remove accents ("café"), and split the sentence into words and punctuation.
2. Read acronyms letter by letter, and look up the other words in `amepd` for spelling and stress.
3. For words that have multiple spellings, use the POS tag provided by `amepd` and an `Averaged Perceptron Tagger` to disambiguate them.
4. For OOV (out-of-vocabulary) words, predict the spelling with a g2p[^2] model.

#### Japanese

1. Retrieve the full context label from the text with `haqumei`, a Rust port of Open JTalk.
2. Read English words that its dictionary doesn't have with `e2k`.
3. Parse the context label, retrieve accent phrases and their mora boundary information.

#### Mandarin Chinese

1. Spell out numbers, dates, money and units with `zyphra-textnorm`.
2. Segment text with `jieba-rs` into words. Leave English words to the English pipeline.
3. Look up words in `CC-CEDICT` for pinyin and tones.
4. For characters that have multiple readings, use [g2pS](https://huggingface.co/baicai1145/g2pS), a small transformer, to disambiguate them.
5. Apply tone sandhi.

#### French & German (planned)

Thanks to the orthography, French & German generally don't have the disambiguation (i.e. one word, multiple spellings) problem that is commonly seen in the languages above.

1. Look up words in `prosodylab`'s dictionaries.
2. For OOVs, predict the spelling with a g2p[^2] model.

### G2P

The `G2P` model is a small seq2seq transformer, trained with PyTorch in [train](train/README.md) and run in Rust by [the g2p module](celosia/src/g2p).

## Development

```bash
# test
cargo test
cargo test -p celosia --features ja,zh
# benchmark
cargo bench -p celosia
# build
cargo build --release
```

- [celosia](celosia): the library
- [pack](pack/README.md): packs the dictionary, the POS tagger and the G2P model into the file embedded in the library
- [train](train/README.md): trains the G2P model
- [AGENTS.md](AGENTS.md): architecture, known bugs and conventions, for contributors and coding agents

## Contributing

- **Bug fixes**: welcome. For a wrong pronunciation, an issue with the text, what Celosia gives and what is right is enough.
- **Dictionary additions**: welcome, for words that are read wrong:
  - English: `EXCEPTIONS` in [acronym.rs](celosia/src/en/acronym.rs)
  - English words in Japanese: `EXCEPTIONS` in [english.rs](celosia/src/ja/english.rs)
  - Mandarin words with several readings: `PREFERRED` in [zh.rs](pack/src/zh.rs)
- **Features and new languages**: please open an issue first. I may not accept what I don't need myself, as I would have to maintain it.

## License

`Celosia` is dual-licensed under the [Apache License, Version 2.0](http://www.apache.org/licenses/LICENSE-2.0) or the [MIT license](http://opensource.org/licenses/MIT), at your option. This file may not be copied, modified, or distributed except according to those terms.

## About the name

Celosia<sup>[wikipedia](https://en.wikipedia.org/wiki/Celosia)</sup> is a small genus of edible and ornamental plants in the amaranth family, Amaranthaceae.

<p><a href="https://commons.wikimedia.org/wiki/File:Celosia.JPG#/media/File:Celosia.JPG"><img src="https://upload.wikimedia.org/wikipedia/commons/5/54/Celosia.JPG" alt="Celosia.JPG"></a><br>By <a href="//commons.wikimedia.org/wiki/User:Hariya1234" title="User:Hariya1234">Hariya1234</a> - <span class="int-own-work" lang="en">Own work</span>, <a href="https://creativecommons.org/licenses/by-sa/3.0" title="Creative Commons Attribution-Share Alike 3.0">CC BY-SA 3.0</a>, <a href="https://commons.wikimedia.org/w/index.php?curid=15904310">Link</a></p>

## Credits

The dictionaries and models have licences of their own, which can be referred at [third_party/README.md](third_party/README.md).

[^1]: `Phonemize` here refers to the procedure of transforming one or more word(s) into a phoneme sequence:  
"hello, world" -> "hh ax l ow1", "", "w er1 l d" # Yes  
"world" -> "w er1 l d" # Yes

[^2]: `G2P`/`g2p` here refers to the procedure of transforming one single word into a phoneme sequence:  
"hello, world" -> "hh ax l ow1", "", "w er1 l d" # No  
"world" -> "w er1 l d" # Yes
