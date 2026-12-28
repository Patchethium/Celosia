# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

Celosia is a Rust-first phonemizer: a sentence of text in, phonemes with stress, accent or tone
out. It was left half-finished and is being resumed (December 2026) as the text frontend of
[dahlia](#dahlia-the-consumer), a trilingual (English, Japanese, Mandarin) TTS system in JAX,
usually checked out next to this repository at `../dahlia`. It has two consumers:

1. **dahlia's desktop app**, for local inference: the Rust crate, linked directly.
2. **dahlia's training**, on remote machines: phoneme generation for corpora, through a
   **Python wrapper**.

Both must give identical phonemes for the same text, or a model is run on input it wasn't trained
on. So language logic belongs in the Rust core, and the wrapper only converts types.

"Phonemize" here means a whole sentence; "g2p" means one word, by the neural model.

## Current state

| Part | State |
|---|---|
| English | Works end to end, with the [bugs below](#known-bugs) |
| Japanese | Works, behind the `ja` feature, English words included. In dahlia's format |
| Mandarin | Works, behind the `zh` feature, English words included. In dahlia's format, but English in Celosia's |
| French, German | Only training configs in `train/`; no Rust frontend. dahlia doesn't use them |
| Python wrapper | Works, in `celosia-py/`. dahlia doesn't use it yet |

When a row changes, update the status table in `README.md` too.

## Commands

Run from the repository root unless noted. The default workspace members are `celosia` and `pack`.

```bash
cargo test -p celosia                               # integration tests and doctests
cargo test -p celosia --test test_en_words          # one test file
cargo test -p celosia --test test_en_words test_an  # one test
cargo test -p celosia --doc                         # doctests only
cargo test -p celosia --features ja --test test_ja   # Japanese; not in the tests above
cargo test -p celosia --features zh --lib --test test_zh --test test_zh_warnings  # Mandarin; same
cargo clippy --all-targets --features celosia/ja,celosia/zh
cargo fmt --all                                     # 2-space indent, from rustfmt.toml
typos                                               # spell check, configured in typos.toml
cd celosia-py && maturin develop && pytest           # Python wrapper, in a virtual environment
cargo bench -p celosia -- phonemize_oov             # criterion; the argument filters by name
cargo run -p demo-en --release                      # egui demo; not a default member
```

At the last check (Rust 1.98) all tests passed and `typos` was clean, but `cargo fmt --check`
reported diffs (import order, among others) and clippy about 20 style warnings in `celosia`. Keep a
repository-wide reformat out of functional changes.

- `Cargo.lock` is gitignored, so a fresh clone resolves the newest compatible dependencies. That
  matters for [the asset](#the-asset-pack).
- There is no CI.

## Architecture

```
train/ (PyTorch) ─► .pth ─► export.py ─► g2p.npz ─┐
amepd `cmudict` ──────────────────────────────────┼─► pack/ ─► en.pack.zst ─► include_bytes! in celosia/
NLTK perceptron tagger (.pickle) ─────────────────┘
```

- `celosia/`: the library. `en/`, `ja/` and `zh/` are the frontends; `g2p/` is a language-independent
  transformer, inference only, written on `ndarray`.
- `celosia-py/`: the [Python wrapper](#python-wrapper). Not a default member, as it needs Python.
- `pack/`: a maintainer's command that builds the asset. It depends on `celosia` for the types it
  serializes.
- `train/`: PyTorch training of the g2p model.
- `examples/demo-en/`: an egui demo.

### English pipeline

`en::Phonemizer::phonemize_indices` (`celosia/src/en/phonemizer.rs`) does everything:

1. `Normalizer` (`celosia/src/en/normalizer.rs`) spells out numbers, money, dates, units and common
   abbreviations, see [Text normalization](#text-normalization).
2. `naive_split`: a regex tokenizer. It drops whatever it doesn't match: `:`, `;`, quotes and brackets
   `[]` silently, and non-ASCII letters with a warning ("д", since `remove_accents` in the normalizer has
   made "é", "ř" and "ł" ASCII). Warnings go through the `log` crate, so an app only sees them if it sets up a logger.
3. `PerceptronTagger` gives Penn Treebank tags.
4. Acronyms are read letter by letter, see [Acronyms](#acronyms).
5. Each other word is looked up in this order: the homograph dictionary (`homo`: word -> POS -> phonemes,
   with `match_pos` mapping Penn tags to amepd's), the normal dictionary, the LRU cache, the
   g2p model. Only g2p results are cached.
6. `post_process`: "the" becomes `dh iy1` before a vowel.

The output has one inner `Vec` per token after normalization, with an **empty `Vec` for
punctuation**. The punctuation character itself is lost, so a caller can't tell `,` from `?`.
`phonemize` returns symbols, `phonemize_indices` ids.

`phonemize_symbols` gives what the other languages do: a flat list of `Symbol`s, with a `sil` for each pause
and `<wb>`s. The stress stays in the phoneme (`ey1`). Pauses are `, . ? !`, and `; :`, dashes and ellipses,
which it turns into commas after the normalization. The Python wrapper uses this one. `phonemize` needs `&mut self`, because of
the cache.

### Text normalization

The grammar is the `zyphra-textnorm` crate, chosen in December 2026 over writing our own: it is made
for TTS, needs no downloads, and also covers dahlia's Japanese and Mandarin, and German and French
(one Cargo feature per language, so enable only what a frontend uses). `num2words` has no German,
and `num2words2-core` is LGPL.

- **The version is pinned exactly.** A new version can read the same text differently, which
  changes the phonemes a model gets. After changing it, compare the output on a corpus.
- `Normalizer` works around what hurts the dictionary lookup: it separates dotted letters ("U.S." is
  otherwise joined to "US" and read as "us") and AM/PM, and reads out one by one the digits of
  a sentence that the grammar gives up on.
- It added about 7 MB to a release binary, and it needs Rust 1.88. Its tables are built on the first
  call, which takes about 0.3 s; an app can hide that by phonemizing something at startup.
- Checked on 2,184 LJSpeech sentences against the hand-written number code it replaced: the 1,779
  without numbers, abbreviations or `--` kept exactly the same phonemes.
- For other languages, seen while trying it: German gives "ein und zwanzig" for 21 in three words.

### Acronyms

`celosia/src/en/acronym.rs` decides, and `Phonemizer::read_word` acts on it. The dictionary has the
acronyms that are read as words ("NASA") and almost none of the others, so what isn't in it and looks
like an acronym is spelled out, as one word: any three letters, words without a vowel, and words in
capitals that the n-gram model finds unlike English.

- `EXCEPTIONS` has whole words with their phonemes, for what neither the rules nor g2p read right
  ("JSON", "IEEE"). `ALWAYS_SPELLED` and `SPELLED_IN_CAPITALS` are for acronyms that look like words.
- **The n-gram model** (`celosia/src/en/ngram.rs`, `data/ngram.pack.zst`, 0.4 MB) is `../e2k`'s Kneser-Ney
  model of order 5, trained on amepd by `pack/src/ngram.rs`. Its threshold keeps 99% of held-out words. It
  is only asked about unknown words of four letters or more in capitals.
  - It replaced a rule about runs of consonants in December 2026: it spells out 92% of 40 acronyms
    listed by hand ("USDA"), where the rule had 75%, and keeps 90% of CMUdict's words that amepd lacks,
    against 73%. It is worse for acronyms said as words ("GITMO", 67% against 95% of 21): put those in
    `EXCEPTIONS`.
  - `e2k` puts an SVM over the scores of orders 1 to 5. Left out here: on 856 words in capitals from UniDic
    it added 0.005 to the AUC, which is within the error. It helps with two or three letters, where the
    rules decide here.
  - Acronyms that look like words may be read as words, also where people spell them ("RAG"). That is
    intended.
  - It loads in 5 ms, since the grams are sorted integers. `e2k`'s own takes 0.2 s, for its JSON.
- "US" and "IT" are spelled out in capitals, unless a neighbor is an ordinary word in capitals ("JOIN US NOW").
- Unknown words are split at their capitals ("MySQL") and before `'s`, so that the parts can be looked up.
- Of LJSpeech's 13,100 sentences, 300 changed: nearly all are FBI, PRS, CIA and possessives.

### Japanese pipeline

`ja::Phonemizer` (`celosia/src/ja/phonemizer.rs`) is behind the `ja` Cargo feature, off by default.
[`haqumei`](https://crates.io/crates/haqumei) (Apache-2.0), a pure Rust Open JTalk with
pyopenjtalk-plus's dictionary, does the reading and the accents and returns full-context labels.
`from_fullcontext` turns them into symbols.

- It is a port of dahlia's `japanese_from_fullcontext`, and returns dahlia's format directly: a flat
  list of `Symbol`s (`celosia/src/symbol.rs`) with `sil` and `<wb>`. On the 9,600 sentences of JSUT
  basic5000 and ROHAN4600, both gave exactly the same output from the same labels. Change them
  together.
- `haqumei` is pinned exactly, for the same reason as `zyphra-textnorm`.
- Its build script downloads the 17 MB dictionary to the user's cache directory (network needed for the
  first build), and embeds it in the binary. `Phonemizer::new` unpacks it to 108 MB in the same
  place on first use; `Phonemizer::from_dictionary` reads an unpacked one and writes nothing.
- `haqumei`'s `inference` feature, which reads English words in Japanese text, is off because it brings
  in ONNX Runtime. `e2k` does that instead, see below.
- The `ja` feature needs a newer Rust than `rust-version` says: 1.90, for `haqumei`'s dependencies.

#### English words in Japanese text

`EnglishReader` (`celosia/src/ja/english.rs`) reads the words that Open JTalk's dictionary doesn't
have, with [`e2k`](https://github.com/Patchethium/e2k)'s turbo model: "Rust" is ラスト. pyopenjtalk
and dahlia spell them out (アールユーエスティー), so here the two differ on purpose.

- It runs as `haqumei`'s morpheme filter, before the accent phrases are made, so that particles join
  the word as usual. It is only set for texts with two Latin letters in a row: the filter makes
  haqumei take another path. Texts without them are unaffected (checked on the 9,600 sentences above).
- In order: the dictionary's own words are left alone ("Apple", "HTML"), then `EXCEPTIONS`, then each
  part of a CamelCase word is either read by the model or spelled out. Capitals of up to three letters
  are always spelled out, and `e2k`'s n-gram model decides for the rest. It takes some words for
  acronyms ("github"); add those, and words that the model gets wrong, to `EXCEPTIONS`.
- The accent comes from `e2k`'s predictor, moved off `ー`, `ン` and `ッ`, where it can't be.
- `e2k` was chosen in December 2026 over VOICEVOX's kanalizer (whose weights haqumei also has, as
  ONNX): 68.0% against 58.8% exact on 17,621 UniDic loanwords, and 40.6% against 32.0% on the 5,696
  that neither was trained on.
- It is a git dependency, pinned to a tag. The `e2k` on crates.io is someone else's old port.
- It loads on the first text with an English word, which takes 0.3 s, almost all for the n-gram model.

### Mandarin pipeline

`zh::Phonemizer` (`celosia/src/zh/phonemizer.rs`) is behind the `zh` Cargo feature, off by default. It
works offline, and returns dahlia's format as the Japanese one does.

1. `zh::Normalizer`: `zyphra-textnorm`, plus phone numbers and codes, which it would read as one
   large number, and numbers after letters ("GPT-4" isn't "GPT minus 4").
2. `Lexicon::simplify` turns traditional characters into simplified ones.
3. `jieba-rs` splits the text into words. It is pinned exactly, because the words decide the tone
   sandhi and the `<wb>`s. On 20,600 sentences it gave the same words as dahlia's Python jieba.
4. `PolyphoneModel` reads the 623 characters that it knows, and CC-CEDICT the others. The model comes
   first: where they differed on hand-judged text, it was right more often (54 against 48 of 64).
   A jieba word that isn't in CC-CEDICT is split into as few of its words as possible.
5. `apply_tone_sandhi`, on each stretch between pauses.

- **The polyphone model** (`celosia/src/zh/polyphone.rs`) is g2pS-Pro, fine-tuned by dahlia
  (`../dahlia/runs/g2ps-finetune/`, with its error rates). It is a port of the NumPy runtime there, and gave
  the same reading at all 11,099 polyphones of 2,600 sentences. That and the error rates below were measured
  before its weights were stored as [int8](#the-asset-pack).
  - It takes the words around a character as input. The original's lexicon says nothing about its
    source, so CC-CEDICT is used in its place, which costs next to nothing: 33 errors instead of 31 on
    372 hard positions, 98.75% instead of 98.87% on CPP.
  - It needs the punctuation at the end of a sentence, and takes up to 128 characters.
- **Tone sandhi** is dahlia's `tone_sandhi`, except for 一 before 百, 千, 万 and 亿 (`yi4 bai3`), in
  一点五, 一月 and 一号, and at the end of words like 统一, and for 哪里 and 小姐. Those follow what
  AISHELL-3's speakers say. Change the two together.
- Accents are removed from Latin letters before the English is looked for ("café"). Letters and characters that
  still have no reading ("д", rare hanzi) are left out with a warning, as in English.
- **English words and letters** (`celosia/src/zh/english.rs`) go to `en::Phonemizer`, which is loaded on
  the first text that has some. They come back as Celosia's own symbols (`ey1`, without a label), and
  `Symbol::language` tells them from Mandarin ones: `k` is in both.
  - dahlia is to give these symbols the English language embedding. The user chose that by ear in December
    2026, on dahlia's `marks` model without retraining. The Mandarin embedding on English phonemes, pinyin
    approximations and mixes of the two embeddings were all worse. dahlia doesn't support it yet.
  - A `sil` or `<wb>` is English only between two English words, or if the whole text is.
  - Letters keep their English names: no "达不溜" for W.
  - Numbers next to English are read in Mandarin: "iPhone 15" ends in 十五, and "MP3" in 三.
  - Known and left alone: it sounds too native, and `EY` ("A股") starts like `IY` in Mandarin sentences.
    That is the model's doing, not the phonemes'.
- For words with several readings in CC-CEDICT, `PREFERRED` in `pack/src/zh.rs` picks one by hand.
- Loading takes 0.3 s, and a sentence about 3 ms, in a release build with `opt-level = 3`.

### Python wrapper

`celosia-py/` is a PyO3 crate built with maturin, with one abi3 wheel for Python 3.10 and newer. It has all three
languages: `Phonemizer(language).phonemize(text)`, and `phonemize_batch(texts, threads=...)` for a corpus.
It only converts types. On 14,590 sentences it gave exactly what Rust gives.

- **It has its own profile**, `python` in the root `Cargo.toml` (`pyproject.toml` selects it): `opt-level = 3`,
  and `panic = "unwind"`, because `release` would kill the interpreter on a panic. A panic becomes a
  `RuntimeError`, and the frontend that panicked is dropped.
- **Threads**: each has its own frontend, as `phonemize` takes `&mut self`. English and Mandarin ones are clones
  that share their models (`Arc`), so that 16 threads take 0.3 GB instead of 1.5 GB. The GIL is released.
- Sentences per second on 8 cores (Ryzen 5800H), with 1 and 8 threads: English 240 and 990, Mandarin 280 and
  1,660, Japanese 7,500 and 38,000. More threads than cores are slower.
- `ndarray`'s own threads are off: they didn't speed up one text, and cost Mandarin almost half its speed with 8
  threads.
- English keeps the g2p results of 65,536 words per thread instead of 128, as a corpus repeats them.
- Warnings of the Rust crates go to Python's `logging` (`pyo3-log`), which prints them to stderr by default.
- Equal symbols are the same Python object, so a corpus takes little memory.
- Sentence marks (`?`, `!`, `.` before the last `sil`) are left to dahlia, which gets them from the text.
- The wheel is 40 MB, of which 17 MB are the Japanese dictionary. It includes `third_party/`, since CC-CEDICT has to
  be credited, through symbolic links in `celosia-py/`. The licences of the Rust crates aren't in it.

### Ids and their offsets

The order of `EN_PHONEME` and `EN_ALPHABET` (`celosia/src/en/constant.rs`) is part of the asset
format: ids are baked into the packed dictionary and the model's embeddings.

- It must match `phonemes` and `alphabets` in `train/config/en.yaml`. Nothing checks this.
- Dictionary ids and public phoneme ids start at 0. The model's ids are shifted by `SPECIAL_LEN`
  (3: `<pad>`, `<sos>`, `<eos>`). `G2P::inference` takes shifted character ids, adds
  `<sos>`/`<eos>` itself and returns unshifted phoneme ids.
- `post_process` hardcodes ids 23 and 40 (`dh`, `iy1`).
- Changing either list means retraining the model and repacking the asset.

### The g2p model

A 2+2-layer post-norm transformer (width 256, 4 heads) with a learned relative position bias
(`Beta`) in place of position embeddings. `celosia/src/g2p/model.rs` mirrors `train/model.py` by
hand, and `pack/src/g2p.rs` maps PyTorch parameter names onto it, with the layer and head counts as
constants. An architecture change has to be made in all three, plus the config.

Decoding is greedy with a causal mask, up to `MAX_LEN` = 32 tokens, and recomputes the whole prefix
at each step (no KV cache).

### The asset pack

`celosia/src/en/data/en.pack.zst` (6 MB, committed) is a zstd-compressed `bitcode` serialization
of the `PhonemizerData` tuple: dictionaries, tagger and model weights.

- `bitcode` isn't self-describing. Changing the fields, their order or their types in anything
  reachable from `PhonemizerData` (including the structs in `g2p/model.rs`) breaks loading until
  the asset is rebuilt. bitcode also doesn't promise a stable format across major versions.
- **The weight matrices are stored as int8**, with a scale per row (`celosia/src/quantized.rs`), here and in
  the Mandarin model. They are `f32` again after loading, so speed and memory don't change. Vectors stay `f32`.
  - It took 13 MB off the wheel. Of 6,000 English sentences 6 changed, and of 5,590 Mandarin ones 10, for
    better and worse. On 5,306 dictionary words the g2p model's error rate stayed at 3.2%.
  - int4 would save another 1.8 MB for English, but changed 5% of the words instead of 0.15%.
- Loading decompresses everything and takes about 0.17 s in a release build (measured), so keep
  one `Phonemizer` and reuse it.

To rebuild it, put `cmudict`, `averaged_perceptron_tagger.pickle` and **`g2p.npz`** in one
directory:

```bash
cargo run --release -p pack -- --lang en --assets /path/to/assets --output celosia/src/en/data/en.pack.zst
```

The n-gram model for acronyms is made from the dictionary in `en.pack.zst`, so rebuild it after that:

```bash
cargo run --release -p pack -- --lang en-ngram --output celosia/src/en/data/ngram.pack.zst
```

The Mandarin assets are two files in `celosia/src/zh/data/`, made with `--lang zh` and a directory as the
output. **CC-CEDICT is CC BY-SA 4.0**, so what is derived from it stays in a file of its own
(`cedict.tsv.zst`, text with a notice at the top), apart from the model (`g2ps.pack.zst`).

Sources for the inputs are in `pack/README.md`. The `.npz` isn't in the repository. If you add an
asset, add its licence to `third_party/`.

### Training the g2p model

Run from `train/`; its scripts use relative paths. `train/README.md` has the dictionary downloads.

```bash
pip install -r requirements.txt    # pins torch 2.2.1; train.py also needs tensorboard, which isn't listed
python preprocess.py en            # data/en.dict -> train/valid/test splits
python train.py en                 # checkpoints every 5 epochs in ckpt/
python eval.py en ckpt/en-epoch-50.pth
python export.py ckpt/en-epoch-50.pth /path/to/assets/g2p.npz
```

The error rates in `train/README.md` were measured before inference had a causal mask, so rerun
`eval.py` before comparing with them.

`dict_process.py` writes JSON dictionaries from before `pack` existed; nothing reads them now.

## Known bugs

All were reproduced in December 2026, and no test covers them. Remove an entry when it is fixed,
and add a regression test with the fix.

- **A middle initial "I." is read as a numeral**: "Robert I. Bouck" becomes "Robert the first."
  (`zyphra-textnorm`).

## dahlia, the consumer

Celosia is meant to replace what `../dahlia/text.py` does with g2p-en, pyopenjtalk-plus, jieba and
g2pW. That file is the reference for behavior, and "Text frontend" in `../dahlia/AGENTS.md` has the
reasons and the measurements. dahlia moves quickly, so read both before designing an interface
rather than relying on the summary here.

### What dahlia expects

`text_to_symbols(text, language)` returns a flat list of `(symbol, label)` pairs, and
`symbols_to_ids` maps them onto the model's ids. The symbols are kept readable so that users can
correct a pronunciation by hand.

| Language | Symbols | Label |
|---|---|---|
| `en` | upper-case ARPAbet without stress (`AH`) | `stress0`-`stress2`, on vowels |
| `ja` | Open JTalk romaji (`ky`, `N`, `cl`, devoiced `U`) | `accent0`/`accent1`: the mora's low or high pitch |
| `zh` | pinyin initials and finals, `y`/`w` folded in, `rr` for erhua | `tone1`-`tone5`, on finals |

Shared symbols: `sil` for a pause (one per run of pause punctuation, always one at the end, one at
the start with `leading_sil`), and `<wb>` between words (accent phrases in Japanese) that no pause
separates. Both are never adjacent. Models trained with sentence marks also want the final `?`,
`!` or `.` before the last `sil`.

Differences from Celosia's English output. **dahlia will move to Celosia's symbols**, not the other way
around (decided in December 2026), so don't convert to its current format here:

- **`ax` and `axr` don't exist in dahlia's inventory**, which has CMUdict's 15 vowels. Celosia keeps them,
  because they are finer than CMUdict.
- Celosia is lower case, with the stress inside the symbol.
- dahlia's existing checkpoints were trained on g2p-en's or MFA's pronunciations. A different
  dictionary changes a model's input, so compare the two on real text before switching.

dahlia's model ids only ever grow, and belong to `data.PHONEMES` there. Exchange symbols, not
Celosia's own ids.

### Japanese and Mandarin

How they compare with dahlia's own frontends:

- **Japanese** is done, see [Japanese pipeline](#japanese-pipeline). `haqumei` was compared with
  dahlia's pyopenjtalk-plus 0.4.1.post10 in December 2026:

  | | pyopenjtalk-plus | haqumei |
  |---|---|---|
  | JSUT basic5000, phoneme error rate against `jsut-label` | 1.10% | 1.12% |
  | Same, phonemes with the wrong pitch (where both have the right phonemes) | 9.5% | 9.8% |
  | ROHAN4600, phoneme error rate against its readings | 0.64% | 0.61% |

  - On JSUT, 88% of sentences come out identical, and 98% have the same phonemes. Most of the rest
    move the accent nucleus in verbs ending in ない or させる.
  - Keep its default accent options: turning off `retreat_acc_nuc`, `modify_acc_after_chaining` or
    `split_prefix_accent_phrase` moved it further from both.
  - So a model trained on pyopenjtalk-plus's labels gets slightly different input. Label new training
    data with Celosia instead.
  - Both give `fy` for フュ, which isn't in dahlia's inventory, so dahlia's own parser raises an error
    ("フュージョン"). Celosia keeps returning `fy`; adding it to dahlia is planned there.
- **Mandarin** is done too, see [Mandarin pipeline](#mandarin-pipeline). dahlia still uses g2pW (607 MB,
  Taiwanese readings) and has no text normalization.

## Constraints on new work

- Bad input should come back as a `Result`. The English frontend and the model code still `unwrap`, though
  random text hasn't made any of them panic.
- **The app must work offline**: no downloads on first use. Embedded assets add to the binary's
  size, so a new language's assets should be optional (a Cargo feature, or bytes passed to
  `Phonemizer::new`, which already accepts them).
