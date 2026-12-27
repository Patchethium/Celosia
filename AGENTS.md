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
| Japanese, Mandarin | Not started |
| French, German | Only training configs in `train/`; no Rust frontend. dahlia doesn't use them |
| Python wrapper | Not started |
| Output in dahlia's format | Not started; see [what dahlia expects](#what-dahlia-expects) |

When a row changes, update the status table in `README.md` too.

## Commands

Run from the repository root unless noted. The default workspace members are `celosia` and `pack`.

```bash
cargo test -p celosia                               # integration tests and doctests
cargo test -p celosia --test test_en_words          # one test file
cargo test -p celosia --test test_en_words test_an  # one test
cargo test -p celosia --doc                         # doctests only
cargo clippy --all-targets
cargo fmt --all                                     # 2-space indent, from rustfmt.toml
typos                                               # spell check, configured in typos.toml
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

- `celosia/`: the library. `en/` is the English frontend; `g2p/` is a language-independent
  transformer, inference only, written on `ndarray`.
- `pack/`: a maintainer's command that builds the asset. It depends on `celosia` for the types it
  serializes.
- `train/`: PyTorch training of the g2p model.
- `examples/demo-en/`: an egui demo.

### English pipeline

`en::Phonemizer::phonemize_indices` (`celosia/src/en/phonemizer.rs`) does everything:

1. `Normalizer` (`celosia/src/en/normalizer.rs`) spells out numbers, money, dates, units and common
   abbreviations, see [Text normalization](#text-normalization).
2. `naive_split`: a regex tokenizer. It silently drops whatever it doesn't match: non-ASCII
   letters, `:`, `;`, quotes and brackets `[]`.
3. `PerceptronTagger` gives Penn Treebank tags.
4. Each word is looked up in this order: the homograph dictionary (`homo`: word -> POS -> phonemes,
   with `match_pos` mapping Penn tags to amepd's), the normal dictionary, the LRU cache, the
   g2p model. Only g2p results are cached.
5. `post_process`: "the" becomes `dh iy1` before a vowel.

The output has one inner `Vec` per token after normalization, with an **empty `Vec` for
punctuation**. The punctuation character itself is lost, so a caller can't tell `,` from `?`.
`phonemize` returns symbols, `phonemize_indices` ids. `phonemize` needs `&mut self`, because of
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
- For other languages, seen while trying it: German gives "ein und zwanzig" for 21 in three words,
  and Chinese reads a mobile number as one large number.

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

`celosia/src/en/data/en.pack.zst` (15 MB, committed) is a zstd-compressed `bitcode` serialization
of the `PhonemizerData` tuple: dictionaries, tagger and model weights.

- `bitcode` isn't self-describing. Changing the fields, their order or their types in anything
  reachable from `PhonemizerData` (including the structs in `g2p/model.rs`) breaks loading until
  the asset is rebuilt. bitcode also doesn't promise a stable format across major versions.
- Loading decompresses everything and takes about 0.17 s in a release build (measured), so keep
  one `Phonemizer` and reuse it.

To rebuild it, put `cmudict`, `averaged_perceptron_tagger.pickle` and **`g2p.npz`** in one
directory (`pack/README.md` says `en.npz`, but the code reads `g2p.npz`; it also calls the output
flag `--out`, which is really `--output`/`-o`):

```bash
cargo run --release -p pack -- --lang en --assets /path/to/assets --output celosia/src/en/data/en.pack.zst
```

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

- **Acronyms** without dots are read as words or guessed by g2p ("HTML", "FBI"), as is "Ph.D.".
- **A middle initial "I." is read as a numeral**: "Robert I. Bouck" becomes "Robert the first."
  (`zyphra-textnorm`).
- **Accented letters are lost**: "café naïve" becomes three fragments without them.
- **Characters outside the alphabet map to id 0 (`<pad>`)** in `char2idx`, instead of an error.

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

Differences from Celosia's English output:

- **`ax` and `axr` don't exist in dahlia's inventory**, which has CMUdict's 15 vowels. amepd uses
  both often. They need a mapping (`AH0` and `ER0` are the usual ones); this isn't decided.
- Celosia is lower case, with the stress inside the symbol.
- Celosia drops which punctuation mark it saw, which `sil` and the sentence marks depend on.
- dahlia's existing checkpoints were trained on g2p-en's or MFA's pronunciations. A different
  dictionary changes a model's input, so compare the two on real text before switching.

dahlia's model ids only ever grow, and belong to `data.PHONEMES` there. Exchange symbols, not
Celosia's own ids.

### Japanese and Mandarin

The original plan was `openjtalk-rs` for Japanese, and `jieba-rs`, CC-CEDICT and a CRF for Mandarin.
dahlia's experience since then:

- **Japanese**: dahlia derives everything from Open JTalk's full-context labels
  (`japanese_from_fullcontext`, `mora_is_high`), so any binding that produces those labels works.
- **Mandarin polyphones**: dahlia plans to replace g2pW, which gives Taiwanese readings and needs a
  607 MB download, with a fine-tuned g2pS plus CC-CEDICT for the characters it doesn't cover.
  Check dahlia's status before building the CRF.
- **Tone sandhi** is needed as well (`tone_sandhi`): training labels have tones as spoken.
- **CC-CEDICT is CC BY-SA 4.0**: keep it, or a table derived from it, in a file of its own with a
  notice, not merged into a pack with other data.

## Constraints on new work

- **The Python wrapper should be a separate workspace crate**, so that the desktop app doesn't pull
  in Python. PyO3 with maturin is the obvious choice; neither is set up yet.
- **`panic = "abort"` in the release profile would kill the Python process** on any panic,
  where PyO3 would otherwise raise an exception. Cargo ignores profiles
  in member crates, so the wrapper needs a custom profile in the root `Cargo.toml` or the setting
  has to go. In either case, bad input should come back as a `Result`: `Phonemizer::new` and
  the model code `unwrap` today.
- **The release profile optimizes for size** (`opt-level = "z"`), which suits the app but not
  labelling a corpus. Measure before choosing one for the wrapper.
- **Corpus labelling wants batches**: release the GIL and use one `Phonemizer` per thread, since
  `phonemize` takes `&mut self`. `ndarray`'s `rayon` and `matrixmultiply-threading` features are
  on, so watch for oversubscription with several worker processes.
- **The app must work offline**: no downloads on first use. Embedded assets add to the binary's
  size, so a new language's assets should be optional (a Cargo feature, or bytes passed to
  `Phonemizer::new`, which already accepts them).
