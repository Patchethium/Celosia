# Pack your Dictionary, G2P model and POS tagger

This crate help you pack the assets for `celosia`. Apparently each language needs a different set of assets.

There's usually no need to pack them yourself, this crate is here for the maintainers and a prof that a user can reproduce the same assets.

## English

English needs a dictionary from `amped`, a G2P model from the `g2p` sub crate and a POS tagger from the `nltk` python package.

### Dictionary

You can download the dictionary from [amepd's Github Page](https://github.com/rhdunn/amepd). Clone the repo and copy the `cmudict` file.

### G2P model

You can train the g2p model with [train](/train/README.md) python script, or download from releases.

### POS tagger

You can get the POS tagger from `nltk`'s [data](https://github.com/nltk/nltk_data), it's located at [here](https://github.com/nltk/nltk_data/blob/gh-pages/packages/taggers/averaged_perceptron_tagger_eng.zip). Be noted that we're using the "average**d** perceptron tagger", not the "average perceptron tagger".

### Pack

Put them in a directory, they should look like this:

```text
cmudict # the dictionary
g2p.npz # the G2P model
averaged_perceptron_tagger.pickle # the POS tagger
```

Then run:

```bash
cargo run --release -- --lang en --assets /path/to/your/directory
```

And you'll get a `en.pack.zst` file in the same directory, or you can specify it with `--output` or `-o`.

### N-gram model

This model tells acronyms from words. It is trained on the dictionary in `celosia`'s `en.pack.zst`, so it needs no other files. Run it from the root of the repository, after replacing that file:

```bash
cargo run --release -p pack -- --lang en-ngram --output celosia/src/en/data/ngram.pack.zst
```

## Japanese

UnImplemented

## Chinese

Mandarin needs these in one directory:

```text
cedict_ts.u8 # CC-CEDICT, from https://www.mdbg.net/chinese/dictionary?page=cc-cedict
model_pro_fp16.bin # g2pS-Pro's weights, fine-tuned in dahlia (runs/g2ps-finetune/model)
meta.pkl # its vocabulary and labels, from the same place
```

The output is a directory, which gets `cedict.tsv.zst` and `g2ps.pack.zst`:

```bash
cargo run --release -p pack -- --lang zh --assets /path/to/your/directory --output celosia/src/zh/data
```
