use std::collections::{BTreeMap, HashSet};
use std::fs;

use anyhow::Result;
use celosia::en::ngram::{is_start, pack_gram, word_symbols, NGram, NGramLevel, NGRAM_ORDER};
use celosia::en::{parse_data, PHONEMIZER_DATA};

/// The share of ordinary words that may score below the threshold.
const MISSED: f64 = 0.01;
/// One word out of this many is held out to find the threshold.
const HELD_OUT: usize = 10;

/// Trains the n-gram model on the words of the dictionary that `celosia` embeds.
pub fn pack_ngram(output: &str) -> Result<()> {
  let ((normal, homo), _, _) = parse_data(PHONEMIZER_DATA)?;
  let mut words: Vec<&str> = normal
    .keys()
    .chain(homo.keys())
    .map(|w| w.as_str())
    .collect();
  words.retain(|w| w.bytes().all(|b| b.is_ascii_alphabetic()));
  words.sort();
  words.dedup();

  let is_held_out = |i: usize| i.is_multiple_of(HELD_OUT);
  let pick = |held_out: bool| -> Vec<&str> {
    let words = words.iter().enumerate();
    words
      .filter(|(i, _)| is_held_out(*i) == held_out)
      .map(|(_, w)| *w)
      .collect()
  };
  let model = train(&pick(false));
  // shorter words are never asked about
  let held_out = pick(true).into_iter().filter(|w| w.len() > 3);
  let mut scores: Vec<f64> = held_out.map(|w| model.score(w)).collect();
  scores.sort_by(f64::total_cmp);
  let threshold = scores[(scores.len() as f64 * MISSED) as usize];

  let model = NGram {
    threshold,
    ..train(&words)
  };
  let bytes = zstd::encode_all(&bitcode::serialize(&model)?[..], 19)?;
  println!(
    "{} words, threshold {threshold:.3}, {} bytes",
    words.len(),
    bytes.len()
  );
  fs::write(output, bytes)?;
  Ok(())
}

fn train(words: &[&str]) -> NGram {
  let mut counts = vec![BTreeMap::<u32, u32>::new(); NGRAM_ORDER];
  // the longer grams that have been seen, to count what comes before the shorter ones
  let mut seen = vec![HashSet::new(); NGRAM_ORDER + 1];
  for word in words {
    let symbols = word_symbols(word).unwrap();
    for i in 1..symbols.len() {
      for k in 1..=NGRAM_ORDER.min(i + 1) {
        let gram = &symbols[i + 1 - k..=i];
        // shorter grams count the distinct symbols before them, except at the start of a word
        if k == NGRAM_ORDER
          || is_start(gram[0])
          || seen[k + 1].insert(pack_gram(&symbols[i - k..=i]))
        {
          *counts[k - 1].entry(pack_gram(gram)).or_default() += 1;
        }
      }
    }
  }
  let level = |counts: BTreeMap<u32, u32>| {
    let with_count = |n: u32| counts.values().filter(|c| **c == n).count() as f64;
    let (once, twice) = (with_count(1), with_count(2));
    NGramLevel {
      discount: if once + twice > 0.0 {
        once / (once + 2.0 * twice)
      } else {
        0.5
      },
      grams: counts.keys().copied().collect(),
      counts: counts.values().copied().collect(),
    }
  };
  NGram {
    levels: counts.into_iter().map(level).collect(),
    threshold: 0.0,
  }
}
