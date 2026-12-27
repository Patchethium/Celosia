//! A character n-gram model of how English words are spelled, to tell unknown words ("COVID") from
//! acronyms ("USDA"). `pack` trains it on the dictionary.

use std::io::Read;

use anyhow::Result;
use serde::{Deserialize, Serialize};

pub static NGRAM_DATA: &[u8] = include_bytes!("data/ngram.pack.zst");

/// The length of the longest grams.
pub const NGRAM_ORDER: usize = 5;

/// `a` to `z`, and the end of a word.
const VOCABULARY: f64 = 27.0;
const START: u32 = 27;
const END: u32 = 28;
const SYMBOL_BITS: u32 = 5;

/// All grams of one length.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NGramLevel {
  pub discount: f64,
  /// Sorted, with the symbols packed by [`pack_gram`]. So those that share all but the last symbol are
  /// next to each other.
  pub grams: Vec<u32>,
  pub counts: Vec<u32>,
}

/// An interpolated Kneser-Ney model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NGram {
  /// By length, from 1 to [`NGRAM_ORDER`].
  pub levels: Vec<NGramLevel>,
  /// Words that score higher look like English.
  pub threshold: f64,
}

/// The symbols of a word with its start and end. `None` if it has anything but ASCII letters.
pub fn word_symbols(word: &str) -> Option<Vec<u32>> {
  let letters = word.bytes().map(|b| match b.to_ascii_lowercase() {
    b @ b'a'..=b'z' => Some((b - b'a' + 1) as u32),
    _ => None,
  });
  [Some(START)]
    .into_iter()
    .chain(letters)
    .chain([Some(END)])
    .collect()
}

pub fn is_start(symbol: u32) -> bool {
  symbol == START
}

pub fn pack_gram(symbols: &[u32]) -> u32 {
  symbols.iter().fold(0, |acc, s| acc << SYMBOL_BITS | s)
}

impl NGram {
  pub fn load(data: &[u8]) -> Result<Self> {
    let mut buffer = Vec::new();
    zstd::Decoder::new(data)?.read_to_end(&mut buffer)?;
    Ok(bitcode::deserialize(&buffer)?)
  }

  /// The mean log probability of the letters and the end of `word`.
  pub fn score(&self, word: &str) -> f64 {
    let Some(symbols) = word_symbols(word) else {
      return f64::NEG_INFINITY;
    };
    let total: f64 = (1..symbols.len())
      .map(|i| {
        self
          .probability(&symbols[(i + 1).saturating_sub(NGRAM_ORDER)..=i])
          .ln()
      })
      .sum();
    total / (symbols.len() - 1) as f64
  }

  /// Whether `word` is spelled like an English word.
  pub fn is_word_like(&self, word: &str) -> bool {
    self.score(word) > self.threshold
  }

  /// The probability of the last symbol after the others, of which there are fewer than [`NGRAM_ORDER`].
  fn probability(&self, symbols: &[u32]) -> f64 {
    let mut p = 1.0 / VOCABULARY;
    for (k, level) in self.levels[..symbols.len()].iter().enumerate() {
      let gram = pack_gram(&symbols[symbols.len() - 1 - k..]);
      let first = gram >> SYMBOL_BITS << SYMBOL_BITS;
      let start = level.grams.partition_point(|g| *g < first);
      let len = level.grams[start..].partition_point(|g| *g < first + (1 << SYMBOL_BITS));
      if len == 0 {
        continue;
      }
      let range = start..start + len;
      let total = level.counts[range.clone()].iter().sum::<u32>() as f64;
      let count = match level.grams[range.clone()].binary_search(&gram) {
        Ok(i) => level.counts[range][i] as f64,
        Err(_) => 0.0,
      };
      p = (count - level.discount).max(0.0) / total + level.discount * len as f64 / total * p;
    }
    p
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_is_word_like() {
    let ngram = NGram::load(NGRAM_DATA).unwrap();
    for word in ["hello", "covid", "UNICEF", "jambalaya", "kubernetes"] {
      assert!(ngram.is_word_like(word), "{word}");
    }
    for word in ["usda", "NAACP", "espn", "oecd", "xkcd", "it's", ""] {
      assert!(!ngram.is_word_like(word), "{word}");
    }
  }

  #[test]
  fn test_probabilities_sum_to_one() {
    let ngram = NGram::load(NGRAM_DATA).unwrap();
    for history in ["", "q", "the", "zzx"] {
      let symbols = word_symbols(history).unwrap();
      let history = &symbols[..symbols.len() - 1];
      let sum: f64 = (1..=26)
        .chain([END])
        .map(|s| ngram.probability(&[history, &[s]].concat()))
        .sum();
      assert!((sum - 1.0).abs() < 1e-9, "{sum}");
    }
  }
}
