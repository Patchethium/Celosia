use std::collections::HashMap;
use std::io::Read;

use anyhow::{Context, Result};

/// The words and readings of CC-CEDICT, made by `pack`.
///
/// Its licence is CC BY-SA 4.0, so it is a file of its own, apart from the other data. After
/// a notice in lines that start with `#`, each line is either
/// - a word in simplified characters, and its readings, the usual one first: `地方\tdi4 fang5\tdi4
///   fang1`
/// - a traditional character, or a word that can't be converted by character, and its simplified
///   form: `=們\t们`, `=乾淨\t干净`
pub(crate) struct Lexicon {
  /// Each has one or more readings of one syllable per character, one after another.
  words: HashMap<Box<str>, Box<[u16]>>,
  syllables: Vec<String>,
  simplified: HashMap<Box<str>, Box<str>>,
}

impl Lexicon {
  /// The longest word that's looked up, in characters.
  const MAX_LEN: usize = 8;

  pub fn new(compressed: &[u8]) -> Result<Self> {
    let mut text = String::new();
    zstd::Decoder::new(compressed)?.read_to_string(&mut text)?;
    let mut ids = HashMap::new();
    let mut lexicon = Self {
      words: HashMap::new(),
      syllables: Vec::new(),
      simplified: HashMap::new(),
    };
    for line in text.lines().filter(|l| !l.starts_with('#')) {
      let (word, readings) = line.split_once('\t').context("bad line in the lexicon")?;
      if let Some(traditional) = word.strip_prefix('=') {
        lexicon
          .simplified
          .insert(traditional.into(), readings.into());
        continue;
      }
      let readings = readings
        .split(['\t', ' '])
        .map(|s| {
          *ids.entry(s).or_insert_with(|| {
            lexicon.syllables.push(s.to_string());
            lexicon.syllables.len() as u16 - 1
          })
        })
        .collect();
      lexicon.words.insert(word.into(), readings);
    }
    Ok(lexicon)
  }

  #[cfg(test)]
  pub fn syllables(&self) -> impl Iterator<Item = &str> {
    self.syllables.iter().map(String::as_str)
  }

  /// Turns traditional characters into simplified ones, one for one.
  pub fn simplify(&self, text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    while out.len() < text.len() {
      let rest = &text[out.len()..];
      let found = (1..=Self::MAX_LEN.min(rest.len()))
        .rev()
        .find_map(|len| self.simplified.get(&*to_string(&rest[..len])));
      match found {
        Some(simplified) => out.extend(simplified.chars()),
        None => out.push(rest[0]),
      }
    }
    out
  }

  /// The readings of a word, one syllable per character.
  pub fn readings(&self, word: &str) -> Option<impl Iterator<Item = Vec<&str>>> {
    let len = word.chars().count();
    self.words.get(word).map(move |ids| {
      ids.chunks(len).map(|r| {
        r.iter()
          .map(|i| self.syllables[*i as usize].as_str())
          .collect()
      })
    })
  }

  /// Reads a word that may not be in the lexicon, by splitting it into as few words that are as
  /// possible. A character without any reading is `None`.
  pub fn read(&self, word: &[char]) -> Vec<Option<&str>> {
    let n = word.len();
    // the number of words from each position to the end, and the length of the first of them
    let mut best = vec![(0, 0); n + 1];
    for i in (0..n).rev() {
      best[i] = (1..=Self::MAX_LEN.min(n - i))
        .filter(|len| *len == 1 || self.words.contains_key(&*to_string(&word[i..i + len])))
        .map(|len| (best[i + len].0 + 1, len))
        // the longest first word, if several are equally good
        .min_by_key(|(count, len)| (*count, n - len))
        .unwrap();
    }
    let mut syllables = Vec::with_capacity(n);
    while syllables.len() < n {
      let start = syllables.len();
      let part = &word[start..start + best[start].1];
      match self.readings(&to_string(part)).and_then(|mut r| r.next()) {
        Some(reading) => syllables.extend(reading.into_iter().map(Some)),
        None => syllables.push(None),
      }
    }
    syllables
  }
}

pub(crate) fn to_string(chars: &[char]) -> String {
  chars.iter().collect()
}
