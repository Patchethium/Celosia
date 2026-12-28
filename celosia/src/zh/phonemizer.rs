use std::io::Read;
use std::sync::{Arc, OnceLock};

use anyhow::Result;
use jieba_rs::Jieba;

use super::constant::is_pause;
use super::english::english_runs;
use super::lexicon::{to_string, Lexicon};
use super::normalizer::Normalizer;
use super::pinyin::Syllable;
use super::polyphone::{PolyphoneModel, MAX_LEN};
use super::sandhi::{apply_tone_sandhi, Word};
use crate::en;
use crate::en::normalizer::remove_accents;
use crate::symbol::{Label, Language, Options, Symbol, SIL};

static LEXICON: &[u8] = include_bytes!("data/cedict.tsv.zst");
static MODEL: &[u8] = include_bytes!("data/g2ps.pack.zst");

/// A stretch between pauses, or a part of it, in one language.
enum Part {
  Mandarin(Vec<Word>),
  English(String),
}

/// The all-in-one phonemizer for Mandarin.
///
/// `jieba-rs` splits the text into words, CC-CEDICT reads them, and g2pS decides between the
/// readings of polyphones. English words and letters are read by [`en::Phonemizer`].
///
/// Note: loading takes a while, so keep the instance alive and reuse it.
///
/// A clone shares the dictionaries and the models, so it is cheap to give one to each thread.
#[derive(Clone)]
pub struct Phonemizer {
  normalizer: Arc<Normalizer>,
  jieba: Arc<Jieba>,
  lexicon: Arc<Lexicon>,
  polyphones: Arc<PolyphoneModel>,
  /// Loaded on the first text with English in it.
  english: Option<Box<en::Phonemizer>>,
  /// What `english` is a clone of, shared by all clones of this.
  shared_english: Arc<OnceLock<en::Phonemizer>>,
  pub options: Options,
}

impl Phonemizer {
  pub fn new() -> Result<Self> {
    let mut model = Vec::new();
    zstd::Decoder::new(MODEL)?.read_to_end(&mut model)?;
    Ok(Self {
      normalizer: Arc::default(),
      jieba: Arc::new(Jieba::new()),
      lexicon: Arc::new(Lexicon::new(LEXICON)?),
      polyphones: Arc::new(PolyphoneModel::new(bitcode::deserialize(&model)?)?),
      english: None,
      shared_english: Arc::default(),
      options: Options::default(),
    })
  }

  /// Call the phonemizer and process the text, in simplified or traditional characters.
  ///
  /// The phonemes are the initials ([`ZH_INITIAL`](super::ZH_INITIAL)) and finals
  /// ([`ZH_FINAL`](super::ZH_FINAL)) of pinyin, the latter with the tone as it is spoken. Pauses
  /// become one `sil` each.
  ///
  /// English words and letters become English phonemes ([`EN_PHONEME`](crate::en::EN_PHONEME)), with
  /// [`Language::English`]. Acronyms are one word.
  ///
  /// **Example:**
  /// ```text
  /// "你好，一会儿见。" -> sil n i:2 h ao:3 sil i:2 h ui:4 rr:4 <wb> j ian:4 sil
  /// "买iPhone" -> sil m ai:3 <wb> ay1 f ow2 n sil
  /// ```
  pub fn phonemize(&mut self, text: &str) -> Result<Vec<Symbol>> {
    let groups = self.read(text)?;
    let is_mandarin = |part: &Part| matches!(part, Part::Mandarin(_));
    let sentence = if groups.is_empty() || groups.iter().flatten().any(is_mandarin) {
      Language::Mandarin
    } else {
      Language::English
    };
    let mut symbols = Vec::new();
    if self.options.leading_sil {
      symbols.push(Symbol::sil(sentence));
    }
    for group in groups {
      let mut previous = None;
      for part in group {
        let (language, words) = match part {
          Part::Mandarin(words) => (Language::Mandarin, read_mandarin(words)),
          Part::English(text) => (Language::English, self.read_english(&text)),
        };
        for word in words {
          if self.options.word_boundaries {
            if let Some(previous) = previous {
              let both = previous == language;
              symbols.push(Symbol::word_boundary(if both {
                language
              } else {
                sentence
              }));
            }
          }
          previous = Some(language);
          symbols.extend(word);
        }
      }
      if previous.is_some() {
        symbols.push(Symbol::sil(sentence));
      }
    }
    if symbols.last().map(|s| s.phoneme) != Some(SIL) {
      symbols.push(Symbol::sil(sentence));
    }
    Ok(symbols)
  }

  /// The words with their dictionary tones, in groups between pauses. No group, part or word is
  /// empty.
  fn read(&self, text: &str) -> Result<Vec<Vec<Part>>> {
    let text = self.normalizer.normalize(text);
    // before the English is looked for, so that "café" is one word
    let text = remove_accents(&text).chars().collect::<Vec<_>>();
    let text = self.lexicon.simplify(&text);
    let polyphones = self.read_polyphones(&text);
    let runs = english_runs(&text);
    let mut in_english = vec![false; text.len()];
    for run in &runs {
      in_english[run.clone()].fill(true);
    }
    let mut english = runs.into_iter().peekable();

    let mut groups: Vec<Vec<Part>> = vec![Vec::new()];
    let mut dropped = String::new();
    let mut start = 0;
    for token in self.jieba.cut(&to_string(&text), true) {
      let chars = token.word.chars().collect::<Vec<_>>();
      let range = start..start + chars.len();
      start = range.end;
      if (range.clone()).any(|i| !in_english[i] && is_pause(text[i])) {
        groups.push(Vec::new());
        continue;
      }
      let group = groups.last_mut().unwrap();
      let mut word = Word::new();
      let readings = self.lexicon.read(&chars);
      for ((i, c), reading) in range.zip(chars).zip(readings) {
        if in_english[i] {
          // jieba has words like "A股" and "T恤"
          if let Some(run) = english.next_if(|run| run.start == i) {
            push_word(group, std::mem::take(&mut word));
            // the English grammar would read "TCP/IP" with a "slash"
            group.push(Part::English(to_string(&text[run]).replace('/', " ")));
          }
          continue;
        }
        // a word decides about 儿 better than the model does
        let is_suffix = c == '儿' && reading == Some("r5");
        let Some(mut reading) = polyphones[i].filter(|_| !is_suffix).or(reading) else {
          // punctuation has no reading either
          if c.is_alphanumeric() {
            dropped.push(c);
          }
          continue;
        };
        if reading == "r5" {
          let previous = word.last_mut().or(match group.last_mut() {
            Some(Part::Mandarin(words)) => words.last_mut().and_then(|w| w.last_mut()),
            _ => None,
          });
          match previous {
            Some((_, previous)) if !previous.erhua && previous.rhyme != "er" => {
              previous.erhua = true;
              continue;
            }
            _ => reading = "er2",
          }
        }
        word.push((c, Syllable::parse(reading)?));
      }
      push_word(group, word);
    }
    if !dropped.is_empty() {
      let text = to_string(&text);
      log::warn!("the Mandarin frontend can't read {dropped:?} and leaves it out of {text:?}");
    }
    groups.retain(|g| !g.is_empty());
    Ok(groups)
  }

  fn read_english(&mut self, text: &str) -> Vec<Vec<Symbol>> {
    let shared = &self.shared_english;
    let english = self
      .english
      .get_or_insert_with(|| Box::new(shared.get_or_init(Default::default).clone()));
    let words = english.phonemize(text).into_iter();
    words
      .filter(|word| !word.is_empty())
      .map(|word| {
        let symbols = word.into_iter().map(|phoneme| Symbol {
          phoneme,
          label: Label::None,
          language: Language::English,
        });
        symbols.collect()
      })
      .collect()
  }

  /// The model's reading of each character that is a polyphone.
  fn read_polyphones(&self, text: &[char]) -> Vec<Option<&str>> {
    let mut readings = vec![None; text.len()];
    let mut start = 0;
    while start < text.len() {
      let end = start + sentence_len(&text[start..]);
      let mut sentence = text[start..end].to_vec();
      // without it, the model reads a 了 at the end as `liao3`
      if !sentence.last().is_some_and(|c| is_pause(*c)) {
        sentence.push('。');
      }
      for (i, reading) in self.polyphones.predict(&sentence, &self.lexicon) {
        readings[start + i] = Some(reading);
      }
      start = end;
    }
    // 受不了了: the model often reads both as `liao3`. Not in 不了了之
    for i in 1..text.len().saturating_sub(1) {
      if matches!(text[i - 1..=i + 1], ['不' | '得', '了', '了']) && text.get(i + 2) != Some(&'之')
      {
        readings[i] = Some("liao3");
        readings[i + 1] = Some("le5");
      }
    }
    readings
  }
}

fn push_word(group: &mut Vec<Part>, word: Word) {
  if word.is_empty() {
    return;
  }
  match group.last_mut() {
    Some(Part::Mandarin(words)) => words.push(word),
    _ => group.push(Part::Mandarin(vec![word])),
  }
}

fn read_mandarin(mut words: Vec<Word>) -> Vec<Vec<Symbol>> {
  apply_tone_sandhi(&mut words);
  let read = |word: &Word| {
    let mut symbols = Vec::new();
    for (_, syllable) in word {
      syllable.push_symbols(&mut symbols);
    }
    symbols
  };
  words.iter().map(read).collect()
}

/// The length of the first sentence, or of as much of it as the model can take.
fn sentence_len(text: &[char]) -> usize {
  // one less, for the punctuation that may be added
  let window = &text[..text.len().min(MAX_LEN - 1)];
  let is_end = |c: &char| "。！？!?\n".contains(*c);
  if let Some(i) = window.iter().position(is_end) {
    return i + 1;
  }
  if window.len() == text.len() {
    return window.len();
  }
  window
    .iter()
    .rposition(|c| is_pause(*c))
    .map_or(window.len(), |i| i + 1)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_every_reading_is_valid() {
    let phonemizer = Phonemizer::new().unwrap();
    for syllable in phonemizer
      .lexicon
      .syllables()
      .chain(phonemizer.polyphones.labels())
    {
      assert!(
        syllable == "r5" || Syllable::parse(syllable).is_ok(),
        "{syllable}"
      );
    }
  }

  #[test]
  fn test_sentence_len() {
    let len = |s: &str| sentence_len(&s.chars().collect::<Vec<_>>());
    assert_eq!(len("你好。再见。"), 3);
    assert_eq!(len("你好，再见"), 5);
    assert_eq!(len(&"好".repeat(300)), 127);
    assert_eq!(len(&("好".repeat(99) + "，" + &"好".repeat(99))), 100);
  }

  #[test]
  fn test_long_text() {
    let mut phonemizer = Phonemizer::new().unwrap();
    let symbols = phonemizer.phonemize(&"银行很行".repeat(100)).unwrap();
    let count = |p: &str| symbols.iter().filter(|s| s.phoneme == p).count();
    assert_eq!(count("ang") + count("ing"), 200);
  }
}
