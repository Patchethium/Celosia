use std::io::Read;

use anyhow::Result;
use jieba_rs::Jieba;

use super::constant::is_pause;
use super::lexicon::{to_string, Lexicon};
use super::normalizer::Normalizer;
use super::pinyin::Syllable;
use super::polyphone::{PolyphoneModel, MAX_LEN};
use super::sandhi::{apply_tone_sandhi, Word};
use crate::symbol::Symbol;

static LEXICON: &[u8] = include_bytes!("data/cedict.tsv.zst");
static MODEL: &[u8] = include_bytes!("data/g2ps.pack.zst");

/// Which symbols to add around the phonemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
  /// Separate words that no pause separates with a `<wb>`.
  pub word_boundaries: bool,
  /// Start with a `sil`. There is always one at the end.
  pub leading_sil: bool,
}

impl Default for Options {
  fn default() -> Self {
    Self {
      word_boundaries: true,
      leading_sil: true,
    }
  }
}

/// The all-in-one phonemizer for Mandarin.
///
/// `jieba-rs` splits the text into words, CC-CEDICT reads them, and g2pS decides between the
/// readings of polyphones.
///
/// Note: loading takes a while, so keep the instance alive and reuse it.
pub struct Phonemizer {
  normalizer: Normalizer,
  jieba: Jieba,
  lexicon: Lexicon,
  polyphones: PolyphoneModel,
  pub options: Options,
}

impl Phonemizer {
  pub fn new() -> Result<Self> {
    let mut model = Vec::new();
    zstd::Decoder::new(MODEL)?.read_to_end(&mut model)?;
    Ok(Self {
      normalizer: Normalizer::default(),
      jieba: Jieba::new(),
      lexicon: Lexicon::new(LEXICON)?,
      polyphones: PolyphoneModel::new(bitcode::deserialize(&model)?)?,
      options: Options::default(),
    })
  }

  /// Call the phonemizer and process the text, in simplified or traditional characters.
  ///
  /// The phonemes are the initials ([`ZH_INITIAL`](super::ZH_INITIAL)) and finals
  /// ([`ZH_FINAL`](super::ZH_FINAL)) of pinyin, the latter with the tone as it is spoken. Pauses
  /// become one `sil` each. Letters are left out.
  ///
  /// **Example:**
  /// ```text
  /// "你好，一会儿见。" -> sil n i:2 h ao:3 sil i:2 h ui:4 rr:4 <wb> j ian:4 sil
  /// ```
  pub fn phonemize(&mut self, text: &str) -> Result<Vec<Symbol>> {
    let mut symbols = Vec::new();
    if self.options.leading_sil {
      symbols.push(Symbol::SIL);
    }
    for mut words in self.read(text)? {
      apply_tone_sandhi(&mut words);
      for (i, word) in words.iter().enumerate() {
        if i > 0 && self.options.word_boundaries {
          symbols.push(Symbol::WORD_BOUNDARY);
        }
        for (_, syllable) in word {
          syllable.push_symbols(&mut symbols);
        }
      }
      symbols.push(Symbol::SIL);
    }
    if symbols.last() != Some(&Symbol::SIL) {
      symbols.push(Symbol::SIL);
    }
    Ok(symbols)
  }

  /// The words with their dictionary tones, in groups between pauses. No group or word is empty.
  fn read(&self, text: &str) -> Result<Vec<Vec<Word>>> {
    let text = self.normalizer.normalize(text);
    let text = self.lexicon.simplify(&text.chars().collect::<Vec<_>>());
    let polyphones = self.read_polyphones(&text);

    let mut groups: Vec<Vec<Word>> = vec![Vec::new()];
    let mut start = 0;
    for token in self.jieba.cut(&to_string(&text), true) {
      let chars = token.word.chars().collect::<Vec<_>>();
      let range = start..start + chars.len();
      start = range.end;
      if chars.iter().any(|c| is_pause(*c)) {
        groups.push(Vec::new());
        continue;
      }
      let group = groups.last_mut().unwrap();
      let mut word = Word::new();
      let readings = self.lexicon.read(&chars);
      for ((c, reading), polyphone) in chars.into_iter().zip(readings).zip(&polyphones[range]) {
        // a word decides about 儿 better than the model does
        let is_suffix = c == '儿' && reading == Some("r5");
        let Some(mut reading) = polyphone.filter(|_| !is_suffix).or(reading) else {
          continue;
        };
        if reading == "r5" {
          let previous = word
            .last_mut()
            .or(group.last_mut().and_then(|w| w.last_mut()));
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
      if !word.is_empty() {
        group.push(word);
      }
    }
    groups.retain(|g| !g.is_empty());
    Ok(groups)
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
