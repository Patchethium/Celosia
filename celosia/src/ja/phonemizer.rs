use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use haqumei::{Haqumei, HaqumeiOptions, Label as FullContextLabel};

use super::constant::JA_PHONEME;
use super::english::{has_latin_word, EnglishReader};
use crate::symbol::{Label, Language, Symbol};

/// Which symbols to add around the phonemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
  /// Separate accent phrases that no pause separates with a `<wb>`.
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

/// The all-in-one phonemizer for Japanese.
///
/// It gets Open JTalk's full-context labels from `haqumei`, and reads the phonemes, the pitch
/// accent, the accent phrases and the pauses from them. English words that aren't in its dictionary
/// are read by `e2k`.
///
/// Note: loading takes a while, so keep the instance alive and reuse it.
pub struct Phonemizer {
  haqumei: Haqumei,
  /// Loaded for the first text with an English word, because it takes 0.3 s.
  english: Option<Arc<EnglishReader>>,
  pub options: Options,
}

impl Phonemizer {
  /// Uses the embedded dictionary, which is unpacked into the user's cache directory the first
  /// time.
  pub fn new() -> Result<Self> {
    Ok(Self::from_haqumei(Haqumei::new()?))
  }

  /// Uses a dictionary that is already unpacked, and writes nothing to the disk.
  pub fn from_dictionary(path: impl AsRef<Path>) -> Result<Self> {
    let haqumei = Haqumei::from_path(path, HaqumeiOptions::default())?;
    Ok(Self::from_haqumei(haqumei))
  }

  fn from_haqumei(haqumei: Haqumei) -> Self {
    Self {
      haqumei,
      english: None,
      options: Options::default(),
    }
  }

  /// Call the phonemizer and process the text.
  ///
  /// The phonemes are Open JTalk's, see [`JA_PHONEME`], each with the pitch of its mora. Pauses
  /// become one `sil` each.
  ///
  /// **Example:**
  /// ```text
  /// "今日は雨。" -> sil ky:1 o:1 o:0 w:0 a:0 <wb> a:1 m:0 e:0 sil
  /// ```
  pub fn phonemize(&mut self, text: &str) -> Result<Vec<Symbol>> {
    // a filter makes haqumei take a slower path, so only set it where it does something
    if has_latin_word(text) {
      let english = match &self.english {
        Some(english) => Arc::clone(english),
        None => Arc::clone(self.english.insert(Arc::new(EnglishReader::new()?))),
      };
      self
        .haqumei
        .set_morph_filter(move |_, _, morphs| english.read_unknown_words(morphs));
    } else {
      self.haqumei.clear_morph_filter();
    }
    let labels = self.haqumei.extract_fullcontext(text)?;
    from_fullcontext(&labels, self.options)
  }
}

/// The Tokyo pitch accent of a mora, from its position (from 1) in an accent phrase whose pitch
/// falls after the mora `accent_type` (0: it doesn't fall).
///
/// The first mora is low and the rest are high up to the fall, except in type 1, where only the
/// first one is high.
fn mora_is_high(position: u8, accent_type: u8) -> bool {
  match (accent_type, position) {
    (1, _) => position == 1,
    (_, 1) => false,
    (0, _) => true,
    _ => position <= accent_type,
  }
}

const SIL: Symbol = Symbol::sil(Language::Japanese);

fn from_fullcontext(labels: &[FullContextLabel], options: Options) -> Result<Vec<Symbol>> {
  let mut symbols = Vec::with_capacity(labels.len() + 2);
  if options.leading_sil {
    symbols.push(SIL);
  }
  // the accent phrase of the previous phoneme, `None` after a pause
  let mut prev_phrase = None;
  for label in labels {
    let phoneme = label
      .phoneme
      .c
      .as_deref()
      .context("label without phoneme")?;
    if phoneme == "sil" || phoneme == "pau" {
      prev_phrase = None;
      if symbols.last().is_some_and(|s| *s != SIL) {
        symbols.push(SIL);
      }
      continue;
    }
    let phoneme = *JA_PHONEME
      .iter()
      .find(|p| **p == phoneme)
      .with_context(|| format!("unknown Japanese phoneme {phoneme:?}"))?;
    let (Some(mora), Some(accent_phrase), Some(breath_group)) = (
      &label.mora,
      &label.accent_phrase_curr,
      &label.breath_group_curr,
    ) else {
      anyhow::bail!("no accent information for the phoneme {phoneme:?}");
    };
    let phrase = (
      breath_group.breath_group_position_forward,
      accent_phrase.accent_phrase_position_forward,
    );
    if options.word_boundaries && prev_phrase.is_some_and(|prev| prev != phrase) {
      symbols.push(Symbol::word_boundary(Language::Japanese));
    }
    prev_phrase = Some(phrase);
    symbols.push(Symbol {
      phoneme,
      label: Label::Accent(mora_is_high(
        mora.position_forward,
        accent_phrase.accent_position,
      )),
      language: Language::Japanese,
    });
  }
  if symbols.last() != Some(&SIL) {
    symbols.push(SIL);
  }
  Ok(symbols)
}

#[cfg(test)]
mod tests {
  use super::mora_is_high;

  fn pitches(moras: u8, accent_type: u8) -> Vec<bool> {
    (1..=moras).map(|p| mora_is_high(p, accent_type)).collect()
  }

  #[test]
  fn test_mora_is_high() {
    assert_eq!(pitches(4, 0), [false, true, true, true]);
    assert_eq!(pitches(4, 1), [true, false, false, false]);
    assert_eq!(pitches(4, 3), [false, true, true, false]);
    assert_eq!(pitches(1, 0), [false]);
  }
}
