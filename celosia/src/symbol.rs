use std::fmt;

/// A pause: pause punctuation inside a sentence, and the sentence's edges.
pub const SIL: &str = "sil";
/// The boundary between two words (accent phrases in Japanese) that no pause separates.
pub const WORD_BOUNDARY: &str = "<wb>";

/// What a phoneme carries besides its identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Label {
  /// Pauses, word boundaries and phonemes without a label.
  None,
  /// Japanese: the pitch of the phoneme's mora, high (`true`) or low.
  Accent(bool),
  /// Mandarin: the tone of the syllable, on its final. 1 to 4, or 5 for the neutral tone.
  Tone(u8),
}

impl fmt::Display for Label {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Label::None => f.write_str("<none>"),
      Label::Accent(high) => write!(f, "accent{}", *high as u8),
      Label::Tone(tone) => write!(f, "tone{tone}"),
    }
  }
}

/// Which symbols to add around the phonemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
  /// Separate words (accent phrases in Japanese) that no pause separates with a `<wb>`.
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

/// The language that a symbol belongs to. The languages share some names, such as `k`, for different
/// phonemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
  English,
  Japanese,
  Mandarin,
}

impl Language {
  /// The ISO 639-1 code: `en`, `ja` or `zh`.
  pub fn code(&self) -> &'static str {
    match self {
      Language::English => "en",
      Language::Japanese => "ja",
      Language::Mandarin => "zh",
    }
  }
}

/// A phoneme, pause or word boundary with its label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Symbol {
  pub phoneme: &'static str,
  pub label: Label,
  /// Pauses and word boundaries have the language of the sentence, or of the words on both sides if
  /// those have the same one.
  pub language: Language,
}

impl Symbol {
  pub(crate) const fn sil(language: Language) -> Symbol {
    Symbol {
      phoneme: SIL,
      label: Label::None,
      language,
    }
  }

  pub(crate) const fn word_boundary(language: Language) -> Symbol {
    Symbol {
      phoneme: WORD_BOUNDARY,
      label: Label::None,
      language,
    }
  }
}
