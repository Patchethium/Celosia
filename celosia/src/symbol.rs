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

/// A phoneme, pause or word boundary with its label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Symbol {
  pub phoneme: &'static str,
  pub label: Label,
}

impl Symbol {
  pub(crate) const SIL: Symbol = Symbol {
    phoneme: SIL,
    label: Label::None,
  };
  pub(crate) const WORD_BOUNDARY: Symbol = Symbol {
    phoneme: WORD_BOUNDARY,
    label: Label::None,
  };
}
