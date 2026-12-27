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
}

impl fmt::Display for Label {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(match self {
      Label::None => "<none>",
      Label::Accent(false) => "accent0",
      Label::Accent(true) => "accent1",
    })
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
