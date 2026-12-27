use celosia::en::{Options, Phonemizer};
use celosia::symbol::{Label, Language};

#[test]
fn test_symbols() {
  let mut phonemizer = Phonemizer::default();
  let mut check = |text: &str, expected: &str| {
    let symbols = phonemizer.phonemize_symbols(text);
    assert!(symbols
      .iter()
      .all(|s| s.language == Language::English && s.label == Label::None));
    let phonemes: Vec<_> = symbols.iter().map(|s| s.phoneme).collect();
    assert_eq!(phonemes.join(" "), expected, "{text}");
  };
  let two_words = "sil hh ay1 sil y uw1 sil";
  for text in [
    "Hi, you.",
    "Hi; you",
    "Hi -- you!",
    "Hi—you",
    "Hi... you?!",
    "Hi - you",
    ", hi: you",
  ] {
    check(text, two_words);
  }
  // no pause at a hyphen, a quote or a bracket
  for text in ["Hi you", "hi-you", "\"Hi\" (you)"] {
    check(text, "sil hh ay1 <wb> y uw1 sil");
  }
  check("", "sil");
  check("...", "sil");

  phonemizer.options = Options {
    word_boundaries: false,
    leading_sil: false,
  };
  let symbols = phonemizer.phonemize_symbols("Hi you");
  let phonemes: Vec<_> = symbols.iter().map(|s| s.phoneme).collect();
  assert_eq!(phonemes, ["hh", "ay1", "y", "uw1", "sil"]);
}
