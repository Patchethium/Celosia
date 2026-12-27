use celosia::ja::{Options, Phonemizer};
use celosia::symbol::{Label, Symbol};

/// `k:1 o:0 <wb>`: a phoneme's pitch follows the colon.
fn format(symbols: &[Symbol]) -> String {
  symbols
    .iter()
    .map(|s| match s.label {
      Label::None => s.phoneme.to_string(),
      Label::Accent(high) => format!("{}:{}", s.phoneme, high as u8),
    })
    .collect::<Vec<_>>()
    .join(" ")
}

fn check(text: &str, expected: &str) {
  let symbols = Phonemizer::new().unwrap().phonemize(text).unwrap();
  assert_eq!(format(&symbols), expected);
}

#[test]
fn test_accent_phrases() {
  check(
    "今日はいい天気ですね。",
    "sil ky:1 o:1 o:0 w:0 a:0 <wb> i:0 i:1 <wb> t:1 e:1 N:0 k:0 i:0 d:0 e:0 s:0 U:0 n:0 e:0 sil",
  );
}

#[test]
fn test_accent_distinguishes_homophones() {
  // chopsticks (type 1), bridge (type 2) and edge (type 0)
  check(
    "箸と橋と端",
    "sil h:1 a:1 sh:0 I:0 t:0 o:0 <wb> h:0 a:0 sh:1 i:1 t:0 o:0 <wb> h:0 a:0 sh:1 i:1 sil",
  );
}

#[test]
fn test_pauses_are_merged() {
  check(
    "えっ、本当？！はい。",
    "sil e:1 cl:0 sil h:0 o:0 N:1 t:1 o:1 o:1 sil h:1 a:1 i:0 sil",
  );
}

#[test]
fn test_text_without_phonemes() {
  check("", "sil");
  check("。", "sil");
}

#[test]
fn test_fy() {
  check("フュージョン", "sil fy:1 u:1 u:0 j:0 o:0 N:0 sil");
}

#[test]
fn test_options() {
  let mut phonemizer = Phonemizer::new().unwrap();
  phonemizer.options = Options {
    word_boundaries: false,
    leading_sil: false,
  };
  let symbols = phonemizer.phonemize("今日は雨。").unwrap();
  assert_eq!(format(&symbols), "ky:1 o:1 o:0 w:0 a:0 a:1 m:0 e:0 sil");
}

/// The phonemes alone, for words whose accent is only a model's guess.
fn phonemes(text: &str) -> String {
  let symbols = Phonemizer::new().unwrap().phonemize(text).unwrap();
  symbols
    .iter()
    .map(|s| s.phoneme)
    .collect::<Vec<_>>()
    .join(" ")
}

#[test]
fn test_english_words() {
  check(
    "Rustで書く。",
    "sil r:1 a:1 s:0 U:0 t:0 o:0 d:0 e:0 <wb> k:1 a:1 k:0 u:0 sil",
  );
  // an exception, whatever the case
  let github = "sil g i cl t o h a b u n i sil";
  assert_eq!(phonemes("GitHubに"), github);
  assert_eq!(phonemes("githubに"), github);
  // the dictionary splits it into "note" and "s"
  assert_eq!(phonemes("notes"), "sil n o o ts u sil");
}

#[test]
fn test_english_words_of_the_dictionary() {
  assert_eq!(phonemes("Apple"), "sil a cl p u r u sil");
  assert_eq!(phonemes("iPhone"), "sil a i f o N sil");
}

#[test]
fn test_acronyms_are_spelled_out() {
  assert_eq!(phonemes("RAG"), "sil a a r u e e j i i sil");
  assert_eq!(phonemes("LLM"), "sil e r u e r u e m u sil");
  assert_eq!(phonemes("US"), "sil y u u <wb> e s u sil");
}

#[test]
fn test_long_english_word() {
  let symbols = phonemes("internationalization");
  assert!(symbols.ends_with("sh o N sil"), "{symbols}");
}
