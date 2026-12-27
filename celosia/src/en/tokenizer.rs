use std::sync::LazyLock;

use regex::Regex;

// matches all words, separates single character
static TOKEN: LazyLock<Regex> =
  LazyLock::new(|| Regex::new(r"[a-zA-Z]+'[a-zA-Z]+|[a-zA-Z]+|[0-9]+|[-.,!?(){}]").unwrap());

/// Split an English sentence into words and puncuations.  
/// It is implemented using simple regex and is very inaccurate.  
pub fn naive_split(input: &str) -> Vec<&str> {
  // numbers should be spelled out beforehand by the `Normalizer`
  let mut tokens: Vec<&str> = Vec::new();
  for capture in TOKEN.captures_iter(input) {
    if let Some(token) = capture.get(0) {
      if token.as_str().is_ascii() {
        tokens.push(token.as_str());
      }
    }
  }
  tokens
}
