use regex::Regex;

/// Split an English sentence into words and puncuations.  
/// It is implemented using simple regex and is very inaccurate.  
pub fn naive_split(input: &str) -> Vec<&str> {
  // the regex matches all words, separates single character
  // numbers should be spelled out beforehand by the `Normalizer`
  let re = Regex::new(r"[a-zA-Z]+'[a-zA-Z]+|[a-zA-Z]+|[0-9]+|[-.,!?(){}]").unwrap();
  let mut tokens: Vec<&str> = Vec::new();
  for capture in re.captures_iter(input) {
    if let Some(token) = capture.get(0) {
      if token.as_str().is_ascii() {
        tokens.push(token.as_str());
      }
    }
  }
  tokens
}
