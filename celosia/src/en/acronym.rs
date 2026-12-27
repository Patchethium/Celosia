//! Decides which words are read letter by letter. The dictionary has next to no real acronyms
//! ("FBI", "HTML"), only those that are read as words ("NASA"), so a word that isn't in it and
//! looks like an acronym is spelled out. For longer words in capitals, [`NGram`] decides.

use super::ngram::NGram;

/// Words that neither the dictionary, the g2p model nor the rules here read right, in lower case.
static EXCEPTIONS: [(&str, &str); 42] = [
  ("aol", "ey1 ow1 eh1 l"),
  ("async", "ey1 s ih1 ng k"),
  ("chatgpt", "ch ae1 t jh iy1 p iy1 t iy1"),
  ("cosplay", "k aa1 z p l ey2"),
  ("esq", "eh1 s k w ay2 r"),
  ("gif", "g ih1 f"),
  ("gitmo", "g ih1 t m ow2"),
  ("huawei", "hh w aa1 w ey2"),
  ("ieee", "ay1 t r ih1 p ax l iy1"),
  ("ielts", "ay1 eh1 l t s"),
  ("ios", "ay1 ow1 eh1 s"),
  ("jpeg", "jh ey1 p eh2 g"),
  ("json", "jh ey1 s ax n"),
  ("kubernetes", "k uw2 b axr n eh1 t iy0 z"),
  ("latex", "l ey1 t eh2 k"),
  ("macos", "m ae1 k ow1 eh1 s"),
  ("mysql", "m ay1 eh1 s k y uw1 eh1 l"),
  ("naacp", "eh1 n d ah1 b ax l ey1 s iy1 p iy1"),
  ("nerf", "n er1 f"),
  ("nginx", "eh1 n jh ih0 n eh1 k s"),
  ("numpy", "n ah1 m p ay2"),
  ("nyse", "eh1 n w ay1 eh1 s iy1"),
  ("oled", "ow1 l eh2 d"),
  ("openai", "ow1 p ax n ey1 ay1"),
  ("osint", "ow1 s ih2 n t"),
  ("phd", "p iy1 ey1 ch d iy1"),
  ("postgres", "p ow1 s t g r eh2 s"),
  ("pytorch", "p ay1 t ao2 r ch"),
  ("simd", "s ih1 m d iy2"),
  ("sqlite", "eh1 s k y uw1 eh1 l ay2 t"),
  ("ubuntu", "uw0 b uh1 n t uw0"),
  ("ucla", "y uw1 s iy1 eh1 l ey1"),
  ("uefa", "y uw0 ey1 f ax"),
  ("uniqlo", "y uw1 n ih0 k l ow2"),
  ("uscis", "y uw1 eh1 s s iy1 ay1 eh1 s"),
  ("vlan", "v iy1 l ae2 n"),
  ("vscode", "v iy1 eh1 s k ow1 d"),
  ("wechat", "w iy1 ch ae2 t"),
  ("weibo", "w ey1 b ow2"),
  ("wysiwyg", "w ih1 z iy0 w ih2 g"),
  ("xiaomi", "sh aw1 m iy1"),
  ("yaml", "y ae1 m ax l"),
];

/// Acronyms in any case that look like words, or are in the dictionary as one.
static ALWAYS_SPELLED: [&str; 9] = ["ai", "byd", "faq", "hiv", "id", "ip", "suv", "tv", "vip"];

/// The same for capitals only: "ide" is a name, "IDE" isn't.
static SPELLED_IN_CAPITALS: [&str; 5] = ["aka", "cds", "ide", "sat", "seo"];

/// Words of two letters that stay words in capitals. All others are spelled out ("LA", "UN").
static SHORT_WORDS: [&str; 41] = [
  "ad", "ah", "am", "an", "as", "at", "be", "by", "do", "dr", "eh", "er", "go", "ha", "he", "hi",
  "ho", "if", "in", "is", "ma", "me", "mr", "ms", "my", "no", "of", "oh", "on", "or", "ow", "ox",
  "pa", "so", "st", "to", "uh", "um", "up", "vs", "we",
];

pub(crate) fn exception(word: &str) -> Option<&'static str> {
  let word = word.to_ascii_lowercase();
  EXCEPTIONS
    .iter()
    .find(|(w, _)| *w == word)
    .map(|(_, phonemes)| *phonemes)
}

/// Whether to read `word`, which has only letters, letter by letter.
///
/// `known` tells whether the dictionary has it, and `shouted` whether a neighbor is an ordinary word
/// in capitals: "JOIN US NOW" isn't about the US.
pub(crate) fn is_spelled(word: &str, known: bool, shouted: bool, ngram: &NGram) -> bool {
  if word.len() < 2 || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
    return false;
  }
  let lower = word.to_ascii_lowercase();
  let lower = lower.as_str();
  let capitals = is_capitals(word);
  if ALWAYS_SPELLED.contains(&lower) {
    return true;
  }
  if known {
    return capitals
      && match lower {
        "us" | "it" => !shouted,
        _ if word.len() == 2 => !SHORT_WORDS.contains(&lower),
        _ => SPELLED_IN_CAPITALS.contains(&lower),
      };
  }
  // the dictionary has most short words, so what is left is "api" or "gpu", apart from "hod" and "viz"
  // and names like "Dio"
  let is_name = word.starts_with(|c: char| c.is_ascii_uppercase()) && !capitals;
  if word.len() <= 3 && (capitals || !(is_name || is_like_hod(lower))) {
    return true;
  }
  !lower.contains(is_vowel) || (capitals && !ngram.is_word_like(lower))
}

pub(crate) fn is_capitals(word: &str) -> bool {
  word.len() > 1 && word.bytes().all(|b| b.is_ascii_uppercase())
}

/// "APIs" -> "API". Only for capitals, "gas" isn't a plural.
pub(crate) fn singular(word: &str) -> Option<&str> {
  word.strip_suffix('s').filter(|stem| is_capitals(stem))
}

/// "MySQL" -> "My", "SQL"; "HTMLParser" -> "HTML", "Parser". `None` for a single part, and for
/// names like "McKay".
pub(crate) fn split_camel_case(word: &str) -> Option<Vec<&str>> {
  let bytes = word.as_bytes();
  if !word.is_ascii() || word.contains('\'') || word.starts_with("Mc") || word.starts_with("Mac") {
    return None;
  }
  let mut parts = Vec::new();
  let mut start = 0;
  for i in 1..bytes.len() {
    let after_lower = bytes[i - 1].is_ascii_lowercase();
    let before_lower = bytes.get(i + 1).is_some_and(|b| b.is_ascii_lowercase());
    // "APIs" and "CPUs" have no second part
    let before_plural = &word[i + 1..] == "s";
    if bytes[i].is_ascii_uppercase() && (after_lower || (before_lower && !before_plural)) {
      parts.push(&word[start..i]);
      start = i;
    }
  }
  parts.push(&word[start..]);
  (parts.len() > 1).then_some(parts)
}

fn is_vowel(c: char) -> bool {
  "aeiouy".contains(c)
}

/// A vowel between two consonants, the shape of most short words that aren't acronyms.
fn is_like_hod(word: &str) -> bool {
  let vowels: Vec<bool> = word.chars().map(is_vowel).collect();
  vowels == [false, true, false]
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::en::ngram::NGRAM_DATA;
  use crate::en::EN_PHONEME;

  #[test]
  fn test_exceptions_are_valid() {
    for (word, phonemes) in EXCEPTIONS {
      assert_eq!(word, word.to_ascii_lowercase());
      for phoneme in phonemes.split(' ') {
        assert!(EN_PHONEME.contains(&phoneme), "{word}: {phoneme}");
      }
    }
  }

  #[test]
  fn test_is_spelled() {
    let ngram = NGram::load(NGRAM_DATA).unwrap();
    let is_spelled = |word, known, shouted| is_spelled(word, known, shouted, &ngram);
    for word in ["FBI", "HTML", "html", "gpu", "ESPN", "NCAA", "USDA", "GDP"] {
      assert!(is_spelled(word, false, false), "{word}");
    }
    for word in ["COVID", "Covid", "UNICEF", "A", "viz", "Dio"] {
      assert!(!is_spelled(word, false, false), "{word}");
    }
    for word in ["US", "IT", "LA", "tv", "IDE"] {
      assert!(is_spelled(word, true, false), "{word}");
    }
    for word in ["us", "it", "NASA", "NO", "la", "ide"] {
      assert!(!is_spelled(word, true, false), "{word}");
    }
    assert!(!is_spelled("US", true, true));
  }

  #[test]
  fn test_split_camel_case() {
    assert_eq!(split_camel_case("MySQL").unwrap(), ["My", "SQL"]);
    assert_eq!(split_camel_case("HTMLParser").unwrap(), ["HTML", "Parser"]);
    for word in ["Hello", "APIs", "HTML", "McKay", "x", ""] {
      assert_eq!(split_camel_case(word), None, "{word}");
    }
  }
}
