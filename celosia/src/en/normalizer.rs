use regex::{Captures, Regex};
use std::sync::LazyLock;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

/// `U.S.`, `F.B.I.` or the initials in `J. F. Kennedy`.
static DOTTED_LETTERS: LazyLock<Regex> =
  LazyLock::new(|| Regex::new(r"\b[A-Z]\.(?:\s?[A-Z]\.)+").unwrap());
/// `AM` and `PM`, which is how the times come out of `zyphra_textnorm`, but not `I AM`.
static AM_PM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b(I\s+)?([AP])M\b").unwrap());
static DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[0-9]").unwrap());

static DIGIT_WORDS: [&str; 10] = [
  "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];

/// Turns written English into its spoken form: numbers, money, dates, times, units and common
/// abbreviations are spelled out as words.
///
/// The grammar is `zyphra_textnorm`'s. This adds what the dictionary lookup needs after it:
/// letters that are read one by one are separated, and no ASCII digit is left.
///
/// **Example:**
/// ```rust
/// use celosia::en::Normalizer;
/// let normalizer = Normalizer::default();
/// assert_eq!(
///   normalizer.normalize("The U.S. paid $19.95 in 1999."),
///   "The U S paid nineteen dollars ninety five cents in nineteen ninety nine."
/// );
/// ```
#[derive(Default)]
pub struct Normalizer {
  inner: zyphra_textnorm::Normalizer,
}

impl Normalizer {
  pub fn normalize(&self, text: &str) -> String {
    // `zyphra_textnorm` would join the letters into a word, i.e. U.S. -> US, read as "us"
    let text = DOTTED_LETTERS.replace_all(text, |c: &Captures| {
      let letters = c[0]
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
      // the last dot may also end the sentence
      let is_last = text[c.get(0).unwrap().end()..].trim().is_empty();
      letters + if is_last { "." } else { "" }
    });
    let text = self.inner.normalize(&text, "en");
    let text = AM_PM.replace_all(&text, |c: &Captures| match c.get(1) {
      Some(_) => c[0].to_string(),
      None => format!("{} M", &c[2]),
    });
    let text = remove_accents(&text);
    // a sentence the grammar can't parse keeps its digits
    DIGIT
      .replace_all(&text, |c: &Captures| {
        format!(" {} ", DIGIT_WORDS[c[0].parse::<usize>().unwrap()])
      })
      .into_owned()
  }
}

/// "é" -> "e" and "ł" -> "l", for loanwords and names. The dictionary has only ASCII letters.
///
/// Letters of other scripts are left alone, also those that Unicode would split, such as "й" and "が".
pub(crate) fn remove_accents(text: &str) -> String {
  let mut result = String::with_capacity(text.len());
  for c in text.chars() {
    if c.is_ascii() {
      result.push(c);
    } else if let Some(letter) = c.nfd().next().filter(char::is_ascii_alphabetic) {
      result.push(letter);
    } else if let Some(letters) = without_decomposition(c) {
      result.push_str(letters);
    } else if !(is_combining_mark(c) && result.ends_with(|c: char| c.is_ascii_alphabetic())) {
      result.push(c);
    }
  }
  result
}

/// Latin letters that aren't a plain letter with a mark to Unicode.
fn without_decomposition(c: char) -> Option<&'static str> {
  Some(match c {
    'ł' => "l",
    'Ł' => "L",
    'ø' => "o",
    'Ø' => "O",
    'đ' | 'ð' => "d",
    'Đ' | 'Ð' => "D",
    'ı' => "i",
    'ß' => "ss",
    'æ' => "ae",
    'Æ' => "Ae",
    'œ' => "oe",
    'Œ' => "Oe",
    'þ' => "th",
    'Þ' => "Th",
    _ => return None,
  })
}
