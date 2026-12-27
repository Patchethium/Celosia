use anyhow::Result;
use e2k::{AccentPredictor, NGram, C2K};
use haqumei::open_jtalk::MecabMorph;

/// Words that the models read wrong or spell out, in lower case.
static EXCEPTIONS: [(&str, &str); 38] = [
  ("as", "アズ"),
  ("aws", "エーダブリューエス"),
  ("chatgpt", "チャットジーピーティー"),
  ("chrome", "クローム"),
  ("emacs", "イーマックス"),
  ("git", "ギット"),
  ("github", "ギットハブ"),
  ("gmail", "ジーメール"),
  ("he", "ヒー"),
  ("hello", "ハロー"),
  ("hi", "ハイ"),
  ("it", "イット"),
  ("its", "イッツ"),
  ("json", "ジェイソン"),
  ("kubernetes", "クバネティス"),
  ("mongodb", "モンゴディービー"),
  ("mysql", "マイエスキューエル"),
  ("nginx", "エンジンエックス"),
  ("no", "ノー"),
  ("numpy", "ナンパイ"),
  ("nvidia", "エヌビディア"),
  ("openai", "オープンエーアイ"),
  ("or", "オア"),
  ("pokemon", "ポケモン"),
  ("pytorch", "パイトーチ"),
  ("she", "シー"),
  ("so", "ソー"),
  ("sqlite", "エスキューライト"),
  ("tiktok", "ティックトック"),
  ("to", "トゥー"),
  ("ubuntu", "ウブントゥ"),
  ("us", "アス"),
  ("voicevox", "ボイスボックス"),
  ("vscode", "ブイエスコード"),
  ("we", "ウィー"),
  ("who", "フー"),
  ("xbox", "エックスボックス"),
  ("yaml", "ヤムル"),
];

/// What a morpheme that was merged into the previous one becomes. Open JTalk skips spaces.
const SPACE: &str = "\u{3000},記号,空白,*,*,*,*,\u{3000},\u{3000},\u{3000},*/*,*";

/// Reads the English words that Open JTalk's dictionary doesn't have, which would be spelled out
/// letter by letter otherwise.
pub(crate) struct EnglishReader {
  c2k: C2K,
  accent: AccentPredictor,
  ngram: NGram,
}

impl EnglishReader {
  pub(crate) fn new() -> Result<Self> {
    Ok(Self {
      // the default of 16 kana cuts long words
      c2k: C2K::embedded_turbo()?.with_max_len(48),
      accent: AccentPredictor::embedded()?,
      ngram: NGram::embedded()?,
    })
  }

  /// Gives the unknown words among `morphs` a reading and an accent. This has to happen before
  /// Open JTalk joins the words into accent phrases.
  pub(crate) fn read_unknown_words(&self, morphs: &mut [MecabMorph]) {
    let mut start = 0;
    while start < morphs.len() {
      let end = word_end(morphs, start);
      if end == start {
        start += 1;
        continue;
      }
      let word = &mut morphs[start..end];
      start = end;
      if !word.iter().any(|m| m.is_unknown || is_letter_name(m)) {
        continue;
      }
      let surface: String = word.iter().map(|m| m.surface.as_str()).collect();
      let Some((kana, accent)) = self.read(&to_ascii(&surface)) else {
        continue;
      };
      let moras = count_moras(&kana);
      word[0].feature =
        format!("{surface},名詞,一般,*,*,*,*,{surface},{kana},{kana},{accent}/{moras},C1");
      word[0].is_unknown = false;
      for morph in &mut word[1..] {
        morph.feature = SPACE.to_string();
        morph.is_ignored = true;
      }
    }
  }

  /// The katakana and the accent type of a word, `None` to have all of it spelled out.
  fn read(&self, word: &str) -> Option<(String, usize)> {
    let lower = word.to_ascii_lowercase();
    let exception = EXCEPTIONS.iter().find(|(w, _)| *w == lower);
    let kana = match exception {
      // "US" isn't "us"
      Some((_, kana)) if word.len() > 2 || !is_acronym(word) => kana.to_string(),
      _ => self.read_parts(word)?,
    };
    let accent = usize::try_from(self.accent.predict(&kana)).unwrap_or(0);
    let accent = fix_accent(&kana, accent);
    Some((kana, accent))
  }

  fn read_parts(&self, word: &str) -> Option<String> {
    let mut kana = String::new();
    let mut any_read = false;
    for part in split_camel_case(word) {
      let lower = part.to_ascii_lowercase();
      if part.len() > 1 && !is_acronym(part) && self.ngram.is_valid(&lower) {
        kana += &self.c2k.infer(&lower);
        any_read = true;
      } else {
        kana += &self.ngram.as_is(&lower);
      }
    }
    (any_read && !kana.is_empty()).then_some(kana)
  }
}

/// Whether `text` has a word for [`EnglishReader`], i.e. two Latin letters in a row.
pub(crate) fn has_latin_word(text: &str) -> bool {
  let mut prev = false;
  text.chars().any(|c| {
    let latin = is_latin(c);
    std::mem::replace(&mut prev, latin) && latin
  })
}

fn is_latin(c: char) -> bool {
  matches!(c, 'A'..='Z' | 'a'..='z' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
}

/// The end of the Latin word that starts at `start`, or `start` if there is none. The dictionary
/// splits some words, such as "notes" into "note" and "s".
fn word_end(morphs: &[MecabMorph], start: usize) -> usize {
  let latin = |i: usize| {
    morphs
      .get(i)
      .is_some_and(|m| !m.surface.is_empty() && m.surface.chars().all(is_latin))
  };
  let adjacent = |i: usize| morphs[i - 1].char_span.end == morphs[i].char_span.start;
  if !latin(start) {
    return start;
  }
  let mut end = start + 1;
  loop {
    if latin(end) && adjacent(end) {
      end += 1;
    } else if morphs.get(end).is_some_and(|m| m.surface == "’")
      && latin(end + 1)
      && adjacent(end)
      && adjacent(end + 1)
    {
      end += 2;
    } else {
      return end;
    }
  }
}

fn is_letter_name(morph: &MecabMorph) -> bool {
  morph.feature.contains(",記号,アルファベット,")
}

/// Open JTalk's full-width letters to ASCII.
fn to_ascii(surface: &str) -> String {
  surface
    .chars()
    .map(|c| match c {
      '’' => '\'',
      'Ａ'..='Ｚ' | 'ａ'..='ｚ' => (c as u32 - 0xFEE0) as u8 as char,
      _ => c,
    })
    .collect()
}

/// "GitHub" -> "Git", "Hub"; "ChatGPT" -> "Chat", "GPT".
fn split_camel_case(word: &str) -> Vec<&str> {
  let bytes = word.as_bytes();
  let mut parts = Vec::new();
  let mut start = 0;
  for i in 1..bytes.len() {
    if bytes[i - 1].is_ascii_lowercase() && bytes[i].is_ascii_uppercase() {
      parts.push(&word[start..i]);
      start = i;
    }
  }
  parts.push(&word[start..]);
  parts
}

/// Whether to spell out a word whatever the n-gram model says, which takes "RAG" for a word.
fn is_acronym(word: &str) -> bool {
  word.len() <= 3 && word.bytes().all(|b| b.is_ascii_uppercase())
}

/// Moves the accent off a long vowel, `ン` or `ッ`, where the pitch can't fall in Japanese. The
/// model puts it there in 3% of the words.
fn fix_accent(kana: &str, accent: usize) -> usize {
  let moras: Vec<char> = kana.chars().filter(|c| !is_small(*c)).collect();
  let mut accent = accent.min(moras.len());
  while accent > 1 && "ーンッ".contains(moras[accent - 1]) {
    accent -= 1;
  }
  accent
}

/// Whether a kana belongs to the mora of the one before it.
fn is_small(kana: char) -> bool {
  "ァィゥェォャュョヮ".contains(kana)
}

fn count_moras(kana: &str) -> usize {
  kana.chars().filter(|c| !is_small(*c)).count()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_split_camel_case() {
    assert_eq!(split_camel_case("GitHub"), ["Git", "Hub"]);
    assert_eq!(split_camel_case("ChatGPT"), ["Chat", "GPT"]);
    assert_eq!(split_camel_case("HTML"), ["HTML"]);
    assert_eq!(split_camel_case("rust"), ["rust"]);
  }

  #[test]
  fn test_count_moras() {
    assert_eq!(count_moras("チャットグプト"), 6);
    assert_eq!(count_moras("ファーティー"), 4);
  }

  #[test]
  fn test_fix_accent() {
    assert_eq!(fix_accent("イージー", 2), 1);
    assert_eq!(fix_accent("アイソレーション", 5), 4);
    assert_eq!(fix_accent("ラスト", 1), 1);
    assert_eq!(fix_accent("ラスト", 0), 0);
    assert_eq!(fix_accent("ラスト", 9), 3);
  }

  #[test]
  fn test_has_latin_word() {
    assert!(has_latin_word("Rustで書く"));
    assert!(has_latin_word("ＡＢ"));
    assert!(!has_latin_word("AとB"));
    assert!(!has_latin_word("今日は雨。"));
  }
}
