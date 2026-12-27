use anyhow::{bail, Result};

use super::constant::{ERHUA, ZH_FINAL, ZH_INITIAL};
use crate::symbol::{Label, Language, Symbol};

/// A syllable, in dahlia's initials and finals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Syllable {
  pub initial: Option<&'static str>,
  pub rhyme: &'static str,
  /// 1 to 5, 5 is neutral.
  pub tone: u8,
  /// Followed by the suffix 儿, as in 点儿.
  pub erhua: bool,
}

impl Syllable {
  /// Parses numbered pinyin: `zhuang4`, `lu:4` or `lv4`, `dianr3`, `ma` (neutral).
  pub fn parse(pinyin: &str) -> Result<Self> {
    let s = pinyin.trim().to_lowercase().replace("u:", "v");
    let s = s.replace('ü', "v");
    let (s, tone) = match s.char_indices().last() {
      Some((i, c)) if c.is_ascii_digit() => (&s[..i], c as u8 - b'0'),
      _ => (s.as_str(), 5),
    };
    let tone = if tone == 0 { 5 } else { tone };
    let (s, erhua) = match s.strip_suffix('r') {
      Some(stem) if s != "er" => (stem, true),
      _ => (s, false),
    };
    // syllabic nasals (嗯, 呣, 噷, 哼) become the nearest syllable
    let s = match s {
      "n" | "ng" => "en",
      "m" => "mu",
      "hm" => "hen",
      "hng" => "heng",
      s => s,
    };
    let initial = ZH_INITIAL
      .iter()
      .filter(|i| s.starts_with(**i))
      .max_by_key(|i| i.len())
      .copied();
    let rest = &s[initial.map_or(0, str::len)..];
    let rhyme = match (initial, rest) {
      (None, rest) => without_glide(rest),
      (Some("j" | "q" | "x"), rest) if rest.starts_with('u') => format!("v{}", &rest[1..]),
      (Some("z" | "c" | "s"), "i") => "ii".to_string(),
      (Some("zh" | "ch" | "sh" | "r"), "i") => "iii".to_string(),
      (Some(_), rest) => rest.to_string(),
    };
    match ZH_FINAL.iter().find(|f| **f == rhyme) {
      Some(rhyme) if tone <= 5 => Ok(Self {
        initial,
        rhyme,
        tone,
        erhua,
      }),
      _ => bail!("bad pinyin syllable {pinyin:?}"),
    }
  }

  pub fn push_symbols(&self, symbols: &mut Vec<Symbol>) {
    let label = Label::Tone(self.tone);
    let language = Language::Mandarin;
    if let Some(phoneme) = self.initial {
      symbols.push(Symbol {
        phoneme,
        label: Label::None,
        language,
      });
    }
    symbols.push(Symbol {
      phoneme: self.rhyme,
      label,
      language,
    });
    if self.erhua {
      symbols.push(Symbol {
        phoneme: ERHUA,
        label,
        language,
      });
    }
  }
}

/// The final of a syllable without an initial, which pinyin may write with `y` or `w`.
fn without_glide(s: &str) -> String {
  let replaced = match s {
    "yi" => "i",
    "yin" => "in",
    "ying" => "ing",
    "you" => "iu",
    "yu" => "v",
    "yue" => "ve",
    "yuan" => "van",
    "yun" => "vn",
    "wu" => "u",
    "wei" => "ui",
    "wen" => "un",
    _ => match s.split_at_checked(1) {
      Some(("y", rest)) => return format!("i{rest}"),
      Some(("w", rest)) => return format!("u{rest}"),
      _ => s,
    },
  };
  replaced.to_string()
}

#[cfg(test)]
mod tests {
  use super::Syllable;

  fn split(pinyin: &str) -> String {
    let s = Syllable::parse(pinyin).unwrap();
    let suffix = if s.erhua { " rr" } else { "" };
    let initial = s.initial.map_or(String::new(), |i| format!("{i} "));
    format!("{initial}{}{suffix} {}", s.rhyme, s.tone)
  }

  #[test]
  fn test_parse() {
    for (pinyin, expected) in [
      ("zhuang4", "zh uang 4"),
      ("yi2", "i 2"),
      ("wei4", "ui 4"),
      ("weng1", "ueng 1"),
      ("yuan2", "van 2"),
      ("yan2", "ian 2"),
      ("yong3", "iong 3"),
      ("ju2", "j v 2"),
      ("xue2", "x ve 2"),
      ("nv3", "n v 3"),
      ("nü3", "n v 3"),
      ("lu:e4", "l ve 4"),
      ("si4", "s ii 4"),
      ("shi1", "sh iii 1"),
      ("ri4", "r iii 4"),
      ("ji1", "j i 1"),
      ("er2", "er 2"),
      ("dianr3", "d ian rr 3"),
      ("ng4", "en 4"),
      ("ma", "m a 5"),
      ("Bei3", "b ei 3"),
    ] {
      assert_eq!(split(pinyin), expected, "{pinyin}");
    }
    for bad in ["", "xyz3", "zhuang6", "r5", "rr2"] {
      assert!(Syllable::parse(bad).is_err(), "{bad}");
    }
  }
}
