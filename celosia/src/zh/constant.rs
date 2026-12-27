/// The initials, as in pinyin.
pub static ZH_INITIAL: [&str; 21] = [
  "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "r", "z",
  "c", "s",
];

/// The finals, as in pinyin, except that
/// - `y` and `w` are folded in: `yan` is `ian`, `wei` is `ui`
/// - `v` is ü, also where pinyin writes u: `ju` is `j v`
/// - `ii` is the vowel of `zi ci si`, and `iii` that of `zhi chi shi ri`
/// - `rr` is the erhua suffix, which comes after a final
pub static ZH_FINAL: [&str; 39] = [
  "a", "o", "e", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "ong", "er", "i", "ii", "iii",
  "ia", "ie", "iao", "iu", "ian", "in", "iang", "ing", "iong", "io", "u", "ua", "uo", "uai", "ui",
  "uan", "un", "uang", "ueng", "v", "ve", "van", "vn",
];

/// The erhua suffix, see [`ZH_FINAL`].
pub(crate) const ERHUA: &str = "rr";

pub(crate) fn is_chinese(c: char) -> bool {
  matches!(c, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '〇')
}

pub(crate) fn is_pause(c: char) -> bool {
  "，。！？、；：,.!?;:…—\n".contains(c)
}
