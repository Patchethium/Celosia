use super::pinyin::Syllable;

/// A character and its syllable. The suffix 儿 is part of the character before it.
pub(crate) type Word = Vec<(char, Syllable)>;

const NUMERALS: &str = "零〇一二三四五六七八九十百千万亿两";
/// What makes 一 the end of a word: 统一, 之一, 星期一.
const BEFORE_LAST_ONE: &str = "统唯单专之周期拜初合划不";
/// Words whose second syllable is neutral, but still turns the first one into a second tone. In
/// others, like 姐姐 and 椅子, it doesn't.
const NEUTRAL_AFTER_SANDHI: [&str; 10] = [
  "哪里", "小姐", "想想", "走走", "等等", "洗洗", "讲讲", "写写", "比比", "想法",
];

/// Turns dictionary tones into the spoken ones. `words` have no pause between them.
///
/// These are dahlia's rules, with more cases for 一. The full ones depend on the prosody.
///
/// - 不 is `bu2` before a fourth tone, otherwise `bu4`, unless it is neutral as in 对不起.
/// - 一, see [`tone_of_one`].
/// - In a run of third tones in a word, all but the last become second tones. A word of one
///   syllable joins the word after it.
pub(crate) fn apply_tone_sandhi(words: &mut [Word]) {
  let flat = words.concat();
  let mut i = 0;
  for word in words.iter_mut() {
    for k in 0..word.len() {
      let next = flat.get(i + 1);
      match word[k].0 {
        '不' if word[k].1.tone != 5 => {
          word[k].1.tone = if next.is_some_and(|n| n.1.tone == 4) {
            2
          } else {
            4
          };
        }
        '一' => word[k].1.tone = tone_of_one(&flat, i, k > 0 && k + 1 == word.len()),
        _ => {}
      }
      i += 1;
    }
  }
  for i in 0..words.len() {
    let (head, tail) = words.split_at_mut(i + 1);
    let word = &mut head[i];
    for k in 1..word.len() {
      if word[k - 1].1.tone == 3 && word[k].1.tone == 3 {
        word[k - 1].1.tone = 2;
      }
    }
    let next = tail.first().and_then(|w| w.first());
    if let ([(_, only)], Some((_, next))) = (&mut word[..], next) {
      if only.tone == 3 && next.tone == 3 {
        only.tone = 2;
      }
    }
    if let [(a, first), (b, second)] = &mut word[..] {
      let is_exception = || NEUTRAL_AFTER_SANDHI.contains(&&*String::from_iter([*a, *b]));
      if first.tone == 3 && second.tone == 5 && is_exception() {
        first.tone = 2;
      }
    }
  }
}

/// The tone of the 一 at `i`:
///
/// - 1 at the end, in ordinals (第一), dates (一月) and digits (二十一, 一九九八, 一点五), and as the
///   last character of a word like 统一
/// - 5 between two equal characters: 看一看
/// - otherwise 2 before a fourth or neutral tone, and 4 before the others. That includes 一百 and
///   一万, unless another numeral comes before: 一千一百 is `yi4 qian1 yi1 bai3`.
fn tone_of_one(chars: &[(char, Syllable)], i: usize, is_last_of_word: bool) -> u8 {
  let char_at = |i: usize| chars.get(i).map(|c| c.0);
  let is_numeral = |c: Option<char>| c.is_some_and(|c| NUMERALS.contains(c));
  let prev = i.checked_sub(1).and_then(char_at);
  let Some((next, syllable)) = chars.get(i + 1) else {
    return 1;
  };
  let is_number = is_numeral(prev)
    || (is_numeral(Some(*next)) && !"百千万亿".contains(*next))
    || (*next == '点' && is_numeral(char_at(i + 2)));
  let is_ordinal = prev == Some('第') || "月号".contains(*next);
  let ends_word = is_last_of_word && prev.is_some_and(|c| BEFORE_LAST_ONE.contains(c));
  if is_number || is_ordinal || ends_word {
    1
  } else if prev == Some(*next) {
    5
  } else if syllable.tone >= 4 {
    2
  } else {
    4
  }
}

#[cfg(test)]
mod tests {
  use super::{apply_tone_sandhi, Syllable, Word};

  /// `"你好:ni3 hao3 吗:ma5"` -> `"23 5"`
  fn run(words: &str) -> String {
    let mut parsed: Vec<Word> = Vec::new();
    let mut chars = Vec::new();
    for part in words.split(' ') {
      let syllable = match part.split_once(':') {
        Some((word, syllable)) => {
          chars = word.chars().rev().collect();
          parsed.push(Vec::new());
          syllable
        }
        None => part,
      };
      let pair = (chars.pop().unwrap(), Syllable::parse(syllable).unwrap());
      parsed.last_mut().unwrap().push(pair);
    }
    apply_tone_sandhi(&mut parsed);
    parsed
      .iter()
      .map(|w| {
        w.iter()
          .map(|(_, s)| s.tone.to_string())
          .collect::<String>()
      })
      .collect::<Vec<_>>()
      .join(" ")
  }

  #[test]
  fn test_third_tones() {
    assert_eq!(run("你好:ni3 hao3"), "23");
    assert_eq!(run("展览馆:zhan3 lan3 guan3"), "223");
    assert_eq!(run("我:wo3 想:xiang3"), "2 3");
    assert_eq!(run("你好:ni3 hao3 我:wo3"), "23 3");
    assert_eq!(run("哪里:na3 li5"), "25");
    assert_eq!(run("姐姐:jie3 jie5"), "35");
  }

  #[test]
  fn test_bu() {
    assert_eq!(run("不是:bu4 shi4 不:bu4 好:hao3"), "24 4 3");
    assert_eq!(run("不对:bu2 dui4"), "24");
    assert_eq!(run("对不起:dui4 bu5 qi3"), "453");
  }

  #[test]
  fn test_yi() {
    assert_eq!(run("一个:yi1 ge4 一起:yi1 qi3 一样:yi1 yang4"), "24 43 24");
    assert_eq!(run("第一:di4 yi1 次:ci4"), "41 4");
    assert_eq!(run("十一:shi2 yi1 点:dian3"), "21 3");
    assert_eq!(run("一点:yi1 dian3 五:wu3"), "13 3");
    assert_eq!(run("一点:yi1 dian3 水:shui3"), "43 3");
    assert_eq!(run("看一看:kan4 yi1 kan4"), "454");
    assert_eq!(run("一百:yi1 bai3 一万:yi1 wan4"), "43 14");
    assert_eq!(run("一万:yi1 wan4 人:ren2"), "24 2");
    assert_eq!(run("一月:yi1 yue4 一日:yi1 ri4"), "14 24");
    assert_eq!(run("之一:zhi1 yi1 是:shi4"), "11 4");
    assert_eq!(run("这一:zhe4 yi1 次:ci4"), "42 4");
    assert_eq!(run("一:yi1"), "1");
  }
}
