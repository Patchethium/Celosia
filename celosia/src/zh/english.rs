use std::ops::Range;

/// Where the English in a Mandarin text is: letters, and whatever joins words into a phrase, so that
/// "machine learning", "don't", "R&D" and "Node.js" are one run each.
pub(crate) fn english_runs(text: &[char]) -> Vec<Range<usize>> {
  let is_letter = |i: usize| text.get(i).is_some_and(|c| c.is_ascii_alphabetic());
  let mut runs = Vec::new();
  let mut i = 0;
  while i < text.len() {
    if !is_letter(i) {
      i += 1;
      continue;
    }
    let start = i;
    let mut end = i;
    loop {
      while is_letter(i) {
        i += 1;
      }
      end = end.max(i);
      // the last dot of "U.S." isn't a pause, unless the text ends there
      if text.get(i) == Some(&'.') && i >= start + 3 && text[i - 2] == '.' && i + 1 < text.len() {
        i += 1;
        end = i;
      }
      while text.get(i).is_some_and(|c| " '’-_/&".contains(*c)) {
        i += 1;
      }
      if text.get(i) == Some(&'.') && i == end && is_letter(i + 1) {
        i += 1;
      }
      if !is_letter(i) {
        break;
      }
    }
    runs.push(start..end);
    i = end;
  }
  runs
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_english_runs() {
    for (text, expected) in [
      ("我在machine learning组", vec!["machine learning"]),
      ("A股和GDP", vec!["A", "GDP"]),
      ("用Node.js写", vec!["Node.js"]),
      ("I don't know. OK, bye", vec!["I don't know", "OK", "bye"]),
      ("在U.S. 市场", vec!["U.S."]),
      ("R&D - 部门", vec!["R&D"]),
      ("没有", vec![]),
    ] {
      let chars: Vec<char> = text.chars().collect();
      let runs = english_runs(&chars).into_iter();
      let runs: Vec<String> = runs.map(|r| chars[r].iter().collect()).collect();
      assert_eq!(runs, expected, "{text}");
    }
  }
}
