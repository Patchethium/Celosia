use celosia::en::Phonemizer;

/// Words separated by `|`.
fn check(cases: &[(&str, &str)]) {
  let mut phonemizer = Phonemizer::default();
  for (text, expected) in cases {
    let words: Vec<String> = phonemizer
      .phonemize(text)
      .iter()
      .map(|w| w.join(" "))
      .collect();
    assert_eq!(words.join(" | "), *expected, "{text}");
  }
}

#[test]
fn test_acronyms_are_spelled_out() {
  check(&[
    ("HTML", "ey1 ch t iy1 eh1 m eh1 l"),
    ("the FBI", "dh iy1 | eh1 f b iy1 ay1"),
    ("gpu", "jh iy1 p iy1 y uw1"),
    ("USDA", "y uw1 eh1 s d iy1 ey1"),
    ("Ph.D.", "p iy1 ey1 ch d iy1"),
  ]);
}

#[test]
fn test_acronyms_that_are_words_too() {
  check(&[
    ("NASA", "n ae1 s ax"),
    ("the US", "dh ax | y uw1 eh1 s"),
    ("tell us", "t eh1 l | ah1 s"),
    ("JOIN US NOW", "jh oy1 n | ah1 s | n aw1"),
    // not in the dictionary
    ("COVID", "k ow1 v ih0 d"),
    ("UEFA", "y uw0 ey1 f ax"),
    ("TV", "t iy1 v iy1"),
  ]);
}

#[test]
fn test_endings() {
  check(&[
    ("CPUs", "s iy1 p iy1 y uw1 z"),
    ("the FBI's", "dh iy1 | eh1 f b iy1 ay1 z"),
    ("GPS's", "jh iy1 p iy1 eh1 s ax z"),
    // the stem is in the dictionary
    ("GitHub's", "g ih1 t hh ah0 b z"),
  ]);
}

#[test]
fn test_camel_case() {
  check(&[
    ("MyAPI", "m ay1 ey1 p iy1 ay1"),
    ("iOS", "ay1 ow1 eh1 s"),
    ("iPhone", "ay1 f ow2 n"),
  ]);
}
