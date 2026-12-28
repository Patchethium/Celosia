use celosia::en::Normalizer;

fn check(text: &str, expected: &str) {
  assert_eq!(Normalizer::default().normalize(text), expected);
}

#[test]
fn test_plain_text_is_unchanged() {
  let text = "Printing, in the only sense with which we are at present concerned.";
  check(text, text);
}

#[test]
fn test_numbers() {
  check("1.05", "one point zero five");
  check("-12", "minus twelve");
  check(
    "It costs $19.95.",
    "It costs nineteen dollars ninety five cents.",
  );
  check("In 1999", "In nineteen ninety nine");
}

#[test]
fn test_dotted_letters_are_separated() {
  check("The U.S. army left the U.S.", "The U S army left the U S.");
  check("J. F. Kennedy", "J F Kennedy");
}

#[test]
fn test_am_pm_are_separated() {
  check(
    "at 10:30 am or 5 p.m. sharp",
    "at ten thirty A M or five P M sharp",
  );
  check("I AM HERE.", "I AM HERE.");
}

#[test]
fn test_accents_are_removed() {
  check("A naïve café in São Paulo", "A naive cafe in Sao Paulo");
  check("Dvořák, Łódź and Erdős", "Dvorak, Lodz and Erdos");
  check("Nguyễn, Đà and Straße", "Nguyen, Da and Strasse");
  // the mark is a character of its own
  check("cafe\u{301}", "cafe");
  // other scripts keep theirs
  check("й が", "й が");
}

#[test]
fn test_no_digit_is_left() {
  // `zyphra_textnorm` can't parse these and keeps the digits
  for text in ["5\u{b2}6", "5\u{b2}6+\u{b2}\u{a3}=/"] {
    let normalized = Normalizer::default().normalize(text);
    assert!(
      !normalized.chars().any(|c| c.is_ascii_digit()),
      "{normalized:?}"
    );
  }
}
