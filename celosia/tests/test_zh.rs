use celosia::symbol::{Label, Language, Symbol};
use celosia::zh::{Normalizer, Options, Phonemizer};

/// `n i:3 h ao:3`: the tone follows the colon.
fn format(symbols: &[Symbol]) -> String {
  symbols
    .iter()
    .map(|s| match s.label {
      Label::Tone(tone) => format!("{}:{tone}", s.phoneme),
      _ => s.phoneme.to_string(),
    })
    .collect::<Vec<_>>()
    .join(" ")
}

fn check(cases: &[(&str, &str)]) {
  let mut phonemizer = Phonemizer::new().unwrap();
  for (text, expected) in cases {
    let symbols = phonemizer.phonemize(text).unwrap();
    assert_eq!(format(&symbols), format!("sil {expected} sil"), "{text}");
  }
}

#[test]
fn test_words_and_pauses() {
  check(&[
    (
      "我们今天很忙。",
      "uo:3 m en:5 <wb> j in:1 t ian:1 <wb> h en:3 <wb> m ang:2",
    ),
    ("你好！……再见", "n i:2 h ao:3 sil z ai:4 j ian:4"),
    ("女士，约吗", "n v:3 sh iii:4 sil ve:1 <wb> m a:5"),
  ]);
}

#[test]
fn test_polyphones() {
  check(&[
    ("银行行长", "in:2 h ang:2 h ang:2 zh ang:3"),
    (
      "他长得很长",
      "t a:1 zh ang:3 <wb> d e:5 <wb> h en:3 ch ang:2",
    ),
    // mainland readings, and not `han4` and `qi2`
    ("我和他", "uo:3 <wb> h e:2 <wb> t a:1"),
    ("星期", "x ing:1 q i:1"),
    // the model alone reads both as `liao3`
    ("受不了了", "sh ou:4 b u:4 l iao:3 <wb> l e:5"),
  ]);
}

#[test]
fn test_erhua() {
  check(&[
    ("一会儿", "i:2 h ui:4 rr:4"),
    ("在这儿", "z ai:4 <wb> zh e:4 rr:4"),
    ("女儿", "n v:3 er:2"),
    ("儿子", "er:2 z ii:5"),
  ]);
}

#[test]
fn test_tone_sandhi() {
  check(&[
    ("一个", "i:2 g e:4"),
    ("不是", "b u:2 sh iii:4"),
    ("东西", "d ong:1 x i:5"),
    ("第一", "d i:4 i:1"),
  ]);
}

#[test]
fn test_numbers() {
  check(&[("25%", "b ai:3 f en:1 zh iii:1 er:4 sh iii:2 u:3")]);
}

#[test]
fn test_normalizer() {
  let normalizer = Normalizer::default();
  for (text, expected) in [
    ("2024年12月28日", "二零二四年十二月二十八日"),
    ("气温-5℃", "气温零下五摄氏度"),
    ("现在是下午3:30。", "现在是下午三点三十分。"),
    ("２个", "两个"),
    // phone numbers and codes, digit by digit
    ("请打13800138000。", "请打一三八零零一三八零零零。"),
    ("邮编100084", "邮编一零零零八四"),
    ("房间号是1203", "房间号是一二零三"),
    ("0.005", "零点零零五"),
    // next to English
    ("GPT-4和MP3", "GPT四和MP三"),
    ("COVID-19", "COVID十九"),
    ("空客A320", "空客A三二零"),
    ("PM2.5", "PM二点五"),
    ("C++", "C加加"),
    ("No.1", "number 一"),
  ] {
    assert_eq!(normalizer.normalize(text), expected, "{text}");
  }
  let price = normalizer.normalize("￥39.9元");
  assert!(!price.contains(|c: char| c.is_ascii_digit()) && price.matches('元').count() == 1);
}

#[test]
fn test_traditional_characters() {
  let mut phonemizer = Phonemizer::new().unwrap();
  for (traditional, simplified) in [
    ("銀行行長說這樣發展。", "银行行长说这样发展。"),
    // the same character is simplified in one word and not in the other
    ("乾淨", "干净"),
    ("乾隆", "乾隆"),
  ] {
    assert_eq!(
      phonemizer.phonemize(traditional).unwrap(),
      phonemizer.phonemize(simplified).unwrap()
    );
  }
}

#[test]
fn test_text_without_phonemes() {
  let mut phonemizer = Phonemizer::new().unwrap();
  for text in ["", "。", " ", "，，。", "@#"] {
    assert_eq!(
      format(&phonemizer.phonemize(text).unwrap()),
      "sil",
      "{text}"
    );
  }
}

#[test]
fn test_options() {
  let mut phonemizer = Phonemizer::new().unwrap();
  phonemizer.options = Options {
    word_boundaries: false,
    leading_sil: false,
  };
  let symbols = phonemizer.phonemize("我们走。").unwrap();
  assert_eq!(format(&symbols), "uo:3 m en:5 z ou:3 sil");
}

#[test]
fn test_english_words() {
  check(&[
    ("A股跌了", "ey1 <wb> g u:3 <wb> d ie:1 <wb> l e:5"),
    ("买iPhone。", "m ai:3 <wb> ay1 f ow2 n"),
    (
      "去年的GDP",
      "q v:4 n ian:2 <wb> d e:5 <wb> jh iy1 d iy1 p iy1",
    ),
    // the third tone doesn't change across English
    ("我bug我", "uo:3 <wb> b ah1 g <wb> uo:3"),
    (
      "在U.S. 市场",
      "z ai:4 <wb> y uw1 <wb> eh1 s <wb> sh iii:4 ch ang:3",
    ),
    ("TCP/IP", "t iy1 s iy1 p iy1 <wb> ay1 p iy1"),
    ("OK，好", "ow1 k ey1 sil h ao:3"),
  ]);
}

#[test]
fn test_languages() {
  let mut phonemizer = Phonemizer::new().unwrap();
  let mut languages = |text: &str| -> String {
    let symbols = phonemizer.phonemize(text).unwrap();
    let letter = |s: &Symbol| match s.language {
      Language::English => 'e',
      Language::Mandarin => 'm',
      Language::Japanese => 'j',
    };
    symbols.iter().map(letter).collect()
  };
  // sil | uo:3 | <wb> | m ay1 <wb> b ah1 g | sil
  assert_eq!(languages("我my bug"), "mmmeeeeeem");
  assert_eq!(languages("my bug"), "eeeeeeee");
  assert_eq!(languages("。"), "m");
}

#[test]
fn test_accented_letters_in_english() {
  check(&[
    ("去café喝", "q v:4 <wb> k ax f ey1 <wb> h e:1"),
    ("听Dvořák", "t ing:1 <wb> d v ao1 r ax k"),
    ("很naïve", "h en:3 <wb> n ay2 iy1 v"),
  ]);
}
