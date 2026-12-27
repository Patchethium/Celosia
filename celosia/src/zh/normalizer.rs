use std::sync::LazyLock;

use regex::{Captures, Regex};

/// Numbers that are read digit by digit: long ones, ones that start with 0, and codes.
static CODE: LazyLock<Regex> = LazyLock::new(|| {
  Regex::new(concat!(
    r"(?<label>(?:号码|电话|手机|邮编|账号|帐号|密码|验证码|编号|房间号|QQ号?|热线)[是为：:\s]{0,2})(?<code>[0-9][0-9\-]*)",
    r"|(?<long>[0-9]+)",
  ))
  .unwrap()
});
/// The price in `￥39.9元`, which the grammar would read as "39元9角元".
static YUAN_TWICE: LazyLock<Regex> =
  LazyLock::new(|| Regex::new(r"[￥¥]\s*([0-9][0-9.,]*\s*[万亿]?元)").unwrap());

static DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

/// Turns written Mandarin into its spoken form: numbers, money, dates, times and units are spelled
/// out in characters.
///
/// The grammar is `zyphra_textnorm`'s. This adds phone numbers and codes, which are read digit by
/// digit, and leaves no digit in the text.
///
/// **Example:**
/// ```rust
/// use celosia::zh::Normalizer;
/// let normalizer = Normalizer::default();
/// assert_eq!(
///   normalizer.normalize("2024年增长了6.5%，电话13800138000。"),
///   "二零二四年增长了百分之六点五，电话一三八零零一三八零零零。"
/// );
/// ```
#[derive(Default)]
pub struct Normalizer {
  inner: zyphra_textnorm::Normalizer,
}

impl Normalizer {
  pub fn normalize(&self, text: &str) -> String {
    let text = text.chars().map(to_halfwidth).collect::<String>();
    let text = YUAN_TWICE.replace_all(&text, "$1");
    let text = CODE.replace_all(&text, |c: &Captures| {
      if let Some(label) = c.name("label") {
        return label.as_str().to_string() + &spell_digits(&c["code"]);
      }
      let number = c.name("long").unwrap();
      let after_point = text[..number.start()].ends_with(['.', ',']);
      let before_point = text[number.end()..].starts_with('.');
      let is_code = number.len() >= 9 || (number.len() > 2 && c[0].starts_with('0'));
      if is_code && !after_point && !before_point {
        spell_digits(&c[0])
      } else {
        c[0].to_string()
      }
    });
    // what the grammar doesn't understand, or gives up on, keeps its digits
    spell_digits(&self.inner.normalize(&text, "zh"))
  }
}

fn spell_digits(text: &str) -> String {
  text
    .chars()
    .map(|c| c.to_digit(10).map_or(c, |d| DIGITS[d as usize]))
    .collect()
}

/// Digits, letters and signs of the same width as Chinese characters. The punctuation stays, it is
/// the usual one in Chinese.
fn to_halfwidth(c: char) -> char {
  match c {
    '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' | '％' | '．' | '＋' | '－' | '／' => {
      char::from_u32(c as u32 - 0xfee0).unwrap()
    }
    c => c,
  }
}
