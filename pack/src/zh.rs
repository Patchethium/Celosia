use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use celosia::quantized::Quantized;
use celosia::zh::{PolyphoneData, Tensor, TensorData};
use serde::Deserialize;
use serde_pickle as pickle;

const ZSTD_LEVEL: i32 = 19;

const NOTICE: &str = "\
# Derived from CC-CEDICT (https://www.mdbg.net/chinese/dictionary?page=cc-cedict), by MDBG.
# Licence: Creative Commons Attribution-ShareAlike 4.0 International
# (https://creativecommons.org/licenses/by-sa/4.0/), which applies to this file too.
# Changes: only the simplified words of up to 8 characters and their pinyin are kept, with the
# readings in another order. Lines with = map traditional characters and words to
# simplified ones.
";

/// The reading to prefer for words that have several in CC-CEDICT, where the first one isn't it.
/// Only characters that the polyphone model doesn't cover matter.
const PREFERRED: &[(&str, &str)] = &[
  ("地方", "di4 fang5"),
  ("不是", "bu4 shi4"),
  ("东西", "dong1 xi5"),
  ("告诉", "gao4 su5"),
  ("便宜", "pian2 yi5"),
  ("故事", "gu4 shi5"),
  ("生意", "sheng1 yi5"),
  ("人家", "ren2 jia5"),
  ("结实", "jie1 shi5"),
  ("本事", "ben3 shi5"),
  ("得罪", "de2 zui5"),
  ("大方", "da4 fang5"),
  ("大爷", "da4 ye5"),
  ("出息", "chu1 xi5"),
  ("地道", "di4 dao5"),
  ("端详", "duan1 xiang5"),
  ("脊梁", "ji3 liang5"),
  ("盘缠", "pan2 chan5"),
  ("差事", "chai1 shi5"),
  ("差使", "chai1 shi5"),
  ("支吾", "zhi1 wu5"),
  ("呼噜", "hu1 lu5"),
  ("避讳", "bi4 hui5"),
  ("滑溜", "hua2 liu5"),
  ("营生", "ying2 sheng5"),
  ("摆设", "bai3 she5"),
  ("嘛", "ma5"),
  ("喽", "lou5"),
  ("啵", "bo5"),
];

struct Entry {
  reading: String,
  /// A name, or a rare or variant use.
  is_minor: bool,
}

fn is_chinese(word: &str) -> bool {
  word
    .chars()
    .all(|c| matches!(c, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '〇'))
}

fn is_syllable(s: &str) -> bool {
  let (body, tone) = s.split_at(s.len() - 1);
  s != "xx5"
    && matches!(tone, "1" | "2" | "3" | "4" | "5")
    && !body.is_empty()
    && body.chars().all(|c| c.is_ascii_lowercase() || c == ':')
}

fn is_minor(definition: &str) -> bool {
  let definition = definition.trim_start_matches("(");
  let starts = [
    "old variant",
    "variant of",
    "archaic",
    "erroneous variant",
    "Japanese variant",
    "unofficial variant",
    "used in",
    "see ",
    "surname",
    "old)",
    "literary)",
    "dialect)",
  ];
  starts.iter().any(|s| definition.starts_with(s))
}

fn pack_cedict(path: &Path) -> Result<String> {
  let text = fs::read_to_string(path)?;
  let mut words: BTreeMap<&str, Vec<Entry>> = BTreeMap::new();
  let mut simplified: BTreeMap<char, HashMap<char, usize>> = BTreeMap::new();
  let mut pairs: BTreeMap<&str, &str> = BTreeMap::new();
  for line in text.lines().filter(|l| !l.starts_with('#')) {
    let (head, rest) = line.split_once(" [").context("bad line in CC-CEDICT")?;
    let (pinyin, definition) = rest.split_once("] /").context("bad line in CC-CEDICT")?;
    let (traditional, word) = head.split_once(' ').context("bad line in CC-CEDICT")?;
    let len = word.chars().count();
    if !is_chinese(word) || !is_chinese(traditional) {
      continue;
    }
    if traditional.chars().count() == len {
      if (2..=8).contains(&len) {
        pairs.insert(traditional, word);
      }
      for (t, s) in traditional.chars().zip(word.chars()) {
        *simplified.entry(t).or_default().entry(s).or_default() += 1;
      }
    }
    let reading = pinyin.to_lowercase();
    let syllables = reading.split(' ').collect::<Vec<_>>();
    if len > 8 || syllables.len() != len || !syllables.iter().all(|s| is_syllable(s)) {
      continue;
    }
    let is_minor = pinyin.starts_with(|c: char| c.is_uppercase()) || is_minor(definition);
    let entries = words.entry(word).or_default();
    match entries.iter_mut().find(|e| e.reading == reading) {
      Some(entry) => entry.is_minor &= is_minor,
      None => entries.push(Entry { reading, is_minor }),
    }
  }

  // how often each character has each reading in longer words
  let mut votes: HashMap<(char, &str), usize> = HashMap::new();
  for (word, entries) in words.iter().filter(|(w, _)| w.chars().count() > 1) {
    for entry in entries.iter().filter(|e| !e.is_minor) {
      for pair in word.chars().zip(entry.reading.split(' ')) {
        *votes.entry(pair).or_default() += 1;
      }
    }
  }

  let preferred = PREFERRED.iter().copied().collect::<HashMap<_, _>>();
  if let Some(word) = preferred.keys().find(|w| !words.contains_key(*w)) {
    bail!("{word} isn't in CC-CEDICT");
  }
  let mut out = NOTICE.to_string();
  for (word, entries) in &words {
    let mut entries = entries.iter().collect::<Vec<_>>();
    if let Some(reading) = preferred.get(word) {
      ensure!(
        entries.iter().any(|e| e.reading == *reading),
        "{word} has no reading {reading} in CC-CEDICT"
      );
    }
    let single = word.chars().next().filter(|c| c.len_utf8() == word.len());
    entries.sort_by_key(|e| {
      let votes = single.and_then(|c| votes.get(&(c, e.reading.as_str())));
      (
        preferred.get(word).is_some_and(|p| *p != e.reading),
        e.is_minor,
        std::cmp::Reverse(votes.copied().unwrap_or(0)),
      )
    });
    out += word;
    for entry in entries {
      out += "\t";
      out += &entry.reading;
    }
    out += "\n";
  }
  // a character that is also used in simplified text stays as it is, like 乾 in 乾隆
  let kept = simplified
    .values()
    .flat_map(|s| s.keys())
    .copied()
    .collect::<HashSet<_>>();
  let mut chars = HashMap::new();
  for (traditional, candidates) in &simplified {
    let best = *candidates.iter().max_by_key(|(c, n)| (**n, **c)).unwrap().0;
    if !kept.contains(traditional) {
      chars.insert(*traditional, best);
      out += &format!("={traditional}\t{best}\n");
    }
  }
  // the words that this gets wrong, like 乾淨
  for (traditional, word) in &pairs {
    let by_char = traditional.chars().map(|c| *chars.get(&c).unwrap_or(&c));
    if !words.contains_key(traditional) && !by_char.eq(word.chars()) {
      out += &format!("={traditional}\t{word}\n");
    }
  }
  Ok(out)
}

#[derive(Deserialize)]
struct Meta {
  vocab: HashMap<String, u32>,
  labels: Vec<String>,
  poly_chars: Vec<String>,
  char_cands: HashMap<String, Vec<u16>>,
}

fn single_char(s: &str) -> Option<char> {
  let mut chars = s.chars();
  chars.next().filter(|_| chars.next().is_none())
}

fn f16_to_f32(bits: u16) -> f32 {
  let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
  let exponent = i32::from(bits >> 10 & 0x1f);
  let fraction = f32::from(bits & 0x3ff) / 1024.0;
  match exponent {
    0 => sign * fraction * 2f32.powi(-14),
    31 => f32::NAN,
    _ => sign * (1.0 + fraction) * 2f32.powi(exponent - 15),
  }
}

/// Only matrices are worth quantizing.
fn floats(values: Vec<f32>, shape: &[usize]) -> TensorData {
  match shape {
    [_, .., row_len] => TensorData::Int8(Quantized::new(&values, *row_len)),
    _ => TensorData::F32(values),
  }
}

/// Reads g2pS's weights: the length of a JSON header, the header, and the tensors.
fn read_tensors(path: &Path) -> Result<Vec<(String, Tensor)>> {
  let bytes = fs::read(path)?;
  let (len, rest) = bytes.split_at(4);
  let (header, data) = rest.split_at(u32::from_le_bytes(len.try_into()?) as usize);
  let header: Vec<(String, String, Vec<usize>, usize, usize)> = serde_json::from_slice(header)?;
  header
    .into_iter()
    .map(|(name, dtype, shape, offset, len)| {
      let bytes = &data[offset..offset + len];
      let data = match dtype.as_str() {
        "<f2" => floats(
          bytes
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
            .collect(),
          &shape,
        ),
        "<f4" => floats(
          bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
          &shape,
        ),
        "<i8" => TensorData::Index(
          bytes
            .chunks_exact(8)
            .map(|b| Ok(u16::try_from(i64::from_le_bytes(b.try_into()?))?))
            .collect::<Result<_>>()?,
        ),
        _ => bail!("{name} has the unknown type {dtype}"),
      };
      Ok((name, Tensor { shape, data }))
    })
    .collect()
}

fn pack_g2ps(meta: &Path, weights: &Path) -> Result<Vec<u8>> {
  let meta = pickle::value_from_reader(File::open(meta)?, pickle::DeOptions::new())?;
  let meta: Meta = pickle::from_value(meta)?;
  let mut vocab = meta
    .vocab
    .iter()
    .filter_map(|(c, id)| Some((single_char(c)?, *id)))
    .collect::<Vec<_>>();
  vocab.sort();
  let polyphones = meta
    .poly_chars
    .iter()
    .map(|c| {
      let labels = meta.char_cands.get(c).context("polyphone without labels")?;
      ensure!(!labels.is_empty(), "polyphone without labels");
      Ok((single_char(c).context("bad polyphone")?, labels.clone()))
    })
    .collect::<Result<_>>()?;
  let data = PolyphoneData {
    vocab,
    unk: meta.vocab["<unk>"],
    labels: meta.labels,
    polyphones,
    tensors: read_tensors(weights)?,
  };
  Ok(bitcode::serialize(&data)?)
}

pub fn pack_zh(assets: &str, output: &str) -> Result<()> {
  let (assets, output) = (Path::new(assets), Path::new(output));
  let write = |name: &str, data: &[u8]| -> Result<()> {
    fs::write(output.join(name), zstd::encode_all(data, ZSTD_LEVEL)?)?;
    Ok(())
  };
  let cedict = pack_cedict(&assets.join("cedict_ts.u8"))?;
  write("cedict.tsv.zst", cedict.as_bytes())?;
  let g2ps = pack_g2ps(&assets.join("meta.pkl"), &assets.join("model_pro_fp16.bin"))?;
  write("g2ps.pack.zst", &g2ps)
}
