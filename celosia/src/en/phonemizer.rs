/// The all-in-one phonemizer for English
use hashbrown::{HashMap, HashSet};
use std::io::{BufReader, Read};
use std::num::NonZeroUsize;
use std::sync::{Arc, LazyLock};

use anyhow::Result;
use bimap::BiMap;
use bitcode;
use lru::LruCache;
use regex::Regex;
use zstd;

use super::acronym;
use super::constant::{
  EN_ALPHABET, EN_PHONEME, EN_VOWELS, PHONEMIZER_DATA, PUNCTUATION, UNK_TOKEN,
};
use super::ngram::{NGram, NGRAM_DATA};
use super::normalizer::Normalizer;
use super::tagger::PerceptronTagger;
use super::tagger::{TaggerClasses, TaggerTagdict, TaggerWeight};
use super::tokenizer::naive_split;
use crate::en::tagger::match_pos;
use crate::g2p::constant::SPECIAL_LEN;
use crate::g2p::model::Transformer;
use crate::g2p::wrapper::G2P;
use crate::symbol::{Label, Language, Options, Symbol};
use crate::utils::to_bimap;

/// Pauses besides commas and the ends of sentences.
static PAUSE: LazyLock<Regex> =
  LazyLock::new(|| Regex::new(r"\s*(?:[;:–—…]|--+)\s*|\s+-\s+").unwrap());

pub type NormalDict = HashMap<String, Vec<usize>>;
pub type HomoDict = HashMap<String, HashMap<String, Vec<usize>>>;

pub type PhonemizerData = (
  (NormalDict, HomoDict),
  (TaggerWeight, TaggerTagdict, TaggerClasses),
  Transformer,
);

pub fn parse_data(data: &[u8]) -> Result<PhonemizerData> {
  let reader = BufReader::new(data);
  let mut decoder = zstd::Decoder::new(reader)?;
  let mut buffer = Vec::new();
  decoder.read_to_end(&mut buffer)?;
  let data = bitcode::deserialize::<PhonemizerData>(&buffer)?;
  Ok(data)
}

/// Warns about the letters that [`naive_split`] leaves out of a normalized text. Punctuation is left out on
/// purpose.
fn warn_dropped(text: &str) {
  let dropped: String = text
    .chars()
    .filter(|c| !c.is_ascii() && c.is_alphanumeric())
    .collect();
  if !dropped.is_empty() {
    log::warn!("the English frontend can't read {dropped:?} and leaves it out of {text:?}");
  }
}

/// The all-in-one phonemizer for English.
///
/// It transforms a whole sentence into phonemes, by:
/// - Normalizing the text, i.e. spelling out numbers and abbreviations
/// - Splitting the sentence into words and punctuation
/// - Reading acronyms letter by letter
/// - Get the POS tag with an average perceptron tagger
/// - Checking for homophones and disambiguate them with POS tags
/// - Checking for normal words. Those POS tags don't match any homophones
/// will also fall back to this category
/// - If not found, use the G2P model to get the phonemes
/// - The G2P model has a LRU cache by default, its size can be specified
///
/// **Example:**
/// ```rust
/// use celosia::en::Phonemizer as EnPhonemizer;
/// let mut phonemizer = EnPhonemizer::default();
/// // to specify the cache size
/// // let phonemizer = Phonemizer::new(NonZeroUsize(128).unwrap())
/// let text = "Printing, in the only sense with which we are at present concerned.";
/// let phonemes = phonemizer.phonemize(text);
/// println!("{:?}", phonemes);
/// ```
/// Note: the initialization of the phonemizer is quite heavy (takes one whole second), so it is recommended
/// to keep the instance alive and reuse it.
///
/// A clone shares the dictionary and the models, so it is cheap to give one to each thread.
#[derive(Clone)]
pub struct Phonemizer {
  normalizer: Arc<Normalizer>,
  char_map: BiMap<char, usize>,
  ph_map: BiMap<&'static str, usize>,
  normal: Arc<NormalDict>,
  homo: Arc<HomoDict>,
  tagger: Arc<PerceptronTagger>,
  g2p: Arc<G2P>,
  ngram: Arc<NGram>,
  punc_map: HashSet<char>,
  cache: Option<LruCache<String, Vec<usize>>>,
  /// Only for [`Phonemizer::phonemize_symbols`].
  pub options: Options,
}

impl Default for Phonemizer {
  fn default() -> Self {
    Self::new(PHONEMIZER_DATA, 128)
  }
}

impl Phonemizer {
  pub fn new(data: &[u8], cache_size: usize) -> Self {
    let char_map = to_bimap(&EN_ALPHABET, SPECIAL_LEN);
    let ph_map = to_bimap(&EN_PHONEME, 0);
    let ((normal, homo), tagger_data, trf) = parse_data(data).unwrap();
    let tagger = PerceptronTagger::new(tagger_data);
    let g2p = G2P::new(trf);
    let punc_map = PUNCTUATION.chars().collect();
    let cache = match cache_size {
      0 => None,
      x => Some(LruCache::new(NonZeroUsize::new(x).unwrap())),
    };
    Self {
      normalizer: Arc::default(),
      char_map,
      ph_map,
      normal: Arc::new(normal),
      homo: Arc::new(homo),
      tagger: Arc::new(tagger),
      g2p: Arc::new(g2p),
      ngram: Arc::new(NGram::load(NGRAM_DATA).unwrap()),
      punc_map,
      cache,
      options: Options::default(),
    }
  }

  /// The g2p model's ids for the characters of a word. One outside [`EN_ALPHABET`] becomes padding, with a
  /// warning.
  pub fn char2idx(&self, word: impl AsRef<str>) -> Vec<usize> {
    let word = word.as_ref();
    word
      .chars()
      .map(|c| match self.char_map.get_by_left(&c) {
        Some(&i) => i,
        None => {
          log::warn!("the English g2p model doesn't know {c:?} in {word:?}");
          0
        }
      })
      .collect()
  }

  pub fn idx2ph(&self, indices: &Vec<usize>) -> Vec<&'static str> {
    indices
      .iter()
      .map(|i| *self.ph_map.get_by_right(i).unwrap_or(&UNK_TOKEN))
      .collect()
  }

  pub fn set_cache_size(&mut self, size: usize) {
    match size {
      0 => self.cache = None,
      x => self.cache = Some(LruCache::new(NonZeroUsize::new(x).unwrap())),
    }
  }

  /// Call the phonemizer and process the sentence.
  /// The returned phonemes are stored in a manner of Vec<Vec<&str>>.
  /// Be noted that the punctuations in `()[]{},!?'` are preserved,
  /// their phonemes are empty `Vec`s.
  ///
  /// **Example:**
  /// ```text
  /// "Hello, world!" -> ["Hello", ",", "world", "!"] -> [["hh","ax","l","ow1"], [], ["w","er1","l","d"], []]
  /// ```
  // TODO: `clone()` are everywhere and may drag the performance down
  pub fn phonemize_indices(&mut self, text: &str) -> Vec<Vec<usize>> {
    let text = self.normalizer.normalize(text);
    warn_dropped(&text);
    self.read_words(&naive_split(&text))
  }

  /// Phonemizes the text into one flat list with the pauses and word boundaries, in the format of the
  /// other languages.
  ///
  /// The stress is part of the phonemes ([`EN_PHONEME`]), so they have no label. Commas, sentence ends,
  /// colons, semicolons, dashes and ellipses become one `sil` each.
  ///
  /// **Example:**
  /// ```text
  /// "Hello, my world!" -> sil hh ax l ow1 sil m ay1 <wb> w er1 l d sil
  /// ```
  pub fn phonemize_symbols(&mut self, text: &str) -> Vec<Symbol> {
    const SIL: Symbol = Symbol::sil(Language::English);
    let text = self.normalizer.normalize(text);
    warn_dropped(&text);
    let text = PAUSE.replace_all(&text, ", ");
    let words = naive_split(&text);
    let phonemes = self.read_words(&words);

    let mut symbols = Vec::new();
    if self.options.leading_sil {
      symbols.push(SIL);
    }
    let mut after_word = false;
    for (word, phonemes) in words.iter().zip(phonemes) {
      if phonemes.is_empty() {
        if after_word && matches!(*word, "," | "." | "!" | "?") {
          symbols.push(SIL);
          after_word = false;
        }
        continue;
      }
      if after_word && self.options.word_boundaries {
        symbols.push(Symbol::word_boundary(Language::English));
      }
      after_word = true;
      symbols.extend(self.idx2ph(&phonemes).into_iter().map(|phoneme| Symbol {
        phoneme,
        label: Label::None,
        language: Language::English,
      }));
    }
    if symbols.last() != Some(&SIL) {
      symbols.push(SIL);
    }
    symbols
  }

  fn read_words(&mut self, words: &Vec<&str>) -> Vec<Vec<usize>> {
    let mut result: Vec<Vec<usize>> = Vec::new();

    let data = self.tagger.tag(words, false, true);

    for (i, (word, tag, _)) in data.iter().enumerate() {
      if word.len() == 1 && self.punc_map.contains(&word.chars().next().unwrap()) {
        result.push(vec![]);
        continue;
      }
      let shouted = [i.checked_sub(1), Some(i + 1)]
        .into_iter()
        .flatten()
        .filter_map(|j| words.get(j))
        .any(|w| self.is_shouted(w));
      result.push(self.read_word(word, tag, shouted));
    }
    self.post_process(words, &mut result);
    result
  }

  /// The phonemes of one word, which may be an acronym.
  fn read_word(&mut self, word: &str, tag: &str, shouted: bool) -> Vec<usize> {
    if let Some(phonemes) = acronym::exception(word) {
      return phonemes
        .split(' ')
        .map(|ph| *self.ph_map.get_by_left(ph).unwrap())
        .collect();
    }
    let lower = word.to_lowercase();
    if acronym::is_spelled(word, self.is_known(&lower), shouted, &self.ngram) {
      return self.spell(&lower);
    }
    if let Some(stem) = acronym::singular(word) {
      let stem_lower = stem.to_lowercase();
      if acronym::is_spelled(stem, self.is_known(&stem_lower), shouted, &self.ngram) {
        let phonemes = self.spell(&stem_lower);
        return self.add_s(phonemes);
      }
    }
    if let Some(phonemes) = self.look_up(&lower, tag) {
      return phonemes;
    }
    if let Some(stem) = word.strip_suffix("'s").filter(|stem| !stem.is_empty()) {
      let phonemes = self.read_word(stem, tag, shouted);
      return self.add_s(phonemes);
    }
    if let Some(parts) = acronym::split_camel_case(word) {
      return parts
        .into_iter()
        .flat_map(|part| self.read_word(part, tag, false))
        .collect();
    }
    self.predict(lower)
  }

  fn is_known(&self, lower: &str) -> bool {
    self.normal.contains_key(lower) || self.homo.contains_key(lower)
  }

  /// Whether `word` is an ordinary word that is written in capitals, as in "JOIN US NOW".
  fn is_shouted(&self, word: &str) -> bool {
    acronym::is_capitals(word)
      && self.is_known(&word.to_lowercase())
      && !acronym::is_spelled(word, true, false, &self.ngram)
  }

  /// The names of the letters.
  fn spell(&self, lower: &str) -> Vec<usize> {
    lower
      .chars()
      .filter_map(|c| self.look_up(c.encode_utf8(&mut [0; 4]), "NN"))
      .flatten()
      .collect()
  }

  /// Adds the ending of a plural or a possessive.
  fn add_s(&self, mut phonemes: Vec<usize>) -> Vec<usize> {
    let last = phonemes
      .last()
      .map_or("", |i| self.ph_map.get_by_right(i).unwrap());
    let ending: &[&str] = match last {
      "s" | "z" | "sh" | "zh" | "ch" | "jh" => &["ax", "z"],
      "f" | "k" | "p" | "t" | "th" => &["s"],
      _ => &["z"],
    };
    phonemes.extend(ending.iter().map(|ph| self.ph_map.get_by_left(ph).unwrap()));
    phonemes
  }

  fn look_up(&self, lower: &str, tag: &str) -> Option<Vec<usize>> {
    let homograph = self.homo.get(lower).and_then(|readings| {
      let mut readings = readings.iter();
      readings.find(|(pos, _)| match_pos(tag, pos))
    });
    homograph
      .map(|(_, ph)| ph)
      .or_else(|| self.normal.get(lower))
      .cloned()
  }

  /// Asks the g2p model, for a word that isn't in the dictionary.
  fn predict(&mut self, lower: String) -> Vec<usize> {
    if let Some(phonemes) = self.cache.as_mut().and_then(|cache| cache.get(&lower)) {
      return phonemes.clone();
    }
    let phonemes = self.g2p.inference(self.char2idx(&lower));
    if let Some(cache) = &mut self.cache {
      cache.put(lower, phonemes.clone());
    }
    phonemes
  }

  pub fn phonemize(&mut self, text: &str) -> Vec<Vec<&'static str>> {
    let vec_indices = self.phonemize_indices(text);
    vec_indices
      .iter()
      .map(|indices| self.idx2ph(indices))
      .collect()
  }

  fn post_process(&self, words: &Vec<&str>, phonemes: &mut Vec<Vec<usize>>) {
    // the -> dh ax, but will become dh iy when followed by a vowel
    for (i, w) in words.iter().enumerate() {
      if w.to_lowercase() == "the" && i + 1 < words.len() {
        // punctuation has no phonemes
        if let Some(next) = phonemes.get(i + 1).and_then(|ph| ph.first()) {
          if EN_VOWELS.contains(self.ph_map.get_by_right(next).unwrap()) {
            phonemes[i] = vec![23, 40];
          }
        }
      }
    }
  }
}
