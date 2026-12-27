//! # Mandarin phonemizer module
//! Needs the `zh` feature.
//!
//! ```
//! use celosia::zh::Phonemizer as ZhPhonemizer;
//! let mut phonemizer = ZhPhonemizer::new().unwrap();
//! for symbol in phonemizer.phonemize("今天天气很好。").unwrap() {
//!   println!("{} {}", symbol.phoneme, symbol.label);
//! }
//! ```
//!
//! English words and letters in the text are read by the English phonemizer, see [`Phonemizer`].

pub(crate) mod constant;
pub(crate) mod english;
pub(crate) mod lexicon;
pub(crate) mod normalizer;
pub(crate) mod phonemizer;
pub(crate) mod pinyin;
pub(crate) mod polyphone;
pub(crate) mod sandhi;

// re-exports
pub use constant::{ZH_FINAL, ZH_INITIAL};
pub use normalizer::Normalizer;
pub use crate::symbol::Options;
pub use phonemizer::Phonemizer;
pub use polyphone::{PolyphoneData, Tensor, TensorData};
