//! # English phonemizer module
//! This module contains the English specific functionalities.
//!
//! The most common usage is as follows:
//! ```
//! use celosia::en::Phonemizer as EnPhonemizer;
//! let mut phonemizer = EnPhonemizer::default();
//! // to specify the cache size
//! // let phonemizer = Phonemizer::new(NonZeroUsize(128).unwrap())
//! let text = "Printing, in the only sense with which we are at present concerned.";
//! let phonemes = phonemizer.phonemize(text);
//! println!("{:?}", phonemes);
//! ```
//! For a flat list with pauses and word boundaries, as the other languages have, use
//! [`Phonemizer::phonemize_symbols`].
//! ### Numbers
//! Numbers, money, dates, times and common abbreviations are spelled out as words before the
//! dictionary lookup, see [`Normalizer`].
//! ### Acronyms
//! "FBI", "APIs" and the end of "MySQL" are read letter by letter, as one word.

pub(crate) mod acronym;
pub(crate) mod constant;
pub(crate) mod phonemizer;

pub mod ngram;
pub mod normalizer;
pub mod tagger;
pub mod tokenizer;

// re-exports
pub use crate::symbol::Options;
pub use constant::{EN_ALPHABET, EN_PHONEME, PHONEMIZER_DATA};
pub use normalizer::Normalizer;
pub use phonemizer::parse_data;
pub use phonemizer::Phonemizer;
pub use phonemizer::{HomoDict, NormalDict, PhonemizerData};
pub use tagger::{TaggerClasses, TaggerTagdict, TaggerWeight};
