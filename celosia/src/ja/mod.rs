//! # Japanese phonemizer module
//! Needs the `ja` feature.
//!
//! ```
//! use celosia::ja::Phonemizer as JaPhonemizer;
//! let mut phonemizer = JaPhonemizer::new().unwrap();
//! for symbol in phonemizer.phonemize("今日はいい天気ですね。").unwrap() {
//!   println!("{} {}", symbol.phoneme, symbol.label);
//! }
//! ```

pub(crate) mod constant;
pub(crate) mod english;
pub(crate) mod phonemizer;

// re-exports
pub use constant::JA_PHONEME;
pub use crate::symbol::Options;
pub use phonemizer::Phonemizer;
