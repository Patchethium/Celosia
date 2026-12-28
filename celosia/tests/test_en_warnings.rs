//! In a file of its own, because there is only one logger per process.

use std::sync::Mutex;

use celosia::en::Phonemizer;
use log::{LevelFilter, Log, Metadata, Record};

static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Collector;

impl Log for Collector {
  fn enabled(&self, _: &Metadata) -> bool {
    true
  }

  fn log(&self, record: &Record) {
    if record.target().starts_with("celosia") {
      WARNINGS.lock().unwrap().push(record.args().to_string());
    }
  }

  fn flush(&self) {}
}

fn warnings() -> Vec<String> {
  std::mem::take(&mut WARNINGS.lock().unwrap())
}

#[test]
fn test_unknown_characters_are_warned_about() {
  log::set_logger(&Collector).unwrap();
  log::set_max_level(LevelFilter::Warn);
  let mut phonemizer = Phonemizer::default();

  // what is read, or left out on purpose
  phonemizer.phonemize_symbols("“Café” – it’s a blorfzig: 50% [off]… (rock-n-roll)!");
  phonemizer.phonemize("“Café” – it’s a blorfzig: 50% [off]… (rock-n-roll)!");
  assert_eq!(warnings(), Vec::<String>::new());

  phonemizer.phonemize_symbols("a жук plays");
  let found = warnings();
  assert_eq!(found.len(), 1);
  assert!(found[0].contains("\"жук\""), "{found:?}");
  phonemizer.phonemize("Привет world");
  assert_eq!(warnings().len(), 1);

  assert_eq!(phonemizer.char2idx("ařb"), [3, 0, 4]);
  let found = warnings();
  assert_eq!(found.len(), 1);
  assert!(found[0].contains("'ř'"), "{found:?}");
}
