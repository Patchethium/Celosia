//! The Python module `celosia._celosia`. It only converts types: whatever changes the phonemes belongs in
//! the `celosia` crate, so that Python and Rust give the same.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use celosia::symbol::{Language, Options, Symbol};
use celosia::{en, ja, zh};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyList, PyType};

/// How many words that aren't in the dictionary keep their phonemes. A corpus repeats them, and the g2p model
/// takes most of the time for English.
const ENGLISH_CACHE: usize = 1 << 16;

enum Frontend {
  English(Box<en::Phonemizer>),
  Japanese(Box<ja::Phonemizer>),
  Mandarin(Box<zh::Phonemizer>),
}

impl Frontend {
  fn new(language: Language, options: Options) -> anyhow::Result<Self> {
    Ok(match language {
      Language::English => {
        let mut phonemizer = en::Phonemizer::default();
        phonemizer.options = options;
        phonemizer.set_cache_size(ENGLISH_CACHE);
        Self::English(Box::new(phonemizer))
      }
      Language::Japanese => {
        let mut phonemizer = ja::Phonemizer::new()?;
        phonemizer.options = options;
        Self::Japanese(Box::new(phonemizer))
      }
      Language::Mandarin => {
        let mut phonemizer = zh::Phonemizer::new()?;
        phonemizer.options = options;
        Self::Mandarin(Box::new(phonemizer))
      }
    })
  }

  /// Another one for a new thread, sharing the models where it can.
  fn fork(&self, options: Options) -> anyhow::Result<Self> {
    match self {
      Self::English(phonemizer) => Ok(Self::English(phonemizer.clone())),
      Self::Japanese(_) => Self::new(Language::Japanese, options),
      Self::Mandarin(phonemizer) => Ok(Self::Mandarin(phonemizer.clone())),
    }
  }

  fn phonemize(&mut self, text: &str) -> anyhow::Result<Vec<Symbol>> {
    match self {
      Self::English(phonemizer) => Ok(phonemizer.phonemize_symbols(text)),
      Self::Japanese(phonemizer) => phonemizer.phonemize(text),
      Self::Mandarin(phonemizer) => phonemizer.phonemize(text),
    }
  }
}

fn parse_language(code: &str) -> PyResult<Language> {
  [Language::English, Language::Japanese, Language::Mandarin]
    .into_iter()
    .find(|language| language.code() == code)
    .ok_or_else(|| {
      PyValueError::new_err(format!(
        "unknown language '{code}', expected 'en', 'ja' or 'zh'"
      ))
    })
}

enum Failure {
  Load(String),
  Text(String),
  Panic(String),
}

impl Failure {
  fn load(error: anyhow::Error) -> Self {
    Self::Load(format!("could not load the phonemizer: {error:#}"))
  }
}

impl From<Failure> for PyErr {
  fn from(failure: Failure) -> Self {
    match failure {
      Failure::Load(message) | Failure::Panic(message) => PyRuntimeError::new_err(message),
      Failure::Text(message) => PyValueError::new_err(message),
    }
  }
}

/// See `_celosia.pyi` for the documentation.
#[pyclass(frozen, module = "celosia")]
struct Phonemizer {
  language: Language,
  options: Options,
  /// Not used itself, only forked.
  original: Mutex<Frontend>,
  /// The loaded frontends that no thread is using. Each call takes one and puts it back.
  idle: Mutex<Vec<Frontend>>,
}

impl Phonemizer {
  fn take(&self) -> Result<Frontend, Failure> {
    let idle = self.idle.lock().unwrap().pop();
    match idle {
      Some(frontend) => Ok(frontend),
      None => self
        .original
        .lock()
        .unwrap()
        .fork(self.options)
        .map_err(Failure::load),
    }
  }

  fn put_back(&self, frontend: Frontend) {
    self.idle.lock().unwrap().push(frontend);
  }

  /// Phonemizes one text. A frontend that panicked is dropped, as its state is unknown.
  fn run(&self, frontend: &mut Option<Frontend>, text: &str) -> Result<Vec<Symbol>, Failure> {
    let mut current = match frontend.take() {
      Some(current) => current,
      None => self.take()?,
    };
    let result = catch_unwind(AssertUnwindSafe(|| current.phonemize(text)))
      .map_err(|_| Failure::Panic(format!("the phonemizer panicked on {text:?}")))?;
    *frontend = Some(current);
    result.map_err(|e| Failure::Text(format!("could not phonemize {text:?}: {e:#}")))
  }

  /// What one thread does: takes the next text until none is left, or until any thread fails.
  fn work(
    &self,
    texts: &[String],
    next: &AtomicUsize,
    failed: &AtomicBool,
  ) -> Result<Vec<(usize, Vec<Symbol>)>, Failure> {
    let mut frontend = None;
    let mut done = Vec::new();
    let mut result = Ok(());
    while !failed.load(Ordering::Relaxed) {
      let i = next.fetch_add(1, Ordering::Relaxed);
      let Some(text) = texts.get(i) else {
        break;
      };
      match self.run(&mut frontend, text) {
        Ok(symbols) => done.push((i, symbols)),
        Err(failure) => {
          failed.store(true, Ordering::Relaxed);
          result = Err(failure);
        }
      }
    }
    if let Some(frontend) = frontend {
      self.put_back(frontend);
    }
    result.map(|_| done)
  }

  fn run_batch(&self, texts: &[String], threads: usize) -> Result<Vec<Vec<Symbol>>, Failure> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut results = vec![Vec::new(); texts.len()];
    let work = || self.work(texts, &next, &failed);
    let parts = thread::scope(|scope| {
      let others: Vec<_> = (1..threads).map(|_| scope.spawn(work)).collect();
      let mut parts = vec![work()];
      parts.extend(others.into_iter().map(|t| t.join().unwrap()));
      parts
    });
    for part in parts {
      for (i, symbols) in part? {
        results[i] = symbols;
      }
    }
    Ok(results)
  }
}

#[pymethods]
impl Phonemizer {
  #[new]
  #[pyo3(signature = (language, *, word_boundaries = true, leading_sil = true))]
  fn new(
    py: Python<'_>,
    language: &str,
    word_boundaries: bool,
    leading_sil: bool,
  ) -> PyResult<Self> {
    let language = parse_language(language)?;
    let options = Options {
      word_boundaries,
      leading_sil,
    };
    let original = py
      .detach(|| Frontend::new(language, options))
      .map_err(Failure::load)?;
    Ok(Self {
      language,
      options,
      original: Mutex::new(original),
      idle: Mutex::new(Vec::new()),
    })
  }

  #[getter]
  fn language(&self) -> &'static str {
    self.language.code()
  }

  fn phonemize<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let symbols = py.detach(|| {
      let mut frontend = None;
      let result = self.run(&mut frontend, text);
      if let Some(frontend) = frontend {
        self.put_back(frontend);
      }
      result
    })?;
    Converter::new(py)?.convert(&symbols)
  }

  #[pyo3(signature = (texts, *, threads = 1))]
  fn phonemize_batch<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    threads: usize,
  ) -> PyResult<Bound<'py, PyList>> {
    if threads == 0 {
      return Err(PyValueError::new_err("threads must be at least 1"));
    }
    let threads = threads.min(texts.len());
    let results = py.detach(|| self.run_batch(&texts, threads))?;
    let mut converter = Converter::new(py)?;
    let lists = PyList::empty(py);
    for symbols in &results {
      lists.append(converter.convert(symbols)?)?;
    }
    Ok(lists)
  }

  fn __repr__(&self) -> String {
    let flag = |value| if value { "True" } else { "False" };
    format!(
      "Phonemizer('{}', word_boundaries={}, leading_sil={})",
      self.language.code(),
      flag(self.options.word_boundaries),
      flag(self.options.leading_sil),
    )
  }
}

/// Makes `celosia.Symbol`s. Equal ones are the same object, which saves most of the time and memory for a
/// corpus.
struct Converter<'py> {
  py: Python<'py>,
  class: Bound<'py, PyType>,
  made: HashMap<Symbol, Bound<'py, PyAny>>,
}

impl<'py> Converter<'py> {
  fn new(py: Python<'py>) -> PyResult<Self> {
    static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    Ok(Self {
      py,
      class: CLASS.import(py, "celosia._symbol", "Symbol")?.clone(),
      made: HashMap::new(),
    })
  }

  fn convert(&mut self, symbols: &[Symbol]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(self.py);
    for symbol in symbols {
      if !self.made.contains_key(symbol) {
        let fields = (
          symbol.phoneme,
          symbol.label.to_string(),
          symbol.language.code(),
        );
        self.made.insert(*symbol, self.class.call1(fields)?);
      }
      list.append(&self.made[symbol])?;
    }
    Ok(list)
  }
}

#[pymodule]
fn _celosia(m: &Bound<'_, PyModule>) -> PyResult<()> {
  // Rust's warnings go to Python's `logging`. This only fails if there is a logger already
  let _ = pyo3_log::Logger::new(m.py(), pyo3_log::Caching::LoggersAndLevels)?
    .filter(log::LevelFilter::Warn)
    .install();
  m.add("__version__", env!("CARGO_PKG_VERSION"))?;
  m.add_class::<Phonemizer>()
}
