use clap::Parser;
mod en;
mod g2p;
mod ngram;
mod zh;
use en::pack_en;
use ngram::pack_ngram;
use zh::pack_zh;

#[derive(Parser, Debug)]
#[command(version)]
struct Args {
  /// What to pack: `en`, `en-ngram` or `zh`
  #[arg(short, long, default_value = "en")]
  lang: String,
  /// The path to the assets. `en-ngram` needs none
  #[arg(short, long, default_value = "assets")]
  assets: String,
  /// The output path: a file for `en` and `en-ngram`, a directory for `zh`
  #[arg(short, long, default_value = "assets/en.pack.zst")]
  output: String,
}

fn main() {
  let args = Args::parse();
  let lang = args.lang;
  let assets = args.assets;
  let output = args.output;
  match lang.as_str() {
    "en" => {
      pack_en(&assets, &output).unwrap();
    }
    "en-ngram" => {
      pack_ngram(&output).unwrap();
    }
    "zh" => {
      pack_zh(&assets, &output).unwrap();
    }
    _ => {
      eprintln!("Unsupported language: {}", lang);
      return;
    }
  }
}
