use clap::Parser;
mod en;
mod g2p;
mod zh;
use en::pack_en;
use zh::pack_zh;

#[derive(Parser, Debug)]
#[command(version)]
struct Args {
  /// The language to use
  #[arg(short, long, default_value = "en")]
  lang: String,
  /// The path to the assets
  #[arg(short, long, default_value = "assets")]
  assets: String,
  /// The output path: a file for `en`, a directory for `zh`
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
    "zh" => {
      pack_zh(&assets, &output).unwrap();
    }
    _ => {
      eprintln!("Unsupported language: {}", lang);
      return;
    }
  }
}
