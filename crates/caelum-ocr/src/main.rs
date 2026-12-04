//! `ocr-rs` — OpenThai2.2 line OCR in pure Rust (tract, no Python, no OpenCV).
//!
//! ```text
//! ocr-rs read page.png [--model-dir DIR] [--json]
//! ```

mod det;
mod engine;
mod geom;
mod layout;
mod nine;
mod rec;
mod text;
mod thai;
mod words;

use std::path::PathBuf;

use anyhow::{bail, Result};

fn usage() -> ! {
    eprintln!(
        "ocr-rs {}\n\n\
         usage:\n  \
         ocr-rs read <image> [--model-dir DIR] [--json]\n\n\
         env:\n  \
         OCR_MODEL_DIR   model folder (default ./models/OpenThai2.2-OCR-Text-20261127)",
        env!("CARGO_PKG_VERSION")
    );
    std::process::exit(2);
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let mut json = false;
    let mut model_dir: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--model-dir" => {
                i += 1;
                match args.get(i) {
                    Some(d) => model_dir = Some(PathBuf::from(d)),
                    None => bail!("--model-dir needs a value"),
                }
            }
            "-h" | "--help" => usage(),
            other if other.starts_with("--") => bail!("unknown flag {other}"),
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    if positional.len() != 2 || positional[0] != "read" {
        usage();
    }
    let path = PathBuf::from(&positional[1]);
    let dir = model_dir.unwrap_or_else(engine::default_model_dir);
    let img = engine::load_image(&path)?;
    let mut engine = engine::Engine::load(&dir)?;
    let page = engine.read(&img)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&page)?);
    } else {
        println!("{}", page.text);
        eprintln!(
            "det {:.0} ms, rec {:.0} ms, {} lines",
            page.timing.det_ms, page.timing.rec_ms, page.timing.n_lines
        );
    }
    Ok(())
}
