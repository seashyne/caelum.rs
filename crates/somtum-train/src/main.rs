//! somtum trainer: CTC line recognizer training without Python. The model and
//! preprocessing match `train/model.py` and `train/data.py`; checkpoints are
//! Burnpack files, and `--export` writes the `rec.onnx` that `caelum-ocr` loads.

mod data;
mod model;
mod onnx;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use burn::nn::loss::CTCLossConfig;
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::store::{BurnpackStore, ModuleSnapshot, SafetensorsStore};
use burn::tensor::activation::log_softmax;
use clap::Parser;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use data::{load_batch, Charset, Manifest};

#[derive(Parser, Debug)]
#[command(about = "Train the somtum line recognizer")]
struct Args {
    /// TSV: image path (relative to the manifest) and transcript.
    #[arg(long)]
    train: Option<PathBuf>,
    #[arg(long)]
    val: Option<PathBuf>,
    /// Reuse a charset instead of building one from the transcripts.
    #[arg(long)]
    dict: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 40)]
    epochs: usize,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    #[arg(long, default_value_t = 256)]
    hidden: usize,
    /// Threads used to preprocess images.
    #[arg(long, default_value_t = 8)]
    workers: usize,
    #[arg(long)]
    aug: bool,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Pad every batch to this width; one kernel shape is the stable and fast
    /// path on the Arc B580. Without it, batches bucket to the next fixed width.
    #[arg(long)]
    pad_to: Option<usize>,
    /// Continue from a run directory's last checkpoint.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Start from weights in a safetensors file whose keys are this crate's
    /// parameter paths (`conv1.weight`, `bn1.gamma`, `fc.weight`, ...).
    #[arg(long)]
    init_from: Option<PathBuf>,
    /// Ignore the checkpoint's best CER (a different validation set).
    #[arg(long)]
    reset_best: bool,
    /// Write the best model as the `rec.onnx` that caelum-ocr loads.
    #[arg(long)]
    export: Option<PathBuf>,
    /// Debug: preprocess one image (no augmentation) and write the raw f32
    /// `(3, 48, W)` tensor to this file, then exit.
    #[arg(long, hide = true)]
    dump_prep: Option<PathBuf>,
    /// Print the loss every N batches (0 disables).
    #[arg(long, default_value_t = 50)]
    log_every: usize,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct Meta {
    epoch: usize,
    best: f32,
    best_epoch: Option<usize>,
    hidden: usize,
    classes: usize,
    chars: Vec<char>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(out) = &args.dump_prep {
        let src = args
            .train
            .as_ref()
            .context("--dump-prep needs --train <image>")?;
        let mut rng = StdRng::seed_from_u64(0);
        let (x, w) = data::prep(src, false, &mut rng)?;
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes)?;
        println!("{} width {w}", out.display());
        return Ok(());
    }
    anyhow::ensure!(args.workers > 0, "--workers must be positive");
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers)
        .build_global();

    let device = Device::default().autodiff();
    println!("device: {device:?}");

    std::fs::create_dir_all(&args.out)?;

    let train = match &args.train {
        Some(p) => Manifest::read(p)?,
        None => {
            anyhow::ensure!(
                args.resume.is_some() || args.init_from.is_some(),
                "--train is required unless --resume or --init-from is given"
            );
            Manifest { rows: Vec::new() }
        }
    };
    anyhow::ensure!(
        args.epochs == 0 || !train.rows.is_empty(),
        "no training rows; pass --train"
    );
    let val = match &args.val {
        Some(p) => Manifest::read(p)?,
        None => Manifest { rows: Vec::new() },
    };

    let resumed = match &args.resume {
        Some(run) => Some(read_meta(run).with_context(|| format!("resuming {}", run.display()))?),
        None => None,
    };
    let charset = match &args.dict {
        Some(p) => Charset::load(p)?,
        None if !train.rows.is_empty() || !val.rows.is_empty() => Charset::from_texts(
            &train
                .rows
                .iter()
                .chain(val.rows.iter())
                .map(|(_, t)| t.clone())
                .collect::<Vec<_>>(),
        ),
        // An export-only run from a checkpoint carries its own dictionary.
        None => Charset::from_chars(
            resumed
                .as_ref()
                .context("no --dict and no transcripts; pass --dict")?
                .chars
                .clone(),
        ),
    };
    charset.save(&args.out.join("dict.txt"))?;

    let mut model = model::Crnn::new(charset.classes(), args.hidden, &device);
    // train.py's AdamW(lr=args.lr, weight_decay=1e-4): PyTorch's default eps is
    // 1e-8, Burn's is 1e-5, and the gradient norm is clipped at 5.0.
    let mut optim: ModuleOptimizer = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_epsilon(1e-8)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(5.0)))
        .init()
        .into();
    let mut start_epoch = 1;
    let mut best = f32::INFINITY;
    let mut best_epoch: Option<usize> = None;

    if let Some(meta) = resumed {
        anyhow::ensure!(
            meta.classes == charset.classes(),
            "checkpoint has {} classes, this run {}",
            meta.classes,
            charset.classes()
        );
        let run = args.resume.as_ref().expect("meta came from --resume");
        let mut store = BurnpackStore::from_file(run.join("last"));
        model
            .load_from(&mut store)
            .context("loading last checkpoint")?;
        start_epoch = meta.epoch + 1;
        best = meta.best;
        best_epoch = meta.best_epoch;
        if args.reset_best {
            best = f32::INFINITY;
            best_epoch = None;
        }
        println!(
            "resumed {} at epoch {start_epoch}, best {best:.4}, lr {:.2e}",
            run.display(),
            cosine_lr(args.lr, start_epoch, args.epochs)
        );
    }
    if let Some(path) = &args.init_from {
        let mut store = SafetensorsStore::from_file(path).allow_partial(true);
        model
            .load_from(&mut store)
            .with_context(|| format!("loading weights {}", path.display()))?;
        println!("loaded weights from {}", path.display());
    }

    // Export-only runs (--epochs 0) still validate when a val set is given.
    if args.epochs == 0 && !val.rows.is_empty() {
        let val_cer = evaluate(&model, &val, &charset, args.batch, args.pad_to)?;
        println!("val CER {val_cer:.4} over {} lines", val.rows.len());
    }

    let ctc = CTCLossConfig::new()
        .with_blank(0)
        .with_zero_infinity(true)
        .init();
    let mut rng = StdRng::seed_from_u64(args.seed);

    for epoch in start_epoch..=args.epochs {
        let lr = cosine_lr(args.lr, epoch, args.epochs);
        let mut order: Vec<usize> = (0..train.rows.len()).collect();
        order.shuffle(&mut rng);

        let t0 = Instant::now();
        let mut total = 0.0f64;
        let mut batches = 0usize;
        for (bi, chunk) in order.chunks(args.batch).enumerate() {
            if chunk.len() < 2 {
                continue;
            }
            let items: Vec<(PathBuf, String)> =
                chunk.iter().map(|&i| train.rows[i].clone()).collect();
            let seed = args.seed ^ ((epoch as u64) << 32) ^ bi as u64;
            let load_start = Instant::now();
            let b = load_batch(&items, &charset, args.aug, seed, args.pad_to)?.keep_ctc_viable();
            let load_secs = load_start.elapsed().as_secs_f32();
            if b.n < 2 {
                continue;
            }

            let step_start = Instant::now();
            let x = Tensor::<4>::from_data(b.tensor_data(), &device);
            let logits = model.forward(x); // (T, N, C)
            let logp = log_softmax(logits, 2);
            let targets = Tensor::<2, Int>::from_data(b.targets_data(), &device);
            let input_lengths = Tensor::<1, Int>::from_data(
                burn::tensor::TensorData::new(b.input_lengths.clone(), [b.n]),
                &device,
            );
            let target_lengths = Tensor::<1, Int>::from_data(
                burn::tensor::TensorData::new(b.target_lengths.clone(), [b.n]),
                &device,
            );
            // PyTorch's CTCLoss(mean) divides each sample by its target length
            // before averaging; Burn returns the raw per-sample sums.
            let loss = (ctc.forward(logp, targets, input_lengths, target_lengths.clone())
                / target_lengths.float())
            .mean();
            let loss_value: f32 = loss.clone().into_scalar();
            let grads = loss.backward();
            let gp = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, gp);

            total += loss_value as f64;
            batches += 1;
            if args.log_every > 0 && bi % args.log_every == 0 {
                println!(
                    "  epoch {epoch} batch {bi} loss {loss_value:.4} (load {load_secs:.2}s step {:.2}s, {:.1}s)",
                    step_start.elapsed().as_secs_f32(),
                    t0.elapsed().as_secs_f32()
                );
            }
        }
        let train_loss = total / batches.max(1) as f64;

        let val_cer = if val.rows.is_empty() {
            f32::NAN
        } else {
            evaluate(&model, &val, &charset, args.batch, args.pad_to)?
        };
        println!(
            "epoch {epoch:3}  loss {train_loss:.4}  val CER {val_cer:.4}  ({:.0}s)",
            t0.elapsed().as_secs_f32()
        );

        if val_cer < best {
            best = val_cer;
            best_epoch = Some(epoch);
            save(&model, &args.out.join("best"))?;
            println!("  best -> {}", args.out.join("best.bpk").display());
        }
        save(&model, &args.out.join("last"))?;
        write_meta(
            &args.out,
            &Meta {
                epoch,
                best,
                best_epoch,
                hidden: args.hidden,
                classes: charset.classes(),
                chars: charset.chars.clone(),
            },
        )?;
    }
    if let Some(path) = &args.export {
        if let Some(epoch) = best_epoch.filter(|_| args.epochs > 0) {
            // The best epoch, not the last one, is what gets published.
            let device = Device::default();
            let mut best_model = model::Crnn::new(charset.classes(), args.hidden, &device);
            let mut store = BurnpackStore::from_file(args.out.join("best"));
            best_model
                .load_from(&mut store)
                .with_context(|| format!("loading best checkpoint (epoch {epoch})"))?;
            onnx::export(&best_model, path)?;
            println!("exported best (epoch {epoch}) to {}", path.display());
        } else {
            onnx::export(&model.valid(), path)?;
            println!("exported to {}", path.display());
        }
    }
    println!("best val CER {best:.4} at epoch {best_epoch:?}");
    Ok(())
}

fn cosine_lr(base: f64, epoch: usize, epochs: usize) -> f64 {
    let t = (epoch.saturating_sub(1)) as f64 / epochs.max(1) as f64;
    base * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())
}

fn save(model: &model::Crnn, stem: &Path) -> Result<()> {
    let mut store = BurnpackStore::from_file(stem).overwrite(true);
    model.save_into(&mut store)?;
    Ok(())
}

fn read_meta(run: &Path) -> Result<Meta> {
    let text = std::fs::read_to_string(run.join("meta.json"))?;
    Ok(serde_json::from_str(&text)?)
}

fn write_meta(run: &Path, meta: &Meta) -> Result<()> {
    std::fs::write(run.join("meta.json"), serde_json::to_string_pretty(meta)?)?;
    Ok(())
}

/// Greedy CTC decode, stopping at each sample's own frame count (the runtime's
/// `ctc(..., widths[k])`).
fn greedy(ids: &[i64], frames: &[i64], n: usize, charset: &Charset) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    for b in 0..n {
        let end = (frames[b] as usize).max(1);
        let mut seq = Vec::new();
        let mut prev = 0i64;
        for t in 0..end {
            let i = ids[t * n + b];
            if i != 0 && i != prev {
                seq.push(i as usize);
            }
            prev = i;
        }
        out.push(charset.decode(&seq));
    }
    out
}

fn cer(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hypothesis.chars().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rc) in r.iter().enumerate() {
        let mut cur = vec![i + 1; h.len() + 1];
        for (j, hc) in h.iter().enumerate() {
            cur[j + 1] = (prev[j + 1] + 1)
                .min(cur[j] + 1)
                .min(prev[j] + usize::from(rc != hc));
        }
        prev = cur;
    }
    prev[h.len()] as f64 / r.len() as f64
}

fn evaluate(
    model: &model::Crnn,
    val: &Manifest,
    charset: &Charset,
    batch: usize,
    pad_to: Option<usize>,
) -> Result<f32> {
    let valid = model.valid();
    let vdev = valid.device();
    let mut total = 0.0f64;
    let mut count = 0usize;
    for chunk in val.rows.chunks(batch) {
        let b = load_batch(chunk, charset, false, 0, pad_to)?;
        let x = Tensor::<4>::from_data(b.tensor_data(), &vdev);
        let logits = valid.forward(x);
        let ids = logits.argmax(2).to_data(); // (T, N); backend int dtype varies
        let ids: Vec<i64> = ids.try_to_vec_as()?;
        let preds = greedy(&ids, &b.input_lengths, b.n, charset);
        for (reference, hypothesis) in b.texts.iter().zip(preds.iter()) {
            total += cer(reference, hypothesis);
            count += 1;
        }
    }
    Ok((total / count.max(1) as f64) as f32)
}
