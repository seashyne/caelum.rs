//! Caelum CLI: Pure Rust ARMv9-first LLM Inference Engine for Celestia, Astraea & Lenout.

// Pre-existing style lints from the Rust 1.100 clippy set (mostly test helpers).
#![allow(
    clippy::manual_is_multiple_of,
    clippy::needless_borrows_for_generic_args
)]

mod convert;
mod json;
mod lenout;
mod scheduler;
mod server;
mod tools;
mod web_assets;

use caelum_core::{
    dequantize_slice, f32_to_f16, quantize_row_q4_0, quantize_row_q4_k, quantize_row_q6_k,
    quantize_row_q8_0, quantize_row_q8_k, BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K,
    DType, Result, TensorBuf, TensorView, QK_K,
};
use caelum_gguf::{write_streaming, GgufFile, GgufValue, StreamTensor, TensorInfo};
use caelum_kernels::{Backend, CpuBackend, CpuCaps};
#[cfg(feature = "gpu")]
use caelum_kernels::GpuContext;
use caelum_models::{
    write_synthetic_celestia_gguf, CaelumModel, CelestiaConfig, KvDiskCache, KvPrecision,
    SamplerConfig, MIN_PREFIX_TOKENS,
};
use caelum_tokenizer::{ChatMessage, ChatRole, ChatTemplate, SchemaGrammar, Tokenizer};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
#[cfg(feature = "gpu")]
use std::sync::Arc;
use std::time::Instant;

/// Checks available system RAM (on Linux `/proc/meminfo`) to avoid OOM/swap thrashing when
/// repacking large GGUF files into a second in-memory copy.
pub(crate) fn should_repack_for_ram(model_bytes: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        let avail_bytes = (kb as usize).saturating_mul(1024);
                        // Repacking allocates ~1.0x model_bytes in RAM on top of page cache.
                        if model_bytes > avail_bytes * 55 / 100 {
                            eprintln!(
                                "[Caelum] Skipping CPU weight repack ({:.1} GB model vs {:.1} GB free RAM) — using zero-copy mmap.",
                                model_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                avail_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            );
                            return false;
                        }
                    }
                    break;
                }
            }
        }
    }
    let _ = model_bytes;
    true
}

fn load_model_for_cli<'a>(
    gguf: &'a GgufFile,
    backend: &CpuBackend,
    max_ctx: Option<usize>,
    kv_precision: KvPrecision,
    enable_repack: bool,
    use_gpu: bool,
) -> Result<(CaelumModel<'a>, String)> {
    if use_gpu {
        #[cfg(feature = "gpu")]
        {
            let arch = gguf.architecture().unwrap_or("llama");
            if caelum_models::gpu_supported_arch(arch) {
                let gpu = Arc::new(GpuContext::new()?);
                let label = format!("wgpu {}", gpu.device_summary());
                let model = CaelumModel::from_gguf_gpu(gguf, gpu, max_ctx)?;
                gguf.advise_dontneed();
                return Ok((model, label));
            }
            eprintln!(
                "[Caelum] Architecture '{arch}' runs on CPU SIMD (GPU kernel coming soon); falling back to {} ({} threads).",
                backend.name(),
                backend.num_threads()
            );
            let mut model = CaelumModel::from_gguf_with_kv(gguf, max_ctx, kv_precision)?;
            if enable_repack && should_repack_for_ram(gguf.file_size()) {
                model.optimize_for_backend(backend);
            }
            let label = format!("{} | {} threads (CPU fallback)", backend.name(), backend.num_threads());
            Ok((model, label))
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (gguf, backend, max_ctx, kv_precision, enable_repack);
            Err(caelum_core::CaelumError::Runtime(
                "--gpu requires compiling with `--features gpu` (cargo build --release --features gpu)".into(),
            ))
        }
    } else {
        let mut model = CaelumModel::from_gguf_with_kv(gguf, max_ctx, kv_precision)?;
        if enable_repack && should_repack_for_ram(gguf.file_size()) {
            model.optimize_for_backend(backend);
        }
        let label = format!("{} | {} threads", backend.name(), backend.num_threads());
        Ok((model, label))
    }
}

fn print_usage() {
    println!(
        r#"Caelum v{} — Zero-Dependency Pure Rust ARMv9-first LLM Inference Engine

USAGE:
  caelum info
  caelum inspect <model.gguf>
  caelum quantize <in.gguf> <out.gguf> [--type q8_0|q4_0|q4_k|q6_k|q4_k_m|f16]
  caelum convert <hf-dir> <out.gguf> [--type f16|f32|bf16] [--name NAME]
  caelum run <model.gguf> -p "<prompt>" [OPTIONS]
  caelum chat <model.gguf> [--system "..."] [--kv-q8] [--ctx 4096] [--threads N] [--gpu] [--kv-cache-dir DIR]
  caelum propose <model.gguf> --mode <mode> -p "<prompt>" [--kv-q8] [--threads N] [--max-tokens 512] [--gpu]
  caelum serve <model.gguf> [--host 127.0.0.1] [--port 8000] [--slots 4] [--kv-q8] [--threads N] [--ctx 2048] [--gpu] [--kv-cache-dir DIR]
  caelum bench [--dim 2048] [--iters 200] [--threads N] [--gpu]
  caelum demo-celestia [--save <path.gguf>] [--threads N]

OPTIONS:
  -p, --prompt <TEXT>     User prompt text
  --system <TEXT>         Optional system prompt
  --max-tokens <N>        Maximum tokens to generate (default: 256)
  --temp <FLOAT>          Sampling temperature, 0 = greedy (default: 0.7)
  --top-k <N>             Top-K sampling cutoff (default: 40; 0 = disabled)
  --top-p <FLOAT>         Top-P nucleus sampling cutoff (default: 0.9)
  --min-p <FLOAT>         Min-P cutoff relative to the top token (default: 0.0 = disabled)
  --repeat-penalty <F>    Repetition penalty over the recent window (default: 1.1)
  --seed <N>              RNG seed for reproducible sampling (default: 42)
  --spec                  Prompt-lookup speculative decoding (default on; greedy CPU Llama/Qwen)
  --no-spec               Disable speculative decoding
  --kv-cache-dir <DIR>    Persist/reuse prompt KV prefixes on disk (Llama/Qwen, CPU)
  --ctx <N>               Max KV context length (default: model min 4096)
  --slots <N>             Concurrent KV slots for multi-user continuous batching (serve, default: 4)
  --kv-q8                 Use 8-bit Q8_0 quantized KV cache (3.76× less RAM; default on serve/chat)
  --kv-q4                 Use 4-bit Q4_0 quantized KV cache (7.11× less RAM than F32)
  --kv-f32                Use full 32-bit F32 KV cache
  --gpu                   Run inference/benchmark on Vulkan/Metal/DX12 GPU (--features gpu)
  --threads <N>           Worker thread count (default: auto P-core pinning)
  --template <NAME>       Chat template: auto, chatml, qwen3-nothink, llama3, gemma, phi3,
                          deepseek2, deepseek-v1, mistral, celestia, raw
  --no-repack             Disable online 8-row SIMD weight repacking
  --json                  Enable strict JSON Grammar Constrained Decoding
  --raw                   Disable chat template wrapping (alias for --template raw)
"#,
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("[Caelum Error] {e}");
        std::process::exit(1);
    }
}

fn run_cli() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    match args[1].as_str() {
        "info" => cmd_info(),
        "inspect" => {
            let path = args.get(2).ok_or_else(|| {
                caelum_core::CaelumError::Runtime("usage: caelum inspect <model.gguf>".into())
            })?;
            cmd_inspect(path)
        }
        "quantize" => cmd_quantize(&args[2..]),
        "convert" => convert::cmd_convert(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "chat" => cmd_chat(&args[2..]),
        "propose" => cmd_propose(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "demo-celestia" => cmd_demo_celestia(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("Unknown command: {other}\n");
            print_usage();
            Ok(())
        }
    }
}

fn cmd_info() -> Result<()> {
    let caps = CpuCaps::detect();
    let backend = CpuBackend::new(None);
    println!("============================================================");
    println!("  CAELUM ENGINE — SYSTEM & HARDWARE PROFILE");
    println!("============================================================");
    println!("  Version:       v{}", env!("CARGO_PKG_VERSION"));
    println!("  Hardware:      {caps}");
    println!("  Default Pool:  {} threads (P-core pinned)", backend.num_threads());
    #[cfg(feature = "gpu")]
    {
        match GpuContext::new() {
            Ok(gpu) => println!("  GPU (wgpu):    {}", gpu.device_summary()),
            Err(e) => println!("  GPU (wgpu):    unavailable ({e})"),
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        println!("  GPU (wgpu):    disabled (build with --features gpu for Vulkan/Metal/DX12)");
    }
    println!("  Quantization:  F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K (Single & Split-GGUF)");
    println!("  Architectures: llama, qwen2/2.5, qwen2moe, qwen3, qwen3moe, qwen35, deepseek2, gemma2/3/4, phi3/4, starcoder2, mistral, celestia");
    println!("  Accelerators:  x86 AVX-VNNI/AVX2+FMA+F16C (8x4/8x8 Repacked) | ARMv9 NEON+DotProd+I8MM SMMLA | wgpu Vulkan/Metal/DX12");
    println!("============================================================");
    Ok(())
}

fn resolve_template(gguf: &GgufFile, override_name: Option<&str>, raw_mode: bool) -> Result<ChatTemplate> {
    if raw_mode {
        return Ok(ChatTemplate::Raw);
    }
    match override_name {
        None | Some("auto") => Ok(ChatTemplate::from_gguf(gguf)),
        Some(name) => ChatTemplate::from_name(name).ok_or_else(|| {
            caelum_core::CaelumError::Runtime(format!(
                "unknown --template '{name}' (expected: auto, chatml, qwen3-nothink, llama3, deepseek2, deepseek-v1, mistral, celestia, raw)"
            ))
        }),
    }
}

fn cmd_inspect(path: &str) -> Result<()> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(path)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut dtype_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for t in gguf.tensors.values() {
        let entry = dtype_counts.entry(t.dtype.to_string()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += t.byte_size;
    }

    println!("============================================================");
    println!("  CAELUM GGUF INSPECTOR ({elapsed_ms:.2} ms mmap load)");
    println!("============================================================");
    println!("  File:          {path}");
    if gguf.split_count > 1 {
        println!("  Split Shards:  {} files (auto-stitched zero-copy mmap)", gguf.split_count);
    }
    println!("  Size:          {:.2} MB", gguf.file_size() as f64 / (1024.0 * 1024.0));
    println!("  GGUF Version:  v{}", gguf.version);
    println!("  Architecture:  {}", gguf.architecture().unwrap_or("unknown"));
    println!("  Chat Template: {}", ChatTemplate::from_gguf(&gguf).name());
    println!("  Parameters:    {:.2}M", gguf.total_parameters() as f64 / 1e6);
    println!("  Tensors:       {}", gguf.tensors.len());
    println!("  Metadata KVs:  {}", gguf.metadata.len());
    println!("\n  Quantization Breakdown:");
    for (dt, (count, bytes)) in &dtype_counts {
        println!(
            "    {:6} : {:4} tensors ({:.2} MB)",
            dt,
            count,
            *bytes as f64 / (1024.0 * 1024.0)
        );
    }
    println!("\n  Key Metadata:");
    for (k, v) in &gguf.metadata {
        if !k.starts_with("tokenizer.ggml.tokens")
            && !k.starts_with("tokenizer.ggml.merges")
            && !k.starts_with("tokenizer.ggml.scores")
            && !k.starts_with("tokenizer.ggml.token_type")
        {
            println!("    {k} = {v}");
        }
    }
    println!("============================================================");
    Ok(())
}

/// Parses `caelum quantize <in> <out> [--type T]` and rewrites every quantizable tensor.
fn cmd_quantize(args: &[String]) -> Result<()> {
    let mut positional: Vec<String> = Vec::new();
    let mut type_name = String::from("q8_0");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--type" | "-t" => {
                i += 1;
                type_name = args.get(i).cloned().ok_or_else(|| {
                    caelum_core::CaelumError::Runtime("--type requires a value".into())
                })?;
            }
            flag if flag.starts_with('-') => {
                return Err(caelum_core::CaelumError::Runtime(format!(
                    "unknown quantize option '{flag}' (usage: caelum quantize <in.gguf> <out.gguf> [--type q8_0|q4_0|q4_k|q6_k|q4_k_m|f16])"
                )));
            }
            value => positional.push(value.to_string()),
        }
        i += 1;
    }

    let (in_path, out_path) = match positional.as_slice() {
        [src, dst] => (src.clone(), dst.clone()),
        _ => {
            return Err(caelum_core::CaelumError::Runtime(
                "usage: caelum quantize <in.gguf> <out.gguf> [--type q8_0|q4_0|q4_k|q6_k|q4_k_m|f16]".into(),
            ))
        }
    };

    let target = match type_name.to_ascii_lowercase().as_str() {
        "q8_0" => QuantTarget::Plain(DType::Q8_0),
        "q4_0" => QuantTarget::Plain(DType::Q4_0),
        "q4_k" => QuantTarget::Plain(DType::Q4_K),
        "q6_k" => QuantTarget::Plain(DType::Q6_K),
        "q4_k_m" => QuantTarget::Q4KM,
        "f16" => QuantTarget::Plain(DType::F16),
        other => {
            return Err(caelum_core::CaelumError::Runtime(format!(
                "unsupported --type '{other}' (expected q8_0, q4_0, q4_k, q6_k, q4_k_m or f16)"
            )))
        }
    };

    let t0 = Instant::now();
    // Writing over the mmap'd source would truncate the file under our feet.
    if let (Ok(a), Ok(b)) = (
        std::fs::canonicalize(&in_path),
        std::fs::canonicalize(&out_path),
    ) {
        if a == b {
            return Err(caelum_core::CaelumError::Runtime(
                "input and output are the same file".into(),
            ));
        }
    }
    let src = GgufFile::open(&in_path)?;

    let mut plan: Vec<StreamTensor> = Vec::with_capacity(src.tensors.len());
    let mut converted = 0usize;
    let mut kept = 0usize;
    for (name, info) in &src.tensors {
        let out_dtype = target.dtype_for(info);
        if out_dtype == info.dtype {
            kept += 1;
        } else {
            converted += 1;
        }
        plan.push(StreamTensor::new(
            name.clone(),
            info.row_major_dims(),
            out_dtype,
        )?);
    }
    let total_bytes: usize = plan.iter().map(|t| t.byte_len).sum();

    // `general.file_type` describes the whole file, so the source value would be a lie.
    // `split.*` describes the source's sharding; the output is always a single file.
    let metadata = quantize_metadata(&src.metadata, target);

    println!("============================================================");
    println!("  CAELUM QUANTIZER");
    println!("============================================================");
    println!("  Input:         {in_path} ({:.2} MB)", src.file_size() as f64 / 1e6);
    println!("  Output:        {out_path}");
    println!("  Target Type:   {target}");
    println!(
        "  Tensors:       {} total ({converted} requantized, {kept} copied as-is)",
        plan.len()
    );
    println!(
        "  Output Size:   {:.2} MB (source {:.2} MB, {:.1}%)",
        total_bytes as f64 / 1e6,
        src.file_size() as f64 / 1e6,
        total_bytes as f64 * 100.0 / src.file_size() as f64
    );
    println!("------------------------------------------------------------");

    let mut written = 0usize;
    write_streaming(&out_path, &metadata, &plan, |idx, t| {
        let info = &src.tensors[t.name.as_str()];
        let view = src.tensor(&t.name)?;
        let bytes = if t.dtype == info.dtype {
            view.data.to_vec()
        } else {
            requantize_tensor(&view, &info.ggml_dims, t.dtype)?
        };
        written += bytes.len();
        eprintln!(
            "\r  [{:>4}/{}] {:<44} {:>7.1} / {:.1} MB",
            idx + 1,
            plan.len(),
            truncate_name(&t.name, 44),
            written as f64 / 1e6,
            total_bytes as f64 / 1e6,
        );
        Ok(bytes)
    })?;
    eprintln!();

    let out_size = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("------------------------------------------------------------");
    println!(
        "  Wrote {:.2} MB in {:.1} s",
        out_size as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
    println!("============================================================");
    Ok(())
}

fn truncate_name(name: &str, width: usize) -> String {
    if name.chars().count() <= width {
        return name.to_string();
    }
    let tail: String = name
        .chars()
        .skip(name.chars().count() - (width - 1))
        .collect();
    format!("…{tail}")
}

/// Quantization presets accepted by `caelum quantize --type`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum QuantTarget {
    /// Every eligible tensor becomes this dtype.
    Plain(DType),
    /// llama.cpp's Q4_K_M mix: Q6_K for the tensors that dominate output quality.
    Q4KM,
}

impl QuantTarget {
    /// Output dtype for one tensor: 2D-or-higher rows divisible by the target block size get
    /// requantized, everything else (norms, biases, odd row lengths) is copied unchanged.
    fn dtype_for(self, info: &TensorInfo) -> DType {
        let base = match self {
            QuantTarget::Plain(dt) => dt,
            QuantTarget::Q4KM => {
                if q4_k_m_wants_q6_k(&info.name) {
                    DType::Q6_K
                } else {
                    DType::Q4_K
                }
            }
        };
        let inner = info.ggml_dims.first().copied().unwrap_or(0);
        if info.dtype == base
            || info.ggml_dims.len() < 2
            || inner == 0
            || !inner.is_multiple_of(base.block_size())
        {
            info.dtype
        } else {
            base
        }
    }

    fn file_type(self) -> u32 {
        match self {
            QuantTarget::Plain(dt) => ggml_file_type_id(dt),
            QuantTarget::Q4KM => 15,
        }
    }
}

impl std::fmt::Display for QuantTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantTarget::Plain(dt) => write!(f, "{dt}"),
            QuantTarget::Q4KM => write!(f, "Q4_K_M"),
        }
    }
}

/// Tensors Q4_K_M keeps at 6 bits: the value path (`attn_v`), the residual path (`ffn_down`)
/// and the output head, where 4-bit error compounds into visible quality loss.
fn q4_k_m_wants_q6_k(name: &str) -> bool {
    name.contains("attn_v.weight")
        || name.contains("attn_qkv.weight")
        || name.contains("ffn_down.weight")
        || name == "output.weight"
        || name.ends_with(".output.weight")
}

/// Copies source metadata into the output, replacing the file-wide `general.file_type`
/// and dropping `split.*` keys (the output is written as one file).
fn quantize_metadata(
    src: &BTreeMap<String, GgufValue>,
    target: QuantTarget,
) -> Vec<(String, GgufValue)> {
    let mut metadata: Vec<(String, GgufValue)> = src
        .iter()
        .filter(|(k, _)| k.as_str() != "general.file_type" && !k.starts_with("split."))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    metadata.push((
        "general.file_type".to_string(),
        GgufValue::U32(target.file_type()),
    ));
    metadata
}

/// GGML `llama_ftype` id reported through `general.file_type`.
fn ggml_file_type_id(dtype: DType) -> u32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::Q4_0 => 2,
        DType::Q8_0 => 7,
        // "mostly Q4_K" is the closest ftype for an all-Q4_K file; Q4_K_M (15) also mixes Q6_K.
        DType::Q4_K => 14,
        DType::Q6_K => 18,
        DType::Q4_1 => 3,
        DType::Q5_K | DType::BF16 => 0,
    }
}

/// Dequantizes `view` to f32 row by row and re-encodes it as `target`.
fn requantize_tensor(view: &TensorView<'_>, ggml_dims: &[usize], target: DType) -> Result<Vec<u8>> {
    let cols = ggml_dims.first().copied().unwrap_or(0);
    let total = view.num_elements();
    let rows = total / cols;
    let src_row_bytes = view.dtype.byte_size_for(cols)?;
    let out_row_bytes = target.byte_size_for(cols)?;

    let mut out = Vec::with_capacity(rows * out_row_bytes);
    let mut row_f32 = vec![0.0f32; cols];
    let n_blocks = cols / target.block_size();

    let mut q8_blocks = if target == DType::Q8_0 {
        vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n_blocks]
    } else {
        Vec::new()
    };
    let mut q4_blocks = if target == DType::Q4_0 {
        vec![BlockQ4_0 { d: 0, qs: [0; 16] }; n_blocks]
    } else {
        Vec::new()
    };
    let mut q4k_blocks = if target == DType::Q4_K {
        vec![
            BlockQ4_K {
                d: 0,
                dmin: 0,
                scales: [0; 12],
                qs: [0; 128],
            };
            n_blocks
        ]
    } else {
        Vec::new()
    };
    let mut q6k_blocks = if target == DType::Q6_K {
        vec![
            BlockQ6_K {
                ql: [0; 128],
                qh: [0; 64],
                scales: [0; 16],
                d: 0,
            };
            n_blocks
        ]
    } else {
        Vec::new()
    };

    for r in 0..rows {
        let start = r * src_row_bytes;
        let raw = &view.data[start..start + src_row_bytes];
        dequantize_slice(raw, view.dtype, &mut row_f32)?;

        match target {
            DType::Q8_0 => {
                quantize_row_q8_0(&row_f32, &mut q8_blocks);
                for b in &q8_blocks {
                    out.extend_from_slice(&b.d.to_le_bytes());
                    out.extend(b.qs.iter().map(|&q| q as u8));
                }
            }
            DType::Q4_0 => {
                quantize_row_q4_0(&row_f32, &mut q4_blocks);
                for b in &q4_blocks {
                    out.extend_from_slice(&b.d.to_le_bytes());
                    out.extend_from_slice(&b.qs);
                }
            }
            DType::F16 => {
                for &v in &row_f32 {
                    out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            DType::Q4_K => {
                quantize_row_q4_k(&row_f32, &mut q4k_blocks);
                for b in &q4k_blocks {
                    out.extend_from_slice(&b.d.to_le_bytes());
                    out.extend_from_slice(&b.dmin.to_le_bytes());
                    out.extend_from_slice(&b.scales);
                    out.extend_from_slice(&b.qs);
                }
            }
            DType::Q6_K => {
                quantize_row_q6_k(&row_f32, &mut q6k_blocks);
                for b in &q6k_blocks {
                    out.extend_from_slice(&b.ql);
                    out.extend_from_slice(&b.qh);
                    out.extend(b.scales.iter().map(|&s| s as u8));
                    out.extend_from_slice(&b.d.to_le_bytes());
                }
            }
            _ => unreachable!("quantize target validated by the caller"),
        }
    }
    Ok(out)
}

fn cmd_run(args: &[String]) -> Result<()> {
    let Some(model_path) = args.first() else {
        return Err(caelum_core::CaelumError::Runtime(
            "usage: caelum run <model.gguf> -p \"<prompt>\"".into(),
        ));
    };

    let mut prompt = String::from("Hello! Introduce yourself briefly.");
    let mut system: Option<String> = None;
    let mut max_tokens = 256usize;
    let mut temp = 0.7f32;
    let mut top_k = 40usize;
    let mut top_p = 0.9f32;
    let mut max_ctx: Option<usize> = None;
    let mut threads: Option<usize> = None;
    let mut kv_precision = KvPrecision::F32;
    let mut constrain_json = false;
    let mut raw_mode = false;
    let mut template_override: Option<String> = None;
    let mut enable_repack = true;
    let mut use_gpu = false;
    let mut speculative = true;
    let mut min_p = 0.0f32;
    let mut repeat_penalty = 1.1f32;
    let mut seed = 42u64;
    let mut kv_cache_dir: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-p" | "--prompt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    prompt = v.clone();
                }
            }
            "--system" => {
                i += 1;
                system = args.get(i).cloned();
            }
            "--max-tokens" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    max_tokens = v.parse().unwrap_or(256);
                }
            }
            "--temp" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    temp = v.parse().unwrap_or(0.7);
                }
            }
            "--top-k" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    top_k = v.parse().unwrap_or(40);
                }
            }
            "--top-p" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    top_p = v.parse().unwrap_or(0.9);
                }
            }
            "--ctx" => {
                i += 1;
                max_ctx = args.get(i).and_then(|v| v.parse().ok());
            }
            "--kv-f32" => kv_precision = KvPrecision::F32,
            "--kv-q8" => kv_precision = KvPrecision::Q8_0,
            "--kv-q4" => kv_precision = KvPrecision::Q4_0,
            "--gpu" => use_gpu = true,
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|v| v.parse().ok());
            }
            "--template" => {
                i += 1;
                template_override = args.get(i).cloned();
            }
            "--no-repack" => enable_repack = false,
            "--json" => constrain_json = true,
            "--raw" => raw_mode = true,
            "--spec" => speculative = true,
            "--no-spec" => speculative = false,
            "--min-p" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    min_p = v.parse().unwrap_or(0.0);
                }
            }
            "--repeat-penalty" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    repeat_penalty = v.parse().unwrap_or(1.1);
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    seed = v.parse().unwrap_or(42);
                }
            }
            "--kv-cache-dir" => {
                i += 1;
                kv_cache_dir = args.get(i).cloned();
            }
            _ => {}
        }
        i += 1;
    }

    let backend = CpuBackend::new(threads);
    let t_load = Instant::now();
    let mut gguf = GgufFile::open(model_path)?;
    let arch = gguf.architecture().unwrap_or("llama").to_string();
    let tokenizer = if arch == "celestia" && gguf.get_meta("tokenizer.ggml.tokens").is_none() {
        let (v, _) = gguf.tensor("token_embd.weight")?.dims_2d()?;
        Tokenizer::celestia_default(v)
    } else {
        Tokenizer::from_gguf(&gguf)?
    };
    let template = resolve_template(&gguf, template_override.as_deref(), raw_mode)?;
    gguf.release_tokenizer_metadata();
    let (mut model, hw_label) = load_model_for_cli(
        &gguf,
        &backend,
        max_ctx,
        kv_precision,
        enable_repack,
        use_gpu,
    )?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "[Caelum] Loaded {} ({:.1}M params) in {:.1}ms | {} | tmpl={} | {}={:.0}MB | KV {} ({:.1} MB)",
        arch,
        gguf.total_parameters() as f64 / 1e6,
        load_ms,
        hw_label,
        template.name(),
        if use_gpu { "vram" } else { "packed" },
        model.packed_bytes() as f64 / (1024.0 * 1024.0),
        model.kv_mode_label(),
        model.kv_cache_bytes() as f64 / (1024.0 * 1024.0),
    );

    let full_prompt = if matches!(template, ChatTemplate::Raw) {
        prompt
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = system {
            msgs.push(ChatMessage {
                role: ChatRole::System,
                content: sys,
            });
        }
        msgs.push(ChatMessage {
            role: ChatRole::User,
            content: prompt,
        });
        template.format(&msgs, true)
    };

    let prompt_tokens = tokenizer.encode(&full_prompt, tokenizer.add_bos);
    let sampler_cfg = SamplerConfig {
        temperature: temp,
        top_k,
        top_p,
        min_p,
        repetition_penalty: repeat_penalty,
        seed,
        speculative,
        ..Default::default()
    };

    let disk = kv_cache_dir
        .as_deref()
        .map(|dir| KvDiskCache::new(dir, arch.clone()));
    if let Some(disk) = &disk {
        match model.kv_disk_load_for_generate(disk, &prompt_tokens) {
            Ok(0) => {}
            Ok(n) => eprintln!("[Caelum] Disk KV cache: reusing {n} prompt tokens"),
            Err(e) => eprintln!("[Caelum] Disk KV cache load skipped: {e}"),
        }
    }

    let (_, stats) = model.generate(
        &backend,
        &tokenizer,
        &prompt_tokens,
        max_tokens,
        &sampler_cfg,
        constrain_json,
        |_, piece| {
            print!("{piece}");
            let _ = std::io::stdout().flush();
        },
    )?;

    println!();
    eprintln!(
        "\n[Caelum Stats] Prefill: {} tok (cached={}, {:.2} tok/s) | Decode: {} tok ({:.2} tok/s)",
        stats.prompt_tokens,
        stats.cached_prompt_tokens,
        stats.prefill_tps(),
        stats.generated_tokens,
        stats.decode_tps()
    );
    if stats.draft_tokens > 0 {
        eprintln!(
            "[Caelum Stats] Speculative: {}/{} draft tokens accepted ({:.1}%)",
            stats.accepted_tokens,
            stats.draft_tokens,
            100.0 * stats.accepted_tokens as f64 / stats.draft_tokens as f64
        );
    }
    if let Some(disk) = &disk {
        if prompt_tokens.len() >= MIN_PREFIX_TOKENS
            && stats.finish_reason != caelum_models::FinishReason::Aborted
        {
            if let Err(e) = model.kv_disk_save(disk, &prompt_tokens, 0) {
                eprintln!("[Caelum] Disk KV cache save skipped: {e}");
            }
        }
    }
    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<()> {
    let Some(model_path) = args.first() else {
        return Err(caelum_core::CaelumError::Runtime(
            "usage: caelum chat <model.gguf> [--system \"...\"] [--kv-q8]".into(),
        ));
    };

    let mut system: Option<String> = None;
    let mut max_tokens = 512usize;
    let mut temp = 0.6f32;
    let mut top_k = 40usize;
    let mut top_p = 0.9f32;
    let mut min_p = 0.0f32;
    let mut repeat_penalty = 1.1f32;
    let mut seed = 42u64;
    let mut speculative = true;
    let mut kv_cache_dir: Option<String> = None;
    let mut max_ctx: Option<usize> = Some(4096);
    let mut threads: Option<usize> = None;
    let mut kv_precision = KvPrecision::Q8_0; // Default Q8_0 for interactive long-context chat
    let mut template_override: Option<String> = None;
    let mut enable_repack = true;
    let mut use_gpu = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--system" => {
                i += 1;
                system = args.get(i).cloned();
            }
            "--max-tokens" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    max_tokens = v.parse().unwrap_or(512);
                }
            }
            "--temp" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    temp = v.parse().unwrap_or(0.6);
                }
            }
            "--ctx" => {
                i += 1;
                max_ctx = args.get(i).and_then(|v| v.parse().ok());
            }
            "--kv-f32" => kv_precision = KvPrecision::F32,
            "--kv-q8" => kv_precision = KvPrecision::Q8_0,
            "--kv-q4" => kv_precision = KvPrecision::Q4_0,
            "--gpu" => use_gpu = true,
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|v| v.parse().ok());
            }
            "--template" => {
                i += 1;
                template_override = args.get(i).cloned();
            }
            "--no-repack" => enable_repack = false,
            "--top-k" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    top_k = v;
                }
            }
            "--top-p" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    top_p = v;
                }
            }
            "--min-p" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    min_p = v;
                }
            }
            "--repeat-penalty" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    repeat_penalty = v;
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<u64>().ok()) {
                    seed = v;
                }
            }
            "--spec" => speculative = true,
            "--no-spec" => speculative = false,
            "--kv-cache-dir" => {
                i += 1;
                kv_cache_dir = args.get(i).cloned();
            }
            _ => {}
        }
        i += 1;
    }

    let backend = CpuBackend::new(threads);
    let mut gguf = GgufFile::open(model_path)?;
    let arch = gguf.architecture().unwrap_or("llama").to_string();
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let template = resolve_template(&gguf, template_override.as_deref(), false)?;
    gguf.release_tokenizer_metadata();
    let (mut model, hw_label) = load_model_for_cli(
        &gguf,
        &backend,
        max_ctx,
        kv_precision,
        enable_repack,
        use_gpu,
    )?;

    println!("============================================================");
    println!("  CAELUM INTERACTIVE CHAT (Prefix Caching ON)");
    println!(
        "  Model: {arch} ({:.1}M) | {hw_label} | KV: {} ({:.1} MB)",
        gguf.total_parameters() as f64 / 1e6,
        model.kv_mode_label(),
        model.kv_cache_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!("  Commands: /reset (clear history), /quit (exit)");
    if let Some(dir) = &kv_cache_dir {
        println!("  Disk KV cache: {dir}");
    }
    println!("============================================================");

    let disk = kv_cache_dir
        .as_deref()
        .map(|dir| KvDiskCache::new(dir, arch.clone()));

    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(ChatMessage {
            role: ChatRole::System,
            content: sys,
        });
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("\nYou> ");
        let _ = io::stdout().flush();
        let Some(Ok(line)) = lines.next() else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/reset" {
            messages.retain(|m| m.role == ChatRole::System);
            model.reset_cache();
            println!("[Caelum] Context cleared.");
            continue;
        }

        messages.push(ChatMessage {
            role: ChatRole::User,
            content: trimmed.to_string(),
        });
        let formatted = template.format(&messages, true);
        let prompt_tokens = tokenizer.encode(&formatted, tokenizer.add_bos);

        if let Some(disk) = &disk {
            match model.kv_disk_load_for_generate(disk, &prompt_tokens) {
                Ok(0) => {}
                Ok(n) => eprintln!("[Caelum] Disk KV cache: reusing {n} prompt tokens"),
                Err(e) => eprintln!("[Caelum] Disk KV cache load skipped: {e}"),
            }
        }

        print!("AI> ");
        let _ = io::stdout().flush();
        let (reply, stats) = model.generate(
            &backend,
            &tokenizer,
            &prompt_tokens,
            max_tokens,
            &SamplerConfig {
                temperature: temp,
                top_k,
                top_p,
                min_p,
                repetition_penalty: repeat_penalty,
                speculative,
                seed,
                ..Default::default()
            },
            false,
            |_, piece| {
                print!("{piece}");
                let _ = io::stdout().flush();
            },
        )?;
        println!(
            "\n  [prefill: {}/{} cached ({:.1} tok/s) | decode: {} tok ({:.1} tok/s)]",
            stats.cached_prompt_tokens,
            stats.prompt_tokens,
            stats.prefill_tps(),
            stats.generated_tokens,
            stats.decode_tps()
        );
        if let Some(disk) = &disk {
            if prompt_tokens.len() >= MIN_PREFIX_TOKENS
                && stats.finish_reason != caelum_models::FinishReason::Aborted
            {
                if let Err(e) = model.kv_disk_save(disk, &prompt_tokens, 0) {
                    eprintln!("[Caelum] Disk KV cache save skipped: {e}");
                }
            }
        }
        messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: reply,
        });
    }
    Ok(())
}

fn cmd_propose(args: &[String]) -> Result<()> {
    let Some(model_path) = args.first() else {
        return Err(caelum_core::CaelumError::Runtime(
            "usage: caelum propose <model.gguf> --mode design -p \"<prompt>\"".into(),
        ));
    };

    let mut prompt = String::from("สร้างการ์ดสินค้า 2 ใบเรียงแนวนอน");
    let mut mode = String::from("design");
    let mut max_tokens = 512usize;
    let mut temp = 0.2f32;
    let mut top_k = 40usize;
    let mut top_p = 0.9f32;
    let mut min_p = 0.0f32;
    let mut repeat_penalty = 1.1f32;
    let mut seed = 42u64;
    let mut threads: Option<usize> = None;
    let mut kv_precision = KvPrecision::F32;
    let mut template_override: Option<String> = None;
    let mut enable_repack = true;
    let mut use_gpu = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-p" | "--prompt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    prompt = v.clone();
                }
            }
            "--mode" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    mode = v.clone();
                }
            }
            "--max-tokens" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    max_tokens = v.parse().unwrap_or(512);
                }
            }
            "--temp" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    temp = v.parse().unwrap_or(0.2);
                }
            }
            "--kv-f32" => kv_precision = KvPrecision::F32,
            "--kv-q8" => kv_precision = KvPrecision::Q8_0,
            "--kv-q4" => kv_precision = KvPrecision::Q4_0,
            "--gpu" => use_gpu = true,
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|v| v.parse().ok());
            }
            "--template" => {
                i += 1;
                template_override = args.get(i).cloned();
            }
            "--no-repack" => enable_repack = false,
            "--top-k" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    top_k = v;
                }
            }
            "--top-p" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    top_p = v;
                }
            }
            "--min-p" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    min_p = v;
                }
            }
            "--repeat-penalty" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    repeat_penalty = v;
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<u64>().ok()) {
                    seed = v;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let backend = CpuBackend::new(threads);
    let mut gguf = GgufFile::open(model_path)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let template = resolve_template(&gguf, template_override.as_deref(), false)?;
    gguf.release_tokenizer_metadata();
    let (mut model, hw_label) = load_model_for_cli(
        &gguf,
        &backend,
        Some(2048),
        kv_precision,
        enable_repack,
        use_gpu,
    )?;

    let sys = lenout::build_lenout_system_prompt(&mode, "req_caelum_cli", "fp_caelum_cli");
    let formatted = template.format(
        &[
            ChatMessage {
                role: ChatRole::System,
                content: sys,
            },
            ChatMessage {
                role: ChatRole::User,
                content: prompt,
            },
        ],
        true,
    );
    let prompt_tokens = tokenizer.encode(&formatted, tokenizer.add_bos);

    eprintln!(
        "[Caelum Propose] mode={mode} | {hw_label} | KV {} ({:.1} MB) | Strict SchemaGrammar=ON",
        model.kv_mode_label(),
        model.kv_cache_bytes() as f64 / (1024.0 * 1024.0)
    );

    let mut schema_grammar = SchemaGrammar::lenout_proposal(&mode);
    let (json_out, stats) = model.generate_with_grammar(
        &backend,
        &tokenizer,
        &prompt_tokens,
        max_tokens,
        &SamplerConfig {
            temperature: temp,
            top_k,
            top_p,
            min_p,
            repetition_penalty: repeat_penalty,
            seed,
            ..Default::default()
        },
        Some(&mut schema_grammar),
        |_, _| {},
    )?;

    println!("{json_out}");
    eprintln!(
        "[Caelum Stats] Prefill: {} tok (cached={}, {:.2} tok/s) | Decode: {} tok ({:.2} tok/s)",
        stats.prompt_tokens,
        stats.cached_prompt_tokens,
        stats.prefill_tps(),
        stats.generated_tokens,
        stats.decode_tps()
    );
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let Some(model_path) = args.first() else {
        return Err(caelum_core::CaelumError::Runtime(
            "usage: caelum serve <model.gguf> [--host 127.0.0.1] [--port 8000] [--kv-q8]".into(),
        ));
    };
    let mut host = String::from("127.0.0.1");
    let mut port = 8000u16;
    let mut threads: Option<usize> = None;
    let mut max_ctx: Option<usize> = None;
    let mut kv_precision = KvPrecision::Q8_0; // Default Q8_0 for multi-slot serve (3.76× less KV RAM!)
    let mut template_override: Option<String> = None;
    let mut enable_repack = true;
    let mut use_gpu = false;
    let mut slots: Option<usize> = None;
    let mut sampler_cfg = SamplerConfig::default();
    let mut kv_cache_dir: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    host = v.clone();
                }
            }
            "--port" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    port = v.parse().unwrap_or(8000);
                }
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|v| v.parse().ok());
            }
            "--ctx" => {
                i += 1;
                max_ctx = args.get(i).and_then(|v| v.parse().ok());
            }
            "--slots" => {
                i += 1;
                slots = args.get(i).and_then(|v| v.parse().ok());
            }
            "--kv-f32" => kv_precision = KvPrecision::F32,
            "--kv-q8" => kv_precision = KvPrecision::Q8_0,
            "--kv-q4" => kv_precision = KvPrecision::Q4_0,
            "--gpu" => use_gpu = true,
            "--template" => {
                i += 1;
                template_override = args.get(i).cloned();
            }
            "--no-repack" => enable_repack = false,
            "--temp" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    sampler_cfg.temperature = v;
                }
            }
            "--top-p" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    sampler_cfg.top_p = v;
                }
            }
            "--top-k" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    sampler_cfg.top_k = v;
                }
            }
            "--min-p" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    sampler_cfg.min_p = v;
                }
            }
            "--repeat-penalty" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    sampler_cfg.repetition_penalty = v;
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|v| v.parse::<u64>().ok()) {
                    sampler_cfg.seed = v;
                }
            }
            "--spec" => sampler_cfg.speculative = true,
            "--no-spec" => sampler_cfg.speculative = false,
            "--kv-cache-dir" => {
                i += 1;
                kv_cache_dir = args.get(i).cloned();
            }
            _ => {}
        }
        i += 1;
    }

    server::run_server(
        model_path,
        &host,
        port,
        threads,
        max_ctx,
        kv_precision,
        template_override.as_deref(),
        enable_repack,
        use_gpu,
        slots,
        sampler_cfg,
        kv_cache_dir,
    )
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let mut dim = 2048usize;
    let mut iters = 100usize;
    let mut threads: Option<usize> = None;
    let mut use_gpu = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dim" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    dim = v.parse().unwrap_or(2048);
                }
            }
            "--iters" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    iters = v.parse().unwrap_or(100);
                }
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|v| v.parse().ok());
            }
            "--gpu" => use_gpu = true,
            _ => {}
        }
        i += 1;
    }

    let backend = CpuBackend::new(threads);
    println!("============================================================");
    println!("  CAELUM KERNEL BENCHMARK ({dim}x{dim} matvec, {iters} iters)");
    println!("  Hardware: {} | {} threads", backend.caps(), backend.num_threads());
    println!("============================================================");

    let w_f32: Vec<f32> = (0..dim * dim)
        .map(|k| ((k % 31) as f32 - 15.0) * 0.01)
        .collect();
    let x: Vec<f32> = (0..dim).map(|k| ((k % 19) as f32 - 9.0) * 0.02).collect();
    let mut out = vec![0.0f32; dim];

    // 1. F32 MatVec
    let buf_f32 = TensorBuf::from_f32(&w_f32, vec![dim, dim])?;
    let t0 = Instant::now();
    for _ in 0..iters {
        backend.matvec(&buf_f32.as_view(), &x, &mut out)?;
    }
    let dt_f32 = t0.elapsed().as_secs_f64();
    let bytes_f32 = (dim * dim * 4) as f64 * iters as f64;
    let flops = (2 * dim * dim) as f64 * iters as f64;
    println!(
        "  F32   (32-bit): {:7.2} ms/op | {:6.2} GB/s | {:6.2} GFLOP/s",
        dt_f32 * 1000.0 / iters as f64,
        bytes_f32 / dt_f32 / 1e9,
        flops / dt_f32 / 1e9
    );

    // 2. Q8_0 x Q8_0 (W8A8)
    let mut q8_blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; (dim * dim) / 32];
    for r in 0..dim {
        quantize_row_q8_0(
            &w_f32[r * dim..(r + 1) * dim],
            &mut q8_blocks[r * (dim / 32)..(r + 1) * (dim / 32)],
        );
    }
    let raw_q8 = unsafe {
        std::slice::from_raw_parts(q8_blocks.as_ptr() as *const u8, q8_blocks.len() * 34)
    }
    .to_vec();
    let buf_q8 = TensorBuf::from_raw(raw_q8, vec![dim, dim], DType::Q8_0)?;
    let t1 = Instant::now();
    for _ in 0..iters {
        backend.matvec(&buf_q8.as_view(), &x, &mut out)?;
    }
    let dt_q8 = t1.elapsed().as_secs_f64();
    let bytes_q8 = buf_q8.data.len() as f64 * iters as f64;
    println!(
        "  Q8_0  (W8A8)  : {:7.2} ms/op | {:6.2} GB/s | {:6.2} GFLOP/s",
        dt_q8 * 1000.0 / iters as f64,
        bytes_q8 / dt_q8 / 1e9,
        flops / dt_q8 / 1e9
    );

    // 3. Q4_0 x Q8_0 (W4A8 — ARMv9 Sweet Spot)
    let mut q4_blocks = vec![BlockQ4_0 { d: 0, qs: [0; 16] }; (dim * dim) / 32];
    for r in 0..dim {
        quantize_row_q4_0(
            &w_f32[r * dim..(r + 1) * dim],
            &mut q4_blocks[r * (dim / 32)..(r + 1) * (dim / 32)],
        );
    }
    let raw_q4 = unsafe {
        std::slice::from_raw_parts(q4_blocks.as_ptr() as *const u8, q4_blocks.len() * 18)
    }
    .to_vec();
    let buf_q4 = TensorBuf::from_raw(raw_q4, vec![dim, dim], DType::Q4_0)?;
    let t2 = Instant::now();
    for _ in 0..iters {
        backend.matvec(&buf_q4.as_view(), &x, &mut out)?;
    }
    let dt_q4 = t2.elapsed().as_secs_f64();
    let bytes_q4 = buf_q4.data.len() as f64 * iters as f64;
    println!(
        "  Q4_0  (W4A8)  : {:7.2} ms/op | {:6.2} GB/s | {:6.2} GFLOP/s  ({:.2}x faster than F32)",
        dt_q4 * 1000.0 / iters as f64,
        bytes_q4 / dt_q4 / 1e9,
        flops / dt_q4 / 1e9,
        dt_f32 / dt_q4
    );

    // 4. Q4_K x Q8_K (Q4_K_M Primary Kernel)
    if dim % 256 == 0 {
        let blocks_total = (dim * dim) / 256;
        let mut raw_q4k = vec![0x35u8; blocks_total * 144];
        let d_bytes = f32_to_f16(0.05).to_le_bytes();
        let dm_bytes = f32_to_f16(0.02).to_le_bytes();
        for blk in 0..blocks_total {
            raw_q4k[blk * 144..blk * 144 + 2].copy_from_slice(&d_bytes);
            raw_q4k[blk * 144 + 2..blk * 144 + 4].copy_from_slice(&dm_bytes);
        }
        let buf_q4k = TensorBuf::from_raw(raw_q4k, vec![dim, dim], DType::Q4_K)?;
        let t3 = Instant::now();
        for _ in 0..iters {
            backend.matvec(&buf_q4k.as_view(), &x, &mut out)?;
        }
        let dt_q4k = t3.elapsed().as_secs_f64();
        let bytes_q4k = buf_q4k.data.len() as f64 * iters as f64;
        println!(
            "  Q4_K  (W4A8-K): {:7.2} ms/op | {:6.2} GB/s | {:6.2} GFLOP/s  ({:.2}x faster than F32)",
            dt_q4k * 1000.0 / iters as f64,
            bytes_q4k / dt_q4k / 1e9,
            flops / dt_q4k / 1e9,
            dt_f32 / dt_q4k
        );

        let mut raw_q5k = vec![0x35u8; blocks_total * 176];
        for blk in 0..blocks_total {
            raw_q5k[blk * 176..blk * 176 + 2].copy_from_slice(&d_bytes);
            raw_q5k[blk * 176 + 2..blk * 176 + 4].copy_from_slice(&dm_bytes);
        }
        let buf_q5k = TensorBuf::from_raw(raw_q5k, vec![dim, dim], DType::Q5_K)?;

        let mut raw_q6k = vec![0x24u8; blocks_total * 210];
        for blk in 0..blocks_total {
            raw_q6k[blk * 210 + 208..blk * 210 + 210].copy_from_slice(&d_bytes);
        }
        let buf_q6k = TensorBuf::from_raw(raw_q6k, vec![dim, dim], DType::Q6_K)?;
        let t4 = Instant::now();
        for _ in 0..iters {
            backend.matvec(&buf_q6k.as_view(), &x, &mut out)?;
        }
        let dt_q6k = t4.elapsed().as_secs_f64();
        let bytes_q6k = buf_q6k.data.len() as f64 * iters as f64;
        println!(
            "  Q6_K  (Raw-32): {:7.2} ms/op | {:6.2} GB/s | {:6.2} GFLOP/s  ({:.2}x faster than F32)",
            dt_q6k * 1000.0 / iters as f64,
            bytes_q6k / dt_q6k / 1e9,
            flops / dt_q6k / 1e9,
            dt_f32 / dt_q6k
        );

        // 5. Repacked 8-row AVX-VNNI / AVX2+FMA+F16C K-Quant GEMV (B=1) & Prefill GEMM (B=16)
        let nb = dim / QK_K;
        let mut x_q8k = vec![BlockQ8_K::default(); nb];
        quantize_row_q8_k(&x, &mut x_q8k);
        let batch = 16usize;
        // The GPU rows below exercise prefill-sized batches (B=64/B=256), so the activation
        // batch buffer is sized for the largest row rather than for the CPU B=16 GEMM.
        let max_batch = 256usize;
        let x_batch: Vec<f32> = (0..max_batch * dim)
            .map(|k| ((k % 19) as f32 - 9.0) * 0.02)
            .collect();
        let mut x_batch_q8k = vec![BlockQ8_K::default(); max_batch * nb];
        for t in 0..max_batch {
            quantize_row_q8_k(
                &x_batch[t * dim..(t + 1) * dim],
                &mut x_batch_q8k[t * nb..(t + 1) * nb],
            );
        }
        let mut out_batch = vec![0.0f32; max_batch * dim];
        let b_iters = (iters / 4).max(10);
        let flops_gemm = (2 * dim * dim * batch) as f64 * b_iters as f64;

        for (label, buf) in [
            ("Q4_K", &buf_q4k),
            ("Q5_K", &buf_q5k),
            ("Q6_K", &buf_q6k),
        ] {
            if let Some(packed) = backend.pack_matrix(&buf.as_view()) {
                let tp1 = Instant::now();
                for _ in 0..iters {
                    backend.matvec_packed_q8k(&packed, &x_q8k, &mut out)?;
                }
                let dt_p1 = tp1.elapsed().as_secs_f64();
                let bytes_p = packed.byte_size() as f64 * iters as f64;
                println!(
                    "  {label}x8 VNNI B=1: {:7.2} ms/op | {:6.2} GB/s | {:6.2} GFLOP/s  ({:.2}x vs F32)",
                    dt_p1 * 1000.0 / iters as f64,
                    bytes_p / dt_p1 / 1e9,
                    flops / dt_p1 / 1e9,
                    dt_f32 / dt_p1
                );

                let tp16 = Instant::now();
                for _ in 0..b_iters {
                    backend.matmul_packed_q8k(
                        &packed,
                        &x_batch_q8k[..batch * nb],
                        batch,
                        &mut out_batch[..batch * dim],
                    )?;
                }
                let dt_p16 = tp16.elapsed().as_secs_f64();
                println!(
                    "  {label}x8 VNNI B=16:{:7.2} ms/op | {:6.2} GFLOP/s  ({:.2}x prefill vs B=1)",
                    dt_p16 * 1000.0 / b_iters as f64,
                    flops_gemm / dt_p16 / 1e9,
                    (flops_gemm / dt_p16) / (flops / dt_p1)
                );
            }
        }

        if use_gpu {
            #[cfg(feature = "gpu")]
            {
                let gpu = GpuContext::new()?;
                println!("------------------------------------------------------------");
                println!("  WGPU GPU BENCHMARK: {}", gpu.device_summary());
                println!("------------------------------------------------------------");
                let mut ref_out = vec![0.0f32; dim];
                for (label, buf, batch_sz, run_iters) in [
                    ("GPU F32   B=1 ", &buf_f32, 1usize, iters),
                    ("GPU Q8_0  B=1 ", &buf_q8, 1, iters),
                    ("GPU Q4_0  B=1 ", &buf_q4, 1, iters),
                    ("GPU Q4_K  B=1 ", &buf_q4k, 1, iters),
                    ("GPU Q4_K  B=16", &buf_q4k, batch, b_iters),
                    ("GPU Q4_K  B=64", &buf_q4k, 64, (b_iters / 4).max(3)),
                    ("GPU Q4_K  B=256", &buf_q4k, 256, (b_iters / 16).max(3)),
                    ("GPU Q5_K  B=1 ", &buf_q5k, 1, iters),
                    ("GPU Q5_K  B=16", &buf_q5k, batch, b_iters),
                    ("GPU Q5_K  B=256", &buf_q5k, 256, (b_iters / 16).max(3)),
                    ("GPU Q6_K  B=1 ", &buf_q6k, 1, iters),
                    ("GPU Q6_K  B=16", &buf_q6k, batch, b_iters),
                    ("GPU Q6_K  B=256", &buf_q6k, 256, (b_iters / 16).max(3)),
                ] {
                    let x_in = if batch_sz == 1 { &x[..] } else { &x_batch[..] };
                    let (dt, gpu_out) = gpu.bench_matmul(&buf.as_view(), x_in, batch_sz, run_iters)?;
                    backend.matvec(&buf.as_view(), &x_in[..dim], &mut ref_out)?;
                    let max_err = gpu_out[..dim]
                        .iter()
                        .zip(&ref_out)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let total_bytes = buf.data.len() as f64 * run_iters as f64;
                    let total_flops = (2 * dim * dim * batch_sz) as f64 * run_iters as f64;
                    println!(
                        "  {label}: {:7.3} ms/op | {:6.2} GB/s | {:7.2} GFLOP/s | err={max_err:.2e}",
                        dt * 1000.0 / run_iters as f64,
                        total_bytes / dt / 1e9,
                        total_flops / dt / 1e9,
                    );
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                return Err(caelum_core::CaelumError::Runtime(
                    "--gpu requires compiling with `--features gpu`".into(),
                ));
            }
        }
    }
    println!("============================================================");
    Ok(())
}

fn cmd_demo_celestia(args: &[String]) -> Result<()> {
    let mut save_path: Option<String> = None;
    let mut threads: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--save" => {
                i += 1;
                save_path = args.get(i).cloned();
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|v| v.parse().ok());
            }
            _ => {}
        }
        i += 1;
    }

    let backend = CpuBackend::new(threads);
    let cfg = CelestiaConfig::micro_test();

    println!("============================================================");
    println!("  CAELUM x CELESTIA (MLA + DeepSeekMoE) END-TO-END DEMO");
    println!("============================================================");
    println!("  Hardware:      {} ({} threads)", backend.caps(), backend.num_threads());
    println!(
        "  Celestia Spec: {}L, hidden={}, heads={}, kv_latent={} (MLA KV savings: {:.1}%)",
        cfg.num_layers,
        cfg.hidden_size,
        cfg.num_heads,
        cfg.kv_latent_dim,
        cfg.mla_kv_savings_percent()
    );
    println!(
        "  Sparse MoE:    {} routed experts (Top-{}) + {} shared expert | Q4_0 W4A8",
        cfg.num_experts, cfg.num_active_experts, cfg.shared_experts
    );

    let gguf_bytes = write_synthetic_celestia_gguf(&cfg, DType::Q4_0)?;
    if let Some(ref p) = save_path {
        std::fs::write(p, &gguf_bytes)?;
        println!("  Saved Celestia GGUF v3 ({:.1} KB) -> {p}", gguf_bytes.len() as f64 / 1024.0);
    }

    let gguf = if let Some(ref p) = save_path {
        GgufFile::open(p)?
    } else {
        GgufFile::from_bytes(gguf_bytes)?
    };
    let tokenizer = Tokenizer::celestia_default(cfg.vocab_size);
    let mut model = CaelumModel::from_gguf(&gguf, Some(256))?;

    let prompt = "<system>Target: <mode_design></system><user>สร้างการ์ดสินค้า 3 ใบ</user><assistant>";
    let prompt_tokens = tokenizer.encode(prompt, false);

    println!("\n  [Test] Running JSON-Constrained Autoregressive Decode (32 tokens)...");
    let (out, stats) = model.generate(
        &backend,
        &tokenizer,
        &prompt_tokens,
        32,
        &SamplerConfig {
            temperature: 0.4,
            seed: 2026,
            ..Default::default()
        },
        true,
        |_, _| {},
    )?;

    println!("  Prompt Tokens:  {}", stats.prompt_tokens);
    println!("  Prefill Speed:  {:.1} tok/s", stats.prefill_tps());
    println!("  Decode Speed:   {:.1} tok/s ({} tokens)", stats.decode_tps(), stats.generated_tokens);
    println!("  MLA Cache RAM:  {:.1} KB (Compressed Latent Only)", stats.kv_cache_bytes as f64 / 1024.0);
    println!("  JSON-Safe Out:  {}", out.replace('\n', "\\n"));
    println!("============================================================");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("caelum-q-{}-{name}.gguf", std::process::id()))
    }

    #[test]
    fn quantize_roundtrip_preserves_values_and_keeps_norms_f32() {
        let src = tmp("src");
        let dst = tmp("dst");

        let weights: Vec<f32> = (0..2 * 64)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .collect();
        let mut w = caelum_gguf::GgufWriter::new();
        w.add_meta("general.architecture", GgufValue::String("llama".into()));
        w.add_tensor_f32("blk.0.attn_q.weight", vec![2, 64], &weights).unwrap();
        w.add_tensor_f32("blk.0.attn_norm.weight", vec![64], &vec![1.0f32; 64]).unwrap();
        w.write_to_file(&src).unwrap();

        cmd_quantize(&[
            src.to_string_lossy().into_owned(),
            dst.to_string_lossy().into_owned(),
            "--type".into(),
            "q8_0".into(),
        ])
        .unwrap();

        let out = GgufFile::open(&dst).unwrap();
        assert_eq!(out.tensors["blk.0.attn_q.weight"].dtype, DType::Q8_0);
        assert_eq!(out.tensors["blk.0.attn_norm.weight"].dtype, DType::F32);
        assert_eq!(
            out.metadata.get("general.file_type").unwrap().as_u64(),
            Some(7),
            "Q8_0 output must report file_type 7"
        );

        let got = out.tensor("blk.0.attn_q.weight").unwrap().to_f32_vec().unwrap();
        for (a, b) in weights.iter().zip(got.iter()) {
            let tol = 0.02 * a.abs().max(1.0);
            assert!((a - b).abs() <= tol, "a={a} b={b} tol={tol}");
        }

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn quantize_metadata_rewrites_file_type_and_drops_split_keys() {
        let mut src = BTreeMap::new();
        src.insert("split.count".to_string(), GgufValue::U32(2));
        src.insert("split.no".to_string(), GgufValue::U32(0));
        src.insert("general.file_type".to_string(), GgufValue::U32(15));
        src.insert(
            "general.architecture".to_string(),
            GgufValue::String("llama".into()),
        );

        let out = quantize_metadata(&src, QuantTarget::Plain(DType::Q8_0));
        assert!(out.iter().all(|(k, _)| !k.starts_with("split.")));
        assert_eq!(
            out.iter()
                .find(|(k, _)| k == "general.file_type")
                .map(|(_, v)| v.as_u64()),
            Some(Some(7))
        );
        assert!(out.iter().any(|(k, _)| k == "general.architecture"));
    }

    #[test]
    fn q4_k_m_selects_q6_k_only_for_quality_critical_tensors() {
        for name in [
            "blk.0.attn_v.weight",
            "blk.12.ffn_down.weight",
            "blk.0.attn_qkv.weight",
            "output.weight",
        ] {
            assert!(q4_k_m_wants_q6_k(name), "{name} should be Q6_K");
        }
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "token_embd.weight",
        ] {
            assert!(!q4_k_m_wants_q6_k(name), "{name} should stay Q4_K");
        }
    }

    #[test]
    fn q4_k_m_keeps_1d_and_unaligned_tensors_in_their_dtype() {
        let norm = TensorInfo {
            name: "blk.0.attn_norm.weight".into(),
            ggml_dims: vec![3584],
            dtype: DType::F32,
            offset: 0,
            byte_size: 3584 * 4,
            shard: 0,
        };
        assert_eq!(QuantTarget::Q4KM.dtype_for(&norm), DType::F32);

        let down = TensorInfo {
            name: "blk.0.ffn_down.weight".into(),
            ggml_dims: vec![3584, 18944],
            dtype: DType::F32,
            offset: 0,
            byte_size: 3584 * 18944 * 4,
            shard: 0,
        };
        assert_eq!(QuantTarget::Q4KM.dtype_for(&down), DType::Q6_K);

        let gate = TensorInfo {
            name: "blk.0.ffn_gate.weight".into(),
            ggml_dims: vec![3584, 18944],
            dtype: DType::F32,
            offset: 0,
            byte_size: 3584 * 18944 * 4,
            shard: 0,
        };
        assert_eq!(QuantTarget::Q4KM.dtype_for(&gate), DType::Q4_K);

        // 48-wide rows cannot be re-blocked at 256 elements.
        let odd = TensorInfo {
            name: "blk.0.ffn_gate.weight".into(),
            ggml_dims: vec![4, 48],
            dtype: DType::F32,
            offset: 0,
            byte_size: 4 * 48 * 4,
            shard: 0,
        };
        assert_eq!(QuantTarget::Q4KM.dtype_for(&odd), DType::F32);
    }

    #[test]
    fn quantize_to_q6_k_roundtrip() {
        let src = tmp("q6-src");
        let dst = tmp("q6-dst");
        let vals: Vec<f32> = (0..4 * 256)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.02)
            .collect();

        let mut w = caelum_gguf::GgufWriter::new();
        w.add_meta("general.architecture", GgufValue::String("llama".into()));
        w.add_tensor_f32("blk.0.ffn_up.weight", vec![4, 256], &vals).unwrap();
        w.write_to_file(&src).unwrap();

        cmd_quantize(&[
            src.to_string_lossy().into_owned(),
            dst.to_string_lossy().into_owned(),
            "--type".into(),
            "q6_k".into(),
        ])
        .unwrap();

        let out = GgufFile::open(&dst).unwrap();
        assert_eq!(out.tensors["blk.0.ffn_up.weight"].dtype, DType::Q6_K);
        assert_eq!(
            out.metadata.get("general.file_type").unwrap().as_u64(),
            Some(18),
            "Q6_K output must report file_type 18"
        );

        let got = out.tensor("blk.0.ffn_up.weight").unwrap().to_f32_vec().unwrap();
        for (a, b) in vals.iter().zip(got.iter()) {
            assert!((a - b).abs() < 0.01, "a={a} b={b}");
        }

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn quantize_skips_rows_not_divisible_by_block_size() {
        let src = tmp("odd-src");
        let dst = tmp("odd-dst");
        let vals: Vec<f32> = (0..3 * 48).map(|i| i as f32 * 0.1).collect();
        let mut w = caelum_gguf::GgufWriter::new();
        w.add_meta("general.architecture", GgufValue::String("llama".into()));
        w.add_tensor_f32("blk.0.w", vec![3, 48], &vals).unwrap();
        w.write_to_file(&src).unwrap();

        cmd_quantize(&[
            src.to_string_lossy().into_owned(),
            dst.to_string_lossy().into_owned(),
            "--type".into(),
            "q8_0".into(),
        ])
        .unwrap();

        let out = GgufFile::open(&dst).unwrap();
        assert_eq!(
            out.tensors["blk.0.w"].dtype,
            DType::F32,
            "48-wide rows cannot be Q8_0 (block 32)"
        );
        assert_eq!(out.tensor("blk.0.w").unwrap().to_f32_vec().unwrap(), vals);

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }
}
