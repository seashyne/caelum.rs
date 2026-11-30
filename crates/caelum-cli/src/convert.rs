//! Hugging Face safetensors → GGUF conversion for `qwen2` checkpoints.
//!
//! Reads `model.safetensors` (or a `model.safetensors.index.json` shard set) plus `config.json`,
//! `tokenizer.json` and `tokenizer_config.json` from a Hugging Face model directory and streams a
//! GGUF v3 file out. Tensor bytes are never transposed: HF `Linear.weight` is `[out, in]`
//! row-major, which is exactly what `GgufWriter` expects (it reverses the dims into GGML order).

use crate::json::JsonValue;
use caelum_core::{bf16_to_f32, f16_to_f32, f32_to_f16, CaelumError, DType, Result};
use caelum_gguf::{write_streaming, GgufValue, MappedFile, StreamTensor};
use std::collections::BTreeMap;
use std::path::Path;

/// GGML token types used in `tokenizer.ggml.token_type`.
const TT_NORMAL: i32 = 1;
const TT_CONTROL: i32 = 3;
const TT_USER_DEFINED: i32 = 4;
const TT_UNUSED: i32 = 5;

// ---------------------------------------------------------------------------
// safetensors
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StDtype {
    F32,
    F16,
    BF16,
}

impl StDtype {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            other => Err(CaelumError::Runtime(format!(
                "unsupported safetensors dtype '{other}' (only F32, F16 and BF16 are handled)"
            ))),
        }
    }

    fn byte_size(self) -> usize {
        match self {
            StDtype::F32 => 4,
            StDtype::F16 | StDtype::BF16 => 2,
        }
    }
}

struct StTensor {
    dtype: StDtype,
    shape: Vec<usize>,
    /// Byte range inside the shard's data section.
    start: usize,
    end: usize,
}

struct Shard {
    map: MappedFile,
    data_start: usize,
}

struct Safetensors {
    shards: Vec<Shard>,
    index: BTreeMap<String, (usize, StTensor)>,
}

impl Safetensors {
    fn open(dir: &Path) -> Result<Self> {
        let mut files = Vec::new();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let text = std::fs::read_to_string(&index_path)?;
            let json = parse_json(&text, "model.safetensors.index.json")?;
            let weight_map = match json.get("weight_map") {
                Some(JsonValue::Object(map)) => map,
                _ => {
                    return Err(CaelumError::Runtime(
                        "model.safetensors.index.json has no weight_map".into(),
                    ))
                }
            };
            let mut names: Vec<String> = weight_map
                .values()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            names.sort();
            names.dedup();
            for name in names {
                files.push(dir.join(&name));
            }
        } else {
            files.push(dir.join("model.safetensors"));
        }
        if files.is_empty() {
            return Err(CaelumError::Runtime(format!(
                "no safetensors shards found in {}",
                dir.display()
            )));
        }

        let mut shards = Vec::with_capacity(files.len());
        let mut index = BTreeMap::new();
        for (si, path) in files.iter().enumerate() {
            let map = MappedFile::open(path)?;
            let bytes = map.as_slice();
            if bytes.len() < 8 {
                return Err(CaelumError::Runtime(format!(
                    "{} is too short to be a safetensors file",
                    path.display()
                )));
            }
            let header_len =
                u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
            let header_end = 8 + header_len;
            if header_end > bytes.len() {
                return Err(CaelumError::Runtime(format!(
                    "{}: header length {header_len} exceeds file size",
                    path.display()
                )));
            }
            let header = std::str::from_utf8(&bytes[8..header_end]).map_err(|e| {
                CaelumError::Runtime(format!("{}: header is not UTF-8 ({e})", path.display()))
            })?;
            let json = parse_json(header, &path.display().to_string())?;
            let JsonValue::Object(tensors) = json else {
                return Err(CaelumError::Runtime(format!(
                    "{}: header is not a JSON object",
                    path.display()
                )));
            };
            for (name, info) in tensors {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = info
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        CaelumError::Runtime(format!("{name}: missing dtype"))
                    })
                    .and_then(StDtype::parse)?;
                let shape = info
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| CaelumError::Runtime(format!("{name}: missing shape")))?
                    .iter()
                    .map(|d| {
                        d.as_usize().ok_or_else(|| {
                            CaelumError::Runtime(format!("{name}: bad shape entry"))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let offsets = info
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        CaelumError::Runtime(format!("{name}: missing data_offsets"))
                    })?;
                if offsets.len() != 2 {
                    return Err(CaelumError::Runtime(format!(
                        "{name}: data_offsets must have 2 entries"
                    )));
                }
                let start = offsets[0]
                    .as_usize()
                    .ok_or_else(|| CaelumError::Runtime(format!("{name}: bad data offset")))?;
                let end = offsets[1]
                    .as_usize()
                    .ok_or_else(|| CaelumError::Runtime(format!("{name}: bad data offset")))?;
                index.insert(
                    name,
                    (
                        si,
                        StTensor {
                            dtype,
                            shape,
                            start,
                            end,
                        },
                    ),
                );
            }
            shards.push(Shard {
                map,
                data_start: header_end,
            });
        }

        Ok(Self { shards, index })
    }

    fn get(&self, name: &str) -> Option<(&StTensor, &[u8])> {
        let (si, tensor) = self.index.get(name)?;
        let shard = &self.shards[*si];
        let base = shard.data_start;
        Some((tensor, &shard.map.as_slice()[base + tensor.start..base + tensor.end]))
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|(_, t)| t.shape.as_slice())
    }
}

fn parse_json(text: &str, what: &str) -> Result<JsonValue> {
    JsonValue::parse(text).map_err(|e| CaelumError::Runtime(format!("{what}: {e}")))
}

// ---------------------------------------------------------------------------
// config.json
// ---------------------------------------------------------------------------

struct ModelConfig {
    name: String,
    block_count: usize,
    embedding_length: usize,
    feed_forward_length: usize,
    head_count: usize,
    head_count_kv: usize,
    rms_eps: f64,
    rope_theta: f64,
    context_length: usize,
    vocab_size: usize,
}

impl ModelConfig {
    fn load(dir: &Path, fallback_name: &str) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json"))?;
        let json = parse_json(&text, "config.json")?;

        let arch = json
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch != "qwen2" {
            return Err(CaelumError::Runtime(format!(
                "config.json says model_type '{arch}'; caelum convert currently supports only 'qwen2'"
            )));
        }

        let need = |key: &str| -> Result<usize> {
            json.get(key).and_then(|v| v.as_usize()).ok_or_else(|| {
                CaelumError::Runtime(format!("config.json: missing integer '{key}'"))
            })
        };
        let num = |key: &str| -> Option<f64> { json.get(key).and_then(|v| v.as_f64()) };

        let head_count = need("num_attention_heads")?;
        Ok(Self {
            name: json
                .get("_name_or_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.rsplit('/').next().unwrap_or(s).to_string())
                .unwrap_or_else(|| fallback_name.to_string()),
            block_count: need("num_hidden_layers")?,
            embedding_length: need("hidden_size")?,
            feed_forward_length: need("intermediate_size")?,
            head_count,
            head_count_kv: json
                .get("num_key_value_heads")
                .and_then(|v| v.as_usize())
                .unwrap_or(head_count),
            rms_eps: num("rms_norm_eps").unwrap_or(1e-6),
            rope_theta: num("rope_theta").unwrap_or(1_000_000.0),
            context_length: num("max_position_embeddings")
                .map(|v| v as usize)
                .unwrap_or(32768),
            vocab_size: need("vocab_size")?,
        })
    }
}

// ---------------------------------------------------------------------------
// tokenizer
// ---------------------------------------------------------------------------

struct TokenizerArrays {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    merges: Vec<String>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<u32>,
    chat_template: Option<String>,
}

impl TokenizerArrays {
    /// Builds GGML-order token arrays sized to the embedding rows.
    ///
    /// Ids that the tokenizer never defines are filled with `[PAD<id>]` / type UNUSED, which is
    /// what llama.cpp writes: a token list shorter than the embedding is safe to encode with, but
    /// a longer one indexes past the embedding rows.
    fn load(dir: &Path, vocab_size: usize) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("tokenizer.json"))?;
        let json = parse_json(&text, "tokenizer.json")?;

        let model = json
            .get("model")
            .ok_or_else(|| CaelumError::Runtime("tokenizer.json: missing model".into()))?;
        let kind = model.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if kind != "BPE" {
            return Err(CaelumError::Runtime(format!(
                "tokenizer.json model type '{kind}'; only BPE tokenizers are supported"
            )));
        }
        let vocab = match model.get("vocab") {
            Some(JsonValue::Object(map)) => map,
            _ => {
                return Err(CaelumError::Runtime(
                    "tokenizer.json: model.vocab is missing".into(),
                ))
            }
        };

        let mut slots: Vec<Option<(String, i32)>> = vec![None; vocab_size];
        for (token, id) in vocab {
            if let Some(id) = id.as_usize() {
                if id >= vocab_size {
                    return Err(CaelumError::Runtime(format!(
                        "token '{token}' has id {id} but the embedding has only {vocab_size} rows"
                    )));
                }
                slots[id] = Some((token.clone(), TT_NORMAL));
            }
        }

        if let Some(JsonValue::Array(added)) = json.get("added_tokens") {
            for entry in added {
                let id = entry
                    .get("id")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| {
                        CaelumError::Runtime("added_tokens entry without id".into())
                    })?;
                let content = entry
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        CaelumError::Runtime("added_tokens entry without content".into())
                    })?;
                if id >= vocab_size {
                    return Err(CaelumError::Runtime(format!(
                        "added token '{content}' has id {id} but the embedding has only {vocab_size} rows"
                    )));
                }
                let special = entry
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                slots[id] = Some((
                    content.to_string(),
                    if special { TT_CONTROL } else { TT_USER_DEFINED },
                ));
            }
        }

        let mut tokens = Vec::with_capacity(vocab_size);
        let mut token_types = Vec::with_capacity(vocab_size);
        for (id, slot) in slots.into_iter().enumerate() {
            match slot {
                Some((token, ty)) => {
                    tokens.push(token);
                    token_types.push(ty);
                }
                None => {
                    tokens.push(format!("[PAD{id}]"));
                    token_types.push(TT_UNUSED);
                }
            }
        }

        let merges = model
            .get("merges")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        // tokenizer_config.json carries the chat template and the special-token names.
        let mut chat_template = None;
        let mut bos = None;
        let mut eos = None;
        let mut pad = None;
        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            let cfg_text = std::fs::read_to_string(&cfg_path)?;
            let cfg = parse_json(&cfg_text, "tokenizer_config.json")?;
            chat_template = cfg
                .get("chat_template")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let lookup = |key: &str| -> Option<u32> {
                let name = cfg.get(key).and_then(|v| v.as_str())?;
                tokens.iter().position(|t| t == name).map(|i| i as u32)
            };
            bos = lookup("bos_token");
            eos = lookup("eos_token");
            pad = lookup("pad_token");
        }

        // Fall back to the ids in config.json when the token strings were not resolvable.
        if bos.is_none() || eos.is_none() {
            let cfg_text = std::fs::read_to_string(dir.join("config.json"))?;
            let cfg = parse_json(&cfg_text, "config.json")?;
            bos = bos.or_else(|| {
                cfg.get("bos_token_id")
                    .and_then(|v| v.as_usize())
                    .map(|v| v as u32)
            });
            eos = eos.or_else(|| {
                cfg.get("eos_token_id")
                    .and_then(|v| v.as_usize())
                    .map(|v| v as u32)
            });
        }

        Ok(Self {
            tokens,
            token_types,
            merges,
            bos,
            eos,
            pad,
            chat_template,
        })
    }
}

// ---------------------------------------------------------------------------
// tensor names
// ---------------------------------------------------------------------------

/// Maps a Hugging Face Qwen2 tensor name to its GGUF name.
fn gguf_name(hf: &str) -> Option<String> {
    match hf {
        "model.embed_tokens.weight" => return Some("token_embd.weight".into()),
        "model.norm.weight" => return Some("output_norm.weight".into()),
        "lm_head.weight" => return Some("output.weight".into()),
        _ => {}
    }
    let rest = hf.strip_prefix("model.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let mapped = match tail {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        _ => return None,
    };
    Some(format!("blk.{layer}.{mapped}"))
}

/// Tensors every converted model must contain, given the layer count.
fn required_tensors(block_count: usize) -> Vec<String> {
    let mut required = vec!["token_embd.weight".to_string(), "output_norm.weight".to_string()];
    for i in 0..block_count {
        for suffix in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            required.push(format!("blk.{i}.{suffix}"));
        }
    }
    required
}

// ---------------------------------------------------------------------------
// dtype conversion
// ---------------------------------------------------------------------------

fn element_count(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Re-encodes one tensor's bytes into `dst`, element by element (no full f32 staging buffer).
fn convert_bytes(raw: &[u8], src: StDtype, dst: DType) -> Result<Vec<u8>> {
    let dst_src = match dst {
        DType::F32 => StDtype::F32,
        DType::F16 => StDtype::F16,
        DType::BF16 => StDtype::BF16,
        other => {
            return Err(CaelumError::Runtime(format!(
                "convert cannot emit {other}; use f16, f32 or bf16"
            )))
        }
    };
    if src == dst_src {
        return Ok(raw.to_vec());
    }

    let n = raw.len() / src.byte_size();
    let mut out = Vec::with_capacity(n * dst_src.byte_size());
    for chunk in raw.chunks_exact(src.byte_size()) {
        let v = match src {
            StDtype::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            StDtype::F16 => f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
            StDtype::BF16 => bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
        };
        match dst_src {
            StDtype::F32 => out.extend_from_slice(&v.to_le_bytes()),
            StDtype::F16 => out.extend_from_slice(&f32_to_f16(v).to_le_bytes()),
            StDtype::BF16 => out.extend_from_slice(&caelum_core::f32_to_bf16(v).to_le_bytes()),
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// command
// ---------------------------------------------------------------------------

fn push_meta(out: &mut Vec<(String, GgufValue)>, key: &str, value: GgufValue) {
    out.push((key.to_string(), value));
}

fn file_type_id(dtype: DType) -> u32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 32,
        _ => 0,
    }
}

pub fn cmd_convert(args: &[String]) -> Result<()> {
    let mut positional: Vec<String> = Vec::new();
    let mut type_name = String::from("f16");
    let mut name_override: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--type" | "-t" => {
                i += 1;
                type_name = args.get(i).cloned().ok_or_else(|| {
                    CaelumError::Runtime("--type requires a value".into())
                })?;
            }
            "--name" => {
                i += 1;
                name_override = args.get(i).cloned();
            }
            flag if flag.starts_with('-') => {
                return Err(CaelumError::Runtime(format!(
                    "unknown convert option '{flag}' (usage: caelum convert <hf-dir> <out.gguf> [--type f16|f32|bf16] [--name NAME])"
                )));
            }
            value => positional.push(value.to_string()),
        }
        i += 1;
    }

    let (dir, out_path) = match positional.as_slice() {
        [dir, out] => (dir.clone(), out.clone()),
        _ => {
            return Err(CaelumError::Runtime(
                "usage: caelum convert <hf-dir> <out.gguf> [--type f16|f32|bf16] [--name NAME]"
                    .into(),
            ))
        }
    };

    let out_dtype = match type_name.to_ascii_lowercase().as_str() {
        "f16" => DType::F16,
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => {
            return Err(CaelumError::Runtime(format!(
                "unsupported --type '{other}' (expected f16, f32 or bf16)"
            )))
        }
    };

    let dir = Path::new(&dir);
    if !dir.is_dir() {
        return Err(CaelumError::Runtime(format!(
            "{} is not a directory",
            dir.display()
        )));
    }

    let fallback_name = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());
    let config = ModelConfig::load(dir, &fallback_name)?;
    let tensors = Safetensors::open(dir)?;

    let embed = tensors.shape("model.embed_tokens.weight").ok_or_else(|| {
        CaelumError::Runtime("checkpoint has no model.embed_tokens.weight".into())
    })?;
    if embed.len() != 2 {
        return Err(CaelumError::Runtime(format!(
            "model.embed_tokens.weight must be 2D, got {embed:?}"
        )));
    }
    let vocab_rows = embed[0];
    if config.vocab_size != vocab_rows {
        eprintln!(
            "[convert] config.json vocab_size {} differs from embedding rows {vocab_rows}; using the embedding",
            config.vocab_size
        );
    }

    let tokenizer = TokenizerArrays::load(dir, vocab_rows)?;

    // Build the output plan, keeping the HF source name alongside each entry.
    let mut plan: Vec<StreamTensor> = Vec::new();
    let mut sources: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    for hf_name in tensors.index.keys() {
        let Some(gguf) = gguf_name(hf_name) else {
            skipped.push(hf_name.clone());
            continue;
        };
        let (tensor, _) = tensors.get(hf_name).unwrap();
        // Norms stay F32: a few KB, and RMSNorm is precision sensitive.
        let dtype = if tensor.shape.len() < 2 {
            DType::F32
        } else {
            out_dtype
        };
        plan.push(StreamTensor::new(gguf, tensor.shape.clone(), dtype)?);
        sources.push(hf_name.clone());
    }

    let present: std::collections::BTreeSet<&str> =
        plan.iter().map(|t| t.name.as_str()).collect();
    let missing: Vec<String> = required_tensors(config.block_count)
        .into_iter()
        .filter(|n| !present.contains(n.as_str()))
        .collect();
    if !missing.is_empty() {
        return Err(CaelumError::Runtime(format!(
            "checkpoint is missing {} required tensor(s), first: {}",
            missing.len(),
            missing[0]
        )));
    }

    if !skipped.is_empty() {
        eprintln!(
            "[convert] skipped {} unmapped tensor(s): {}",
            skipped.len(),
            skipped.join(", ")
        );
    }

    let mut metadata: Vec<(String, GgufValue)> = Vec::new();
    let meta = &mut metadata;
    push_meta(meta, "general.architecture", GgufValue::String("qwen2".into()));
    push_meta(meta, "general.name",
        GgufValue::String(name_override.unwrap_or(config.name.clone())),
    );
    push_meta(meta, "general.file_type", GgufValue::U32(file_type_id(out_dtype)));
    push_meta(meta, "general.quantization_version", GgufValue::U32(2));
    push_meta(meta, "qwen2.block_count", GgufValue::U32(config.block_count as u32));
    push_meta(meta, "qwen2.context_length",
        GgufValue::U32(config.context_length as u32),
    );
    push_meta(meta, "qwen2.embedding_length",
        GgufValue::U32(config.embedding_length as u32),
    );
    push_meta(meta, "qwen2.feed_forward_length",
        GgufValue::U32(config.feed_forward_length as u32),
    );
    push_meta(meta, "qwen2.attention.head_count",
        GgufValue::U32(config.head_count as u32),
    );
    push_meta(meta, "qwen2.attention.head_count_kv",
        GgufValue::U32(config.head_count_kv as u32),
    );
    push_meta(meta, "qwen2.attention.layer_norm_rms_epsilon",
        GgufValue::F32(config.rms_eps as f32),
    );
    push_meta(meta, "qwen2.rope.freq_base", GgufValue::F32(config.rope_theta as f32));

    push_meta(meta, "tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    push_meta(meta, "tokenizer.ggml.pre", GgufValue::String("qwen2".into()));
    push_meta(meta, "tokenizer.ggml.tokens",
        GgufValue::Array(
            tokenizer
                .tokens
                .iter()
                .map(|t| GgufValue::String(t.clone()))
                .collect(),
        ),
    );
    push_meta(meta, "tokenizer.ggml.token_type",
        GgufValue::Array(
            tokenizer
                .token_types
                .iter()
                .map(|&t| GgufValue::I32(t))
                .collect(),
        ),
    );
    push_meta(meta, "tokenizer.ggml.scores",
        GgufValue::Array(vec![GgufValue::F32(0.0); tokenizer.tokens.len()]),
    );
    push_meta(meta, "tokenizer.ggml.merges",
        GgufValue::Array(
            tokenizer
                .merges
                .iter()
                .map(|m| GgufValue::String(m.clone()))
                .collect(),
        ),
    );
    push_meta(meta, "tokenizer.ggml.add_bos_token", GgufValue::Bool(false));
    push_meta(meta, "tokenizer.ggml.add_space_prefix", GgufValue::Bool(false));
    if let Some(bos) = tokenizer.bos {
        push_meta(meta, "tokenizer.ggml.bos_token_id", GgufValue::U32(bos));
    }
    if let Some(eos) = tokenizer.eos {
        push_meta(meta, "tokenizer.ggml.eos_token_id", GgufValue::U32(eos));
    }
    if let Some(pad) = tokenizer.pad {
        push_meta(meta, "tokenizer.ggml.padding_token_id", GgufValue::U32(pad));
    }
    if let Some(tmpl) = &tokenizer.chat_template {
        push_meta(meta, "tokenizer.chat_template", GgufValue::String(tmpl.clone()));
    }

    let total: usize = plan.iter().map(|t| t.byte_len).sum();
    println!("============================================================");
    println!("  CAELUM CONVERT (safetensors → GGUF)");
    println!("============================================================");
    println!("  Input:         {}", dir.display());
    println!(
        "  Shards:        {} ({} tensors)",
        tensors.shards.len(),
        tensors.index.len()
    );
    println!("  Output:        {out_path}");
    println!("  Architecture:  qwen2 ({} layers)", config.block_count);
    println!("  Weights:       {out_dtype} (1D norms kept F32)");
    println!(
        "  Vocabulary:    {} tokens ({} merges)",
        tokenizer.tokens.len(),
        tokenizer.merges.len()
    );
    println!(
        "  Output Size:   {:.2} MB ({} tensors)",
        total as f64 / 1e6,
        plan.len()
    );
    println!("------------------------------------------------------------");

    let mut written = 0usize;
    write_streaming(&out_path, &metadata, &plan, |idx, tensor| {
        let hf_name = &sources[idx];
        let (info, raw) = tensors.get(hf_name).ok_or_else(|| {
            CaelumError::Runtime(format!("{hf_name} disappeared while writing"))
        })?;
        if element_count(&info.shape) != tensor.row_major_dims.iter().product::<usize>() {
            return Err(CaelumError::Runtime(format!(
                "{hf_name}: shape changed while writing"
            )));
        }
        let bytes = convert_bytes(raw, info.dtype, tensor.dtype)?;
        written += bytes.len();
        eprintln!(
            "\r  [{:>4}/{}] {:<44} {:>7.1} / {:.1} MB",
            idx + 1,
            plan.len(),
            tensor.name,
            written as f64 / 1e6,
            total as f64 / 1e6,
        );
        Ok(bytes)
    })?;
    eprintln!();

    println!("------------------------------------------------------------");
    println!("  Wrote {:.2} MB to {out_path}", total as f64 / 1e6);
    println!("============================================================");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_qwen2_tensor_names() {
        assert_eq!(
            gguf_name("model.embed_tokens.weight").as_deref(),
            Some("token_embd.weight")
        );
        assert_eq!(
            gguf_name("model.norm.weight").as_deref(),
            Some("output_norm.weight")
        );
        assert_eq!(gguf_name("lm_head.weight").as_deref(), Some("output.weight"));
        assert_eq!(
            gguf_name("model.layers.12.self_attn.v_proj.weight").as_deref(),
            Some("blk.12.attn_v.weight")
        );
        assert_eq!(
            gguf_name("model.layers.3.self_attn.q_proj.bias").as_deref(),
            Some("blk.3.attn_q.bias")
        );
        assert_eq!(
            gguf_name("model.layers.0.post_attention_layernorm.weight").as_deref(),
            Some("blk.0.ffn_norm.weight")
        );
        assert_eq!(
            gguf_name("model.layers.7.mlp.down_proj.weight").as_deref(),
            Some("blk.7.ffn_down.weight")
        );
        assert_eq!(gguf_name("model.layers.0.self_attn.rotary_emb.inv_freq"), None);
        assert_eq!(gguf_name("some.other.tensor"), None);
    }

    #[test]
    fn converts_between_weight_dtypes() {
        let values = [0.0f32, 1.5, -2.25, 0.001];
        let f32_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let f16_bytes = convert_bytes(&f32_bytes, StDtype::F32, DType::F16).unwrap();
        let back = convert_bytes(&f16_bytes, StDtype::F16, DType::F32).unwrap();
        for (i, chunk) in back.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*chunk);
            assert!((v - values[i]).abs() < 1e-3, "{v} vs {}", values[i]);
        }

        let bf16_bytes = convert_bytes(&f32_bytes, StDtype::F32, DType::BF16).unwrap();
        assert_eq!(bf16_bytes.len(), values.len() * 2);
        // Same dtype is a straight copy.
        assert_eq!(convert_bytes(&f32_bytes, StDtype::F32, DType::F32).unwrap(), f32_bytes);
    }
}

/// Throughput probe for the dtype conversion kernel.
///
/// Ignored by default so it does not allocate 32 MB on every `cargo test` run.
/// Run it with:
///
/// ```text
/// cargo test -p caelum-cli --release -- --ignored --nocapture
/// ```
#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "throughput probe, not a correctness test"]
    fn bench_convert_bytes() {
        let n = 16 * 1024 * 1024; // 16M elements = 32 MB bf16
        let mut raw = Vec::with_capacity(n * 2);
        for i in 0..n {
            raw.extend_from_slice(&((i as u32 & 0x3fff) as u16).to_le_bytes());
        }
        for _ in 0..2 {
            let t = Instant::now();
            let out = convert_bytes(&raw, StDtype::BF16, DType::F16).unwrap();
            let dt = t.elapsed().as_secs_f64();
            println!(
                "{:.1} MB in {:.3}s = {:.0} MB/s, {:.0} Melem/s",
                raw.len() as f64 / 1e6,
                dt,
                raw.len() as f64 / 1e6 / dt,
                n as f64 / 1e6 / dt
            );
            assert_eq!(out.len(), n * 2);
        }
    }
}
