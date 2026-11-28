//! Zero-dependency Multi-User Continuous Batching OpenAI & IDE-compatible HTTP/1.1 API Server:
//! - Multi-threaded HTTP/1.1 connection handling (non-blocking `/health`, `/v1/models`, `/chat`, `/docs`)
//! - Iteration-level Continuous Batching Scheduler (`N` parallel KV-cache slots + per-slot prefix cache)
//! - `GET  /health`                (includes live `slots_total`, `slots_active`, `queue_depth` telemetry)
//! - `GET  /v1/models`             (OpenAI SDK / Continue.dev / Cline / OpenWebUI discovery)
//! - `POST /v1/chat/completions`   (multi-turn `messages[]`, tools, SSE `"stream": true`, `json_object`, `stop`)
//! - `POST /v1/completions`        (IDE Tab Autocomplete & Qwen2.5-Coder FIM `suffix`, SSE/JSON)
//! - `POST /v1/celestia/propose`   (Lenout Action DSL with strict `SchemaGrammar` + Prefix Cache)

use crate::json::JsonValue;
use crate::lenout::build_lenout_system_prompt;
use crate::scheduler::{
    run_scheduler_loop, EmbedRequest, GrammarKind, SchedulerMetrics, SchedulerRequest, StreamItem,
};
use crate::tools::{
    extract_tool_calls, inject_tools_into_messages, parse_openai_messages, parse_tools_and_choice,
    StreamEvent, ToolChoice, ToolStreamFilter,
};
use caelum_core::{CaelumError, Result};
use caelum_gguf::GgufFile;
use caelum_kernels::{Backend, CpuBackend};
#[cfg(feature = "gpu")]
use caelum_kernels::GpuContext;
use caelum_models::{
    gpu_supported_arch, CaelumModel, GenerationStats, KvDiskCache, KvPrecision, SamplerConfig,
};
use caelum_tokenizer::{ChatMessage, ChatRole, ChatTemplate, Tokenizer};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct ServerState {
    tokenizer: Tokenizer,
    template: ChatTemplate,
    arch: String,
    model_id: String,
    hw_label: String,
    kv_mode: String,
    max_seq_len: usize,
    num_threads: usize,
    metrics: Arc<SchedulerMetrics>,
    sched_tx: mpsc::Sender<SchedulerRequest>,
    embed_tx: mpsc::Sender<EmbedRequest>,
    default_sampler: SamplerConfig,
}

/// Default concurrent slot count based on model architecture.
pub fn default_slots_for_arch(arch: &str) -> usize {
    match arch {
        "llama"
        | "qwen2"
        | "qwen2moe"
        | "qwen3"
        | "qwen3moe"
        | "gemma"
        | "gemma2"
        | "gemma3"
        | "phi3"
        | "starcoder2"
        | "mistral" => 4,
        _ => 1,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_server(
    model_path: &str,
    host: &str,
    port: u16,
    threads: Option<usize>,
    max_ctx: Option<usize>,
    kv_precision: KvPrecision,
    template_override: Option<&str>,
    enable_repack: bool,
    use_gpu: bool,
    requested_slots: Option<usize>,
    default_sampler: SamplerConfig,
    kv_cache_dir: Option<String>,
) -> Result<()> {
    let backend = CpuBackend::new(threads);
    println!("[Caelum Server] Loading GGUF via zero-copy mmap: {model_path}");
    let mut gguf = GgufFile::open(model_path)?;
    let arch = gguf.architecture().unwrap_or("llama").to_string();
    let num_slots = requested_slots
        .unwrap_or_else(|| default_slots_for_arch(&arch))
        .max(1);
    let model_id = Path::new(model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("caelum-{arch}"));
    let tokenizer = if arch == "celestia" && gguf.get_meta("tokenizer.ggml.tokens").is_none() {
        let (v, _) = gguf.tensor("token_embd.weight")?.dims_2d()?;
        Tokenizer::celestia_default(v)
    } else {
        Tokenizer::from_gguf(&gguf)?
    };
    let template = match template_override {
        None | Some("auto") => ChatTemplate::from_gguf(&gguf),
        Some(name) => ChatTemplate::from_name(name)
            .ok_or_else(|| CaelumError::Runtime(format!("unknown --template '{name}'")))?,
    };
    // Free bulky vocab/merges arrays from GGUF metadata now that Tokenizer is built (~25–60 MB saved!)
    gguf.release_tokenizer_metadata();

    // Gracefully fall back to CPU when the requested architecture has no GPU runner yet.
    let use_gpu = if use_gpu && !gpu_supported_arch(&arch) {
        eprintln!(
            "[Caelum Server] GPU runner does not support '{arch}' yet; falling back to CPU SIMD."
        );
        false
    } else {
        use_gpu
    };

    let (mut model, hw_label) = if use_gpu {
        #[cfg(feature = "gpu")]
        {
            let gpu = Arc::new(GpuContext::new()?);
            let label = format!("wgpu {}", gpu.device_summary());
            let m = CaelumModel::from_gguf_gpu_slots(&gguf, gpu, max_ctx, num_slots)?;
            // Evict uploaded weight pages from host page cache (`MADV_DONTNEED`) so GPU server stays tiny in RAM!
            gguf.advise_dontneed();
            (m, label)
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err(CaelumError::Runtime(
                "--gpu requires compiling with `--features gpu` (cargo build --release --features gpu)".into(),
            ));
        }
    } else {
        let mut m = CaelumModel::from_gguf_with_kv_slots(&gguf, max_ctx, kv_precision, num_slots)?;
        if enable_repack && crate::should_repack_for_ram(gguf.file_size()) {
            m.optimize_for_backend(&backend);
        }
        let label = format!("{} ({} threads)", backend.caps(), backend.num_threads());
        (m, label)
    };

    let kv_disk = match kv_cache_dir {
        Some(dir) if model.supports_kv_disk() && !use_gpu => {
            println!("[Caelum Server] Disk KV prefix cache: {dir}");
            Some(KvDiskCache::new(dir, arch.clone()))
        }
        Some(_) => {
            eprintln!(
                "[Caelum Server] Disk KV cache is only supported for CPU Llama/Qwen models; ignoring --kv-cache-dir."
            );
            None
        }
        None => None,
    };

    let active_slots = model.num_slots();
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    println!("============================================================");
    println!(
        "  CAELUM v{} MULTI-USER CONTINUOUS BATCHING SERVER READY",
        env!("CARGO_PKG_VERSION")
    );
    println!("  Listen:   http://{addr}");
    println!(
        "  Model:    {model_id} ({arch}, {:.1}M params) | tmpl={} | {}={:.0}MB | KV: {} ({:.1} MB)",
        gguf.total_parameters() as f64 / 1e6,
        template.name(),
        if use_gpu { "vram" } else { "packed" },
        model.packed_bytes() as f64 / (1024.0 * 1024.0),
        model.kv_mode_label(),
        model.kv_cache_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Batching: Continuous (iteration-level) | {} concurrent KV slot{} | ctx={}",
        active_slots,
        if active_slots == 1 { "" } else { "s" },
        model.max_seq_len()
    );
    println!("  Hardware: {hw_label}");
    println!("  Endpoints:");
    println!("    GET  / or /chat            (Interactive Web Chat — Claude/ChatGPT style)");
    println!("    GET  /docs                 (Interactive Web Docs & API Reference)");
    println!("    GET  /health               (Live slots_active / queue_depth telemetry)");
    println!("    GET  /v1/models");
    println!("    POST /v1/chat/completions  (multi-user SSE, tools/function calling, json_object, prefix-cache)");
    println!("    POST /v1/completions       (IDE FIM tab autocomplete: Qwen/DeepSeek/StarCoder2, SSE/JSON)");
    println!("    POST /v1/embeddings        (last-token pooled embeddings, L2-normalized)");
    println!("    POST /v1/celestia/propose  (Lenout strict SchemaGrammar + prefix-cache)");
    println!("============================================================");

    let metrics = Arc::new(SchedulerMetrics::new(active_slots));
    let (sched_tx, sched_rx) = mpsc::channel::<SchedulerRequest>();
    let (embed_tx, embed_rx) = mpsc::channel::<EmbedRequest>();

    let state = Arc::new(ServerState {
        tokenizer,
        template,
        arch,
        model_id,
        hw_label,
        kv_mode: model.kv_mode_label().to_string(),
        max_seq_len: model.max_seq_len(),
        num_threads: backend.num_threads(),
        metrics: Arc::clone(&metrics),
        sched_tx,
        embed_tx,
        default_sampler,
    });

    // Spawn non-blocking multi-threaded HTTP acceptor; main thread owns `gguf` + `model`
    // and drives the Continuous Batching Scheduler loop directly with zero lifetime overhead.
    let accept_state = Arc::clone(&state);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            match stream {
                Ok(mut stream) => {
                    let st = Arc::clone(&accept_state);
                    std::thread::spawn(move || {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                        let _ = stream.set_nodelay(true);
                        if let Err(e) = handle_connection(&mut stream, &st) {
                            eprintln!("[Caelum Server] Request error: {e}");
                        }
                    });
                }
                Err(e) => eprintln!("[Caelum Server] Accept error: {e}"),
            }
        }
    });

    run_scheduler_loop(
        &mut model,
        &backend,
        &state.tokenizer,
        sched_rx,
        embed_rx,
        kv_disk.as_ref(),
        metrics,
    );
    Ok(())
}

fn submit_and_collect(
    state: &ServerState,
    prompt_tokens: Vec<u32>,
    max_new_tokens: usize,
    sampler_cfg: SamplerConfig,
    grammar: GrammarKind,
    stop_sequences: Vec<String>,
) -> Result<(String, GenerationStats)> {
    let (tx, rx) = mpsc::channel();
    state
        .sched_tx
        .send(SchedulerRequest {
            prompt_tokens,
            max_new_tokens,
            sampler_cfg,
            grammar,
            stop_sequences,
            tx,
        })
        .map_err(|_| CaelumError::Runtime("scheduler stopped".into()))?;

    for item in rx {
        match item {
            StreamItem::Token(_) => {}
            StreamItem::Done { text, stats } => return Ok((text, stats)),
            StreamItem::Error(e) => return Err(CaelumError::Runtime(e)),
        }
    }
    Err(CaelumError::Runtime("scheduler closed stream prematurely".into()))
}

fn submit_stream(
    state: &ServerState,
    prompt_tokens: Vec<u32>,
    max_new_tokens: usize,
    sampler_cfg: SamplerConfig,
    grammar: GrammarKind,
    stop_sequences: Vec<String>,
) -> Result<mpsc::Receiver<StreamItem>> {
    let (tx, rx) = mpsc::channel();
    state
        .sched_tx
        .send(SchedulerRequest {
            prompt_tokens,
            max_new_tokens,
            sampler_cfg,
            grammar,
            stop_sequences,
            tx,
        })
        .map_err(|_| CaelumError::Runtime("scheduler stopped".into()))?;
    Ok(rx)
}

fn handle_connection(stream: &mut TcpStream, state: &ServerState) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body);

    if method == "OPTIONS" {
        return write_response(stream, "204 No Content", "");
    }

    if method == "GET" || method == "HEAD" {
        if let Some((content_type, body)) = crate::web_assets::resolve(path) {
            return write_static_response(stream, "200 OK", content_type, body, method == "HEAD");
        }
    }

    let tokenizer = &state.tokenizer;
    let template = state.template;
    let model_id = state.model_id.as_str();

    match (method, path) {
        ("GET", "/health") => {
            let now = unix_ts();
            let resp = format!(
                r#"{{"status":"healthy","engine":"caelum-rs","version":"{}","model":"{}","architecture":"{}","template":"{}","kernel":"{}","kv_mode":"{}","threads":{},"batching":"continuous","slots_total":{},"slots_active":{},"queue_depth":{},"total_requests":{},"total_tokens_generated":{},"timestamp":{}}}"#,
                env!("CARGO_PKG_VERSION"),
                escape_json(model_id),
                escape_json(&state.arch),
                template.name(),
                escape_json(&state.hw_label),
                escape_json(&state.kv_mode),
                state.num_threads,
                state.metrics.slots_total.load(Ordering::Relaxed),
                state.metrics.slots_active.load(Ordering::Relaxed),
                state.metrics.queue_depth.load(Ordering::Relaxed),
                state.metrics.total_requests.load(Ordering::Relaxed),
                state.metrics.total_tokens_generated.load(Ordering::Relaxed),
                now
            );
            write_response(stream, "200 OK", &resp)
        }
        ("GET", "/v1/models") => {
            let now = unix_ts();
            let resp = format!(
                r#"{{"object":"list","data":[{{"id":"{}","object":"model","created":{},"owned_by":"caelum-rs","architecture":"{}","context_length":{}}}]}}"#,
                escape_json(model_id),
                now,
                escape_json(&state.arch),
                state.max_seq_len
            );
            write_response(stream, "200 OK", &resp)
        }
        ("POST", "/v1/chat/completions") => {
            let req = match JsonValue::parse(&body_str) {
                Ok(v) => v,
                Err(e) => {
                    return write_response(
                        stream,
                        "400 Bad Request",
                        &format!(r#"{{"error":{{"message":"invalid JSON: {}"}}}}"#, escape_json(&e)),
                    );
                }
            };

            let mut messages = parse_openai_messages(&req);
            let (tools, tool_choice) = parse_tools_and_choice(&req);
            let tools_active = !tools.is_empty() && tool_choice != ToolChoice::None;
            if tools_active {
                inject_tools_into_messages(&mut messages, &tools, &tool_choice);
            }

            let max_tokens = req
                .get("max_completion_tokens")
                .or_else(|| req.get("max_tokens"))
                .and_then(JsonValue::as_usize)
                .unwrap_or(512);
            let is_stream = req
                .get("stream")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let stop_seqs = parse_stop_sequences(&req);
            let json_mode = req
                .get("response_format")
                .and_then(|rf| rf.get("type"))
                .and_then(JsonValue::as_str)
                .map(|t| t == "json_object" || t == "json_schema")
                .unwrap_or(false);

            let mut sampler_base = state.default_sampler.clone();
            if tools_active && req.get("temperature").is_none() {
                sampler_base.temperature = 0.2;
            }
            let sampler_cfg = parse_sampler_params(&req, &sampler_base);

            let formatted = template.format(&messages, true);
            let prompt_tokens = tokenizer.encode(&formatted, tokenizer.add_bos);
            let grammar = if json_mode && !tools_active {
                GrammarKind::Json
            } else {
                GrammarKind::None
            };

            if is_stream {
                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                stream.write_all(header.as_bytes())?;
                stream.flush()?;

                let created = unix_ts();
                let cmpl_id = format!("chatcmpl-caelum-{created}");
                let mut write_err = false;
                let escaped_model = escape_json(model_id);

                // Initial role delta per OpenAI SSE specification
                let role_chunk = format!(
                    "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{escaped_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
                );
                if stream.write_all(role_chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    return Ok(());
                }

                let emit_text = |s: &mut TcpStream, err: &mut bool, txt: &str| {
                    if *err || txt.is_empty() {
                        return;
                    }
                    let chunk = format!(
                        "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{escaped_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        escape_json(txt)
                    );
                    if s.write_all(chunk.as_bytes()).is_err() || s.flush().is_err() {
                        *err = true;
                    }
                };

                let emit_event = |s: &mut TcpStream, err: &mut bool, ev: StreamEvent<'_>| match ev {
                    StreamEvent::Text(txt) => emit_text(s, err, txt),
                    StreamEvent::ToolCall(idx, call) => {
                        if *err {
                            return;
                        }
                        let head = format!(
                            "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{escaped_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{idx},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                            escape_json(&call.id),
                            escape_json(&call.name),
                        );
                        let args = format!(
                            "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{escaped_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{idx},\"function\":{{\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                            escape_json(&call.arguments_json),
                        );
                        if s.write_all(head.as_bytes()).is_err()
                            || s.write_all(args.as_bytes()).is_err()
                            || s.flush().is_err()
                        {
                            *err = true;
                        }
                    }
                };

                let mut tool_filter = if tools_active {
                    Some(ToolStreamFilter::new(&tools, created))
                } else {
                    None
                };

                let rx = submit_stream(
                    state,
                    prompt_tokens,
                    max_tokens,
                    sampler_cfg,
                    grammar,
                    stop_seqs,
                )?;
                let mut final_stats: Option<GenerationStats> = None;

                for item in rx {
                    match item {
                        StreamItem::Token(piece) => {
                            if piece.is_empty() {
                                continue;
                            }
                            if let Some(ref mut filter) = tool_filter {
                                filter.push(&piece, |ev| emit_event(stream, &mut write_err, ev));
                            } else {
                                emit_text(stream, &mut write_err, &piece);
                            }
                            if write_err {
                                // Drop `rx` immediately so scheduler reclaims KV slot on next step!
                                return Ok(());
                            }
                        }
                        StreamItem::Done { stats, .. } => {
                            final_stats = Some(stats);
                            break;
                        }
                        StreamItem::Error(msg) => {
                            let err_chunk = format!(
                                "data: {{\"error\":{{\"message\":\"{}\"}}}}\n\ndata: [DONE]\n\n",
                                escape_json(&msg)
                            );
                            let _ = stream.write_all(err_chunk.as_bytes());
                            let _ = stream.flush();
                            return Ok(());
                        }
                    }
                }

                let mut has_tool_calls = false;
                if let Some(ref mut filter) = tool_filter {
                    filter.finish(|ev| emit_event(stream, &mut write_err, ev));
                    has_tool_calls = filter.emitted_tool_calls > 0;
                }

                if !write_err {
                    let finish_reason = if has_tool_calls {
                        "tool_calls"
                    } else {
                        final_stats
                            .as_ref()
                            .map(|s| s.finish_reason.as_str())
                            .unwrap_or("stop")
                    };
                    let (pt, gt, ct) = final_stats
                        .map(|s| (s.prompt_tokens, s.generated_tokens, s.cached_prompt_tokens))
                        .unwrap_or((0, 0, 0));
                    let final_chunk = format!(
                        "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{escaped_model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{pt},\"completion_tokens\":{gt},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{ct}}}}}}}\n\ndata: [DONE]\n\n",
                        pt + gt,
                    );
                    let _ = stream.write_all(final_chunk.as_bytes());
                    let _ = stream.flush();
                }
                return Ok(());
            }

            let (output, stats) = match submit_and_collect(
                state,
                prompt_tokens,
                max_tokens,
                sampler_cfg,
                grammar,
                stop_seqs,
            ) {
                Ok(v) => v,
                Err(e) => {
                    return write_response(
                        stream,
                        "400 Bad Request",
                        &format!(r#"{{"error":{{"message":"{}"}}}}"#, escape_json(&e.to_string())),
                    );
                }
            };

            let now = unix_ts();
            let (content_opt, tool_calls) = if tools_active {
                extract_tool_calls(&output, &tools, now)
            } else {
                (Some(output), Vec::new())
            };

            let (message_json, finish_reason) = if !tool_calls.is_empty() {
                let content_field = match content_opt {
                    Some(ref c) => format!(r#""{}""#, escape_json(c)),
                    None => "null".to_string(),
                };
                let calls_json: Vec<String> =
                    tool_calls.iter().map(|c| c.to_openai_json()).collect();
                (
                    format!(
                        r#"{{"role":"assistant","content":{},"tool_calls":[{}]}}"#,
                        content_field,
                        calls_json.join(",")
                    ),
                    "tool_calls",
                )
            } else {
                let text = content_opt.unwrap_or_default();
                (
                    format!(r#"{{"role":"assistant","content":"{}"}}"#, escape_json(&text)),
                    stats.finish_reason.as_str(),
                )
            };

            let resp = format!(
                r#"{{"id":"chatcmpl-caelum-{}","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{},"finish_reason":"{}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}},"prefill_tps":{:.2},"decode_tps":{:.2}}}}}"#,
                now,
                now,
                escape_json(model_id),
                message_json,
                finish_reason,
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens,
                stats.cached_prompt_tokens,
                stats.prefill_tps(),
                stats.decode_tps()
            );
            write_response(stream, "200 OK", &resp)
        }
        ("POST", "/v1/completions") => {
            let req = match JsonValue::parse(&body_str) {
                Ok(v) => v,
                Err(e) => {
                    return write_response(
                        stream,
                        "400 Bad Request",
                        &format!(r#"{{"error":{{"message":"invalid JSON: {}"}}}}"#, escape_json(&e)),
                    );
                }
            };

            let prompt_raw = req
                .get("prompt")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let suffix = req.get("suffix").and_then(JsonValue::as_str);
            let max_tokens = req
                .get("max_tokens")
                .and_then(JsonValue::as_usize)
                .unwrap_or(128);
            let is_stream = req
                .get("stream")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let stop_seqs = parse_stop_sequences(&req);

            // Auto-format Qwen2.5-Coder / DeepSeek / StarCoder2 FIM when `suffix` is supplied
            let effective_prompt = if let Some(suf) = suffix {
                if tokenizer.token_id("<|fim_prefix|>").is_some() {
                    format!("<|fim_prefix|>{prompt_raw}<|fim_suffix|>{suf}<|fim_middle|>")
                } else if tokenizer.token_id("<｜fim▁begin｜>").is_some() {
                    format!("<｜fim▁begin｜>{prompt_raw}<｜fim▁hole｜>{suf}<｜fim▁end｜>")
                } else if tokenizer.token_id("<fim_prefix>").is_some() {
                    format!("<fim_prefix>{prompt_raw}<fim_suffix>{suf}<fim_middle>")
                } else {
                    prompt_raw
                }
            } else {
                prompt_raw
            };

            let prompt_tokens = tokenizer.encode(&effective_prompt, tokenizer.add_bos);
            let mut sampler_base = state.default_sampler.clone();
            sampler_base.temperature = 0.2;
            sampler_base.top_p = 0.95;
            let sampler_cfg = parse_sampler_params(&req, &sampler_base);

            if is_stream {
                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                stream.write_all(header.as_bytes())?;
                stream.flush()?;

                let cmpl_id = format!("cmpl-caelum-{}", unix_ts());
                let created = unix_ts();
                let rx = submit_stream(
                    state,
                    prompt_tokens,
                    max_tokens,
                    sampler_cfg,
                    GrammarKind::None,
                    stop_seqs,
                )?;
                let mut final_stats: Option<GenerationStats> = None;

                for item in rx {
                    match item {
                        StreamItem::Token(piece) => {
                            if piece.is_empty() {
                                continue;
                            }
                            let chunk = format!(
                                "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}\n\n",
                                cmpl_id,
                                created,
                                escape_json(model_id),
                                escape_json(&piece)
                            );
                            if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err()
                            {
                                return Ok(());
                            }
                        }
                        StreamItem::Done { stats, .. } => {
                            final_stats = Some(stats);
                            break;
                        }
                        StreamItem::Error(msg) => {
                            let err_chunk = format!(
                                "data: {{\"error\":{{\"message\":\"{}\"}}}}\n\ndata: [DONE]\n\n",
                                escape_json(&msg)
                            );
                            let _ = stream.write_all(err_chunk.as_bytes());
                            let _ = stream.flush();
                            return Ok(());
                        }
                    }
                }

                let finish_reason = final_stats
                    .as_ref()
                    .map(|s| s.finish_reason.as_str())
                    .unwrap_or("stop");
                let (pt, gt, ct) = final_stats
                    .map(|s| (s.prompt_tokens, s.generated_tokens, s.cached_prompt_tokens))
                    .unwrap_or((0, 0, 0));
                let final_chunk = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}\n\ndata: [DONE]\n\n",
                    cmpl_id,
                    created,
                    escape_json(model_id),
                    finish_reason,
                    pt,
                    gt,
                    pt + gt,
                    ct
                );
                let _ = stream.write_all(final_chunk.as_bytes());
                let _ = stream.flush();
                return Ok(());
            }

            let (output, stats) = match submit_and_collect(
                state,
                prompt_tokens,
                max_tokens,
                sampler_cfg,
                GrammarKind::None,
                stop_seqs,
            ) {
                Ok(v) => v,
                Err(e) => {
                    return write_response(
                        stream,
                        "400 Bad Request",
                        &format!(r#"{{"error":{{"message":"{}"}}}}"#, escape_json(&e.to_string())),
                    );
                }
            };
            let now = unix_ts();
            let resp = format!(
                r#"{{"id":"cmpl-caelum-{}","object":"text_completion","created":{},"model":"{}","choices":[{{"text":"{}","index":0,"finish_reason":"{}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}},"prefill_tps":{:.2},"decode_tps":{:.2}}}}}"#,
                now,
                now,
                escape_json(model_id),
                escape_json(&output),
                stats.finish_reason.as_str(),
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens,
                stats.cached_prompt_tokens,
                stats.prefill_tps(),
                stats.decode_tps()
            );
            write_response(stream, "200 OK", &resp)
        }
        ("POST", "/v1/celestia/propose") => {
            let req = JsonValue::parse(&body_str).unwrap_or(JsonValue::Null);
            let prompt = req
                .get("prompt")
                .and_then(JsonValue::as_str)
                .unwrap_or("Create a design card")
                .to_string();
            let mode = req
                .get("workspace_mode")
                .and_then(JsonValue::as_str)
                .unwrap_or("design")
                .to_string();
            let request_id = req
                .get("request_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("req_caelum")
                .to_string();
            let fp = req
                .get("context_fingerprint")
                .and_then(JsonValue::as_str)
                .unwrap_or("fp_caelum")
                .to_string();
            let max_tokens = req
                .get("max_tokens")
                .and_then(JsonValue::as_usize)
                .unwrap_or(768);

            let sys = build_lenout_system_prompt(&mode, &request_id, &fp);
            let messages = vec![
                ChatMessage {
                    role: ChatRole::System,
                    content: sys,
                },
                ChatMessage {
                    role: ChatRole::User,
                    content: prompt,
                },
            ];
            let formatted = template.format(&messages, true);
            let prompt_tokens = tokenizer.encode(&formatted, tokenizer.add_bos);
            let mut sampler_base = state.default_sampler.clone();
            sampler_base.temperature = 0.2;
            let sampler_cfg = parse_sampler_params(&req, &sampler_base);

            let (output, stats) = match submit_and_collect(
                state,
                prompt_tokens,
                max_tokens,
                sampler_cfg,
                GrammarKind::LenoutSchema(mode),
                Vec::new(),
            ) {
                Ok(v) => v,
                Err(e) => {
                    return write_response(
                        stream,
                        "400 Bad Request",
                        &format!(r#"{{"ok":false,"error":{{"message":"{}"}}}}"#, escape_json(&e.to_string())),
                    );
                }
            };

            let trimmed = output.trim();
            let resp = if trimmed.starts_with('{') && trimmed.ends_with('}') {
                format!(
                    r#"{{"ok":true,"engine":"caelum-rs","cached_prompt_tokens":{},"prefill_tps":{:.2},"decode_tps":{:.2},"proposal":{}}}"#,
                    stats.cached_prompt_tokens,
                    stats.prefill_tps(),
                    stats.decode_tps(),
                    trimmed
                )
            } else {
                format!(
                    r#"{{"ok":false,"engine":"caelum-rs","raw_output":"{}","error":{{"code":"incomplete_json","message":"max_tokens reached before JSON object closed"}}}}"#,
                    escape_json(trimmed)
                )
            };
            write_response(stream, "200 OK", &resp)
        }
        ("POST", "/v1/embeddings") => {
            let req = match JsonValue::parse(&body_str) {
                Ok(v) => v,
                Err(e) => {
                    return write_response(
                        stream,
                        "400 Bad Request",
                        &format!(r#"{{"error":{{"message":"invalid JSON: {}"}}}}"#, escape_json(&e)),
                    );
                }
            };

            let inputs: Vec<String> = match req.get("input") {
                Some(JsonValue::Str(s)) => vec![s.clone()],
                Some(JsonValue::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| v.as_str().map(ToString::to_string))
                    .collect(),
                _ => Vec::new(),
            };
            if inputs.is_empty() {
                return write_response(
                    stream,
                    "400 Bad Request",
                    r#"{"error":{"message":"input must be a non-empty string or array of strings"}}"#,
                );
            }

            let mut data = Vec::with_capacity(inputs.len());
            let mut total_tokens = 0usize;
            for (index, text) in inputs.iter().enumerate() {
                let tokens = state.tokenizer.encode(text, state.tokenizer.add_bos);
                total_tokens += tokens.len();
                let (tx, rx) = mpsc::channel();
                if state
                    .embed_tx
                    .send(EmbedRequest { tokens, tx })
                    .is_err()
                {
                    return write_response(
                        stream,
                        "503 Service Unavailable",
                        r#"{"error":{"message":"embedding scheduler is unavailable"}}"#,
                    );
                }
                let mut embedding = match rx.recv() {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) => {
                        return write_response(
                            stream,
                            "503 Service Unavailable",
                            &format!(
                                r#"{{"error":{{"message":"{}"}}}}"#,
                                escape_json(&e.to_string())
                            ),
                        );
                    }
                    Err(_) => {
                        return write_response(
                            stream,
                            "503 Service Unavailable",
                            r#"{"error":{"message":"embedding scheduler stopped"}}"#,
                        );
                    }
                };

                // L2 normalize for cosine-similarity consumers.
                let norm = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for v in &mut embedding {
                        *v /= norm;
                    }
                }
                let values: Vec<String> = embedding.iter().map(|v| v.to_string()).collect();
                data.push(format!(
                    r#"{{"object":"embedding","index":{},"embedding":[{}]}}"#,
                    index,
                    values.join(",")
                ));
            }

            let resp = format!(
                r#"{{"object":"list","data":[{}],"model":"{}","usage":{{"prompt_tokens":{},"total_tokens":{}}}}}"#,
                data.join(","),
                escape_json(model_id),
                total_tokens,
                total_tokens
            );
            write_response(stream, "200 OK", &resp)
        }
        _ => write_response(stream, "404 Not Found", r#"{"error":"route not found"}"#),
    }
}

fn parse_stop_sequences(req: &JsonValue) -> Vec<String> {
    match req.get("stop") {
        Some(JsonValue::Str(s)) => vec![s.clone()],
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

/// Applies OpenAI-style sampler overrides from a request body onto a base config.
/// Malformed values are ignored instead of returning HTTP 400.
fn parse_sampler_params(req: &JsonValue, base: &SamplerConfig) -> SamplerConfig {
    let mut cfg = base.clone();

    if let Some(v) = req.get("temperature").and_then(JsonValue::as_f64) {
        cfg.temperature = v as f32;
    }
    if let Some(v) = req.get("top_p").and_then(JsonValue::as_f64) {
        cfg.top_p = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = req.get("top_k").and_then(JsonValue::as_usize) {
        cfg.top_k = v;
    }
    if let Some(v) = req.get("min_p").and_then(JsonValue::as_f64) {
        cfg.min_p = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = req.get("seed").and_then(JsonValue::as_f64) {
        if v.is_finite() && v >= 0.0 {
            cfg.seed = v as u64;
        }
    }
    if let Some(v) = req.get("repetition_penalty").and_then(JsonValue::as_f64) {
        if v > 0.0 {
            cfg.repetition_penalty = v as f32;
        }
    }
    if let Some(v) = req.get("frequency_penalty").and_then(JsonValue::as_f64) {
        cfg.frequency_penalty = v as f32;
    }
    if let Some(v) = req.get("presence_penalty").and_then(JsonValue::as_f64) {
        cfg.presence_penalty = v as f32;
    }
    if let Some(JsonValue::Object(map)) = req.get("logit_bias") {
        let mut bias = Vec::with_capacity(map.len());
        for (key, value) in map {
            if let (Ok(token_id), Some(b)) = (key.parse::<u32>(), value.as_f64()) {
                bias.push((token_id, b as f32));
            }
        }
        cfg.logit_bias = bias;
    }

    cfg
}

fn write_response(stream: &mut TcpStream, status: &str, body: &str) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_static_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
    head_only: bool,
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        stream.write_all(body.as_bytes())?;
    }
    stream.flush()?;
    Ok(())
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_sampler_params_overrides() {
        let base = SamplerConfig::default();
        let req = JsonValue::parse(
            r#"{"temperature":0.1,"top_k":1,"seed":7,"repetition_penalty":1.3,"frequency_penalty":0.2,"presence_penalty":0.1,"min_p":0.05,"logit_bias":{"42":-5.0,"bad":1.0}}"#,
        )
        .unwrap();
        let cfg = parse_sampler_params(&req, &base);
        assert!((cfg.temperature - 0.1).abs() < 1e-6);
        assert_eq!(cfg.top_k, 1);
        assert_eq!(cfg.seed, 7);
        assert!((cfg.repetition_penalty - 1.3).abs() < 1e-6);
        assert!((cfg.frequency_penalty - 0.2).abs() < 1e-6);
        assert!((cfg.presence_penalty - 0.1).abs() < 1e-6);
        assert!((cfg.min_p - 0.05).abs() < 1e-6);
        assert_eq!(cfg.logit_bias, vec![(42, -5.0)]);
    }

    #[test]
    fn test_parse_sampler_params_ignores_bad_types() {
        let base = SamplerConfig::default();
        let req = JsonValue::parse(
            r#"{"temperature":"hot","top_k":-1,"seed":-4,"min_p":2.0,"logit_bias":"nope"}"#,
        )
        .unwrap();
        let cfg = parse_sampler_params(&req, &base);
        assert_eq!(cfg.temperature, base.temperature);
        assert_eq!(cfg.top_k, base.top_k);
        assert_eq!(cfg.seed, base.seed);
        assert_eq!(cfg.min_p, 1.0);
        assert!(cfg.logit_bias.is_empty());
    }
}
