//! Alderson Native Rust Sidecar (`aldersond`: ONNX Runtime + Envoy ext_authz gRPC + HTTP/OCSF/Prometheus).

mod engine;
mod envoy_grpc;
mod hooks;
mod sql_guard;
mod waf_lexers;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use mimalloc::MiMalloc;
use serde::Deserialize;

use crate::engine::{percentiles, resolve_default_ort_dylib, AldersonSidecar, ScoreEventRequest};
use crate::envoy_grpc::{build_envoy_raw_http, EnvoyAuthzService};
use crate::hooks::{HookConfig, HookDispatcher, HookKind, PayloadFormat};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Parser, Debug)]
#[command(name = "aldersond", about = "Alderson Rust ONNX + Envoy ext_authz Sidecar")]
struct Cli {
    /// Path to model bundle directory (containing manifest.json, *.onnx, tokenizer.json)
    #[arg(long, default_value = "models/alderson/onnx")]
    bundle: PathBuf,
    /// Encoder precision: "default" or "int8"
    #[arg(long, default_value = "default")]
    precision: String,
    /// Intra-op CPU threads per ONNX Runtime session
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Number of parallel ONNX Runtime worker sessions
    #[arg(long, default_value_t = 1)]
    workers: usize,
    /// HTTP bind port for REST / OCSF / Envoy HTTP ext_authz / Prometheus /metrics
    #[arg(long, default_value_t = 8080)]
    http_port: u16,
    /// gRPC bind port for Envoy v3 External Authorization
    #[arg(long, default_value_t = 50051)]
    grpc_port: u16,
    /// Skip SHA-256 verification on startup
    #[arg(long, default_value_t = false)]
    skip_sha256: bool,
    /// Run built-in latency and throughput benchmark and print JSON, then exit
    #[arg(long, default_value_t = false)]
    bench: bool,
    /// Number of iterations for --bench
    #[arg(long, default_value_t = 120)]
    bench_iters: usize,
    /// Offline batch-score a JSONL file of ScoreEventRequest events (zero sockets, multi-worker)
    #[arg(long)]
    eval_jsonl: Option<PathBuf>,
    /// Output JSONL file path for --eval-jsonl decisions
    #[arg(long)]
    eval_out: Option<PathBuf>,
    /// Route --eval-jsonl raw HTTP records through Envoy ext_authz header/body reconstruction
    #[arg(long, default_value_t = false)]
    eval_envoy: bool,
    /// Optional JSON file configuring multiple alert hooks (webhooks, jsonl sinks)
    #[arg(long)]
    hooks_config: Option<PathBuf>,
    /// Webhook URL to dispatch alert payloads to (repeatable)
    #[arg(long = "webhook-url")]
    webhook_urls: Vec<String>,
    /// HMAC-SHA256 signing secret for --webhook-url
    #[arg(long)]
    webhook_secret: Option<String>,
    /// Payload format for --webhook-url: ocsf, decision, slack, or pagerduty
    #[arg(long, default_value = "ocsf")]
    webhook_format: String,
    /// Comma-separated tiers that trigger --webhook-url / --jsonl-output
    #[arg(long, default_value = "auto_block,incident_page")]
    webhook_tiers: String,
    /// Per-entity deduplication cooldown in seconds for --webhook-url
    #[arg(long, default_value_t = 0.0)]
    webhook_cooldown_sec: f64,
    /// Append newline-delimited alert JSON to a file path, stdout, or stderr
    #[arg(long)]
    jsonl_output: Option<String>,
}

#[derive(Deserialize)]
struct BatchRequest {
    events: Vec<ScoreEventRequest>,
    #[serde(default)]
    format: Option<String>,
}

#[derive(Deserialize)]
struct FeedbackRequest {
    #[serde(default = "default_tenant")]
    tenant_id: String,
    #[serde(default = "default_surface")]
    surface: String,
    #[serde(default = "default_true")]
    is_false_positive: bool,
    entity_id: Option<String>,
}

fn default_tenant() -> String {
    "default".to_string()
}
fn default_surface() -> String {
    "http_waf".to_string()
}
fn default_true() -> bool {
    true
}

async fn healthz(State(sc): State<Arc<AldersonSidecar>>) -> Json<serde_json::Value> {
    Json(sc.health_json())
}

async fn metrics(State(sc): State<Arc<AldersonSidecar>>) -> Response {
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        sc.prometheus_metrics(),
    )
        .into_response()
}

async fn score_one(
    State(sc): State<Arc<AldersonSidecar>>,
    Json(req): Json<ScoreEventRequest>,
) -> Response {
    let want_ocsf = req.format.as_deref() == Some("ocsf");
    match tokio::task::spawn_blocking(move || sc.score_event(&req)).await {
        Ok(Ok(dec)) => {
            if want_ocsf {
                Json(dec.to_ocsf_finding()).into_response()
            } else {
                Json(serde_json::to_value(dec).unwrap()).into_response()
            }
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn score_batch(
    State(sc): State<Arc<AldersonSidecar>>,
    Json(req): Json<BatchRequest>,
) -> Response {
    let want_ocsf = req.format.as_deref() == Some("ocsf");
    let res = tokio::task::spawn_blocking(move || -> Result<Vec<serde_json::Value>> {
        let decs = sc.score_events_batch(&req.events)?;
        let mut out = Vec::with_capacity(decs.len());
        for dec in decs {
            if want_ocsf {
                out.push(dec.to_ocsf_finding());
            } else {
                out.push(serde_json::to_value(dec)?);
            }
        }
        Ok(out)
    })
    .await;
    match res {
        Ok(Ok(decs)) => Json(serde_json::json!({"decisions": decs})).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn envoy_http_authz(
    State(sc): State<Arc<AldersonSidecar>>,
    headers: HeaderMap,
    body: String,
) -> Response {
    let method = headers
        .get("x-original-method")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("POST");
    let uri = headers
        .get("x-original-uri")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("/");
    let actor = headers
        .get("x-forwarded-for")
        .or_else(|| headers.get("x-actor-id"))
        .and_then(|v| v.to_str().ok())
        .unwrap_or("envoy-client")
        .to_string();
    let tenant = headers
        .get("x-tenant-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("default")
        .to_string();
    let hdr_pairs: Vec<(&str, &str)> = headers
        .iter()
        .filter_map(|(k, v)| v.to_str().ok().map(|vs| (k.as_str(), vs)))
        .collect();
    let raw = build_envoy_raw_http(method, uri, hdr_pairs, &body);
    let req = ScoreEventRequest {
        raw,
        entity_id: actor,
        tenant_id: tenant,
        surface: "http_waf".to_string(),
        target_id: None,
        ts: None,
        http_status: None,
        entity_role: "external_ip".to_string(),
        asset_criticality: 0.7,
        route_expected_prose: false,
        format: None,
    };
    match tokio::task::spawn_blocking(move || sc.score_event(&req)).await {
        Ok(Ok(dec)) => {
            let status = if dec.tier == "auto_block" {
                StatusCode::FORBIDDEN
            } else {
                StatusCode::OK
            };
            (status, Json(dec)).into_response()
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

#[derive(Deserialize, Default)]
struct TestHookRequest {
    #[serde(default)]
    hook: Option<String>,
    #[serde(default = "default_tenant")]
    tenant_id: String,
}

async fn hooks_status(State(sc): State<Arc<AldersonSidecar>>) -> Json<serde_json::Value> {
    Json(sc.hooks_status_json())
}

async fn hooks_test(
    State(sc): State<Arc<AldersonSidecar>>,
    body: Option<Json<TestHookRequest>>,
) -> Json<serde_json::Value> {
    let req = body.map(|b| b.0).unwrap_or_default();
    Json(sc.emit_test_hook(req.hook.as_deref(), &req.tenant_id))
}

async fn feedback(
    State(sc): State<Arc<AldersonSidecar>>,
    Json(req): Json<FeedbackRequest>,
) -> Json<serde_json::Value> {
    Json(sc.record_feedback(
        &req.tenant_id,
        &req.surface,
        req.is_false_positive,
        req.entity_id.as_deref(),
    ))
}

fn reconstruct_raw_http_via_envoy(raw: &str) -> String {
    let norm = raw.replace("\r\n", "\n");
    // Preserve CRLF embedded inside the HTTP request line (e.g. URI/header splitting or mail injection
    // placed before `HTTP/1.1`) instead of splitting & silently discarding injected lines!
    let mut all_lines = norm.split('\n');
    let first_raw = all_lines.next().unwrap_or("GET / HTTP/1.1");
    let first_trim = first_raw.trim();
    let first_parts: Vec<&str> = first_trim.split_whitespace().collect();
    if first_parts.len() < 2
        || !matches!(
            first_parts[0],
            "GET" | "POST" | "PUT" | "DELETE" | "PATCH" | "HEAD" | "OPTIONS" | "TRACE" | "CONNECT"
        )
    {
        return raw.to_string();
    }
    let mut req_line = first_trim.to_string();
    let mut rest_lines: Vec<&str> = all_lines.collect();
    let mut hdr_start = 0usize;
    if !first_parts
        .last()
        .map(|s| s.starts_with("HTTP/"))
        .unwrap_or(false)
    {
        // Request target had embedded newline(s) before `HTTP/1.x` — re-join with `%0d%0a` until `HTTP/` line!
        for (idx, ln) in rest_lines.iter().enumerate() {
            req_line.push_str("%0d%0a");
            req_line.push_str(ln.trim());
            hdr_start = idx + 1;
            if ln
                .split_whitespace()
                .last()
                .map(|s| s.starts_with("HTTP/"))
                .unwrap_or(false)
            {
                break;
            }
            if idx >= 8 {
                break;
            }
        }
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    let method = parts[0];
    let mut uri = if parts.len() >= 3
        && parts.last().map(|s| s.starts_with("HTTP/")).unwrap_or(false)
    {
        parts[1..parts.len() - 1].join(" ")
    } else {
        parts[1..].join(" ")
    };
    let ul = uri.to_ascii_lowercase();
    if ul.starts_with("http://") || ul.starts_with("https://") {
        if let Some((_, after)) = uri.split_once("://") {
            uri = match after.split_once('/') {
                Some((_, rest)) => format!("/{}", rest),
                None => "/".to_string(),
            };
        }
    }
    let mut hdrs: Vec<(&str, &str)> = Vec::new();
    let mut body_start = rest_lines.len();
    for (idx, ln) in rest_lines.iter().enumerate().skip(hdr_start) {
        if ln.is_empty() {
            body_start = idx + 1;
            break;
        }
        if let Some((k, v)) = ln.split_once(':') {
            hdrs.push((k.trim(), v.trim()));
        } else {
            hdrs.push(("X-Malformed-Line", ln.trim()));
        }
    }
    let body = if body_start < rest_lines.len() {
        rest_lines[body_start..].join("\n")
    } else {
        String::new()
    };
    let _ = &mut rest_lines;
    build_envoy_raw_http(method, &uri, hdrs, &body)
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(dylib) = resolve_default_ort_dylib() {
        std::env::set_var("ORT_DYLIB_PATH", dylib);
    }

    let sidecar = Arc::new(AldersonSidecar::load(
        &cli.bundle,
        &cli.precision,
        cli.threads,
        cli.workers,
        !cli.skip_sha256,
    )?);

    if cli.bench {
        let rep = sidecar.run_native_benchmark(cli.bench_iters)?;
        println!("{}", serde_json::to_string_pretty(&rep)?);
        return Ok(());
    }

    if let Some(ref in_path) = cli.eval_jsonl {
        let f = File::open(in_path)?;
        let reader = BufReader::new(f);
        let mut items: Vec<(String, ScoreEventRequest)> = Vec::new();
        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let ls = line.trim();
            if ls.is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(ls)?;
            let id = v
                .get("id")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("row-{}", idx));
            let mut req: ScoreEventRequest = serde_json::from_value(v)?;
            if cli.eval_envoy && (req.surface == "http_waf" || req.surface == "auto") {
                req.raw = reconstruct_raw_http_via_envoy(&req.raw);
            }
            items.push((id, req));
        }

        let n_items = items.len();
        let n_workers = cli.workers.max(1);
        let t_start = Instant::now();
        let fp_before = sidecar
            .fastpath_skips
            .load(std::sync::atomic::Ordering::Relaxed);
        let results: Vec<(String, crate::engine::ScoreDecision)> = if n_workers > 1 && n_items > 1 {
            let chunk_sz = n_items.div_ceil(n_workers);
            let mut all_out: Vec<(String, crate::engine::ScoreDecision)> = Vec::with_capacity(n_items);
            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::new();
                for chunk in items.chunks(chunk_sz) {
                    let sc = Arc::clone(&sidecar);
                    handles.push(s.spawn(move || -> Result<Vec<(String, crate::engine::ScoreDecision)>> {
                        let reqs: Vec<ScoreEventRequest> = chunk.iter().map(|(_, r)| r.clone()).collect();
                        let decs = sc.score_events_batch(&reqs)?;
                        Ok(chunk
                            .iter()
                            .zip(decs)
                            .map(|((id, _), d)| (id.clone(), d))
                            .collect())
                    }));
                }
                for h in handles {
                    all_out.extend(h.join().unwrap()?);
                }
                Ok(())
            })?;
            all_out
        } else {
            let reqs: Vec<ScoreEventRequest> = items.iter().map(|(_, r)| r.clone()).collect();
            let decs = sidecar.score_events_batch(&reqs)?;
            items
                .iter()
                .zip(decs)
                .map(|((id, _), d)| (id.clone(), d))
                .collect()
        };
        let elapsed_s = t_start.elapsed().as_secs_f64().max(1e-6);
        let fp_after = sidecar
            .fastpath_skips
            .load(std::sync::atomic::Ordering::Relaxed);
        let lats: Vec<f64> = results.iter().map(|(_, d)| d.latency_ms).collect();
        let (p50, p99) = percentiles(&lats);

        if let Some(ref out_path) = cli.eval_out {
            let mut bw = BufWriter::new(File::create(out_path)?);
            for (id, dec) in &results {
                let row = serde_json::json!({
                    "id": id,
                    "tier": dec.tier,
                    "base_score": dec.base_score,
                    "entity_score": dec.entity_score,
                    "syntax_hit": dec.syntax_hit,
                    "syntax_evidence": dec.syntax_evidence,
                    "latency_ms": dec.latency_ms,
                });
                writeln!(bw, "{}", serde_json::to_string(&row)?)?;
            }
            bw.flush()?;
        }

        let summary = serde_json::json!({
            "n_events": n_items,
            "workers": n_workers,
            "threads_per_worker": cli.threads,
            "precision": cli.precision,
            "envoy_mode": cli.eval_envoy,
            "elapsed_sec": (elapsed_s * 1000.0).round() / 1000.0,
            "throughput_rps": (n_items as f64 / elapsed_s).round(),
            "p50_ms": (p50 * 1000.0).round() / 1000.0,
            "p99_ms": (p99 * 1000.0).round() / 1000.0,
            "fastpath_skips": fp_after - fp_before,
            "fastpath_pct": ((fp_after - fp_before) as f64 * 1000.0 / n_items.max(1) as f64).round() / 10.0,
        });
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    let mut hook_configs: Vec<HookConfig> = Vec::new();
    let mut queue_capacity: Option<usize> = None;
    if let Some(ref cfg_path) = cli.hooks_config {
        let loaded = HookDispatcher::load_file(cfg_path)?;
        hook_configs.extend(loaded.hooks);
        queue_capacity = loaded.queue_capacity;
    }
    let cli_tiers: Vec<String> = cli
        .webhook_tiers
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let cli_fmt = PayloadFormat::parse(&cli.webhook_format)?;
    for (idx, url) in cli.webhook_urls.iter().enumerate() {
        hook_configs.push(HookConfig {
            name: format!("cli-webhook-{}", idx + 1),
            kind: HookKind::Webhook,
            url: Some(url.clone()),
            path: None,
            format: cli_fmt,
            tiers: cli_tiers.clone(),
            surfaces: Vec::new(),
            tenants: Vec::new(),
            headers: HashMap::new(),
            secret: cli.webhook_secret.clone(),
            routing_key: None,
            timeout_ms: 3000,
            max_retries: 2,
            cooldown_sec: cli.webhook_cooldown_sec,
        });
    }
    if let Some(ref jsonl_path) = cli.jsonl_output {
        hook_configs.push(HookConfig {
            name: "cli-jsonl".to_string(),
            kind: HookKind::Jsonl,
            url: None,
            path: Some(jsonl_path.clone()),
            format: cli_fmt,
            tiers: cli_tiers.clone(),
            surfaces: Vec::new(),
            tenants: Vec::new(),
            headers: HashMap::new(),
            secret: None,
            routing_key: None,
            timeout_ms: 3000,
            max_retries: 0,
            cooldown_sec: 0.0,
        });
    }
    if !hook_configs.is_empty() {
        let dispatcher = Arc::new(HookDispatcher::start(hook_configs, queue_capacity)?);
        sidecar.attach_hooks(dispatcher);
    }

    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics))
        .route("/v1/score", post(score_one))
        .route("/v1/score/batch", post(score_batch))
        .route("/v1/envoy/ext_authz", post(envoy_http_authz))
        .route("/v1/feedback", post(feedback))
        .route("/v1/hooks", get(hooks_status))
        .route("/v1/hooks/test", post(hooks_test))
        .with_state(Arc::clone(&sidecar));

    let http_addr = SocketAddr::from(([0, 0, 0, 0], cli.http_port));
    let grpc_addr = SocketAddr::from(([0, 0, 0, 0], cli.grpc_port));
    let grpc_svc = EnvoyAuthzService::new(Arc::clone(&sidecar));

    eprintln!(
        "aldersond ({}, workers={}, threads={}, hooks={}) | HTTP={} | Envoy ext_authz gRPC={}",
        cli.precision,
        cli.workers,
        cli.threads,
        sidecar.hooks_status_json()["configured"],
        http_addr,
        grpc_addr
    );

    let http_listener = tokio::net::TcpListener::bind(http_addr).await?;
    let http_fut = axum::serve(http_listener, app);
    let grpc_fut = tonic::transport::Server::builder()
        .add_service(grpc_svc)
        .serve(grpc_addr);

    tokio::try_join!(
        async { http_fut.await.map_err(anyhow::Error::from) },
        async { grpc_fut.await.map_err(anyhow::Error::from) },
    )?;
    Ok(())
}
