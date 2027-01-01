//! Alderson native Rust inference engine:
//! - Dual-graph ONNX Runtime (`encoder.onnx` / `encoder_int8.onnx` + `state_step.onnx`)
//! - Fixed-bucket tokenization (`L in {64, 128, 256}`) via Hugging Face Rust `tokenizers`
//! - Fixed `2.0 KB` `half::f16` (`[4, 256]`) O(1) bounded true-LRU Actor & Target states per `tenant_id`
//! - Fixed-memory Count-Min `RaritySketch` (128 KB/tenant) replacing unbounded `op_transitions`
//! - Per-tenant locking (`RwLock<HashMap<String, Arc<Mutex<TenantStore>>>>`)
//! - PII/secret redaction, deterministic inline HTTP syntax checks, O(1) entity context features
//! - Root-cause evidence buffer, OCSF v1.x `class_uid=2004`, and Prometheus `/metrics`

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use half::f16;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::hooks::HookDispatcher;

pub const CONTEXT_FEATURE_DIM: usize = 40;
pub const NUM_STAGES: usize = 8;
pub const STAGE_NAMES: [&str; NUM_STAGES] = [
    "recon",
    "initial_access",
    "execution",
    "persistence",
    "priv_esc",
    "credential_access",
    "lateral_movement",
    "exfiltration",
];

#[derive(Debug, Clone, Deserialize)]
pub struct ModelManifest {
    pub schema_version: String,
    #[serde(default = "default_version")]
    pub version: String,
    pub embed_dim: usize,
    pub ctx_dim: usize,
    pub num_heads: usize,
    pub head_state_dim: usize,
    pub state_bytes_fp16: usize,
    pub max_length: usize,
    pub fixed_buckets: Vec<usize>,
    pub default_threshold: f32,
    pub inline_threshold: f32,
    pub default_encoder: String,
    pub int8_encoder: String,
    pub state_step: String,
    pub tokenizer: String,
    #[serde(default)]
    pub sha256: HashMap<String, String>,
}

fn default_version() -> String {
    "1.0.0".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScoreEventRequest {
    #[serde(alias = "text", alias = "log")]
    pub raw: String,
    #[serde(default = "default_anon")]
    pub entity_id: String,
    #[serde(default = "default_tenant")]
    pub tenant_id: String,
    #[serde(default = "default_auto")]
    pub surface: String,
    pub target_id: Option<String>,
    pub ts: Option<f64>,
    pub http_status: Option<u16>,
    #[serde(default = "default_unknown")]
    pub entity_role: String,
    #[serde(default = "default_crit")]
    pub asset_criticality: f32,
    #[serde(default)]
    pub route_expected_prose: bool,
    #[serde(default)]
    pub format: Option<String>,
}

fn default_anon() -> String {
    "anon".to_string()
}
fn default_tenant() -> String {
    "default".to_string()
}
fn default_auto() -> String {
    "auto".to_string()
}
fn default_unknown() -> String {
    "unknown".to_string()
}
fn default_crit() -> f32 {
    0.5
}

#[derive(Debug, Clone, Serialize)]
pub struct EvidenceItem {
    pub ts: f64,
    pub surface: String,
    pub event_score: f32,
    pub entity_score: f32,
    pub delta_score: f32,
    pub top_stage: String,
    pub syntax_evidence: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScoreDecision {
    pub tenant_id: String,
    pub entity_id: String,
    pub target_id: String,
    pub ts: f64,
    pub dt_sec: f32,
    pub surface: String,
    pub tier: String,
    pub event_score: f32,
    pub entity_score: f32,
    pub target_entity_score: f32,
    pub base_score: f32,
    pub syntax_hit: bool,
    pub syntax_evidence: String,
    pub active_stages: Vec<(String, f32)>,
    pub latency_ms: f64,
    pub top_evidence: Vec<EvidenceItem>,
}

impl ScoreDecision {
    pub fn to_ocsf_finding(&self) -> serde_json::Value {
        let (sev_id, sev_name) = match self.tier.as_str() {
            "auto_block" => (5, "Critical"),
            "incident_page" => (4, "High"),
            "verify" => (3, "Medium"),
            "watch" => (2, "Low"),
            _ => (1, "Informational"),
        };
        let act_id = match self.tier.as_str() {
            "auto_block" => 2,
            "allow" | "allowlisted" => 1,
            _ => 99,
        };
        serde_json::json!({
            "class_uid": 2004,
            "class_name": "Detection Finding",
            "category_uid": 2,
            "category_name": "Findings",
            "activity_id": 1,
            "type_uid": 200401,
            "time": (self.ts * 1000.0) as i64,
            "severity_id": sev_id,
            "severity": sev_name,
            "action_id": act_id,
            "action": self.tier,
            "metadata": {
                "version": "1.3.0",
                "product": {"name": "Alderson", "vendor_name": "alderson", "version": "1.0.0"},
                "tenant_uid": self.tenant_id,
            },
            "finding_info": {
                "uid": format!("{}:{}:{}", self.tenant_id, self.entity_id, (self.ts * 1000.0) as i64),
                "title": format!("Alderson {} on {} ({})", self.tier, self.surface, self.entity_id),
                "analytic": {"name": "Alderson", "type": "Inline Streaming Sensor"},
            },
            "actor": {"user": {"uid": self.entity_id}},
            "resources": [{"uid": self.target_id, "type": self.surface}],
            "evidences": self.top_evidence,
            "unmapped": {
                "entity_score": self.entity_score,
                "event_score": self.event_score,
                "base_score": self.base_score,
                "syntax_hit": self.syntax_hit,
                "syntax_evidence": self.syntax_evidence,
                "latency_ms": self.latency_ms,
            }
        })
    }
}

struct CompiledDetectors {
    jwt_re: Regex,
    secret_re: Regex,
    ssn_re: Regex,
    sqli_re: Regex,
    xss_re: Regex,
    cmdi_re: Regex,
    lfi_re: Regex,
    ssti_re: Regex,
    ssrf_re: Regex,
    priv_re: Regex,
    egress_re: Regex,
    denied_re: Regex,
    auto_role_re: Regex,
    readonly_meta_re: Regex,
    op_re: Regex,
    bin_re: Regex,
    path_re: Regex,
    pod_re: Regex,
    host_re: Regex,
    res_re: Regex,
}

impl CompiledDetectors {
    fn new() -> Self {
        Self {
            jwt_re: Regex::new(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}").unwrap(),
            secret_re: Regex::new(r"(?i)\b(bearer\s+[A-Za-z0-9\-._~+/]{16,}=*|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,})").unwrap(),
            ssn_re: Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").unwrap(),
            sqli_re: Regex::new(r"(?i)(?:union\s+(?:all\s+)?select\b|'\s*(?:or|and)\s+['\d]+=|;\s*(?:drop|delete|insert|update)\s+|sleep\(\d+\)|waitfor\s+delay|information_schema\b)").unwrap(),
            xss_re: Regex::new(r"(?i)(?:<script\b|javascript:|on(?:error|load|mouseover|focus)\s*=|<iframe\b|<svg\b[^>]*onload)").unwrap(),
            cmdi_re: Regex::new(r"(?i)(?:[;|&`]\s*(?:cat|id|whoami|uname|curl|wget|nc|bash|sh|python)\b|\$\([^)]+\)|/bin/(?:ba)?sh)").unwrap(),
            lfi_re: Regex::new(r"(?i)(?:\.\./\.\./|/etc/passwd|/etc/shadow|win\.ini|php://filter)").unwrap(),
            ssti_re: Regex::new(r"(?i)(?:\$\{jndi:(?:ldap|rmi|dns)://|\{\{\s*\d+\s*[\*\+]\s*\d+\s*\}\}|<!ENTITY\s+\w+\s+SYSTEM)").unwrap(),
            ssrf_re: Regex::new(r"(?i)(?:169\.254\.169\.254|metadata\.google\.internal|file:///etc/)").unwrap(),
            priv_re: Regex::new(r"(?i)(?:secretsmanager:|kms:|sts:AssumeRole|iam:(?:Create|Attach|Put|Add|Update|PassRole)|keyvault|SecretGet|exec_shell|sudo\b|/etc/shadow|/root/\.ssh|mimikatz|export_db|\bnc\s+-e\b|os\.system\()").unwrap(),
            egress_re: Regex::new(r"(?i)(?:webhook|pastebin|oast\.|interact\.sh|ngrok|burpcollaborator|discord\.com/api/webhooks|transfer\.sh|169\.254\.169\.254|metadata\.google\.internal)").unwrap(),
            denied_re: Regex::new(r"(?i)(?:err=(?:AccessDenied|Unauthorized|Forbidden)|status=Failure|code=403|code=401)").unwrap(),
            auto_role_re: Regex::new(r"(?i)(?:\bservice\b|\bci\b|\bdaemon\b|ir_automation|responder|backup|datadog|prometheus|healthcheck)").unwrap(),
            readonly_meta_re: Regex::new(r"(?i)op=(?:sts:GetCallerIdentity|iam:ListRoles|iam:GetRole|s3:(?:ListBuckets|ListObjects|GetObject|HeadObject|PutObject)|ec2:(?:DescribeInstances|DescribeSnapshots)|rds:DescribeDBInstances|logs:GetLogEvents|cloudwatch:(?:GetMetricData|PutMetricData)|kms:ListKeys|keyvault:SecretList|vault:list|healthcheck)").unwrap(),
            op_re: Regex::new(r"\bop=([^\s|]+)").unwrap(),
            bin_re: Regex::new(r"\b(?:bin|cmd)=([^\s|]+)").unwrap(),
            path_re: Regex::new(r"\bpath=([^\s|?]+)").unwrap(),
            pod_re: Regex::new(r"\bpod=([^\s|]+)").unwrap(),
            host_re: Regex::new(r"\bhost=([^\s|]+)").unwrap(),
            res_re: Regex::new(r"\b(?:target|res|resource|vault|role)=([^\s|]+)").unwrap(),
        }
    }

    fn extract_op_key(&self, canon: &str, surface: &str) -> String {
        if let Some(c) = self.op_re.captures(canon) {
            let op = &c[1][..c[1].len().min(64)];
            if (op == "execve" || op == "process_exec" || op == "openat" || op == "read" || op == "write")
                && surface == "host_ebpf"
            {
                if let Some(bc) = self.bin_re.captures(canon) {
                    return format!("ebpf:{}:{}", op, &bc[1][..bc[1].len().min(48)]);
                }
                if let Some(pc) = self.path_re.captures(canon) {
                    return format!("ebpf:{}:{}", op, &pc[1][..pc[1].len().min(48)]);
                }
            }
            return op.to_string();
        }
        if surface == "http_waf" {
            if let Some(c) = self.path_re.captures(canon) {
                return format!("http:{}", &c[1][..c[1].len().min(48)]);
            }
            return "http:/".to_string();
        }
        String::new()
    }

    fn scrub_pii(&self, text: &str) -> String {
        let s1 = self.jwt_re.replace_all(text, "REDACTED_JWT");
        let s2 = self.secret_re.replace_all(&s1, "REDACTED_SECRET");
        let s3 = self.ssn_re.replace_all(&s2, "REDACTED_SSN");
        s3.into_owned()
    }

    fn canonicalize(&self, raw: &str) -> String {
        let scrubbed = self.scrub_pii(raw.trim());
        if let Some(first_line) = scrubbed.lines().next() {
            let parts: Vec<&str> = first_line.split_whitespace().collect();
            if parts.len() >= 3
                && matches!(parts[0], "GET" | "POST" | "PUT" | "DELETE" | "PATCH" | "HEAD" | "OPTIONS")
                && parts.last().map(|s| s.starts_with("HTTP/")).unwrap_or(false)
            {
                let uri = parts[1..parts.len() - 1].join(" ");
                let (path, query) = match uri.split_once('?') {
                    Some((p, q)) => (p, Some(q)),
                    None => (uri.as_str(), None),
                };
                let rest: Vec<&str> = scrubbed.lines().skip(1).filter(|l| !l.trim().is_empty()).collect();
                let mut out = format!("method={} path={}", parts[0], path);
                if let Some(q) = query {
                    out.push_str(&format!(" query={}", q));
                }
                if !rest.is_empty() {
                    out.push_str(&format!(" body={}", rest.join(" ")));
                }
                return out;
            }
        }
        scrubbed
    }

    fn detect_surface(&self, canon: &str, hint: &str) -> String {
        if matches!(hint, "http_waf" | "cloud_iam" | "host_ebpf" | "mcp_agent") {
            return hint.to_string();
        }
        if canon.starts_with("op=mcp:") || canon.contains(" op=mcp:") {
            return "mcp_agent".to_string();
        }
        if canon.starts_with("method=") || canon.contains(" method=") {
            return "http_waf".to_string();
        }
        if canon.contains("op=ebpf_") || canon.contains("op=process_") || canon.contains("bin=") || canon.contains("cmd=") {
            return "host_ebpf".to_string();
        }
        "cloud_iam".to_string()
    }

    fn extract_target(&self, canon: &str, surface: &str, explicit: Option<&str>) -> String {
        if let Some(t) = explicit {
            if !t.trim().is_empty() {
                return t.trim().to_string();
            }
        }
        if surface == "http_waf" {
            if let Some(c) = self.path_re.captures(canon) {
                return format!("route:{}", &c[1][..c[1].len().min(80)]);
            }
            return "route:/".to_string();
        }
        if surface == "host_ebpf" {
            if let Some(c) = self.pod_re.captures(canon) {
                return format!("pod:{}", &c[1][..c[1].len().min(80)]);
            }
            if let Some(c) = self.host_re.captures(canon) {
                return format!("host:{}", &c[1][..c[1].len().min(80)]);
            }
        }
        if let Some(c) = self.res_re.captures(canon) {
            return format!("res:{}", &c[1][..c[1].len().min(80)]);
        }
        if let Some(c) = self.op_re.captures(canon) {
            let svc = c[1].split(':').next().unwrap_or(&c[1]);
            return format!("svc:{}", svc);
        }
        format!("surface:{}", surface)
    }

    fn url_decode_lossy(s: &str) -> String {
        let bytes = s.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'+' {
                out.push(b' ');
                i += 1;
            } else if bytes[i] == b'%' && i + 2 < bytes.len() {
                if let (Some(h1), Some(h2)) = ((bytes[i + 1] as char).to_digit(16), (bytes[i + 2] as char).to_digit(16)) {
                    out.push(((h1 << 4) | h2) as u8);
                    i += 3;
                    continue;
                }
                out.push(bytes[i]);
                i += 1;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    fn check_syntax(&self, canon: &str, surface: &str) -> ([f32; 8], bool, String) {
        let mut flags = [0.0f32; 8];
        if surface != "http_waf" && surface != "mcp_agent" {
            return (flags, false, String::new());
        }
        let decoded = Self::url_decode_lossy(&Self::url_decode_lossy(canon));
        let mut hits: Vec<&str> = Vec::new();
        if self.sqli_re.is_match(&decoded) {
            flags[0] = 1.0;
            hits.push("sqli:syntax");
        }
        if self.xss_re.is_match(&decoded) {
            flags[1] = 1.0;
            hits.push("xss:tag_or_handler");
        }
        if self.cmdi_re.is_match(&decoded) {
            flags[2] = 1.0;
            hits.push("cmdi:shell_meta");
        }
        if self.lfi_re.is_match(&decoded) {
            flags[3] = 1.0;
            hits.push("lfi:path_traversal");
        }
        if self.ssti_re.is_match(&decoded) {
            flags[4] = 1.0;
            hits.push("ssti:template_or_jndi");
        }
        if self.ssrf_re.is_match(&decoded) {
            flags[5] = 1.0;
            hits.push("ssrf:imds_or_file");
        }
        let is_hit = !hits.is_empty();
        (flags, is_hit, hits.join(","))
    }
}

pub fn hash_state_leaf(
    epoch: u64,
    entity_id: &str,
    prev_digest: &[u8; 32],
    state_fp16: &[f16],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x00]);
    h.update(epoch.to_le_bytes());
    h.update((entity_id.len() as u64).to_le_bytes());
    h.update(entity_id.as_bytes());
    h.update(prev_digest);
    for v in state_fp16 {
        h.update(v.to_bits().to_le_bytes());
    }
    h.finalize().into()
}

pub fn hash_merkle_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x01]);
    h.update(left);
    h.update(right);
    h.finalize().into()
}

pub fn hash_epoch_seal(prev_seal: &[u8; 32], root: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x02]);
    h.update(prev_seal);
    h.update(root);
    h.finalize().into()
}

pub fn merkle_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    if leaves.is_empty() {
        return [0u8; 32];
    }
    let mut level = leaves.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i < level.len() {
            let left = &level[i];
            let right = if i + 1 < level.len() { &level[i + 1] } else { left };
            next.push(hash_merkle_node(left, right));
            i += 2;
        }
        level = next;
    }
    level[0]
}

struct EntitySlot {
    state_fp16: Vec<f16>,
    first_ts: f64,
    last_ts: f64,
    last_was_err: bool,
    last_op: String,
    ewma_rate_1m: f32,
    high_hits: u32,
    last_ent_score: f32,
    last_esc: f32,
    epoch: u64,
    digest: [u8; 32],
    win_events: VecDeque<(f64, String, String, bool, bool)>,
    evidence: Vec<EvidenceItem>,
}

impl EntitySlot {
    fn new(state_elems: usize, ts: f64) -> Self {
        Self {
            state_fp16: vec![f16::ZERO; state_elems],
            first_ts: ts,
            last_ts: ts,
            last_was_err: false,
            last_op: String::new(),
            ewma_rate_1m: 0.0,
            high_hits: 0,
            last_ent_score: -3.0,
            last_esc: 0.0,
            epoch: 0,
            digest: [0u8; 32],
            win_events: VecDeque::with_capacity(64),
            evidence: Vec::with_capacity(5),
        }
    }

    fn state_f32(&self) -> Vec<f32> {
        self.state_fp16.iter().map(|v| v.to_f32()).collect()
    }

    fn set_state_f32(&mut self, entity_id: &str, data: &[f32]) {
        for (dst, &src) in self.state_fp16.iter_mut().zip(data.iter()) {
            *dst = f16::from_f32(src);
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.digest = hash_state_leaf(self.epoch, entity_id, &self.digest, &self.state_fp16);
    }
}

const NONE_IDX: usize = usize::MAX;
const RARITY_SKETCH_DEPTH: usize = 4;
const RARITY_SKETCH_WIDTH: usize = 8192; // 4 * 8192 * 4B = 128 KB fixed per tenant

struct LruNode<V> {
    key: String,
    val: V,
    pinned: bool,
    prev: usize,
    next: usize,
}

struct StaleNode<V> {
    key: String,
    val: V,
    pinned: bool,
}

/// O(1) bounded true-LRU store backed by an intrusive index-linked list,
/// paired with a bounded `z`-axis risk-pinned stale ring (`stale.len() <= cap`).
struct BoundedLru<V> {
    cap: usize,
    head: usize,
    tail: usize,
    index: HashMap<String, usize>,
    nodes: Vec<LruNode<V>>,
    stale: Vec<StaleNode<V>>,
    stale_index: HashMap<String, usize>,
    stale_cursor: usize,
    pub evictions: u64,
    pub z_recoveries: u64,
}

impl<V> BoundedLru<V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            head: NONE_IDX,
            tail: NONE_IDX,
            index: HashMap::new(),
            nodes: Vec::new(),
            stale: Vec::new(),
            stale_index: HashMap::new(),
            stale_cursor: 0,
            evictions: 0,
            z_recoveries: 0,
        }
    }

    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn stale_len(&self) -> usize {
        self.stale.len()
    }

    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if prev != NONE_IDX {
            self.nodes[prev].next = next;
        } else {
            self.head = next;
        }
        if next != NONE_IDX {
            self.nodes[next].prev = prev;
        } else {
            self.tail = prev;
        }
        self.nodes[idx].prev = NONE_IDX;
        self.nodes[idx].next = NONE_IDX;
    }

    fn push_front(&mut self, idx: usize) {
        self.nodes[idx].prev = NONE_IDX;
        self.nodes[idx].next = self.head;
        if self.head != NONE_IDX {
            self.nodes[self.head].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head != idx {
            self.unlink(idx);
            self.push_front(idx);
        }
    }

    fn push_stale(&mut self, key: String, val: V, pinned: bool) {
        if let Some(&si) = self.stale_index.get(&key) {
            let keep_pin = self.stale[si].pinned || pinned;
            self.stale[si] = StaleNode { key, val, pinned: keep_pin };
            return;
        }
        if self.stale.len() < self.cap {
            let pos = self.stale.len();
            self.stale_index.insert(key.clone(), pos);
            self.stale.push(StaleNode { key, val, pinned });
            return;
        }
        let probe_limit = self.cap.min(16);
        let mut chosen = NONE_IDX;
        for step in 0..probe_limit {
            let cand = (self.stale_cursor + step) % self.cap;
            if !self.stale[cand].pinned {
                chosen = cand;
                self.stale_cursor = cand + 1;
                break;
            }
        }
        if chosen == NONE_IDX {
            if !pinned {
                return;
            }
            chosen = self.stale_cursor % self.cap;
            self.stale_cursor += 1;
        }
        self.stale_index.remove(&self.stale[chosen].key);
        self.stale_index.insert(key.clone(), chosen);
        self.stale[chosen] = StaleNode { key, val, pinned };
    }

    fn take_stale(&mut self, key: &str) -> Option<(V, bool)> {
        let si = self.stale_index.remove(key)?;
        let last = self.stale.len() - 1;
        let removed = self.stale.swap_remove(si);
        if si < self.stale.len() {
            let moved_key = self.stale[si].key.clone();
            self.stale_index.insert(moved_key, si);
        }
        let _ = last;
        Some((removed.val, removed.pinned))
    }

    fn set_pinned(&mut self, key: &str, pinned: bool) {
        if let Some(&idx) = self.index.get(key) {
            self.nodes[idx].pinned |= pinned;
        }
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        let idx = *self.index.get(key)?;
        self.move_to_front(idx);
        Some(&mut self.nodes[idx].val)
    }

    fn get_or_restore_with<F: FnOnce() -> V>(&mut self, key: String, make: F) -> (&mut V, bool) {
        if let Some(&idx) = self.index.get(&key) {
            self.move_to_front(idx);
            return (&mut self.nodes[idx].val, false);
        }
        let (val, pinned, restored_z) = if let Some((st_val, st_pin)) = self.take_stale(&key) {
            self.z_recoveries += 1;
            (st_val, st_pin, true)
        } else {
            (make(), false, false)
        };
        let idx = if self.nodes.len() >= self.cap {
            let victim = self.tail;
            self.unlink(victim);
            let old_key = std::mem::replace(&mut self.nodes[victim].key, key.clone());
            self.index.remove(&old_key);
            let old_val = std::mem::replace(&mut self.nodes[victim].val, val);
            let old_pin = std::mem::replace(&mut self.nodes[victim].pinned, pinned);
            self.push_stale(old_key, old_val, old_pin);
            self.evictions += 1;
            victim
        } else {
            let idx = self.nodes.len();
            self.nodes.push(LruNode {
                key: key.clone(),
                val,
                pinned,
                prev: NONE_IDX,
                next: NONE_IDX,
            });
            idx
        };
        self.index.insert(key, idx);
        self.push_front(idx);
        (&mut self.nodes[idx].val, restored_z)
    }

    fn get_or_insert_with<F: FnOnce() -> V>(&mut self, key: String, make: F) -> &mut V {
        self.get_or_restore_with(key, make).0
    }

    fn insert(&mut self, key: String, val: V) {
        if let Some(&idx) = self.index.get(&key) {
            self.nodes[idx].val = val;
            self.move_to_front(idx);
            return;
        }
        let _ = self.get_or_insert_with(key, || val);
    }
}

/// Fixed-memory Count-Min Sketch (128 KB) with `x`-axis (`x=2` exact bigram -> `x=1` service prefix)
/// IDF-gated backoff and `x=1` global operation familiarity (`f[18]`).
struct RaritySketch {
    width: usize,
    counters: Vec<u32>,
}

impl RaritySketch {
    fn new(width: usize) -> Self {
        Self {
            width: width.max(1),
            counters: vec![0u32; RARITY_SKETCH_DEPTH * width.max(1)],
        }
    }

    fn byte_len(&self) -> usize {
        self.counters.len() * std::mem::size_of::<u32>()
    }

    fn service_prefix(op: &str) -> &str {
        op.split(':').next().unwrap_or(op)
    }

    fn bump_domain(&mut self, domain: u8, a: &str, b: &str) -> u32 {
        let mut hasher = Sha256::new();
        hasher.update([domain]);
        hasher.update((a.len() as u64).to_le_bytes());
        hasher.update(a.as_bytes());
        hasher.update([0x1f]);
        hasher.update(b.as_bytes());
        let digest = hasher.finalize();

        let mut min_prior = u32::MAX;
        for row in 0..RARITY_SKETCH_DEPTH {
            let off = row * 8;
            let h = u64::from_le_bytes(digest[off..off + 8].try_into().unwrap());
            let pos = row * self.width + (h as usize % self.width);
            let cur = self.counters[pos];
            if cur < min_prior {
                min_prior = cur;
            }
            self.counters[pos] = cur.saturating_add(1);
        }
        min_prior
    }

    /// `x=1` unigram operation frequency (domain `0x10`) -> returns `f[18]` in `[0.0, 1.0]`.
    fn observe_op_x1(&mut self, op: &str) -> f32 {
        let prior = self.bump_domain(0x10, op, "");
        ((1.0 + prior as f32).ln() / 10.0).min(1.0)
    }

    /// `x=2 -> x=1` transition rarity:
    /// - Domain `0x12`: exact bigram `prev_op -> cur_op`
    /// - Domain `0x11`: service-prefix backoff `service(prev_op) -> service(cur_op)`
    fn observe(&mut self, prev_op: &str, cur_op: &str) -> f32 {
        let prior_x2 = self.bump_domain(0x12, prev_op, cur_op);
        let p_svc = Self::service_prefix(prev_op);
        let c_svc = Self::service_prefix(cur_op);
        let prior_x1 = self.bump_domain(0x11, p_svc, c_svc);

        let r_x2 = 1.0 / (1.0 + prior_x2 as f32).sqrt();
        let r_x1 = 1.0 / (1.0 + prior_x1 as f32).sqrt();
        if p_svc == c_svc {
            0.55 * r_x2 + 0.45 * r_x1
        } else {
            0.80 * r_x2 + 0.20 * r_x1
        }
    }
}

struct TargetSlot {
    state_fp16: Vec<f16>,
    last_ts: f64,
}

struct TenantStore {
    actors: BoundedLru<EntitySlot>,
    targets: BoundedLru<TargetSlot>,
    op_transitions: RaritySketch,
    threshold_offsets: HashMap<String, f32>,
    allowlist_entities: HashSet<String>,
    epoch_counter: u64,
    last_epoch_seal: [u8; 32],
}

impl TenantStore {
    fn new(max_entities: usize, max_targets: usize) -> Self {
        Self {
            actors: BoundedLru::new(max_entities),
            targets: BoundedLru::new(max_targets),
            op_transitions: RaritySketch::new(RARITY_SKETCH_WIDTH),
            threshold_offsets: HashMap::new(),
            allowlist_entities: HashSet::new(),
            epoch_counter: 0,
            last_epoch_seal: [0u8; 32],
        }
    }

    fn seal_epoch(&mut self) -> [u8; 32] {
        let leaves: Vec<[u8; 32]> = self.actors.nodes.iter().map(|n| n.val.digest).collect();
        let root = merkle_root(&leaves);
        self.epoch_counter = self.epoch_counter.wrapping_add(1);
        self.last_epoch_seal = hash_epoch_seal(&self.last_epoch_seal, &root);
        self.last_epoch_seal
    }
}

struct OrtWorker {
    enc_sess: Session,
    step_sess: Session,
}

pub type StepStateOutputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

pub struct AldersonSidecar {
    pub manifest: ModelManifest,
    pub precision: String,
    _env: ort::environment::Environment,
    tokenizer: Tokenizer,
    pad_id: i64,
    detectors: CompiledDetectors,
    workers: Vec<Mutex<OrtWorker>>,
    next_worker: std::sync::atomic::AtomicUsize,
    tenants: RwLock<HashMap<String, Arc<Mutex<TenantStore>>>>,
    max_entities: usize,
    max_targets: usize,
    pub total_events: std::sync::atomic::AtomicU64,
    pub auto_blocks: std::sync::atomic::AtomicU64,
    pub incident_pages: std::sync::atomic::AtomicU64,
    pub feedback_fp: std::sync::atomic::AtomicU64,
    pub feedback_tp: std::sync::atomic::AtomicU64,
    latencies_ms: Mutex<VecDeque<f64>>,
    hooks: Mutex<Option<Arc<HookDispatcher>>>,
}

fn sha256_path(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading {:?}", path))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hex::encode(hasher.finalize()))
}

impl AldersonSidecar {
    pub fn load(
        bundle_dir: &Path,
        precision: &str,
        intra_threads: usize,
        num_workers: usize,
        verify_sha256: bool,
    ) -> Result<Self> {
        let manifest_path = bundle_dir.join("manifest.json");
        let manifest_str = fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed reading manifest {:?}", manifest_path))?;
        let manifest: ModelManifest = serde_json::from_str(&manifest_str)?;

        let enc_name = if precision == "int8" {
            &manifest.int8_encoder
        } else {
            &manifest.default_encoder
        };
        let enc_path = bundle_dir.join(enc_name);
        let step_path = bundle_dir.join(&manifest.state_step);
        let tok_path = bundle_dir.join(&manifest.tokenizer);

        if verify_sha256 {
            for (name, path) in [
                (enc_name.as_str(), &enc_path),
                (manifest.state_step.as_str(), &step_path),
                (manifest.tokenizer.as_str(), &tok_path),
            ] {
                if let Some(expected) = manifest.sha256.get(name) {
                    let got = sha256_path(path)?;
                    if &got != expected {
                        return Err(anyhow!("SHA-256 mismatch for {}: expected {} got {}", name, expected, got));
                    }
                }
            }
        }

        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("failed loading tokenizer {:?}: {}", tok_path, e))?;
        let _ = tokenizer.with_truncation(Some(tokenizers::TruncationParams {
            max_length: manifest.max_length,
            ..Default::default()
        }));
        let pad_id = tokenizer
            .token_to_id("[PAD]")
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .unwrap_or(0) as i64;

        let env = if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
            ort::init_from(p)
                .map_err(|e| anyhow!("ort init_from failed: {}", e))?
                .with_name("alderson")
                .build()
                .map_err(|e| anyhow!("ort env build failed: {}", e))?
        } else {
            ort::init()
                .with_name("alderson")
                .build()
                .map_err(|e| anyhow!("ort env build failed: {}", e))?
        };

        let n_w = num_workers.max(1);
        let mut workers = Vec::with_capacity(n_w);
        for _ in 0..n_w {
            let enc_sess = Session::builder(&env)
                .map_err(|e| anyhow!("{}", e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("{}", e))?
                .with_intra_threads(intra_threads.max(1))
                .map_err(|e| anyhow!("{}", e))?
                .with_inter_threads(1)
                .map_err(|e| anyhow!("{}", e))?
                .commit_from_file(&enc_path)
                .map_err(|e| anyhow!("failed loading encoder {:?}: {}", enc_path, e))?;
            let step_sess = Session::builder(&env)
                .map_err(|e| anyhow!("{}", e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("{}", e))?
                .with_intra_threads(1)
                .map_err(|e| anyhow!("{}", e))?
                .with_inter_threads(1)
                .map_err(|e| anyhow!("{}", e))?
                .commit_from_file(&step_path)
                .map_err(|e| anyhow!("failed loading state step {:?}: {}", step_path, e))?;
            workers.push(Mutex::new(OrtWorker { enc_sess, step_sess }));
        }

        let max_entities = 100_000;
        let max_targets = 100_000;
        let mut tenants_map = HashMap::new();
        tenants_map.insert(
            "default".to_string(),
            Arc::new(Mutex::new(TenantStore::new(max_entities, max_targets))),
        );

        Ok(Self {
            manifest,
            precision: precision.to_string(),
            _env: env,
            tokenizer,
            pad_id,
            detectors: CompiledDetectors::new(),
            workers,
            next_worker: std::sync::atomic::AtomicUsize::new(0),
            tenants: RwLock::new(tenants_map),
            max_entities,
            max_targets,
            total_events: std::sync::atomic::AtomicU64::new(0),
            auto_blocks: std::sync::atomic::AtomicU64::new(0),
            incident_pages: std::sync::atomic::AtomicU64::new(0),
            feedback_fp: std::sync::atomic::AtomicU64::new(0),
            feedback_tp: std::sync::atomic::AtomicU64::new(0),
            latencies_ms: Mutex::new(VecDeque::with_capacity(1024)),
            hooks: Mutex::new(None),
        })
    }

    fn get_or_create_tenant(&self, tenant_id: &str) -> Arc<Mutex<TenantStore>> {
        if let Some(t) = self.tenants.read().unwrap().get(tenant_id) {
            return Arc::clone(t);
        }
        let mut tmap = self.tenants.write().unwrap();
        let entry = tmap
            .entry(tenant_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(TenantStore::new(self.max_entities, self.max_targets))));
        Arc::clone(entry)
    }

    pub fn attach_hooks(&self, dispatcher: Arc<HookDispatcher>) {
        *self.hooks.lock().unwrap() = Some(dispatcher);
    }

    pub fn hooks_status_json(&self) -> serde_json::Value {
        let dispatcher = self.hooks.lock().unwrap().clone();
        match dispatcher {
            Some(d) => d.status_json(),
            None => HookDispatcher::empty().status_json(),
        }
    }

    pub fn emit_test_hook(&self, hook_name: Option<&str>, tenant_id: &str) -> serde_json::Value {
        let dispatcher = self.hooks.lock().unwrap().clone();
        match dispatcher {
            Some(d) => d.emit_test(hook_name, tenant_id),
            None => serde_json::json!({"status": "no_hooks_configured", "dispatched_hooks": 0}),
        }
    }

    fn pick_bucket(&self, max_tok_len: usize) -> usize {
        for &b in &self.manifest.fixed_buckets {
            if max_tok_len <= b {
                return b;
            }
        }
        self.manifest.max_length
    }

    pub fn encode_batch_raw(&self, texts: &[String]) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        let bsz = texts.len();
        let mut encs = Vec::with_capacity(bsz);
        let mut max_len = 1usize;
        for t in texts {
            let enc = self
                .tokenizer
                .encode(t.as_str(), true)
                .map_err(|e| anyhow!("tokenize error: {}", e))?;
            max_len = max_len.max(enc.len());
            encs.push(enc);
        }
        let bucket = self.pick_bucket(max_len);
        let mut ids = vec![self.pad_id; bsz * bucket];
        let mut mask = vec![0i64; bsz * bucket];
        for (i, e) in encs.iter().enumerate() {
            let e_ids = e.get_ids();
            let e_mask = e.get_attention_mask();
            let n = e_ids.len().min(bucket);
            let off = i * bucket;
            for j in 0..n {
                ids[off + j] = e_ids[j] as i64;
                mask[off + j] = e_mask[j] as i64;
            }
        }
        let ids_t = Tensor::from_array(([bsz, bucket], ids))?;
        let mask_t = Tensor::from_array(([bsz, bucket], mask))?;

        let w_idx = self.next_worker.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % self.workers.len();
        let mut worker = self.workers[w_idx].lock().unwrap();
        let outputs = worker.enc_sess.run(ort::inputs![
            "input_ids" => ids_t,
            "attention_mask" => mask_t,
        ])?;
        let (_, emb_slice) = outputs["event_emb"].try_extract_tensor::<f32>()?;
        let (_, zb_slice) = outputs["base_logit"].try_extract_tensor::<f32>()?;
        Ok((emb_slice.to_vec(), zb_slice.to_vec(), bucket))
    }

    pub fn step_state_raw(
        &self,
        bsz: usize,
        u_t: Vec<f32>,
        f_t: Vec<f32>,
        dt_t: Vec<f32>,
        state_prev: Vec<f32>,
        z_base_t: Vec<f32>,
    ) -> Result<StepStateOutputs> {
        let ctx_dim = self.manifest.ctx_dim;
        let d = self.manifest.embed_dim;
        let h = self.manifest.num_heads;
        let hs = self.manifest.head_state_dim;

        let u_ten = Tensor::from_array(([bsz, d], u_t))?;
        let f_ten = Tensor::from_array(([bsz, ctx_dim], f_t))?;
        let dt_ten = Tensor::from_array(([bsz], dt_t))?;
        let st_ten = Tensor::from_array(([bsz, h, hs], state_prev))?;
        let zb_ten = Tensor::from_array(([bsz], z_base_t))?;

        let w_idx = self.next_worker.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % self.workers.len();
        let mut worker = self.workers[w_idx].lock().unwrap();
        let outputs = worker.step_sess.run(ort::inputs![
            "u_t" => u_ten,
            "f_t" => f_ten,
            "dt_t" => dt_ten,
            "state_prev" => st_ten,
            "z_base_t" => zb_ten,
        ])?;
        let (_, ev_l) = outputs["event_logit"].try_extract_tensor::<f32>()?;
        let (_, ent_l) = outputs["entity_logit"].try_extract_tensor::<f32>()?;
        let (_, stg_l) = outputs["stage_logits"].try_extract_tensor::<f32>()?;
        let (_, st_next) = outputs["next_state"].try_extract_tensor::<f32>()?;
        Ok((ev_l.to_vec(), ent_l.to_vec(), stg_l.to_vec(), st_next.to_vec()))
    }

    pub fn score_event(&self, req: &ScoreEventRequest) -> Result<ScoreDecision> {
        let t0 = Instant::now();
        let now_ts = req.ts.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0)
        });
        let canon = self.detectors.canonicalize(&req.raw);
        let surface = self.detectors.detect_surface(&canon, &req.surface);
        let target_id = self
            .detectors
            .extract_target(&canon, &surface, req.target_id.as_deref());
        let (syntax_flags, syntax_hit, syntax_evidence) = self.detectors.check_syntax(&canon, &surface);

        let state_elems = self.manifest.num_heads * self.manifest.head_state_dim;
        let tenant_arc = self.get_or_create_tenant(&req.tenant_id);
        let (
            f_vec,
            dt_sec,
            actor_state_prev,
            target_state_prev,
            target_dt,
            prior_hi,
            prev_ent_s,
            prev_esc,
            is_al,
            thr_off,
            is_clean_auto,
            is_readonly_auto,
            chain_boost,
            pin_pre,
        ) = {
            let mut tenant = tenant_arc.lock().unwrap();
            let is_al = tenant.allowlist_entities.contains(&req.entity_id);
            let thr_off = *tenant.threshold_offsets.get(&surface).unwrap_or(&0.0);

            let cur_op = self.detectors.extract_op_key(&canon, &surface);
            let f18_global_op = if !cur_op.is_empty() {
                tenant.op_transitions.observe_op_x1(&cur_op)
            } else {
                0.0
            };

            let (slot, _restored_from_z) = tenant
                .actors
                .get_or_restore_with(req.entity_id.clone(), || EntitySlot::new(state_elems, now_ts));
            let dt = (now_ts - slot.last_ts).max(0.0) as f32;
            let prev_err = slot.last_was_err;
            let prev_esc = slot.last_esc;
            slot.last_ts = now_ts;

            let mut f = [0.0f32; CONTEXT_FEATURE_DIM];
            f[..8].copy_from_slice(&syntax_flags);

            let is_denied = self.detectors.denied_re.is_match(&canon)
                || matches!(req.http_status, Some(401) | Some(403));
            let is_4xx = matches!(req.http_status, Some(400..=499)) || is_denied;
            let is_5xx = matches!(req.http_status, Some(500..=599));
            let is_2xx = matches!(req.http_status, Some(200..=299))
                || (canon.contains("status=Success") && !is_denied);
            let is_priv = self.detectors.priv_re.is_match(&canon);
            let is_egress = self.detectors.egress_re.is_match(&canon);

            let cutoff_15m = now_ts - 900.0;
            let cutoff_1m = now_ts - 60.0;
            while let Some(front) = slot.win_events.front() {
                if front.0 < cutoff_15m {
                    slot.win_events.pop_front();
                } else {
                    break;
                }
            }
            let e_op_cnt = if !cur_op.is_empty() {
                slot.win_events.iter().filter(|x| x.1 == cur_op).count()
            } else {
                slot.win_events.len()
            };
            let prior_err_15m = slot.win_events.iter().filter(|x| x.3).count();
            let prior_err_ops: HashSet<&str> = slot
                .win_events
                .iter()
                .filter(|x| x.3 && !x.1.is_empty())
                .map(|x| x.1.as_str())
                .collect();
            let rec2priv = prior_err_15m >= 2 && prior_err_ops.len() >= 2 && is_priv && is_2xx;

            f[8] = if is_2xx { 1.0 } else { 0.0 };
            f[9] = if is_4xx { 1.0 } else { 0.0 };
            f[10] = if is_5xx { 1.0 } else { 0.0 };
            f[11] = if is_denied { 1.0 } else { 0.0 };
            f[12] = if is_priv { 1.0 } else { 0.0 };
            f[13] = if (prev_err || rec2priv) && is_2xx { 1.0 } else { 0.0 };
            slot.last_was_err = is_4xx || is_5xx || is_denied;

            let surf_idx = match surface.as_str() {
                "http_waf" => 14,
                "cloud_iam" => 15,
                "host_ebpf" => 16,
                "mcp_agent" => 17,
                _ => 15,
            };
            f[surf_idx] = 1.0;

            let age_days = ((now_ts - slot.first_ts).max(0.0) / 86400.0) as f32;
            f[18] = f18_global_op;
            f[19] = 1.0 / (1.0 + 0.5 * (e_op_cnt as f32));
            f[20] = ((1.0 + age_days).ln() / 5.5).min(1.0);

            let role_is_auto =
                self.detectors.auto_role_re.is_match(&req.entity_role) || req.route_expected_prose;
            // Revoke service/automation discount the instant any priv, egress, syntax, or error signal appears
            let is_clean_auto = role_is_auto
                && !(syntax_hit || is_priv || is_egress || is_denied || prior_err_15m > 0);
            let is_readonly_auto = is_clean_auto
                && is_2xx
                && self.detectors.readonly_meta_re.is_match(&canon);
            f[21] = if is_clean_auto { 1.0 } else { 0.0 };
            f[22] = req.asset_criticality.clamp(0.0, 1.0);

            f[23] = ((1.0 + dt).ln() / 8.0).min(1.0);
            f[24] = if dt > 0.0 && dt < 2.0 { 1.0 } else { 0.0 };
            f[25] = if (10.0..=60.0).contains(&dt) { 1.0 } else { 0.0 };
            f[26] = if dt > 300.0 { 1.0 } else { 0.0 };
            f[27] = if is_egress { 1.0 } else { 0.0 };

            if slot.win_events.len() == 64 {
                slot.win_events.pop_front();
            }
            slot.win_events
                .push_back((now_ts, cur_op.clone(), target_id.clone(), is_denied, is_priv));

            let cnt_15m = slot.win_events.len() as f32;
            let cnt_1m = slot.win_events.iter().filter(|x| x.0 >= cutoff_1m).count() as f32;
            let uniq_ops: HashSet<&str> = slot
                .win_events
                .iter()
                .filter(|x| !x.1.is_empty())
                .map(|x| x.1.as_str())
                .collect();
            let uniq_tgts: HashSet<&str> = slot
                .win_events
                .iter()
                .filter(|x| !x.2.starts_with("surface:"))
                .map(|x| x.2.as_str())
                .collect();
            let err_15m = slot.win_events.iter().filter(|x| x.3).count() as f32;
            let priv_15m = slot.win_events.iter().filter(|x| x.4).count() as f32;

            let burst = ((cnt_1m - slot.ewma_rate_1m) / (1.0 + slot.ewma_rate_1m)).max(0.0);
            slot.ewma_rate_1m = if slot.ewma_rate_1m > 0.0 {
                0.85 * slot.ewma_rate_1m + 0.15 * cnt_1m
            } else {
                cnt_1m
            };

            let uniq_ops_len = uniq_ops.len();
            let uniq_tgts_len = uniq_tgts.len();
            let prev_op_owned = slot.last_op.clone();
            if !cur_op.is_empty() {
                slot.last_op = cur_op.clone();
            }
            let prior_hi = slot.high_hits;
            let prev_ent_s = slot.last_ent_score;
            let mut a_st = slot.state_f32();

            let mut trans_rarity = 0.0f32;
            if !prev_op_owned.is_empty() && !cur_op.is_empty() && prev_op_owned != cur_op {
                trans_rarity = tenant.op_transitions.observe(&prev_op_owned, &cur_op);
            }

            f[28] = ((1.0 + cnt_1m).ln() / 4.5).min(1.0);
            f[29] = ((1.0 + cnt_15m).ln() / 5.5).min(1.0);
            f[30] = (burst / 5.0).min(1.0);
            f[31] = ((1.0 + uniq_ops_len as f32).ln() / 3.2).min(1.0);
            f[32] = ((1.0 + uniq_tgts_len as f32).ln() / 3.5).min(1.0);
            f[33] = err_15m / cnt_15m.max(1.0);
            f[34] = if rec2priv { 1.0 } else { 0.0 };
            f[35] = trans_rarity;
            f[36] = ((1.0 + priv_15m).ln() / 3.2).min(1.0);

            // Activate `f[28..37]` kill-chain behavioral features (previously dead code after slicing `f[..28]`)
            let mut chain_boost = 0.0f32;
            if !is_al && !is_clean_auto {
                if rec2priv {
                    chain_boost += 1.25;
                }
                if (is_priv || is_egress) && trans_rarity >= 0.70 && priv_15m >= 2.0 {
                    chain_boost += 0.65 * f[36] + 0.35 * trans_rarity;
                }
                if is_denied && err_15m >= 2.0 && uniq_ops_len >= 2 {
                    chain_boost += 0.45 * f[33];
                }
            }
            let pin_pre = syntax_hit || is_denied || is_priv || is_egress || prior_hi > 0;

            let (t_st, t_dt) = match tenant.targets.get_mut(&target_id) {
                Some(tslot) => {
                    let dt_t = (now_ts - tslot.last_ts).max(0.0) as f32;
                    tslot.last_ts = now_ts;
                    (tslot.state_fp16.iter().map(|x| x.to_f32()).collect(), dt_t)
                }
                None => (vec![0.0f32; state_elems], 0.0),
            };

            if target_id.starts_with("pod:") || target_id.starts_with("host:") || target_id.starts_with("res:") {
                let hs = self.manifest.head_state_dim;
                for h_i in 0..self.manifest.num_heads {
                    let base = h_i * hs;
                    for r_i in 208..hs {
                        if t_st[base + r_i] > a_st[base + r_i] {
                            a_st[base + r_i] = t_st[base + r_i];
                        }
                    }
                }
            }

            (
                f[..self.manifest.ctx_dim].to_vec(),
                dt,
                a_st,
                t_st,
                t_dt,
                prior_hi,
                prev_ent_s,
                prev_esc,
                is_al,
                thr_off,
                is_clean_auto,
                is_readonly_auto,
                chain_boost,
                pin_pre,
            )
        };

        let (u_vec, zb_vec, _bucket) = self.encode_batch_raw(std::slice::from_ref(&canon))?;
        let base_score = zb_vec[0];

        let mut u2 = Vec::with_capacity(u_vec.len() * 2);
        u2.extend_from_slice(&u_vec);
        u2.extend_from_slice(&u_vec);
        let mut f2 = Vec::with_capacity(f_vec.len() * 2);
        f2.extend_from_slice(&f_vec);
        f2.extend_from_slice(&f_vec);
        let dt2 = vec![dt_sec, target_dt];
        let mut st2 = Vec::with_capacity(state_elems * 2);
        st2.extend_from_slice(&actor_state_prev);
        st2.extend_from_slice(&target_state_prev);
        let zb2 = vec![base_score, base_score];

        let (ev_s, ent_s, stg_s, st_next) = self.step_state_raw(2, u2, f2, dt2, st2, zb2)?;
        let raw_event_score = ev_s[0];
        let actor_ent_score = ent_s[0];
        let target_ent_score = ent_s[1];

        let is_specific_asset =
            target_id.starts_with("pod:") || target_id.starts_with("host:") || target_id.starts_with("res:");
        let raw_eff_ent = if is_specific_asset && (syntax_hit || raw_event_score >= 0.0) {
            actor_ent_score.max(target_ent_score)
        } else {
            actor_ent_score
        };

        // Rate-normalized escalation (`runtime.py` lines 690-695) + behavioral kill-chain fusion
        let esc_t = (raw_eff_ent - raw_event_score).max(0.0);
        let dec_esc = if dt_sec > 0.0 {
            prev_esc * (-(std::f32::consts::LN_2 / 10.0) * dt_sec.min(600.0)).exp()
        } else {
            0.0
        };
        let delta_esc = (esc_t - dec_esc).max(0.0);
        let event_score = if is_readonly_auto {
            raw_event_score.min(-2.5)
        } else if is_clean_auto {
            raw_event_score.min(raw_eff_ent)
        } else {
            raw_event_score + 0.5 * chain_boost
        };
        let eff_ent_score = if is_readonly_auto {
            raw_eff_ent.min(-2.5)
        } else if is_clean_auto {
            (raw_event_score + delta_esc).min(raw_eff_ent)
        } else {
            raw_eff_ent + chain_boost
        };

        let mut active_stages: Vec<(String, f32)> = (0..NUM_STAGES)
            .filter_map(|i| {
                let p = 1.0 / (1.0 + (-stg_s[i].clamp(-20.0, 20.0)).exp());
                if p >= 0.45 {
                    Some((STAGE_NAMES[i].to_string(), (p * 1000.0).round() / 1000.0))
                } else {
                    None
                }
            })
            .collect();
        active_stages.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        active_stages.truncate(4);

        let ent_thr = self.manifest.default_threshold.max(0.0) + thr_off;
        let is_borderline = eff_ent_score >= ent_thr;
        let tier = if is_al {
            "allowlisted"
        } else if syntax_hit && (base_score >= self.manifest.inline_threshold || event_score >= ent_thr) {
            "auto_block"
        } else if !is_readonly_auto
            && (eff_ent_score >= ent_thr + 0.85 || (is_borderline && prior_hi >= 1))
        {
            "incident_page"
        } else if !is_readonly_auto && (is_borderline || event_score >= ent_thr - 1.0) {
            "verify"
        } else if !is_readonly_auto && event_score >= ent_thr - 2.0 {
            "watch"
        } else {
            "allow"
        }
        .to_string();

        let delta_s = eff_ent_score - prev_ent_s;
        let top_stage = active_stages
            .first()
            .map(|x| x.0.clone())
            .unwrap_or_else(|| "none".to_string());

        let top_evidence = {
            let mut tenant = tenant_arc.lock().unwrap();
            // Concurrent eviction between pre- and post-inference locks must not panic.
            let slot = tenant
                .actors
                .get_or_insert_with(req.entity_id.clone(), || EntitySlot::new(state_elems, now_ts));
            slot.set_state_f32(&req.entity_id, &st_next[..state_elems]);
            slot.last_ent_score = eff_ent_score;
            slot.last_esc = esc_t;
            if is_borderline {
                slot.high_hits += 1;
            }
            if syntax_hit || is_borderline || delta_s >= 0.5 {
                slot.evidence.push(EvidenceItem {
                    ts: now_ts,
                    surface: surface.clone(),
                    event_score,
                    entity_score: eff_ent_score,
                    delta_score: delta_s,
                    top_stage,
                    syntax_evidence: syntax_evidence.clone(),
                });
                slot.evidence.sort_by(|a, b| {
                    b.delta_score
                        .partial_cmp(&a.delta_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                slot.evidence.truncate(5);
            }
            let out_ev = if matches!(tier.as_str(), "auto_block" | "incident_page" | "verify") {
                slot.evidence.iter().take(3).cloned().collect()
            } else {
                Vec::new()
            };
            tenant
                .actors
                .set_pinned(&req.entity_id, pin_pre || is_borderline);
            let t_fp16: Vec<f16> = st_next[state_elems..state_elems * 2]
                .iter()
                .map(|&v| f16::from_f32(v))
                .collect();
            tenant.targets.insert(
                target_id.clone(),
                TargetSlot {
                    state_fp16: t_fp16,
                    last_ts: now_ts,
                },
            );
            tenant
                .targets
                .set_pinned(&target_id, pin_pre || is_borderline);
            out_ev
        };

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.total_events.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if tier == "auto_block" {
            self.auto_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if tier == "incident_page" {
            self.incident_pages.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        {
            let mut lats = self.latencies_ms.lock().unwrap();
            if lats.len() == 1024 {
                lats.pop_front();
            }
            lats.push_back(latency_ms);
        }

        let decision = ScoreDecision {
            tenant_id: req.tenant_id.clone(),
            entity_id: req.entity_id.clone(),
            target_id,
            ts: now_ts,
            dt_sec,
            surface,
            tier,
            event_score,
            entity_score: eff_ent_score,
            target_entity_score: target_ent_score,
            base_score,
            syntax_hit,
            syntax_evidence,
            active_stages,
            latency_ms,
            top_evidence,
        };
        let dispatcher = self.hooks.lock().unwrap().clone();
        if let Some(dispatcher) = dispatcher {
            dispatcher.emit(&decision);
        }
        Ok(decision)
    }

    pub fn record_feedback(
        &self,
        tenant_id: &str,
        surface: &str,
        is_false_positive: bool,
        entity_id: Option<&str>,
    ) -> serde_json::Value {
        let tenant_arc = self.get_or_create_tenant(tenant_id);
        let mut tenant = tenant_arc.lock().unwrap();
        let new_offset = if is_false_positive {
            self.feedback_fp.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cur = tenant.threshold_offsets.entry(surface.to_string()).or_insert(0.0);
            *cur = (*cur + 0.15).min(0.75);
            let v = *cur;
            if let Some(eid) = entity_id {
                tenant.allowlist_entities.insert(eid.to_string());
            }
            v
        } else {
            self.feedback_tp.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cur = tenant.threshold_offsets.entry(surface.to_string()).or_insert(0.0);
            *cur = (*cur - 0.05).max(0.0);
            *cur
        };
        serde_json::json!({
            "status": "recorded",
            "tenant_id": tenant_id,
            "surface": surface,
            "is_false_positive": is_false_positive,
            "threshold_offset": new_offset,
        })
    }

    pub fn health_json(&self) -> serde_json::Value {
        let (
            active_tenants,
            active_entities,
            active_targets,
            stale_entities,
            z_recoveries,
            sketch_bytes,
            last_seal_hex,
        ) = {
            let handles: Vec<Arc<Mutex<TenantStore>>> =
                self.tenants.read().unwrap().values().cloned().collect();
            let mut active_entities = 0usize;
            let mut active_targets = 0usize;
            let mut stale_entities = 0usize;
            let mut z_recoveries = 0u64;
            let mut sketch_bytes = 0usize;
            let mut last_seal = [0u8; 32];
            for h in &handles {
                let mut t = h.lock().unwrap();
                active_entities += t.actors.len();
                active_targets += t.targets.len();
                stale_entities += t.actors.stale_len() + t.targets.stale_len();
                z_recoveries += t.actors.z_recoveries + t.targets.z_recoveries;
                sketch_bytes += t.op_transitions.byte_len();
                last_seal = t.seal_epoch();
            }
            (
                handles.len(),
                active_entities,
                active_targets,
                stale_entities,
                z_recoveries,
                sketch_bytes,
                hex::encode(&last_seal[..8]),
            )
        };
        let ram_kb = ((active_entities + active_targets + stale_entities) * self.manifest.state_bytes_fp16
            + sketch_bytes) as f64
            / 1024.0;
        let lats: Vec<f64> = self.latencies_ms.lock().unwrap().iter().copied().collect();
        let (p50, p99) = percentiles(&lats);
        let dispatcher = self.hooks.lock().unwrap().clone();
        let (hooks_cfg, hooks_del, hooks_fail, hooks_drop, hooks_dedup) = dispatcher
            .map(|d| d.summary_counts())
            .unwrap_or((0, 0, 0, 0, 0));
        serde_json::json!({
            "status": "ok",
            "schema_version": self.manifest.schema_version,
            "version": self.manifest.version,
            "backend": format!("rust-ort-{}", self.precision),
            "ctx_dim": self.manifest.ctx_dim,
            "workers": self.workers.len(),
            "bytes_per_entity": self.manifest.state_bytes_fp16,
            "active_tenants": active_tenants,
            "active_entities": active_entities,
            "active_targets": active_targets,
            "stale_z_entities": stale_entities,
            "z_recoveries": z_recoveries,
            "epoch_seal_prefix": last_seal_hex,
            "entity_state_ram_kb": (ram_kb * 10.0).round() / 10.0,
            "total_events_scored": self.total_events.load(std::sync::atomic::Ordering::Relaxed),
            "auto_blocks": self.auto_blocks.load(std::sync::atomic::Ordering::Relaxed),
            "incident_pages": self.incident_pages.load(std::sync::atomic::Ordering::Relaxed),
            "p50_latency_ms": (p50 * 1000.0).round() / 1000.0,
            "p99_latency_ms": (p99 * 1000.0).round() / 1000.0,
            "hooks": {
                "configured": hooks_cfg,
                "delivered": hooks_del,
                "failed": hooks_fail,
                "dropped": hooks_drop,
                "deduped": hooks_dedup,
            }
        })
    }

    pub fn prometheus_metrics(&self) -> String {
        let h = self.health_json();
        let mut out = format!(
            "# HELP alderson_events_total Total events scored by Alderson sidecar\n\
             # TYPE alderson_events_total counter\n\
             alderson_events_total {}\n\
             # HELP alderson_active_entities Active entities in 2 KB FP16 state store\n\
             # TYPE alderson_active_entities gauge\n\
             alderson_active_entities {}\n\
             # HELP alderson_latency_p50_ms Median scoring latency in ms\n\
             # TYPE alderson_latency_p50_ms gauge\n\
             alderson_latency_p50_ms {}\n\
             # HELP alderson_latency_p99_ms p99 scoring latency in ms\n\
             # TYPE alderson_latency_p99_ms gauge\n\
             alderson_latency_p99_ms {}\n\
             alderson_decisions_total{{tier=\"auto_block\"}} {}\n\
             alderson_decisions_total{{tier=\"incident_page\"}} {}\n\
             alderson_feedback_total{{label=\"false_positive\"}} {}\n\
             alderson_feedback_total{{label=\"true_positive\"}} {}\n",
            h["total_events_scored"],
            h["active_entities"],
            h["p50_latency_ms"],
            h["p99_latency_ms"],
            h["auto_blocks"],
            h["incident_pages"],
            self.feedback_fp.load(std::sync::atomic::Ordering::Relaxed),
            self.feedback_tp.load(std::sync::atomic::Ordering::Relaxed),
        );
        let dispatcher = self.hooks.lock().unwrap().clone();
        if let Some(d) = dispatcher {
            out.push_str(&d.prometheus_lines());
        }
        out
    }

    pub fn run_native_benchmark(self: &Arc<Self>, iters: usize) -> Result<serde_json::Value> {
        let sample_l64 = vec![
            "method=GET path=/api/v1/catalog query=page=2&sort=price status=200".to_string(),
        ];
        let sample_sqli = vec![
            "method=GET path=/search query=q=1' UNION SELECT username,password FROM users-- status=200".to_string(),
        ];
        let sample_l128 = vec![
            "method=POST path=/api/v1/checkout/confirm query=locale=en-US&currency=USD&session=849102 body=item_id=8491&qty=2&coupon=WINTER2026&shipping=express&warehouse=eu-west-1&notes=leave_at_front_door_please status=200".to_string(),
        ];

        for _ in 0..20 {
            let _ = self.encode_batch_raw(&sample_l64)?;
        }
        let mut lat_enc_64 = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = self.encode_batch_raw(&sample_l64)?;
            lat_enc_64.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let (enc64_p50, enc64_p99) = percentiles(&lat_enc_64);

        let mut lat_enc_128 = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = self.encode_batch_raw(&sample_l128)?;
            lat_enc_128.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let (enc128_p50, enc128_p99) = percentiles(&lat_enc_128);

        let req_ben = ScoreEventRequest {
            raw: "GET /api/v1/catalog?page=2&sort=price HTTP/1.1".to_string(),
            entity_id: "bench-client-1".to_string(),
            tenant_id: "bench".to_string(),
            surface: "http_waf".to_string(),
            target_id: None,
            ts: Some(1_720_000_000.0),
            http_status: Some(200),
            entity_role: "human".to_string(),
            asset_criticality: 0.5,
            route_expected_prose: false,
            format: None,
        };
        for i in 0..20 {
            let mut r = req_ben.clone();
            r.ts = Some(1_720_000_000.0 + i as f64);
            let _ = self.score_event(&r)?;
        }
        let mut lat_e2e = Vec::with_capacity(iters);
        for i in 0..iters {
            let mut r = req_ben.clone();
            r.ts = Some(1_720_000_100.0 + i as f64 * 2.0);
            let t0 = Instant::now();
            let _ = self.score_event(&r)?;
            lat_e2e.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let (e2e_p50, e2e_p99) = percentiles(&lat_e2e);

        let batch32: Vec<String> = (0..32)
            .map(|i| if i % 4 == 0 { sample_sqli[0].clone() } else { sample_l64[0].clone() })
            .collect();
        for _ in 0..5 {
            let _ = self.encode_batch_raw(&batch32)?;
        }
        let n_batches = 40usize;
        let t_b0 = Instant::now();
        let total_done = if self.workers.len() > 1 {
            let mut handles = Vec::with_capacity(self.workers.len());
            let per_w = n_batches / self.workers.len();
            for _ in 0..self.workers.len() {
                let me = Arc::clone(self);
                let b = batch32.clone();
                handles.push(std::thread::spawn(move || -> Result<usize> {
                    for _ in 0..per_w {
                        let _ = me.encode_batch_raw(&b)?;
                    }
                    Ok(per_w * 32)
                }));
            }
            let mut sum = 0usize;
            for h in handles {
                sum += h.join().unwrap()?;
            }
            sum
        } else {
            for _ in 0..n_batches {
                let _ = self.encode_batch_raw(&batch32)?;
            }
            n_batches * 32
        };
        let ev_sec = total_done as f64 / t_b0.elapsed().as_secs_f64();
        let (_, zb_ben, _) = self.encode_batch_raw(&sample_l64)?;
        let (_, zb_atk, _) = self.encode_batch_raw(&sample_sqli)?;
        Ok(serde_json::json!({
            "precision": self.precision,
            "workers": self.workers.len(),
            "enc_b1_l64_p50_ms": round3(enc64_p50),
            "enc_b1_l64_p99_ms": round3(enc64_p99),
            "enc_b1_l128_p50_ms": round3(enc128_p50),
            "enc_b1_l128_p99_ms": round3(enc128_p99),
            "e2e_b1_l64_p50_ms": round3(e2e_p50),
            "e2e_b1_l64_p99_ms": round3(e2e_p99),
            "b32_throughput_ev_per_sec": ev_sec.round(),
            "sample_benign_score": zb_ben[0],
            "sample_attack_score": zb_atk[0],
        }))
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn percentiles(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = s[s.len() / 2];
    let p99 = s[((s.len() as f64 * 0.99) as usize).min(s.len() - 1)];
    (p50, p99)
}

pub fn resolve_default_ort_dylib() -> Option<PathBuf> {
    if std::env::var_os("ORT_DYLIB_PATH").is_some() {
        return None;
    }
    let candidates = [
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib/libonnxruntime.so",
        "/opt/homebrew/lib/libonnxruntime.dylib",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_lru_cap1_and_eviction() {
        let mut lru = BoundedLru::new(1);
        lru.insert("a".to_string(), 1u32);
        lru.insert("b".to_string(), 2u32);
        assert_eq!(lru.len(), 1);
        assert_eq!(lru.index.len(), 1);
        assert!(lru.get_mut("a").is_none());
        assert_eq!(lru.get_mut("b").copied(), Some(2));
    }

    #[test]
    fn bounded_lru_promotes_on_get() {
        let mut lru = BoundedLru::new(2);
        lru.insert("hot".to_string(), 1u32);
        lru.insert("cold".to_string(), 2u32);
        assert_eq!(lru.get_mut("hot").copied(), Some(1));
        lru.insert("new".to_string(), 3u32);
        assert_eq!(lru.len(), 2);
        assert_eq!(lru.index.len(), 2);
        assert!(lru.get_mut("cold").is_none());
        assert_eq!(lru.get_mut("hot").copied(), Some(1));
        assert_eq!(lru.get_mut("new").copied(), Some(3));
    }

    #[test]
    fn rarity_sketch_fixed_memory_and_decay() {
        let mut sk = RaritySketch::new(RARITY_SKETCH_WIDTH);
        let before = sk.byte_len();
        let r0 = sk.observe("iam:ListUsers", "sts:AssumeRole");
        let r1 = sk.observe("iam:ListUsers", "sts:AssumeRole");
        for i in 0..5_000 {
            let _ = sk.observe(&format!("op_{}", i), &format!("next_{}", i));
        }
        assert_eq!(sk.byte_len(), before);
        assert!(r0 > r1);
    }

    #[test]
    fn tenant_store_bounds_actors_and_targets() {
        let mut ts = TenantStore::new(4, 3);
        for i in 0..20 {
            ts.actors
                .get_or_insert_with(format!("a{}", i), || EntitySlot::new(16, i as f64));
            ts.targets.insert(
                format!("t{}", i),
                TargetSlot {
                    state_fp16: vec![f16::ZERO; 16],
                    last_ts: i as f64,
                },
            );
            let _ = ts.op_transitions.observe(&format!("x{}", i), &format!("y{}", i));
        }
        assert_eq!(ts.actors.len(), 4);
        assert_eq!(ts.actors.index.len(), 4);
        assert_eq!(ts.actors.stale_len(), 4);
        assert_eq!(ts.targets.len(), 3);
        assert_eq!(ts.targets.index.len(), 3);
        assert_eq!(ts.targets.stale_len(), 3);
        assert_eq!(ts.op_transitions.byte_len(), RARITY_SKETCH_DEPTH * RARITY_SKETCH_WIDTH * 4);
    }

    #[test]
    fn z_axis_risk_pinned_stale_ring_survives_scan_flood() {
        let mut lru = BoundedLru::new(2);
        lru.insert("attacker".to_string(), 99u32);
        lru.set_pinned("attacker", true);
        lru.insert("benign_0".to_string(), 1u32);

        // 200-entity unpinned noise flood
        for i in 0..200 {
            lru.insert(format!("flood_{}", i), 2u32);
        }
        assert_eq!(lru.len(), 2);
        assert_eq!(lru.stale_len(), 2);

        // Risk-pinned `attacker` must be restored from `z` stale archive on return
        let (val, restored_z) = lru.get_or_restore_with("attacker".to_string(), || 0u32);
        assert!(restored_z);
        assert_eq!(*val, 99);
        assert_eq!(lru.z_recoveries, 1);
    }

    #[test]
    fn x_axis_rarity_sketch_backoff_and_op_x1() {
        let mut sk = RaritySketch::new(1024);
        let f18_0 = sk.observe_op_x1("s3:GetObject");
        for _ in 0..50 {
            let _ = sk.observe_op_x1("s3:GetObject");
            let _ = sk.observe("s3:ListBuckets", "s3:GetObject");
        }
        let f18_1 = sk.observe_op_x1("s3:GetObject");
        let r_same_svc = sk.observe("s3:ListBuckets", "s3:HeadObject");
        let r_cross_svc = sk.observe("iam:ListUsers", "sts:AssumeRole");
        assert!(f18_1 > f18_0);
        assert!(r_cross_svc > r_same_svc);
    }

    #[test]
    fn epoch_merkle_seal_detects_single_bit_tamper() {
        let mut ts1 = TenantStore::new(4, 4);
        {
            let s = ts1.actors.get_or_insert_with("e0".to_string(), || EntitySlot::new(8, 1.0));
            s.set_state_f32("e0", &[1.0; 8]);
        }
        {
            let s = ts1.actors.get_or_insert_with("e1".to_string(), || EntitySlot::new(8, 2.0));
            s.set_state_f32("e1", &[2.0; 8]);
        }
        let seal1 = ts1.seal_epoch();

        let mut ts2 = TenantStore::new(4, 4);
        {
            let s = ts2.actors.get_or_insert_with("e0".to_string(), || EntitySlot::new(8, 1.0));
            s.set_state_f32("e0", &[1.0; 8]);
        }
        {
            let s = ts2.actors.get_or_insert_with("e1".to_string(), || EntitySlot::new(8, 2.0));
            let mut bad = [2.0f32; 8];
            bad[3] = 2.001;
            s.set_state_f32("e1", &bad);
        }
        let seal2 = ts2.seal_epoch();
        assert_ne!(seal1, seal2);
    }
}
