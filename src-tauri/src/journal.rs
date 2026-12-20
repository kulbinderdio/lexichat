//! A record of every run, good enough to run it again (harness item 20).
//!
//! The debug panel shows a run live and keeps nothing. Each chat reply or job run now also
//! appends one JSON line per event to its own file, `<data folder>/journals/<chat or job>/`.
//! [`replay`] feeds a recorded run's model replies and tool results back through the real agent
//! loop, without a model server or tools, and reports where today's code decides differently.
//!
//! Journals hold private chat text, so they stay in the data folder, are removed with their chat
//! or job, and are kept for [`KEEP_DAYS`] days and [`KEEP_BYTES`] in total. Secrets are taken out
//! before a line is written ([`scrub`]). On by default, with a switch in Settings (Dio's choice).

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{LazyLock, Mutex};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ollama::{AgentSetup, CacheEffect, ChatOptions, RunOutcome, StreamCut, ToolFunction, ToolGroup,
    ToolSchema, WireMessage, WireToolCall};
use crate::run::{RunContext, RunMode};

const KEEP_DAYS: u64 = 14;
const KEEP_BYTES: u64 = 200 * 1024 * 1024;
/// The longest text kept whole, and how much is kept once a run's file has passed `RUN_BYTES`.
const TEXT_MAX: usize = 512 * 1024;
const TEXT_MAX_LATE: usize = 2000;
const RUN_BYTES: usize = 20 * 1024 * 1024;

// ── What is recorded ────────────────────────────────────────────────────────────────────────────

/// Who answered a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum By {
    /// The tool ran. Replay plays this result back; the others it works out again.
    Tool,
    /// A per-call guard refused it.
    Guard,
    /// `find_tools` or `use_skill`.
    Meta,
    /// The same read was made earlier in the run.
    Cache,
    /// Its arguments were not JSON.
    BadArguments,
}

/// A tool as the model was offered it, without its parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolNote { pub name: String, pub description: String }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupNote { pub label: String, pub description: String, pub tools: Vec<ToolNote> }

/// Everything the loop was started with, short of keys and addresses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Start {
    pub version: String,
    /// What the job was allowed in advance; absent for a chat.
    pub job: Option<crate::policy::JobGrants>,
    pub model: String,
    pub provider: crate::ollama::ProviderKind,
    pub options: Option<ChatOptions>,
    pub system_prompt: String,
    /// The conversation so far, ending with the request. Images are left out.
    pub messages: Vec<WireMessage>,
    pub always_tools: Vec<ToolNote>,
    pub tool_groups: Vec<GroupNote>,
    pub skills: Vec<ToolNote>,
    /// Service tools whose results the loop may reuse (true) or that make it forget them (false).
    pub reads: BTreeMap<String, bool>,
    pub tool_cap: usize,
    pub tool_result_limit: usize,
    pub verify_before_done: bool,
    pub max_steps: usize,
    pub web_tool_cap: usize,
    pub discover_tools: bool,
    /// The model's own limits; absent in journals written before they existed.
    #[serde(default)]
    pub limits: crate::ollama::ModelLimits,
    /// The summary the chat already had (harness item 26).
    #[serde(default)]
    pub summary: Option<crate::compaction::Summary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    Start(Box<Start>),
    Step { step: usize, elapsed_secs: u64 },
    /// The tools a model chose for this step, when a job has too many to send.
    Selected { tools: Vec<String> },
    /// What the model was sent, in summary: `messages` counts them all, `trimmed` those shortened.
    Request { final_answer: bool, tools: Vec<String>, messages: usize, tokens: usize, trimmed: usize },
    Reply { text: String, calls: Vec<WireToolCall>, cut: Option<StreamCut>, error: Option<String>,
            tokens_in: u64, tokens_out: u64 },
    /// `from_code`: a script made the call, not the model.
    Call { name: String, args: Value, from_code: bool },
    Policy { name: String, allowed: bool, decision: String },
    Result { name: String, by: By, failed: bool, text: String, artifact: bool, images: usize, from_code: bool },
    /// Stop was pressed while the call ran.
    Stopped { name: String },
    End { outcome: RunOutcome },
}

impl Event {
    /// What the loop decided, for comparing a replay with the original: no timings, token counts
    /// or wording.
    fn decision(&self) -> String {
        match self {
            Event::Start(_) => "start".into(),
            Event::Step { step, .. } => format!("step {step}"),
            Event::Selected { tools } => format!("selected {tools:?}"),
            Event::Request { final_answer, tools, messages, .. } =>
                format!("request (final answer: {final_answer}) with {messages} messages and tools {tools:?}"),
            Event::Reply { calls, cut, error, .. } => format!("reply with calls {:?}, cut {cut:?}, error {}",
                calls.iter().map(|c| &c.function.name).collect::<Vec<_>>(), error.is_some()),
            Event::Call { name, args, from_code } => format!("call {name} {args} (from code: {from_code})"),
            Event::Policy { name, allowed, .. } => format!("policy for {name}: allowed {allowed}"),
            Event::Result { name, by, failed, .. } => format!("result of {name} by {by:?}, failed {failed}"),
            Event::Stopped { name } => format!("{name} stopped"),
            Event::End { outcome } => format!("end {outcome:?}"),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Line { at: String, #[serde(flatten)] event: Event }

// ── The journal of one run ──────────────────────────────────────────────────────────────────────

#[derive(Default)]
enum Mode {
    /// Not kept: switched off, or a run nobody asked to record.
    #[default]
    Off,
    Record { path: PathBuf, file: Option<std::fs::File>, written: usize, secrets: Vec<String> },
    /// Recorded events are played back from `next`; what the loop does now goes to `log`.
    Replay { recorded: Vec<Event>, next: usize, log: Vec<Event> },
}

/// Held by a `RunContext`. The loop reports what it does, and asks for anything that would come
/// from outside: `None` means "do it for real", which is every answer unless this is a replay.
#[derive(Default)]
pub struct Journal(Mutex<Mode>);

impl Journal {
    /// Record this run under `owner` (a chat's id, or `job-<id>`), unless journals are off.
    pub fn record_to(&self, owner: &str) {
        if !enabled() { return; }
        prune(std::time::SystemTime::now());
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let name = format!("{}-{}.jsonl", chrono::Local::now().format("%Y%m%d-%H%M%S%.3f"), SEQ.fetch_add(1, SeqCst));
        *self.0.lock().unwrap() = Mode::Record {
            path: owner_dir(owner).join(name), file: None, written: 0, secrets: vec![] };
    }

    pub fn is_on(&self) -> bool { !matches!(*self.0.lock().unwrap(), Mode::Off) }

    pub fn note(&self, event: Event) {
        let mut mode = self.0.lock().unwrap();
        match &mut *mode {
            Mode::Off => {}
            Mode::Replay { log, .. } => log.push(event),
            Mode::Record { path, file, written, secrets } => {
                let max = if *written > RUN_BYTES { TEXT_MAX_LATE } else { TEXT_MAX };
                if let Err(e) = append(path, file, &event, secrets, max).map(|n| *written += n) {
                    // A journal must never break a run: stop recording this one.
                    eprintln!("[journal] {}: {e}", path.display());
                    *mode = Mode::Off;
                }
            }
        }
    }

    /// The run begins. `secrets` are values that must never be written, beyond the keychain's.
    pub fn start(&self, start: Start, secrets: Vec<String>) {
        if let Mode::Record { secrets: s, .. } = &mut *self.0.lock().unwrap() { *s = secrets; }
        self.note(Event::Start(Box::new(start)));
    }

    /// A step begins. Returns the run's age in seconds, which its time limit is checked against.
    pub fn step(&self, step: usize, elapsed_secs: u64) -> u64 {
        let elapsed_secs = match self.take(|e| match e {
            Event::Step { elapsed_secs, .. } => Some(*elapsed_secs), _ => None }, |_| false) {
            Some(recorded) => recorded.unwrap_or(elapsed_secs),
            None => elapsed_secs,
        };
        self.note(Event::Step { step, elapsed_secs });
        elapsed_secs
    }

    /// Replay only: press Stop where the user did between two actions.
    pub fn stop_point(&self, cancel: &AtomicBool) {
        if let Mode::Replay { recorded, next, .. } = &*self.0.lock().unwrap() {
            if matches!(recorded.get(*next), Some(Event::End { outcome: RunOutcome::Cancelled })) {
                cancel.store(true, SeqCst);
            }
        }
    }

    /// Replay only: how the loop's read cache treats a service's tool.
    pub fn cache_effect(&self, name: &str) -> Option<CacheEffect> {
        let Mode::Replay { recorded, .. } = &*self.0.lock().unwrap() else { return None };
        let Some(Event::Start(s)) = recorded.first() else { return None };
        Some(match s.reads.get(name) {
            Some(true) => CacheEffect::Read, Some(false) => CacheEffect::Write, None => CacheEffect::None })
    }

    pub fn selected(&self) -> Option<Vec<String>> {
        self.take(|e| match e { Event::Selected { tools } => Some(tools.clone()), _ => None },
                  |e| matches!(e, Event::Reply { .. })).map(Option::unwrap_or_default)
    }

    /// The model's next reply.
    pub fn reply(&self, cancel: &AtomicBool) -> Option<anyhow::Result<(String, Vec<WireToolCall>, Option<StreamCut>)>> {
        let found = self.take(|e| match e {
            Event::Reply { text, calls, cut, error, .. } => Some((text.clone(), calls.clone(), *cut, error.clone())),
            _ => None,
        }, |_| false)?;
        Some(match found {
            None => Err(anyhow::anyhow!("The journal holds no further model reply.")),
            Some((_, _, _, Some(error))) => Err(anyhow::anyhow!(error)),
            Some((text, calls, cut, None)) => {
                if cut == Some(StreamCut::Cancelled) { cancel.store(true, SeqCst); }
                Ok((text, calls, cut))
            }
        })
    }

    /// What tool `name` returned, with stand-ins for anything it left to show. The approvals and
    /// script calls that happened inside it are logged again as they were.
    pub fn tool_result(&self, name: &str, run: &RunContext) -> Option<String> {
        let mut mode = self.0.lock().unwrap();
        let Mode::Replay { recorded, next, log } = &mut *mode else { return None };
        let mut inside = Vec::new();
        for (i, e) in recorded.iter().enumerate().skip(*next) {
            match e {
                Event::Result { name: n, by: By::Tool, from_code: false, text, artifact, images, .. } if n == name => {
                    let mut out = run.outputs.lock().unwrap();
                    if *artifact {
                        out.artifact = Some(crate::ollama::ArtifactPayload { title: "Replayed".into(), html: String::new() });
                    }
                    out.images = vec![String::new(); *images];
                    log.append(&mut inside);
                    *next = i + 1;
                    return Some(text.clone());
                }
                Event::Stopped { name: n } if n == name => {
                    log.append(&mut inside);
                    *next = i + 1;
                    run.cancel.store(true, SeqCst);
                    return Some(String::new());
                }
                Event::Policy { .. } | Event::Call { from_code: true, .. } | Event::Result { from_code: true, .. } =>
                    inside.push(e.clone()),
                // The model's own calls and the answers the loop works out again.
                Event::Call { .. } | Event::Result { .. } => {}
                _ => break,
            }
        }
        Some(format!("Error (not recorded): the journal holds no result for {name} here."))
    }

    /// Replay: the next event `pick` accepts, moving past it, or `Some(None)` if there is none
    /// before `stop`. `None` when this is not a replay.
    fn take<T>(&self, pick: impl Fn(&Event) -> Option<T>, stop: impl Fn(&Event) -> bool) -> Option<Option<T>> {
        let Mode::Replay { recorded, next, .. } = &mut *self.0.lock().unwrap() else { return None };
        for (i, e) in recorded.iter().enumerate().skip(*next) {
            if let Some(found) = pick(e) { *next = i + 1; return Some(Some(found)); }
            if stop(e) { break; }
        }
        Some(None)
    }
}

/// One whole line in one write, so a crash can only ever cut the last line short.
fn append(path: &Path, file: &mut Option<std::fs::File>, event: &Event, secrets: &[String], max: usize) -> anyhow::Result<usize> {
    if file.is_none() {
        std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))?;
        let mut o = std::fs::OpenOptions::new();
        o.create(true).append(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        *file = Some(o.open(path)?);
    }
    let mut v = serde_json::to_value(Line {
        at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true), event: event.clone() })?;
    let mut known = crate::secrets::known_values();
    known.extend(secrets.iter().cloned());
    scrub(&mut v, &known, max);
    let line = format!("{v}\n");
    let f = file.as_mut().expect("opened above");
    f.write_all(line.as_bytes())?;
    f.flush()?;
    Ok(line.len())
}

/// A journal's events, up to the last complete line: a crash can leave half of one at the end.
pub fn read(path: &Path) -> std::io::Result<Vec<Event>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes.split(|b| *b == b'\n')
        .map_while(|l| serde_json::from_slice::<Line>(l).ok()).map(|l| l.event).collect())
}

// ── Taking secrets out ──────────────────────────────────────────────────────────────────────────

const REMOVED: &str = "[removed]";

/// Values shorter than this are left alone: removing every "true" or "1234" would ruin the
/// record without protecting anything.
const MIN_SECRET: usize = 6;

/// Remove secrets from every string in `v`: the `known` values, fields named like a secret, and
/// text shaped like a key. Inline images are dropped and long text is cut to `max` characters.
fn scrub(v: &mut Value, known: &[String], max: usize) {
    const FIELDS: &[&str] = &["password", "passwd", "authorization", "secret", "token", "apikey", "api-key",
        "x-api-key", "private_key", "id_token", "auth_token"];
    match v {
        Value::String(s) => *s = scrub_text(s, known, max),
        Value::Array(a) => a.iter_mut().for_each(|x| scrub(x, known, max)),
        Value::Object(m) => for (k, x) in m.iter_mut() {
            let key = k.to_lowercase();
            let named = crate::secrets::SECRET_FIELDS.iter().chain(FIELDS).any(|f| f.eq_ignore_ascii_case(&key));
            match x {
                Value::String(s) if named && !s.is_empty() => *s = REMOVED.into(),
                _ => scrub(x, known, max),
            }
        },
        _ => {}
    }
}

fn scrub_text(s: &str, known: &[String], max: usize) -> String {
    static SHAPES: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| [
        (r"data:[\w/+.;=-]{1,80};base64,[A-Za-z0-9+/=]{200,}", "[image data left out]"),
        (r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\z)", REMOVED),
        (r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{12,}", "${1}[removed]"),
        (r"\b(Basic\s+)[A-Za-z0-9+/]{16,}={0,2}", "${1}[removed]"),
        // A name and password inside an address.
        (r"(://)[^/\s:@]+:[^/\s@]+@", "${1}[removed]@"),
        // Telegram bot tokens, which sit in the address itself.
        (r"\d{8,10}:[A-Za-z0-9_-]{30,}", REMOVED),
        (r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+)?", REMOVED),
        (r"\b(?:(?:sk|pk|rk)[-_.][A-Za-z0-9_.-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|glpat-[\w-]{16,}|xox[abeprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|hf_[A-Za-z0-9]{20,}|ya29\.[\w-]{20,})", REMOVED),
        (r#"(?i)\b((?:api[_-]?key|(?:access|refresh|auth|id|bearer|session)[_-]?token|client[_-]?secret|password|passwd)\\?["']?\s*[:=]\s*\\?["']?)[^\s"'&,;<>\\]{6,}"#, "${1}[removed]"),
        // Short names only where they are clearly a parameter of an address.
        (r#"(?i)([?&](?:key|token|secret|sig|signature|auth|apikey)=)[^\s"'&<>\\]{6,}"#, "${1}[removed]"),
    ].into_iter().map(|(re, to)| (Regex::new(re).expect("a valid pattern"), to)).collect());

    let mut out = s.to_string();
    for k in known.iter().filter(|k| k.chars().count() >= MIN_SECRET) {
        if out.contains(k.as_str()) { out = out.replace(k.as_str(), REMOVED); }
        let encoded: String = url::form_urlencoded::byte_serialize(k.as_bytes()).collect();
        for e in [encoded.replace('+', "%20"), encoded] {
            if out.contains(&e) { out = out.replace(&e, REMOVED); }
        }
    }
    for (re, to) in SHAPES.iter() {
        if let std::borrow::Cow::Owned(o) = re.replace_all(&out, *to) { out = o; }
    }
    // Cut last: cutting first could leave half a key that no longer looks like one.
    let total = out.chars().count();
    if total > max {
        out = format!("{}…[cut: {total} characters]", out.chars().take(max).collect::<String>());
    }
    out
}

/// The secret values in a connector's settings, for `Journal::start`.
fn secrets_in<T: Serialize>(config: &T) -> Vec<String> {
    let mut v = serde_json::to_value(config).unwrap_or_default();
    crate::secrets::externalize(&mut v, "").into_values().collect()
}

// ── Where journals live, and for how long ───────────────────────────────────────────────────────

fn root() -> PathBuf { crate::dirs_path().join("journals") }

/// Present = switched off. A file of its own, read in Rust, because jobs run before the window
/// has loaded its settings.
fn off_marker() -> PathBuf { crate::dirs_path().join("journals-off") }

pub fn enabled() -> bool { !off_marker().exists() }

pub fn set_enabled(on: bool) -> std::io::Result<()> {
    if !on { return std::fs::write(off_marker(), ""); }
    match std::fs::remove_file(off_marker()) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

fn owner_dir(owner: &str) -> PathBuf {
    let safe: String = owner.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    root().join(if safe.is_empty() { "_".into() } else { safe })
}

pub fn job_owner(job_id: &str) -> String { format!("job-{job_id}") }

/// Delete a chat's or job's journals (they go with it).
pub fn delete_for(owner: &str) { let _ = std::fs::remove_dir_all(owner_dir(owner)); }

/// Delete every job's journals.
pub fn delete_for_jobs() {
    for e in std::fs::read_dir(root()).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().starts_with("job-") { let _ = std::fs::remove_dir_all(e.path()); }
    }
}

pub fn delete_all() -> std::io::Result<()> {
    match std::fs::remove_dir_all(root()) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Every journal: when it was last written, its size and its path.
fn files() -> Vec<(std::time::SystemTime, u64, PathBuf)> {
    std::fs::read_dir(root()).into_iter().flatten().flatten()
        .flat_map(|d| std::fs::read_dir(d.path()).into_iter().flatten().flatten())
        .filter_map(|f| { let m = f.metadata().ok()?; Some((m.modified().ok()?, m.len(), f.path())) })
        .collect()
}

/// Delete journals past their age, then the oldest until the rest fit.
pub fn prune(now: std::time::SystemTime) { prune_to(now, KEEP_BYTES) }

fn prune_to(now: std::time::SystemTime, keep_bytes: u64) {
    let mut all = files();
    all.sort();
    let mut total: u64 = all.iter().map(|f| f.1).sum();
    let max_age = std::time::Duration::from_secs(KEEP_DAYS * 24 * 3600);
    for (written, size, path) in all {
        if total > keep_bytes || now.duration_since(written).is_ok_and(|age| age > max_age) {
            if std::fs::remove_file(&path).is_ok() { total -= size; }
            // Only succeeds once the folder is empty.
            if let Some(dir) = path.parent() { let _ = std::fs::remove_dir(dir); }
        }
    }
}

#[derive(Serialize)]
pub struct Status { pub enabled: bool, pub runs: usize, pub bytes: u64, pub keep_days: u64 }

pub fn status() -> Status {
    let all = files();
    Status { enabled: enabled(), runs: all.len(), bytes: all.iter().map(|f| f.1).sum(), keep_days: KEEP_DAYS }
}

// ── Starting a record, and running it again ─────────────────────────────────────────────────────

fn notes<'a>(tools: impl IntoIterator<Item = &'a ToolSchema>) -> Vec<ToolNote> {
    tools.into_iter().map(|t| ToolNote { name: t.function.name.clone(), description: t.function.description.clone() }).collect()
}

/// Record how a run was set up.
pub async fn record_start(setup: &AgentSetup<'_>, run: &RunContext, mode: &RunMode) {
    if !run.journal.is_on() { return; }
    let mut secrets: Vec<String> = setup.backend.api_key.iter().cloned().collect();
    secrets.extend(setup.openapi_specs.iter().flat_map(|s| secrets_in(&s.auth)));
    secrets.extend(setup.sparql_endpoints.iter().flat_map(secrets_in));
    secrets.extend(setup.mcp_connections.lock().await.values().flat_map(|c| secrets_in(&c.config)));
    let mut messages = run.lock().unwrap().clone();
    for m in &mut messages { m.images = None; }
    let service_tools = setup.openapi_specs.iter().flat_map(|s| s.tools.iter().map(|t| t.name.clone()))
        .chain(setup.sparql_endpoints.iter().flat_map(|e| e.tools.iter().map(|t| t.name.clone())));
    run.journal.start(Start {
        version: env!("CARGO_PKG_VERSION").into(),
        job: match mode { RunMode::Chat => None, RunMode::Job(g) => Some(g.clone()) },
        model: setup.model.into(),
        provider: setup.backend.kind,
        options: setup.options.clone(),
        system_prompt: setup.system_prompt.into(),
        messages,
        always_tools: notes(setup.always_tools),
        tool_groups: setup.tool_groups.iter().map(|g| GroupNote {
            label: g.label.clone(), description: g.description.clone(), tools: notes(&g.tools) }).collect(),
        skills: setup.skills.iter().map(|s| ToolNote { name: s.name.clone(), description: s.description.clone() }).collect(),
        reads: service_tools.filter_map(|n| {
            let effect = crate::ollama::cache_effect(&n, &setup.openapi_specs, &setup.sparql_endpoints);
            match effect { CacheEffect::Read => Some((n, true)), CacheEffect::Write => Some((n, false)), CacheEffect::None => None }
        }).collect(),
        tool_cap: setup.tool_cap,
        tool_result_limit: setup.tool_result_limit,
        verify_before_done: setup.verify_before_done,
        max_steps: setup.max_steps,
        web_tool_cap: setup.web_tool_cap,
        discover_tools: setup.discover_tools,
        limits: setup.limits.clone(),
        summary: run.conversation.summary.lock().unwrap().clone(),
    }, secrets);
}

/// What happened when a journal was run again.
#[derive(Debug)]
pub struct Replayed {
    /// The first place the two differ: what was recorded, and what happens now.
    pub difference: Option<(String, String)>,
    pub decisions: Vec<String>,
}

/// Run a journal again through today's loop. Model replies, tool results, approvals and the
/// clock come from the journal, so nothing is contacted and no tool runs. Guards, limits, nudges
/// and tool selection are worked out afresh, and compared with what was recorded.
///
/// A development tool: it uses the loop's temporary working folders, so don't run it beside a
/// live chat in the same app.
pub async fn replay<R: tauri::Runtime>(recorded: Vec<Event>, app: &tauri::AppHandle<R>) -> anyhow::Result<Replayed> {
    let Some(Event::Start(s)) = recorded.first().cloned() else { anyhow::bail!("The journal has no start.") };
    let tools = |notes: &[ToolNote]| -> Vec<ToolSchema> {
        notes.iter().map(|t| ToolSchema { r#type: "function".into(), function: ToolFunction {
            name: t.name.clone(), description: t.description.clone(), parameters: serde_json::json!({}) } }).collect()
    };
    let always = tools(&s.always_tools);
    let groups: Vec<ToolGroup> = s.tool_groups.iter().map(|g| ToolGroup {
        label: g.label.clone(), description: g.description.clone(), tools: tools(&g.tools) }).collect();
    let skills = s.skills.iter().map(|k| crate::skills::RegisteredSkill {
        id: k.name.clone(), name: k.name.clone(), description: k.description.clone(), requires: vec![],
        category: String::new(), body: String::new(), builtin: false, resources: vec![] }).collect();
    let run = RunContext::with_messages(s.messages.clone());
    *run.conversation.summary.lock().unwrap() = s.summary.clone();
    let wanted: Vec<String> = recorded.iter().map(Event::decision).collect();
    *run.journal.0.lock().unwrap() = Mode::Replay { recorded, next: 0, log: vec![] };
    // Never called: the journal answers for it. Port 9 refuses connections if that ever breaks.
    let mut backend = crate::ollama::Backend::ollama("http://127.0.0.1:9");
    backend.kind = s.provider;
    let mcp = tokio::sync::Mutex::new(HashMap::new());
    let _ = crate::ollama::agent_loop(AgentSetup {
        always_tools: &always, tool_groups: &groups, tool_cap: s.tool_cap, options: s.options.clone(),
        tool_result_limit: s.tool_result_limit, verify_before_done: s.verify_before_done,
        max_steps: s.max_steps, web_tool_cap: s.web_tool_cap, discover_tools: s.discover_tools, skills, limits: s.limits.clone(),
        ..AgentSetup::basic(&backend, &s.model, &s.system_prompt, &mcp)
    }, &run, s.job.map_or(RunMode::Chat, RunMode::Job), app).await;
    let Mode::Replay { log, .. } = std::mem::take(&mut *run.journal.0.lock().unwrap()) else { unreachable!() };
    let decisions: Vec<String> = log.iter().map(Event::decision).collect();
    let nothing = || "(nothing)".to_string();
    let difference = (0..wanted.len().max(decisions.len()))
        .map(|i| (wanted.get(i).cloned().unwrap_or_else(nothing), decisions.get(i).cloned().unwrap_or_else(nothing)))
        .find(|(a, b)| a != b);
    Ok(Replayed { difference, decisions })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_rig::{mock_app_with_state, ollama_text, ollama_tool_call, scripted_ollama, stand_in_user, TempDataDir};
    use serde_json::json;
    use tauri::Manager;

    const ANSWER: &str = "Here is the full answer you asked for, based on what the tools returned.";

    /// One streamed reply that makes several calls.
    fn calls(list: &[(&str, Value)]) -> String {
        let tool_calls: Vec<Value> = list.iter().map(|(n, a)| json!({ "function": { "name": n, "arguments": a } })).collect();
        format!("{}\n{}\n", json!({ "message": { "role": "assistant", "content": "", "tool_calls": tool_calls }, "done": false }),
            json!({ "message": { "role": "assistant", "content": "" }, "done": true }))
    }

    fn the_only_journal() -> PathBuf {
        let all = files();
        assert_eq!(all.len(), 1, "{all:?}");
        all[0].2.clone()
    }

    /// One real chat turn with the built-in `tools`; every approval prompt gets `answer`.
    async fn chat(app: &tauri::App<tauri::test::MockRuntime>, url: &str, message: &str, tools: &[&str],
                  answer: crate::ApprovalAnswer, extra: Value) {
        let mut args = json!({ "model": "m", "message": message, "base_url": url, "provider": "ollama",
            "tools": tools.iter().map(|n| crate::tools::registry::find(n).unwrap().schema()).collect::<Vec<_>>() });
        for (k, v) in extra.as_object().unwrap() { args[k] = v.clone(); }
        let state = app.state::<crate::AppState>();
        let done = AtomicBool::new(false);
        let turn = async {
            let r = crate::chat_turn(serde_json::from_value(args).unwrap(), &state, app.handle()).await;
            done.store(true, SeqCst);
            r
        };
        let (r, _) = tokio::join!(turn, stand_in_user(&state, answer, "done", &done));
        r.unwrap();
    }

    fn kinds(events: &[Event]) -> Vec<String> {
        events.iter().map(|e| serde_json::to_value(e).unwrap()["event"].as_str().unwrap().to_string()).collect()
    }

    /// A folder the file tools may use, with one file in it.
    fn folder_with_file(app: &tauri::App<tauri::test::MockRuntime>) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(dir.path()).unwrap();
        let file = base.join("note.txt");
        std::fs::write(&file, "precious").unwrap();
        app.state::<crate::AppState>().allowed_dirs.lock().unwrap().push(base.to_string_lossy().into_owned());
        (dir, file.to_string_lossy().into_owned())
    }

    /// Harness item 26: a summary is replayed like any other reply, and is there again when the
    /// saved chat is opened, with every message still in the file.
    #[tokio::test]
    async fn a_summarised_chat_replays_and_can_be_saved_and_reopened() {
        let _data = TempDataDir::new();
        let app = mock_app_with_state();
        let state = app.state::<crate::AppState>();
        let talk = "Plain words about this and that, at some length. ".repeat(40);
        let mut old = Vec::new();
        for i in 0..24 {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            old.push(WireMessage { role: role.into(), content: Some(format!("{i} {talk}")), tool_calls: None,
                tool_call_id: None, name: None, images: None });
        }
        state.replace_chat(old);
        // However many parts it takes, the last reply in the script answers the message.
        let model = scripted_ollama(vec![ollama_text("Goal: SUMMED"), ollama_text(ANSWER)]).await;
        chat(&app, &model.uri(), "And now?", &[], crate::ApprovalAnswer::Once, json!({ "num_ctx": 8192 })).await;
        let summary = state.chat().summary.lock().unwrap().clone().expect("a summary");

        let events = read(&the_only_journal()).unwrap();
        assert_eq!(replay(events, tauri::test::mock_app().handle()).await.unwrap().difference, None);

        let meta = crate::save_active_conversation(serde_json::from_value(json!({
            "display": [], "profile_id": null, "model": "m", "message_count": 1, "attachments": [] })).unwrap(),
            app.state()).unwrap();
        state.replace_chat(vec![]);
        assert!(state.chat().summary.lock().unwrap().is_none(), "a new chat has no summary");
        crate::load_conversation(serde_json::from_value(json!({ "id": meta.id })).unwrap(), app.state()).unwrap();
        assert_eq!(state.chat().summary.lock().unwrap().clone(), Some(summary));
        assert_eq!(state.chat_history().len(), 26);
    }

    #[tokio::test]
    async fn every_step_call_result_and_stop_reason_is_recorded_in_order() {
        let _data = TempDataDir::new();
        let app = mock_app_with_state();
        let (_dir, file) = folder_with_file(&app);
        let model = scripted_ollama(vec![
            ollama_tool_call("read_file", json!({ "path": file })),
            ollama_tool_call("delete_file", json!({ "path": file })),
            ollama_tool_call("write_file", json!({ "path": file })), // not given to this run
            ollama_text(ANSWER),
        ]).await;
        chat(&app, &model.uri(), "Tidy up.", &["read_file", "delete_file"], crate::ApprovalAnswer::Deny, json!({})).await;

        let events = read(&the_only_journal()).unwrap();
        assert_eq!(kinds(&events), [
            "start",
            "step", "request", "reply", "call", "policy", "result",
            "step", "request", "reply", "call", "policy", "result",
            "step", "request", "reply", "call", "result",
            "step", "request", "reply",
            "end"]);
        let Event::Start(start) = &events[0] else { panic!() };
        assert!(start.system_prompt.contains("CORE RULES"));
        assert_eq!(start.messages.last().unwrap().content.as_deref(), Some("Tidy up."));
        assert!(matches!(&events[6], Event::Result { by: By::Tool, failed: false, text, .. } if text.contains("precious")));
        assert!(matches!(&events[11], Event::Policy { allowed: false, decision, .. } if decision.contains("did not approve")));
        assert!(matches!(&events[17], Event::Result { by: By::Guard, failed: true, .. }));
        assert!(matches!(&events[20], Event::Reply { text, .. } if text == ANSWER));
        assert!(matches!(&events[21], Event::End { outcome: RunOutcome::Completed }));
    }

    /// A run that fails is the one most worth having.
    #[tokio::test]
    async fn a_failed_run_records_its_error() {
        let _data = TempDataDir::new();
        let app = mock_app_with_state();
        let args = serde_json::from_value(json!({ "model": "m", "message": "Hi", "tools": [],
            "base_url": "http://127.0.0.1:9", "provider": "ollama" })).unwrap();
        assert!(crate::chat_turn(args, &app.state::<crate::AppState>(), app.handle()).await.is_err());
        let events = read(&the_only_journal()).unwrap();
        assert!(matches!(&events[events.len() - 2], Event::Reply { error: Some(_), .. }));
        assert!(matches!(events.last(), Some(Event::End { outcome: RunOutcome::Failed { .. } })));
    }

    #[test]
    fn after_a_crash_the_journal_reads_up_to_the_last_complete_line() {
        let _data = TempDataDir::new();
        let journal = Journal::default();
        journal.record_to("conv-1");
        for step in 0..3 {
            journal.note(Event::Step { step, elapsed_secs: 0 });
            // Already on disk, with the run still going.
            assert_eq!(read(&the_only_journal()).unwrap().len(), step + 1);
        }
        let path = the_only_journal();
        let whole = std::fs::read(&path).unwrap();
        let last_line = whole[..whole.len() - 1].iter().rposition(|b| *b == b'\n').unwrap() + 1;
        for cut in last_line..whole.len() - 1 {
            std::fs::write(&path, &whole[..cut]).unwrap();
            assert_eq!(read(&path).unwrap().len(), 2, "cut at byte {cut}");
        }
    }

    #[tokio::test]
    async fn keys_and_tokens_never_reach_the_journal() {
        let _data = TempDataDir::new();
        let app = mock_app_with_state();
        let (_dir, file) = folder_with_file(&app);
        // None of these is real. Built from parts so a secret scanner doesn't stop on this file.
        let telegram = format!("{}:{}", "1234567890", "AAbbCCddEEffGGhhIIjjKKllMMnnOOppQQr");
        let typed = format!("{}{}", "ghp_", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8");
        let in_file = format!("{}.{}.{}", "eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxMjM0NTY3ODkwIn0", "dozjgNryP4J3jVmN");
        let (model_key, kept, service) = ("plain-model-key-41", "correct horse/battery", "service-key-without-a-shape");
        crate::secrets::store_all(&BTreeMap::from([("keychain:settings/x/auth/api_key".to_string(), kept.to_string())]));
        app.state::<crate::AppState>().openapi_specs.lock().unwrap().push(serde_json::from_value(json!({
            "id": "s", "title": "Service", "base_url": format!("https://api.telegram.org/bot{telegram}"), "tools": [],
            "auth": { "type": "apikey", "api_key_value": service } })).unwrap());
        std::fs::write(&file, format!("jwt {in_file}\nkept {kept}\nurl https://x.test/?q={}&key=abcdef123456\n\
            \"password\": \"hunter2hunter2\"\nAuthorization: Bearer abc.def-ghi_jkl123\nservice {service}",
            kept.replace(' ', "%20").replace('/', "%2F"))).unwrap();
        let model = scripted_ollama(vec![
            calls(&[("read_file", json!({ "path": file, "token": "odd-but-secret" }))]),
            ollama_text(&format!("The address is https://api.telegram.org/bot{telegram}/getMe and the key is {kept}.")),
        ]).await;
        chat(&app, &model.uri(), &format!("My token is {typed}"), &["read_file"], crate::ApprovalAnswer::Once,
            json!({ "api_key": model_key, "context_vars": [{ "name": "Key", "value": kept }] })).await;

        let path = the_only_journal();
        let text = std::fs::read_to_string(&path).unwrap();
        for secret in [telegram.as_str(), &typed, &in_file, model_key, kept, "correct%20horse", service,
                       "abcdef123456", "hunter2hunter2", "abc.def-ghi_jkl123", "odd-but-secret"] {
            assert!(!text.contains(secret), "{secret} is in the journal");
        }
        // What was around them is still there, and it still reads.
        assert!(text.contains("My token is [removed]") && text.contains("/getMe"));
        assert!(matches!(read(&path).unwrap().last(), Some(Event::End { .. })));
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&path).unwrap().permissions()) & 0o777, 0o600);
    }

    #[test]
    fn ordinary_text_is_left_alone() {
        for s in ["The key: understanding your users", "basic understanding of tokens", "token=5 of 10",
                  "Meet at 10:30, ref 12345678", "skip-to-content-navigation-link", "https://x.test/a?page=2&sort=name"] {
            assert_eq!(scrub_text(s, &["true".into()], TEXT_MAX), s);
        }
    }

    /// A run with a service read (twice, so once from the cache), an approval, a refused tool,
    /// a script, an artifact and a nudge.
    async fn a_busy_run(app: &tauri::App<tauri::test::MockRuntime>) -> Vec<Event> {
        let (_dir, file) = folder_with_file(app);
        let service = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::path("/prices"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({ "price": 5 })))
            .expect(1).mount(&service).await;
        let spec = json!({ "openapi": "3.0.0", "info": { "title": "Shop", "version": "1" },
            "paths": { "/prices": { "get": { "operationId": "prices", "responses": {} } } } });
        let parsed = crate::jobs::load_job_specs(&[serde_json::from_value(json!({ "id": "s", "title": "Shop",
            "base_url": service.uri(), "spec_json": spec.to_string() })).unwrap()]).unwrap().remove(0);
        let prices = parsed.tools[0].name.clone();
        app.state::<crate::AppState>().openapi_specs.lock().unwrap().push(parsed);
        let model = scripted_ollama(vec![
            calls(&[(&prices, json!({})), (&prices, json!({}))]),
            ollama_tool_call("delete_file", json!({ "path": file })),
            ollama_tool_call("no_such_tool", json!({})),
            ollama_tool_call("run_python", json!({ "code": "print(1)" })),
            ollama_tool_call("create_artifact", json!({ "title": "Chart", "html": "<p>5</p>" })),
            ollama_text("Now I'll fetch the remaining prices:"),
            ollama_text(ANSWER),
        ]).await;
        chat(app, &model.uri(), "Compare prices.", &["delete_file", "run_python", "create_artifact"],
            crate::ApprovalAnswer::Once, json!({})).await;
        read(&the_only_journal()).unwrap()
    }

    #[tokio::test]
    async fn replaying_a_journal_repeats_its_decisions_without_contacting_anything() {
        let _data = TempDataDir::new();
        let app = mock_app_with_state();
        let events = a_busy_run(&app).await;
        let results: Vec<By> = events.iter().filter_map(|e| match e { Event::Result { by, .. } => Some(*by), _ => None }).collect();
        assert_eq!(results, [By::Tool, By::Cache, By::Tool, By::Guard, By::Tool, By::Tool]);

        // The servers and the file are gone. The app has no state, so no one could approve either.
        let bare = tauri::test::mock_app();
        let again = replay(events.clone(), bare.handle()).await.unwrap();
        assert_eq!(again.difference, None, "{:#?}", again.decisions);
        assert_eq!(again.decisions.len(), events.len());

        // And it is a real run, not a recital: with one step allowed, it decides differently.
        let mut changed = events;
        let Event::Start(s) = &mut changed[0] else { panic!() };
        s.max_steps = 1;
        let (was, now) = replay(changed, bare.handle()).await.unwrap().difference.unwrap();
        assert!(was == "step 1" && now.starts_with("request (final answer: true)"), "{was} / {now}");
    }

    /// A job with too many tools asks the model to choose some each step: that answer is replayed too.
    #[tokio::test]
    async fn a_job_that_selects_its_tools_replays_without_the_model() {
        let _data = TempDataDir::new();
        let app = tauri::test::mock_app();
        let tool = |n: String| ToolSchema { r#type: "function".into(), function: ToolFunction {
            name: n.clone(), description: format!("Does {n}."), parameters: json!({}) } };
        let group = |g: &str| ToolGroup { label: g.into(), description: g.into(),
            tools: (0..20).map(|i| tool(format!("{g}_{i}"))).collect() };
        let groups = [group("alpha"), group("beta")];
        // Not streamed: one whole reply.
        let choose = |text: &str| json!({ "message": { "role": "assistant", "content": text }, "done": true }).to_string();
        let model = scripted_ollama(vec![choose("[1]"), choose("[\"beta_3\"]"), ollama_text(ANSWER)]).await;
        let run = RunContext::with_messages(vec![WireMessage { role: "user".into(), content: Some("Do it.".into()),
            tool_calls: None, tool_call_id: None, name: None, images: None }]);
        run.journal.record_to("job-1");
        let mcp = tokio::sync::Mutex::new(HashMap::new());
        crate::ollama::agent_loop(AgentSetup { tool_groups: &groups, tool_cap: 5,
            ..AgentSetup::basic(&crate::ollama::Backend::ollama(model.uri()), "m", "sys", &mcp) },
            &run, RunMode::Job(Default::default()), app.handle()).await.unwrap();
        let events = read(&the_only_journal()).unwrap();
        assert!(events.iter().any(|e| matches!(e, Event::Selected { tools } if tools == &["beta_3"])), "{events:?}");
        drop(model);
        assert_eq!(replay(events, app.handle()).await.unwrap().difference, None);
    }

    #[tokio::test]
    async fn a_stopped_run_replays_as_stopped() {
        let _data = TempDataDir::new();
        let app = mock_app_with_state();
        let (url, requests) = crate::test_rig::scripted_ollama_then_stall(
            vec![ollama_tool_call("get_current_datetime", json!({}))]).await;
        let state = app.state::<crate::AppState>();
        let stop = async {
            while requests.load(SeqCst) < 2 { tokio::time::sleep(std::time::Duration::from_millis(10)).await; }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            state.cancel.lock().unwrap().store(true, SeqCst);
        };
        tokio::join!(chat(&app, &url, "What time is it?", &["get_current_datetime"], crate::ApprovalAnswer::Once, json!({})), stop);
        let events = read(&the_only_journal()).unwrap();
        assert!(matches!(events.last(), Some(Event::End { outcome: RunOutcome::Cancelled })), "{events:?}");
        let again = replay(events, tauri::test::mock_app().handle()).await.unwrap();
        assert_eq!(again.difference, None);
    }

    #[tokio::test]
    async fn switched_off_nothing_is_kept_and_a_chat_takes_its_journals_with_it() {
        let _data = TempDataDir::new();
        let app = mock_app_with_state();
        let model = scripted_ollama(vec![ollama_text(ANSWER)]).await;
        set_enabled(false).unwrap();
        chat(&app, &model.uri(), "Hi", &[], crate::ApprovalAnswer::Once, json!({})).await;
        assert_eq!(status().runs, 0);

        set_enabled(true).unwrap();
        chat(&app, &model.uri(), "Hi again", &[], crate::ApprovalAnswer::Once, json!({})).await;
        Journal::default().record_to("unused"); // makes no file until something happens
        let other = Journal::default();
        other.record_to(&job_owner("j1"));
        other.note(Event::Step { step: 0, elapsed_secs: 0 });
        assert_eq!(status().runs, 2);
        let id = app.state::<crate::AppState>().active_conversation_id.lock().unwrap().clone().unwrap();
        crate::delete_conversation(serde_json::from_value(json!({ "id": id })).unwrap(), app.state()).unwrap();
        assert_eq!(status().runs, 1);
        crate::jobs::clear_runs(Some("j1")).unwrap();
        assert_eq!(status().runs, 0);
        // An id can't reach outside the folder.
        assert_eq!(owner_dir("../../x").parent(), Some(root().as_path()));
    }

    #[test]
    fn old_journals_go_and_the_oldest_go_first_when_space_runs_out() {
        let _data = TempDataDir::new();
        let day = std::time::Duration::from_secs(24 * 3600);
        let now = std::time::SystemTime::now();
        for (name, age) in [("a", 20), ("b", 10), ("c", 5), ("d", 1)] {
            std::fs::create_dir_all(owner_dir(name)).unwrap();
            let path = owner_dir(name).join("run.jsonl");
            std::fs::write(&path, [b'x'; 100]).unwrap();
            std::fs::File::options().write(true).open(&path).unwrap().set_modified(now - day * age).unwrap();
        }
        let left = || { let mut l: Vec<String> = std::fs::read_dir(root()).unwrap().flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect(); l.sort(); l };
        prune(now);
        assert_eq!(left(), ["b", "c", "d"]);
        prune_to(now, 200);
        assert_eq!(left(), ["c", "d"]);
    }

    /// For looking into a bug report, not a test of anything by itself:
    /// `LEXICHAT_REPLAY=/path/to/run.jsonl cargo test --lib replay_a_file -- --ignored --nocapture`
    #[tokio::test]
    #[ignore = "needs LEXICHAT_REPLAY set to a journal"]
    async fn replay_a_file() {
        let _data = TempDataDir::new();
        let events = read(Path::new(&std::env::var("LEXICHAT_REPLAY").expect("set LEXICHAT_REPLAY"))).unwrap();
        let again = replay(events, tauri::test::mock_app().handle()).await.unwrap();
        for d in &again.decisions { println!("{d}"); }
        match again.difference {
            None => println!("\nThe same decisions as recorded."),
            Some((was, now)) => println!("\nFirst difference\n  recorded: {was}\n  now:      {now}"),
        }
    }
}
