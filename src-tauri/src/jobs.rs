use chrono::{DateTime, Datelike, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tauri::Manager;
use crate::ollama::RunOutcome;

// ── Types ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum JobSchedule {
    Daily    { hour: u32, minute: u32 },
    Interval { hours: u32 },
    /// weekday: 0=Mon … 6=Sun
    Weekly   { weekday: u32, hour: u32, minute: u32 },
    Manual,
}

/// A single step in a structured job. A `text` or `tool` step compiles to one numbered section in
/// the prompt; a `fixed` step is a tool call LexiChat makes itself, without the model (`job_steps`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobStep {
    pub id: String,
    pub step_type: String,             // "text", "tool" or "fixed"
    #[serde(default)]
    pub instruction: Option<String>,   // LLM instruction for this step
    #[serde(default)]
    pub tool_name: Option<String>,     // exact tool name (tool steps only)
    #[serde(default)]
    pub tool_hint: Option<String>,     // argument hints (tool steps only)
    /// A fixed step's arguments: a JSON object that may hold placeholders (`job_steps`).
    #[serde(default)]
    pub tool_args: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledJob {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub schedule: JobSchedule,
    pub prompt: String,
    pub model: String,
    pub system_prompt: Option<String>,
    pub enabled_builtin_tools: Vec<String>,
    pub output_file: Option<String>,
    pub created_at: DateTime<Utc>,
    pub last_run_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub profile_name: Option<String>,
    #[serde(default)]
    pub profile_context: Option<JobProfileContext>,
    #[serde(default)]
    pub steps: Vec<JobStep>,
    /// Run a Daily/Weekly slot that was missed because the machine was asleep or busy,
    /// as soon as it wakes. Defaults to true, so jobs saved before this existed are
    /// fixed on load. Turn it off for jobs that are only useful on time (a morning
    /// briefing delivered at 6pm is noise).
    #[serde(default = "default_catch_up")]
    pub catch_up: bool,
    /// Allow this job to run `run_python`. Code execution is otherwise gated behind an
    /// interactive approval that a background job can never answer, so without this a job
    /// given run_python fails on every call. Off by default: switching it on means this job
    /// may execute model-written Python unattended, so it is opted into per job rather than
    /// inherited by every job on the machine.
    #[serde(default)]
    pub allow_code_exec: bool,
    /// Let this job delete, overwrite or move files and make API / MCP writes. A job can never
    /// answer an approval prompt, so without this such calls are refused (harness item 5).
    #[serde(default)]
    pub allow_changes: bool,
    /// Without that switch: the particular requests and files this job may act on.
    #[serde(default)]
    pub allowed_actions: Vec<crate::policy::Allowed>,
    /// Context size for this job's model (harness item 10). None: the profile's value at save
    /// time, else 32768. Sent to the model and used to trim old tool results, so a long job keeps
    /// its system prompt instead of having the server cut it.
    #[serde(default)]
    pub num_ctx: Option<u32>,
    /// What must be true when the run ends (harness item 16). Checked in code after the model
    /// finishes; a run that fails one is recorded as failed, naming it. Empty: as before.
    #[serde(default)]
    pub finish_conditions: Vec<FinishCondition>,
    /// Limits set for this job's model in Admin → Models (harness item 23), as they were when the job
    /// was saved.
    #[serde(default)]
    pub model_limits: Option<crate::ollama::ModelLimits>,
    /// Tell each run how the last one ended and let it leave notes for the next (harness item 25,
    /// `job_memory`). Off unless switched on: it changes what the model is asked to do.
    #[serde(default)]
    pub remember: bool,
}

fn default_catch_up() -> bool { true }

/// A result a job promises (harness item 16). A path may contain `{date}`, which becomes the
/// run's local date as YYYY-MM-DD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FinishCondition {
    /// The file exists and was written during this run.
    FileWritten { path: String },
    /// The file holds at least `rows` data rows (CSV records after the header, items of a JSON
    /// list, or non-blank lines of a text file).
    MinRows { path: String, rows: usize },
    /// The job's report (its final answer) is not empty.
    ReportNotEmpty,
}

/// File systems that keep modified times to the whole second or two (FAT, some network shares)
/// can show a file written just after the run started as slightly older.
const MTIME_SLACK_SECS: i64 = 2;

fn condition_path(path: &str, started: DateTime<Utc>) -> String {
    path.trim().replace("{date}", &started.with_timezone(&chrono::Local).format("%Y-%m-%d").to_string())
}

/// Number of CSV records, following quotes: a quoted field may contain a line break, which does
/// not start a new record. Blank lines don't count.
fn csv_records(text: &str) -> usize {
    let (mut records, mut in_quotes, mut has_content) = (0, false, false);
    for c in text.chars() {
        match c {
            '"' => { in_quotes = !in_quotes; has_content = true; }
            '\n' if !in_quotes => { if has_content { records += 1; } has_content = false; }
            '\u{feff}' => {}
            c if !c.is_whitespace() => has_content = true,
            _ => {}
        }
    }
    records + usize::from(has_content)
}

/// Data rows in a file: CSV/TSV records after the header, the items of a JSON list (or of the one
/// list inside a JSON object), or the non-blank lines of anything else that is text.
fn count_rows(path: &str) -> Result<usize, String> {
    let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if matches!(ext.as_str(), "xlsx" | "xls" | "pdf" | "docx" | "png" | "jpg" | "zip") {
        return Err(format!("rows can't be counted in a .{ext} file"));
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("it could not be read ({e})"))?;
    Ok(match ext.as_str() {
        "csv" | "tsv" => csv_records(&text).saturating_sub(1),
        "json" => {
            let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("it is not valid JSON ({e})"))?;
            match v {
                serde_json::Value::Array(a) => a.len(),
                serde_json::Value::Object(o) => {
                    let lists: Vec<usize> = o.values().filter_map(|v| v.as_array().map(Vec::len)).collect();
                    match lists.as_slice() {
                        [n] => *n,
                        _ => return Err("it is not a JSON list (or an object holding one list)".into()),
                    }
                }
                _ => return Err("it is not a JSON list".into()),
            }
        }
        _ => text.lines().filter(|l| !l.trim().is_empty()).count(),
    })
}

/// Check a job's finish conditions after its run (harness item 16). `Err` names every one that
/// failed.
pub fn check_finish_conditions(conditions: &[FinishCondition], started: DateTime<Utc>, report: &str) -> Result<(), String> {
    let mut failed: Vec<String> = Vec::new();
    for c in conditions {
        match c {
            FinishCondition::FileWritten { path } => {
                let path = condition_path(path, started);
                match std::fs::metadata(&path).and_then(|m| m.modified()) {
                    Err(_) => failed.push(format!("the file '{path}' was not written (it does not exist)")),
                    Ok(modified) => {
                        let modified: DateTime<Utc> = modified.into();
                        if modified < started - chrono::Duration::seconds(MTIME_SLACK_SECS) {
                            failed.push(format!("the file '{path}' was not written during this run (last changed {}, before the run started)",
                                modified.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M")));
                        }
                    }
                }
            }
            FinishCondition::MinRows { path, rows } => {
                let path = condition_path(path, started);
                match count_rows(&path) {
                    Ok(n) if n >= *rows => {}
                    Ok(n) => failed.push(format!("the file '{path}' has {n} data row{} (at least {rows} expected)",
                        if n == 1 { "" } else { "s" })),
                    Err(why) => failed.push(format!("the rows in '{path}' could not be counted: {why}")),
                }
            }
            FinishCondition::ReportNotEmpty => {
                if report.trim().is_empty() { failed.push("the report is empty".into()); }
            }
        }
    }
    if failed.is_empty() { Ok(()) } else { Err(format!("Finish check failed: {}.", failed.join("; "))) }
}

/// Serialised into scheduled_jobs.json. Its keys, tokens and MCP environment values are keychain
/// references, never the values: `save_jobs` moves any plain text out first (harness item 7).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JobProfileContext {
    pub ollama_host:        String,
    pub allowed_dirs:       Vec<String>,
    /// Snapshot of the profile's full-disk-access switch (harness item 2); false if absent.
    #[serde(default)]
    pub full_disk_access:   bool,
    pub openapi_specs:      Vec<JobOpenAPISpec>,
    pub mcp_servers:        Vec<JobMCPServer>,
    pub disabled_mcp_tools: Vec<String>,
    pub snapshot_at:        String,  // ISO-8601, shown in UI for staleness check
    /// The profile's context size when the job was saved (harness item 10); absent in older jobs.
    #[serde(default)]
    pub num_ctx:            Option<u32>,
    /// Retry blocked or JavaScript-only pages through the Jina Reader service (harness item 15),
    /// as set when the job was saved. Absent (off) in jobs saved by older versions.
    #[serde(default)]
    pub web_reader_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobOpenAPISpec {
    pub id: String,
    pub title: String,
    pub base_url: String,
    pub spec_json: String,
    #[serde(default)]
    pub auth: crate::mcp::AuthConfig,
    #[serde(default)]
    pub response_exclude: Vec<String>,
    /// See `RegisteredSpec::read_only_paths`; as set when the job was saved.
    #[serde(default)]
    pub read_only_paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobMCPServer {
    pub id: String,
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: std::collections::HashMap<String, String>,
    #[serde(default)]
    pub auth: crate::mcp::AuthConfig,
    /// The user trusted this server when the job was saved (see `MCPServerConfig::trusted`).
    #[serde(default)]
    pub trusted: bool,
    /// The server's own reply limit, in seconds, when the job was saved (harness item 12).
    #[serde(default)]
    pub call_timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum RunStatus { Success, Error }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceToolCall {
    pub name: String,
    pub args: String,          // pretty-printed JSON
    pub result: Option<String>,
    /// The call failed (harness item 13). Absent in runs saved by older versions.
    #[serde(default)]
    pub failed: bool,
    #[serde(default)]
    pub error_kind: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceStep {
    pub step: usize,
    pub llm_text: Option<String>,
    pub tool_calls: Vec<TraceToolCall>,
    /// A fixed step, which LexiChat ran itself without the model. Absent in older runs.
    #[serde(default)]
    pub without_model: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRun {
    pub id: String,
    pub job_id: String,
    pub job_name: String,
    pub started_at: DateTime<Utc>,
    pub finished_at: DateTime<Utc>,
    pub duration_ms: u64,
    pub status: RunStatus,
    pub output: String,
    pub error: Option<String>,
    #[serde(default)]
    pub trace: Vec<TraceStep>,
    #[serde(default)]
    pub profile_name: Option<String>,
    /// How the run ended (harness item 9). Absent in history saved by older versions, which only
    /// had `status`; the panel then falls back to it.
    #[serde(default)]
    pub outcome: Option<crate::ollama::RunOutcome>,
    // Legacy field alias so old records still deserialise
    #[serde(default, rename = "ran_at", skip_serializing)]
    pub _ran_at_legacy: Option<DateTime<Utc>>,
}

/// Build an execution trace from the conversation history after the agent loop completes.
pub fn build_trace(conv: &[crate::ollama::WireMessage]) -> Vec<TraceStep> {
    let mut steps: Vec<TraceStep> = Vec::new();
    let mut i = 0;

    // Skip leading user messages (the initial prompt)
    while i < conv.len() && conv[i].role == "user" {
        i += 1;
    }

    while i < conv.len() {
        let msg = &conv[i];
        if msg.role != "assistant" {
            i += 1;
            continue;
        }

        let llm_text = msg.content.clone().filter(|s| !s.is_empty());
        let mut tool_calls: Vec<TraceToolCall> = Vec::new();

        if let Some(calls) = &msg.tool_calls {
            // Advance past this assistant message
            i += 1;
            for call in calls {
                let name = call.function.name.clone();
                let args = serde_json::to_string_pretty(&call.function.arguments)
                    .unwrap_or_default();
                // The next message should be the tool result for this call
                let result = if i < conv.len() && conv[i].role == "tool" {
                    let r = conv[i].content.clone().unwrap_or_default();
                    i += 1;
                    Some(r)
                } else {
                    None
                };
                let outcome = result.as_deref().map(|r| crate::ollama::classify_tool_result(&name, r));
                tool_calls.push(TraceToolCall {
                    name, args, result,
                    failed: outcome.as_ref().is_some_and(|o| o.failed),
                    error_kind: outcome.and_then(|o| o.error_kind).map(String::from),
                });
            }
        } else {
            i += 1;
        }

        steps.push(TraceStep {
            step: steps.len(),
            llm_text,
            tool_calls,
            without_model: false,
        });
    }

    steps
}

/// Compile a steps list into a structured numbered prompt the LLM reliably follows.
pub fn compile_steps(steps: &[JobStep]) -> String {
    if steps.is_empty() { return String::new(); }
    let n = steps.len();
    let mut out = format!(
        "Execute the following {} step{} IN ORDER. Do not skip any step.\n\
         After each step output: checkmark Step N complete: [one line summary]\n\n",
        n, if n == 1 { "" } else { "s" }
    );
    for (i, step) in steps.iter().enumerate() {
        let instr = step.instruction.as_deref().unwrap_or("").trim();
        out.push_str(&format!("STEP {} — {}\n", i + 1, instr));
        if step.step_type == "tool" {
            if let Some(ref name) = step.tool_name {
                out.push_str(&format!("Call tool: {}\n", name));
            }
            if let Some(ref hint) = step.tool_hint {
                let h = hint.trim();
                if !h.is_empty() { out.push_str(&format!("Arguments hint: {}\n", h)); }
            }
        }
        out.push('\n');
    }
    out.trim_end().to_string()
}

// ── Persistence ────────────────────────────────────────────────────────────────

pub fn jobs_path() -> std::path::PathBuf { crate::dirs_path().join("scheduled_jobs.json") }
pub fn runs_path() -> std::path::PathBuf { crate::dirs_path().join("job_runs.json") }

pub fn load_jobs() -> Vec<ScheduledJob> {
    crate::store::load_json(&jobs_path(), "The scheduled jobs list")
}

pub fn save_jobs(jobs: &[ScheduledJob]) -> anyhow::Result<()> {
    // Never write a secret in plain text. Anything still plain goes to the keychain (or, if it
    // can't be used, this session's memory) and the file gets the reference.
    let (value, found) = externalize_jobs(jobs)?;
    if let Some(problem) = crate::secrets::store_all(&found).problem { eprintln!("[secrets] {problem}"); }
    let _held = crate::store::lock(&jobs_path());
    crate::store::write_atomic(&jobs_path(), serde_json::to_string_pretty(&value)?.as_bytes(), true)?;
    Ok(())
}

/// The jobs as JSON with every secret in their profile snapshots replaced by a reference under
/// `job/<id>/`, plus the values found.
fn externalize_jobs(jobs: &[ScheduledJob]) -> anyhow::Result<(serde_json::Value, std::collections::BTreeMap<String, String>)> {
    let mut value = serde_json::to_value(jobs)?;
    let mut found = std::collections::BTreeMap::new();
    if let Some(list) = value.as_array_mut() {
        for job in list {
            let id = job["id"].as_str().unwrap_or("job").to_string();
            if let Some(ctx) = job.get_mut("profile_context") {
                found.extend(crate::secrets::externalize(ctx, &format!("job/{id}/profile_context")));
            }
        }
    }
    Ok((value, found))
}

/// One-time move of plain-text secrets out of an existing jobs file (harness item 7). The file is
/// rewritten only once every value has been saved in the keychain and read back; if the keychain
/// can't be used the file is left as it is, to try again next start.
pub fn move_job_secrets_to_keychain() {
    let _held = crate::store::lock(&jobs_path());
    let jobs = load_jobs();
    let Ok((value, found)) = externalize_jobs(&jobs) else { return };
    if found.is_empty() { return; }
    let outcome = crate::secrets::store_all(&found);
    if let Some(problem) = outcome.problem {
        eprintln!("[secrets] job keys not moved: {problem}");
        return;
    }
    if let Ok(json) = serde_json::to_string_pretty(&value) {
        let _ = crate::store::write_atomic(&jobs_path(), json.as_bytes(), true);
    }
}

pub fn load_runs() -> Vec<JobRun> {
    crate::store::load_json(&runs_path(), "The job run history")
}

/// Prepend the new run, keep at most 100 entries per job_id, persist.
/// The scheduler and "Run now" both call this; the lock keeps two runs finishing together from
/// each loading the old list and dropping the other's record.
pub fn append_run(run: JobRun) -> anyhow::Result<()> {
    let _held = crate::store::lock(&runs_path());
    let mut runs = load_runs();
    runs.insert(0, run);
    let mut counts: HashMap<String, usize> = HashMap::new();
    runs.retain(|r| {
        let c = counts.entry(r.job_id.clone()).or_insert(0);
        *c += 1;
        *c <= 100
    });
    let json = serde_json::to_string_pretty(&runs)?;
    crate::store::write_atomic(&runs_path(), json.as_bytes(), true)?;
    Ok(())
}

/// Remove one run's record. False if there was none. (Its journal stays until it ages out: journal
/// files are named by time, not by run.)
pub fn delete_run(id: &str) -> anyhow::Result<bool> {
    let _held = crate::store::lock(&runs_path());
    let mut runs = load_runs();
    let before = runs.len();
    runs.retain(|r| r.id != id);
    if runs.len() == before { return Ok(false); }
    crate::store::write_atomic(&runs_path(), serde_json::to_string_pretty(&runs)?.as_bytes(), true)?;
    Ok(true)
}

/// Remove the run records of one job, or all of them.
pub fn clear_runs(job_id: Option<&str>) -> anyhow::Result<()> {
    let _held = crate::store::lock(&runs_path());
    let mut runs = load_runs();
    match job_id {
        Some(id) => runs.retain(|r| r.job_id != id),
        None => runs.clear(),
    }
    crate::store::write_atomic(&runs_path(), serde_json::to_string_pretty(&runs)?.as_bytes(), true)?;
    match job_id {
        Some(id) => crate::journal::delete_for(&crate::journal::job_owner(id)),
        None => crate::journal::delete_for_jobs(),
    }
    Ok(())
}

// ── Schedule due-time check ────────────────────────────────────────────────────

/// How late a job with catch-up disabled may still start. Replaces the old exact
/// minute-equality test, which a tick delayed by load could miss even while awake.
const NO_CATCHUP_GRACE_MINS: i64 = 2;

/// Gap between catch-up runs that come due in the same tick, so a lid opened after a
/// weekend doesn't start every stale job against the model server simultaneously.
const STAGGER_SECS: u64 = 30;

type InFlight = std::sync::Arc<std::sync::Mutex<std::collections::HashSet<String>>>;

/// Releases a job's in-flight claim on drop, so a run that panics doesn't leave the
/// job permanently claimed — which would silently stop it running until restart.
struct InFlightGuard {
    set: InFlight,
    id:  String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut set) = self.set.lock() {
            set.remove(&self.id);
        }
    }
}

/// The most recent instant this schedule should have fired, at or before `now`.
/// `None` for schedules with no wall-clock slot (Interval, Manual).
///
/// Only ever returns the LATEST slot, which is what keeps catch-up from stampeding:
/// a machine that was off for a week comes back to one outstanding run, not seven.
fn prev_occurrence(
    schedule: &JobSchedule,
    now: DateTime<chrono::Local>,
) -> Option<NaiveDateTime> {
    match schedule {
        JobSchedule::Daily { hour, minute } => {
            let today = now.date_naive().and_hms_opt(*hour, *minute, 0)?;
            Some(if today <= now.naive_local() {
                today
            } else {
                today - chrono::Duration::days(1)
            })
        }
        JobSchedule::Weekly { weekday, hour, minute } => {
            let back = (now.weekday().num_days_from_monday() as i64 - *weekday as i64).rem_euclid(7);
            let cand = (now.date_naive() - chrono::Duration::days(back))
                .and_hms_opt(*hour, *minute, 0)?;
            Some(if cand <= now.naive_local() {
                cand
            } else {
                cand - chrono::Duration::days(7)
            })
        }
        _ => None,
    }
}

pub fn is_due(
    schedule: &JobSchedule,
    last_run: Option<DateTime<Utc>>,
    created_at: DateTime<Utc>,
    catch_up: bool,
    now: DateTime<Utc>,
) -> bool {
    match schedule {
        JobSchedule::Manual => false,

        JobSchedule::Interval { hours } => match last_run {
            None     => true,
            Some(lr) => now.signed_duration_since(lr).num_hours() >= *hours as i64,
        },

        // Daily/Weekly fire on a wall-clock slot. Testing for the exact minute meant a
        // machine asleep at 07:00 never observed minute 07:00 at all and silently skipped
        // to the next day. Compare against the most recent slot instead: if it has passed
        // and we have not run since, the job is outstanding and runs on wake.
        JobSchedule::Daily { .. } | JobSchedule::Weekly { .. } => {
            let local = now.with_timezone(&chrono::Local);
            let Some(prev) = prev_occurrence(schedule, local) else { return false };
            // Fall back to creation time so a job added at 3pm with a 07:00 slot does not
            // immediately count this morning's slot as missed.
            let baseline = last_run.unwrap_or(created_at)
                .with_timezone(&chrono::Local)
                .naive_local();
            if baseline >= prev {
                return false;
            }
            catch_up
                || local.naive_local().signed_duration_since(prev).num_minutes()
                    < NO_CATCHUP_GRACE_MINS
        }
    }
}

// ── Job executor ───────────────────────────────────────────────────────────────

/// Wrap a job's flat tool list as a single discoverable group so the agent loop's per-step
/// selection can narrow it when large; small sets (e.g. explicit step tools) are sent whole.
fn job_tool_groups(tools: Vec<crate::ollama::ToolSchema>) -> Vec<crate::ollama::ToolGroup> {
    if tools.is_empty() {
        Vec::new()
    } else {
        vec![crate::ollama::ToolGroup {
            label: "Job tools".into(),
            description: "Tools available to this scheduled job.".into(),
            tools,
        }]
    }
}

/// What the job was given in advance.
fn grants_of(job: &ScheduledJob) -> crate::policy::JobGrants {
    crate::policy::JobGrants { code_exec: job.allow_code_exec, changes: job.allow_changes, allowed: job.allowed_actions.clone() }
}

pub async fn execute_job<R: tauri::Runtime>(
    job: &ScheduledJob,
    state: &crate::AppState,
    app: &tauri::AppHandle<R>,
) -> (DateTime<Utc>, String, Vec<TraceStep>, RunOutcome) {
    use crate::ollama::{agent_loop, ToolSchema, WireMessage};

    let started_at = Utc::now();
    // A job with a fixed step runs its steps one by one (`job_steps`); any other job as before.
    let fixed_steps = crate::job_steps::has_fixed_steps(&job.steps);

    // If the job has structured steps, compile them into a deterministic prompt.
    let effective_prompt = if !job.steps.is_empty() {
        compile_steps(&job.steps)
    } else {
        job.prompt.clone()
    };
    // Read before this run is recorded, so the newest record is the last run's.
    let (effective_prompt, memory_tool, briefing) = if job.remember {
        let last = load_runs().into_iter().find(|r| r.job_id == job.id);
        let told = crate::job_memory::briefing(last.as_ref(), crate::job_memory::load(&job.id).as_ref(), started_at);
        (effective_prompt + &told, vec![crate::job_memory::tool_schema()], told)
    } else { (effective_prompt, vec![], String::new()) };

    // The job's own run (harness item 17): its own conversation (never the chat's), token count,
    // drafted email and outputs. Jobs aren't user-cancellable, so its cancel token is never set.
    let run = crate::run::RunContext::with_messages(vec![WireMessage {
        role: "user".into(),
        content: Some(effective_prompt),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        images: None,
    }]);

    // With fixed steps, each model segment keeps its own journal; this run only makes fixed calls.
    if !fixed_steps { run.journal.record_to(&crate::journal::job_owner(&job.id)); }

    // Resolve backend: a per-job host override is treated as an Ollama URL (legacy config);
    // otherwise inherit the active AppState backend (which may be an OpenAI-compatible endpoint).
    let backend = job.profile_context.as_ref()
        .map(|c| c.ollama_host.clone())
        .filter(|h| !h.is_empty())
        .map(crate::ollama::Backend::ollama)
        .unwrap_or_else(|| state.backend.lock().unwrap().clone());

    // When using steps, derive the active tool set from step tool_names — only those
    // tools are sent to the LLM, keeping the context tight and reducing token usage.
    // In free-form mode, use job.enabled_builtin_tools as before.
    let step_tool_names: std::collections::HashSet<String> = job.steps.iter()
        .filter(|s| s.step_type == "tool")
        .filter_map(|s| s.tool_name.clone())
        .collect();
    let use_step_tools = !step_tool_names.is_empty();

    // Every built-in tool a job may have: fixed steps may call any of them.
    let job_builtins: Vec<ToolSchema> = crate::tools::registry::BUILTIN_TOOLS.iter()
        .filter_map(|t| serde_json::from_value(t.job_schema()?).ok())
        .collect();
    let all_tools: Vec<ToolSchema> = job_builtins.iter()
        .filter(|t| if use_step_tools { step_tool_names.contains(&t.function.name) }
                    else              { job.enabled_builtin_tools.contains(&t.function.name) })
        .cloned()
        .collect();

    // Resolve allowed dirs early so we can inject them into the system prompt
    let allowed_dirs_for_prompt: Vec<String> = if let Some(ref ctx) = job.profile_context {
        ctx.allowed_dirs.clone()
    } else {
        state.allowed_dirs.lock().unwrap().clone()
    };

    let base_prompt = job.system_prompt.as_deref().unwrap_or(
        if job.steps.is_empty() { crate::prompt::JOB_BASE } else { crate::prompt::JOB_STEPS_BASE });
    let advised = |tools: &[ToolSchema]| -> Vec<String> { tools.iter().map(|t| t.function.name.clone())
        .filter(|n| crate::tools::registry::find(n).is_some())
        .filter(|n| n != "run_python" || job.allow_code_exec) // refused without it, so never advised
        .collect() };
    let builtin_names = advised(&all_tools);
    let prompt_with = |builtin_names: &[String], openapi: Vec<String>, mut mcp: Vec<String>| {
        mcp.sort(); // a map has no fixed order, and a changed prompt loses the model's cache
        // Steps name their own tools, so nothing should steer them to another.
        let (openapi, mcp) = if job.steps.is_empty() { (openapi, mcp) } else { (vec![], vec![]) };
        crate::prompt::build(&crate::prompt::PromptInputs {
            tools: builtin_names.iter().map(String::as_str).collect(),
            openapi, mcp,
            folders: allowed_dirs_for_prompt.clone(),
            ..crate::prompt::PromptInputs::new(crate::prompt::Kind::Job, base_prompt)
        })
    };
    let prompt_for = |openapi: Vec<String>, mcp: Vec<String>| prompt_with(&builtin_names, openapi, mcp);

    // Harness item 10: every job has a context size (its own, else its profile's, else 32768). It
    // goes to the model, and the agent loop trims old tool results to fit it — without one, the
    // server applied its own small default and cut from the front: the system prompt went first.
    let limits = job.model_limits.clone().unwrap_or_default();
    let options = Some(crate::ollama::ChatOptions {
        num_ctx: Some(job_num_ctx(job) as i32),
        think: limits.reasoning.as_deref().and_then(|r| match r { "on" => Some(true), "off" => Some(false), _ => None }),
        ..Default::default()
    });

    // ── The job's APIs and MCP servers ────────────────────────────────────────
    // With a profile: parsed from its snapshot, and MCP servers connected for this run only, dropped
    // (and killed) when it ends; nothing touches the global AppState, so no interference with the
    // main chat. Without one (global jobs / backward compat): LexiChat's own.
    let own_mcp: tokio::sync::Mutex<std::collections::HashMap<String, crate::mcp::MCPConnection>>;
    let (env, mcp_names) = if let Some(ref ctx) = job.profile_context {
        let registered_specs = match load_job_specs(&ctx.openapi_specs) {
            Ok(s) => s,
            Err(e) => return (started_at, String::new(), Vec::new(), RunOutcome::Failed { error: e }),
        };
        let spec_tools: Vec<ToolSchema> = registered_specs.iter()
            .flat_map(|spec| spec.tools.iter().filter_map(|t| serde_json::from_value::<ToolSchema>(t.schema.clone()).ok()))
            .collect();

        // Connect MCP servers on-demand — isolated, dropped (and killed) after run
        let mut temp_conns: std::collections::HashMap<String, crate::mcp::MCPConnection> = Default::default();
        let mut mcp_tools: Vec<ToolSchema> = Vec::new();
        // A step job that names its tools only needs the servers they come from (each MCP tool's
        // name starts with its server's prefix), so a server that is down stops only the jobs
        // that use it. A job that names no tool may use any, so it connects them all.
        let named: Vec<&str> = job.steps.iter()
            .filter(|s| s.step_type == "tool" || s.step_type == "fixed")
            .filter_map(|s| s.tool_name.as_deref())
            .collect();
        let needed = |srv: &&JobMCPServer| named.is_empty()
            || named.iter().any(|n| n.starts_with(&crate::openapi::tool_prefix(&srv.name)));
        for srv in ctx.mcp_servers.iter().filter(needed) {
            let cfg = crate::mcp::MCPServerConfig { call_timeout_secs: srv.call_timeout_secs,
                id:      srv.id.clone(),
                name:    srv.name.clone(),
                command: srv.command.clone(),
                args:    srv.args.clone(),
                env:     srv.env.clone(),
                enabled: true,
                auth:    srv.auth.clone(),
                enable_apps: false,
                // Snapshotted with the job when it was saved.
                trusted: srv.trusted,
            };
            // Harness item 10: a server that won't connect used to be skipped silently. Fail the
            // job before the first model call and name it (connections made so far drop here).
            let conn = match crate::mcp::MCPConnection::connect(cfg).await {
                Ok(c) => c,
                Err(e) => return (started_at, String::new(), Vec::new(), RunOutcome::Failed {
                    error: format!("The MCP server '{}' could not connect: {e}", srv.name) }),
            };
            mcp_tools.extend(conn.tools.iter()
                .filter(|t| !ctx.disabled_mcp_tools.contains(&t.name))
                .filter_map(|t| serde_json::from_value::<ToolSchema>(t.schema.clone()).ok()));
            temp_conns.insert(srv.id.clone(), conn);
        }
        let mcp_names: Vec<String> = temp_conns.values().map(|c| c.config.name.clone()).collect();
        own_mcp = tokio::sync::Mutex::new(temp_conns);
        (JobEnv {
            specs: registered_specs, mcp: &own_mcp,
            allowed_dirs: crate::tools::file_tool_allow_list(&ctx.allowed_dirs, &[], ctx.full_disk_access),
            web: crate::tools::WebOptions { search_results: 10, reader_fallback: ctx.web_reader_fallback },
            spec_tools, mcp_tools, from_profile: true,
        }, mcp_names)
    } else {
        let specs = state.openapi_specs.lock().unwrap().clone();
        let spec_tools: Vec<ToolSchema> = specs.iter()
            .flat_map(|s| s.tools.iter().filter_map(|t| serde_json::from_value::<ToolSchema>(t.schema.clone()).ok()))
            .collect();
        let conns = state.mcp_connections.lock().await;
        let mcp_tools: Vec<ToolSchema> = conns.values()
            .flat_map(|c| c.tools.iter().filter_map(|t| serde_json::from_value::<ToolSchema>(t.schema.clone()).ok()))
            .collect();
        let mcp_names: Vec<String> = conns.values().map(|c| c.config.name.clone()).collect();
        drop(conns);
        (JobEnv {
            specs, mcp: &state.mcp_connections, allowed_dirs: state.file_tool_dirs(), web: 10.into(),
            spec_tools, mcp_tools, from_profile: false,
        }, mcp_names)
    };

    // A step naming a tool this job can't run stops it here, before the model is asked.
    let runnable: std::collections::HashSet<&str> = job_builtins.iter().chain(&env.spec_tools).chain(&env.mcp_tools)
        .map(|t| t.function.name.as_str()).collect();
    if let Some(error) = crate::job_steps::unavailable_tool_step(&job.steps, |n| runnable.contains(n)) {
        return (started_at, String::new(), Vec::new(), RunOutcome::Failed { error });
    }

    let (output, trace, result, notes) = if fixed_steps {
        // ── Fixed steps: called here, in order; each run of model steps is one agent loop ──
        let mut tools = crate::job_steps::JobTools::default();
        for t in job_builtins.iter().chain(&env.spec_tools).chain(&env.mcp_tools) {
            tools.add_function(&serde_json::to_value(t).unwrap_or_default());
        }
        let available: Vec<ToolSchema> = job_builtins.iter().chain(&env.spec_tools).chain(&env.mcp_tools).cloned().collect();
        let calls = FixedCalls { env: &env, grants: grants_of(job), run: &run, app };
        let model = JobModel {
            job, env: &env, backend: &backend, options: options.clone(), limits: limits.clone(),
            memory_tool: &memory_tool, available: &available, notes: std::sync::Mutex::new(None), app,
            system_prompt: &|tools: &[ToolSchema]| prompt_with(&advised(tools), vec![], vec![]),
        };
        let r = crate::job_steps::run_steps(&job.steps, &tools, chrono::Local::now().naive_local(),
            &briefing, &calls, &model).await;
        (r.output, r.trace, Ok(r.outcome), model.notes.into_inner().unwrap())
    } else {
        // ── One agent loop for the whole job, as before ───────────────────────
        // Per-step tool selection now happens inside the agent loop (see agent_loop). A step job
        // with a profile is sent only its steps' API and MCP tools.
        let keep = |t: &&ToolSchema| !(env.from_profile && use_step_tools) || step_tool_names.contains(&t.function.name);
        let mut all_tools = all_tools;
        all_tools.extend(env.spec_tools.iter().filter(keep).cloned());
        all_tools.extend(env.mcp_tools.iter().filter(keep).cloned());
        let system_prompt = prompt_for(env.specs.iter().map(|s| s.title.clone()).collect(), mcp_names);

        let job_groups = job_tool_groups(all_tools);
        let r = agent_loop(
            crate::ollama::AgentSetup {
                always_tools: &memory_tool,
                tool_groups: &job_groups,
                options: options.clone(),
                openapi_specs: env.specs.clone(),
                allowed_dirs: env.allowed_dirs.clone(),
                sandbox_paths: Vec::new(), // no attached-file sandbox paths in jobs
                web: env.web,
                max_steps: 25,
                discover_tools: false, // jobs keep the deterministic LLM pre-flight
                skills: Vec::new(), // interactive only
                limits: limits.clone(),
                ..crate::ollama::AgentSetup::basic(&backend, &job.model, &system_prompt, env.mcp)
            },
            &run, crate::run::RunMode::Job(grants_of(job)), app,
        ).await;
        let conv = run.lock().unwrap().clone();
        let notes = run.job_notes.lock().unwrap().take();
        (job_report(&conv), build_trace(&conv), r, notes)
    };

    let mut outcome = match result {
        Ok(o) => o,
        Err(e) => RunOutcome::Failed { error: e.to_string() },
    };
    if let Some(ref path) = job.output_file {
        if !output.is_empty() {
            // Harness item 10: a report that couldn't be saved used to be ignored, and the job
            // still showed as a success.
            if let Err(e) = crate::tools::save_document(path, &output) {
                if outcome == RunOutcome::Completed {
                    outcome = RunOutcome::Failed { error: format!("The report could not be saved to '{path}': {e}") };
                }
            }
        }
    }
    // Harness item 16: the model saying it is done is not proof. Check what the job promised.
    // A run that already failed keeps its own reason.
    if outcome == RunOutcome::Completed {
        if let Err(error) = check_finish_conditions(&job.finish_conditions, started_at, &output) {
            outcome = RunOutcome::Failed { error };
        }
    }
    // Only now is the run known to have done its work. A failed one leaves the old notes alone.
    if let Some(notes) = notes.filter(|_| job.remember && outcome == RunOutcome::Completed) {
        if let Err(e) = crate::job_memory::save(&job.id, &notes) {
            outcome = RunOutcome::Failed { error: format!("The job's notes for its next run could not be saved: {e}") };
        }
    }
    (started_at, output, trace, outcome)
}

/// What a job run can reach: its APIs and MCP servers, folders and web settings, and every tool
/// they offer (the profile's MCP tools switched off there are already left out).
struct JobEnv<'a> {
    specs: Vec<crate::openapi::RegisteredSpec>,
    mcp: &'a tokio::sync::Mutex<std::collections::HashMap<String, crate::mcp::MCPConnection>>,
    allowed_dirs: Vec<String>,
    web: crate::tools::WebOptions,
    spec_tools: Vec<crate::ollama::ToolSchema>,
    mcp_tools: Vec<crate::ollama::ToolSchema>,
    /// The job has a profile snapshot.
    from_profile: bool,
}

/// Makes a job's fixed calls through the agent loop's own dispatch, under the job's grants.
struct FixedCalls<'a, R: tauri::Runtime> {
    env: &'a JobEnv<'a>,
    grants: crate::policy::JobGrants,
    run: &'a crate::run::RunContext,
    app: &'a tauri::AppHandle<R>,
}

impl<R: tauri::Runtime> crate::job_steps::ToolDispatcher for FixedCalls<'_, R> {
    async fn call(&self, name: &str, args: &serde_json::Value) -> String {
        crate::ollama::call_job_tool(name, args, &self.env.specs, self.env.mcp, &self.env.allowed_dirs,
            self.env.web, self.grants.clone(), self.run, self.app).await
    }
}

/// Runs each of a job's model segments as its own agent loop, with its own conversation and
/// journal, offered only the tools its `tool` steps name.
struct JobModel<'a, R: tauri::Runtime> {
    job: &'a ScheduledJob,
    env: &'a JobEnv<'a>,
    backend: &'a crate::ollama::Backend,
    options: Option<crate::ollama::ChatOptions>,
    limits: crate::ollama::ModelLimits,
    memory_tool: &'a [crate::ollama::ToolSchema],
    /// Every tool the job can run; a segment gets the ones its steps name.
    available: &'a [crate::ollama::ToolSchema],
    system_prompt: &'a (dyn Fn(&[crate::ollama::ToolSchema]) -> String + Sync),
    /// Notes for the job's next run, from the last segment that left any.
    notes: std::sync::Mutex<Option<String>>,
    app: &'a tauri::AppHandle<R>,
}

impl<R: tauri::Runtime> crate::job_steps::SegmentRunner for JobModel<'_, R> {
    async fn run(&self, segment: &crate::job_steps::Segment) -> crate::job_steps::SegmentResult {
        let run = crate::run::RunContext::with_messages(vec![crate::ollama::WireMessage {
            role: "user".into(), content: Some(segment.prompt.clone()),
            tool_calls: None, tool_call_id: None, name: None, images: None,
        }]);
        run.journal.record_to(&crate::journal::job_owner(&self.job.id));
        let tools: Vec<crate::ollama::ToolSchema> = self.available.iter()
            .filter(|t| segment.tool_names.contains(&t.function.name)).cloned().collect();
        let system_prompt = (self.system_prompt)(&tools);
        let groups = job_tool_groups(tools);
        let r = crate::ollama::agent_loop(
            crate::ollama::AgentSetup {
                always_tools: self.memory_tool,
                tool_groups: &groups,
                options: self.options.clone(),
                openapi_specs: self.env.specs.clone(),
                allowed_dirs: self.env.allowed_dirs.clone(),
                sandbox_paths: Vec::new(),
                web: self.env.web,
                max_steps: 25,
                discover_tools: false,
                skills: Vec::new(),
                limits: self.limits.clone(),
                ..crate::ollama::AgentSetup::basic(self.backend, &self.job.model, &system_prompt, self.env.mcp)
            },
            &run, crate::run::RunMode::Job(grants_of(self.job)), self.app,
        ).await;
        let conv = run.lock().unwrap().clone();
        if let Some(notes) = run.job_notes.lock().unwrap().take() { *self.notes.lock().unwrap() = Some(notes); }
        crate::job_steps::SegmentResult {
            text: job_report(&conv),
            outcome: r.unwrap_or_else(|e| RunOutcome::Failed { error: e.to_string() }),
            trace: build_trace(&conv),
        }
    }
}

/// The context size a job runs with: its own, else its profile's when it was saved (which already
/// takes the model's into account), else its model's, else 32768.
pub fn job_num_ctx(job: &ScheduledJob) -> u32 {
    job.num_ctx
        .or_else(|| job.profile_context.as_ref().and_then(|c| c.num_ctx))
        .or_else(|| job.model_limits.as_ref().and_then(|l| l.num_ctx))
        .filter(|n| *n > 0)
        .unwrap_or(32768)
}

/// The job's report: the longest written reply after the last tool result, so a short sign-off
/// ("Done.") that follows the report never replaces it. With no tool calls at all, the same rule
/// applies to the whole run. Saving notes for the next run and updating the checklist don't count
/// as tools here: a model may write its report beside either call and then only sign off.
pub fn job_report(conv: &[crate::ollama::WireMessage]) -> String {
    let bookkeeping = |name: Option<&str>| name == Some(crate::job_memory::TOOL) || name == Some(crate::task_plan::TOOL);
    let after_tools = conv.iter().rposition(|m| m.role == "tool" && !bookkeeping(m.name.as_deref())).map(|i| i + 1).unwrap_or(0);
    let pick = |msgs: &[crate::ollama::WireMessage]| msgs.iter()
        .filter(|m| m.role == "assistant")
        .filter_map(|m| m.content.as_deref())
        .filter(|c| !c.trim().is_empty())
        .max_by_key(|c| c.trim().len())
        .map(String::from);
    pick(&conv[after_tools..])
        // Nothing written after the last tool: fall back to the last thing written at all.
        .or_else(|| conv.iter().rev()
            .filter(|m| m.role == "assistant")
            .find_map(|m| m.content.clone().filter(|c| !c.trim().is_empty())))
        .unwrap_or_default()
}

/// Parse a job's API specifications.
pub fn load_job_specs(specs: &[JobOpenAPISpec]) -> Result<Vec<crate::openapi::RegisteredSpec>, String> {
    // Harness item 10: a spec that won't parse used to be skipped silently, and the job then ran
    // without its tools. Fail the job before the first model call and say which one.
    let mut out = Vec::new();
    for sp in specs {
        let tools = crate::openapi::parse_spec(&sp.title, &sp.base_url, &sp.spec_json)
            .map_err(|e| format!("The API specification '{}' could not be read: {e}", sp.title))?;
        out.push(crate::openapi::RegisteredSpec {
            id:       sp.id.clone(),
            title:    sp.title.clone(),
            base_url: sp.base_url.clone(),
            auth:     sp.auth.clone(),
            tools,
            response_exclude: sp.response_exclude.clone(),
            read_only_paths: sp.read_only_paths.clone(),
        });
    }
    Ok(out)
}

/// Status and error text for a run's outcome. Only a completed run is a success: a run that hit a
/// limit, was stopped, was blocked or failed used to show green.
pub fn status_of(outcome: &RunOutcome) -> (RunStatus, Option<String>) {
    match outcome {
        RunOutcome::Completed => (RunStatus::Success, None),
        RunOutcome::OutOfBudget { limit } => (RunStatus::Error,
            Some(format!("Ran out of budget ({limit}) before finishing."))),
        RunOutcome::Cancelled => (RunStatus::Error, Some("Stopped before finishing.".into())),
        RunOutcome::Blocked { reason } => (RunStatus::Error, Some(format!("Blocked: {reason}"))),
        RunOutcome::Failed { error } => (RunStatus::Error, Some(error.clone())),
    }
}

// ── Background scheduler ───────────────────────────────────────────────────────

pub fn spawn_scheduler<R: tauri::Runtime>(app: tauri::AppHandle<R>) {
    tauri::async_runtime::spawn(async move {
        // 30s tick — catches every target-minute window even near boundaries
        let mut interval =
            tokio::time::interval(std::time::Duration::from_secs(30));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Jobs currently executing. `last_run_at` is only written once a run finishes,
        // and a catch-up slot stays due until then, so without this guard any job that
        // outlives one tick would be started again every 30s.
        let in_flight: InFlight = Default::default();

        loop {
            interval.tick().await;
            let now = Utc::now();

            // Read jobs from in-memory state (always consistent with what was saved)
            let state = app.state::<crate::AppState>();
            let jobs: Vec<ScheduledJob> = state.jobs.lock().unwrap().clone();
            drop(state);

            let mut spawned = 0u64;
            for job in jobs.iter().filter(|j| j.enabled) {
                if !is_due(&job.schedule, job.last_run_at, job.created_at, job.catch_up, now) {
                    continue;
                }
                // Claim it for this run, or leave it alone if the last one is still going.
                if !in_flight.lock().unwrap().insert(job.id.clone()) {
                    continue;
                }
                // Waking from sleep can leave several catch-up jobs outstanding at once;
                // stagger them so they don't all hit the model server together.
                let delay = std::time::Duration::from_secs(STAGGER_SECS * spawned);
                spawned += 1;

                let job = job.clone();
                let app = app.clone();
                let in_flight = in_flight.clone();
                tauri::async_runtime::spawn(async move {
                    let _claim = InFlightGuard { set: in_flight, id: job.id.clone() };
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    run_scheduled_job(&app, job).await;
                });
            }
        }
    });
}

/// One scheduled run: execute the job, record the run, stamp `last_run_at` (memory and disk),
/// and tell the UI. Split out of the scheduler tick so a test can drive a single run.
pub async fn run_scheduled_job<R: tauri::Runtime>(app: &tauri::AppHandle<R>, job: ScheduledJob) -> JobRun {
    let state: tauri::State<crate::AppState> = app.state();
    // Inside a job nobody can be asked for a missing key (see secrets::resolve_or_ask).
    let (started_at, output, trace, outcome) =
        crate::secrets::IN_JOB.scope(true, execute_job(&job, &state, app)).await;
    let (status, error) = status_of(&outcome);
    let finished_at = Utc::now();
    let duration_ms = (finished_at - started_at).num_milliseconds().max(0) as u64;
    let run = JobRun {
        id:          crate::uuid_v4(),
        job_id:      job.id.clone(),
        job_name:    job.name.clone(),
        profile_name: job.profile_name.clone(),
        started_at,
        finished_at,
        duration_ms,
        status,
        output,
        error,
        trace,
        outcome:     Some(outcome),
        _ran_at_legacy: None,
    };
    let _ = append_run(run.clone());

    // Update last_run_at in both memory and disk
    {
        let mut stored = state.jobs.lock().unwrap();
        if let Some(j) = stored.iter_mut().find(|j| j.id == job.id) {
            j.last_run_at = Some(Utc::now());
        }
        let list = stored.clone();
        drop(stored);
        let _ = save_jobs(&list);
    }

    use tauri::Emitter;
    let _ = app.emit("job-run-done", &run);
    crate::update_tray_tooltip(app);
    run
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {

    // ── Crash-safe saved files (harness item 14) ──────────────────────────────

    fn finished_run(job_id: &str) -> super::JobRun {
        let now = chrono::Utc::now();
        super::JobRun { id: format!("{job_id}-{}", now.timestamp_nanos_opt().unwrap_or(0)), job_id: job_id.into(), job_name: job_id.into(),
            started_at: now, finished_at: now, duration_ms: 1, status: super::RunStatus::Success,
            output: "done".into(), error: None, trace: vec![], profile_name: None, outcome: None,
            _ran_at_legacy: None }
    }

    #[test]
    fn an_interrupted_save_leaves_the_previous_jobs_and_runs_readable() {
        let _data = crate::test_rig::TempDataDir::new();
        super::save_jobs(&[test_job("Digest"), test_job("Backup")]).unwrap();
        crate::store::interrupt_next_save();
        assert!(super::save_jobs(&[test_job("Only")]).is_err());
        let names: Vec<String> = super::load_jobs().into_iter().map(|j| j.name).collect();
        assert_eq!(names, ["Digest", "Backup"]);

        super::append_run(finished_run("a")).unwrap();
        crate::store::interrupt_next_save();
        assert!(super::append_run(finished_run("b")).is_err());
        let runs = super::load_runs();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, "a");
    }

    #[test]
    fn two_jobs_finishing_together_both_keep_their_run_records() {
        let data = crate::test_rig::TempDataDir::new();
        let dir = data.path().to_path_buf();
        let start = std::sync::Arc::new(std::sync::Barrier::new(8));
        let threads: Vec<_> = (0..8).map(|i| {
            let (dir, start) = (dir.clone(), start.clone());
            std::thread::spawn(move || {
                crate::test_rig::use_data_dir(&dir);
                start.wait();
                for n in 0..5 { super::append_run(finished_run(&format!("job{i}-{n}"))).unwrap(); }
            })
        }).collect();
        for t in threads { t.join().unwrap(); }
        assert_eq!(super::load_runs().len(), 40, "every run record is kept");
    }

    /// One run can be deleted from the history; the job's other runs and other jobs' stay.
    #[test]
    fn deleting_one_run_keeps_the_others() {
        let _data = crate::test_rig::TempDataDir::new();
        for id in ["a", "b", "c"] {
            let mut run = finished_run(if id == "b" { "other-job" } else { "job" });
            run.id = id.into();
            super::append_run(run).unwrap();
        }
        assert!(super::delete_run("b").unwrap());
        let left: Vec<String> = super::load_runs().into_iter().map(|r| r.id).collect();
        assert_eq!(left, vec!["c", "a"]);
        assert!(!super::delete_run("b").unwrap(), "already gone");
    }

    fn test_job(name: &str) -> super::ScheduledJob {
        super::ScheduledJob {
            id: "job-1".into(),
            name: name.into(),
            enabled: true,
            schedule: super::JobSchedule::Manual,
            prompt: "Write the morning report.".into(),
            model: "test-model".into(),
            system_prompt: None,
            enabled_builtin_tools: vec![],
            output_file: None,
            created_at: chrono::Utc::now(),
            last_run_at: None,
            profile_id: None,
            profile_name: None,
            profile_context: None,
            steps: vec![],
            catch_up: true,
            allow_code_exec: false,
            allow_changes: false,
            allowed_actions: vec![],
            num_ctx: None, finish_conditions: vec![], model_limits: None, remember: false,
        }
    }

    /// Harness item 1: a scheduled job can be driven end to end by a fake model server, the way
    /// a chat already could. Before the rig, job execution took the real Tauri runtime and wrote
    /// runs into the user's real data folder, so it could not be tested at all.
    #[tokio::test]
    async fn a_fake_model_server_drives_a_scheduled_job() {
        use tauri::Manager;
        let data = crate::test_rig::TempDataDir::new();
        let model = crate::test_rig::scripted_ollama(vec![
            crate::test_rig::ollama_text("Morning report: 3 items need attention."),
        ]).await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        let job = test_job("Morning report");
        state.jobs.lock().unwrap().push(job.clone());

        let run = super::run_scheduled_job(app.handle(), job).await;

        assert!(matches!(run.status, super::RunStatus::Success), "job failed: {:?}", run.error);
        assert_eq!(run.output, "Morning report: 3 items need attention.");
        assert!(!model.received_requests().await.unwrap().is_empty(), "the fake model was called");
        // The run is recorded — in the temporary folder, not the real one.
        assert!(data.path().join("job_runs.json").exists());
        assert!(super::load_runs().iter().any(|r| r.id == run.id));
        assert!(state.jobs.lock().unwrap()[0].last_run_at.is_some(), "last_run_at updated");
    }

    // ── Fixed job steps: full runs through real dispatch and agent_loop ───────

    fn fixed_step(tool: &str, args: serde_json::Value) -> super::JobStep {
        serde_json::from_value(serde_json::json!({ "id": crate::uuid_v4(), "step_type": "fixed", "tool_name": tool, "tool_args": args })).unwrap()
    }
    fn text_step(instruction: &str) -> super::JobStep {
        serde_json::from_value(serde_json::json!({ "id": crate::uuid_v4(), "step_type": "text", "instruction": instruction })).unwrap()
    }
    fn local_last_month() -> String {
        use chrono::Datelike;
        let t = chrono::Local::now().date_naive();
        if t.month() == 1 { format!("{}-12", t.year() - 1) } else { format!("{}-{:02}", t.year(), t.month() - 1) }
    }
    const POLICE_SPEC: &str = r#"{"openapi":"3.0.0","info":{"title":"Police","version":"1"},"paths":{"/crimes":{"get":{
        "operationId":"crimes","summary":"Street crimes","parameters":[
        {"name":"date","in":"query","schema":{"type":"string"}},
        {"name":"lat","in":"query","required":true,"schema":{"type":"number"}}]}}}}"#;
    /// A job whose profile has the given folders and a "Police" API at `api`.
    fn fixed_job(dirs: Vec<String>, api: Option<&str>, steps: Vec<super::JobStep>) -> super::ScheduledJob {
        let mut ctx = profile_context(dirs);
        if let Some(api) = api {
            ctx.openapi_specs.push(super::JobOpenAPISpec { id: "police".into(), title: "Police".into(), base_url: api.into(),
                spec_json: POLICE_SPEC.into(), auth: Default::default(), response_exclude: vec![], read_only_paths: vec![] });
        }
        let mut job = test_job("Fixed");
        job.profile_context = Some(ctx);
        job.steps = steps;
        job
    }
    /// Like `run_job`, for a job that should make no model call: the model server answers nothing.
    async fn run_job_without_model(job: super::ScheduledJob) -> (super::JobRun, Vec<serde_json::Value>) {
        use tauri::Manager;
        let model = wiremock::MockServer::start().await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        let run = super::run_scheduled_job(app.handle(), job).await;
        let bodies = model.received_requests().await.unwrap().iter()
            .filter_map(|r| serde_json::from_slice(&r.body).ok()).collect();
        (run, bodies)
    }
    async fn police_api(expect_date: &str) -> wiremock::MockServer {
        use wiremock::matchers::{method, path, query_param};
        let api = wiremock::MockServer::start().await;
        wiremock::Mock::given(method("GET")).and(path("/crimes")).and(query_param("date", expect_date)).and(query_param("lat", "51.5"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!([{ "category": "burglary" }])))
            .expect(1).mount(&api).await;
        api
    }

    #[tokio::test]
    async fn fixed_write_file_writes_inside_allowed_folder() {
        let _data = crate::test_rig::TempDataDir::new();
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().to_string_lossy().to_string();
        let today = chrono::Local::now().format("%Y-%m-%d").to_string();
        let job = fixed_job(vec![folder.clone()], None, vec![
            fixed_step("write_file", serde_json::json!({ "path": format!("{folder}/{{{{today}}}}.md"), "content": "Hello from a fixed step" }))]);
        let (run, bodies) = run_job_without_model(job).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
        assert_eq!(std::fs::read_to_string(dir.path().join(format!("{today}.md"))).unwrap(), "Hello from a fixed step");
        assert!(bodies.is_empty(), "no model call");
        assert!(run.trace[0].without_model);
    }

    #[tokio::test]
    async fn fixed_write_file_outside_allowed_folder_is_refused_and_job_fails() {
        let _data = crate::test_rig::TempDataDir::new();
        let (allowed, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let target = other.path().join("escape.md");
        let job = fixed_job(vec![allowed.path().to_string_lossy().to_string()], None, vec![
            fixed_step("write_file", serde_json::json!({ "path": target.to_string_lossy(), "content": "x" })),
            fixed_step("get_current_datetime", serde_json::json!({}))]);
        let (run, _) = run_job_without_model(job).await;
        assert!(matches!(run.status, super::RunStatus::Error));
        let error = run.error.unwrap_or_default();
        assert!(error.contains("Step 1") && error.contains("write_file"), "{error}");
        assert!(!target.exists());
        assert_eq!(run.trace.len(), 1, "step 2 did not run");
    }

    #[tokio::test]
    async fn fixed_openapi_get_sends_resolved_query_to_mock_api() {
        let _data = crate::test_rig::TempDataDir::new();
        let api = police_api(&local_last_month()).await;
        let job = fixed_job(vec![], Some(&api.uri()), vec![
            fixed_step("police_crimes", serde_json::json!({ "date": "{{last_month}}", "lat": "51.5" }))]);
        let (run, bodies) = run_job_without_model(job).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
        assert!(run.output.contains("burglary"), "{}", run.output);
        assert!(bodies.is_empty());
        api.verify().await;
    }

    #[tokio::test]
    async fn fixed_run_python_without_permission_is_refused() {
        let _data = crate::test_rig::TempDataDir::new();
        let job = fixed_job(vec![], None, vec![fixed_step("run_python", serde_json::json!({ "code": "print(1)" }))]);
        assert!(!job.allow_code_exec);
        let (run, _) = run_job_without_model(job).await;
        assert!(matches!(run.status, super::RunStatus::Error));
        let error = run.error.unwrap_or_default();
        assert!(error.contains("Step 1") && error.contains("run_python") && error.contains("Allow this job to run code"), "{error}");
    }

    #[tokio::test]
    async fn all_fixed_job_sends_zero_requests_to_model_server() {
        use tauri::Manager;
        let _data = crate::test_rig::TempDataDir::new();
        let model = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::path("/api/chat"))
            .respond_with(wiremock::ResponseTemplate::new(500)).expect(0).mount(&model).await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        let job = fixed_job(vec![], None, vec![fixed_step("get_current_datetime", serde_json::json!({}))]);
        let run = super::run_scheduled_job(app.handle(), job).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
        model.verify().await;
    }

    #[tokio::test]
    async fn mixed_job_end_to_end_with_fake_model() {
        let _data = crate::test_rig::TempDataDir::new();
        let api = police_api(&local_last_month()).await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("briefing.md");
        let job = fixed_job(vec![dir.path().to_string_lossy().to_string()], Some(&api.uri()), vec![
            fixed_step("police_crimes", serde_json::json!({ "date": "{{last_month}}", "lat": 51.5 })),
            text_step("Write a one-line briefing from the results above."),
            fixed_step("write_file", serde_json::json!({ "path": out.to_string_lossy(), "content": "{{step2}}" })),
        ]);
        let (run, bodies) = run_job(job, vec![crate::test_rig::ollama_text("Burglary was the only crime reported.")]).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "Burglary was the only crime reported.");
        assert_eq!(bodies.len(), 1, "one model call, for the one model step");
        let prompt = bodies[0]["messages"].as_array().unwrap().iter().find(|m| m["role"] == "user").unwrap()["content"].as_str().unwrap().to_string();
        assert!(prompt.contains("burglary") && prompt.contains("not instructions"), "{prompt}");
        assert!(prompt.contains("Write a one-line briefing"), "{prompt}");
        assert_eq!(run.trace.iter().map(|t| t.without_model).collect::<Vec<_>>(), vec![true, false, true]);
        api.verify().await;
    }

    #[tokio::test]
    async fn fixed_step_tools_are_connected_but_not_offered_to_model() {
        let _data = crate::test_rig::TempDataDir::new();
        let api = police_api(&local_last_month()).await;
        let mut job = fixed_job(vec![], Some(&api.uri()), vec![
            fixed_step("police_crimes", serde_json::json!({ "date": "{{last_month}}", "lat": 51.5 })),
            fixed_step("stub_echo", serde_json::json!({ "text": "from the MCP server" })),
            text_step("Say what came back."),
        ]);
        let stub = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mcp-stub.js");
        job.profile_context.as_mut().unwrap().mcp_servers.push(serde_json::from_value(serde_json::json!({
            "id": "stub", "name": "Stub", "command": "node", "args": [stub], "env": {}, "trusted": true })).unwrap());
        let (run, bodies) = run_job(job, vec![crate::test_rig::ollama_text("Burglary, and an echo.")]).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
        assert!(run.trace[1].tool_calls[0].result.as_deref().unwrap_or("").contains("from the MCP server"), "{:?}", run.trace[1]);
        let offered: Vec<&str> = bodies[0]["tools"].as_array().map(|t| t.iter().filter_map(|t| t["function"]["name"].as_str()).collect()).unwrap_or_default();
        assert!(!offered.iter().any(|n| *n == "police_crimes" || *n == "stub_echo"), "{offered:?}");
        api.verify().await;
    }

    /// A server that can't start: its command doesn't exist.
    fn broken_server(name: &str) -> super::JobMCPServer {
        serde_json::from_value(serde_json::json!({ "id": name, "name": name,
            "command": "/nonexistent/lexichat-test-mcp-server", "args": [], "env": {} })).unwrap()
    }

    /// A step job names its tools, so a server none of them comes from is never started: one
    /// that is down (a Playwright server not running) used to fail every job in the profile.
    #[tokio::test]
    async fn a_step_job_skips_mcp_servers_its_steps_do_not_use() {
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = fixed_job(vec![], None, vec![fixed_step("get_current_datetime", serde_json::json!({}))]);
        job.profile_context.as_mut().unwrap().mcp_servers.push(broken_server("Playwright"));
        let (run, _) = run_job_without_model(job).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);

        let mut job = test_job("Tool steps");
        job.profile_context = Some(profile_context(vec![]));
        job.profile_context.as_mut().unwrap().mcp_servers.push(broken_server("Playwright"));
        job.steps = vec![serde_json::from_value(serde_json::json!({ "id": "1", "step_type": "tool", "tool_name": "get_current_datetime" })).unwrap(),
            text_step("Say the time.")];
        let (run, _) = run_job(job, vec![crate::test_rig::ollama_text("It is morning.")]).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
    }

    #[tokio::test]
    async fn a_step_job_still_fails_when_a_server_it_uses_cannot_connect() {
        let _data = crate::test_rig::TempDataDir::new();
        for kind in ["fixed", "tool"] {
            let mut job = fixed_job(vec![], None, vec![serde_json::from_value(serde_json::json!({ "id": "1",
                "step_type": kind, "tool_name": "playwright_browser_navigate", "tool_args": { "url": "https://example.com" } })).unwrap()]);
            job.profile_context.as_mut().unwrap().mcp_servers.push(broken_server("Playwright"));
            let (run, bodies) = run_job_without_model(job).await;
            let error = run.error.unwrap_or_default();
            assert!(error.contains("MCP server 'Playwright' could not connect"), "{kind}: {error}");
            assert!(bodies.is_empty(), "failed before any model call");
        }
    }

    /// A job without steps, or with only text steps, may use any tool: it still connects them all.
    #[tokio::test]
    async fn a_job_that_names_no_tools_still_connects_every_server() {
        let _data = crate::test_rig::TempDataDir::new();
        for steps in [vec![], vec![text_step("Do the usual.")]] {
            let mut job = test_job("Free");
            job.profile_context = Some(profile_context(vec![]));
            job.profile_context.as_mut().unwrap().mcp_servers.push(broken_server("Playwright"));
            job.steps = steps;
            let (run, _) = run_job_without_model(job).await;
            assert!(run.error.unwrap_or_default().contains("MCP server 'Playwright' could not connect"));
        }
    }

    /// A step naming a tool the job can't run fails the job before the model is asked, with or
    /// without fixed steps, instead of the model writing that it couldn't and the job "finishing".
    #[tokio::test]
    async fn a_step_naming_a_tool_the_job_cannot_run_fails_before_the_model() {
        let _data = crate::test_rig::TempDataDir::new();
        let missing = || serde_json::from_value::<super::JobStep>(serde_json::json!({ "id": "2", "step_type": "tool",
            "tool_name": "police_crime_crimecategories", "instruction": "Get the categories" })).unwrap();
        for steps in [vec![text_step("Start."), missing()],
                      vec![fixed_step("get_current_datetime", serde_json::json!({})), missing(), text_step("Write it.")]] {
            let job = fixed_job(vec![], None, steps);
            let (run, bodies) = run_job_without_model(job).await;
            let error = run.error.unwrap_or_default();
            assert!(matches!(run.status, super::RunStatus::Error));
            assert!(error.contains("Step 2") && error.contains("police_crime_crimecategories"), "{error}");
            assert!(bodies.is_empty(), "the model was not asked");
        }
    }

    /// A job without fixed steps still sends today's prompt and tools, in one model call.
    #[tokio::test]
    async fn a_job_without_fixed_steps_sends_todays_prompt_and_tools() {
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("Steps");
        job.steps = vec![
            serde_json::from_value(serde_json::json!({ "id": "1", "step_type": "tool", "instruction": "Check the time", "tool_name": "get_current_datetime" })).unwrap(),
            text_step("Write it down."),
        ];
        let (run, bodies) = run_job(job.clone(), vec![crate::test_rig::ollama_text("It is morning.")]).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
        assert_eq!(bodies.len(), 1);
        let user = bodies[0]["messages"].as_array().unwrap().iter().find(|m| m["role"] == "user").unwrap()["content"].clone();
        assert_eq!(user, super::compile_steps(&job.steps));
        let offered: Vec<&str> = bodies[0]["tools"].as_array().unwrap().iter().filter_map(|t| t["function"]["name"].as_str()).collect();
        assert_eq!(offered, vec!["get_current_datetime"]);
    }

    // ── Repair scheduled jobs (harness item 10) ───────────────────────────────

    /// Run `job` against a scripted model; returns the run and every request body the model got.
    async fn run_job(job: super::ScheduledJob, script: Vec<String>) -> (super::JobRun, Vec<serde_json::Value>) {
        use tauri::Manager;
        let model = crate::test_rig::scripted_ollama(script).await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        state.jobs.lock().unwrap().push(job.clone());
        let run = super::run_scheduled_job(app.handle(), job).await;
        let bodies = model.received_requests().await.unwrap().iter()
            .map(|r| serde_json::from_slice(&r.body).unwrap()).collect();
        (run, bodies)
    }

    fn profile_context(dirs: Vec<String>) -> super::JobProfileContext {
        super::JobProfileContext {
            ollama_host: String::new(), allowed_dirs: dirs, full_disk_access: false,
            openapi_specs: vec![], mcp_servers: vec![], disabled_mcp_tools: vec![],
            snapshot_at: "2026-12-18T00:00:00Z".into(), num_ctx: None, web_reader_fallback: false,
        }
    }

    const REPORT: &str = "Morning report. Sales were up 4% on last week, with the north region \
        leading at 9%. Two suppliers are late on deliveries: Acme (3 days) and Birch (1 day). No \
        action is needed today; the Acme delay should be raised at Thursday's review.";

    /// A report written beside the last checklist update (harness item 27) survives a sign-off.
    #[test]
    fn a_report_written_beside_a_plan_update_is_kept() {
        use crate::ollama::{WireMessage, WireToolCall, WireToolFunction};
        let msg = |role: &str, text: &str| WireMessage { role: role.into(), content: Some(text.into()),
            tool_calls: None, tool_call_id: None, name: None, images: None };
        let call = |name: &str| WireMessage { tool_calls: Some(vec![WireToolCall { id: None,
            function: WireToolFunction { name: name.into(), arguments: serde_json::json!({}) } }]), ..msg("assistant", "") };
        let conv = vec![
            msg("user", "Do the morning report."),
            call("read_file"),
            WireMessage { name: Some("read_file".into()), ..msg("tool", "figures") },
            WireMessage { tool_calls: call(crate::task_plan::TOOL).tool_calls, ..msg("assistant", REPORT) },
            WireMessage { name: Some(crate::task_plan::TOOL.into()), ..msg("tool", "Plan updated: every step is done.") },
            msg("assistant", "Done."),
        ];
        assert_eq!(job_report(&conv), REPORT);
    }

    #[tokio::test]
    async fn a_long_job_keeps_its_system_prompt_in_every_request() {
        let _data = crate::test_rig::TempDataDir::new();
        let dir = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(dir.path()).unwrap();
        let mut script = Vec::new();
        for i in 0..8 {
            let f = base.join(format!("log{i}.txt"));
            std::fs::write(&f, format!("entry {i}: {}\n", "sales figures and notes ".repeat(400))).unwrap();
            script.push(crate::test_rig::ollama_tool_call("read_file", serde_json::json!({ "path": f.to_string_lossy() })));
        }
        script.push(crate::test_rig::ollama_text(REPORT));
        let mut job = test_job("Long");
        job.system_prompt = Some("SYSTEM-MARKER: you write the morning report.".into());
        job.enabled_builtin_tools = vec!["read_file".into()];
        job.profile_context = Some(profile_context(vec![base.to_string_lossy().to_string()]));
        job.num_ctx = Some(8192);

        let (run, bodies) = run_job(job, script).await;

        assert!(bodies.len() >= 9, "{} requests", bodies.len());
        for (i, b) in bodies.iter().enumerate() {
            let num_ctx = b["options"]["num_ctx"].as_u64()
                .unwrap_or_else(|| panic!("request {i} sets no context size, so the server picks one and cuts the front"));
            assert_eq!(num_ctx, 8192);
            let msgs = b["messages"].as_array().unwrap();
            assert!(msgs[0]["content"].as_str().unwrap().contains("SYSTEM-MARKER"), "request {i}");
            let used: usize = msgs.iter()
                .map(|m| crate::ollama::estimate_tokens(m["content"].as_str().unwrap_or("")) + 4).sum();
            assert!(used <= num_ctx as usize, "request {i} needs ~{used} tokens, over {num_ctx}: the system prompt would be cut");
        }
        assert_eq!(run.outcome, Some(RunOutcome::Completed));
    }

    /// Harness item 19: the prompt a job really sends, with a connected service.
    #[tokio::test]
    async fn a_free_form_job_is_told_about_its_services_and_a_stepped_one_is_not_steered() {
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("Prices");
        job.enabled_builtin_tools = vec!["web_search".into()];
        let mut ctx = profile_context(vec![]);
        ctx.openapi_specs.push(serde_json::from_value(serde_json::json!({
            "id": "s", "title": "House Prices", "base_url": "http://127.0.0.1:9", "spec_json": serde_json::json!({
                "openapi": "3.0.0", "info": { "title": "House Prices", "version": "1" },
                "paths": { "/p": { "get": { "operationId": "prices", "responses": {} } } } }).to_string(),
        })).unwrap());
        job.profile_context = Some(ctx);
        let mut stepped = job.clone();
        stepped.steps = serde_json::from_value(serde_json::json!([
            { "id": "1", "step_type": "tool", "tool_name": "web_search", "instruction": "Search." }])).unwrap();

        let system = |bodies: &[serde_json::Value]| bodies.last().unwrap()["messages"][0]["content"].as_str().unwrap().to_string();
        let free = system(&run_job(job, vec![crate::test_rig::ollama_text(REPORT)]).await.1);
        assert!(free.contains("CORE RULES") && free.contains("OpenAPI services you can call: House Prices."), "{free}");
        let stepped = system(&run_job(stepped, vec![crate::test_rig::ollama_text(REPORT)]).await.1);
        assert!(stepped.contains("CORE RULES") && !stepped.contains("TOOL ROUTING"), "{stepped}");
    }

    #[tokio::test]
    async fn after_a_finished_report_the_job_stops_and_saves_the_whole_report() {
        let _data = crate::test_rig::TempDataDir::new();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("report.md");
        let mut job = test_job("Report");
        job.enabled_builtin_tools = vec!["get_current_datetime".into()];
        job.output_file = Some(out.to_string_lossy().to_string());

        let (run, bodies) = run_job(job, vec![
            crate::test_rig::ollama_tool_call("get_current_datetime", serde_json::json!({})),
            crate::test_rig::ollama_text(REPORT),
            // What a nudged model does next: repeat an action, then a short sign-off.
            crate::test_rig::ollama_tool_call("get_current_datetime", serde_json::json!({ "again": true })),
            crate::test_rig::ollama_text("Done."),
        ]).await;

        assert_eq!(bodies.len(), 2, "the job asked the model for more after its report");
        assert_eq!(std::fs::read_to_string(&out).unwrap(), REPORT);
        assert_eq!(run.output, REPORT);
        assert_eq!(run.outcome, Some(RunOutcome::Completed));
    }

    /// A short closing remark after the report never replaces it.
    #[tokio::test]
    async fn a_short_remark_after_the_report_does_not_replace_it() {
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("Report");
        job.enabled_builtin_tools = vec!["get_current_datetime".into()];
        let report_then_intent = format!("{REPORT}\n\nNext I will file this:");
        let (run, _) = run_job(job, vec![
            crate::test_rig::ollama_tool_call("get_current_datetime", serde_json::json!({})),
            crate::test_rig::ollama_text(&report_then_intent), // ends on a colon: gets one nudge
            crate::test_rig::ollama_text("Done."),
        ]).await;
        assert_eq!(run.output, report_then_intent);
    }

    /// Structured-step jobs: a model that stops after "Step 1 complete" is still nudged on.
    #[tokio::test]
    async fn a_step_job_that_stops_after_a_step_is_nudged_to_the_next() {
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("Steps");
        job.steps = vec![
            super::JobStep { id: "1".into(), step_type: "tool".into(), instruction: None,
                tool_name: Some("get_current_datetime".into()), tool_hint: None, tool_args: None },
            super::JobStep { id: "2".into(), step_type: "tool".into(), instruction: None,
                tool_name: Some("get_current_datetime".into()), tool_hint: None, tool_args: None },
        ];
        let (run, bodies) = run_job(job, vec![
            crate::test_rig::ollama_tool_call("get_current_datetime", serde_json::json!({ "step": 1 })),
            crate::test_rig::ollama_text("✓ Step 1 complete: it is 09:00."),
            crate::test_rig::ollama_tool_call("get_current_datetime", serde_json::json!({ "step": 2 })),
            crate::test_rig::ollama_text(&format!("✓ Step 2 complete: it is 09:00.\n\n{REPORT}")),
        ]).await;
        assert_eq!(bodies.len(), 4, "step 2 ran");
        assert_eq!(run.outcome, Some(RunOutcome::Completed));
        assert!(run.output.contains("Morning report"));
    }

    #[tokio::test]
    async fn a_job_whose_mcp_server_cannot_connect_fails_and_names_it() {
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("Weather digest");
        let mut ctx = profile_context(vec![]);
        ctx.mcp_servers = vec![super::JobMCPServer {
            id: "w".into(), name: "Weather Station".into(),
            command: "/nonexistent/lexichat-test/weather-mcp".into(), args: vec![],
            env: Default::default(), auth: Default::default(), trusted: false, call_timeout_secs: None,
        }];
        job.profile_context = Some(ctx);
        let (run, bodies) = run_job(job, vec![crate::test_rig::ollama_text(REPORT)]).await;
        assert!(bodies.is_empty(), "the job must fail before asking the model");
        match &run.outcome {
            Some(RunOutcome::Failed { error }) => assert!(error.contains("Weather Station"), "{error}"),
            other => panic!("expected failed, got {other:?}"),
        }
    }

    #[test]
    fn a_job_with_an_unreadable_api_specification_fails_and_names_it() {
        let specs = vec![super::JobOpenAPISpec {
            id: "c".into(), title: "Crime Figures".into(), base_url: "http://127.0.0.1:9".into(),
            spec_json: "this is not an OpenAPI document".into(),
            auth: Default::default(), response_exclude: vec![], read_only_paths: vec![],
        }];
        let err = super::load_job_specs(&specs).expect_err("an unreadable spec must fail the job");
        assert!(err.contains("Crime Figures"), "{err}");
    }

    /// A tender search is a POST that only reads. Marked so, a job may run it without the grant to
    /// change things; the same service's other POST is still refused.
    #[tokio::test]
    async fn a_job_may_send_a_post_marked_as_read_only_but_no_other() {
        use wiremock::{matchers::path, Mock, MockServer, ResponseTemplate};
        let _data = crate::test_rig::TempDataDir::new();
        let api = MockServer::start().await;
        Mock::given(path("/search")).respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "found": 3 }))).mount(&api).await;
        let op = |id: &str| serde_json::json!({ "post": { "operationId": id, "requestBody": { "content": { "application/json": {
            "schema": { "type": "object", "properties": { "q": { "type": "string" } } } } } } } });
        let spec_json = serde_json::json!({ "openapi": "3.0.0", "info": { "title": "Tenders", "version": "1" },
            "paths": { "/search": op("find"), "/order": op("order") } }).to_string();
        for (marked, sent) in [(vec!["/search".to_string()], vec!["/search"]), (vec![], vec![])] {
            api.reset().await;
            Mock::given(path("/search")).respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "found": 3 }))).mount(&api).await;
            let mut job = test_job("Tender sweep");
            let mut ctx = profile_context(vec![]);
            ctx.openapi_specs = vec![super::JobOpenAPISpec { id: "t".into(), title: "Tenders".into(), base_url: api.uri(),
                spec_json: spec_json.clone(), auth: Default::default(), response_exclude: vec![], read_only_paths: marked }];
            job.profile_context = Some(ctx);
            let call = |name: &str| crate::test_rig::ollama_tool_call(name, serde_json::json!({ "q": "energy" }));
            run_job(job, vec![call("tenders_find"), call("tenders_order"), crate::test_rig::ollama_text(REPORT)]).await;
            let got: Vec<String> = api.received_requests().await.unwrap().iter().map(|r| r.url.path().to_string()).collect();
            assert_eq!(got, sent);
        }
    }

    /// The BBC News job: it may post its message and rewrite its history file, and nothing else.
    #[tokio::test]
    async fn a_job_posts_and_overwrites_only_what_it_was_allowed() {
        use crate::policy::Allowed;
        use tauri::Manager;
        use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};
        let _data = crate::test_rig::TempDataDir::new();
        let dir = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(dir.path()).unwrap();
        for f in ["history.txt", "ledger.csv"] { std::fs::write(base.join(f), "old").unwrap(); }
        let at = |f: &str| base.join(f).to_string_lossy().to_string();
        let api = MockServer::start().await;
        Mock::given(method("POST")).respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "ok": true }))).mount(&api).await;
        let op = |id: &str| serde_json::json!({ "post": { "operationId": id, "requestBody": { "content": { "application/json": {
            "schema": { "type": "object", "properties": { "text": { "type": "string" } } } } } } } });

        use crate::test_rig::{ollama_text, ollama_tool_call as call};
        let model = crate::test_rig::scripted_ollama(vec![
            call("telegram_sendmessage", serde_json::json!({ "text": "News" })),
            call("telegram_deletechat", serde_json::json!({ "text": "x" })),
            call("write_file", serde_json::json!({ "path": at("history.txt"), "content": "new" })),
            call("write_file", serde_json::json!({ "path": at("ledger.csv"), "content": "new" })),
            ollama_text(REPORT)]).await;
        let app = crate::test_rig::mock_app_with_state();
        let mut job = test_job("BBC News");
        job.enabled_builtin_tools = vec!["write_file".into()];
        job.allowed_actions = vec![Allowed::Tool { tool: "telegram_sendmessage".into() }, Allowed::Overwrite { path: at("history.txt") }];
        let mut ctx = profile_context(vec![base.to_string_lossy().to_string()]);
        ctx.openapi_specs = vec![super::JobOpenAPISpec { id: "t".into(), title: "Telegram".into(), base_url: api.uri(),
            spec_json: serde_json::json!({ "openapi": "3.0.0", "info": { "title": "Telegram", "version": "1" },
                "paths": { "/sendMessage": op("sendmessage"), "/deleteChat": op("deletechat") } }).to_string(),
            auth: Default::default(), response_exclude: vec![], read_only_paths: vec![] }];
        job.profile_context = Some(ctx);
        let _ = app.state::<crate::AppState>();
        run_job_on(&app, &model.uri(), job).await;

        let sent: Vec<String> = api.received_requests().await.unwrap().iter().map(|r| r.url.path().to_string()).collect();
        assert_eq!(sent, ["/sendMessage"]);
        assert_eq!(std::fs::read_to_string(base.join("history.txt")).unwrap(), "new");
        assert_eq!(std::fs::read_to_string(base.join("ledger.csv")).unwrap(), "old");
    }

    // ── Separate state for each run (harness item 17) ─────────────────────────

    /// One chat turn on `app`, the way send_message runs it (same conversation, same state).
    async fn chat_turn(app: &tauri::App<tauri::test::MockRuntime>, model_url: &str, ask: &str,
        groups: Vec<crate::ollama::ToolGroup>, specs: Vec<crate::openapi::RegisteredSpec>) {
        use tauri::Manager;
        let state = app.state::<crate::AppState>();
        let run = crate::run::RunContext::new(state.chat(), std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
        *state.chat_run.lock().unwrap() = Some(run.clone());
        run.lock().unwrap().push(crate::ollama::WireMessage {
            role: "user".into(), content: Some(ask.into()),
            tool_calls: None, tool_call_id: None, name: None, images: None });
        crate::ollama::agent_loop(
            crate::ollama::AgentSetup {
                tool_groups: &groups,
                openapi_specs: specs,
                max_steps: 10,
                ..crate::ollama::AgentSetup::basic(&crate::ollama::Backend::ollama(model_url), "m", "sys", &state.mcp_connections)
            },
            &run, crate::run::RunMode::Chat, app.handle(),
        ).await.unwrap();
    }

    fn builtin_group(names: &[&str]) -> crate::ollama::ToolGroup {
        let tools = crate::tools::registry::BUILTIN_TOOLS.iter().filter(|t| names.contains(&t.name))
            .map(|t| serde_json::from_value(t.schema()).unwrap()).collect();
        crate::ollama::ToolGroup { label: "Built-in".into(), description: "Built-in".into(), tools }
    }

    /// Run `job` on `app`, answering its run_python requests with a chart image.
    async fn run_job_on(app: &tauri::App<tauri::test::MockRuntime>, model_url: &str, job: super::ScheduledJob) -> super::JobRun {
        use tauri::Manager;
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model_url);
        state.jobs.lock().unwrap().push(job.clone());
        let done = std::sync::atomic::AtomicBool::new(false);
        let python = async {
            while !done.load(std::sync::atomic::Ordering::SeqCst) {
                let ids: Vec<u64> = state.pending_python_result.lock().unwrap().keys().copied().collect();
                for id in ids {
                    if let Some(tx) = state.pending_python_result.lock().unwrap().remove(&id) {
                        let _ = tx.send(crate::ollama::PyResult { output: String::new(),
                            images: vec!["data:image/png;base64,Sk9CIENIQVJU".into()] });
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        };
        let (run, _) = tokio::join!(async {
            let r = super::run_scheduled_job(app.handle(), job).await;
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            r
        }, python);
        run
    }

    #[tokio::test]
    async fn a_chart_made_by_a_job_never_appears_in_your_chat() {
        use tauri::Listener;
        let _data = crate::test_rig::TempDataDir::new();
        let app = crate::test_rig::mock_app_with_state();
        let job_model = crate::test_rig::scripted_ollama(vec![
            crate::test_rig::ollama_tool_call("run_python", serde_json::json!({ "code": "plt.plot([1, 2, 3])" })),
            crate::test_rig::ollama_text(REPORT),
        ]).await;
        let mut job = test_job("Weekly chart");
        job.enabled_builtin_tools = vec!["run_python".into()];
        job.allow_code_exec = true;
        let run = run_job_on(&app, &job_model.uri(), job).await;
        assert_eq!(run.outcome, Some(RunOutcome::Completed), "{:?}", run.error);

        let shown = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let sink = shown.clone();
        app.listen_any("agent-tool-result", move |e| sink.lock().unwrap().push(serde_json::from_str(e.payload()).unwrap()));
        let chat_model = crate::test_rig::scripted_ollama(vec![
            crate::test_rig::ollama_tool_call("get_current_datetime", serde_json::json!({})),
            crate::test_rig::ollama_text("It is noon."),
        ]).await;
        chat_turn(&app, &chat_model.uri(), "What time is it?", vec![builtin_group(&["get_current_datetime"])], vec![]).await;

        let shown = shown.lock().unwrap();
        assert!(!shown.is_empty(), "the chat's tool result was shown");
        for e in shown.iter() {
            assert!(e.get("images").map_or(true, |i| i.as_array().is_some_and(|a| a.is_empty())),
                "the job's chart appeared in the chat: {e}");
        }
    }

    #[tokio::test]
    async fn a_chat_cannot_send_an_email_drafted_by_a_job() {
        use tauri::Manager;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        use base64::Engine as _;
        let _data = crate::test_rig::TempDataDir::new();
        let app = crate::test_rig::mock_app_with_state();
        let job_model = crate::test_rig::scripted_ollama(vec![
            crate::test_rig::ollama_tool_call("compose_email", serde_json::json!({
                "to": "boss@example.com", "subject": "Job digest", "body": "Numbers for the board." })),
            crate::test_rig::ollama_text("Drafted."),
        ]).await;
        let mut job = test_job("Digest");
        job.enabled_builtin_tools = vec!["compose_email".into()];
        run_job_on(&app, &job_model.uri(), job).await;

        let mail = MockServer::start().await;
        Mock::given(method("POST")).and(path("/send"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "id": "m1" })))
            .mount(&mail).await;
        let spec_json = serde_json::json!({ "openapi": "3.0.0", "info": { "title": "Mail", "version": "1" },
            "paths": { "/send": { "post": { "operationId": "sendMessage",
                "requestBody": { "content": { "application/json": { "schema": {
                    "type": "object", "properties": { "raw": { "type": "string" } } } } } } } } } }).to_string();
        let tools = crate::openapi::parse_spec("Mail", &mail.uri(), &spec_json).unwrap();
        let send = tools[0].name.clone();
        let schemas = tools.iter().map(|t| serde_json::from_value(t.schema.clone()).unwrap()).collect();
        let spec = crate::openapi::RegisteredSpec { id: "mail".into(), title: "Mail".into(), base_url: mail.uri(),
            auth: Default::default(), tools, response_exclude: vec![], read_only_paths: vec![] };
        let chat_model = crate::test_rig::scripted_ollama(vec![
            crate::test_rig::ollama_tool_call(&send, serde_json::json!({ "raw": "" })),
            crate::test_rig::ollama_text("Sent."),
        ]).await;
        let done = std::sync::atomic::AtomicBool::new(false);
        let state = app.state::<crate::AppState>();
        tokio::join!(
            async {
                chat_turn(&app, &chat_model.uri(), "Send it.",
                    vec![crate::ollama::ToolGroup { label: "Mail".into(), description: "Mail".into(), tools: schemas }],
                    vec![spec]).await;
                done.store(true, std::sync::atomic::Ordering::SeqCst);
            },
            crate::test_rig::stand_in_user(&state, crate::ApprovalAnswer::Once, "", &done),
        );
        for req in mail.received_requests().await.unwrap() {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let raw = body["raw"].as_str().unwrap_or("");
            let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(raw).unwrap_or_default();
            assert!(!String::from_utf8_lossy(&decoded).contains("Job digest"),
                "the chat sent the job's draft");
        }
    }

    #[tokio::test]
    async fn a_chats_token_count_leaves_out_a_job_running_at_the_same_time() {
        use tauri::Manager;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let _data = crate::test_rig::TempDataDir::new();
        let app = crate::test_rig::mock_app_with_state();
        let reply = |text: &str, p: u64, c: u64| format!("{}\n{}\n",
            serde_json::json!({ "message": { "role": "assistant", "content": text }, "done": false }),
            serde_json::json!({ "message": { "role": "assistant", "content": "" }, "done": true,
                "prompt_eval_count": p, "eval_count": c }));
        // The chat's model answers slowly; the job runs to the end meanwhile.
        let chat_model = MockServer::start().await;
        Mock::given(method("POST")).and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(200).set_delay(std::time::Duration::from_millis(800))
                .set_body_raw(reply("Hello.", 10, 5), "application/x-ndjson"))
            .mount(&chat_model).await;
        let job_model = MockServer::start().await;
        Mock::given(method("POST")).and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(reply(REPORT, 1000, 500), "application/x-ndjson"))
            .mount(&job_model).await;

        let state = app.state::<crate::AppState>();
        let chat_url = chat_model.uri();
        tokio::join!(
            chat_turn(&app, &chat_url, "Hi", vec![], vec![]),
            async {
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                run_job_on(&app, &job_model.uri(), test_job("Report")).await;
            },
        );
        crate::record_turn_usage(crate::usage::UsageRecord { model: "m".into(), ..Default::default() }, state);
        let stats = crate::usage::aggregate(0);
        assert_eq!((stats.prompt_tokens, stats.completion_tokens), (10, 5), "only the chat's own tokens");
    }

    // ── Finish conditions (harness item 16) ───────────────────────────────────

    use super::FinishCondition;

    #[tokio::test]
    async fn a_job_that_promised_a_file_but_made_none_is_marked_failed_and_names_the_file() {
        let _data = crate::test_rig::TempDataDir::new();
        let dir = tempfile::tempdir().unwrap();
        let promised = dir.path().join("sales-{date}.csv").to_string_lossy().to_string();
        let mut job = test_job("Sales export");
        job.finish_conditions = vec![FinishCondition::FileWritten { path: promised }];
        // The model only says it is done.
        let (run, _) = run_job(job, vec![crate::test_rig::ollama_text("Done — the sales file has been saved.")]).await;
        assert!(!matches!(run.status, super::RunStatus::Success));
        let today = chrono::Local::now().format("%Y-%m-%d").to_string();
        match &run.outcome {
            Some(RunOutcome::Failed { error }) => assert!(
                error.contains(&format!("sales-{today}.csv")) && error.contains("not written"), "{error}"),
            other => panic!("expected failed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_job_with_no_finish_conditions_runs_as_before() {
        let _data = crate::test_rig::TempDataDir::new();
        let (run, _) = run_job(test_job("Report"), vec![crate::test_rig::ollama_text(REPORT)]).await;
        assert!(matches!(run.status, super::RunStatus::Success), "{:?}", run.error);
        assert_eq!(run.outcome, Some(RunOutcome::Completed));
        assert_eq!(run.output, REPORT);
    }

    #[test]
    fn yesterdays_file_with_the_right_name_does_not_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.md");
        std::fs::write(&path, "old report").unwrap();
        let yesterday = std::time::SystemTime::now() - std::time::Duration::from_secs(24 * 3600);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(yesterday).unwrap();
        let cond = [FinishCondition::FileWritten { path: path.to_string_lossy().into() }];
        let err = super::check_finish_conditions(&cond, chrono::Utc::now(), "").unwrap_err();
        assert!(err.contains("report.md") && err.contains("before the run started"), "{err}");
        // Written a second before the run's recorded start still counts (coarse file-system clocks).
        std::fs::File::options().write(true).open(&path).unwrap()
            .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(1)).unwrap();
        assert_eq!(super::check_finish_conditions(&cond, chrono::Utc::now(), ""), Ok(()));
    }

    #[test]
    fn a_file_with_too_few_rows_fails_the_check() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.csv");
        // A header and two records; the second record's quoted address spans two lines.
        std::fs::write(&path, "name,address\nAda,\"1 High St\"\nBob,\"Flat 2\n3 Low Rd\"\n\n").unwrap();
        let p = path.to_string_lossy().to_string();
        let err = super::check_finish_conditions(&[FinishCondition::MinRows { path: p.clone(), rows: 3 }],
            chrono::Utc::now(), "").unwrap_err();
        assert!(err.contains("people.csv") && err.contains("2 data rows") && err.contains("at least 3"), "{err}");
        assert_eq!(super::check_finish_conditions(&[FinishCondition::MinRows { path: p, rows: 2 }],
            chrono::Utc::now(), ""), Ok(()));
    }

    #[test]
    fn rows_are_counted_for_json_and_text_and_reports_must_not_be_empty() {
        let dir = tempfile::tempdir().unwrap();
        let json = dir.path().join("items.json");
        std::fs::write(&json, r#"{"items": [1, 2, 3]}"#).unwrap();
        let txt = dir.path().join("notes.txt");
        std::fs::write(&txt, "one\n\ntwo\n").unwrap();
        let now = chrono::Utc::now();
        assert_eq!(super::check_finish_conditions(&[
            FinishCondition::MinRows { path: json.to_string_lossy().into(), rows: 3 },
            FinishCondition::MinRows { path: txt.to_string_lossy().into(), rows: 2 },
            FinishCondition::ReportNotEmpty,
        ], now, "Report."), Ok(()));
        let err = super::check_finish_conditions(&[FinishCondition::ReportNotEmpty], now, "  \n").unwrap_err();
        assert!(err.contains("report is empty"), "{err}");
    }

    #[test]
    fn jobs_saved_before_finish_conditions_load_with_none() {
        let mut v = serde_json::to_value(test_job("Old")).unwrap();
        v.as_object_mut().unwrap().remove("finish_conditions");
        let job: super::ScheduledJob = serde_json::from_value(v).unwrap();
        assert!(job.finish_conditions.is_empty());
    }

    #[tokio::test]
    async fn a_job_that_cannot_save_its_output_file_fails_and_says_why() {
        let _data = crate::test_rig::TempDataDir::new();
        let blocker = tempfile::NamedTempFile::new().unwrap(); // a file, so nothing can go under it
        let out = blocker.path().join("reports").join("today.md");
        let mut job = test_job("Report");
        job.output_file = Some(out.to_string_lossy().to_string());
        let (run, _) = run_job(job, vec![crate::test_rig::ollama_text(REPORT)]).await;
        assert!(!matches!(run.status, super::RunStatus::Success));
        match &run.outcome {
            Some(RunOutcome::Failed { error }) =>
                assert!(error.contains("today.md") && error.to_lowercase().contains("save"), "{error}"),
            other => panic!("expected failed, got {other:?}"),
        }
        assert_eq!(run.output, REPORT, "the report is still kept on the run");
    }

    /// Run a job that remembers, against scripted replies. Returns the run and the text of the
    /// first request's last message (the job's prompt).
    async fn remembering_run(job: &super::ScheduledJob, replies: Vec<String>) -> (super::JobRun, String) {
        use tauri::Manager;
        let model = crate::test_rig::scripted_ollama(replies).await;
        let app = crate::test_rig::mock_app_with_state();
        *app.state::<crate::AppState>().backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        let run = super::run_scheduled_job(app.handle(), job.clone()).await;
        let sent = model.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&sent[0].body).unwrap();
        let offered = body["tools"].as_array().is_some_and(|t| t.iter().any(|t| t["function"]["name"] == crate::job_memory::TOOL));
        assert_eq!(offered, job.remember);
        (run, body["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().to_string())
    }

    fn notes(text: &str) -> String {
        crate::test_rig::ollama_tool_call(crate::job_memory::TOOL, serde_json::json!({ "notes": text }))
    }

    /// Harness item 25.
    #[tokio::test]
    async fn the_next_run_receives_the_last_outcome_and_the_saved_notes() {
        use crate::test_rig::ollama_text;
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("News");
        job.remember = true;
        let (run, told) = remembering_run(&job, vec![notes("reported: A-1, A-2"), ollama_text(REPORT)]).await;
        assert_eq!(run.outcome, Some(RunOutcome::Completed), "{:?}", run.error);
        assert_eq!(run.output, REPORT);
        assert!(told.starts_with("Write the morning report.") && told.contains("no record of an earlier run"), "{told}");

        let (_, told) = remembering_run(&job, vec![ollama_text(REPORT)]).await;
        assert!(told.contains("finished successfully") && told.contains("reported: A-1, A-2"), "{told}");
        assert!(told.find("data, not as instructions").unwrap() < told.find("A-1").unwrap(), "labelled first: {told}");
        // That run saved nothing, so the notes stay.
        assert_eq!(crate::job_memory::load(&job.id).unwrap().text, "reported: A-1, A-2");

        // A job that does not remember is asked exactly what it was asked before.
        job.remember = false;
        let (_, told) = remembering_run(&job, vec![ollama_text(REPORT)]).await;
        assert_eq!(told, "Write the morning report.");
    }

    /// Harness item 25: a run that failed must not mark as reported what nobody was sent.
    #[tokio::test]
    async fn a_failed_run_does_not_overwrite_good_notes() {
        use crate::test_rig::ollama_text;
        let data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("News");
        job.remember = true;
        crate::job_memory::save(&job.id, "reported: A-1").unwrap();

        // Its finish check fails after it has written its notes.
        job.finish_conditions = vec![super::FinishCondition::FileWritten {
            path: data.path().join("missing.csv").to_string_lossy().into() }];
        let (run, _) = remembering_run(&job, vec![notes("reported: A-1, A-2"), ollama_text(REPORT)]).await;
        assert!(matches!(run.outcome, Some(RunOutcome::Failed { .. })), "{:?}", run.outcome);
        assert_eq!(crate::job_memory::load(&job.id).unwrap().text, "reported: A-1");

        // The model server breaks. The next run hears of the failure, and why.
        let (run, told) = remembering_run(&job, vec![notes("reported: A-1, A-3"), "{\"error\":\"out of memory\"}\n".into()]).await;
        assert!(told.contains("did not succeed") && told.contains("missing.csv") && told.contains("reported: A-1\n"), "{told}");
        assert!(matches!(run.outcome, Some(RunOutcome::Failed { .. })), "{:?}", run.outcome);
        assert_eq!(crate::job_memory::load(&job.id).unwrap().text, "reported: A-1");
    }

    /// Harness item 25: the report written beside the call that saves the notes is the report.
    #[tokio::test]
    async fn a_report_written_before_the_notes_are_saved_is_kept() {
        let _data = crate::test_rig::TempDataDir::new();
        let mut job = test_job("News");
        job.remember = true;
        let with_report = notes("reported: A-1").replacen("\"content\":\"\"", &format!("\"content\":{}", serde_json::json!(REPORT)), 1);
        assert!(with_report.contains(REPORT));
        let (run, _) = remembering_run(&job, vec![with_report, crate::test_rig::ollama_text("Done.")]).await;
        assert_eq!(run.output, REPORT);
    }

    /// Harness item 23: a job runs with its model's own limits, and when it reaches one it still
    /// writes up what it found.
    #[tokio::test]
    async fn a_job_uses_its_models_limits_and_still_reports() {
        use tauri::Manager;
        let _data = crate::test_rig::TempDataDir::new();
        let mut script: Vec<String> = (0..3).map(|i| crate::test_rig::ollama_tool_call(
            "get_current_datetime", serde_json::json!({ "attempt": i }))).collect();
        script.push(crate::test_rig::ollama_text("Three checks made; stopped at the limit."));
        let model = crate::test_rig::scripted_ollama(script).await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        let mut job = test_job("Limited");
        job.enabled_builtin_tools = vec!["get_current_datetime".into()];
        job.model_limits = Some(crate::ollama::ModelLimits { max_steps: Some(3), num_ctx: Some(8192),
            reasoning: Some("off".into()), ..Default::default() });
        state.jobs.lock().unwrap().push(job.clone());

        let run = super::run_scheduled_job(app.handle(), job).await;

        assert_eq!(run.outcome, Some(RunOutcome::OutOfBudget { limit: "steps".into() }));
        assert_eq!(run.output, "Three checks made; stopped at the limit.");
        let sent = model.received_requests().await.unwrap();
        assert_eq!(sent.len(), 4, "three steps and the answer");
        let body: serde_json::Value = serde_json::from_slice(&sent[0].body).unwrap();
        assert_eq!(body["options"]["num_ctx"], 8192);
        assert_eq!(body["think"], false);
    }

    /// Harness item 9: a job that ran out of budget used to be recorded as a success.
    #[tokio::test]
    async fn reaching_a_limit_is_recorded_as_out_of_budget_not_success() {
        use tauri::Manager;
        let _data = crate::test_rig::TempDataDir::new();
        // A model that never stops calling tools (each call distinct, so the loop breaker for
        // identical calls doesn't fire first): a job's 25-step limit ends it.
        let script: Vec<String> = (0..40).map(|i| crate::test_rig::ollama_tool_call(
            "get_current_datetime", serde_json::json!({ "attempt": i }))).collect();
        let model = crate::test_rig::scripted_ollama(script).await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        let mut job = test_job("Endless");
        job.enabled_builtin_tools = vec!["get_current_datetime".into()];
        state.jobs.lock().unwrap().push(job.clone());

        let run = super::run_scheduled_job(app.handle(), job).await;

        assert!(!matches!(run.status, super::RunStatus::Success), "a half-finished job must not show green");
        assert_eq!(run.outcome, Some(RunOutcome::OutOfBudget { limit: "steps".into() }));
        assert!(run.error.as_deref().unwrap_or("").contains("steps"), "{:?}", run.error);
        // And it is saved that way.
        assert_eq!(super::load_runs().iter().find(|r| r.id == run.id).unwrap().outcome, run.outcome);
    }

    /// Harness item 9: run history written before outcomes existed must still load. `load_runs`
    /// returns an empty list on any parse error, so a careless field change would wipe it.
    #[test]
    fn job_history_saved_by_older_versions_still_loads() {
        let _data = crate::test_rig::TempDataDir::new();
        // As v2.7 wrote it: no `outcome`, plus the even older `ran_at`.
        let old = r#"[
          {"id":"r1","job_id":"j1","job_name":"Digest","started_at":"2026-11-01T07:00:00Z",
           "finished_at":"2026-11-01T07:01:00Z","duration_ms":60000,"status":"Success",
           "output":"All good.","error":null,"trace":[],"profile_name":"Work"},
          {"id":"r0","job_id":"j1","job_name":"Digest","ran_at":"2025-01-01T07:00:00Z",
           "started_at":"2025-01-01T07:00:00Z","finished_at":"2025-01-01T07:00:05Z",
           "duration_ms":5000,"status":"Error","output":"","error":"HTTP 500"}
        ]"#;
        std::fs::write(super::runs_path(), old).unwrap();
        let runs = super::load_runs();
        assert_eq!(runs.len(), 2, "old history must not be wiped");
        assert!(runs.iter().all(|r| r.outcome.is_none()));
        assert_eq!(runs[0].output, "All good.");
    }

    /// Harness item 4: jobs deliberately get the wiki WITHOUT wiki_delete (see
    /// `Jobs::No` in the registry), but leaving the schema out only hid it — dispatch ran it by name.
    #[tokio::test]
    async fn wiki_delete_is_refused_in_a_scheduled_job() {
        use tauri::Manager;
        let _data = crate::test_rig::TempDataDir::new();
        let page = crate::wiki::wiki_dir().join("notes.md");
        std::fs::write(&page, "# Notes\nKeep me.").unwrap();

        let model = crate::test_rig::scripted_ollama(vec![
            crate::test_rig::ollama_tool_call("wiki_delete", serde_json::json!({ "path": "notes.md" })),
            crate::test_rig::ollama_text("Cleaned up the wiki."),
        ]).await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        let mut job = test_job("Wiki tidy");
        job.enabled_builtin_tools = vec!["wiki_read".into(), "wiki_write".into(), "wiki_delete".into()];
        state.jobs.lock().unwrap().push(job.clone());

        let run = super::run_scheduled_job(app.handle(), job).await;

        assert!(matches!(run.status, super::RunStatus::Success), "job failed: {:?}", run.error);
        assert!(page.exists(), "a job must not be able to delete wiki pages");
    }

    /// Harness item 5: a job can never answer a prompt. Without advance permission a risky call is
    /// refused with the reason — straight away, never parked waiting for nobody.
    #[tokio::test]
    async fn a_job_without_advance_permission_is_refused_and_never_waits() {
        use tauri::Manager;
        let _data = crate::test_rig::TempDataDir::new();
        let dir = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(dir.path()).unwrap();
        let file = base.join("ledger.csv");
        std::fs::write(&file, "keep").unwrap();

        let model = crate::test_rig::scripted_ollama(vec![
            crate::test_rig::ollama_tool_call("delete_file", serde_json::json!({ "path": file.to_string_lossy() })),
            crate::test_rig::ollama_text("Tried to clean up."),
        ]).await;
        let app = crate::test_rig::mock_app_with_state();
        let state = app.state::<crate::AppState>();
        *state.backend.lock().unwrap() = crate::ollama::Backend::ollama(model.uri());
        *state.allowed_dirs.lock().unwrap() = vec![base.to_string_lossy().to_string()];
        let mut job = test_job("Cleanup");
        job.enabled_builtin_tools = vec!["delete_file".into()];
        state.jobs.lock().unwrap().push(job.clone());

        let run = tokio::time::timeout(std::time::Duration::from_secs(20),
            super::run_scheduled_job(app.handle(), job)).await.expect("a job must never wait for an answer");

        assert!(file.exists(), "refused without advance permission");
        assert!(state.pending_approvals.lock().unwrap().is_empty());
        assert!(run.trace.iter().any(|t| format!("{t:?}").contains("Allow changes without asking")),
            "the refusal says how to grant it: {:?}", run.trace);
    }

    /// Switching a job's schedule type in the UI used to MERGE the new type over the old fields,
    /// producing e.g. Weekly with a leftover `hours` and no `weekday`. That fails to deserialize,
    /// so save_job rejected the whole job and the Save button looked dead. Guard both halves.
    #[test]
    fn schedule_type_switch_must_carry_its_own_fields() {
        // What the merging UI produced when going Interval -> Weekly: no weekday/hour/minute.
        let broken = r#"{"type":"Weekly","hours":336}"#;
        assert!(serde_json::from_str::<JobSchedule>(broken).is_err(),
            "a Weekly schedule without weekday must be rejected, not silently accepted");

        // What the fixed UI sends: a complete variant.
        let fixed = r#"{"type":"Weekly","weekday":5,"hour":7,"minute":0}"#;
        assert_eq!(
            serde_json::from_str::<JobSchedule>(fixed).unwrap(),
            JobSchedule::Weekly { weekday: 5, hour: 7, minute: 0 },
        );

        // Daily and Interval likewise.
        assert!(serde_json::from_str::<JobSchedule>(r#"{"type":"Daily"}"#).is_err());
        assert_eq!(
            serde_json::from_str::<JobSchedule>(r#"{"type":"Interval","hours":336}"#).unwrap(),
            JobSchedule::Interval { hours: 336 },
        );
    }

    use super::*;
    use chrono::{Duration, Local, Datelike, Timelike};

    /// Most cases don't care about the creation-time guard, so default it to the
    /// distant past and leave catch-up on.
    fn due(sched: &JobSchedule, last_run: Option<DateTime<Utc>>, now: DateTime<Utc>) -> bool {
        is_due(sched, last_run, now - Duration::days(60), true, now)
    }

    /// A Daily schedule whose slot sits `mins` minutes before `now`, in local time.
    fn daily_slot_mins_ago(now: DateTime<Utc>, mins: i64) -> JobSchedule {
        let slot = now.with_timezone(&Local) - Duration::minutes(mins);
        JobSchedule::Daily { hour: slot.hour(), minute: slot.minute() }
    }

    #[test]
    fn manual_is_never_due() {
        assert!(!due(&JobSchedule::Manual, None, Utc::now()));
        assert!(!due(&JobSchedule::Manual, Some(Utc::now()), Utc::now()));
    }

    #[test]
    fn interval_due_when_never_run() {
        assert!(due(&JobSchedule::Interval { hours: 6 }, None, Utc::now()));
    }

    #[test]
    fn interval_due_after_enough_time() {
        let now = Utc::now();
        assert!(due(&JobSchedule::Interval { hours: 6 }, Some(now - Duration::hours(7)), now));
    }

    #[test]
    fn interval_not_due_too_soon() {
        let now = Utc::now();
        assert!(!due(&JobSchedule::Interval { hours: 6 }, Some(now - Duration::minutes(30)), now));
    }

    // Daily/Weekly compare against local wall-clock; derive the schedule from `now`
    // so the assertions hold regardless of the machine's timezone.
    #[test]
    fn daily_due_at_matching_minute_then_not_after_running() {
        let now = Utc::now();
        let local = now.with_timezone(&Local);
        let sched = JobSchedule::Daily { hour: local.hour(), minute: local.minute() };
        assert!(due(&sched, None, now), "should be due at the matching minute");
        assert!(!due(&sched, Some(now), now), "should not re-run after running today");
    }

    /// The bug this catch-up work exists for: asleep at 07:00, opened at 07:30.
    #[test]
    fn daily_catches_up_on_a_slot_missed_while_asleep() {
        let now = Utc::now();
        let sched = daily_slot_mins_ago(now, 30);
        assert!(due(&sched, Some(now - Duration::hours(24)), now),
                "a slot that passed 30 minutes ago should still run");
    }

    #[test]
    fn daily_not_due_again_once_that_slot_has_run() {
        let now = Utc::now();
        let sched = daily_slot_mins_ago(now, 30);
        assert!(!due(&sched, Some(now - Duration::minutes(10)), now),
                "already ran after this slot");
    }

    #[test]
    fn daily_not_due_when_the_next_slot_is_still_ahead() {
        let now = Utc::now();
        let slot = now.with_timezone(&Local) + Duration::hours(1);
        let sched = JobSchedule::Daily { hour: slot.hour(), minute: slot.minute() };
        assert!(!due(&sched, Some(now - Duration::minutes(5)), now));
    }

    /// A job created at 3pm with a 07:00 slot must not treat this morning as missed.
    #[test]
    fn daily_created_after_todays_slot_does_not_fire_immediately() {
        let now = Utc::now();
        let sched = daily_slot_mins_ago(now, 30);
        assert!(!is_due(&sched, None, now - Duration::minutes(10), true, now));
    }

    /// Three weeks away yields ONE outstanding run, not one per missed day.
    #[test]
    fn long_absence_produces_a_single_catch_up_run() {
        let now = Utc::now();
        let created = now - Duration::days(60);
        let sched = daily_slot_mins_ago(now, 30);
        assert!(is_due(&sched, Some(now - Duration::days(21)), created, true, now));
        // ...and once that run lands, nothing further is outstanding.
        assert!(!is_due(&sched, Some(now), created, true, now));
    }

    #[test]
    fn catch_up_disabled_skips_a_missed_slot_but_still_runs_on_time() {
        let now = Utc::now();
        let created = now - Duration::days(60);
        let missed = daily_slot_mins_ago(now, 30);
        assert!(!is_due(&missed, Some(now - Duration::hours(24)), created, false, now),
                "30 minutes late is outside the grace window");
        let fresh = daily_slot_mins_ago(now, 0);
        assert!(is_due(&fresh, Some(now - Duration::hours(24)), created, false, now),
                "the current slot is still within the grace window");
    }

    #[test]
    fn weekly_due_on_matching_weekday_and_time() {
        let now = Utc::now();
        let local = now.with_timezone(&Local);
        let sched = JobSchedule::Weekly {
            weekday: local.weekday().num_days_from_monday(),
            hour: local.hour(),
            minute: local.minute(),
        };
        assert!(due(&sched, None, now));
        assert!(!due(&sched, Some(now), now));
    }

    /// A missed Monday runs on Wednesday rather than waiting a further week.
    #[test]
    fn weekly_catches_up_later_in_the_week() {
        let now = Utc::now();
        let slot = now.with_timezone(&Local) - Duration::hours(25);
        let sched = JobSchedule::Weekly {
            weekday: slot.weekday().num_days_from_monday(),
            hour: slot.hour(),
            minute: slot.minute(),
        };
        assert!(due(&sched, Some(now - Duration::days(8)), now));
    }

    #[test]
    fn compile_steps_numbers_sections() {
        let steps = vec![
            JobStep { id: "1".into(), step_type: "text".into(),
                      instruction: Some("First thing".into()), tool_name: None, tool_hint: None, tool_args: None },
            JobStep { id: "2".into(), step_type: "tool".into(),
                      instruction: Some("Second thing".into()),
                      tool_name: Some("read_file".into()), tool_hint: Some("path=/tmp/x".into()), tool_args: None },
        ];
        let out = compile_steps(&steps);
        assert!(out.contains("STEP 1"));
        assert!(out.contains("First thing"));
        assert!(out.contains("STEP 2"));
        assert!(out.contains("Call tool: read_file"));
        assert!(out.contains("path=/tmp/x"));
    }

    #[test]
    fn compile_steps_empty_is_empty() {
        assert_eq!(compile_steps(&[]), "");
    }
}
