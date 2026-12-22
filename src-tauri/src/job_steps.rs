//! Fixed job steps: tool calls whose arguments are stored as JSON, which LexiChat makes itself,
//! in order, with no model involved. Only `text` and `tool` steps go to the model.

use serde_json::Value;

// ── Placeholders ──────────────────────────────────────────────────────────────

/// The date placeholders, all in local time.
const DATES: [&str; 5] = ["today", "yesterday", "now", "this_month", "last_month"];

/// What a placeholder asks for.
#[derive(Debug, PartialEq)]
enum Placeholder {
    Date(&'static str),
    /// Step `n`'s output (1-based); with a path, a value inside it parsed as JSON.
    Step { n: usize, path: Option<Vec<String>> },
}

/// The placeholders in `s`, as (start, end, name). Only `{{name}}` counts, with a name of letters,
/// digits, `_`, `.` and `-` and nothing else, so `{ "a": 1 }`, `{{ }}` or `{{ today }}` are text.
fn find(s: &str) -> Vec<(usize, usize, &str)> {
    let name_char = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
    let (mut found, mut i) = (Vec::new(), 0);
    while let Some(o) = s[i..].find("{{") {
        let start = i + o;
        let inner = start + 2;
        let len: usize = s[inner..].chars().take_while(|c| name_char(*c)).map(char::len_utf8).sum();
        if len > 0 && s[inner + len..].starts_with("}}") {
            found.push((start, inner + len + 2, &s[inner..inner + len]));
            i = inner + len + 2;
        } else {
            i = start + 1;
        }
    }
    found
}

/// Read a placeholder's name; `Err` says why it isn't one LexiChat knows.
fn parse(name: &str) -> Result<Placeholder, String> {
    if let Some(d) = DATES.iter().find(|d| **d == name) { return Ok(Placeholder::Date(d)); }
    let unknown = || "is not a placeholder LexiChat knows. Use {{today}}, {{yesterday}}, {{now}}, \
        {{this_month}}, {{last_month}}, {{stepN}} or {{stepN.json.path}}".to_string();
    let Some(rest) = name.strip_prefix("step") else { return Err(unknown()) };
    let (num, tail) = match rest.split_once('.') { Some((n, t)) => (n, Some(t)), None => (rest, None) };
    if num.is_empty() || !num.chars().all(|c| c.is_ascii_digit()) { return Err(unknown()); }
    let n: usize = num.parse().map_err(|_| unknown())?;
    if n == 0 { return Err("refers to step 0: steps are numbered from 1".into()); }
    let path = match tail {
        None => None,
        Some("json") => Some(Vec::new()),
        Some(t) => match t.strip_prefix("json.") {
            Some(p) if p.split('.').all(|seg| !seg.is_empty()) => Some(p.split('.').map(String::from).collect()),
            _ => return Err(unknown()),
        },
    };
    Ok(Placeholder::Step { n, path })
}

fn date_value(name: &str, now: chrono::NaiveDateTime) -> String {
    use chrono::Datelike;
    let today = now.date();
    match name {
        "today" => today.format("%Y-%m-%d").to_string(),
        "yesterday" => (today - chrono::Duration::days(1)).format("%Y-%m-%d").to_string(),
        "now" => now.format("%Y-%m-%dT%H:%M").to_string(),
        "this_month" => today.format("%Y-%m").to_string(),
        _ => { // last_month
            let (y, m) = if today.month() == 1 { (today.year() - 1, 12) } else { (today.year(), today.month() - 1) };
            format!("{y:04}-{m:02}")
        }
    }
}

/// The value a placeholder stands for in step `step_no`; `Err` is the reason, without the name.
fn value_of(ph: &Placeholder, step_no: usize, outputs: &[Option<String>], now: chrono::NaiveDateTime) -> Result<Value, String> {
    let (n, path) = match ph {
        Placeholder::Date(d) => return Ok(Value::String(date_value(d, now))),
        Placeholder::Step { n, path } => (*n, path),
    };
    check_ref(n, step_no, |k| matches!(outputs.get(k - 1), Some(Some(_))))?;
    let Some(Some(text)) = outputs.get(n - 1) else { unreachable!("checked just above") };
    let Some(path) = path else { return Ok(Value::String(text.clone())) };
    let doc: Value = serde_json::from_str(crate::ollama::strip_http_status_line(text).trim())
        .map_err(|_| format!("reads step {n}'s output as JSON, but it is not JSON"))?;
    let mut v = &doc;
    for (i, seg) in path.iter().enumerate() {
        let next = match v {
            Value::Object(map) => map.get(seg),
            Value::Array(items) => seg.parse::<usize>().ok().and_then(|k| items.get(k)),
            _ => None,
        };
        v = next.ok_or_else(|| format!("finds nothing at `{}` in step {n}'s output", path[..=i].join(".")))?;
    }
    Ok(v.clone())
}

/// Whether step `step_no` may use step `n`'s output; `has_output(k)` says whether step k has one.
fn check_ref(n: usize, step_no: usize, has_output: impl Fn(usize) -> bool) -> Result<(), String> {
    if n == step_no { return Err("refers to the step itself: a step can only use earlier steps' output".into()); }
    if n > step_no { return Err(format!("refers to step {n}, a later step: a step can only use earlier steps' output")); }
    if !has_output(n) {
        return Err(format!("refers to step {n}, which has no output of its own: in a run of model \
            steps, only the last one has an output"));
    }
    Ok(())
}

/// One string with its placeholders filled in. A string that is exactly one placeholder takes the
/// value's own JSON type; inside longer text a value goes in as text (strings as they are, others
/// as compact JSON). The result is never scanned again, so fetched text can't add placeholders.
fn resolve_str(s: &str, step_no: usize, outputs: &[Option<String>], now: chrono::NaiveDateTime) -> Result<Value, String> {
    let found = find(s);
    let value = |name: &str| parse(name)
        .and_then(|ph| value_of(&ph, step_no, outputs, now))
        .map_err(|why| format!("Step {step_no}: {{{{{name}}}}} {why}"));
    if let [(0, end, name)] = found.as_slice() {
        if *end == s.len() { return value(name); }
    }
    let (mut out, mut last) = (String::new(), 0);
    for (start, end, name) in found {
        out.push_str(&s[last..start]);
        match value(name)? {
            Value::String(t) => out.push_str(&t),
            other => out.push_str(&other.to_string()),
        }
        last = end;
    }
    out.push_str(&s[last..]);
    Ok(Value::String(out))
}

/// Fill in the placeholders in step `step_no`'s arguments (1-based), in string values at any depth
/// but never in object keys. `outputs[i]` is step i+1's output, `None` when it has none of its own.
/// Anything that can't be filled in is an error naming the step and the placeholder: never "".
pub fn resolve_args(args: &Value, step_no: usize, outputs: &[Option<String>], now: chrono::NaiveDateTime) -> Result<Value, String> {
    Ok(match args {
        Value::String(s) => resolve_str(s, step_no, outputs, now)?,
        Value::Array(items) => Value::Array(items.iter()
            .map(|v| resolve_args(v, step_no, outputs, now)).collect::<Result<_, _>>()?),
        Value::Object(map) => Value::Object(map.iter()
            .map(|(k, v)| Ok((k.clone(), resolve_args(v, step_no, outputs, now)?))).collect::<Result<_, String>>()?),
        other => other.clone(),
    })
}

// ── Which steps have an output ────────────────────────────────────────────────

/// A step the model carries out: `text`, `tool`, or a type this version doesn't know, which the
/// model has always been given.
pub fn is_model_step(step: &crate::jobs::JobStep) -> bool { step.step_type != "fixed" }

/// For each step, whether it has an output later steps can use. A fixed step's output is its
/// tool's result. Consecutive model steps run as one segment, whose only output is its final text,
/// given to its last step.
pub fn has_output(steps: &[crate::jobs::JobStep]) -> Vec<bool> {
    (0..steps.len()).map(|i| !is_model_step(&steps[i]) || steps.get(i + 1).is_none_or(|next| !is_model_step(next))).collect()
}

// ── Checking a job when it is saved ───────────────────────────────────────────

/// The tools a job can run, by name, with their argument schemas.
#[derive(Debug, Default)]
pub struct JobTools {
    schemas: std::collections::HashMap<String, Value>,
    /// MCP servers whose tool lists are only known once the job connects to them: a tool whose
    /// name starts with one of these prefixes is accepted on save and checked when it runs.
    pub mcp_prefixes: Vec<String>,
    /// MCP tools switched off in the job's profile.
    pub disabled: Vec<String>,
}

impl JobTools {
    /// The built-in tools a job may have.
    pub fn builtins() -> Self {
        let mut t = Self::default();
        for tool in crate::tools::registry::BUILTIN_TOOLS {
            if let Some(schema) = tool.job_schema() { t.add_function(&schema); }
        }
        t
    }

    pub fn add(&mut self, name: &str, arguments_schema: Value) {
        self.schemas.insert(name.to_string(), arguments_schema);
    }

    /// Add a tool from its function schema, as sent to the model.
    pub fn add_function(&mut self, schema: &Value) {
        if let Some(name) = schema["function"]["name"].as_str() {
            self.add(name, schema["function"]["parameters"].clone());
        }
    }

    /// `None`: not available. `Some(None)`: an MCP tool, known only by its server's prefix.
    pub fn lookup(&self, name: &str) -> Option<Option<&Value>> {
        if self.disabled.iter().any(|d| d == name) { return None; }
        if let Some(schema) = self.schemas.get(name) { return Some(Some(schema)); }
        self.mcp_prefixes.iter().any(|p| name.len() > p.len() && name.starts_with(p.as_str())).then_some(None)
    }

    /// What `job` can run, as far as can be known without connecting to its MCP servers: built-in
    /// tools, plus its profile's APIs and MCP servers (or, for a job without a profile, the ones
    /// LexiChat has now, as it would use when the job runs).
    pub fn for_job(job: &crate::jobs::ScheduledJob, state: &crate::AppState) -> Result<Self, String> {
        let mut t = Self::builtins();
        if let Some(ctx) = &job.profile_context {
            for spec in crate::jobs::load_job_specs(&ctx.openapi_specs)? {
                for tool in &spec.tools { t.add_function(&tool.schema); }
            }
            t.mcp_prefixes = ctx.mcp_servers.iter().map(|s| crate::openapi::tool_prefix(&s.name)).collect();
            t.disabled = ctx.disabled_mcp_tools.clone();
        } else {
            for spec in state.openapi_specs.lock().unwrap().iter() {
                for tool in &spec.tools { t.add_function(&tool.schema); }
            }
            if let Ok(conns) = state.mcp_connections.try_lock() {
                for c in conns.values() {
                    for tool in c.tools.iter() { t.add_function(&tool.schema); }
                    t.mcp_prefixes.push(crate::openapi::tool_prefix(&c.config.name));
                }
            }
        }
        Ok(t)
    }
}

/// A stand-in for a whole-string placeholder when checking arguments against a schema: a value
/// of the type the schema wants, since the real one is only known when the job runs.
fn stand_in(schema: &Value) -> Value {
    if let Some(first) = schema["enum"].as_array().and_then(|e| e.first()) { return first.clone(); }
    let wanted = match &schema["type"] {
        Value::String(t) => Some(t.as_str()),
        Value::Array(ts) => ts.iter().filter_map(Value::as_str).find(|t| *t != "null"),
        _ => None,
    };
    match wanted {
        Some("integer" | "number") => serde_json::json!(1),
        Some("boolean") => Value::Bool(true),
        Some("object") => serde_json::json!({}),
        Some("array") => serde_json::json!([]),
        _ => Value::String("x".into()),
    }
}

/// `args` with every placeholder checked and replaced by a stand-in: a date placeholder by a date,
/// a step's output by a value of the type the schema wants there (or "x" inside longer text).
fn with_stand_ins(args: &Value, schema: &Value, step_no: usize, has_output: &[bool]) -> Result<Value, String> {
    let sample = chrono::NaiveDate::from_ymd_opt(2026, 1, 1).unwrap().and_hms_opt(9, 0, 0).unwrap();
    Ok(match args {
        Value::String(s) => {
            let found = find(s);
            let checked = |name: &str| parse(name)
                .and_then(|ph| match &ph {
                    Placeholder::Step { n, .. } => check_ref(*n, step_no, |k| has_output[k - 1]).map(|_| ph),
                    Placeholder::Date(_) => Ok(ph),
                })
                .map_err(|why| format!("Step {step_no}: {{{{{name}}}}} {why}"));
            if let [(0, end, name)] = found.as_slice() {
                if *end == s.len() {
                    return Ok(match checked(name)? {
                        Placeholder::Date(d) => Value::String(date_value(d, sample)),
                        Placeholder::Step { .. } => stand_in(schema),
                    });
                }
            }
            let (mut out, mut last) = (String::new(), 0);
            for (start, end, name) in found {
                out.push_str(&s[last..start]);
                match checked(name)? {
                    Placeholder::Date(d) => out.push_str(&date_value(d, sample)),
                    Placeholder::Step { .. } => out.push('x'),
                }
                last = end;
            }
            out.push_str(&s[last..]);
            Value::String(out)
        }
        Value::Array(items) => Value::Array(items.iter()
            .map(|v| with_stand_ins(v, &schema["items"], step_no, has_output)).collect::<Result<_, _>>()?),
        Value::Object(map) => Value::Object(map.iter()
            .map(|(k, v)| Ok((k.clone(), with_stand_ins(v, &schema["properties"][k], step_no, has_output)?)))
            .collect::<Result<_, String>>()?),
        other => other.clone(),
    })
}

/// Check a job's fixed steps before it is saved: each names a tool the job can run, its arguments
/// are a JSON object that fits the tool's schema (placeholders standing in for their values), and
/// every placeholder is well formed and refers to an earlier step that has an output. Text and
/// tool steps are left to the model, as before. `Err` is the message to show, naming the step.
pub fn validate_steps(steps: &[crate::jobs::JobStep], allow_code_exec: bool, tools: &JobTools) -> Result<(), String> {
    let outputs = has_output(steps);
    for (i, step) in steps.iter().enumerate().filter(|(_, s)| !is_model_step(s)) {
        let no = i + 1;
        let tool = step.tool_name.as_deref().map(str::trim).unwrap_or("");
        if tool.is_empty() { return Err(format!("Step {no}: a fixed step needs a tool.")); }
        let Some(args @ Value::Object(_)) = &step.tool_args else {
            return Err(format!("Step {no}: the arguments for {tool} must be a JSON object, such as \
                {{\"path\": \"/notes.md\"}}, or {{}} for none."));
        };
        let Some(schema) = tools.lookup(tool) else {
            return Err(format!("Step {no}: the tool '{tool}' is not available to this job. It must be a \
                built-in tool jobs can use, or come from one of the job's profile's APIs or MCP servers \
                and be switched on."));
        };
        if tool == "run_python" && !allow_code_exec {
            return Err(format!("Step {no}: run_python only runs in a job with 'Allow this job to run code' switched on."));
        }
        let stood_in = with_stand_ins(args, schema.unwrap_or(&Value::Null), no, &outputs)?;
        if let Some(schema) = schema {
            let coerced = crate::mcp::coerce_args_to_schema(&stood_in, schema);
            crate::mcp::validate_args_against_schema(tool, &coerced, schema).map_err(|msg| {
                let problems = msg.split_once('\n').map(|(_, rest)| rest).unwrap_or(&msg);
                format!("Step {no}: the arguments don't fit {tool}:\n{problems}")
            })?;
        }
    }
    Ok(())
}

/// The check `save_job` makes. A job without fixed steps is saved as before, unchecked.
pub fn check_job(job: &crate::jobs::ScheduledJob, state: &crate::AppState) -> Result<(), String> {
    if job.steps.iter().all(is_model_step) { return Ok(()); }
    validate_steps(&job.steps, job.allow_code_exec, &JobTools::for_job(job, state)?)
}

#[cfg(test)]
mod tests {
    use crate::jobs::{compile_steps, JobStep};

    fn step(id: &str, step_type: &str, instruction: Option<&str>, tool: Option<&str>, hint: Option<&str>) -> JobStep {
        serde_json::from_value(serde_json::json!({
            "id": id, "step_type": step_type, "instruction": instruction, "tool_name": tool, "tool_hint": hint,
        })).unwrap()
    }

    // ── Phase 1: data model and compatibility ─────────────────────────────────

    /// Written before fixed steps existed: what text and tool steps compile to must not change.
    #[test]
    fn compile_steps_unchanged_for_text_and_tool_steps() {
        let steps = vec![
            step("a", "text", Some("Look at the inbox"), None, None),
            step("b", "tool", Some("Read the notes"), Some("read_file"), Some("path=/tmp/notes.md")),
            step("c", "tool", None, Some("get_current_datetime"), Some("   ")),
            step("d", "text", Some("  Write a summary  "), None, None),
        ];
        assert_eq!(compile_steps(&steps), "Execute the following 4 steps IN ORDER. Do not skip any step.\n\
After each step output: checkmark Step N complete: [one line summary]\n\n\
STEP 1 — Look at the inbox\n\n\
STEP 2 — Read the notes\nCall tool: read_file\nArguments hint: path=/tmp/notes.md\n\n\
STEP 3 — \nCall tool: get_current_datetime\n\n\
STEP 4 — Write a summary");
        assert_eq!(compile_steps(&steps[..1]), "Execute the following 1 step IN ORDER. Do not skip any step.\n\
After each step output: checkmark Step N complete: [one line summary]\n\n\
STEP 1 — Look at the inbox");
    }

    /// A job saved by the current version, before fixed steps.
    const OLD_JOB: &str = r#"{
        "id": "j1", "name": "Morning", "enabled": true, "schedule": { "type": "Manual" },
        "prompt": "", "model": "m", "system_prompt": null, "enabled_builtin_tools": [],
        "output_file": null, "created_at": "2026-12-01T08:00:00Z", "last_run_at": null,
        "steps": [
            { "id": "s1", "step_type": "text", "instruction": "Say hello" },
            { "id": "s2", "step_type": "tool", "instruction": "Read it", "tool_name": "read_file", "tool_hint": "path=/x" }
        ]
    }"#;

    #[test]
    fn old_job_without_tool_args_loads_unchanged() {
        let job: crate::jobs::ScheduledJob = serde_json::from_str(OLD_JOB).unwrap();
        assert_eq!(job.steps.len(), 2);
        assert!(job.steps.iter().all(|s| s.tool_args.is_none()));
        assert_eq!(job.steps[1].tool_name.as_deref(), Some("read_file"));
        assert_eq!(job.steps[1].tool_hint.as_deref(), Some("path=/x"));
    }

    #[test]
    fn fixed_step_round_trips_through_json() {
        let fixed: JobStep = serde_json::from_value(serde_json::json!({
            "id": "f1", "step_type": "fixed", "instruction": "Get crimes", "tool_name": "police_street_crimes",
            "tool_args": { "lat": 51.5, "lng": -0.12, "date": "{{last_month}}", "nested": { "a": [1, "{{step1}}"] } },
        })).unwrap();
        let back: JobStep = serde_json::from_str(&serde_json::to_string(&fixed).unwrap()).unwrap();
        assert_eq!(back.step_type, "fixed");
        assert_eq!(back.tool_name.as_deref(), Some("police_street_crimes"));
        assert_eq!(back.tool_args, fixed.tool_args);
        assert_eq!(back.tool_args.unwrap()["nested"]["a"][1], "{{step1}}");
    }

    #[test]
    fn old_job_run_without_new_trace_field_loads() {
        let run: crate::jobs::JobRun = serde_json::from_value(serde_json::json!({
            "id": "r1", "job_id": "j1", "job_name": "Morning",
            "started_at": "2026-12-01T08:00:00Z", "finished_at": "2026-12-01T08:01:00Z", "duration_ms": 60000,
            "status": "Success", "output": "Hello", "error": null,
            "trace": [{ "step": 0, "llm_text": "Hi", "tool_calls": [{ "name": "read_file", "args": "{}", "result": "x" }] }],
        })).unwrap();
        assert_eq!(run.trace.len(), 1);
        assert!(!run.trace[0].without_model);
    }

    // ── Phase 2: placeholders ─────────────────────────────────────────────────

    use super::resolve_args;
    use serde_json::json;

    fn at(y: i32, m: u32, d: u32, h: u32, min: u32) -> chrono::NaiveDateTime {
        chrono::NaiveDate::from_ymd_opt(y, m, d).unwrap().and_hms_opt(h, min, 0).unwrap()
    }
    fn noon() -> chrono::NaiveDateTime { at(2026, 12, 22, 14, 5) }
    fn outs(v: &[Option<&str>]) -> Vec<Option<String>> { v.iter().map(|o| o.map(String::from)).collect() }
    /// Resolve `args` as step `n`, after steps with these outputs.
    fn resolve(args: serde_json::Value, n: usize, earlier: &[Option<&str>]) -> Result<serde_json::Value, String> {
        resolve_args(&args, n, &outs(earlier), noon())
    }

    #[test]
    fn today_yesterday_now_this_month_last_month_resolve() {
        let r = resolve(json!({ "a": "{{today}}", "b": "{{yesterday}}", "c": "{{now}}",
            "d": "{{this_month}}", "e": "{{last_month}}" }), 1, &[]).unwrap();
        assert_eq!(r, json!({ "a": "2026-12-22", "b": "2026-12-21", "c": "2026-12-22T14:05",
            "d": "2026-12", "e": "2026-11" }));
    }

    #[test]
    fn last_month_in_january_is_previous_december() {
        let r = resolve_args(&json!({ "m": "{{last_month}}", "t": "{{this_month}}" }), 1, &[], at(2027, 1, 15, 9, 0)).unwrap();
        assert_eq!(r, json!({ "m": "2026-12", "t": "2027-01" }));
    }

    #[test]
    fn yesterday_on_first_of_month_crosses_month_and_year() {
        let r = resolve_args(&json!({ "y": "{{yesterday}}" }), 1, &[], at(2027, 1, 1, 0, 30)).unwrap();
        assert_eq!(r["y"], "2026-12-31");
        let r = resolve_args(&json!({ "y": "{{yesterday}}" }), 1, &[], at(2026, 3, 1, 12, 0)).unwrap();
        assert_eq!(r["y"], "2026-02-28");
    }

    #[test]
    fn step_text_placeholder_inserts_full_output() {
        let long = "x".repeat(20_000);
        let r = resolve(json!({ "content": "{{step1}}", "note": "Report: {{step1}}" }), 2, &[Some(&long)]).unwrap();
        assert_eq!(r["content"].as_str().unwrap().len(), 20_000);
        assert_eq!(r["note"].as_str().unwrap(), format!("Report: {long}"));
    }

    #[test]
    fn step_json_path_reads_nested_object_and_array_index() {
        let out = r#"{"results": [{"name": "A"}, {"name": "B", "tags": ["x", "y"]}]}"#;
        let r = resolve(json!({ "n": "{{step1.json.results.1.name}}", "t": "{{step1.json.results.1.tags.0}}" }), 2, &[Some(out)]).unwrap();
        assert_eq!(r, json!({ "n": "B", "t": "x" }));
    }

    #[test]
    fn http_status_line_is_stripped_before_json_parse() {
        let out = "HTTP 200\n{\n  \"count\": 7\n}";
        assert_eq!(resolve(json!({ "c": "{{step1.json.count}}" }), 2, &[Some(out)]).unwrap()["c"], 7);
    }

    #[test]
    fn whole_string_placeholder_keeps_number_type() {
        let r = resolve(json!({ "c": "{{step1.json.count}}", "f": "{{step1.json.ratio}}" }), 2, &[Some(r#"{"count": 7, "ratio": 0.5}"#)]).unwrap();
        assert_eq!(r, json!({ "c": 7, "f": 0.5 }));
        assert!(r["c"].is_u64());
    }

    #[test]
    fn whole_string_placeholder_keeps_object_type() {
        let r = resolve(json!({ "o": "{{step1.json.where}}", "all": "{{step1.json}}" }), 2, &[Some(r#"{"where": {"lat": 1, "ok": true}}"#)]).unwrap();
        assert_eq!(r["o"], json!({ "lat": 1, "ok": true }));
        assert_eq!(r["all"], json!({ "where": { "lat": 1, "ok": true } }));
    }

    #[test]
    fn embedded_placeholder_inserts_text_and_compact_json() {
        let out = r#"{"name": "Ann", "n": 3, "where": {"lat": 1, "lng": 2}}"#;
        let r = resolve(json!({ "s": "Hi {{step1.json.name}}, n={{step1.json.n}}, at {{step1.json.where}}." }), 2, &[Some(out)]).unwrap();
        assert_eq!(r["s"], r#"Hi Ann, n=3, at {"lat":1,"lng":2}."#);
    }

    #[test]
    fn placeholders_resolve_at_any_depth_but_not_in_keys() {
        let r = resolve(json!({ "{{today}}": "{{today}}", "a": [{ "b": ["{{this_month}}", 5, null] }] }), 1, &[]).unwrap();
        assert_eq!(r, json!({ "{{today}}": "2026-12-22", "a": [{ "b": ["2026-12", 5, null] }] }));
    }

    #[test]
    fn substituted_text_is_not_rescanned() {
        let page = "Today is {{today}} and step one said {{step1}}";
        let r = resolve(json!({ "whole": "{{step2}}", "inside": "Page: {{step2}}" }), 3, &[Some("first"), Some(page)]).unwrap();
        assert_eq!(r["whole"], page);
        assert_eq!(r["inside"], format!("Page: {page}"));
    }

    #[test]
    fn json_like_braces_and_spaced_braces_are_left_alone() {
        let args = json!({ "a": "{ \"a\": 1 }", "b": "{{ }}", "c": "{{ today }}", "d": "{{\"a\":1}}", "e": "{{}}", "f": "}}{{" });
        assert_eq!(resolve(args.clone(), 1, &[]).unwrap(), args);
    }

    #[test]
    fn unknown_placeholder_is_an_error_naming_it() {
        let e = resolve(json!({ "a": "{{tomorrow}}" }), 3, &[Some("x"), Some("y")]).unwrap_err();
        assert!(e.contains("Step 3") && e.contains("{{tomorrow}}"), "{e}");
        let e = resolve(json!({ "a": "{{step1.text}}" }), 3, &[Some("x"), Some("y")]).unwrap_err();
        assert!(e.contains("{{step1.text}}"), "{e}");
    }

    #[test]
    fn missing_json_path_is_an_error_naming_the_path() {
        let e = resolve(json!({ "a": "{{step1.json.results.5.name}}" }), 2, &[Some(r#"{"results": [{"name": "A"}]}"#)]).unwrap_err();
        assert!(e.contains("Step 2") && e.contains("{{step1.json.results.5.name}}") && e.contains("results.5"), "{e}");
    }

    #[test]
    fn json_access_on_non_json_output_is_an_error() {
        let e = resolve(json!({ "a": "{{step1.json.count}}" }), 2, &[Some("Seven things happened.")]).unwrap_err();
        assert!(e.contains("Step 2") && e.contains("{{step1.json.count}}") && e.contains("not JSON"), "{e}");
    }

    #[test]
    fn reference_to_later_or_same_step_is_an_error() {
        let e = resolve(json!({ "a": "{{step2}}" }), 2, &[Some("x")]).unwrap_err();
        assert!(e.contains("Step 2") && e.contains("{{step2}}") && e.contains("itself"), "{e}");
        let e = resolve(json!({ "a": "{{step5.json.x}}" }), 2, &[Some("x")]).unwrap_err();
        assert!(e.contains("{{step5.json.x}}") && e.contains("later"), "{e}");
        let e = resolve(json!({ "a": "{{step0}}" }), 2, &[Some("x")]).unwrap_err();
        assert!(e.contains("{{step0}}"), "{e}");
    }

    #[test]
    fn reference_to_non_final_step_in_model_segment_is_an_error() {
        // Steps 1 and 2 were one model segment: only step 2 has an output.
        let e = resolve(json!({ "a": "{{step1}}" }), 3, &[None, Some("report")]).unwrap_err();
        assert!(e.contains("Step 3") && e.contains("{{step1}}") && e.contains("no output"), "{e}");
        assert_eq!(resolve(json!({ "a": "{{step2}}" }), 3, &[None, Some("report")]).unwrap()["a"], "report");
    }

    #[test]
    fn multiple_placeholders_in_one_string_all_resolve() {
        let r = resolve(json!({ "p": "/b/{{today}}-{{step1}}-{{step1.json.k}}.md" }), 2, &[Some(r#"{"k":"v"}"#)]).unwrap();
        assert_eq!(r["p"], r#"/b/2026-12-22-{"k":"v"}-v.md"#);
    }

    // ── Phase 3: validation on save ───────────────────────────────────────────

    use super::{validate_steps, JobTools};

    fn fixed(tool: Option<&str>, args: Option<serde_json::Value>) -> JobStep {
        serde_json::from_value(json!({ "id": "f", "step_type": "fixed", "tool_name": tool, "tool_args": args })).unwrap()
    }
    fn text(instruction: &str) -> JobStep { step("t", "text", Some(instruction), None, None) }
    /// Built-in tools plus one API tool with a number field and one MCP server known only by name.
    fn tools() -> JobTools {
        let mut t = JobTools::builtins();
        t.add("counts_get", json!({ "type": "object", "properties": {
            "count": { "type": "integer" }, "when": { "type": "string" }, "on": { "type": "boolean" } },
            "required": ["count"] }));
        t.mcp_prefixes.push("office_".into());
        t.disabled.push("office_delete_all".into());
        t
    }
    fn check(steps: &[JobStep]) -> Result<(), String> { validate_steps(steps, false, &tools()) }

    #[test]
    fn fixed_step_without_tool_is_rejected() {
        let e = check(&[fixed(None, Some(json!({})))]).unwrap_err();
        assert!(e.contains("Step 1") && e.contains("tool"), "{e}");
        assert!(check(&[fixed(Some("  "), Some(json!({})))]).is_err());
    }

    #[test]
    fn fixed_step_args_must_be_an_object() {
        for args in [None, Some(json!([1])), Some(json!("path=/x")), Some(json!(null))] {
            let e = check(&[fixed(Some("get_current_datetime"), args.clone())]).unwrap_err();
            assert!(e.contains("Step 1") && e.contains("JSON object"), "{args:?}: {e}");
        }
        assert_eq!(check(&[fixed(Some("get_current_datetime"), Some(json!({})))]), Ok(()));
    }

    #[test]
    fn fixed_step_unknown_tool_is_rejected() {
        let e = check(&[text("hi"), fixed(Some("no_such_tool"), Some(json!({})))]).unwrap_err();
        assert!(e.contains("Step 2") && e.contains("no_such_tool"), "{e}");
    }

    #[test]
    fn fixed_step_tool_not_available_to_job_is_rejected() {
        // A built-in jobs can't use, an MCP tool switched off in the profile, an API not in it.
        for name in ["create_artifact", "office_delete_all", "other_api_get"] {
            let e = check(&[fixed(Some(name), Some(json!({})))]).unwrap_err();
            assert!(e.contains("Step 1") && e.contains(name) && e.contains("not available"), "{e}");
        }
        // An MCP tool is known by its server's prefix until the job runs.
        assert_eq!(check(&[fixed(Some("office_list_orders"), Some(json!({ "any": 1 })))]), Ok(()));
    }

    #[test]
    fn fixed_step_args_failing_schema_are_rejected() {
        let e = check(&[fixed(Some("counts_get"), Some(json!({ "when": "today" })))]).unwrap_err();
        assert!(e.contains("Step 1") && e.contains("counts_get") && e.contains("count"), "{e}");
        let e = check(&[fixed(Some("counts_get"), Some(json!({ "count": "many" })))]).unwrap_err();
        assert!(e.contains("count"), "{e}");
        assert!(check(&[fixed(Some("read_file"), Some(json!({})))]).is_err(), "read_file needs a path");
        // Numbers written as text are fixed up, as they are for the model.
        assert_eq!(check(&[fixed(Some("counts_get"), Some(json!({ "count": "7" })))]), Ok(()));
    }

    #[test]
    fn placeholder_values_satisfy_schema_types_during_validation() {
        let steps = [
            fixed(Some("get_current_datetime"), Some(json!({}))),
            fixed(Some("counts_get"), Some(json!({ "count": "{{step1.json.count}}", "on": "{{step1.json.on}}",
                "when": "{{today}} at {{step1.json.time}}" }))),
        ];
        assert_eq!(check(&steps), Ok(()));
        // Placeholders are still checked: a later step, itself, a step with no output, a bad name.
        let model_pair = [text("a"), text("b")];
        for (bad, why) in [("{{step3}}", "later"), ("{{step2}}", "itself"), ("{{tomorrow}}", "not a placeholder")] {
            let steps = [fixed(Some("get_current_datetime"), Some(json!({}))),
                fixed(Some("counts_get"), Some(json!({ "count": 1, "when": bad })))];
            let e = check(&steps).unwrap_err();
            assert!(e.contains("Step 2") && e.contains(bad) && e.contains(why), "{e}");
        }
        let steps = [model_pair[0].clone(), model_pair[1].clone(), fixed(Some("counts_get"), Some(json!({ "count": 1, "when": "{{step1}}" })))];
        let e = check(&steps).unwrap_err();
        assert!(e.contains("Step 3") && e.contains("{{step1}}") && e.contains("no output"), "{e}");
        let steps = [model_pair[0].clone(), model_pair[1].clone(), fixed(Some("counts_get"), Some(json!({ "count": 1, "when": "{{step2}}" })))];
        assert_eq!(check(&steps), Ok(()));
    }

    #[test]
    fn fixed_run_python_requires_allow_code_exec() {
        let steps = [fixed(Some("run_python"), Some(json!({ "code": "print(1)" })))];
        let e = validate_steps(&steps, false, &tools()).unwrap_err();
        assert!(e.contains("Step 1") && e.contains("run_python") && e.contains("Allow this job to run code"), "{e}");
        assert_eq!(validate_steps(&steps, true, &tools()), Ok(()));
    }

    #[test]
    fn text_and_tool_steps_are_not_checked_here() {
        // Only fixed steps are validated: a tool step's name is the model's business, as before.
        assert_eq!(check(&[step("a", "tool", None, Some("anything_at_all"), None), text("x")]), Ok(()));
    }
}
