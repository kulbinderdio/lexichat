//! Approval policy for tool calls (harness item 5).
//!
//! Every tool call — from the agent loop or from inside a `run_python` script — passes through
//! `ollama::dispatch_tool`, which asks [`decide`] first. Reads run freely; deletes, overwrites,
//! moves, wiki deletes, API writes, untrusted MCP tools and each Python script need an answer.
//!
//! The prompt is built here from the call's REAL arguments (the resolved path, the request URL,
//! the email recipient, the MCP server's address) — never from the model's own words, which a web
//! page or email it read could have written. A remembered approval covers exactly one action
//! (see [`ApprovalRequest::key`]) and lives only in memory, so it ends with the session.

use serde::Serialize;
use serde_json::Value;

use crate::tools::registry::{self, Risk};

/// Permissions a scheduled job was given in advance. Jobs never prompt: nobody is there to answer.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JobGrants {
    /// May run `run_python` (the job's "allow code execution" switch).
    pub code_exec: bool,
    /// May delete, overwrite, move, and make API / MCP writes (the job's "allow changes" switch).
    pub changes: bool,
    /// Without `changes`: the particular actions the user picked for this job.
    #[serde(default)]
    pub allowed: Vec<Allowed>,
}

/// One action a job may take without the "allow changes" switch.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Allowed {
    /// Call this API operation or MCP tool. Never a built-in tool: "any file" is not one action.
    Tool { tool: String },
    /// Overwrite this one file.
    Overwrite { path: String },
}

impl JobGrants {
    /// May the job make this call, which would ask in a chat?
    pub fn allow(&self, name: &str, args: &Value, facts: &ToolFacts) -> bool {
        if name == "run_python" { return self.code_exec; }
        self.changes || self.allowed.iter().any(|a| match a {
            Allowed::Tool { tool } => tool == name && matches!(facts, ToolFacts::OpenApi { .. } | ToolFacts::Mcp { .. }),
            // Compared as the real files they are, so neither `..` nor a link reaches another one.
            Allowed::Overwrite { path } => name == "write_file"
                && args.get("path").and_then(|p| p.as_str()).and_then(|p| std::fs::canonicalize(p).ok())
                    .is_some_and(|asked| std::fs::canonicalize(path).is_ok_and(|ok| ok == asked)),
        })
    }
}

/// A bare bool is the code-execution grant alone — what callers passed before `changes` existed.
impl From<bool> for JobGrants {
    fn from(code_exec: bool) -> Self { Self { code_exec, ..Self::default() } }
}

/// Who would answer a prompt for this call.
#[derive(Clone, Debug, PartialEq)]
pub enum Asker {
    /// A chat (including code run from a chat): the user can be asked.
    User,
    /// A scheduled job: no one can be asked; only its advance grants count.
    Job(JobGrants),
}

/// What the registries say about the tool being called. Gathered by the dispatcher from the
/// real OpenAPI specs and MCP connections, so the model cannot describe its way past it.
#[derive(Clone, Debug)]
pub enum ToolFacts {
    Builtin,
    /// `read_only`: the user marked this request as one that only reads (`read_only_paths`).
    OpenApi { method: String, url: String, read_only: bool },
    Mcp { server: String, address: String, raw_name: String, trusted: bool, read_only: bool, destructive: bool },
    Sparql,
    Other,
}

/// What the chat has been exposed to (harness item 8). Once it has read text from outside —
/// a web page, search results, an API, SPARQL or MCP result — that text may carry planted
/// instructions, so anything that can send information out asks first.
#[derive(Clone, Debug, Default)]
pub struct Caution {
    /// The chat has read untrusted text. Held in app state, not the messages, so trimming the
    /// context cannot clear it; cleared by New chat.
    pub untrusted_read: bool,
    /// Sites the user allowed for the rest of this run ("Allow this site for this run").
    pub allowed_hosts: std::collections::HashSet<String>,
}

/// Shown in every prompt the caution causes, so the user knows why the app is asking.
pub const CAUTION_REASON: &str = "This chat has read text from outside (a web page, search results, \
    an API or MCP result). That text could contain hidden instructions telling the assistant to \
    send your information somewhere, so anything that can send data out needs your OK.";

/// Does this tool bring text from outside into the conversation?
pub fn reads_untrusted(name: &str, facts: &ToolFacts) -> bool {
    registry::find(name).is_some_and(|t| t.risk == Risk::Web)
        || matches!(facts, ToolFacts::OpenApi { .. } | ToolFacts::Mcp { .. } | ToolFacts::Sparql)
}

/// The same question for a tool result found in a saved chat (no registries to ask): anything
/// that is not one of LexiChat's own local tools counts as outside text.
pub fn untrusted_result_name(name: &str) -> bool {
    let local = matches!(name, "find_tools" | "use_skill" | crate::job_memory::TOOL)
        || registry::find(name).is_some_and(|t| t.risk != Risk::Web);
    !local
}

/// The host of an http(s) address, lower-cased.
pub fn host_of(url: &str) -> Option<String> {
    let rest = url.split_once("://")?.1;
    let host = rest.split(['/', '?', '#']).next()?.rsplit('@').next()?;
    let host = host.split(':').next()?.to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Detail {
    pub label: String,
    pub value: String,
}

fn detail(label: &str, value: impl Into<String>) -> Detail {
    Detail { label: label.into(), value: value.into() }
}

/// The prompt shown to the user, sent with the `agent-permission-request` event.
#[derive(Clone, Debug, Serialize)]
pub struct ApprovalRequest {
    /// Set by the dispatcher when the prompt is raised.
    pub id: u64,
    pub title: String,
    pub tool: String,
    pub details: Vec<Detail>,
    /// The script, for run_python.
    pub code: Option<String>,
    /// For a web fetch asked because of the caution: the site, so the prompt can offer "Allow this
    /// site for this run".
    pub host: Option<String>,
    /// "Allow for this session" covers every call to this tool, not only this exact one: set on
    /// MCP prompts, so the prompt can say so.
    pub whole_tool: bool,
    /// Identifies this exact action for "allow for this session": the tool, what it acts on
    /// (resolved path, URL, server address) and its exact arguments. Never sent to the webview.
    #[serde(skip)]
    pub key: String,
}

#[derive(Debug)]
pub enum Decision {
    Allow,
    Ask(ApprovalRequest),
}

/// Decide whether `name(args)` may run straight away. `allow_list` is the file tools' folder list
/// (a file outside it is refused by the tool itself, so asking about it would only add noise).
pub fn decide(name: &str, args: &Value, facts: &ToolFacts, allow_list: &[String]) -> Decision {
    decide_with(name, args, facts, allow_list, &Caution::default())
}

/// [`decide`], plus the caution rule (harness item 8): after untrusted text, anything that can
/// send information out asks, and says why. The rule — not the "data, not instructions" label on
/// the text — is the protection.
pub fn decide_with(name: &str, args: &Value, facts: &ToolFacts, allow_list: &[String], caution: &Caution) -> Decision {
    let base = decide_base(name, args, facts, allow_list);
    if !caution.untrusted_read { return base; }
    let why = || detail("Why", CAUTION_REASON);
    match (base, name, facts) {
        // Already asking because it sends something out: add the reason.
        (Decision::Ask(mut r), _, ToolFacts::OpenApi { .. } | ToolFacts::Mcp { .. }) => {
            r.details.push(why());
            Decision::Ask(r)
        }
        (Decision::Ask(r), _, _) => Decision::Ask(r),
        // A web address can carry data out in its path or query.
        (Decision::Allow, "fetch_webpage", _) => {
            let url = args.get("url").and_then(|u| u.as_str()).unwrap_or("");
            let host = host_of(url);
            if host.as_ref().is_some_and(|h| caution.allowed_hosts.contains(h)) { return Decision::Allow; }
            match ask(name, args, "Open this web address?", vec![detail("Address", url), why()], None) {
                Decision::Ask(mut r) => { r.host = host; Decision::Ask(r) }
                d => d,
            }
        }
        // A trusted server's tools ran freely; after untrusted text only read-only ones do.
        (Decision::Allow, _, ToolFacts::Mcp { server, address, raw_name, read_only: false, .. }) => {
            let mut d = vec![detail("Server", format!("{server} ({address})")), detail("Tool", raw_name.clone())];
            d.extend(recipients(args));
            d.push(detail("Arguments", pretty(args)));
            d.push(why());
            ask(name, args, &format!("Run a tool on {server}?"), d, None)
        }
        (d, _, _) => d,
    }
}

fn decide_base(name: &str, args: &Value, facts: &ToolFacts, allow_list: &[String]) -> Decision {
    let path_ok = |p: &str| !p.is_empty() && crate::tools::check_path(p, allow_list).is_ok();
    let shown = |p: &str| std::fs::canonicalize(p)
        .map(|c| c.to_string_lossy().to_string()).unwrap_or_else(|_| p.to_string());
    let arg = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("");

    match (name, facts) {
        ("delete_file", _) if path_ok(arg("path")) =>
            ask(name, args, "Move this file to the bin?", vec![detail("File", shown(arg("path")))], None),
        ("move_file", _) if path_ok(arg("source")) && path_ok(arg("destination")) => {
            let mut d = vec![detail("From", shown(arg("source"))), detail("To", shown(arg("destination")))];
            if std::path::Path::new(arg("destination")).exists() {
                d.push(detail("Replaces", "an existing file at the destination"));
            }
            ask(name, args, "Move this file?", d, None)
        }
        // Creating a new file is not an overwrite: only an existing file asks.
        ("write_file", _) if path_ok(arg("path")) && std::path::Path::new(arg("path")).is_file() => {
            let old = std::fs::metadata(arg("path")).map(|m| m.len()).unwrap_or(0);
            ask(name, args, "Overwrite this file?", vec![
                detail("File", shown(arg("path"))),
                detail("Size", format!("{old} bytes now → {} bytes", arg("content").len())),
            ], None)
        }
        ("wiki_delete", _) =>
            ask(name, args, "Delete this wiki page?", vec![detail("Page", arg("path"))], None),
        ("run_python", _) if !arg("code").trim().is_empty() =>
            ask(name, args, "Run this Python script?", vec![], Some(arg("code").to_string())),
        // Some searches are POSTs. One the user marked as only reading runs like a GET; the mark
        // means nothing on a method that exists to change or delete.
        (_, ToolFacts::OpenApi { method, read_only: true, .. }) if method.eq_ignore_ascii_case("POST") => Decision::Allow,
        (_, ToolFacts::OpenApi { method, url, .. }) if !is_read_method(method) => {
            let mut d = vec![detail("Request", format!("{} {url}", method.to_uppercase()))];
            d.extend(recipients(args));
            d.push(detail("Sends", pretty(args)));
            ask(name, args, "Send this request?", d, None)
        }
        // A read-only hint is a claim by the server: it counts only for a server the user trusts.
        // A destructive hint always counts.
        (_, ToolFacts::Mcp { server, address, raw_name, trusted, read_only: _, destructive }) => {
            if *trusted && !*destructive { return Decision::Allow; }
            let mut d = vec![detail("Server", format!("{server} ({address})")), detail("Tool", raw_name.clone())];
            d.extend(recipients(args));
            d.push(detail("Arguments", pretty(args)));
            ask(name, args, &format!("Run a tool on {server}?"), d, None)
        }
        _ => Decision::Allow,
    }
}

fn is_read_method(m: &str) -> bool {
    matches!(m.to_ascii_uppercase().as_str(), "GET" | "HEAD" | "OPTIONS")
}

fn ask(name: &str, args: &Value, title: &str, details: Vec<Detail>, code: Option<String>) -> Decision {
    let target = details.iter().map(|d| format!("{}={}", d.label, d.value)).collect::<Vec<_>>().join("\u{1}");
    let key = format!("{name}\u{0}{target}\u{0}{}", canonical(args));
    Decision::Ask(ApprovalRequest { id: 0, title: title.into(), tool: name.into(), details, code, host: None, whole_tool: false, key })
}

/// Arguments as JSON with object keys sorted, so the same action always has the same key.
fn canonical(v: &Value) -> String {
    fn sort(v: &Value) -> Value {
        match v {
            Value::Object(m) => {
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|k| (k.clone(), sort(&m[k]))).collect())
            }
            Value::Array(a) => Value::Array(a.iter().map(sort).collect()),
            other => other.clone(),
        }
    }
    sort(v).to_string()
}

fn pretty(args: &Value) -> String {
    let s = serde_json::to_string_pretty(args).unwrap_or_default();
    if s.chars().count() > 4000 { format!("{}\n… (shortened)", s.chars().take(4000).collect::<String>()) } else { s }
}

/// Email recipients found in the arguments: plain `to`/`cc`/`bcc`/`recipient(s)` fields, and the
/// headers of an encoded message (Gmail's `raw` is base64url RFC 2822 — the model's summary of it
/// is not shown, the decoded `To:` is).
fn recipients(args: &Value) -> Vec<Detail> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    fn walk(v: &Value, out: &mut Vec<Detail>, seen: &mut std::collections::HashSet<String>) {
        match v {
            Value::Object(m) => for (k, x) in m {
                let lk = k.to_ascii_lowercase();
                if matches!(lk.as_str(), "to" | "cc" | "bcc" | "recipient" | "recipients") {
                    let val = match x { Value::String(s) => s.clone(), other => other.to_string() };
                    if seen.insert(format!("{lk}:{val}")) { out.push(detail("Recipient", val)); }
                } else {
                    walk(x, out, seen);
                }
            },
            Value::Array(a) => for x in a { walk(x, out, seen) },
            Value::String(s) if s.len() >= 16 => {
                if let Some(headers) = decode_message_headers(s) {
                    for (h, val) in headers {
                        if seen.insert(format!("{h}:{val}")) {
                            out.push(detail(if h == "subject" { "Subject" } else { "Recipient" }, val));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    walk(args, &mut out, &mut seen);
    out
}

fn decode_message_headers(s: &str) -> Option<Vec<(String, String)>> {
    use base64::Engine as _;
    use base64::engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD, STANDARD_NO_PAD};
    let t = s.trim();
    let bytes = [URL_SAFE_NO_PAD, URL_SAFE, STANDARD, STANDARD_NO_PAD].iter()
        .find_map(|e| e.decode(t).ok())?;
    let text = String::from_utf8(bytes).ok()?;
    let head = text.split("\r\n\r\n").next()?.split("\n\n").next()?;
    let found: Vec<(String, String)> = head.lines().filter_map(|l| {
        let (h, v) = l.split_once(':')?;
        let h = h.trim().to_ascii_lowercase();
        matches!(h.as_str(), "to" | "cc" | "bcc" | "subject").then(|| (h, v.trim().to_string()))
    }).collect();
    found.iter().any(|(h, _)| h != "subject").then_some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn key(d: Decision) -> String {
        match d { Decision::Ask(r) => r.key, Decision::Allow => panic!("expected a prompt") }
    }

    fn folder() -> (tempfile::TempDir, std::path::PathBuf, Vec<String>) {
        let t = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(t.path()).unwrap();
        let list = vec![base.to_string_lossy().to_string()];
        (t, base, list)
    }

    /// "Allow for this session" remembers one action. It must not stretch to another file,
    /// another recipient or another server.
    #[test]
    fn a_remembered_approval_does_not_cover_another_file_recipient_or_server() {
        let (_t, base, list) = folder();
        for f in ["a.txt", "b.txt"] { std::fs::write(base.join(f), "x").unwrap(); }
        let del = |f: &str| decide("delete_file",
            &json!({ "path": base.join(f).to_string_lossy() }), &ToolFacts::Builtin, &list);
        let remembered: std::collections::HashSet<String> = [key(del("a.txt"))].into();
        assert!(remembered.contains(&key(del("a.txt"))), "the same action matches");
        assert!(!remembered.contains(&key(del("b.txt"))), "another file does not");

        let api = ToolFacts::OpenApi { method: "POST".into(), url: "https://mail.example/send".into(), read_only: false };
        let send = |to: &str| decide("mail_send", &json!({ "to": to, "body": "hi" }), &api, &list);
        assert_ne!(key(send("a@example.com")), key(send("b@example.com")), "another recipient does not");

        let on = |address: &str| ToolFacts::Mcp { server: "Files".into(), address: address.into(),
            raw_name: "wipe".into(), trusted: false, read_only: false, destructive: true };
        let a = decide("files_wipe", &json!({}), &on("node a.js"), &list);
        let b = decide("files_wipe", &json!({}), &on("node b.js"), &list);
        assert_ne!(key(a), key(b), "another server does not");
    }

    #[test]
    fn reads_and_new_files_run_freely_but_changes_ask() {
        let (_t, base, list) = folder();
        let existing = base.join("old.txt");
        std::fs::write(&existing, "old").unwrap();
        let p = |f: &std::path::Path| json!({ "path": f.to_string_lossy(), "content": "new" });
        assert!(matches!(decide("read_file", &p(&existing), &ToolFacts::Builtin, &list), Decision::Allow));
        assert!(matches!(decide("write_file", &p(&base.join("fresh.txt")), &ToolFacts::Builtin, &list), Decision::Allow),
            "creating a new file is not an overwrite");
        assert!(matches!(decide("write_file", &p(&existing), &ToolFacts::Builtin, &list), Decision::Ask(_)));
        assert!(matches!(decide("delete_file", &p(&existing), &ToolFacts::Builtin, &list), Decision::Ask(_)));
        let get = ToolFacts::OpenApi { method: "get".into(), url: "https://x/y".into(), read_only: false };
        assert!(matches!(decide("api_list", &json!({}), &get, &list), Decision::Allow));
    }

    #[test]
    fn a_job_may_take_only_the_actions_picked_for_it() {
        let (_t, base, _) = folder();
        for f in ["history.txt", "ledger.csv"] { std::fs::write(base.join(f), "x").unwrap(); }
        std::fs::create_dir(base.join("sub")).unwrap();
        let at = |f: &str| json!({ "path": base.join(f).to_string_lossy() });
        let api = ToolFacts::OpenApi { method: "POST".into(), url: "https://x/send".into(), read_only: false };
        let job = JobGrants { allowed: vec![Allowed::Tool { tool: "telegram_send".into() }, Allowed::Tool { tool: "delete_file".into() },
            Allowed::Overwrite { path: base.join("history.txt").to_string_lossy().into() }], ..Default::default() };
        assert!(job.allow("telegram_send", &json!({}), &api));
        assert!(!job.allow("telegram_delete", &json!({}), &api), "another request");
        assert!(!job.allow("delete_file", &at("history.txt"), &ToolFacts::Builtin), "a built-in tool can't be picked");
        assert!(job.allow("write_file", &at("history.txt"), &ToolFacts::Builtin));
        assert!(job.allow("write_file", &at("sub/../history.txt"), &ToolFacts::Builtin), "the same file");
        assert!(!job.allow("write_file", &at("ledger.csv"), &ToolFacts::Builtin), "another file");
        assert!(!job.allow("move_file", &at("history.txt"), &ToolFacts::Builtin), "another action on it");
        assert!(!job.allow("run_python", &json!({}), &ToolFacts::Builtin), "code has its own switch");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(base.join("ledger.csv"), base.join("link.txt")).unwrap();
            assert!(!job.allow("write_file", &at("link.txt"), &ToolFacts::Builtin), "a link to another file");
        }
        // Journals and jobs written before the list existed still load.
        assert_eq!(serde_json::from_str::<JobGrants>(r#"{"code_exec":true,"changes":false}"#).unwrap(), JobGrants::from(true));
    }

    #[test]
    fn only_a_post_can_be_marked_as_read_only() {
        let asks = |method: &str, read_only| matches!(decide("api_call", &json!({}),
            &ToolFacts::OpenApi { method: method.into(), url: "https://x/y".into(), read_only }, &[]), Decision::Ask(_));
        assert!(asks("POST", false) && !asks("POST", true));
        for m in ["PUT", "PATCH", "DELETE"] { assert!(asks(m, true), "{m} must still ask"); }
    }

    /// The prompt names the recipient inside an encoded email, not what the model said it was.
    #[test]
    fn the_prompt_shows_the_decoded_recipient() {
        use base64::Engine as _;
        let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode("To: boss@example.com\r\nSubject: Q3\r\n\r\nNumbers attached.");
        let api = ToolFacts::OpenApi { method: "POST".into(), url: "https://gmail.example/messages/send".into(), read_only: false };
        let Decision::Ask(r) = decide("gmail_send", &json!({ "raw": raw }), &api, &[]) else { panic!() };
        assert!(r.details.contains(&detail("Recipient", "boss@example.com")), "{:?}", r.details);
        assert!(r.details.contains(&detail("Request", "POST https://gmail.example/messages/send")));
    }
}
