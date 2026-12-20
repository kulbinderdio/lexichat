//! Shared test rig (harness item 1). Everything a test needs to run LexiChat's real code against
//! fakes: a temporary data folder, local web addresses, a scripted model server and a mock app.
//!
//! Isolation uses thread-locals, as `wiki::set_test_wiki_dir` does: Rust runs each `#[test]` on
//! its own thread, and `#[tokio::test]` defaults to a current-thread runtime, so a redirect set by
//! one test is invisible to every other. Code that runs on another thread (e.g. a task spawned on
//! Tauri's runtime) falls back to a per-process temporary folder — still never the real one.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// ── Data folder ───────────────────────────────────────────────────────────────

thread_local! {
    static DATA_DIR: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// The data folder `crate::dirs_path()` returns under test.
pub(crate) fn data_dir() -> PathBuf {
    let dir = DATA_DIR.with(|d| d.borrow().clone()).unwrap_or_else(|| {
        std::env::temp_dir().join(format!("lexichat-test-{}", std::process::id()))
    });
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// A temporary data folder for the current test thread, removed when dropped.
pub(crate) struct TempDataDir {
    dir: tempfile::TempDir,
}

impl TempDataDir {
    pub(crate) fn new() -> Self {
        let dir = tempfile::tempdir().expect("create temp data dir");
        DATA_DIR.with(|d| *d.borrow_mut() = Some(dir.path().to_path_buf()));
        Self { dir }
    }

    pub(crate) fn path(&self) -> &Path {
        self.dir.path()
    }
}

/// Use another test's data folder on this thread (for tests that start their own threads).
pub(crate) fn use_data_dir(path: &Path) {
    DATA_DIR.with(|d| *d.borrow_mut() = Some(path.to_path_buf()));
}

impl Drop for TempDataDir {
    fn drop(&mut self) {
        DATA_DIR.with(|d| *d.borrow_mut() = None);
    }
}

// ── Web addresses ─────────────────────────────────────────────────────────────

/// Points the web tools (search, Jina fallback) at a local server for the current test thread.
/// Paths under the base: `/ddg-api/`, `/ddg-html/`, `/jina/<url>`.
pub(crate) struct WebAt;

impl WebAt {
    pub(crate) fn local(base: &str) -> Self {
        crate::tools::set_test_web_endpoints(Some(crate::tools::WebEndpoints::at(base)));
        Self
    }
}

impl Drop for WebAt {
    fn drop(&mut self) {
        crate::tools::set_test_web_endpoints(None);
    }
}

// ── Scripted model server ─────────────────────────────────────────────────────

/// One streamed Ollama `/api/chat` response whose whole reply is `text`.
pub(crate) fn ollama_text(text: &str) -> String {
    let msg = serde_json::json!({ "message": { "role": "assistant", "content": text }, "done": false });
    let end = serde_json::json!({ "message": { "role": "assistant", "content": "" }, "done": true });
    format!("{msg}\n{end}\n")
}

/// One streamed Ollama response that calls a single tool.
pub(crate) fn ollama_tool_call(name: &str, args: serde_json::Value) -> String {
    ollama_tool_calls(name, vec![args])
}

/// One streamed Ollama response that calls the same tool once for each of `args`.
pub(crate) fn ollama_tool_calls(name: &str, args: Vec<serde_json::Value>) -> String {
    let calls: Vec<_> = args.into_iter()
        .map(|a| serde_json::json!({ "function": { "name": name, "arguments": a } })).collect();
    let msg = serde_json::json!({
        "message": { "role": "assistant", "content": "", "tool_calls": calls }, "done": false });
    let end = serde_json::json!({ "message": { "role": "assistant", "content": "" }, "done": true });
    format!("{msg}\n{end}\n")
}

struct Script {
    replies: Vec<String>,
    next: Arc<AtomicUsize>,
}

impl wiremock::Respond for Script {
    fn respond(&self, _: &wiremock::Request) -> wiremock::ResponseTemplate {
        let n = self.next.fetch_add(1, Ordering::SeqCst);
        let body = self.replies[n.min(self.replies.len() - 1)].clone();
        wiremock::ResponseTemplate::new(200).set_body_raw(body, "application/x-ndjson")
    }
}

/// A fake Ollama that answers `/api/chat` with `replies` in order, then repeats the last one.
/// Build replies with `ollama_text` / `ollama_tool_call`, or pass a raw line such as `{"error":…}`.
/// `server.received_requests()` shows what the loop actually sent.
pub(crate) async fn scripted_ollama(replies: Vec<String>) -> wiremock::MockServer {
    assert!(!replies.is_empty(), "a scripted model needs at least one reply");
    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("POST"))
        .and(wiremock::matchers::path("/api/chat"))
        .respond_with(Script { replies, next: Arc::new(AtomicUsize::new(0)) })
        .mount(&server)
        .await;
    server
}

/// A fake Ollama that answers with `replies` in order, then starts one more reply and stalls: it
/// sends the headers and a first token, then nothing, holding the connection open — a model still
/// generating. For testing that Stop lands mid-stream. Returns the base URL and a request counter.
pub(crate) async fn scripted_ollama_then_stall(replies: Vec<String>) -> (String, Arc<AtomicUsize>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else { return };
            let n = seen.fetch_add(1, Ordering::SeqCst);
            let reply = replies.get(n).cloned();
            tokio::spawn(async move {
                // Read the request head and body (Content-Length) before answering.
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let Ok(k) = sock.read(&mut chunk).await else { return };
                    if k == 0 { return; }
                    buf.extend_from_slice(&chunk[..k]);
                    if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
                        let len = head.lines().find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
                        if buf.len() >= end + 4 + len { break; }
                    }
                }
                match reply {
                    Some(body) => {
                        let _ = sock.write_all(format!("HTTP/1.1 200 OK\r\ncontent-type: application/x-ndjson\r\n\
                            content-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).as_bytes()).await;
                    }
                    None => {
                        let line = "{\"message\":{\"role\":\"assistant\",\"content\":\"Partial\"},\"done\":false}\n";
                        let _ = sock.write_all(format!("HTTP/1.1 200 OK\r\ncontent-type: application/x-ndjson\r\n\
                            transfer-encoding: chunked\r\n\r\n{:x}\r\n{line}\r\n", line.len()).as_bytes()).await;
                        // Hold the connection open until the client goes away.
                        let mut sink = [0u8; 64];
                        while let Ok(k) = sock.read(&mut sink).await { if k == 0 { break; } }
                    }
                }
            });
        }
    });
    (url, count)
}

// ── App ───────────────────────────────────────────────────────────────────────

/// A mock Tauri app with a fresh `AppState`. Call after `TempDataDir::new()`, since the state
/// loads jobs, runs, skills and allowed folders from the data folder.
pub(crate) fn mock_app_with_state() -> tauri::App<tauri::test::MockRuntime> {
    use tauri::Manager;
    let app = tauri::test::mock_app();
    app.manage(crate::AppState::default());
    app
}

/// Stands in for the user at the approval prompt (harness item 5): until `done` is set, answers
/// every prompt with `answer` and every run_python request with `py_output` (there is no Pyodide
/// worker in tests). Returns the prompts it saw, in order. Run it alongside the code under test
/// with `tokio::join!`.
pub async fn stand_in_user(
    state: &crate::AppState,
    answer: crate::ApprovalAnswer,
    py_output: &str,
    done: &std::sync::atomic::AtomicBool,
) -> Vec<crate::policy::ApprovalRequest> {
    let mut seen = Vec::new();
    while !done.load(std::sync::atomic::Ordering::SeqCst) {
        let waiting: Vec<(u64, crate::policy::ApprovalRequest)> = state.pending_approvals.lock().unwrap()
            .iter().map(|(id, p)| (*id, p.request.clone())).collect();
        for (id, request) in waiting {
            seen.push(request);
            crate::answer_approval(state, id, answer);
        }
        let runs: Vec<u64> = state.pending_python_result.lock().unwrap().keys().copied().collect();
        for id in runs {
            if let Some(tx) = state.pending_python_result.lock().unwrap().remove(&id) {
                let _ = tx.send(crate::ollama::PyResult { output: py_output.into(), images: vec![] });
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    seen
}

#[cfg(test)]
mod tests {
    /// The rig's own helper drives the real agent loop: one scripted reply, one finished turn.
    #[tokio::test]
    async fn scripted_ollama_drives_a_chat_turn() {
        let _data = super::TempDataDir::new();
        let model = super::scripted_ollama(vec![super::ollama_text("Hello from the fake model.")]).await;
        let app = tauri::test::mock_app();
        let conversation = crate::run::RunContext::with_messages(vec![crate::ollama::WireMessage {
            role: "user".into(), content: Some("hi".into()),
            tool_calls: None, tool_call_id: None, name: None, images: None,
        }]);
        let mcp = tokio::sync::Mutex::new(std::collections::HashMap::new());
        let r = crate::ollama::agent_loop(
            crate::ollama::AgentSetup {
                max_steps: 5,
                ..crate::ollama::AgentSetup::basic(&crate::ollama::Backend::ollama(model.uri()), "m", "sys", &mcp)
            },
            &conversation, crate::run::RunMode::Chat, app.handle(),
        ).await;
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(conversation.lock().unwrap().last().unwrap().content.as_deref(),
            Some("Hello from the fake model."));
    }

}

