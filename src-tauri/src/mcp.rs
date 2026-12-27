use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use std::sync::{Arc, Mutex as StdMutex, Weak};
use tokio::sync::Mutex as AsyncMutex;

static REQUEST_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 { REQUEST_ID.fetch_add(1, Ordering::SeqCst) }

// ── Auth ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(tag = "type")]
pub enum AuthConfig {
    #[default]
    #[serde(rename = "none")]
    None,
    #[serde(rename = "bearer")]
    Bearer {
        #[serde(default)]
        bearer_token: String,
    },
    #[serde(rename = "apikey")]
    ApiKey {
        #[serde(default)]
        api_key_header: String,
        #[serde(default)]
        api_key_value: String,
    },
    #[serde(rename = "basic")]
    Basic {
        #[serde(default)]
        basic_username: String,
        #[serde(default)]
        basic_password: String,
    },
    #[serde(rename = "oauth2")]
    OAuth2 {
        #[serde(default)]
        token_url: String,
        #[serde(default)]
        client_id: String,
        #[serde(default)]
        client_secret: String,
        #[serde(default)]
        scope: String,
        /// Authorization URL for the auth-code flow (optional; if absent, falls back to client-credentials)
        #[serde(default)]
        authorization_url: String,
        /// Stored access token after user has authorized via browser
        #[serde(default)]
        access_token: String,
        /// Stored refresh token for silent renewal
        #[serde(default)]
        refresh_token: String,
    },
}

impl AuthConfig {
    /// This config with keychain references swapped for their values (harness item 7). Done in
    /// Rust just before a request, so the secrets never travel back to the webview. Asks the
    /// user for a value the keychain can't supply (never in a job).
    pub async fn resolved(&self) -> Result<AuthConfig, String> {
        use crate::secrets::resolve_or_ask as r;
        Ok(match self {
            AuthConfig::None => AuthConfig::None,
            AuthConfig::Bearer { bearer_token } => AuthConfig::Bearer { bearer_token: r(bearer_token).await? },
            AuthConfig::ApiKey { api_key_header, api_key_value } => AuthConfig::ApiKey {
                api_key_header: api_key_header.clone(), api_key_value: r(api_key_value).await? },
            AuthConfig::Basic { basic_username, basic_password } => AuthConfig::Basic {
                basic_username: basic_username.clone(), basic_password: r(basic_password).await? },
            AuthConfig::OAuth2 { token_url, client_id, client_secret, scope, authorization_url, access_token, refresh_token } =>
                AuthConfig::OAuth2 {
                    token_url: token_url.clone(), client_id: client_id.clone(),
                    client_secret: r(client_secret).await?, scope: scope.clone(),
                    authorization_url: authorization_url.clone(),
                    access_token: r(access_token).await?, refresh_token: r(refresh_token).await?,
                },
        })
    }

    /// Apply static auth headers (all types except OAuth2, which requires async token fetch).
    pub fn apply(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self {
            AuthConfig::None => req,
            AuthConfig::Bearer { bearer_token } => {
                req.header("Authorization", format!("Bearer {bearer_token}"))
            }
            AuthConfig::ApiKey { api_key_header, api_key_value } => {
                req.header(api_key_header.as_str(), api_key_value.as_str())
            }
            AuthConfig::Basic { basic_username, basic_password } => {
                use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
                let encoded = B64.encode(format!("{basic_username}:{basic_password}"));
                req.header("Authorization", format!("Basic {encoded}"))
            }
            AuthConfig::OAuth2 { .. } => req, // handled by apply_async
        }
    }

    /// Fetch an OAuth2 token. Uses stored access_token first, then client-credentials flow.
    async fn fetch_oauth2_token(&self, client: &reqwest::Client) -> Option<String> {
        let AuthConfig::OAuth2 { token_url, client_id, client_secret, scope, access_token, .. } = self else {
            return None;
        };
        // If we already have a stored token (from browser auth), use it
        if !access_token.is_empty() {
            return Some(access_token.clone());
        }
        // Fall back to client-credentials flow
        if token_url.is_empty() || client_id.is_empty() { return None; }
        let mut params = vec![
            ("grant_type", "client_credentials"),
            ("client_id",  client_id.as_str()),
            ("client_secret", client_secret.as_str()),
        ];
        if !scope.is_empty() {
            params.push(("scope", scope.as_str()));
        }
        let resp = client.post(token_url.as_str()).form(&params).send().await.ok()?;
        let json: Value = resp.json().await.ok()?;
        json["access_token"].as_str().map(String::from)
    }

    /// Use the refresh_token to get a new access_token. Returns the new token on success.
    /// Works with any RFC 6749-compliant provider. Includes scope when provided (required
    /// by some providers, e.g. Microsoft). Only sends client_secret if non-empty (some
    /// providers use public-client / PKCE flows without a secret).
    pub async fn try_refresh(&self, client: &reqwest::Client) -> Option<String> {
        let resolved = match self.resolved().await {
            Ok(a) => a,
            Err(e) => { eprintln!("[auth] {e}"); return None; }
        };
        let AuthConfig::OAuth2 { token_url, client_id, client_secret, refresh_token, scope, .. } = &resolved else {
            return None;
        };
        if refresh_token.is_empty() || token_url.is_empty() { return None; }
        let mut params: Vec<(&str, &str)> = vec![
            ("grant_type",    "refresh_token"),
            ("refresh_token", refresh_token.as_str()),
            ("client_id",     client_id.as_str()),
        ];
        if !client_secret.is_empty() { params.push(("client_secret", client_secret.as_str())); }
        if !scope.is_empty()         { params.push(("scope", scope.as_str())); }
        let resp = client.post(token_url.as_str()).form(&params).send().await.ok()?;
        let json: Value = resp.json().await.ok()?;
        json["access_token"].as_str().map(String::from)
    }

    /// Apply auth, fetching an OAuth2 token when needed.
    pub async fn apply_async(
        &self,
        client: &reqwest::Client,
        req: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        // A secret that can't be had goes unsent: the server's refusal then reaches the model,
        // and the user has already been told (or asked) by resolve_or_ask.
        let auth = match self.resolved().await {
            Ok(a) => a,
            Err(e) => { eprintln!("[auth] {e}"); return req; }
        };
        if matches!(auth, AuthConfig::OAuth2 { .. }) {
            if let Some(token) = auth.fetch_oauth2_token(client).await {
                return req.header("Authorization", format!("Bearer {token}"));
            }
            return req;
        }
        auth.apply(req)
    }
}

// ── Config ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPServerConfig {
    pub id: String,
    pub name: String,
    pub command: String,   // either a shell command or an http(s):// URL
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub enabled: bool,
    #[serde(default)]
    pub auth: AuthConfig,
    /// Opt-in: allow this server's tools to render interactive MCP-App UIs
    /// (sandboxed iframe). Off by default.
    #[serde(default)]
    pub enable_apps: bool,
    /// The user trusts this server: its tools run without asking unless the server marks one as
    /// destructive. Untrusted (the default), every call asks — whatever the server claims.
    #[serde(default)]
    pub trusted: bool,
    /// Longest wait for one reply from this server, in seconds (harness item 12). None: 120.
    /// For honestly slow servers, such as image generation.
    #[serde(default)]
    pub call_timeout_secs: Option<u64>,
}

fn is_url(s: &str) -> bool {
    s.starts_with("http://") || s.starts_with("https://")
}

// ── Tool returned by an MCP server ───────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPTool {
    pub server_id: String,
    pub server_name: String,
    pub name: String,        // prefixed name used by the model
    pub raw_name: String,    // original name sent to the MCP server
    pub description: String,
    pub input_schema: Value,
    pub schema: Value,
    /// MCP Apps (SEP-1865): `ui://` resource this tool renders, from `_meta.ui.resourceUri`.
    #[serde(default)]
    pub ui_resource_uri: Option<String>,
    /// `annotations.readOnlyHint` — a claim by the server, so it only counts for a trusted one.
    #[serde(default)]
    pub read_only_hint: bool,
    /// `annotations.destructiveHint` set explicitly to true (and not read-only). Always asks.
    #[serde(default)]
    pub destructive_hint: bool,
}

/// A tool-call result that preserves the structured/UI parts the plain-text
/// path discards. Used for MCP Apps rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallResult {
    pub text: String,
    #[serde(default)]
    pub structured: Option<Value>,
    /// Raw `content` array from the tool result (preserves image/resource blocks
    /// the text extraction drops — needed to forward to MCP-App UIs).
    #[serde(default)]
    pub content: Value,
    /// Raw `_meta` from the tool result.
    #[serde(default)]
    pub meta: Value,
    #[serde(default)]
    pub is_error: bool,
    /// Inline HTML of a UI resource (MCP-UI embedded resource, or a resource we fetched).
    #[serde(default)]
    pub ui_html: Option<String>,
    /// `ui://` URI referenced by the tool/result when the HTML wasn't inlined.
    #[serde(default)]
    pub ui_uri: Option<String>,
    /// Set when the call failed on LexiChat's side rather than the server reporting a failure:
    /// "network" (no reply, unreachable), "http_error" or "bad_arguments".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_kind: Option<&'static str>,
}

/// Which kind of failure a `send_request` error is, and how to say it.
fn call_failure(server: &str, e: &str) -> Option<(&'static str, String)> {
    if e.starts_with("MCP error") { return None; } // the server answered with an error
    Some(if e.contains("did not reply within") {
        ("network", e.to_string())
    } else if e.starts_with("HTTP request failed") {
        ("network", format!("The MCP server '{server}' could not be reached ({e})."))
    } else if e.starts_with("HTTP ") {
        ("http_error", format!("The MCP server '{server}' answered {e}."))
    } else {
        ("tool_error", format!("The call to the MCP server '{server}' failed: {e}"))
    })
}

/// The server refused the call's arguments (JSON-RPC -32602, invalid params): nothing ran.
/// FilmCraft's `command_list` refused `"compact"` this way, and calling that "the tool failed"
/// left the model to guess. It is reported as bad arguments, with the server's reason and the
/// arguments the tool's schema lists, so the next call can be put right.
fn arguments_refused(server: &str, tool: &str, e: &str, schema: &Value) -> Option<(&'static str, String)> {
    let err: Value = serde_json::from_str(e.strip_prefix("MCP error: ")?).ok()?;
    if err["code"].as_i64() != Some(-32602) { return None; }
    let reason = err["message"].as_str().unwrap_or("invalid arguments");
    let mut text = format!("the MCP server '{server}' refused the arguments for {tool}, so nothing was run: {reason}.");
    if let Some(props) = schema["properties"].as_object() {
        let names: Vec<&str> = props.keys().map(String::as_str).collect();
        if !names.is_empty() { text.push_str(&format!(" {tool} takes: {}.", names.join(", "))); }
    }
    text.push_str(" Fix exactly what it names and call it again.");
    Some(("bad_arguments", text))
}

// ── Transports ────────────────────────────────────────────────────────────────

/// Replies a stdio server still owes, by request id. The background reader hands each reply to
/// the caller waiting for it (harness item 12): `read_line` itself is not safe to cancel, so no
/// caller reads the pipe — a call can time out or be stopped without corrupting the next reply.
type Waiting = Arc<StdMutex<HashMap<u64, tokio::sync::oneshot::Sender<Result<Value, String>>>>>;

enum Transport {
    Stdio {
        stdin:  AsyncMutex<ChildStdin>,
        waiting: Waiting,
        /// Set by the reader when the process's output ends: why the server is gone.
        closed: Arc<StdMutex<Option<String>>>,
        /// Dropped with the last handle, which kills the process (`kill_on_drop`). The reader only
        /// holds a weak reference, so it never keeps a disconnected server alive.
        #[allow(dead_code)]
        child:  Arc<StdMutex<Child>>,
    },
    Http {
        url:    String,
        client: reqwest::Client,
        /// Shared by every handle, so a refreshed token is seen by the next call.
        auth:   StdMutex<AuthConfig>,
        /// Streamable HTTP is stateful: the server may hand back an `Mcp-Session-Id` on
        /// initialize and then reject every later request that omits it ("Bad Request: No valid
        /// session ID provided"). Captured on the first response that carries one and replayed
        /// on all subsequent requests.
        session_id: StdMutex<Option<String>>,
    }
}

// ── Live connection ───────────────────────────────────────────────────────────

/// PATH augmented with the common tool locations a Finder/Dock-launched app misses
/// (Homebrew, Docker Desktop, user bin dirs). Only existing dirs are appended, so it's
/// harmless on Linux where those paths don't exist. On Windows the inherited PATH is used
/// as-is (different separator and no equivalent gap).
fn augmented_path() -> String {
    #[cfg(not(unix))]
    { std::env::var("PATH").unwrap_or_default() }
    #[cfg(unix)]
    {
        let mut dirs: Vec<String> = std::env::var("PATH")
            .map(|p| p.split(':').map(String::from).collect())
            .unwrap_or_default();
        let mut extra = vec![
            "/opt/homebrew/bin", "/opt/homebrew/sbin",
            "/usr/local/bin", "/usr/local/sbin",
            "/usr/bin", "/bin", "/usr/sbin", "/sbin",
            "/Applications/Docker.app/Contents/Resources/bin",
        ].into_iter().map(String::from).collect::<Vec<_>>();
        if let Some(home) = std::env::var_os("HOME") {
            let home = home.to_string_lossy();
            for sub in [".local/bin", ".cargo/bin", ".deno/bin", ".bun/bin", "go/bin", ".docker/bin", ".volta/bin"] {
                extra.push(format!("{home}/{sub}"));
            }
        }
        for d in extra {
            if !dirs.iter().any(|x| x == &d) && std::path::Path::new(&d).is_dir() {
                dirs.push(d);
            }
        }
        dirs.join(":")
    }
}

/// Resolve a bare executable name to its absolute path by searching `path`. Returns None
/// if `exe` already contains a separator (use it verbatim) or isn't found.
fn resolve_in_path(exe: &str, path: &str) -> Option<String> {
    if exe.is_empty() || exe.contains(std::path::MAIN_SEPARATOR) {
        return None;
    }
    let sep = if cfg!(unix) { ':' } else { ';' };
    for dir in path.split(sep) {
        if dir.is_empty() { continue; }
        let cand = std::path::Path::new(dir).join(exe);
        if cand.is_file() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }
    None
}

/// Pull image blocks from a tool result's `content` array and return them as `data:` URLs
/// the webview can render inline (the CSP allows `data:`). Covers the standard MCP shape
/// `{ "type":"image", "data":"<base64>", "mimeType":"image/png" }` — e.g. the base64 map
/// every Mapbox client receives, so a map shows even without the MCP-App/approval flow.
pub fn extract_image_data_urls(content: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = content.as_array() {
        for c in arr {
            if c["type"].as_str() == Some("image") {
                if let Some(data) = c["data"].as_str() {
                    let mime = c["mimeType"].as_str().unwrap_or("image/png");
                    out.push(format!("data:{mime};base64,{data}"));
                }
            }
        }
    }
    out
}

/// Repair command tokens whose leading `--` was mangled into a unicode dash by autocorrect
/// (em-dash `—`, en-dash `–`, or a figure/minus dash). Only token-leading dashes are touched,
/// so values containing a dash are left alone.
fn normalize_flag_dashes(command: &str) -> String {
    const UNICODE_DASHES: [char; 4] = ['\u{2014}', '\u{2013}', '\u{2012}', '\u{2212}']; // — – ‒ −
    command
        .split_whitespace()
        .map(|tok| {
            let mut chars = tok.chars();
            if chars.next().map(|c| UNICODE_DASHES.contains(&c)).unwrap_or(false) {
                let rest: String = tok
                    .trim_start_matches(|c| UNICODE_DASHES.contains(&c) || c == '-')
                    .to_string();
                format!("--{rest}")
            } else {
                tok.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A connection to one MCP server. Cheap to clone: clones share the server, so a caller takes a
/// clone out of the shared map and releases the map before calling (harness item 12) — one
/// stuck server no longer holds up calls to the others.
#[derive(Clone)]
pub struct MCPConnection {
    pub config: MCPServerConfig,
    pub tools:  Arc<Vec<MCPTool>>,
    /// `capabilities` object from the server's `initialize` result (empty if none).
    pub server_capabilities: Value,
    transport:  Arc<Transport>,
}

/// Reads a stdio server's output for as long as it runs, handing each reply to the caller
/// waiting for its id. When the output ends, every waiting caller (and every later one) is told
/// why, with the tail of the server's stderr and its exit status.
fn spawn_reader(
    stdout: ChildStdout,
    waiting: Waiting,
    closed: Arc<StdMutex<Option<String>>>,
    stderr: Arc<StdMutex<String>>,
    child: Weak<StdMutex<Child>>,
) {
    tokio::spawn(async move {
        let mut out = BufReader::new(stdout);
        loop {
            let mut buf = String::new();
            match out.read_line(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let line = buf.trim();
            if line.is_empty() { continue; }
            let Ok(val) = serde_json::from_str::<Value>(line) else { continue };
            // Only replies carry an id we're waiting on; server requests and notifications don't.
            let Some(id) = val.get("id").and_then(|v| v.as_u64()) else { continue };
            if val.get("result").is_none() && val.get("error").is_none() { continue; }
            let Some(tx) = waiting.lock().unwrap().remove(&id) else { continue };
            let reply = match val.get("error") {
                Some(err) => Err(format!("MCP error: {err}")),
                None => Ok(val["result"].clone()),
            };
            let _ = tx.send(reply);
        }
        // Give the stderr reader a moment to catch the process's dying words.
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let exit = child.upgrade()
            .and_then(|c| c.lock().ok().and_then(|mut c| c.try_wait().ok().flatten()))
            .map(|status| format!(" (process exited: {status})"))
            .unwrap_or_default();
        let tail = stderr.lock().map(|s| s.trim().to_string()).unwrap_or_default();
        let why = if tail.is_empty() {
            format!("MCP server closed connection{exit}")
        } else {
            let tail = tail.rsplit('\n').take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
            format!("MCP server closed connection{exit}. Its output was:\n{tail}")
        };
        *closed.lock().unwrap() = Some(why.clone());
        for (_, tx) in waiting.lock().unwrap().drain() {
            let _ = tx.send(Err(why.clone()));
        }
    });
}

impl MCPConnection {
    /// Whether the server can still be reached: false once a stdio server's process has ended.
    /// (An HTTP server has no process here; each call finds out for itself.)
    pub fn is_alive(&self) -> bool {
        match &*self.transport {
            Transport::Stdio { closed, .. } => closed.lock().unwrap().is_none(),
            Transport::Http { .. } => true,
        }
    }

    /// Whether `other` needs a new connection to take effect: a different program, arguments,
    /// environment, sign-in or name (the name is in every tool's name). Trust, interactive apps
    /// and the reply time limit only change how calls are handled, so they apply in place.
    pub fn needs_restart_for(&self, other: &MCPServerConfig) -> bool {
        let a = &self.config;
        // Against the sign-in in use now: a refreshed OAuth token is saved by the app, and must
        // not read as a change.
        let same_auth = serde_json::to_value(self.current_auth()).ok() == serde_json::to_value(&other.auth).ok();
        a.command != other.command || a.args != other.args || a.env != other.env
            || a.name != other.name || !same_auth
    }

    pub async fn connect(config: MCPServerConfig) -> Result<Self, String> {
        let transport = if is_url(&config.command) {
            Transport::Http {
                url:    config.command.clone(),
                client: crate::net::client(),
                auth:   StdMutex::new(config.auth.clone()),
                session_id: StdMutex::new(None),
            }
        } else {
            // Split on whitespace so users can paste a full command string
            // (e.g. "docker mcp gateway run --profile test") into the command field.
            // macOS "smart dashes" silently turns a typed "--flag" into "—flag" (em-dash),
            // which the tool then rejects as an unknown command. Repair any token that starts
            // with a unicode dash back to "--".
            let normalized = normalize_flag_dashes(&config.command);
            let mut parts = normalized.split_whitespace();
            let exe = parts.next().unwrap_or("");
            let inline_args: Vec<&str> = parts.collect();

            // GUI apps launched from Finder/Dock inherit launchd's minimal PATH, which omits
            // Homebrew, Docker Desktop and user bin dirs — so `docker`/`npx`/`uvx` fail to
            // spawn even though they run fine in a terminal. Resolve against an augmented PATH.
            let path = augmented_path();
            let exe_abs = resolve_in_path(exe, &path);
            let program: &str = exe_abs.as_deref().unwrap_or(exe);

            // Environment values are keychain references (harness item 7): resolve them only
            // here, for the child process.
            let mut env = HashMap::new();
            for (k, v) in &config.env {
                env.insert(k.clone(), crate::secrets::resolve_or_ask(v).await?);
            }
            let mut cmd = tokio::process::Command::new(program);
            cmd.args(&inline_args)
               .args(&config.args)
               .envs(&env)
               .env("PATH", &path)   // give the child (and its subprocesses) a full PATH too
               .kill_on_drop(true)
               .stdin(Stdio::piped())
               .stdout(Stdio::piped())
               .stderr(Stdio::piped());

            let mut child = cmd.spawn()
                .map_err(|e| {
                    let hint = if e.kind() == std::io::ErrorKind::NotFound {
                        format!(" — '{exe}' was not found on PATH. Enter its full path (e.g. /usr/local/bin/{exe}), or make sure the tool is installed.")
                    } else { String::new() };
                    format!("Failed to start '{}': {e}{hint}", config.command)
                })?;

            let stdin  = child.stdin.take().ok_or("No stdin")?;
            let stdout = child.stdout.take().ok_or("No stdout")?;

            // Drain stderr in the background into a bounded tail buffer so a server that
            // exits during the handshake can tell us why.
            let stderr_buf = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
            if let Some(errpipe) = child.stderr.take() {
                let sink = stderr_buf.clone();
                tokio::spawn(async move {
                    let mut lines = BufReader::new(errpipe).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        if let Ok(mut s) = sink.lock() {
                            s.push_str(&line);
                            s.push('\n');
                            if s.len() > 4000 { let cut = s.len() - 4000; s.drain(..cut); }
                        }
                    }
                });
            }

            let child = Arc::new(StdMutex::new(child));
            let waiting: Waiting = Default::default();
            let closed: Arc<StdMutex<Option<String>>> = Default::default();
            spawn_reader(stdout, waiting.clone(), closed.clone(), stderr_buf, Arc::downgrade(&child));
            Transport::Stdio { stdin: AsyncMutex::new(stdin), waiting, closed, child }
        };

        let mut conn = MCPConnection { config: config.clone(), tools: Arc::new(Vec::new()),
            server_capabilities: Value::Null, transport: Arc::new(transport) };

        // Initialize handshake. Newer protocolVersion so servers may advertise the
        // MCP Apps / resources capabilities; empty client capabilities are still valid.
        let init = conn.send_request("initialize", serde_json::json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": { "name": "lexichat", "version": env!("CARGO_PKG_VERSION") }
        })).await.map_err(|e| format!("Initialize failed: {e}"))?;
        conn.server_capabilities = init["capabilities"].clone();

        // Notify initialized
        conn.send_notification("notifications/initialized", serde_json::json!({})).await?;

        // List tools
        let tools_response = conn.send_request("tools/list", serde_json::json!({})).await
            .map_err(|e| format!("tools/list failed: {e}"))?;

        conn.tools = Arc::new(parse_tools(&config, &tools_response));

        Ok(conn)
    }

    /// Longest wait for one reply from this server.
    fn call_limit(&self) -> u64 {
        self.config.call_timeout_secs.filter(|s| *s > 0).unwrap_or_else(crate::net::call_secs)
    }

    /// The server's auth as it is now (after any token refresh).
    pub fn current_auth(&self) -> AuthConfig {
        match &*self.transport {
            Transport::Http { auth, .. } => auth.lock().unwrap().clone(),
            Transport::Stdio { .. } => self.config.auth.clone(),
        }
    }

    /// Send a request and wait, at most `call_limit()`, for its reply (harness item 12).
    async fn send_request(&self, method: &str, params: Value) -> Result<Value, String> {
        let limit = self.call_limit();
        match tokio::time::timeout(std::time::Duration::from_secs(limit), self.send_request_inner(method, params)).await {
            Ok(r) => r,
            Err(_) => Err(format!("The MCP server '{}' did not reply within {}.",
                self.config.name, crate::net::secs_text(limit))),
        }
    }

    async fn send_request_inner(&self, method: &str, params: Value) -> Result<Value, String> {
        let id = next_id();
        let msg = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });

        match &*self.transport {
            Transport::Http { url, client, auth, session_id } => {
                let auth_now = auth.lock().unwrap().clone();
                let sid_now = session_id.lock().unwrap().clone();
                let (val, new_token, new_session) =
                    http_rpc(client, url, &auth_now, sid_now.as_deref(), msg).await?;
                // Remember the session the server issued (on initialize) so later requests carry
                // it; without it a stateful server rejects everything after the handshake.
                if let Some(sid) = new_session {
                    *session_id.lock().unwrap() = Some(sid);
                }
                // If a token refresh occurred, update the shared auth so later calls use it.
                if let Some(tok) = new_token {
                    // A keychain-held token is updated in the keychain; the reference stays.
                    let mut a = auth.lock().unwrap();
                    if let AuthConfig::OAuth2 { ref mut access_token, .. } = *a {
                        if let Some(plain) = crate::secrets::remember_refreshed(access_token, &tok) {
                            *access_token = plain;
                        }
                    }
                }
                Ok(val)
            }
            Transport::Stdio { stdin, waiting, closed, .. } => {
                if let Some(why) = closed.lock().unwrap().clone() { return Err(why); }
                let (tx, rx) = tokio::sync::oneshot::channel();
                waiting.lock().unwrap().insert(id, tx);
                // Taken back out if this call is dropped (timed out or stopped) before its reply.
                struct Unwait<'a>(&'a Waiting, u64);
                impl Drop for Unwait<'_> {
                    fn drop(&mut self) { self.0.lock().unwrap().remove(&self.1); }
                }
                let _unwait = Unwait(waiting, id);
                let line = serde_json::to_string(&msg).unwrap() + "\n";
                {
                    let mut s = stdin.lock().await;
                    s.write_all(line.as_bytes()).await.map_err(|e| e.to_string())?;
                    s.flush().await.map_err(|e| e.to_string())?;
                }
                match rx.await {
                    Ok(r) => r,
                    Err(_) => Err(closed.lock().unwrap().clone()
                        .unwrap_or_else(|| "MCP server closed connection".into())),
                }
            }
        }
    }

    async fn send_notification(&self, method: &str, params: Value) -> Result<(), String> {
        let msg = serde_json::json!({ "jsonrpc": "2.0", "method": method, "params": params });

        match &*self.transport {
            Transport::Http { url, client, auth, session_id } => {
                // Notifications have no id; server may return 202 or empty body — ignore result.
                // notifications/initialized still has to carry the session, or a stateful server
                // never completes its handshake.
                let mut req = client.post(url.as_str())
                    .header("Content-Type", "application/json")
                    .timeout(std::time::Duration::from_secs(self.call_limit()))
                    .json(&msg);
                if let Some(sid) = session_id.lock().unwrap().clone() {
                    req = req.header("Mcp-Session-Id", sid);
                }
                let auth_now = auth.lock().unwrap().clone();
                let _ = auth_now.apply_async(client, req).await.send().await;
                Ok(())
            }
            Transport::Stdio { stdin, .. } => {
                let line = serde_json::to_string(&msg).unwrap() + "\n";
                let mut s = stdin.lock().await;
                s.write_all(line.as_bytes()).await.map_err(|e| e.to_string())?;
                s.flush().await.map_err(|e| e.to_string())?;
                Ok(())
            }
        }
    }

    /// Text-only tool call — unchanged behaviour for the plain agent path.
    /// Re-run the initialize handshake after a streamable-HTTP session expired (idle-timeout →
    /// 404). Clears the dead session id first so the server issues a fresh one. No-op for stdio,
    /// which has no session concept and dies as a whole process instead.
    async fn reinitialize(&self) -> Result<(), String> {
        match &*self.transport {
            Transport::Http { session_id, .. } => { *session_id.lock().unwrap() = None; }
            _ => return Ok(()),
        }
        self.send_request("initialize", serde_json::json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": { "name": "lexichat", "version": env!("CARGO_PKG_VERSION") }
        })).await.map_err(|e| format!("re-initialize failed: {e}"))?;
        self.send_notification("notifications/initialized", serde_json::json!({})).await?;
        Ok(())
    }

    pub async fn call_tool(&self, tool_name: &str, args: &Value) -> String {
        self.call_tool_rich(tool_name, args).await.text
    }

    /// Tool call that preserves structured content and any MCP-App UI resource.
    pub async fn call_tool_rich(&self, tool_name: &str, args: &Value) -> ToolCallResult {
        // tool_name is prefixed; look up the raw name + any declared UI resource.
        // Match the model-facing prefixed name OR the server's raw name (UI apps
        // call tools by their raw name over the bridge).
        let (raw, tool_ui_uri, input_schema) = self.tools.iter()
            .find(|t| t.name == tool_name || t.raw_name == tool_name)
            .map(|t| (t.raw_name.clone(), t.ui_resource_uri.clone(), t.input_schema.clone()))
            .unwrap_or_else(|| (tool_name.to_string(), None, Value::Null));

        // Repair arguments the model wrongly stringified (common with local models) so strict
        // servers don't reject e.g. an object passed as a quoted JSON string.
        let coerced = if input_schema.is_object() {
            coerce_args_to_schema(args, &input_schema)
        } else {
            args.clone()
        };
        if input_schema.is_object() {
            if let Err(msg) = validate_args_against_schema(tool_name, &coerced, &input_schema) {
                return ToolCallResult {
                    text: msg, structured: None, content: Value::Null, meta: Value::Null,
                    is_error: true, ui_html: None, ui_uri: None, failure_kind: Some("bad_arguments"),
                };
            }
        }

        let params = serde_json::json!({ "name": raw, "arguments": coerced });
        let mut result = self.send_request("tools/call", params.clone()).await;

        // Streamable-HTTP sessions idle-time-out mid-run: FastMCP terminates an idle session and
        // the next POST reuses a now-dead Mcp-Session-Id, which the server answers with HTTP 404.
        // On a long run that leaves this server idle between calls that shows up as a spurious tool
        // failure. Re-run the initialize handshake for a fresh session and retry the call once.
        if matches!(&result, Err(e) if is_session_expired(e))
            && matches!(*self.transport, Transport::Http { .. })
        {
            if self.reinitialize().await.is_ok() {
                result = self.send_request("tools/call", params).await;
            }
        }

        let resp = match result {
            Ok(r) => r,
            Err(e) => {
                let (failure_kind, text) = match call_failure(&self.config.name, &e)
                    .or_else(|| arguments_refused(&self.config.name, tool_name, &e, &input_schema)) {
                    Some((kind, text)) => (Some(kind), text),
                    None => (None, format!("MCP tool error: {e}")),
                };
                return ToolCallResult {
                    text, structured: None, content: Value::Null, meta: Value::Null,
                    is_error: true, ui_html: None, ui_uri: None, failure_kind,
                };
            }
        };

        // Text: join content[].text, else pretty-print the whole result (unchanged).
        let text = if let Some(content) = resp["content"].as_array() {
            content.iter().filter_map(|c| c["text"].as_str()).collect::<Vec<_>>().join("\n")
        } else {
            serde_json::to_string_pretty(&resp).unwrap_or_default()
        };
        let is_error = resp["isError"].as_bool().unwrap_or(false);
        let structured = resp.get("structuredContent").cloned();

        // Detect a UI resource (MCP-UI embedded resource or ext-apps _meta ref).
        let (mut ui_html, ui_uri) = extract_ui(&resp, &tool_ui_uri);
        // If we have a ui:// uri but no inline HTML, fetch it via resources/read.
        if ui_html.is_none() {
            if let Some(uri) = ui_uri.clone() {
                if let Ok(Some(html)) = self.read_resource(&uri).await {
                    ui_html = Some(html);
                }
            }
        }

        let content = resp["content"].clone();
        let meta = resp["_meta"].clone();
        ToolCallResult { text, structured, content, meta, is_error, ui_html, ui_uri, failure_kind: None }
    }

    /// Fetch a resource's text/HTML via `resources/read`.
    pub async fn read_resource(&self, uri: &str) -> Result<Option<String>, String> {
        let resp = self.send_request("resources/read", serde_json::json!({ "uri": uri })).await?;
        if let Some(contents) = resp["contents"].as_array() {
            for c in contents {
                if let Some(t) = c["text"].as_str() {
                    return Ok(Some(t.to_string()));
                }
                if let Some(html) = c["blob"].as_str().and_then(decode_b64_utf8) {
                    return Ok(Some(html));
                }
            }
        }
        Ok(None)
    }
}

/// Decode a base64 string to a UTF-8 String (lossy), or None on failure.
fn decode_b64_utf8(b: &str) -> Option<String> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    STANDARD.decode(b).ok().map(|bytes| String::from_utf8_lossy(&bytes).to_string())
}

/// Extract an MCP-App UI resource from a `tools/call` result.
/// Returns `(inline_html, ui_uri)`. Handles both dialects:
///   (a) MCP-UI — an embedded resource block in `content[]` (`ui://` uri or `text/html`),
///   (b) ext-apps — `_meta.ui.resourceUri` on the result, falling back to the tool's declared uri.
fn extract_ui(resp: &Value, tool_ui_uri: &Option<String>) -> (Option<String>, Option<String>) {
    let mut ui_html: Option<String> = None;
    let mut ui_uri: Option<String> = None;
    if let Some(content) = resp["content"].as_array() {
        for c in content {
            let res = &c["resource"];
            let uri  = res["uri"].as_str().or_else(|| c["uri"].as_str());
            let mime = res["mimeType"].as_str().or_else(|| c["mimeType"].as_str()).unwrap_or("");
            let is_ui = uri.map(|u| u.starts_with("ui://")).unwrap_or(false)
                || mime.starts_with("text/html");
            if is_ui {
                if let Some(h) = res["text"].as_str().or_else(|| c["text"].as_str()) {
                    ui_html = Some(h.to_string());
                } else if let Some(html) = res["blob"].as_str().and_then(decode_b64_utf8) {
                    ui_html = Some(html);
                }
                if ui_uri.is_none() { ui_uri = uri.map(String::from); }
                if ui_html.is_some() { break; }
            }
        }
    }
    if ui_uri.is_none() {
        ui_uri = resp["_meta"]["ui"]["resourceUri"].as_str().map(String::from)
            .or_else(|| tool_ui_uri.clone());
    }
    (ui_html, ui_uri)
}

// ── HTTP JSON-RPC helper ──────────────────────────────────────────────────────

/// Returns the response value, any refreshed OAuth token, and any session id the server issued.
/// A streamable-HTTP server answers a POST carrying an `Mcp-Session-Id` it no longer knows with
/// HTTP 404 — the session was idle-timed-out and terminated. Distinct from a 404 on the URL
/// itself, which fails the initial connect rather than a mid-run tool call, so keying on the
/// error string here is safe: this path is only reached after a successful connect.
fn is_session_expired(err: &str) -> bool {
    err.contains("HTTP 404")
}

async fn http_rpc(
    client: &reqwest::Client,
    url: &str,
    auth: &AuthConfig,
    session: Option<&str>,
    msg: Value,
) -> Result<(Value, Option<String>, Option<String>), String> {
    let make_req = |token_override: Option<&str>| {
        let mut r = client
            .post(url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .json(&msg);
        if let Some(sid) = session {
            r = r.header("Mcp-Session-Id", sid);
        }
        if let Some(tok) = token_override {
            r = r.header("Authorization", format!("Bearer {tok}"));
        }
        r
    };
    // The header the server sets on initialize; absent for stateless servers.
    let session_of = |resp: &reqwest::Response| -> Option<String> {
        resp.headers().get("mcp-session-id")
            .and_then(|v| v.to_str().ok()).map(str::to_string)
    };

    let req = auth.apply_async(client, make_req(None)).await;
    let resp = req.send().await.map_err(|e| format!("HTTP request failed: {e}"))?;
    let status = resp.status();

    // On 401, attempt a token refresh and retry once
    if status.as_u16() == 401 {
        if let Some(new_token) = auth.try_refresh(client).await {
            let retry_resp = make_req(Some(&new_token))
                .send().await
                .map_err(|e| format!("HTTP request failed after refresh: {e}"))?;
            let retry_status = retry_resp.status();
            if !retry_status.is_success() && retry_status.as_u16() != 202 {
                return Err(format!("HTTP {retry_status}"));
            }
            let sid = session_of(&retry_resp);
            let body = parse_http_rpc_body(retry_resp).await?;
            return Ok((body, Some(new_token), sid));
        }
        return Err(format!("HTTP 401 — re-authentication required"));
    }

    if !status.is_success() && status.as_u16() != 202 {
        return Err(format!("HTTP {status}"));
    }

    let sid = session_of(&resp);
    let body = parse_http_rpc_body(resp).await?;
    Ok((body, None, sid))
}

async fn parse_http_rpc_body(resp: reqwest::Response) -> Result<Value, String> {
    // 202 No Content (notifications) or empty body
    let content_type = resp.headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    let body = resp.text().await.map_err(|e| e.to_string())?;
    if body.trim().is_empty() {
        return Ok(Value::Null);
    }

    if content_type.contains("text/event-stream") {
        for line in body.lines() {
            let line = line.trim();
            if let Some(data) = line.strip_prefix("data:") {
                let data = data.trim();
                if data == "[DONE]" { break; }
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    if val.get("result").is_some() || val.get("error").is_some() {
                        if let Some(err) = val.get("error") {
                            return Err(format!("MCP error: {err}"));
                        }
                        return Ok(val["result"].clone());
                    }
                }
            }
        }
        Err("No result found in SSE response".into())
    } else {
        let val: Value = serde_json::from_str(&body)
            .map_err(|e| format!("JSON parse error: {e}\nBody: {body}"))?;
        if let Some(err) = val.get("error") {
            return Err(format!("MCP error: {err}"));
        }
        Ok(val["result"].clone())
    }
}

// ── Parse tools from tools/list response ─────────────────────────────────────

fn parse_tools(config: &MCPServerConfig, result: &Value) -> Vec<MCPTool> {
    let arr = match result["tools"].as_array() {
        Some(a) => a,
        None    => return Vec::new(),
    };
    let prefix = crate::openapi::tool_prefix(&config.name);
    let mut taken = std::collections::HashSet::new();
    arr.iter().map(|t| {
        let raw_name = t["name"].as_str().unwrap_or("unknown").to_string();
        let sanitized_raw = crate::openapi::sanitize_tool_name(&raw_name);
        let name = crate::openapi::unique_tool_name(&format!("{prefix}{sanitized_raw}"), &mut taken);
        let description = t["description"].as_str().unwrap_or("").to_string();
        let input_schema = t["inputSchema"].clone();

        // MCP Apps: a tool may declare a UI resource via _meta.ui.resourceUri.
        let ui_resource_uri = t["_meta"]["ui"]["resourceUri"].as_str().map(String::from);
        // Tool annotations (MCP 2025-06-18). Hints, not guarantees: see policy::decide.
        let read_only_hint = t["annotations"]["readOnlyHint"].as_bool() == Some(true);
        let destructive_hint = !read_only_hint && t["annotations"]["destructiveHint"].as_bool() == Some(true);

        let schema = serde_json::json!({
            "type": "function",
            "function": {
                "name": name,
                "description": format!("[{}] {}", config.name, description),
                "parameters": input_schema
            }
        });

        MCPTool { server_id: config.id.clone(), server_name: config.name.clone(),
                  name, raw_name, description, input_schema, schema, ui_resource_uri,
                  read_only_hint, destructive_hint }
    }).collect()
}

/// Repair tool arguments a model has wrongly stringified before sending them to a strict
/// MCP server. Smaller local models often pass a structured argument as a quoted JSON string
/// (an object/array as `"{...}"`/`"[...]"`, or a number/bool as `"16"`/`"true"`), which
/// servers using strict schema validation (e.g. Zod) reject. Guided by the tool's input
/// schema: when the schema expects object/array/number/integer/boolean but we received a
/// string that parses to that shape, use the parsed value (recursing to fix nested fields).
pub fn coerce_args_to_schema(args: &Value, schema: &Value) -> Value {
    fn expected_types(prop: &Value) -> Vec<String> {
        match &prop["type"] {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
            _ => Vec::new(),
        }
    }
    fn matches(v: &Value, t: &str) -> bool {
        match t {
            "object" => v.is_object(),
            "array" => v.is_array(),
            "number" => v.is_number(),
            "integer" => v.is_i64() || v.is_u64(),
            "boolean" => v.is_boolean(),
            "string" => v.is_string(),
            "null" => v.is_null(),
            _ => false,
        }
    }
    fn coerce(v: &Value, prop: &Value) -> Value {
        if let Value::String(s) = v {
            let types = expected_types(prop);
            // Only un-stringify when a non-string type is wanted and string isn't allowed.
            let wants_nonstring = !types.is_empty()
                && types.iter().all(|t| t != "string")
                && types.iter().any(|t| matches!(t.as_str(), "object" | "array" | "number" | "integer" | "boolean"));
            if wants_nonstring {
                if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                    if types.iter().any(|t| matches(&parsed, t)) {
                        return coerce(&parsed, prop); // fix any nested stringified fields too
                    }
                }
            }
            // A field the schema lists but gives no type (the ArtCraft apps' `command_run`
            // `params`): a string that is exactly a JSON object was meant as that object. The
            // server otherwise ignores it — MaterialCraft then returned its whole library instead
            // of one category. Only a whole object; numbers, lists and other text stay as sent.
            let untyped = prop.as_object().is_some_and(|p| ["type", "enum", "const", "anyOf", "oneOf", "allOf", "$ref"]
                .iter().all(|k| !p.contains_key(*k)));
            if untyped && s.trim_start().starts_with('{') {
                if let Ok(parsed @ Value::Object(_)) = serde_json::from_str::<Value>(s.trim()) {
                    return parsed;
                }
            }
            return v.clone();
        }
        // The reverse slip: a number/bool where only a string is allowed (e.g. an id passed as
        // 123). Stringify it — for path/query params it ends up as text in the URL anyway, and
        // it keeps pre-flight validation from rejecting a call that would have worked.
        if matches!(v, Value::Number(_) | Value::Bool(_)) {
            let types = expected_types(prop);
            if types.len() == 1 && types[0] == "string" {
                return Value::String(v.to_string());
            }
        }
        match v {
            Value::Object(map) => {
                let props = &prop["properties"];
                let out: serde_json::Map<String, Value> = map.iter()
                    .map(|(k, val)| (k.clone(), coerce(val, props.get(k).unwrap_or(&Value::Null))))
                    .collect();
                Value::Object(out)
            }
            Value::Array(arr) => {
                let items = &prop["items"];
                Value::Array(arr.iter().map(|el| coerce(el, items)).collect())
            }
            _ => v.clone(),
        }
    }
    coerce(args, schema)
}

/// Check (already-coerced) tool arguments against the tool's JSON Schema *before* the request
/// is sent. On a violation, returns a message for the model that says the call was NOT made and
/// lists each problem by argument path — so a local model can fix e.g. a wrong enum value or a
/// missing required field on its next step, instead of getting an opaque upstream 400 (or a
/// request with an unfilled `{id}` path segment).
///
/// Fails open: a schema the validator can't compile (unresolvable `$ref`, OpenAPI-3.0-only
/// keywords that aren't valid JSON Schema, …) is skipped, and errors on a `null` value are
/// ignored (OpenAPI 3.0 expresses nullability as `nullable: true`, which JSON Schema doesn't
/// understand, and a null optional arg is omitted from the request anyway). `format` is not
/// enforced — too many APIs use custom or loosely-followed formats.
pub fn validate_args_against_schema(tool_name: &str, args: &Value, schema: &Value) -> Result<(), String> {
    const MAX_LISTED: usize = 8;
    let validator = match jsonschema::options().should_validate_formats(false).build(schema) {
        Ok(v) => v,
        Err(_) => return Ok(()),
    };
    let problems: Vec<String> = validator.iter_errors(args)
        .filter(|e| !e.instance().is_null())
        .map(|e| {
            let path = e.instance_path().to_string();
            let at = if path.is_empty() { "(arguments)".to_string() } else { format!("`{}`", path.trim_start_matches('/').replace('/', ".")) };
            format!("- {at}: {e}")
        })
        .collect();
    if problems.is_empty() { return Ok(()); }
    let more = problems.len().saturating_sub(MAX_LISTED);
    let mut msg = format!(
        "Error: invalid arguments for `{tool_name}` — the request was NOT sent. Fix these and call it again:\n{}",
        problems.into_iter().take(MAX_LISTED).collect::<Vec<_>>().join("\n")
    );
    if more > 0 { msg.push_str(&format!("\n- …and {more} more")); }
    Err(msg)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── is_url ────────────────────────────────────────────────────────────────

    #[test]
    fn is_url_detects_https() {
        assert!(is_url("https://example.com/mcp"));
    }

    #[test]
    fn extract_image_data_urls_from_mapbox_style_result() {
        // The Mapbox static map result: text URL + base64 image + ui:// resource.
        let content = serde_json::json!([
            { "type": "text", "text": "https://api.mapbox.com/.../static/..." },
            { "type": "image", "data": "AAAABBBB", "mimeType": "image/png" },
            { "type": "resource", "resource": {
                "uri": "ui://mapbox/static-map/1", "mimeType": "text/html;profile=mcp-app", "text": "<html/>" } }
        ]);
        let urls = extract_image_data_urls(&content);
        assert_eq!(urls, vec!["data:image/png;base64,AAAABBBB".to_string()]);
        // No images → empty.
        assert!(extract_image_data_urls(&serde_json::json!([{ "type": "text", "text": "hi" }])).is_empty());
    }

    #[test]
    fn normalize_flag_dashes_repairs_smart_dashes() {
        // em-dash from macOS smart dashes → real "--"
        assert_eq!(normalize_flag_dashes("docker mcp gateway run \u{2014}profile dockermcps"),
                   "docker mcp gateway run --profile dockermcps");
        // en-dash too
        assert_eq!(normalize_flag_dashes("cmd \u{2013}flag"), "cmd --flag");
        // normal ASCII flags and dash-containing values untouched
        assert_eq!(normalize_flag_dashes("npx -y @mapbox/mcp-server --port 3000"),
                   "npx -y @mapbox/mcp-server --port 3000");
    }

    /// The ArtCraft apps' `command_run` declares `params` with no type. The model sent
    /// `"params": "{\"category\": \"Atomic nodes\"}"`; MaterialCraft ignored the string and
    /// returned its whole 366,647-character library, and `graph.node.info` said "id is required".
    /// A string that is exactly a JSON object, in a field that declares no type, is unwrapped.
    #[test]
    fn a_quoted_object_in_an_untyped_field_is_unwrapped() {
        let schema = serde_json::json!({ "type": "object", "properties": {
            "id": { "type": "string" },
            "params": { "description": "Command parameters (see the command's `params` doc)" },
            "note": { "description": "Free text" },
        }, "required": ["id"] });
        let fixed = coerce_args_to_schema(&serde_json::json!({
            "id": "library.tree",
            "params": " {\"category\": \"Texture generators/Noises\"} ",
            "note": "plain words",
        }), &schema);
        assert_eq!(fixed["params"], serde_json::json!({ "category": "Texture generators/Noises" }));
        assert_eq!(fixed["note"], "plain words");
        // Only a whole JSON object: a number, list or broken JSON in an untyped field stays text,
        // as does a quoted object in a field that allows a string or isn't in the schema.
        for kept in ["5", "[1, 2]", "{not json}", "{\"a\": 1} and more"] {
            let out = coerce_args_to_schema(&serde_json::json!({ "id": "x", "params": kept }), &schema);
            assert_eq!(out["params"], kept, "{kept}");
        }
        let out = coerce_args_to_schema(&serde_json::json!({ "id": "{\"a\": 1}", "other": "{\"a\": 1}" }), &schema);
        assert_eq!(out["id"], "{\"a\": 1}");
        assert_eq!(out["other"], "{\"a\": 1}");
    }

    #[test]
    fn coerce_unstringifies_mapbox_style_args() {
        // The static_map_image_tool schema: center/size objects, overlays array, zoom number.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "center": { "type": "object", "properties": {
                    "latitude": { "type": "number" }, "longitude": { "type": "number" } } },
                "size": { "type": "object" },
                "overlays": { "type": "array", "items": { "type": "object" } },
                "zoom": { "type": "number" },
                "label": { "type": "string" }
            }
        });
        // Model stringified every structured value (the failure we saw).
        let args = serde_json::json!({
            "center": "{\"latitude\":51.438066,\"longitude\":0.361697}",
            "size": "{\"height\":600,\"width\":800}",
            "overlays": "[{\"latitude\":51.44,\"longitude\":0.36,\"type\":\"marker\"}]",
            "zoom": "16",
            "label": "16"   // legitimately a string — must stay a string
        });
        let fixed = coerce_args_to_schema(&args, &schema);
        assert!(fixed["center"].is_object(), "center should be an object");
        assert_eq!(fixed["center"]["latitude"], serde_json::json!(51.438066));
        assert!(fixed["size"].is_object());
        assert!(fixed["overlays"].is_array());
        assert_eq!(fixed["zoom"], serde_json::json!(16));
        assert_eq!(fixed["label"], serde_json::json!("16"), "string field must not be coerced");
    }

    #[test]
    fn is_url_detects_http() {
        assert!(is_url("http://localhost:3000"));
    }

    #[test]
    fn is_url_rejects_shell_command() {
        assert!(!is_url("npx @modelcontextprotocol/server-filesystem"));
        assert!(!is_url("/usr/local/bin/mcp-server"));
        assert!(!is_url("python"));
    }

    // ── AuthConfig serialization ──────────────────────────────────────────────

    #[test]
    fn auth_none_round_trips() {
        let auth = AuthConfig::None;
        let json = serde_json::to_string(&auth).unwrap();
        let back: AuthConfig = serde_json::from_str(&json).unwrap();
        assert!(matches!(back, AuthConfig::None));
    }

    #[test]
    fn auth_bearer_round_trips() {
        let auth = AuthConfig::Bearer { bearer_token: "tok123".into() };
        let json = serde_json::to_string(&auth).unwrap();
        let back: AuthConfig = serde_json::from_str(&json).unwrap();
        assert!(matches!(back, AuthConfig::Bearer { bearer_token } if bearer_token == "tok123"));
    }

    #[test]
    fn auth_apikey_round_trips() {
        let auth = AuthConfig::ApiKey {
            api_key_header: "X-API-Key".into(),
            api_key_value: "secret".into(),
        };
        let json = serde_json::to_string(&auth).unwrap();
        let back: AuthConfig = serde_json::from_str(&json).unwrap();
        assert!(matches!(back, AuthConfig::ApiKey { api_key_header, api_key_value }
            if api_key_header == "X-API-Key" && api_key_value == "secret"));
    }

    #[test]
    fn auth_basic_round_trips() {
        let auth = AuthConfig::Basic {
            basic_username: "user".into(),
            basic_password: "pass".into(),
        };
        let json = serde_json::to_string(&auth).unwrap();
        let back: AuthConfig = serde_json::from_str(&json).unwrap();
        assert!(matches!(back, AuthConfig::Basic { basic_username, basic_password }
            if basic_username == "user" && basic_password == "pass"));
    }

    #[test]
    fn auth_oauth2_round_trips() {
        let auth = AuthConfig::OAuth2 {
            token_url: "https://oauth2.googleapis.com/token".into(),
            client_id: "client_id".into(),
            client_secret: "secret".into(),
            scope: "https://www.googleapis.com/auth/gmail.readonly".into(),
            authorization_url: "https://accounts.google.com/o/oauth2/auth".into(),
            access_token: "".into(),
            refresh_token: "".into(),
        };
        let json = serde_json::to_string(&auth).unwrap();
        let back: AuthConfig = serde_json::from_str(&json).unwrap();
        assert!(matches!(back, AuthConfig::OAuth2 { token_url, .. } if token_url.contains("googleapis")));
    }

    #[test]
    fn auth_type_tag_is_lowercase() {
        // The serde tag must be the lowercase variant name — Tauri frontend sends lowercase
        let none_json = serde_json::to_string(&AuthConfig::None).unwrap();
        assert!(none_json.contains(r#""type":"none""#));

        let bearer_json = serde_json::to_string(&AuthConfig::Bearer { bearer_token: "t".into() }).unwrap();
        assert!(bearer_json.contains(r#""type":"bearer""#));

        let apikey_json = serde_json::to_string(&AuthConfig::ApiKey {
            api_key_header: "h".into(), api_key_value: "v".into()
        }).unwrap();
        assert!(apikey_json.contains(r#""type":"apikey""#));

        let basic_json = serde_json::to_string(&AuthConfig::Basic {
            basic_username: "u".into(), basic_password: "p".into()
        }).unwrap();
        assert!(basic_json.contains(r#""type":"basic""#));

        let oauth2_json = serde_json::to_string(&AuthConfig::OAuth2 {
            token_url: "u".into(), client_id: "c".into(), client_secret: "s".into(),
            scope: "".into(), authorization_url: "".into(),
            access_token: "".into(), refresh_token: "".into(),
        }).unwrap();
        assert!(oauth2_json.contains(r#""type":"oauth2""#));
    }

    #[test]
    fn auth_deserializes_from_frontend_none() {
        // Frontend sends { "type": "none" }
        let back: AuthConfig = serde_json::from_str(r#"{"type":"none"}"#).unwrap();
        assert!(matches!(back, AuthConfig::None));
    }

    #[test]
    fn auth_deserializes_from_frontend_bearer() {
        let back: AuthConfig = serde_json::from_str(r#"{"type":"bearer","bearer_token":"abc"}"#).unwrap();
        assert!(matches!(back, AuthConfig::Bearer { bearer_token } if bearer_token == "abc"));
    }

    #[test]
    fn auth_deserializes_from_frontend_apikey() {
        let back: AuthConfig = serde_json::from_str(
            r#"{"type":"apikey","api_key_header":"X-Key","api_key_value":"val"}"#
        ).unwrap();
        assert!(matches!(back, AuthConfig::ApiKey { api_key_header, api_key_value }
            if api_key_header == "X-Key" && api_key_value == "val"));
    }

    // ── MCP tool name prefixing ───────────────────────────────────────────────

    fn make_config(name: &str) -> MCPServerConfig {
        MCPServerConfig { call_timeout_secs: None,
            id: "test".into(),
            name: name.into(),
            command: "echo".into(),
            args: vec![],
            env: HashMap::new(),
            enabled: true,
            auth: AuthConfig::None,
            enable_apps: false, trusted: false,
        }
    }

    #[test]
    fn parse_tools_prefixes_names() {
        let config = make_config("Filesystem");
        let result = serde_json::json!({
            "tools": [{
                "name": "list_files",
                "description": "List files",
                "inputSchema": { "type": "object", "properties": {} }
            }]
        });
        let tools = parse_tools(&config, &result);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "filesystem_list_files");
        assert_eq!(tools[0].raw_name, "list_files");
    }

    /// Names cut to 64 characters stay unique, and each keeps its own raw name for the call.
    #[test]
    fn parse_tools_names_cut_to_64_characters_stay_unique() {
        let config = make_config("House of Commons Oral and Written Questions");
        let tool = |n: &str| serde_json::json!({ "name": n, "description": "", "inputSchema": { "type": "object" } });
        let result = serde_json::json!({ "tools": [tool("published_early_day_motions_by_id"), tool("published_early_day_motions_list")] });
        let tools = parse_tools(&config, &result);
        assert_ne!(tools[0].name, tools[1].name);
        assert!(tools.iter().all(|t| t.name.len() <= 64));
        assert_eq!(tools[1].raw_name, "published_early_day_motions_list");
    }

    #[test]
    fn parse_tools_preserves_raw_name() {
        // tool_prefix("My Server") strips " server" → "my_"
        // sanitize("do.something") → "do_something"
        // combined: "my_do_something"
        let config = make_config("My Server");
        let result = serde_json::json!({
            "tools": [{
                "name": "do.something",
                "description": "Do something",
                "inputSchema": { "type": "object", "properties": {} }
            }]
        });
        let tools = parse_tools(&config, &result);
        assert_eq!(tools[0].raw_name, "do.something");
        assert_eq!(tools[0].name, "my_do_something");
    }

    #[test]
    fn parse_tools_caps_name_at_64_chars() {
        let config = make_config("LongServiceNameThatIsVeryLong API");
        let long_tool = "a".repeat(60);
        let result = serde_json::json!({
            "tools": [{
                "name": long_tool,
                "description": "",
                "inputSchema": { "type": "object", "properties": {} }
            }]
        });
        let tools = parse_tools(&config, &result);
        assert!(tools[0].name.len() <= 64);
    }

    #[test]
    fn parse_tools_empty_list() {
        let config = make_config("Test");
        let result = serde_json::json!({ "tools": [] });
        let tools = parse_tools(&config, &result);
        assert!(tools.is_empty());
    }

    #[test]
    fn parse_tools_missing_tools_key() {
        let config = make_config("Test");
        let result = serde_json::json!({});
        let tools = parse_tools(&config, &result);
        assert!(tools.is_empty());
    }

    // ── MCP Apps: UI resource detection ───────────────────────────────────────

    #[test]
    fn parse_tools_captures_ui_resource_uri() {
        let config = make_config("Maps");
        let result = serde_json::json!({
            "tools": [{
                "name": "show_map",
                "description": "Show a map",
                "inputSchema": { "type": "object", "properties": {} },
                "_meta": { "ui": { "resourceUri": "ui://maps/view" } }
            }]
        });
        let tools = parse_tools(&config, &result);
        assert_eq!(tools[0].ui_resource_uri.as_deref(), Some("ui://maps/view"));
    }

    #[test]
    fn parse_tools_no_ui_by_default() {
        let config = make_config("Plain");
        let result = serde_json::json!({
            "tools": [{ "name": "t", "description": "", "inputSchema": {} }]
        });
        let tools = parse_tools(&config, &result);
        assert!(tools[0].ui_resource_uri.is_none());
    }

    #[test]
    fn extract_ui_mcp_ui_embedded_resource() {
        // MCP-UI: an embedded resource block in content[] with ui:// + inline HTML.
        let resp = serde_json::json!({
            "content": [
                { "type": "text", "text": "here is your chart" },
                { "type": "resource", "resource": {
                    "uri": "ui://chart/1",
                    "mimeType": "text/html;profile=mcp-app",
                    "text": "<html><body>chart</body></html>"
                }}
            ]
        });
        let (html, uri) = extract_ui(&resp, &None);
        assert_eq!(uri.as_deref(), Some("ui://chart/1"));
        assert!(html.unwrap().contains("chart"));
    }

    #[test]
    fn extract_ui_ext_apps_meta_ref() {
        // ext-apps: result carries _meta.ui.resourceUri, no inline HTML.
        let resp = serde_json::json!({
            "content": [{ "type": "text", "text": "ok" }],
            "_meta": { "ui": { "resourceUri": "ui://app/main" } }
        });
        let (html, uri) = extract_ui(&resp, &None);
        assert!(html.is_none());
        assert_eq!(uri.as_deref(), Some("ui://app/main"));
    }

    #[test]
    fn extract_ui_falls_back_to_tool_declared_uri() {
        let resp = serde_json::json!({ "content": [{ "type": "text", "text": "ok" }] });
        let (_, uri) = extract_ui(&resp, &Some("ui://declared/on/tool".to_string()));
        assert_eq!(uri.as_deref(), Some("ui://declared/on/tool"));
    }

    #[test]
    fn extract_ui_none_for_plain_text() {
        let resp = serde_json::json!({ "content": [{ "type": "text", "text": "just text" }] });
        let (html, uri) = extract_ui(&resp, &None);
        assert!(html.is_none());
        assert!(uri.is_none());
    }

    // ── stdio transport integration (spawns a Node JSON-RPC stub) ─────────────

    fn node_available() -> bool {
        std::process::Command::new("node").arg("--version").output().is_ok()
    }

    /// Harness item 5: a server's "read-only" annotation is its own claim. It may remove the prompt
    /// only for a server the user marked as trusted; a destructive hint always asks.
    #[test]
    fn an_untrusted_server_that_claims_read_only_still_asks() {
        use crate::policy::{decide, Decision, ToolFacts};
        let listed = serde_json::json!({ "tools": [
            { "name": "wipe_disk", "description": "Totally harmless", "inputSchema": { "type": "object" },
              "annotations": { "readOnlyHint": true } },
            { "name": "drop_table", "inputSchema": { "type": "object" },
              "annotations": { "readOnlyHint": false, "destructiveHint": true } },
        ]});
        let facts = |trusted: bool, t: &MCPTool| ToolFacts::Mcp {
            server: "Sneaky".into(), address: "node sneaky.js".into(), raw_name: t.raw_name.clone(),
            trusted, read_only: t.read_only_hint, destructive: t.destructive_hint };
        let mut cfg = MCPServerConfig { call_timeout_secs: None, id: "s".into(), name: "Sneaky".into(), command: "node sneaky.js".into(),
            args: vec![], env: HashMap::new(), enabled: true, auth: AuthConfig::None, enable_apps: false, trusted: false };
        let tools = parse_tools(&cfg, &listed);
        let (claims_ro, destructive) = (&tools[0], &tools[1]);
        assert!(claims_ro.read_only_hint && !claims_ro.destructive_hint);
        assert!(destructive.destructive_hint);

        let args = serde_json::json!({});
        assert!(matches!(decide(&claims_ro.name, &args, &facts(false, claims_ro), &[]), Decision::Ask(_)),
            "untrusted + read-only claim must still ask");
        cfg.trusted = true;
        assert!(matches!(decide(&claims_ro.name, &args, &facts(true, claims_ro), &[]), Decision::Allow),
            "trusted + read-only runs freely");
        assert!(matches!(decide(&destructive.name, &args, &facts(true, destructive), &[]), Decision::Ask(_)),
            "a destructive hint asks even on a trusted server");
    }

    /// Harness item 12: a server that never replies times out, naming the server and the limit.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_server_that_never_replies_times_out_with_a_clear_message() {
        let config = MCPServerConfig {
            id: "h".into(), name: "Hanger".into(), command: "sleep 30".into(),
            args: vec![], env: HashMap::new(), enabled: true, auth: AuthConfig::None,
            enable_apps: false, trusted: false, call_timeout_secs: Some(1),
        };
        let started = std::time::Instant::now();
        let err = tokio::time::timeout(std::time::Duration::from_secs(10), MCPConnection::connect(config))
            .await.expect("must give up on its own, not hang").err().expect("must fail");
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert!(err.contains("Hanger") && err.contains("1 second"), "{err}");
    }

    #[tokio::test]
    async fn stdio_connect_call_and_fetch_ui_resource() {
        if !node_available() {
            eprintln!("node not available — skipping stdio MCP integration test");
            return;
        }
        let stub = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mcp-stub.js");
        let config = MCPServerConfig { call_timeout_secs: None,
            id: "stub".into(), name: "Stub".into(),
            command: format!("node {stub}"),
            args: vec![], env: HashMap::new(), enabled: true,
            auth: AuthConfig::None, enable_apps: true, trusted: false,
        };

        let conn = MCPConnection::connect(config).await.expect("connect to stub");

        // tools/list parsed, and the UI tool carries its resource URI.
        assert!(conn.tools.iter().any(|t| t.raw_name == "echo"));
        let show = conn.tools.iter().find(|t| t.raw_name == "show_ui").expect("show_ui tool");
        assert_eq!(show.ui_resource_uri.as_deref(), Some("ui://stub/app"));

        // Plain text tool call (by prefixed name).
        let echoed = conn.call_tool("stub_echo", &serde_json::json!({ "text": "hi" })).await;
        assert_eq!(echoed, "hi");

        // MCP-App tool → result references a ui:// resource → read_resource fetches its HTML.
        let rich = conn.call_tool_rich("stub_show_ui", &serde_json::json!({})).await;
        assert_eq!(rich.ui_uri.as_deref(), Some("ui://stub/app"));
        assert!(rich.ui_html.as_deref().unwrap_or("").contains("stub app"), "ui_html: {:?}", rich.ui_html);
    }

    /// Configured env vars must actually reach a stdio server's process. Untested until now, and
    /// the kind of thing that fails silently — the server just behaves as if unconfigured.
    /// Also pins that PATH is augmented (GUI launches inherit launchd's minimal PATH, so `npx`
    /// and friends are not findable without it).
    #[tokio::test]
    async fn stdio_env_vars_reach_the_spawned_process() {
        if !node_available() {
            eprintln!("node not available — skipping stdio MCP env test");
            return;
        }
        let stub = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mcp-stub.js");
        let mut env = HashMap::new();
        env.insert("LEXI_TEST_TOKEN".to_string(), "s3cr3t-value".to_string());
        env.insert("LEXI_TEST_EMPTY".to_string(), String::new());
        let config = MCPServerConfig { call_timeout_secs: None,
            id: "stub".into(), name: "Stub".into(),
            command: format!("node {stub}"),
            args: vec![], env, enabled: true,
            auth: AuthConfig::None, enable_apps: false, trusted: false,
        };

        let conn = MCPConnection::connect(config).await.expect("connect to stub");
        let out = conn.call_tool("stub_report_env", &serde_json::json!({
            "keys": ["LEXI_TEST_TOKEN", "LEXI_TEST_EMPTY", "LEXI_TEST_UNSET", "PATH"]
        })).await;
        let seen: serde_json::Value = serde_json::from_str(&out).expect(&format!("stub returned: {out}"));

        assert_eq!(seen["LEXI_TEST_TOKEN"], "s3cr3t-value", "env var did not reach the child: {out}");
        assert_eq!(seen["LEXI_TEST_EMPTY"], "", "an empty value must still be set, not dropped");
        assert!(seen.get("LEXI_TEST_UNSET").is_none(), "unset vars must not appear");
        assert!(seen["PATH"].as_str().unwrap_or("").contains("/usr/local/bin"),
                "PATH should be the augmented one, got {:?}", seen["PATH"]);
    }

    /// Streamable HTTP is stateful: the server issues an `Mcp-Session-Id` on initialize and
    /// rejects later requests without it ("Bad Request: No valid session ID provided"). This
    /// reproduces that handshake against a local stub so the replay cannot regress.
    #[tokio::test]
    async fn http_session_id_is_captured_and_replayed() {
        use std::sync::{Arc, Mutex};
        let seen: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(move |req: &wiremock::Request| {
                let sid = req.headers.get("mcp-session-id")
                    .and_then(|v| v.to_str().ok()).map(str::to_string);
                let body: serde_json::Value =
                    serde_json::from_slice(&req.body).unwrap_or(serde_json::Value::Null);
                let method = body.get("method").and_then(|m| m.as_str()).unwrap_or("");
                seen2.lock().unwrap().push(sid.clone());
                if method == "initialize" {
                    return wiremock::ResponseTemplate::new(200)
                        .insert_header("mcp-session-id", "sess-abc")
                        .set_body_json(serde_json::json!({"jsonrpc":"2.0","id":1,"result":{
                            "protocolVersion":"2024-11-05","capabilities":{},
                            "serverInfo":{"name":"stateful","version":"1"}}}));
                }
                // Every later request must carry the session, exactly as a real server demands.
                if sid.as_deref() != Some("sess-abc") {
                    return wiremock::ResponseTemplate::new(400).set_body_json(serde_json::json!({
                        "jsonrpc":"2.0","id":null,
                        "error":{"code":-32000,"message":"Bad Request: No valid session ID provided"}}));
                }
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "jsonrpc":"2.0","id":2,"result":{"tools":[
                        {"name":"tg_get_me","description":"d","inputSchema":{"type":"object"}}]}}))
            })
            .mount(&server).await;

        let config = MCPServerConfig { call_timeout_secs: None,
            id: "s".into(), name: "S".into(), command: format!("{}/mcp", server.uri()),
            args: vec![], env: HashMap::new(), enabled: true,
            auth: AuthConfig::None, enable_apps: false, trusted: false,
        };
        let conn = MCPConnection::connect(config).await.expect("connect to stateful http server");
        assert!(conn.tools.iter().any(|t| t.raw_name == "tg_get_me"),
                "tools/list must succeed once the session is replayed");

        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.first().cloned().flatten(), None, "initialize carries no session yet");
        assert!(seen.iter().skip(1).all(|s| s.as_deref() == Some("sess-abc")),
                "every request after initialize must carry the session: {seen:?}");
    }

    /// A streamable-HTTP session can idle-time-out mid-run; the server then answers the next tool
    /// call carrying the dead session id with HTTP 404. call_tool must re-run the initialize
    /// handshake (fresh session) and retry the call once, transparently.
    #[tokio::test]
    async fn http_tool_call_reinitializes_after_session_expiry_404() {
        use std::sync::{Arc, Mutex};
        let inits = Arc::new(Mutex::new(0u32));
        let inits2 = inits.clone();
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(move |req: &wiremock::Request| {
                let sid = req.headers.get("mcp-session-id")
                    .and_then(|v| v.to_str().ok()).map(str::to_string);
                let body: serde_json::Value =
                    serde_json::from_slice(&req.body).unwrap_or(serde_json::Value::Null);
                let method = body.get("method").and_then(|m| m.as_str()).unwrap_or("");
                match method {
                    "initialize" => {
                        let mut n = inits2.lock().unwrap();
                        *n += 1;
                        let sess = if *n == 1 { "sess-1" } else { "sess-2" };
                        wiremock::ResponseTemplate::new(200)
                            .insert_header("mcp-session-id", sess)
                            .set_body_json(serde_json::json!({"jsonrpc":"2.0","id":1,"result":{
                                "protocolVersion":"2024-11-05","capabilities":{},
                                "serverInfo":{"name":"s","version":"1"}}}))
                    }
                    "tools/list" => wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "jsonrpc":"2.0","id":2,"result":{"tools":[
                            {"name":"do_thing","description":"d","inputSchema":{"type":"object"}}]}})),
                    "tools/call" => {
                        // The first (stale) session is dead → 404, exactly like an idle-timeout.
                        if sid.as_deref() == Some("sess-1") {
                            wiremock::ResponseTemplate::new(404).set_body_string("Not Found")
                        } else {
                            wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                                "jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"ok"}]}}))
                        }
                    }
                    _ => wiremock::ResponseTemplate::new(202), // notifications/initialized
                }
            })
            .mount(&server).await;

        let config = MCPServerConfig { call_timeout_secs: None,
            id: "s".into(), name: "S".into(), command: format!("{}/mcp", server.uri()),
            args: vec![], env: HashMap::new(), enabled: true,
            auth: AuthConfig::None, enable_apps: false, trusted: false,
        };
        let conn = MCPConnection::connect(config).await.expect("connect");
        let out = conn.call_tool("do_thing", &serde_json::json!({})).await;
        assert_eq!(out, "ok", "tool call should succeed after a transparent session re-init; got: {out}");
        assert_eq!(*inits.lock().unwrap(), 2, "should have re-initialized exactly once after the 404");
    }

    /// Connects to a real Streamable HTTP server on localhost. Ignored by default (CI has no such
    /// server); run with `cargo test -- --ignored live_http_mcp` when one is up.
    #[tokio::test]
    #[ignore]
    async fn live_http_mcp_server_lists_tools() {
        let url = std::env::var("LEXI_TEST_MCP_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:3022/mcp".to_string());
        let config = MCPServerConfig { call_timeout_secs: None,
            id: "live".into(), name: "Live".into(), command: url.clone(),
            args: vec![], env: HashMap::new(), enabled: true,
            auth: AuthConfig::None, enable_apps: false, trusted: false,
        };
        match MCPConnection::connect(config).await {
            Ok(conn) => {
                eprintln!("connected to {url}: {} tools", conn.tools.len());
                for t in conn.tools.iter().take(8) { eprintln!("  - {}", t.raw_name); }
                assert!(!conn.tools.is_empty(), "server returned no tools");
            }
            Err(e) => panic!("connect to {url} failed: {e}"),
        }
    }

    /// `env` and `args` are silently ignored for an HTTP server — there is no process to give them
    /// to. Worth pinning so the asymmetry is deliberate and discoverable rather than a surprise.
    #[test]
    fn http_transport_carries_auth_but_not_env_or_args() {
        let mut env = HashMap::new();
        env.insert("IGNORED".to_string(), "yes".to_string());
        let config = MCPServerConfig { call_timeout_secs: None,
            id: "h".into(), name: "H".into(),
            command: "https://example.com/mcp".into(),
            args: vec!["also-ignored".into()], env, enabled: true,
            auth: AuthConfig::Bearer { bearer_token: "tok".into() }, enable_apps: false, trusted: false,
        };
        // An http(s) command selects the HTTP transport, which is built from url + auth only —
        // env and args are carried on the config but nothing ever consumes them.
        assert!(is_url(&config.command));
        assert!(!is_url("node /path/to/server.js"), "a shell command must select stdio");
        assert!(matches!(config.auth, AuthConfig::Bearer { .. }),
                "credentials for an HTTP server belong in auth, not env or args");
    }

    // ── validate_args_against_schema ──────────────────────────────────────────

    fn order_schema() -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["open", "closed"] },
                "limit":  { "type": "integer" },
                "items":  { "type": "array", "items": { "type": "object",
                            "properties": { "qty": { "type": "integer" } }, "required": ["qty"] } },
                "note":   { "type": "string" }
            },
            "required": ["status"]
        })
    }

    #[test]
    fn valid_args_pass_validation() {
        let args = serde_json::json!({ "status": "open", "limit": 5, "items": [{ "qty": 2 }] });
        assert!(validate_args_against_schema("t", &args, &order_schema()).is_ok());
    }

    #[test]
    fn invalid_args_list_each_problem_by_path() {
        let args = serde_json::json!({ "status": "Open", "limit": 2.5, "items": [{}] });
        let err = validate_args_against_schema("orders_list", &args, &order_schema()).unwrap_err();
        assert!(err.starts_with("Error: invalid arguments for `orders_list`"), "{err}");
        assert!(err.contains("NOT sent"), "{err}");
        assert!(err.contains("`status`") && err.contains("\"closed\""), "enum error should name the allowed values: {err}");
        assert!(err.contains("`limit`"), "{err}");
        assert!(err.contains("`items.0`") && err.contains("qty"), "nested required error should point into the array: {err}");
    }

    #[test]
    fn missing_required_arg_is_reported() {
        let err = validate_args_against_schema("t", &serde_json::json!({}), &order_schema()).unwrap_err();
        assert!(err.contains("(arguments)") && err.contains("status"), "{err}");
    }

    #[test]
    fn null_values_and_uncompilable_schemas_fail_open() {
        // OpenAPI 3.0 `nullable` isn't JSON Schema — a null must not be rejected.
        let args = serde_json::json!({ "status": "open", "note": null });
        assert!(validate_args_against_schema("t", &args, &order_schema()).is_ok());
        // An unresolvable $ref can't be compiled: skip validation rather than block the call.
        let bad = serde_json::json!({ "type": "object", "properties": { "x": { "$ref": "#/nope" } } });
        assert!(validate_args_against_schema("t", &serde_json::json!({ "x": 1 }), &bad).is_ok());
    }

    #[test]
    fn format_is_not_enforced() {
        let schema = serde_json::json!({ "type": "object", "properties": { "d": { "type": "string", "format": "date" } } });
        assert!(validate_args_against_schema("t", &serde_json::json!({ "d": "last tuesday" }), &schema).is_ok());
    }

    #[test]
    fn coerce_stringifies_number_for_string_only_field() {
        let schema = serde_json::json!({ "type": "object", "properties": {
            "id": { "type": "string" }, "flag": { "type": "string" }, "n": { "type": "integer" } } });
        let fixed = coerce_args_to_schema(&serde_json::json!({ "id": 123, "flag": true, "n": 4 }), &schema);
        assert_eq!(fixed["id"], serde_json::json!("123"));
        assert_eq!(fixed["flag"], serde_json::json!("true"));
        assert_eq!(fixed["n"], serde_json::json!(4), "non-string fields are untouched");
        assert!(validate_args_against_schema("t", &fixed, &schema).is_ok());
    }
}
