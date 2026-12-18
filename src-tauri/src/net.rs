//! Limits for outside calls: API (OpenAPI), SPARQL and MCP (harness item 12).
//!
//! Defaults (Dio's choice): 10 seconds to connect, 120 seconds per call, and a safe read is
//! retried up to 2 times on a timeout, 429, 502, 503 or 504. A write is never repeated.

use std::time::Duration;

pub const CONNECT_SECS: u64 = 10;
pub const CALL_SECS: u64 = 120;
pub const RETRIES: u32 = 2;

/// Longest `Retry-After` honoured; a server asking for more is not retried.
const MAX_RETRY_AFTER_SECS: u64 = 30;

tokio::task_local! {
    /// Tests shorten the per-call limit for the task they run in.
    pub static CALL_SECS_OVERRIDE: u64;
}

/// The per-call limit for the current task.
pub fn call_secs() -> u64 {
    CALL_SECS_OVERRIDE.try_with(|s| *s).unwrap_or(CALL_SECS)
}

/// "1 second" / "120 seconds".
pub fn secs_text(s: u64) -> String {
    if s == 1 { "1 second".into() } else { format!("{s} seconds") }
}

/// An HTTP client for outside calls: gives up connecting after `CONNECT_SECS`.
pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .use_rustls_tls()
        .connect_timeout(Duration::from_secs(CONNECT_SECS))
        .build()
        .unwrap_or_default()
}

/// Send `req`, returning the status and body, or an error message naming the server and limit.
/// `label` names the server, e.g. "The API 'Shop'". Each attempt has `call_secs()` to finish.
/// When `safe` (a read), a timeout, 429, 502, 503 or 504 is retried up to `RETRIES` times after
/// 0.5 s, then 1 s, or the server's `Retry-After` when it gives one (up to 30 s; asked to wait
/// longer, it gives up). A write is sent exactly once, whatever comes back.
pub async fn send(label: &str, safe: bool, req: reqwest::RequestBuilder) -> Result<(u16, String), String> {
    let limit = call_secs();
    let mut current = req;
    let mut attempt: u32 = 0;
    loop {
        // Keep a copy before sending, for a retry. (A streamed body can't be copied: sent once.)
        let spare = if safe && attempt < RETRIES { current.try_clone() } else { None };
        // `wait`: None = not worth retrying; Some(None) = retry on our own schedule;
        // Some(Some(s)) = the server asked for s seconds.
        let (wait, outcome) = match current.timeout(Duration::from_secs(limit)).send().await {
            Ok(resp) => {
                let status = resp.status().as_u16();
                let asked = resp.headers().get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok()).and_then(|v| v.trim().parse::<u64>().ok());
                match resp.text().await {
                    Ok(body) => (matches!(status, 429 | 502 | 503 | 504).then_some(asked), Ok((status, body))),
                    Err(e) if e.is_timeout() => (Some(None), Err(timed_out(label, limit))),
                    Err(e) => (None, Err(format!("HTTP {status} — read error: {e}"))),
                }
            }
            Err(e) if e.is_timeout() => (Some(None), Err(timed_out(label, limit))),
            Err(e) => (None, Err(describe_error(e))),
        };
        let (Some(wait), Some(spare)) = (wait, spare) else { return outcome };
        let delay = match wait {
            Some(s) if s > MAX_RETRY_AFTER_SECS => return outcome,
            Some(s) => Duration::from_secs(s),
            None => Duration::from_millis(500 * (1u64 << attempt)),
        };
        tokio::time::sleep(delay).await;
        current = spare;
        attempt += 1;
    }
}

/// The message for a call that ran out of time.
pub fn timed_out(label: &str, limit: u64) -> String {
    format!("Request error: {label} did not reply within {}.", secs_text(limit))
}

/// A request error with its causes, as the tools have always reported it.
pub fn describe_error(e: reqwest::Error) -> String {
    let mut msg = format!("Request error: {e}");
    let mut src: Option<&dyn std::error::Error> = std::error::Error::source(&e);
    while let Some(cause) = src {
        msg.push_str(&format!("\n  caused by: {cause}"));
        src = cause.source();
    }
    msg
}
