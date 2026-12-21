//! Secrets in the operating system keychain (harness item 7).
//!
//! Settings (localStorage) and job files hold only references — `keychain:<path>` — never a key,
//! token or MCP environment value. Rust swaps a reference for its value just before a request or
//! a server start ([`resolve`] / [`resolve_or_ask`]), so the secret never returns to the webview.
//!
//! The keychain sits behind [`SecretStore`]. The app uses the OS keychain (macOS Keychain, Windows
//! Credential Manager, Linux Secret Service); tests use a per-thread fake and never touch it.
//!
//! When the keychain can't be used (no Secret Service on some Linux setups, or it is locked),
//! nothing falls back to plain text. A value entered this session is kept in memory until the app
//! quits; next session the user is asked for it when it is first needed (Dio's choice). Scheduled
//! jobs can't be asked, so they fail with the reason.

use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

pub const REF_PREFIX: &str = "keychain:";
#[cfg(not(test))]
const SERVICE: &str = if cfg!(debug_assertions) { "LexiChat Dev" } else { "LexiChat" };

pub fn is_ref(v: &str) -> bool { v.starts_with(REF_PREFIX) }

/// Why the keychain could not be used.
#[derive(Debug, Clone, PartialEq)]
pub enum StoreError {
    /// Nothing stored under this name.
    Missing,
    /// No keychain service, or it is locked / access was refused.
    Unavailable(String),
}

pub trait SecretStore: Send + Sync {
    fn set(&self, account: &str, value: &str) -> Result<(), StoreError>;
    fn get(&self, account: &str) -> Result<String, StoreError>;
    fn delete(&self, account: &str) -> Result<(), StoreError>;
}

/// The operating system keychain.
#[cfg(not(test))]
struct OsKeychain;

#[cfg(not(test))]
impl OsKeychain {
    fn entry(account: &str) -> Result<keyring::Entry, StoreError> {
        keyring::Entry::new(SERVICE, account).map_err(|e| StoreError::Unavailable(e.to_string()))
    }
    fn map(e: keyring::Error) -> StoreError {
        match e {
            keyring::Error::NoEntry => StoreError::Missing,
            other => StoreError::Unavailable(other.to_string()),
        }
    }
}

#[cfg(not(test))]
impl SecretStore for OsKeychain {
    fn set(&self, account: &str, value: &str) -> Result<(), StoreError> {
        Self::entry(account)?.set_password(value).map_err(Self::map)
    }
    fn get(&self, account: &str) -> Result<String, StoreError> {
        Self::entry(account)?.get_password().map_err(Self::map)
    }
    fn delete(&self, account: &str) -> Result<(), StoreError> {
        Self::entry(account)?.delete_credential().map_err(Self::map)
    }
}

/// The development build's keychain: every key in one entry, apart from the installed app's.
///
/// It used to share the installed app's entries. Both builds use the same names, so starting the
/// dev app replaced working keys with whatever its own, older settings held. And macOS sees each
/// rebuild as a new app and asks for the keychain password per entry, about twenty times; with
/// one entry, read once, it asks once.
#[cfg_attr(not(debug_assertions), allow(dead_code))]
struct OneEntry<S> {
    inner: S,
    /// Read on first use. A refusal is kept too, so it is not asked again this session.
    read: Mutex<Option<Result<BTreeMap<String, String>, StoreError>>>,
}

#[cfg_attr(not(debug_assertions), allow(dead_code))]
impl<S: SecretStore> OneEntry<S> {
    const ACCOUNT: &'static str = "all keys";

    fn new(inner: S) -> Self { Self { inner, read: Mutex::new(None) } }

    /// Run `f` on the keys, writing them back if it changed them.
    fn with<T>(&self, f: impl FnOnce(&mut BTreeMap<String, String>) -> T) -> Result<T, StoreError> {
        let mut read = self.read.lock().unwrap();
        let keys = read.get_or_insert_with(|| match self.inner.get(Self::ACCOUNT) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| StoreError::Unavailable(e.to_string())),
            Err(StoreError::Missing) => Ok(BTreeMap::new()),
            Err(e) => Err(e),
        }).as_mut().map_err(|e| e.clone())?;
        let mut next = keys.clone();
        let out = f(&mut next);
        if next != *keys {
            let json = serde_json::to_string(&next).map_err(|e| StoreError::Unavailable(e.to_string()))?;
            self.inner.set(Self::ACCOUNT, &json)?;
            *keys = next;
        }
        Ok(out)
    }
}

impl<S: SecretStore> SecretStore for OneEntry<S> {
    fn set(&self, account: &str, value: &str) -> Result<(), StoreError> {
        self.with(|k| { k.insert(account.into(), value.into()); })
    }
    fn get(&self, account: &str) -> Result<String, StoreError> {
        self.with(|k| k.get(account).cloned())?.ok_or(StoreError::Missing)
    }
    fn delete(&self, account: &str) -> Result<(), StoreError> {
        self.with(|k| { k.remove(account); })
    }
}

/// In-memory stand-in for tests. `locked` makes every call fail the way a locked keychain does.
#[derive(Default)]
pub struct FakeStore {
    pub values: Mutex<HashMap<String, String>>,
    pub locked: std::sync::atomic::AtomicBool,
}

impl FakeStore {
    fn check(&self) -> Result<(), StoreError> {
        if self.locked.load(std::sync::atomic::Ordering::SeqCst) {
            Err(StoreError::Unavailable("the keychain is locked".into()))
        } else { Ok(()) }
    }
}

impl SecretStore for FakeStore {
    fn set(&self, account: &str, value: &str) -> Result<(), StoreError> {
        self.check()?;
        self.values.lock().unwrap().insert(account.into(), value.into());
        Ok(())
    }
    fn get(&self, account: &str) -> Result<String, StoreError> {
        self.check()?;
        self.values.lock().unwrap().get(account).cloned().ok_or(StoreError::Missing)
    }
    fn delete(&self, account: &str) -> Result<(), StoreError> {
        self.check()?;
        self.values.lock().unwrap().remove(account);
        Ok(())
    }
}

/// The keychain plus this session's memory of values (read once, or entered when the keychain
/// couldn't take them). The memory is never written anywhere.
pub struct Vault {
    pub store: Box<dyn SecretStore>,
    session: Mutex<HashMap<String, String>>,
}

impl Vault {
    pub fn new(store: Box<dyn SecretStore>) -> Self { Self { store, session: Mutex::new(HashMap::new()) } }
    /// Forget everything held in memory — what quitting the app does.
    pub fn forget_session(&self) { self.session.lock().unwrap().clear(); }
}

#[cfg(not(test))]
static VAULT: std::sync::LazyLock<Vault> = std::sync::LazyLock::new(|| {
    #[cfg(debug_assertions)]
    return Vault::new(Box::new(OneEntry::new(OsKeychain)));
    #[cfg(not(debug_assertions))]
    Vault::new(Box::new(OsKeychain))
});

#[cfg(test)]
thread_local! {
    // Each test thread gets its own fake keychain: tests never see each other's, or the real one.
    static TEST_VAULT: &'static Vault = Box::leak(Box::new(Vault::new(Box::new(FakeStore::default()))));
}

/// Tests: replace this thread's vault (e.g. with a locked fake). Returns it for inspection.
#[cfg(test)]
pub fn install_test_vault(store: FakeStore) -> &'static Vault {
    let v: &'static Vault = Box::leak(Box::new(Vault::new(Box::new(store))));
    TEST_VAULT_OVERRIDE.with(|o| *o.borrow_mut() = Some(v));
    v
}

#[cfg(test)]
thread_local! {
    static TEST_VAULT_OVERRIDE: std::cell::RefCell<Option<&'static Vault>> = const { std::cell::RefCell::new(None) };
}

pub fn vault() -> &'static Vault {
    #[cfg(test)]
    { TEST_VAULT_OVERRIDE.with(|o| *o.borrow()).unwrap_or_else(|| TEST_VAULT.with(|v| *v)) }
    #[cfg(not(test))]
    { &VAULT }
}

fn account(reference: &str) -> &str { reference.strip_prefix(REF_PREFIX).unwrap_or(reference) }

/// A readable name for a reference, for messages: its last two path parts.
pub fn label(reference: &str) -> String {
    let parts: Vec<&str> = account(reference).split('/').collect();
    parts[parts.len().saturating_sub(2)..].join(" / ")
}

/// Result of saving secrets, sent back to the webview (no values in it).
#[derive(Serialize, Debug, Default)]
pub struct StoreOutcome {
    /// Saved in the keychain and read back intact.
    pub saved: usize,
    /// Set when some could not be saved: they work until the app quits, and nothing was written
    /// in plain text.
    pub problem: Option<String>,
}

/// Save `reference → value` pairs in the keychain, each read back to confirm it. Values are also
/// kept in memory for this session, so they work even when the keychain can't take them.
pub fn store_all(secrets: &BTreeMap<String, String>) -> StoreOutcome {
    let v = vault();
    let mut out = StoreOutcome::default();
    for (reference, value) in secrets {
        if !is_ref(reference) || value.is_empty() || is_ref(value) { continue; }
        v.session.lock().unwrap().insert(reference.clone(), value.clone());
        let acct = account(reference);
        let ok = v.store.set(acct, value).and_then(|_| v.store.get(acct));
        match ok {
            Ok(back) if &back == value => out.saved += 1,
            Ok(_) => { out.problem.get_or_insert_with(|| unavailable("the saved value did not read back intact")); }
            Err(StoreError::Unavailable(e)) => { out.problem.get_or_insert_with(|| unavailable(&e)); }
            Err(StoreError::Missing) => { out.problem.get_or_insert_with(|| unavailable("the value was not found after saving")); }
        }
    }
    out
}

fn unavailable(reason: &str) -> String {
    format!("LexiChat couldn't save keys to the system keychain ({reason}). They were NOT saved \
             anywhere else: they'll work until LexiChat quits, and you'll be asked for them again \
             next time.")
}

/// Every secret value used or entered since the app started, so a record can leave them out.
pub fn known_values() -> Vec<String> { vault().session.lock().unwrap().values().cloned().collect() }

/// The value behind `v`, or `v` itself if it is not a reference (a key typed this session and
/// not yet saved). Never asks the user; see [`resolve_or_ask`].
pub fn resolve(v: &str) -> Result<String, String> {
    if !is_ref(v) { return Ok(v.to_string()); }
    let vault = vault();
    if let Some(s) = vault.session.lock().unwrap().get(v) { return Ok(s.clone()); }
    match vault.store.get(account(v)) {
        Ok(s) => {
            vault.session.lock().unwrap().insert(v.to_string(), s.clone());
            Ok(s)
        }
        Err(StoreError::Missing) => Err(format!(
            "The saved key '{}' is not in the system keychain. Enter it again in Settings.", label(v))),
        Err(StoreError::Unavailable(e)) => Err(format!(
            "LexiChat couldn't read the key '{}' from the system keychain ({e}).", label(v))),
    }
}

// ── Asking the user (no keychain, or it is locked) ──────────────────────────────────────────────

type AskFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send>>;
type Asker = Box<dyn Fn(String, String) -> AskFuture + Send + Sync>;
static ASKER: std::sync::OnceLock<Asker> = std::sync::OnceLock::new();

tokio::task_local! {
    /// Set while a scheduled job runs: nobody is there to be asked.
    pub static IN_JOB: bool;
    /// Set while connecting in the background (MCP servers at startup): don't ask now, just note
    /// that a key was needed, so it can be asked for when a chat uses that server.
    pub static ASK_LATER: std::sync::Arc<std::sync::atomic::AtomicBool>;
}

#[cfg(test)]
type TestAsker = std::sync::Arc<dyn Fn(String) -> Option<String> + Send + Sync>;
#[cfg(test)]
thread_local! {
    static TEST_ASKER: std::cell::RefCell<Option<TestAsker>> = const { std::cell::RefCell::new(None) };
}
/// Stands in for the person asked for a key, on this test's thread only (the real asker is set
/// once for the whole process).
#[cfg(test)]
pub fn install_test_asker(f: impl Fn(String) -> Option<String> + Send + Sync + 'static) {
    TEST_ASKER.with(|a| *a.borrow_mut() = Some(std::sync::Arc::new(f)));
}

/// Install how to ask the user for a missing key (set once at app start; see lib.rs).
pub fn set_asker(f: Asker) { let _ = ASKER.set(f); }

/// Like [`resolve`], but when the keychain can't supply the value, ask the user for it (in a chat,
/// never in a job). An answer is kept in memory for the session only.
pub async fn resolve_or_ask(v: &str) -> Result<String, String> {
    match resolve(v) {
        Ok(s) => Ok(s),
        Err(why) => {
            if let Ok(later) = ASK_LATER.try_with(|l| l.clone()) {
                later.store(true, std::sync::atomic::Ordering::SeqCst);
                return Err(why);
            }
            let in_job = IN_JOB.try_with(|j| *j).unwrap_or(false);
            #[cfg(test)]
            let answer = if in_job { None } else { TEST_ASKER.with(|a| a.borrow().clone()).map(|ask| ask(v.to_string())) };
            #[cfg(not(test))]
            let answer: Option<Option<String>> = None;
            let answer = match answer {
                Some(a) => a,
                None => {
                    let Some(ask) = ASKER.get().filter(|_| !in_job) else {
                        return Err(if in_job { format!("{why} A scheduled job can't ask for it.") } else { why });
                    };
                    ask(v.to_string(), why.clone()).await
                }
            };
            match answer {
                Some(value) if !value.is_empty() => {
                    vault().session.lock().unwrap().insert(v.to_string(), value.clone());
                    Ok(value)
                }
                _ => Err(why),
            }
        }
    }
}

/// A refreshed OAuth token for a field holding `field_value`. If that field is a reference, the
/// new token goes into the keychain under it and the field stays as it is (`None`). Otherwise the
/// caller stores the token in the field as before (`Some`).
pub fn remember_refreshed(field_value: &str, new_token: &str) -> Option<String> {
    if !is_ref(field_value) { return Some(new_token.to_string()); }
    let mut one = BTreeMap::new();
    one.insert(field_value.to_string(), new_token.to_string());
    let _ = store_all(&one);
    None
}

// ── Moving plain-text secrets out of JSON (job files) ───────────────────────────────────────────

/// Auth fields that hold secrets. Mirrors `SECRET_AUTH_FIELDS` in src/secrets.ts.
pub const SECRET_FIELDS: &[&str] =
    &["bearer_token", "api_key_value", "basic_password", "client_secret", "access_token", "refresh_token", "apiKey", "api_key"];

/// Replace every plain-text secret in `v` with a reference under `prefix`, returning the values
/// to store. Secrets are the [`SECRET_FIELDS`] and every value of an `env` object. Array items
/// are addressed by their `id` (else index), so the same field always gets the same reference.
pub fn externalize(v: &mut serde_json::Value, prefix: &str) -> BTreeMap<String, String> {
    fn walk(v: &mut serde_json::Value, path: &str, in_env: bool, out: &mut BTreeMap<String, String>) {
        use serde_json::Value;
        match v {
            Value::Object(m) => for (k, x) in m.iter_mut() {
                let p = format!("{path}/{k}");
                match x {
                    Value::String(s) if (in_env || SECRET_FIELDS.contains(&k.as_str())) && !s.is_empty() && !is_ref(s) => {
                        let reference = format!("{REF_PREFIX}{p}");
                        out.insert(reference.clone(), std::mem::replace(s, reference));
                    }
                    _ => walk(x, &p, k == "env", out),
                }
            },
            Value::Array(a) => for (i, x) in a.iter_mut().enumerate() {
                let key = x.get("id").and_then(|id| id.as_str()).map(String::from).unwrap_or_else(|| i.to_string());
                walk(x, &format!("{path}/{key}"), false, out);
            },
            _ => {}
        }
    }
    let mut out = BTreeMap::new();
    walk(v, prefix, false, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts what reaches the keychain: on macOS each read can be a password prompt.
    #[derive(Default)]
    struct Counted { store: FakeStore, gets: std::sync::atomic::AtomicUsize, sets: std::sync::atomic::AtomicUsize }
    impl SecretStore for &'static Counted {
        fn set(&self, a: &str, v: &str) -> Result<(), StoreError> {
            self.sets.fetch_add(1, std::sync::atomic::Ordering::SeqCst); self.store.set(a, v)
        }
        fn get(&self, a: &str) -> Result<String, StoreError> {
            self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst); self.store.get(a)
        }
        fn delete(&self, a: &str) -> Result<(), StoreError> { self.store.delete(a) }
    }

    #[test]
    fn the_dev_keychain_is_one_entry_read_once() {
        use std::sync::atomic::Ordering::SeqCst;
        let kc: &'static Counted = Box::leak(Box::default());
        let dev = OneEntry::new(kc);
        assert_eq!(dev.get("a"), Err(StoreError::Missing));
        dev.set("a", "1").unwrap();
        dev.set("b", "2").unwrap();
        assert_eq!(dev.get("b").as_deref(), Ok("2"));
        assert_eq!(kc.gets.load(SeqCst), 1);
        assert_eq!(kc.store.values.lock().unwrap().keys().collect::<Vec<_>>(), ["all keys"]);

        // The next start reads it back, and saving the same keys again writes nothing.
        let dev = OneEntry::new(kc);
        dev.set("a", "1").unwrap();
        dev.set("b", "2").unwrap();
        assert_eq!((kc.gets.load(SeqCst), kc.sets.load(SeqCst)), (2, 2));
        dev.delete("a").unwrap();
        assert_eq!(dev.get("a"), Err(StoreError::Missing));

        // Refused once: reported every time, asked only once.
        kc.store.locked.store(true, SeqCst);
        let dev = OneEntry::new(kc);
        for _ in 0..3 { assert!(matches!(dev.get("b"), Err(StoreError::Unavailable(_)))); }
        assert_eq!(kc.gets.load(SeqCst), 3);
    }

    #[test]
    fn plain_values_pass_through_and_references_resolve() {
        install_test_vault(FakeStore::default());
        assert_eq!(resolve("sk-typed-just-now").unwrap(), "sk-typed-just-now");
        let mut m = BTreeMap::new();
        m.insert("keychain:settings/servers/s1/apiKey".to_string(), "sk-123".to_string());
        assert_eq!(store_all(&m).saved, 1);
        vault().forget_session(); // a restart
        assert_eq!(resolve("keychain:settings/servers/s1/apiKey").unwrap(), "sk-123");
    }

    /// Harness item 7: a locked (or absent) keychain is reported, the value works this session
    /// only, and nothing is ever written in plain text.
    #[test]
    fn a_locked_keychain_is_reported_and_nothing_falls_back_to_plain_text() {
        let _data = crate::test_rig::TempDataDir::new();
        let fake = FakeStore::default();
        fake.locked.store(true, std::sync::atomic::Ordering::SeqCst);
        let v = install_test_vault(fake);

        let mut m = BTreeMap::new();
        m.insert("keychain:settings/servers/s1/apiKey".to_string(), "sk-very-secret".to_string());
        let out = store_all(&m);
        assert_eq!(out.saved, 0);
        let problem = out.problem.expect("the user is told");
        assert!(problem.contains("system keychain") && problem.contains("locked"), "{problem}");

        assert_eq!(resolve("keychain:settings/servers/s1/apiKey").unwrap(), "sk-very-secret", "works this session");
        // Nothing in the data folder holds it.
        for e in walkdir(&crate::dirs_path()) {
            assert!(!std::fs::read_to_string(&e).unwrap_or_default().contains("sk-very-secret"), "{e:?}");
        }
        v.forget_session(); // restart: gone, and the reason is given
        let err = resolve("keychain:settings/servers/s1/apiKey").unwrap_err();
        assert!(err.contains("system keychain") && err.contains("locked"), "{err}");
    }

    #[test]
    fn externalize_replaces_every_kind_of_secret_and_is_stable() {
        let mut ctx = serde_json::json!({
            "openapi_specs": [{ "id": "gh", "auth": { "type": "oauth2", "client_id": "cid",
                "client_secret": "SEC-cs", "access_token": "SEC-at", "refresh_token": "SEC-rt" } }],
            "mcp_servers": [{ "id": "m1", "env": { "GITHUB_TOKEN": "SEC-ghp", "PATH_HINT": "SEC-opt" },
                "auth": { "type": "basic", "basic_username": "me", "basic_password": "SEC-pw" } }],
        });
        let found = externalize(&mut ctx, "job/j1");
        let text = ctx.to_string();
        assert!(!text.contains("SEC-"), "a secret was left in {text}");
        assert!(text.contains("\"me\"") && text.contains("\"cid\""), "non-secrets stay: {text}");
        assert_eq!(ctx["mcp_servers"][0]["env"]["GITHUB_TOKEN"], "keychain:job/j1/mcp_servers/m1/env/GITHUB_TOKEN");
        assert_eq!(found.len(), 6);
        assert!(externalize(&mut ctx, "job/j1").is_empty(), "a second pass finds nothing");
    }

    /// Harness item 7: secrets already saved in a job file move to the keychain once, the file
    /// keeps only references, and the keys still work after a restart.
    #[test]
    fn existing_keys_move_across_once_and_still_work_after_a_restart() {
        let _data = crate::test_rig::TempDataDir::new();
        let v = install_test_vault(FakeStore::default());
        // A jobs file written by an older version, secrets in plain text.
        let old = serde_json::json!([{
            "id": "j1", "name": "Digest", "enabled": true, "schedule": { "type": "Manual" },
            "prompt": "p", "model": "m", "system_prompt": null, "enabled_builtin_tools": [],
            "output_file": null, "created_at": "2026-01-01T00:00:00Z", "last_run_at": null,
            "profile_id": null, "profile_name": null,
            "profile_context": { "ollama_host": "", "allowed_dirs": [], "openapi_specs": [
                { "id": "gh", "title": "GH", "base_url": "https://api.example", "spec_json": "{}",
                  "auth": { "type": "bearer", "bearer_token": "SEC-bearer" } }],
              "mcp_servers": [{ "id": "m1", "name": "M", "command": "x", "args": [],
                  "env": { "API_TOKEN": "SEC-env" } }],
              "disabled_mcp_tools": [], "snapshot_at": "2026-01-01T00:00:00Z" },
        }]);
        std::fs::write(crate::jobs::jobs_path(), old.to_string()).unwrap();

        crate::jobs::move_job_secrets_to_keychain();
        let file = std::fs::read_to_string(crate::jobs::jobs_path()).unwrap();
        assert!(!file.contains("SEC-"), "plain text removed: {file}");
        let stored = v.store.get("job/j1/profile_context/openapi_specs/gh/auth/bearer_token").unwrap();
        assert_eq!(stored, "SEC-bearer");

        // Once: a second start finds nothing to move and leaves the file alone.
        crate::jobs::move_job_secrets_to_keychain();
        assert_eq!(std::fs::read_to_string(crate::jobs::jobs_path()).unwrap(), file);

        // Restart: memory gone, the job still gets its real values.
        v.forget_session();
        let job = crate::jobs::load_jobs().remove(0);
        let ctx = job.profile_context.unwrap();
        assert_eq!(resolve(&ctx.mcp_servers[0].env["API_TOKEN"]).unwrap(), "SEC-env");
        let auth = &ctx.openapi_specs[0].auth;
        let crate::mcp::AuthConfig::Bearer { bearer_token } = auth else { panic!("{auth:?}") };
        assert_eq!(resolve(bearer_token).unwrap(), "SEC-bearer");
    }

    /// If the keychain can't take them, the old file is left alone (to retry next start) rather
    /// than losing the keys.
    #[test]
    fn a_failed_move_leaves_the_old_file_alone() {
        let _data = crate::test_rig::TempDataDir::new();
        let fake = FakeStore::default();
        fake.locked.store(true, std::sync::atomic::Ordering::SeqCst);
        install_test_vault(fake);
        let old = r#"[{"id":"j1","name":"D","enabled":true,"schedule":{"type":"Manual"},"prompt":"p","model":"m","enabled_builtin_tools":[],"created_at":"2026-01-01T00:00:00Z","profile_context":{"ollama_host":"","allowed_dirs":[],"openapi_specs":[],"mcp_servers":[{"id":"m1","name":"M","command":"x","args":[],"env":{"K":"SEC-env"}}],"disabled_mcp_tools":[],"snapshot_at":""}}]"#;
        std::fs::write(crate::jobs::jobs_path(), old).unwrap();
        crate::jobs::move_job_secrets_to_keychain();
        assert_eq!(std::fs::read_to_string(crate::jobs::jobs_path()).unwrap(), old);
    }

    fn walkdir(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() { out.extend(walkdir(&p)); } else { out.push(p); }
            }
        }
        out
    }
}
