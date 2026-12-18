//! Crash-safe saved files (harness item 14).
//!
//! History, jobs and run logs used to be overwritten in place, and a file that couldn't be read
//! loaded as empty — so a save cut short by a crash or power loss lost the file, and the next
//! save made the loss permanent. Here:
//!
//! - `write_atomic` writes a temporary file in the same folder, flushes it to disk, keeps the
//!   previous version as `<name>.bak` and renames the new file into place. A save cut short
//!   leaves the previous file (or its backup) whole.
//! - `load_json` tells a missing file (a normal first run: empty, no fuss) from a damaged one.
//!   A damaged file is moved aside as `<name>.damaged-<time>` for inspection, the backup is
//!   loaded instead, and a notice is queued for the user (`take_notices`).
//! - `lock` serialises each load-change-save sequence on one file, so two writers (say two jobs
//!   finishing together) can't each load the old list and drop the other's change.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

#[cfg(test)]
thread_local! {
    static INTERRUPT_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // Per test thread, so parallel tests don't see each other's notices.
    static NOTICES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}
#[cfg(not(test))]
static NOTICES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Test only: the next save on this thread stops halfway, as if the app was killed mid-write.
#[cfg(test)]
pub(crate) fn interrupt_next_save() { INTERRUPT_NEXT.with(|c| c.set(true)); }

fn write_all_or_stop(f: &mut std::fs::File, bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(test)]
    if INTERRUPT_NEXT.with(|c| c.replace(false)) {
        f.write_all(&bytes[..bytes.len() / 2])?;
        return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "save interrupted (test)"));
    }
    f.write_all(bytes)
}

/// `index.json` → `index.json.bak` (a sibling in the same folder, so a rename stays atomic).
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

pub fn backup_path(path: &Path) -> PathBuf { sibling(path, ".bak") }

/// Save `bytes` to `path` so that a save cut short never leaves a half-written file. With
/// `keep_backup` the previous version is kept as `<name>.bak` (used when the file is the only
/// record of something: the history list, the jobs, the run log).
pub fn write_atomic(path: &Path, bytes: &[u8], keep_backup: bool) -> std::io::Result<()> {
    let tmp = sibling(path, ".tmp");
    let written = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        write_all_or_stop(&mut f, bytes)?;
        f.sync_all()
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    // A crash between these two renames leaves no file but a whole backup; load_json reads it.
    if keep_backup && path.exists() {
        std::fs::rename(path, backup_path(path))?;
    }
    std::fs::rename(&tmp, path)?;
    // Make the renames themselves durable (Unix; Windows has no directory handles to sync).
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        if let Ok(d) = std::fs::File::open(dir) { let _ = d.sync_all(); }
    }
    Ok(())
}

enum Read<T> { Parsed(T), Missing, Damaged(String) }

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Read<T> {
    match std::fs::read_to_string(path) {
        Ok(text) => match serde_json::from_str(&text) {
            Ok(v) => Read::Parsed(v),
            Err(e) => Read::Damaged(e.to_string()),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Read::Missing,
        Err(e) => Read::Damaged(e.to_string()),
    }
}

/// Load a JSON file saved by `write_atomic`. `what` names it for the user ("The chat history
/// list"). A missing file is a first run and loads as empty; a damaged one is not treated the same.
pub fn load_json<T: serde::de::DeserializeOwned + Default>(path: &Path, what: &str) -> T {
    let bak = backup_path(path);
    match read(path) {
        Read::Parsed(v) => v,
        // No file: a first run — or a crash between the two renames, which leaves the backup.
        Read::Missing => match read(&bak) { Read::Parsed(v) => v, _ => T::default() },
        Read::Damaged(why) => {
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs()).unwrap_or(0);
            let kept = sibling(path, &format!(".damaged-{stamp}"));
            // Moved aside, not left in place: the next save would otherwise replace the backup
            // with it, and keep it out of the way of the next load.
            let kept_note = match std::fs::rename(path, &kept) {
                Ok(()) => format!("The damaged file was kept as {}.", kept.display()),
                Err(_) => format!("The damaged file is {}.", path.display()),
            };
            match read::<T>(&bak) {
                Read::Parsed(v) => {
                    notice(format!("{what} could not be read ({why}), so the previous saved copy \
                        was loaded; the most recent change may be missing. {kept_note}"));
                    v
                }
                _ => {
                    notice(format!("{what} could not be read ({why}) and there was no good backup, \
                        so it is empty. {kept_note}"));
                    T::default()
                }
            }
        }
    }
}

fn notice(text: String) {
    eprintln!("[store] {text}");
    #[cfg(test)]
    NOTICES.with(|n| n.borrow_mut().push(text));
    #[cfg(not(test))]
    NOTICES.lock().unwrap_or_else(|e| e.into_inner()).push(text);
}

/// Problems found while loading saved files, for the user; each is returned once.
pub fn take_notices() -> Vec<String> {
    #[cfg(test)]
    return NOTICES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    #[cfg(not(test))]
    std::mem::take(&mut *NOTICES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Hold for the whole of a load-change-save sequence on `path`. One lock per file; the locks live
/// for the life of the app (there are only a few saved files).
pub fn lock(path: &Path) -> MutexGuard<'static, ()> {
    static LOCKS: Mutex<Option<HashMap<PathBuf, &'static Mutex<()>>>> = Mutex::new(None);
    let m = *LOCKS.lock().unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry(path.to_path_buf())
        .or_insert_with(|| Box::leak(Box::new(Mutex::new(()))));
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A crash between the two renames leaves no file but a whole backup: that is not a first
    /// run, and the backup is loaded without a warning.
    #[test]
    fn a_crash_between_the_renames_loads_the_backup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("list.json");
        write_atomic(&path, b"[1]", true).unwrap();
        write_atomic(&path, b"[1,2]", true).unwrap();
        std::fs::rename(&path, backup_path(&path)).unwrap(); // the first rename, then the crash
        let _ = take_notices();
        assert_eq!(load_json::<Vec<u32>>(&path, "The list"), vec![1, 2]);
        assert!(take_notices().is_empty());
    }

    #[test]
    fn a_damaged_file_with_no_backup_loads_empty_keeps_the_file_and_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("list.json");
        std::fs::write(&path, "").unwrap(); // what an interrupted in-place write used to leave
        let _ = take_notices();
        assert!(load_json::<Vec<u32>>(&path, "The list").is_empty());
        let notes = take_notices();
        assert!(notes.len() == 1 && notes[0].contains("no good backup"), "{notes:?}");
        assert!(std::fs::read_dir(dir.path()).unwrap().flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with("list.json.damaged-")));
    }

    #[test]
    fn no_temporary_file_is_left_behind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("list.json");
        write_atomic(&path, b"[1]", true).unwrap();
        interrupt_next_save();
        assert!(write_atomic(&path, b"[1,2,3]", true).is_err());
        let names: Vec<String> = std::fs::read_dir(dir.path()).unwrap().flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["list.json"]);
    }
}
