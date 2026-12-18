//! Undo for file changes (harness item 6).
//!
//! Before a file tool overwrites a file (`write_file`, including .docx and .pdf) or moves another
//! file on top of one (`move_file`), the original is copied here — into the app's data folder,
//! never beside the original, because it is the user's data. If the copy fails the change does not
//! happen. Each change gets an id that the chat offers as an Undo button.
//!
//! Layout: `<data>/snapshots/<id>/meta.json` and, when a file was replaced, `<id>/original`.
//! Kept for [`MAX_AGE_DAYS`] or until they total [`MAX_TOTAL_BYTES`], whichever comes first (Dio's
//! choice: 30 days / 500 MB); the oldest go first.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_AGE_DAYS: u64 = 30;
pub const MAX_TOTAL_BYTES: u64 = 500 * 1024 * 1024;

#[derive(Serialize, Deserialize, Debug, Clone)]
struct Meta {
    /// The file that was changed (for a move, the destination).
    path: String,
    /// For a move: where the file came from, so undo can put it back.
    #[serde(default)]
    moved_from: Option<String>,
    /// Whether `original` holds the file's previous contents (false: there was no file there).
    had_original: bool,
    created_secs: u64,
}

pub fn snapshot_root() -> PathBuf {
    crate::dirs_path().join("snapshots")
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn new_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos()).unwrap_or(0);
    format!("{nanos:x}-{}", SEQ.fetch_add(1, Ordering::SeqCst))
}

/// Ids are generated here; anything else (e.g. a crafted `../`) is rejected before it reaches the disk.
fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

/// Record a change to `path` before it happens: copy the current file (if there is one) into a
/// new snapshot. `Ok(id)` means the change may go ahead; `Err` means it must not.
pub fn before_change(path: &str, moved_from: Option<&str>) -> Result<String, String> {
    // Prune first, so the copy about to be made is never the one pruned away.
    prune();
    let id = new_id();
    let dir = snapshot_root().join(&id);
    let fail = |e: std::io::Error| format!(
        "Could not save a copy of '{path}' before changing it ({e}), so nothing was changed.");
    fs::create_dir_all(&dir).map_err(fail)?;
    let had_original = Path::new(path).is_file();
    if had_original {
        if let Err(e) = fs::copy(path, dir.join("original")) {
            let _ = fs::remove_dir_all(&dir);
            return Err(fail(e));
        }
    }
    let meta = Meta { path: path.into(), moved_from: moved_from.map(String::from), had_original, created_secs: now_secs() };
    let json = serde_json::to_vec_pretty(&meta).unwrap_or_default();
    if let Err(e) = fs::write(dir.join("meta.json"), json) {
        let _ = fs::remove_dir_all(&dir);
        return Err(fail(e));
    }
    Ok(id)
}

/// A snapshot that turned out not to be needed (the change itself failed).
pub fn discard(id: &str) {
    if valid_id(id) { let _ = fs::remove_dir_all(snapshot_root().join(id)); }
}

/// Reverse the change recorded as `id`: put a moved file back where it came from, and restore the
/// replaced file's previous contents exactly. The snapshot is used up.
pub fn undo(id: &str) -> Result<String, String> {
    if !valid_id(id) { return Err("That change can no longer be undone.".into()); }
    let dir = snapshot_root().join(id);
    let meta: Meta = fs::read(dir.join("meta.json")).ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .ok_or("That change can no longer be undone (its saved copy has expired or was removed).")?;
    let path = Path::new(&meta.path);
    if let Some(from) = &meta.moved_from {
        if Path::new(from).exists() {
            return Err(format!("Can't undo the move: there is already a file at '{from}'."));
        }
        fs::rename(path, from).map_err(|e| format!("Could not move '{}' back to '{from}': {e}", meta.path))?;
    }
    let msg = if meta.had_original {
        fs::copy(dir.join("original"), path)
            .map_err(|e| format!("Could not restore '{}': {e}", meta.path))?;
        match &meta.moved_from {
            Some(from) => format!("Moved the file back to '{from}' and restored '{}'.", meta.path),
            None => format!("Restored the previous version of '{}'.", meta.path),
        }
    } else {
        format!("Moved the file back to '{}'.", meta.moved_from.as_deref().unwrap_or(&meta.path))
    };
    let _ = fs::remove_dir_all(&dir);
    Ok(msg)
}

/// Drop snapshots older than the age limit, then the oldest until under the size limit.
pub fn prune() {
    prune_with(MAX_AGE_DAYS * 86_400, MAX_TOTAL_BYTES, now_secs());
}

fn prune_with(max_age_secs: u64, max_total: u64, now: u64) {
    let Ok(entries) = fs::read_dir(snapshot_root()) else { return };
    let mut snaps: Vec<(u64, u64, PathBuf)> = entries.flatten().filter_map(|e| {
        let dir = e.path();
        let meta: Meta = serde_json::from_slice(&fs::read(dir.join("meta.json")).ok()?).ok()?;
        let size = fs::metadata(dir.join("original")).map(|m| m.len()).unwrap_or(0);
        Some((meta.created_secs, size, dir))
    }).collect();
    // Oldest first; ids begin with the creation time in nanoseconds, which breaks same-second ties.
    snaps.sort_by(|a, b| (a.0, &a.2).cmp(&(b.0, &b.2)));
    let mut total: u64 = snaps.iter().map(|s| s.1).sum();
    for (created, size, dir) in snaps {
        if now.saturating_sub(created) > max_age_secs || total > max_total {
            let _ = fs::remove_dir_all(&dir);
            total -= size;
        }
    }
}

/// Send a file to the system bin. Never falls back to deleting it: where there is no bin (some
/// network drives and Linux setups) the file is left alone and the reason returned.
pub fn to_bin(path: &str) -> Result<(), String> {
    #[cfg(test)]
    {
        // Tests never touch the user's real bin: "binned" files go to the test data folder.
        let bin = crate::dirs_path().join("test-bin");
        fs::create_dir_all(&bin).map_err(|e| e.to_string())?;
        let name = Path::new(path).file_name().ok_or("no file name")?;
        fs::rename(path, bin.join(name)).map_err(|e| e.to_string())
    }
    #[cfg(not(test))]
    trash::delete(path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruning_drops_old_snapshots_and_then_the_oldest_over_the_size_limit() {
        let _data = crate::test_rig::TempDataDir::new();
        let dir = tempfile::tempdir().unwrap();
        let mut ids = Vec::new();
        for (i, size) in [10usize, 10, 10].iter().enumerate() {
            let f = dir.path().join(format!("f{i}.txt"));
            fs::write(&f, vec![b'x'; *size]).unwrap();
            ids.push(before_change(&f.to_string_lossy(), None).unwrap());
        }
        // Age the first one past the limit.
        let m = snapshot_root().join(&ids[0]).join("meta.json");
        let mut meta: Meta = serde_json::from_slice(&fs::read(&m).unwrap()).unwrap();
        meta.created_secs -= 31 * 86_400;
        fs::write(&m, serde_json::to_vec(&meta).unwrap()).unwrap();

        prune_with(30 * 86_400, 10, now_secs());
        let left: Vec<bool> = ids.iter().map(|id| snapshot_root().join(id).exists()).collect();
        assert_eq!(left, vec![false, false, true], "too old first, then oldest over 10 bytes");
    }

    #[test]
    fn crafted_ids_are_refused() {
        let _data = crate::test_rig::TempDataDir::new();
        assert!(undo("../../etc").is_err());
        assert!(undo("").is_err());
    }
}
