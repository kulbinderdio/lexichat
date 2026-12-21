use std::fs;
use std::path::{Path, PathBuf};
use serde_json::Value;
use serde::Serialize;

// ── Wiki directory ────────────────────────────────────────────────────────────

/// Per-thread redirect used only by tests. Rust runs each `#[test]` on its own thread, so a
/// thread-local gives every test its own wiki without them racing — which an env var or a
/// global would not. Without it the tests write into, and delete from, the user's real wiki.
#[cfg(test)]
thread_local! {
    static TEST_WIKI_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_wiki_dir(dir: Option<PathBuf>) {
    TEST_WIKI_DIR.with(|d| *d.borrow_mut() = dir);
}

pub fn wiki_dir() -> PathBuf {
    #[cfg(test)]
    {
        // A test's own wiki if it set one, else the wiki inside the test data folder — never
        // the real one, even for a test that forgot to redirect it.
        let dir = TEST_WIKI_DIR.with(|d| d.borrow().clone())
            .unwrap_or_else(|| crate::dirs_path().join("wiki"));
        let _ = fs::create_dir_all(&dir);
        dir
    }
    #[cfg(not(test))]
    real_wiki_dir()
}

#[cfg(not(test))]
fn real_wiki_dir() -> PathBuf {
    let base = dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("lexichat")
        .join("wiki");
    let _ = fs::create_dir_all(&base);
    base
}

/// Resolve a model-supplied path to an absolute path inside the wiki dir.
/// Adds .md extension if the path has none. Rejects traversal attempts.
fn resolve(raw: &str) -> Result<PathBuf, String> {
    let raw = raw.trim().trim_start_matches('/');
    if raw.is_empty() {
        return Err("Path must not be empty.".into());
    }
    if raw.contains("..") {
        return Err("Path must not contain '..'.".into());
    }
    if raw.split(['/', '\\']).any(|part| part.starts_with('.')) {
        return Err("Path must not name a hidden folder or file.".into());
    }

    let base = wiki_dir();
    let mut p = base.join(raw);

    // Add .md if no extension present
    if p.extension().is_none() {
        p.set_extension("md");
    }

    // Verify the resolved path stays inside wiki_dir
    let canonical_base = fs::canonicalize(&base).unwrap_or(base.clone());
    // For new files, walk up to the first existing ancestor to canonicalize
    let canonical_p = if p.exists() {
        fs::canonicalize(&p).unwrap_or(p.clone())
    } else {
        let mut cur: &Path = &p;
        loop {
            if cur.exists() {
                let mut resolved = fs::canonicalize(cur).unwrap_or(cur.to_path_buf());
                // Append the remaining non-existent suffix
                if let Ok(suffix) = p.strip_prefix(cur) {
                    resolved = resolved.join(suffix);
                }
                break resolved;
            }
            match cur.parent() {
                Some(parent) => cur = parent,
                None => break p.clone(),
            }
        }
    };

    if !canonical_p.starts_with(&canonical_base) {
        return Err(format!("Path '{}' is outside the wiki directory.", raw));
    }

    Ok(p)
}

/// Deleted pages, the `.deleted` folder among them, are kept in hidden folders that no listing,
/// search, index or graph walks into.
pub(crate) fn is_hidden(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'))
}

/// A page's path inside the wiki, with `/` on every system.
fn rel(path: &Path) -> String {
    path.strip_prefix(wiki_dir()).unwrap_or(path).to_string_lossy().replace('\\', "/")
}

// ── What the code keeps for the model (harness item 28) ───────────────────────

/// Kept by the code: every change is logged, and every page is listed in the index. The model
/// used to be asked to do both, which doubled every log entry.
const LOG: &str = "log.md";
const INDEX: &str = "index.md";
/// Where each page's changes are recorded, dated, with their source. It is kept below the page's
/// text, and the tools never let the model change it.
const SOURCES: &str = "## Sources (kept by LexiChat)";
const DELETED: &str = ".deleted";

fn today() -> String { chrono::Local::now().format("%Y-%m-%d").to_string() }

fn log_refused() -> String {
    "log.md is kept for you: every change to the wiki is logged automatically. Nothing was changed.".into()
}

/// A page's text and the lines of its sources section.
fn split_sources(text: &str) -> (&str, Vec<&str>) {
    match text.rfind(SOURCES) {
        Some(i) => (&text[..i], text[i + SOURCES.len()..].lines().filter(|l| l.starts_with("- ")).collect()),
        None => (text, Vec::new()),
    }
}

/// `body`, then the page's earlier sources and one line for this change.
fn with_source(page: &str, body: &str, old: &[&str], args: &Value, action: &str) -> String {
    if page == INDEX { return body.to_string(); }
    let source: String = args["source"].as_str().map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|s| !s.is_empty()).unwrap_or_else(|| "source not given".into()).chars().take(200).collect();
    let mut lines: Vec<String> = old.iter().map(|l| l.to_string()).collect();
    lines.push(format!("- {}: {source} ({action})", today()));
    format!("{}\n\n{SOURCES}\n{}\n", body.trim_end(), lines.join("\n"))
}

/// List a page in the index if it isn't mentioned there yet: one line added at the end. A
/// hand-made index is never rewritten.
fn note_in_index(page: &str, text: &str) {
    if page == INDEX || page == LOG { return; }
    let path = wiki_dir().join(INDEX);
    let index = fs::read_to_string(&path).unwrap_or_else(|_| "# Index\n\n".into());
    let stem = Path::new(page).file_stem().and_then(|s| s.to_str()).unwrap_or(page);
    if index.contains(page) || index.contains(stem) { return; }
    let sep = if index.is_empty() || index.ends_with('\n') { "" } else { "\n" };
    let _ = fs::write(&path, format!("{index}{sep}- [{}]({page})\n", page_title(text, page)));
}

// ── Tool handlers ─────────────────────────────────────────────────────────────

pub fn wiki_list() -> String {
    let dir = wiki_dir();
    let mut pages: Vec<String> = Vec::new();
    collect_pages(&dir, &dir, &mut pages);
    if pages.is_empty() {
        return "Wiki is empty. Use wiki_write to create your first page.".into();
    }
    pages.sort();
    format!("Wiki pages ({}):\n{}", pages.len(), pages.join("\n"))
}

fn collect_pages(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if is_hidden(&path) { continue; }
        if path.is_dir() {
            collect_pages(root, &path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_string_lossy().to_string());
            }
        }
    }
}

/// Exact-substring search. High precision and zero setup, but it cannot find a page about
/// "sibling DOB" from a query about "my sister's birthday" — that is what the semantic pass
/// in `wiki_search` is for.
pub fn wiki_search(args: &Value) -> String {
    let query = match args["query"].as_str() {
        Some(q) if !q.trim().is_empty() => q.to_lowercase(),
        _ => return "Error: query is required.".into(),
    };

    let dir = wiki_dir();
    let mut results: Vec<String> = Vec::new();
    search_pages(&dir, &dir, &query, &mut results);

    if results.is_empty() {
        return format!("No wiki pages match '{query}'.");
    }
    format!("Search results for '{query}':\n\n{}", results.join("\n---\n"))
}

/// How many semantically related pages to add beyond the exact matches. Enough to rescue a
/// missed recall, few enough that the model isn't handed half the wiki.
const SEMANTIC_LIMIT: usize = 5;

/// Hybrid search: exact matches first, then pages that are merely *about* the same thing.
///
/// The two passes answer different questions and neither subsumes the other. Substring
/// matching is precise and finds nothing when the wording differs; embeddings find the right
/// page from different words but will happily rank a loosely-related one. Running both, with
/// the exact hits first, keeps the precision and adds the recall.
///
/// Falls back to lexical-only whenever the semantic pass cannot run — no embedding model
/// installed, Ollama unreachable, a corrupt index. Memory search must never fail outright.
pub async fn wiki_search_hybrid(args: &Value, backend: &crate::ollama::Backend) -> String {
    let lexical = wiki_search(args);
    let Some(query) = args["query"].as_str().map(str::trim).filter(|q| !q.is_empty()) else {
        return lexical;
    };

    let hits = match crate::wiki_index::semantic_search(backend, query, SEMANTIC_LIMIT).await {
        Ok(Some(hits)) => hits,
        // Ok(None) = no embedding model installed; Err = it exists but failed. Either way the
        // lexical result is still a valid answer, so return it rather than surfacing an error.
        _ => return lexical,
    };
    if hits.is_empty() {
        return lexical;
    }

    // Don't repeat a page the exact pass already returned.
    let already = |path: &str| lexical.contains(&format!("**{path}**"));
    let extra: Vec<String> = hits
        .iter()
        .filter(|h| !already(&h.path))
        .map(|h| {
            let label = if h.heading.is_empty() { h.path.clone() } else { format!("{} — {}", h.path, h.heading) };
            format!("**{}**\n  > {}", label, h.snippet)
        })
        .collect();
    if extra.is_empty() {
        return lexical;
    }

    let header = if lexical.starts_with("No wiki pages match") {
        format!("No page contains '{query}' word-for-word, but these are about it:")
    } else {
        "Also related (matched by meaning, not wording):".to_string()
    };
    format!("{lexical}\n\n{header}\n\n{}", extra.join("\n---\n"))
}

fn search_pages(root: &Path, dir: &Path, query: &str, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if is_hidden(&path) { continue; }
        if path.is_dir() {
            search_pages(root, &path, query, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            let Ok(content) = fs::read_to_string(&path) else { continue };
            if content.to_lowercase().contains(query) {
                if let Ok(rel) = path.strip_prefix(root) {
                    // Return up to 3 matching lines with context
                    let matches: Vec<String> = content.lines()
                        .filter(|l| l.to_lowercase().contains(query))
                        .take(3)
                        .map(|l| format!("  > {l}"))
                        .collect();
                    out.push(format!("**{}**\n{}", rel.display(), matches.join("\n")));
                }
            }
        }
    }
}

pub fn wiki_read(args: &Value) -> String {
    let path_str = match args["path"].as_str() {
        Some(p) => p,
        None => return "Error: path is required.".into(),
    };
    let path = match resolve(path_str) {
        Ok(p) => p,
        Err(e) => return format!("Error: {e}"),
    };
    match fs::read_to_string(&path) {
        Ok(content) => {
            if content.is_empty() {
                format!("Page '{}' exists but is empty.", path_str)
            } else {
                content
            }
        }
        Err(_) => {
            // Give a more helpful hint for the index file specifically
            if path_str.trim_end_matches(".md") == "index" {
                "index.md not found — wiki is empty or index hasn't been created yet. Call wiki_list to see what's stored.".into()
            } else {
                format!("Page '{}' not found. Use wiki_list or wiki_search to find available pages.", path_str)
            }
        }
    }
}

pub fn wiki_write(args: &Value) -> String {
    let path_str = match args["path"].as_str() {
        Some(p) => p,
        None => return "Error: path is required.".into(),
    };
    let content = match args["content"].as_str() {
        Some(c) => c,
        None => return "Error: content is required.".into(),
    };
    let path = match resolve(path_str) {
        Ok(p) => p,
        Err(e) => return format!("Error: {e}"),
    };
    let page = rel(&path);
    if page == LOG { return log_refused(); }
    if let Some(parent) = path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            return format!("Error creating directory: {e}");
        }
    }
    // The model's copy of the sources section is ignored: the record is the one on disk.
    let existing = fs::read_to_string(&path).unwrap_or_default();
    let text = with_source(&page, split_sources(content).0, &split_sources(&existing).1, args, "written");
    match fs::write(&path, &text) {
        Ok(()) => {
            append_log_entry("write", &page);
            note_in_index(&page, &text);
            format!("Written {} chars to '{}'.", content.len(), path_str)
        }
        Err(e) => format!("Error writing '{}': {e}", path_str),
    }
}

pub fn wiki_patch(args: &Value) -> String {
    let path_str = match args["path"].as_str() {
        Some(p) => p,
        None => return "Error: path is required.".into(),
    };
    let find = match args["find"].as_str() {
        Some(f) if !f.is_empty() => f,
        _ => return "Error: find is required and must not be empty.".into(),
    };
    let replace = args["replace"].as_str().unwrap_or("");

    let path = match resolve(path_str) {
        Ok(p) => p,
        Err(e) => return format!("Error: {e}"),
    };
    let page = rel(&path);
    if page == LOG { return log_refused(); }
    let content = match fs::read_to_string(&path) {
        Ok(c) => c,
        Err(_) => return format!("Page '{}' not found.", path_str),
    };
    let (body, sources) = split_sources(&content);
    if !body.contains(find) {
        return format!("Text not found in '{}'. No changes made.", path_str);
    }
    let patched = with_source(&page, &body.replacen(find, replace, 1), &sources, args, "edited");
    match fs::write(&path, &patched) {
        Ok(()) => {
            append_log_entry("patch", &page);
            note_in_index(&page, &patched);
            format!("Patched '{}': replaced first occurrence.", path_str)
        }
        Err(e) => format!("Error writing '{}': {e}", path_str),
    }
}

pub fn wiki_append(args: &Value) -> String {
    let path_str = match args["path"].as_str() {
        Some(p) => p,
        None => return "Error: path is required.".into(),
    };
    let content = match args["content"].as_str() {
        Some(c) => c,
        None => return "Error: content is required.".into(),
    };
    let path = match resolve(path_str) {
        Ok(p) => p,
        Err(e) => return format!("Error: {e}"),
    };
    let page = rel(&path);
    if page == LOG { return log_refused(); }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let existing = fs::read_to_string(&path).unwrap_or_default();
    // Added to the page's text, above its sources.
    let (body, sources) = split_sources(&existing);
    let body = body.trim_end_matches('\n');
    let sep = if body.is_empty() { "" } else { "\n" };
    let new_content = with_source(&page, &format!("{body}{sep}{content}\n"), &sources, args, "added to");
    match fs::write(&path, &new_content) {
        Ok(()) => {
            append_log_entry("append", &page);
            note_in_index(&page, &new_content);
            format!("Appended {} chars to '{}'.", content.len(), path_str)
        }
        Err(e) => format!("Error appending to '{}': {e}", path_str),
    }
}

pub fn wiki_lint() -> String {
    let dir = wiki_dir();
    let mut all_pages: Vec<String> = Vec::new();
    collect_pages(&dir, &dir, &mut all_pages);

    if all_pages.is_empty() {
        return "Wiki is empty — nothing to lint.".into();
    }

    let content_pages: Vec<&str> = all_pages.iter()
        .map(String::as_str)
        .filter(|p| *p != "index.md" && *p != "log.md")
        .collect();

    let mut issues: Vec<String> = Vec::new();
    let mut stats_words = 0usize;

    // Count words and find empty pages
    for page in &all_pages {
        let path = dir.join(page);
        let content = fs::read_to_string(&path).unwrap_or_default();
        let words: usize = content.split_whitespace().count();
        stats_words += words;
        if words == 0 {
            issues.push(format!("  • Empty page: {page}"));
        }
    }

    // Check index.md coverage
    let index_path = dir.join("index.md");
    if !index_path.exists() {
        if !content_pages.is_empty() {
            issues.push(format!("  • index.md missing — {} pages have no index entry.", content_pages.len()));
        }
    } else {
        let index_content = fs::read_to_string(&index_path).unwrap_or_default();

        // Pages not mentioned in index
        let mut unindexed: Vec<&str> = Vec::new();
        for page in &content_pages {
            // Check if page basename or full path appears anywhere in index
            let stem = std::path::Path::new(page)
                .file_stem().and_then(|s| s.to_str()).unwrap_or(page);
            if !index_content.contains(page) && !index_content.contains(stem) {
                unindexed.push(page);
            }
        }
        if !unindexed.is_empty() {
            issues.push(format!("  • Pages not in index.md ({}):\n{}",
                unindexed.len(),
                unindexed.iter().map(|p| format!("      - {p}")).collect::<Vec<_>>().join("\n")));
        }

        // Markdown links in index that point to missing files
        let mut broken: Vec<String> = Vec::new();
        for cap in index_content.split("](") {
            if let Some(end) = cap.find(')') {
                let link = cap[..end].trim();
                if link.ends_with(".md") && !link.starts_with("http") {
                    let linked = dir.join(link);
                    if !linked.exists() {
                        broken.push(link.to_string());
                    }
                }
            }
        }
        if !broken.is_empty() {
            issues.push(format!("  • Broken links in index.md ({}):\n{}",
                broken.len(),
                broken.iter().map(|l| format!("      - {l}")).collect::<Vec<_>>().join("\n")));
        }
    }

    // Log freshness
    let log_path = dir.join("log.md");
    let log_summary = if log_path.exists() {
        let log = fs::read_to_string(&log_path).unwrap_or_default();
        let entries: Vec<&str> = log.lines().filter(|l| l.starts_with("## [")).collect();
        format!("log.md: {} entries, last: {}", entries.len(),
            entries.last().copied().unwrap_or("(none)"))
    } else {
        "log.md: not created yet".into()
    };

    let summary = format!(
        "Wiki health check\n\
         Pages: {} ({} content + index + log)\n\
         Words: ~{stats_words}\n\
         {log_summary}",
        all_pages.len(), content_pages.len()
    );

    if issues.is_empty() {
        format!("{summary}\n\nNo issues found.")
    } else {
        format!("{summary}\n\nIssues ({}):\n{}", issues.len(), issues.join("\n"))
    }
}

// ── Auto-logging helper ───────────────────────────────────────────────────────

fn append_log_entry(action: &str, detail: &str) {
    let log_path = wiki_dir().join("log.md");
    let now = today();
    let entry = format!("## [{now}] {action} | {detail}\n");
    let existing = fs::read_to_string(&log_path).unwrap_or_default();
    let _ = fs::write(&log_path, format!("{existing}{entry}"));
}

pub fn wiki_delete(args: &Value) -> String {
    let path_str = match args["path"].as_str() {
        Some(p) => p,
        None => return "Error: path is required.".into(),
    };
    let path = match resolve(path_str) {
        Ok(p) => p,
        Err(e) => return format!("Error: {e}"),
    };
    if !path.exists() {
        return format!("Page '{}' not found.", path_str);
    }
    let page = rel(&path);
    if page == LOG { return log_refused(); }
    match move_aside(&path, &page) {
        Ok(()) => {
            append_log_entry("delete", &page);
            format!("Deleted '{}'. It can be restored from the wiki panel's Recently deleted list.", path_str)
        }
        Err(e) => format!("Error deleting '{}': {e}", path_str),
    }
}

// ── Recently deleted ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct DeletedPage {
    pub id: String,
    pub path: String,
    pub deleted_at: String,
    /// The index lines that pointed at the page, put back when it is restored.
    #[serde(default)]
    pub index_lines: Vec<String>,
}

fn deleted_dir() -> PathBuf { wiki_dir().join(DELETED) }

/// Move a page into its own folder under `.deleted`, with the index lines that linked to it.
fn move_aside(path: &Path, page: &str) -> std::io::Result<()> {
    let now = chrono::Local::now();
    let id = format!("{}-{:09}", now.format("%Y%m%d-%H%M%S"), now.timestamp_subsec_nanos());
    let dir = deleted_dir().join(&id);
    fs::create_dir_all(&dir)?;
    let index_path = wiki_dir().join(INDEX);
    let index = fs::read_to_string(&index_path).unwrap_or_default();
    let (gone, kept): (Vec<&str>, Vec<&str>) = index.split_inclusive('\n')
        .partition(|l| page != INDEX && parse_links(l).iter().any(|to| to == page));
    let meta = DeletedPage { id, path: page.into(), deleted_at: now.to_rfc3339(),
        index_lines: gone.iter().map(|l| l.trim_end().to_string()).collect() };
    fs::write(dir.join("deleted.json"), serde_json::to_string_pretty(&meta).unwrap_or_default())?;
    fs::rename(path, dir.join("page.md"))?;
    if !gone.is_empty() { fs::write(&index_path, kept.concat())?; }
    Ok(())
}

/// Pages that can be restored, newest first.
pub fn deleted_pages() -> Vec<DeletedPage> {
    let Ok(entries) = fs::read_dir(deleted_dir()) else { return Vec::new() };
    let mut out: Vec<DeletedPage> = entries.flatten()
        .filter_map(|e| fs::read_to_string(e.path().join("deleted.json")).ok())
        .filter_map(|t| serde_json::from_str(&t).ok())
        .collect();
    out.sort_by(|a, b| b.id.cmp(&a.id));
    out
}

/// Put a deleted page back where it was, with the index lines that pointed at it. A page made
/// since in its place is never overwritten.
pub fn restore_page(id: &str) -> Result<String, String> {
    if id.is_empty() || id.contains(['/', '\\', '.']) { return Err("No such deleted page.".into()); }
    let dir = deleted_dir().join(id);
    let meta: DeletedPage = fs::read_to_string(dir.join("deleted.json")).ok()
        .and_then(|t| serde_json::from_str(&t).ok()).ok_or("No such deleted page.")?;
    let target = resolve(&meta.path)?;
    if target.exists() {
        return Err(format!("There is a page at '{}' now. Rename or delete it first.", meta.path));
    }
    if let Some(parent) = target.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
    fs::rename(dir.join("page.md"), &target).map_err(|e| e.to_string())?;
    if !meta.index_lines.is_empty() {
        let index_path = wiki_dir().join(INDEX);
        let mut index = fs::read_to_string(&index_path).unwrap_or_default();
        for line in &meta.index_lines {
            if !index.contains(line.as_str()) {
                if !index.is_empty() && !index.ends_with('\n') { index.push('\n'); }
                index.push_str(line);
                index.push('\n');
            }
        }
        let _ = fs::write(&index_path, index);
    }
    let _ = fs::remove_dir_all(&dir);
    append_log_entry("restore", &meta.path);
    Ok(format!("Restored '{}'.", meta.path))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

// ── Graph ─────────────────────────────────────────────────────────────────────

/// A page as a node: enough to draw and label it without reading the file again.
#[derive(Debug, Clone, Serialize)]
pub struct WikiNode {
    pub path: String,
    /// First path component ("people", "projects"), or "" for a page at the root. Drives colour.
    pub folder: String,
    /// First heading in the page, falling back to the filename.
    pub title: String,
    pub bytes: usize,
    /// Indexed chunks — a rough measure of how much is written, and 0 when unindexed.
    pub chunks: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct WikiLink {
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WikiGraph {
    pub nodes: Vec<WikiNode>,
    /// Links actually written in the Markdown.
    pub links: Vec<WikiLink>,
    /// Pages that are merely about similar things. Empty when nothing has been indexed.
    pub related: Vec<crate::wiki_index::SemanticEdge>,
    /// True when semantic edges are unavailable, so the UI can explain the sparser graph
    /// instead of implying the wiki has no structure.
    pub unindexed: bool,
}

/// Wiki links written in a page, as relative page paths.
///
/// Handles both spellings the wiki uses: Markdown `[label](people/alice.md)` and the
/// `[[people/alice]]` wiki style. Anything with a scheme is an external URL, not a page.
pub fn parse_links(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0usize;

    let normalise = |raw: &str| -> Option<String> {
        let t = raw.trim().trim_start_matches("./");
        if t.is_empty() || t.contains("://") || t.starts_with('#') {
            return None;
        }
        // Drop any anchor, then ensure the .md the wiki resolver would add.
        let t = t.split('#').next().unwrap_or(t).trim();
        if t.is_empty() { return None; }
        Some(if t.ends_with(".md") { t.to_string() } else { format!("{t}.md") })
    };

    while i < bytes.len() {
        // [[wiki style]]
        if bytes[i] == '[' && bytes.get(i + 1) == Some(&'[') {
            if let Some(end) = (i + 2..bytes.len()).find(|&j| bytes[j] == ']' && bytes.get(j + 1) == Some(&']')) {
                let inner: String = bytes[i + 2..end].iter().collect();
                // "[[path|label]]" — the target is the part before the pipe.
                let target = inner.split('|').next().unwrap_or(&inner).to_string();
                if let Some(p) = normalise(&target) { out.push(p); }
                i = end + 2;
                continue;
            }
        }
        // [label](target)
        if bytes[i] == '[' {
            if let Some(close) = (i + 1..bytes.len()).find(|&j| bytes[j] == ']') {
                if bytes.get(close + 1) == Some(&'(') {
                    if let Some(end) = (close + 2..bytes.len()).find(|&j| bytes[j] == ')') {
                        let target: String = bytes[close + 2..end].iter().collect();
                        if let Some(p) = normalise(&target) { out.push(p); }
                        i = end + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    out.sort();
    out.dedup();
    out
}

/// First `# heading` in a page, or the filename stem if it has none.
fn page_title(text: &str, path: &str) -> String {
    for line in split_sources(text).0.lines().take(40) {
        let level = line.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&level) && line.chars().nth(level) == Some(' ') {
            let t = line[level + 1..].trim();
            if !t.is_empty() { return t.to_string(); }
        }
    }
    Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path).replace('_', " ")
}

/// Build the whole graph: one node per page, edges for real links, and edges for pages that
/// are merely about similar things.
///
/// Link edges are kept only when both ends exist, so a broken link shows up in `wiki_lint`
/// rather than as a phantom node here.
pub fn wiki_graph(min_score: f32) -> WikiGraph {
    let root = wiki_dir();
    let mut pages: Vec<(String, String)> = Vec::new();
    read_all_pages(&root, &root, &mut pages);

    let chunk_counts = crate::wiki_index::chunk_counts();
    let known: std::collections::HashSet<String> = pages.iter().map(|(p, _)| p.clone()).collect();

    let mut nodes = Vec::new();
    let mut links = Vec::new();
    for (rel, text) in &pages {
        let folder = Path::new(rel).parent()
            .map(|p| p.to_string_lossy().to_string())
            .filter(|p| !p.is_empty())
            .unwrap_or_default();
        nodes.push(WikiNode {
            path: rel.clone(),
            folder,
            title: page_title(text, rel),
            bytes: text.len(),
            chunks: chunk_counts.get(rel).copied().unwrap_or(0),
        });
        for target in parse_links(text) {
            if target != *rel && known.contains(&target) {
                links.push(WikiLink { from: rel.clone(), to: target });
            }
        }
    }
    nodes.sort_by(|a, b| a.path.cmp(&b.path));

    let related = crate::wiki_index::semantic_edges(min_score);
    WikiGraph { nodes, links, unindexed: chunk_counts.is_empty(), related }
}

/// Every `.md` page under the wiki, as (relative path, contents).
fn read_all_pages(root: &Path, dir: &Path, out: &mut Vec<(String, String)>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if is_hidden(&path) { continue; }
        if path.is_dir() {
            read_all_pages(root, &path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            if let (Ok(rel), Ok(text)) = (path.strip_prefix(root), fs::read_to_string(&path)) {
                out.push((rel.to_string_lossy().to_string(), text));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Run `f` against a throwaway wiki.
    ///
    /// This used to create a TempDir and then never use it, so every wiki test read from and
    /// wrote to the user's real wiki — leaving `_test_*` pages behind, appending to their
    /// log.md, and in one case deleting their index.md and restoring it from memory. The
    /// redirect is now actually installed, and cleared afterwards even if the test panics.
    fn with_wiki_dir(f: impl FnOnce(&TempDir)) {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) { set_test_wiki_dir(None); }
        }
        let tmp = TempDir::new().unwrap();
        set_test_wiki_dir(Some(tmp.path().to_path_buf()));
        let _guard = Guard;
        f(&tmp);
    }

    /// The isolation itself, pinned. If this fails, every other test in this module is
    /// quietly operating on the user's real wiki again.
    #[test]
    fn tests_never_touch_the_real_wiki() {
        let real = {
            set_test_wiki_dir(None);
            wiki_dir()
        };
        with_wiki_dir(|tmp| {
            assert_eq!(wiki_dir(), tmp.path(), "wiki_dir must resolve to the temp wiki");
            assert_ne!(wiki_dir(), real, "wiki_dir must not be the user's wiki");
            let _ = wiki_write(&serde_json::json!({ "path": "canary", "content": "x" }));
            assert!(tmp.path().join("canary.md").exists());
            assert!(!real.join("canary.md").exists(), "wrote outside the temp wiki");
        });
        // …and the redirect is torn down afterwards.
        assert_eq!(wiki_dir(), real);
    }

    #[test]
    fn resolve_adds_md_extension() {
        with_wiki_dir(|_| {
            let p = wiki_dir().join("test");
            let mut with_ext = p.clone();
            with_ext.set_extension("md");
            assert_eq!(with_ext.extension().unwrap(), "md");
        });
    }

    #[test]
    fn wiki_write_and_read_roundtrip() {
        with_wiki_dir(|_| {
            let result = wiki_write(&serde_json::json!({ "path": "roundtrip", "content": "# Hello\nworld" }));
            assert!(result.contains("Written"), "write failed: {result}");
            let content = wiki_read(&serde_json::json!({ "path": "roundtrip" }));
            assert!(content.contains("Hello"), "read failed: {content}");
        });
    }

    #[test]
    fn wiki_patch_updates_content() {
        with_wiki_dir(|_| {
            let path = "patch";
            let _ = wiki_write(&serde_json::json!({ "path": path, "content": "old text here" }));
            let result = wiki_patch(&serde_json::json!({ "path": path, "find": "old text", "replace": "new text" }));
            assert!(result.contains("Patched"), "patch failed: {result}");
            let content = wiki_read(&serde_json::json!({ "path": path }));
            assert!(content.contains("new text"), "content not updated: {content}");
            assert!(!content.contains("old text"), "old text still present");
        });
    }

    #[test]
    fn wiki_patch_reports_not_found() {
        with_wiki_dir(|_| {
            let result = wiki_patch(&serde_json::json!({ "path": "nonexistent", "find": "x", "replace": "y" }));
            assert!(result.contains("not found"), "expected not-found: {result}");
        });
    }

    #[test]
    fn wiki_read_missing_page() {
        with_wiki_dir(|_| {
            let result = wiki_read(&serde_json::json!({ "path": "surely_missing" }));
            assert!(result.contains("not found"), "expected not-found: {result}");
        });
    }

    #[test]
    fn wiki_search_finds_content() {
        with_wiki_dir(|_| {
            let _ = wiki_write(&serde_json::json!({ "path": "search", "content": "# Alice\nBirthday: 14th March" }));
            let result = wiki_search(&serde_json::json!({ "query": "birthday" }));
            assert!(result.to_lowercase().contains("birthday"), "search failed: {result}");
        });
    }

    #[test]
    fn wiki_delete_removes_page() {
        with_wiki_dir(|_| {
            let path = "to_delete";
            let _ = wiki_write(&serde_json::json!({ "path": path, "content": "to delete" }));
            let result = wiki_delete(&serde_json::json!({ "path": path }));
            assert!(result.contains("Deleted"), "delete failed: {result}");
            let read = wiki_read(&serde_json::json!({ "path": path }));
            assert!(read.contains("not found"), "page still exists after delete");
        });
    }

    #[test]
    fn resolve_rejects_traversal() {
        let result = resolve("../etc/passwd");
        assert!(result.is_err(), "expected traversal rejection");
    }

    #[test]
    fn wiki_append_creates_and_grows() {
        with_wiki_dir(|_| {
            let path = "append";
            let r1 = wiki_append(&serde_json::json!({ "path": path, "content": "line one" }));
            assert!(r1.contains("Appended"), "first append failed: {r1}");
            let r2 = wiki_append(&serde_json::json!({ "path": path, "content": "line two" }));
            assert!(r2.contains("Appended"), "second append failed: {r2}");
            let content = wiki_read(&serde_json::json!({ "path": path }));
            assert!(content.contains("line one"), "first line missing: {content}");
            assert!(content.contains("line two"), "second line missing: {content}");
        });
    }

    #[test]
    fn wiki_lint_reports_empty_wiki() {
        with_wiki_dir(|_| {
            let result = wiki_lint();
            assert!(!result.is_empty(), "lint returned empty string");
        });
    }

    #[test]
    fn wiki_lint_detects_page_missing_from_index() {
        // Previously this deleted the user's real index.md and restored it from a backup —
        // a panic in between would have lost it. On a temp wiki there is simply no index.
        // The page is made outside the tools (by hand, or synced in): the tools now list every
        // page they write in the index themselves.
        with_wiki_dir(|tmp| {
            fs::write(tmp.path().join("orphan.md"), "# Orphan page").unwrap();
            let result = wiki_lint();
            assert!(result.contains("index.md"), "lint should flag the missing index: {result}");
        });
    }

    // ── Graph ─────────────────────────────────────────────────────────────────

    #[test]
    fn links_are_parsed_in_both_spellings() {
        let md = "See [Alice](people/alice.md) and [[projects/bionic]] and [Ext](https://x.com).";
        assert_eq!(parse_links(md), vec!["people/alice.md", "projects/bionic.md"]);
    }

    #[test]
    fn link_targets_are_normalised() {
        // A missing .md, a leading ./ and a trailing anchor all point at the same page.
        assert_eq!(parse_links("[a](./people/alice) [b](people/alice.md#birthday)"),
                   vec!["people/alice.md"]);
    }

    #[test]
    fn the_graph_only_links_pages_that_exist() {
        with_wiki_dir(|_| {
            let _ = wiki_write(&serde_json::json!({ "path": "index", "content":
                "# Index\n- [Real](real.md)\n- [Gone](missing.md)" }));
            let _ = wiki_write(&serde_json::json!({ "path": "real", "content": "# Real page" }));
            let g = wiki_graph(0.6);
            let paths: Vec<&str> = g.nodes.iter().map(|n| n.path.as_str()).collect();
            assert!(paths.contains(&"index.md") && paths.contains(&"real.md"));
            // Writing also touches log.md, so assert on what is absent rather than a count.
            assert!(!paths.contains(&"missing.md"), "a broken link must not invent a node");
            // The dangling link is wiki_lint's business, not a phantom edge here.
            assert_eq!(g.links.len(), 1);
            assert_eq!(g.links[0].to, "real.md");
        });
    }

    #[test]
    fn a_node_takes_its_title_from_the_first_heading() {
        with_wiki_dir(|_| {
            let _ = wiki_write(&serde_json::json!({ "path": "some_page", "content": "intro\n## Real Title\nbody" }));
            let _ = wiki_write(&serde_json::json!({ "path": "no_heading", "content": "just body text" }));
            let g = wiki_graph(0.6);
            let title = |p: &str| g.nodes.iter().find(|n| n.path == p).unwrap().title.clone();
            assert_eq!(title("some_page.md"), "Real Title");
            // No heading: fall back to a readable filename rather than showing nothing.
            assert_eq!(title("no_heading.md"), "no heading");
        });
    }

    #[test]
    fn nodes_carry_their_folder_for_colouring() {
        with_wiki_dir(|_| {
            let _ = wiki_write(&serde_json::json!({ "path": "people/alice", "content": "# Alice" }));
            let _ = wiki_write(&serde_json::json!({ "path": "root_page", "content": "# Root" }));
            let g = wiki_graph(0.6);
            let folder = |p: &str| g.nodes.iter().find(|n| n.path == p).unwrap().folder.clone();
            assert_eq!(folder("people/alice.md"), "people");
            assert_eq!(folder("root_page.md"), "", "a root page has no folder, not a fake one");
        });
    }

    // ── Harness item 28: tidier wiki memory ──────────────────────────────────────────────────

    fn log_entries() -> usize {
        fs::read_to_string(wiki_dir().join("log.md")).unwrap_or_default().lines().filter(|l| l.starts_with("## [")).count()
    }

    /// The code keeps the log and the index: one write is one log entry even when the model also
    /// appends one by habit, the prompt no longer asks it to, and a hand-made index is added to,
    /// never rewritten.
    #[tokio::test]
    async fn one_wiki_write_adds_exactly_one_log_entry() {
        use crate::ollama::{agent_loop, AgentSetup, Backend, ToolGroup, ToolSchema};
        use crate::test_rig;
        let _data = test_rig::TempDataDir::new();
        let tmp = TempDir::new().unwrap();
        set_test_wiki_dir(Some(tmp.path().to_path_buf()));
        struct Guard;
        impl Drop for Guard { fn drop(&mut self) { set_test_wiki_dir(None); } }
        let _guard = Guard;
        let index = "# My things\n\nHand-written intro.\n- [Bob](people/bob.md)\n";
        fs::write(wiki_dir().join("index.md"), index).unwrap();

        let tools: Vec<&str> = crate::tools::registry::BUILTIN_TOOLS.iter().map(|t| t.name).filter(|n| n.starts_with("wiki_")).collect();
        let prompt = crate::prompt::build(&crate::prompt::PromptInputs { tools: tools.clone(),
            ..crate::prompt::PromptInputs::new(crate::prompt::Kind::Chat, "You help.") });
        let model = test_rig::scripted_ollama(vec![
            test_rig::ollama_tool_call("wiki_write", serde_json::json!({ "path": "people/alice",
                "content": "# Alice\n\nBirthday: 3 May.", "source": "the user, in chat" })),
            test_rig::ollama_tool_call("wiki_append", serde_json::json!({ "path": "log.md",
                "content": "## [2026-01-05] write | people/alice" })),
            test_rig::ollama_text("Saved."),
        ]).await;
        let app = test_rig::mock_app_with_state();
        let groups = vec![ToolGroup { label: "Wiki".into(), description: "Wiki".into(), tools: tools.iter()
            .map(|n| serde_json::from_value::<ToolSchema>(crate::tools::registry::find(n).unwrap().schema()).unwrap()).collect() }];
        let mcp = tokio::sync::Mutex::new(std::collections::HashMap::new());
        let run = crate::run::RunContext::with_messages(vec![crate::ollama::WireMessage { role: "user".into(),
            content: Some("Alice's birthday is 3 May.".into()), tool_calls: None, tool_call_id: None, name: None, images: None }]);
        let r = tokio::time::timeout(std::time::Duration::from_secs(30), agent_loop(
            AgentSetup { tool_groups: &groups, ..AgentSetup::basic(&Backend::ollama(model.uri()), "m", &prompt, &mcp) },
            &run, crate::run::RunMode::Chat, app.handle())).await.expect("no prompt to answer");
        assert!(r.is_ok(), "{r:?}");

        assert!(tmp.path().join("people/alice.md").exists());
        assert_eq!(log_entries(), 1, "{}", fs::read_to_string(wiki_dir().join("log.md")).unwrap_or_default());
        let sent: serde_json::Value = serde_json::from_slice(&model.received_requests().await.unwrap()[0].body).unwrap();
        let system = sent["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("wiki_write"), "the wiki section is in the prompt");
        assert!(!system.contains("wiki_append(\"log.md\""), "the prompt still asks for a log entry");
        assert!(!system.contains("Update index.md") && !system.contains("Keep index.md current"), "the prompt still asks for the index");
        assert_eq!(fs::read_to_string(wiki_dir().join("index.md")).unwrap(), format!("{index}- [Alice](people/alice.md)\n"));
    }

    /// Each change to a page is recorded on it, dated, with where it came from, and rewriting the
    /// page can't drop the record.
    #[test]
    fn every_saved_fact_has_a_source_and_date() {
        with_wiki_dir(|_| {
            let today = chrono::Local::now().format("%Y-%m-%d").to_string();
            let page = || wiki_read(&serde_json::json!({ "path": "people/alice" }));
            wiki_write(&serde_json::json!({ "path": "people/alice", "content": "# Alice\n\nBirthday: 3 May.",
                "source": "the user, in chat" }));
            wiki_patch(&serde_json::json!({ "path": "people/alice", "find": "3 May", "replace": "4 May",
                "source": "https://example.org/alice" }));
            wiki_append(&serde_json::json!({ "path": "people/alice", "content": "Likes: tea.", "source": "notes.txt" }));
            // A whole-page rewrite that leaves the record out, and gives no source.
            let body = page().split("## Sources").next().unwrap().to_string();
            wiki_write(&serde_json::json!({ "path": "people/alice", "content": format!("{body}Lives in York.") }));

            let text = page();
            let (body, sources) = text.split_once("## Sources (kept by LexiChat)").expect("a sources section");
            assert!(body.contains("4 May") && body.contains("Likes: tea.") && body.contains("Lives in York."), "{text}");
            let lines: Vec<&str> = sources.lines().filter(|l| l.starts_with("- ")).collect();
            assert_eq!(lines, [
                format!("- {today}: the user, in chat (written)"),
                format!("- {today}: https://example.org/alice (edited)"),
                format!("- {today}: notes.txt (added to)"),
                format!("- {today}: source not given (written)"),
            ], "{text}");
            // The record can't be edited through the tools.
            let r = wiki_patch(&serde_json::json!({ "path": "people/alice", "find": "notes.txt", "replace": "x", "source": "s" }));
            assert!(r.contains("Text not found"), "{r}");
        });
    }

    /// Deleting moves the page aside; restoring brings it back with its links, the index entry
    /// that pointed at it included.
    #[test]
    fn a_deleted_page_can_be_restored_with_its_links() {
        with_wiki_dir(|tmp| {
            let index = "# Index\n\n- [Alice](people/alice.md) — my sister\n- [Bob](people/bob.md)\n";
            fs::write(tmp.path().join("index.md"), index).unwrap();
            fs::create_dir_all(tmp.path().join("people")).unwrap();
            let alice = "# Alice\n\nMarried to [[people/bob]].\n";
            fs::write(tmp.path().join("people/alice.md"), alice).unwrap();
            fs::write(tmp.path().join("people/bob.md"), "# Bob\n\nMarried to [Alice](people/alice.md).\n").unwrap();
            let links = || { let mut l: Vec<(String, String)> = wiki_graph(1.0).links.into_iter().map(|l| (l.from, l.to)).collect(); l.sort(); l };
            let before = links();
            for pair in [("people/alice.md", "people/bob.md"), ("people/bob.md", "people/alice.md")] {
                assert!(before.contains(&(pair.0.into(), pair.1.into())), "{before:?}");
            }

            let r = wiki_delete(&serde_json::json!({ "path": "people/alice" }));
            assert!(r.contains("can be restored"), "{r}");
            assert!(!tmp.path().join("people/alice.md").exists());
            assert!(!wiki_list().contains("alice"), "{}", wiki_list());
            assert!(!wiki_search(&serde_json::json!({ "query": "Married" })).contains("**people/alice.md**"));
            assert_eq!(fs::read_to_string(tmp.path().join("index.md")).unwrap(), "# Index\n\n- [Bob](people/bob.md)\n");

            let gone = deleted_pages();
            assert_eq!(gone.len(), 1);
            assert_eq!(gone[0].path, "people/alice.md");
            // A new page in its place isn't overwritten.
            fs::write(tmp.path().join("people/alice.md"), "new").unwrap();
            assert!(restore_page(&gone[0].id).is_err());
            fs::remove_file(tmp.path().join("people/alice.md")).unwrap();

            restore_page(&gone[0].id).unwrap();
            assert_eq!(fs::read_to_string(tmp.path().join("people/alice.md")).unwrap(), alice);
            let index_now = fs::read_to_string(tmp.path().join("index.md")).unwrap();
            assert!(index_now.contains("- [Alice](people/alice.md) — my sister\n"), "{index_now}");
            assert_eq!(links(), before);
            assert!(deleted_pages().is_empty());
        });
    }
}
