//! The built-in tools, each defined once (harness item 18).
//!
//! Everything that needs to know about a built-in reads it here: the chat and the Settings and
//! Jobs panels (through the `list_builtin_tools` command), scheduled jobs, the dispatcher, the
//! approval policy and the time limits. There used to be ten hand-kept lists, and they drifted: a
//! tool missing from one could not be switched off, and an alias missing from another never ran.
//!
//! Adding a tool is one entry in [`BUILTIN_TOOLS`]. `find_tools` and `use_skill` are not here:
//! the agent loop answers those itself (`ollama::answer_meta_tool`).

use serde::Serialize;
use serde_json::{json, Value};

/// Which switch turns the tool on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Group {
    /// Its own checkbox, globally and in each profile.
    Builtin,
    /// The profile's wiki switch, for all of them at once.
    Wiki,
}

/// What a call can do, for the approval policy (`policy.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Risk {
    /// Changes nothing the user has: reads, or shows something in the chat.
    Read,
    /// Brings text from outside into the chat, where instructions may be planted in it.
    Web,
    /// Creates or adds. Asks only when it would replace an existing file.
    Write,
    /// Always asks first.
    Approve,
}

/// How long a call may take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Timeout {
    /// Runs to the end: local work with nothing to wait for.
    None,
    /// Seconds. For the web tools this is per request.
    Secs(u64),
    /// Set by the user (Settings → Images → Advanced).
    FromSettings,
}

/// Whether a scheduled job can be given the tool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Jobs {
    /// No: it needs someone watching, or could remove what an unattended job should not.
    No,
    Same,
    /// Yes, described differently, because the chat's description would mislead a job.
    Described(&'static str),
}

/// What runs the call.
#[derive(Clone, Copy)]
pub enum Handler {
    /// A file tool, given the folders it may touch.
    File(fn(&Value, &[String]) -> String),
    Plain(fn(&Value) -> String),
    WebSearch,
    FetchWebpage,
    /// Needs the model server for embeddings, so `ollama::dispatch_tool` runs it when it can.
    WikiSearch,
    // These need the run they belong to, or the webview: `ollama::dispatch_tool` runs them.
    RunPython,
    CreateArtifact,
    CreateReport,
    GenerateImage,
}

pub struct BuiltinTool {
    pub name: &'static str,
    /// For the Settings and Jobs panels.
    pub label: &'static str,
    pub icon: &'static str,
    pub group: Group,
    pub risk: Risk,
    pub timeout: Timeout,
    /// Calling it twice leaves things as calling it once did.
    pub safe_to_repeat: bool,
    pub jobs: Jobs,
    /// Offered to a chat with no profile. Read-only tools only (a product decision: the default
    /// must not expose everything). Artifacts and reports count: they render in a sandboxed frame.
    pub without_profile: bool,
    /// Off until the user turns on its global switch; other tools are on unless turned off.
    pub opt_in: bool,
    pub handler: Handler,
    /// What the model reads. Tuned for small local models: change it with care.
    pub description: &'static str,
    pub parameters: fn() -> Value,
}

/// A job has no attachments, no inline charts and no one to save a file for, so `run_python`'s
/// chat description would mislead it.
const RUN_PYTHON_FOR_JOBS: &str = "Execute real Python (CPython) in a secure, offline sandbox to compute, filter, aggregate \
    and reshape data. The standard library plus numpy, pandas, matplotlib, scipy, sympy, \
    openpyxl and beautifulsoup4 are available; there is NO network access, so do not import \
    anything else. Use print() for output — printed text is what comes back to you. An \
    oversized tool result is written to /work/data/<file> and can ONLY be read here, with \
    normal Python (open(), json.load, pandas). Write files you want to keep to /work/out/.";

/// In the order the model is sent them.
pub static BUILTIN_TOOLS: &[BuiltinTool] = &[
    BuiltinTool {
        name: "list_files", label: "List Files", icon: "📁", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::File(super::list_files),
        description: "List files and directories at a path.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory path." }
            },
            "required": []
        }),
    },
    BuiltinTool {
        name: "read_file", label: "Read File", icon: "📄", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::File(super::read_file),
        description: "Read a local file. Supports plain text, PDF, and DOCX (Word) — text is extracted automatically.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Absolute file path." },
                "offset": { "type": "integer", "description": "Start line (optional)." },
                "limit": { "type": "integer", "description": "Max lines (optional)." }
            },
            "required": ["path"]
        }),
    },
    BuiltinTool {
        name: "get_file_info", label: "Get File Info", icon: "ℹ️", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::File(super::get_file_info),
        description: "Get metadata for a file or directory: size, type, modification date.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Absolute path to the file or directory." }
            },
            "required": ["path"]
        }),
    },
    BuiltinTool {
        name: "search_files", label: "Search Files", icon: "🔎", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::File(super::search_files),
        description: "Find files by name pattern (glob).",
        parameters: || json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern e.g. '*.pdf'" },
                "directory": { "type": "string", "description": "Directory to search in." }
            },
            "required": ["pattern"]
        }),
    },
    BuiltinTool {
        name: "search_in_files", label: "Search In Files", icon: "🔍", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::File(super::search_in_files),
        description: "Search for text inside files.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Text to search for." },
                "directory": { "type": "string", "description": "Directory to search in." },
                "file_pattern": { "type": "string", "description": "Glob filter e.g. '*.py'" }
            },
            "required": ["query"]
        }),
    },
    BuiltinTool {
        name: "list_directory_tree", label: "Directory Tree", icon: "🌳", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::File(super::list_directory_tree),
        description: "Show a recursive directory tree.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Root directory path." },
                "max_depth": { "type": "integer", "description": "Depth limit (default 3)." }
            },
            "required": ["path"]
        }),
    },
    BuiltinTool {
        name: "write_file", label: "Write File", icon: "✏️", group: Group::Builtin,
        risk: Risk::Write, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::File(super::write_file),
        description: "Create or overwrite a file. Supports plain text (.txt, .md, etc.), PDF (.pdf), and Word (.docx). The extension determines the output format.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Absolute file path. Use .pdf for PDF, .docx for Word, .txt or .md for plain text." },
                "content": { "type": "string", "description": "Text content to write." }
            },
            "required": ["path", "content"]
        }),
    },
    BuiltinTool {
        name: "create_directory", label: "Create Directory", icon: "📂", group: Group::Builtin,
        risk: Risk::Write, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::File(super::create_directory),
        description: "Create a directory.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory path to create." }
            },
            "required": ["path"]
        }),
    },
    BuiltinTool {
        name: "move_file", label: "Move / Rename File", icon: "↕️", group: Group::Builtin,
        risk: Risk::Approve, timeout: Timeout::None, safe_to_repeat: false,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::File(super::move_file),
        description: "Move or rename a file.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "source": { "type": "string", "description": "Source path." },
                "destination": { "type": "string", "description": "Destination path." }
            },
            "required": ["source", "destination"]
        }),
    },
    BuiltinTool {
        name: "delete_file", label: "Delete File", icon: "🗑️", group: Group::Builtin,
        risk: Risk::Approve, timeout: Timeout::None, safe_to_repeat: false,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::File(super::delete_file),
        description: "Delete a file.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path to delete." }
            },
            "required": ["path"]
        }),
    },
    BuiltinTool {
        name: "find_old_files", label: "Find Old Files", icon: "🗂️", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::File(super::find_old_files),
        description: "Find files not modified in N days.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "directory": { "type": "string", "description": "Directory to search." },
                "older_than_days": { "type": "integer", "description": "Days threshold." },
                "pattern": { "type": "string", "description": "Optional glob filter." }
            },
            "required": ["directory", "older_than_days"]
        }),
    },
    BuiltinTool {
        name: "web_search", label: "Web Search", icon: "🌐", group: Group::Builtin,
        risk: Risk::Web, timeout: Timeout::Secs(20), safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::WebSearch,
        description: "Search the web for current information.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Search query." }
            },
            "required": ["query"]
        }),
    },
    BuiltinTool {
        name: "compose_email", label: "Compose Email", icon: "✉️", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::Plain(super::compose_email),
        description: "Build a base64url-encoded RFC 2822 email ready for the Gmail API. Returns ONLY the raw base64url string — use the entire return value as the 'raw' field in gmail_sendmessage, with no modification.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "to": { "type": "string", "description": "Recipient email address(es), comma-separated." },
                "from": { "type": "string", "description": "Sender email address (optional)." },
                "subject": { "type": "string", "description": "Email subject line." },
                "body": { "type": "string", "description": "Plain text email body." },
                "reply_to_message_id": { "type": "string", "description": "Message-ID to reply to, for threading (optional)." }
            },
            "required": ["to", "subject", "body"]
        }),
    },
    BuiltinTool {
        name: "fetch_webpage", label: "Fetch Web Page", icon: "🔗", group: Group::Builtin,
        risk: Risk::Web, timeout: Timeout::Secs(20), safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::FetchWebpage,
        description: "Fetch a URL. Web pages come back as readable text; DATA FILES (CSV, TSV, JSON, XML) come back raw — so to download a CSV or an export endpoint, just call this with its URL; you do NOT need browser automation and should not claim you can only summarise. If a page has an Export/Download link, find its URL in the page HTML and fetch that directly. Large results are truncated for display and saved to a file for run_python (the result gives the path). To scrape a structured listing or find a link's exact URL, set raw:true for unstripped HTML and parse it in run_python with BeautifulSoup. A cookie session persists across calls, so you can fetch a page then a link it set up.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "url": { "type": "string", "description": "Full URL of the page or data file to fetch, must start with http:// or https://" },
                "raw": { "type": "boolean", "description": "Return the page's raw, unstripped HTML instead of readability text — for parsing listings/tables or finding links with run_python + BeautifulSoup. Default false." }
            },
            "required": ["url"]
        }),
    },
    BuiltinTool {
        name: "get_current_datetime", label: "Get Date / Time", icon: "🕐", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: true, opt_in: false,
        handler: Handler::Plain(|_| super::get_current_datetime()),
        description: "Get the current local date and time. Returns human-readable, ISO 8601, filename-safe, and Unix timestamp formats. Use whenever you need today's date or a timestamp for a filename.",
        parameters: || json!({
            "type": "object",
            "properties": {},
            "required": []
        }),
    },
    BuiltinTool {
        name: "run_python", label: "Run Python (Code Sandbox)", icon: "🐍", group: Group::Builtin,
        risk: Risk::Approve, timeout: Timeout::Secs(300), safe_to_repeat: false,
        jobs: Jobs::Described(RUN_PYTHON_FOR_JOBS), without_profile: false, opt_in: true,
        handler: Handler::RunPython,
        description: "Execute real Python (CPython) in a secure, offline sandbox: compute, analyse data, and create charts. Available: the standard library plus numpy, pandas, matplotlib, scipy, sympy, openpyxl, beautifulsoup4, geopandas/shapely/pyproj, python-pptx, python-docx, Pillow. These are the ONLY third-party packages and there is NO network, so importing anything else (requests, plotly, scikit-learn…) fails. print() for text output. FILES: /work/uploads/ holds the user's attachments — PDFs and Word docs are ALREADY extracted to text, so just open() them; images are real files, editable with Pillow. Save anything the user should keep to /work/out/ — the tool result reports the real disk path it was copied to, so quote THAT to the user, never /work/out (they cannot open it). Bulk data for a create_artifact page goes to /work/artifacts/<name>.json and is referenced in the HTML as {{data:<name>.json}} — never retype values into the HTML. /work/artifacts persists across messages; the rest of /work persists across calls within a turn and resets on the next message. CHARTS: build a matplotlib figure and it renders inline automatically — do not savefig unless the user wants a file, and never hand-draw ASCII or SVG. For a plain read of a document with no computation, prefer read_file. Do not read or write outside /work.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "code": { "type": "string", "description": "The Python source code to execute." }
            },
            "required": ["code"]
        }),
    },
    BuiltinTool {
        name: "create_artifact", label: "Rich HTML Page", icon: "🖼️", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: false,
        jobs: Jobs::No, without_profile: true, opt_in: false,
        handler: Handler::CreateArtifact,
        description: "Render a self-contained HTML page inline in the chat, with a Save button. Use it for polished deliverables — reports, dashboards, styled tables, simple interactive views — when markdown is not enough. Inline ALL CSS and JS; external URLs are blocked, EXCEPT Leaflet from unpkg/jsdelivr and OpenStreetMap/Mapbox tiles, so real street maps with plotted points do work. To include an image you generated this turn use <img src=\"{{figure:1}}\"> (1 = order created); for one the user attached, {{upload:1}}. For bulk data produced in run_python, write it to /work/artifacts/<name>.json and reference it as {{data:<name>.json}} — do not paste the values in. Any other image must be a data: URI. Put a short summary in chat and the rich content here — not your whole answer. To show ANY HTML you MUST call this tool; pasting raw HTML, <script> or <iframe> into a chat reply renders as source text, not a page.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "title": { "type": "string", "description": "Short title for the artifact (used as the saved filename and header)." },
                "html": { "type": "string", "description": "A complete, self-contained HTML document (or fragment) with all CSS/JS inlined and no external resources." }
            },
            "required": ["title", "html"]
        }),
    },
    BuiltinTool {
        name: "create_report", label: "Styled Report", icon: "📄", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: false,
        jobs: Jobs::No, without_profile: true, opt_in: false,
        handler: Handler::CreateReport,
        description: "Build a polished, STYLED report or dossier inline in the chat from structured data. LexiChat supplies all design, fonts, tables and the data-source diagram — you provide ONLY the content as JSON, never HTML/CSS/SVG. PREFER this over create_artifact for any report, dossier, profile or briefing. Fields: title; optional eyebrow (short kicker) and lede (one-line summary); footer; and sections (an array). Each section object may contain any of: heading (string); text (a paragraph); note (a highlighted caveat/finding); stats (array of [label, value] pairs, rendered as a stat card); table ({columns:[...], rows:[[cell,...],...]}; prefix a cell string with [gov] or [off] to render it as a red/gold flag tag); provenance ({sources:[list of source/tool names], targets:[subject name(s)]}) — LexiChat draws the \"where the data came from\" diagram from it. End a report with a heading + provenance section, then a footer. For a LARGE report do NOT inline a big sections array — instead build the whole spec (title, eyebrow, lede, sections, footer) as a dict in run_python, json.dump it to /work/artifacts/report.json, and call create_report with just { data_file: \"report.json\" }; this is the RELIABLE path. Every value MUST come from a tool result — never invent data.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "title": { "type": "string", "description": "Report title." },
                "eyebrow": { "type": "string", "description": "Short kicker above the title (optional)." },
                "lede": { "type": "string", "description": "One-sentence summary (optional)." },
                "footer": { "type": "string", "description": "Sources / date / disclaimer line (optional)." },
                "sections": {
                    "type": "array",
                    "description": "Ordered content sections (inline). Omit if using data_file.",
                    "items": { "type": "object" }
                },
                "data_file": { "type": "string", "description": "Name of a JSON file you wrote to /work/artifacts/ in run_python holding the full report spec (title, sections, ...). Preferred for anything beyond a couple of tiny sections." }
            },
            "required": ["title", "sections"]
        }),
    },
    BuiltinTool {
        name: "generate_image", label: "Generate Images (offline)", icon: "🎨", group: Group::Builtin,
        risk: Risk::Read, timeout: Timeout::FromSettings, safe_to_repeat: false,
        jobs: Jobs::Same, without_profile: false, opt_in: true,
        handler: Handler::GenerateImage,
        description: "Generate an image from a text description, or edit one the user attached, using the local offline image model. Use it whenever the user asks to create, draw, illustrate or paint something — and also to edit, restyle or repaint an attached photo, by passing source_image. The result displays inline automatically; refer to it as \"shown above\" and do not output a URL or markdown image. To put it in a deck or document, embed <img src=\"{{figure:N}}\"> in a create_artifact page, or read /work/data/generated_image_N.png in run_python. Do not re-generate an image to reuse it. source_image edits the WHOLE image toward the prompt — good for restyling while keeping composition, but not pixel-exact; for precise edits (exact colour swap, crop, overlay text) use run_python with Pillow instead.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string", "description": "A detailed description of the image to create — or, when editing, of the desired end result (describe the whole scene as it should look after the edit, e.g. 'a street with the foreground building painted pink')." },
                "negative_prompt": { "type": "string", "description": "Things to avoid in the image (optional)." },
                "source_image": { "type": "string", "description": "To EDIT an attached image instead of creating a new one: the /work/uploads/<filename> path of an image the user attached ANYWHERE in this conversation — the current message or an earlier one. Earlier attachments stay editable; do not claim a photo is no longer attached. Omit to generate from scratch." },
                "strength": { "type": "number", "description": "Edit strength for source_image, 0.0–1.0 (optional, default 0.6, or 0.85 with mask_regions). Lower stays closer to the original; higher diverges more. Ignored without source_image." },
                "mask_regions": { "type": "string", "description": "To change ONLY part of source_image and keep the rest pixel-identical (e.g. 'the building', 'the sky'): region(s) as normalized (0..1) shapes separated by ';' — 'rect x y w h' or 'ellipse cx cy rx ry'. Estimate the region from the image you can see, e.g. 'rect 0 0.35 0.45 0.65'. If the user painted a region on the image it is used automatically (omit this). Omit to edit the whole image." },
                "size": { "type": "integer", "description": "New images: square size in px (512/768/1024). When editing: caps the longer edge; original aspect ratio is kept (optional)." },
                "steps": { "type": "integer", "description": "Sampling steps; Turbo models want ~4 (optional)." },
                "seed": { "type": "integer", "description": "Seed for reproducibility (optional)." }
            },
            "required": ["prompt"]
        }),
    },
    BuiltinTool {
        name: "wiki_list", label: "List Wiki Pages", icon: "📖", group: Group::Wiki,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::Plain(|_| crate::wiki::wiki_list()),
        description: "List all pages in the persistent wiki.",
        parameters: || json!({
            "type": "object",
            "properties": {},
            "required": []
        }),
    },
    BuiltinTool {
        name: "wiki_search", label: "Search Wiki", icon: "📖", group: Group::Wiki,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::WikiSearch,
        description: "Search wiki pages for a keyword or phrase. Always search before writing to avoid duplicates.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Keyword or phrase to search for." }
            },
            "required": ["query"]
        }),
    },
    BuiltinTool {
        name: "wiki_read", label: "Read Wiki Page", icon: "📖", group: Group::Wiki,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::Plain(crate::wiki::wiki_read),
        description: "Read the full contents of a wiki page.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Page path e.g. 'people/alice.md' or 'projects'. .md extension optional." }
            },
            "required": ["path"]
        }),
    },
    BuiltinTool {
        name: "wiki_write", label: "Write Wiki Page", icon: "📖", group: Group::Wiki,
        risk: Risk::Write, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::Plain(crate::wiki::wiki_write),
        description: "Create or overwrite a wiki page with markdown content. Search first to avoid duplicates.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Page path e.g. 'people/alice.md'." },
                "content": { "type": "string", "description": "Full markdown content." },
                "source": { "type": "string", "description": "Where this came from: 'the user, in chat', a web address or a file name. Recorded on the page with the date." }
            },
            "required": ["path", "content", "source"]
        }),
    },
    BuiltinTool {
        name: "wiki_patch", label: "Edit Wiki Page", icon: "📖", group: Group::Wiki,
        risk: Risk::Write, timeout: Timeout::None, safe_to_repeat: false,
        jobs: Jobs::No, without_profile: false, opt_in: false,
        handler: Handler::Plain(crate::wiki::wiki_patch),
        description: "Update part of a wiki page by replacing the first occurrence of a specific string.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Page path." },
                "find": { "type": "string", "description": "Exact text to find." },
                "replace": { "type": "string", "description": "Replacement text." },
                "source": { "type": "string", "description": "Where this came from: 'the user, in chat', a web address or a file name. Recorded on the page with the date." }
            },
            "required": ["path", "find", "replace", "source"]
        }),
    },
    BuiltinTool {
        name: "wiki_delete", label: "Delete Wiki Page", icon: "📖", group: Group::Wiki,
        risk: Risk::Approve, timeout: Timeout::None, safe_to_repeat: false,
        jobs: Jobs::No, without_profile: false, opt_in: false,
        handler: Handler::Plain(crate::wiki::wiki_delete),
        description: "Delete a wiki page. The user can restore it from the wiki panel.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Page path to delete." }
            },
            "required": ["path"]
        }),
    },
    BuiltinTool {
        name: "wiki_append", label: "Append to Wiki Page", icon: "📖", group: Group::Wiki,
        risk: Risk::Write, timeout: Timeout::None, safe_to_repeat: false,
        jobs: Jobs::Same, without_profile: false, opt_in: false,
        handler: Handler::Plain(crate::wiki::wiki_append),
        description: "Append content to a wiki page without overwriting it. Creates the page if it doesn't exist.",
        parameters: || json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Page path e.g. 'people/alice.md'." },
                "content": { "type": "string", "description": "Content to append." },
                "source": { "type": "string", "description": "Where this came from: 'the user, in chat', a web address or a file name. Recorded on the page with the date." }
            },
            "required": ["path", "content", "source"]
        }),
    },
    BuiltinTool {
        name: "wiki_lint", label: "Check Wiki Health", icon: "📖", group: Group::Wiki,
        risk: Risk::Read, timeout: Timeout::None, safe_to_repeat: true,
        jobs: Jobs::No, without_profile: false, opt_in: false,
        handler: Handler::Plain(|_| crate::wiki::wiki_lint()),
        description: "Run a health check on the wiki: finds empty pages, pages missing from index.md and broken index links. Call this periodically.",
        parameters: || json!({
            "type": "object",
            "properties": {},
            "required": []
        }),
    },
];

impl BuiltinTool {
    fn schema_with(&self, description: &str) -> Value {
        json!({ "type": "function", "function": {
            "name": self.name, "description": description, "parameters": (self.parameters)(),
        }})
    }

    /// The schema a chat's model is sent.
    pub fn schema(&self) -> Value { self.schema_with(self.description) }

    /// The schema a scheduled job's model is sent, if a job may have the tool.
    pub fn job_schema(&self) -> Option<Value> {
        match self.jobs {
            Jobs::No => None,
            Jobs::Same => Some(self.schema()),
            Jobs::Described(d) => Some(self.schema_with(d)),
        }
    }

    /// The limit, for tools that have a fixed one.
    pub fn limit(&self) -> Option<std::time::Duration> {
        match self.timeout {
            Timeout::Secs(s) => Some(std::time::Duration::from_secs(s)),
            Timeout::None | Timeout::FromSettings => None,
        }
    }
}

pub fn find(name: &str) -> Option<&'static BuiltinTool> {
    BUILTIN_TOOLS.iter().find(|t| t.name == name)
}

/// The fixed limit of the built-in `name`. Panics if it has none: that is a mistake in the table.
pub fn limit_of(name: &str) -> std::time::Duration {
    find(name).and_then(BuiltinTool::limit).unwrap_or_else(|| panic!("{name} has no fixed time limit"))
}

/// What a call to a name nobody defined is answered with.
pub fn unknown_tool(name: &str) -> String {
    format!("Unknown tool: {name}. There is no tool with that name. Use only the tools you were given.")
}

/// One tool as the app's panels and the chat see it.
#[derive(Serialize)]
pub struct BuiltinToolInfo {
    name: &'static str,
    label: &'static str,
    icon: &'static str,
    group: Group,
    risk: Risk,
    without_profile: bool,
    opt_in: bool,
    in_jobs: bool,
    schema: Value,
}

pub fn infos() -> Vec<BuiltinToolInfo> {
    BUILTIN_TOOLS.iter().map(|t| BuiltinToolInfo {
        name: t.name, label: t.label, icon: t.icon, group: t.group, risk: t.risk,
        without_profile: t.without_profile, opt_in: t.opt_in, in_jobs: t.jobs != Jobs::No,
        schema: t.schema(),
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tool_is_complete() {
        let mut seen = std::collections::HashSet::new();
        for t in BUILTIN_TOOLS {
            let n = t.name;
            assert!(seen.insert(n), "{n} is registered twice");
            assert!(n.len() <= 64 && !n.starts_with('_') && !n.ends_with('_')
                && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'), "bad name {n}");
            assert!(!t.label.is_empty() && !t.icon.is_empty() && !t.description.is_empty(), "{n}");
            assert_eq!(t.group == Group::Wiki, n.starts_with("wiki_"), "{n}");
            assert!(serde_json::from_value::<crate::ollama::ToolSchema>(t.schema()).is_ok(), "{n}");
            let p = (t.parameters)();
            for r in p["required"].as_array().unwrap_or_else(|| panic!("{n}: no 'required'")) {
                assert!(p["properties"][r.as_str().unwrap()].is_object(), "{n} requires {r}, which it does not define");
            }
            // Anything that waits on the outside has a limit.
            let waits = matches!(t.handler, Handler::WebSearch | Handler::FetchWebpage | Handler::RunPython | Handler::GenerateImage);
            assert_eq!(t.timeout != Timeout::None, waits, "{n}");
            assert!(t.risk != Risk::Approve || !t.safe_to_repeat, "{n} asks first, so it is not safe to repeat");
            assert!(!t.without_profile || matches!(t.risk, Risk::Read | Risk::Web), "{n} can change things");
        }
    }

    /// Every handler answers for its own tool: none falls through to "unknown".
    #[tokio::test]
    async fn every_tool_has_a_handler_that_runs() {
        let _data = crate::test_rig::TempDataDir::new();
        for t in BUILTIN_TOOLS {
            // No folder is allowed and no argument is given, so nothing is touched.
            let r = crate::tools::dispatch_builtin(t.name, &json!({}), &[], 5).await;
            assert!(!r.starts_with("Unknown tool"), "{}: {r}", t.name);
        }
    }

    #[tokio::test]
    async fn an_unknown_tool_gets_a_clear_error() {
        for name in ["no_such_tool", "google_search"] {
            let r = crate::tools::dispatch_builtin(name, &json!({}), &[], 5).await;
            assert!(r.contains(name) && r.contains("no tool with that name"), "{r}");
            assert_eq!(crate::ollama::classify_tool_result(name, &r).error_kind, Some("unknown_tool"));
        }
    }

    /// The approval policy has a prompt for exactly the tools marked `Approve`.
    #[test]
    fn the_policy_asks_for_exactly_the_tools_marked_approve() {
        let dir = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(dir.path()).unwrap();
        let file = base.join("a.txt");
        std::fs::write(&file, "x").unwrap();
        let allow = [base.to_string_lossy().to_string()];
        for t in BUILTIN_TOOLS {
            // `path` is a new file, so write_file overwrites nothing.
            let path = if t.name == "delete_file" { file.clone() } else { base.join("new.txt") };
            let args = json!({ "path": path, "source": file, "destination": base.join("b.txt"), "code": "print(1)" });
            let asks = matches!(crate::policy::decide(t.name, &args, &crate::policy::ToolFacts::Builtin, &allow),
                crate::policy::Decision::Ask(_));
            assert_eq!(asks, t.risk == Risk::Approve, "{}", t.name);
        }
    }

    /// A job may not restructure or remove wiki pages, and gets its own `run_python` text.
    #[test]
    fn jobs_are_offered_only_what_suits_an_unattended_run() {
        let no: Vec<_> = BUILTIN_TOOLS.iter().filter(|t| t.job_schema().is_none()).map(|t| t.name).collect();
        assert_eq!(no, ["create_artifact", "create_report", "wiki_patch", "wiki_delete", "wiki_lint"]);
        let py = find("run_python").unwrap().job_schema().unwrap();
        assert!(!py["function"]["description"].as_str().unwrap().contains("attachments"));
    }
}
