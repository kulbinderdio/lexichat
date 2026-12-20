//! Every system prompt the agent loop sends, chat or job, is built here (harness item 19).
//!
//! A prompt is the [`SECTIONS`] that apply, joined in order. Each section says who it is for and
//! how many tokens it may take. Chat prompts used to be built in React and job prompts in
//! `jobs.rs`, with discovery and skills text added in the agent loop.

use chrono::{DateTime, Local};
use serde::Deserialize;

/// A fact about the user, set on the profile.
#[derive(Debug, Clone, Deserialize)]
pub struct ContextVar { pub name: String, pub value: String }

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind { Chat, Job }

/// What a run has, which decides the sections it gets.
pub struct PromptInputs<'a> {
    pub kind: Kind,
    /// The profile's or job's own prompt.
    pub base: &'a str,
    /// Names of the built-in tools the run was given: no section may promise a tool it wasn't.
    pub tools: Vec<&'a str>,
    /// Connected OpenAPI services and MCP servers, by name; see [`with_topics`].
    pub openapi: Vec<String>,
    pub mcp: Vec<String>,
    /// SPARQL endpoints: title, and what they are best for (may be empty).
    pub sparql: Vec<(String, String)>,
    pub context_vars: &'a [ContextVar],
    /// Code may call tools (code mode).
    pub code_tools: bool,
    /// Tools are loaded on demand through `find_tools`.
    pub discover: bool,
    /// Skills on offer: name and one-line description. `use_skill` loads the full recipe.
    pub skills: Vec<(String, String)>,
    pub folders: Vec<String>,
    pub now: DateTime<Local>,
}

impl<'a> PromptInputs<'a> {
    /// Nothing but the prompt itself; set the fields that differ.
    pub fn new(kind: Kind, base: &'a str) -> Self {
        Self { kind, base, tools: vec![], openapi: vec![], mcp: vec![], sparql: vec![], context_vars: &[],
               code_tools: false, discover: false, skills: vec![], folders: vec![], now: Local::now() }
    }
    fn has(&self, tool: &str) -> bool { self.tools.contains(&tool) }
    fn has_any(&self, tools: &[&str]) -> bool { tools.iter().any(|t| self.has(t)) }
    fn connected(&self) -> bool { !(self.openapi.is_empty() && self.mcp.is_empty() && self.sparql.is_empty()) }
}

const FILE_TOOLS: &[&str] = &["list_files", "read_file", "list_directory_tree", "search_files"];

struct Section {
    name: &'static str,
    /// `None`: both chats and jobs.
    only: Option<Kind>,
    /// The most tokens it may take (`ollama::estimate_tokens`).
    budget: usize,
    text: fn(&PromptInputs) -> String,
}

const CHAT: Option<Kind> = Some(Kind::Chat);
const JOB: Option<Kind> = Some(Kind::Job);

fn when(on: bool, text: &str) -> String { if on { text.to_string() } else { String::new() } }

/// Every section, in the order it is sent: what never changes first, what changes per user next,
/// and the date last. A model server reuses its work up to the first difference, so the date (or
/// a job's start time, which used to open its prompt) must not come before anything stable.
static SECTIONS: &[Section] = &[
    Section { name: "base", only: None, budget: 4000, text: |p| without_core_rules(p.base) },
    Section { name: "core rules", only: None, budget: 160, text: |_| CORE_RULES.to_string() },
    Section { name: "files", only: None, budget: 90, text: |p| when(
        p.has_any(FILE_TOOLS), FILES) },
    Section { name: "web", only: None, budget: 120, text: |p| when(p.has_any(&["web_search", "fetch_webpage"]), WEB) },
    Section { name: "attached images", only: CHAT, budget: 90, text: |p| when(p.has("read_file"), ATTACHED_IMAGES) },
    Section { name: "wiki", only: CHAT, budget: 900, text: |p| when(p.has("wiki_search"), WIKI) },
    Section { name: "code tools", only: CHAT, budget: 250, text: |p| when(p.code_tools, CODE_TOOLS) },
    Section { name: "exact figures", only: None, budget: 220, text: |p| when(p.has("run_python") && p.connected(), EXACT_FIGURES) },
    Section { name: "street maps", only: CHAT, budget: 750, text: |p| when(
        p.has("run_python") && p.has("create_artifact"), STREET_MAPS) },
    Section { name: "output rules", only: CHAT, budget: 150, text: |_| OUTPUT_RULES.to_string() },
    Section { name: "images", only: CHAT, budget: 350, text: |p| when(p.has("generate_image"), IMAGES) },
    Section { name: "discovery", only: CHAT, budget: 160, text: |p| when(p.discover, DISCOVERY) },
    Section { name: "routing", only: None, budget: 1000, text: routing },
    Section { name: "skills", only: CHAT, budget: 2500, text: skills },
    Section { name: "context vars", only: CHAT, budget: 1000, text: context_vars },
    Section { name: "folders", only: None, budget: 600, text: folders },
    Section { name: "job ending", only: JOB, budget: 60, text: |_| "\n\nIMPORTANT: Always finish with a written \
        summary or report of what you found or did. Never end on a tool call alone — always produce a final text \
        response.".into() },
    Section { name: "date", only: CHAT, budget: 220, text: |p| format!("\n\nTODAY'S DATE is {} ({}). Use this whenever \
        the user asks for the \"latest\", \"recent\", \"current\", \"this month/year\", \"today\", etc. — you already \
        know today's date and do not need a tool for it. Be aware some data sources lag behind today (e.g. UK police \
        street-crime data is usually 1–2 months old), so the \"latest available\" data may be for an earlier month \
        than the current one — request the most recent month the source actually offers.",
        p.now.format("%A, %-d %B %Y"), p.now.format("%Y-%m-%d")) },
    Section { name: "job date", only: JOB, budget: 60, text: |p| format!("\n\nCurrent date and time: {} ({})",
        p.now.format("%A, %d %B %Y at %H:%M"), p.now.format("%Y-%m-%d_%H-%M")) },
];

/// The most the whole prompt may take with every feature on and the default base: under a third
/// of the smallest context a chat is given (16K).
#[cfg(test)]
const TOTAL_BUDGET: usize = 5000;

/// The whole system prompt for a run.
pub fn build(p: &PromptInputs) -> String {
    SECTIONS.iter().filter(|s| s.only.is_none_or(|k| k == p.kind)).map(|s| (s.text)(p)).collect()
}

/// Which tool to use when several could answer: the only place that ranks them (Dio's choice,
/// harness item 19: connected tools win when the topic matches, file tools for this computer).
fn routing(p: &PromptInputs) -> String {
    if !p.connected() { return String::new(); }
    let mut parts = Vec::new();
    if !p.openapi.is_empty() {
        parts.push(format!("OpenAPI services you can call: {}.", p.openapi.join(", ")));
    }
    if !p.sparql.is_empty() {
        let list = p.sparql.iter().map(|(title, hint)| match hint.trim() {
            "" => title.clone(),
            h => format!("{title} (best for: {h})"),
        }).collect::<Vec<_>>().join("; ");
        parts.push(format!("Connected SPARQL / linked-data endpoints — {list}. To use one, call its \"…_query\" tool \
            with a SPARQL query (call its \"…_schema\" tool first if unsure of the vocabulary)."));
    }
    if !p.mcp.is_empty() { parts.push(format!("MCP servers connected: {}.", p.mcp.join(", "))); }
    let load = if p.discover {
        " They are not loaded yet: for any question about specific data, facts, figures, statistics or records they \
         might cover, call find_tools FIRST — do NOT jump straight to web_search."
    } else { "" };
    let files = if p.has_any(FILE_TOOLS) {
        "anything about files on this computer uses the local file tools. Otherwise, "
    } else { "" };
    format!("\n\nTOOL ROUTING: {files}connected data tools are available — strongly prefer them over web_search whenever the user's request matches their \
        topic, and only fall back to web_search for general open-web information they do not cover.{load} When the \
        user's question is about a topic a connected tool covers (e.g. crime/safety, house prices/property, \
        planning, deprivation/demographics, health/care ratings), call the tool(s) that match WHAT THE USER ACTUALLY \
        ASKED and answer from their real returned data — do not answer a data question from general knowledge, and do \
        not substitute a map or geocode for the data. But stay on topic: only call the tools relevant to the \
        question — do NOT pull in unrelated data tools just because they exist, and if a tool keeps failing, stop and \
        answer with what you have rather than retrying it many times. {}", parts.join(" "))
}

/// About how many topics the prompt may list, shared between the connected services.
const TOPICS: usize = 60;

/// Each service with what it covers, "Office (customer, orders, stock level)", for a run that
/// loads tools on demand. Told only that "Office" was connected, models answered a stock question
/// with "I have no access". Taken from tool names, which LexiChat has already cleaned: a service's
/// own descriptions are outside text and do not belong in the system prompt.
pub fn with_topics(services: &[(String, Vec<&str>)]) -> Vec<String> {
    let each = (TOPICS / services.len().max(1)).clamp(3, 20);
    services.iter().map(|(name, tools)| {
        let mut topics: Vec<String> = Vec::new();
        for t in tools.iter().filter_map(|t| topic(name, t)) {
            let same = |x: &String| x.trim_end_matches('s') == t.trim_end_matches('s');
            if !topics.iter().any(same) { topics.push(t); }
        }
        if topics.is_empty() { return name.clone(); }
        let more = if topics.len() > each { ", and more" } else { "" };
        format!("{name} ({}{more})", topics[..topics.len().min(each)].join(", "))
    }).collect()
}

/// What a tool is about: its name without the service's name and the verb. `None` when nothing
/// readable is left, as with the long run-together names of some OpenAPI services.
fn topic(service: &str, tool: &str) -> Option<String> {
    const SKIP: &[&str] = &["get", "list", "find", "search", "lookup", "fetch", "read", "set", "update", "create", "delete", "add",
        "send", "run", "check", "write", "tool", "api", "all", "by", "and", "the", "to", "for", "me", "query", "schema"];
    const GLUED: &[&str] = &["getall", "get", "list", "search", "lookup"];
    let prefix = crate::openapi::tool_prefix(service);
    let own: Vec<&str> = prefix.split('_').collect();
    let words: Vec<&str> = tool.strip_prefix(&prefix).unwrap_or(tool).split('_')
        .map(|w| GLUED.iter().find_map(|v| w.strip_prefix(v).filter(|rest| rest.len() >= 5)).unwrap_or(w))
        .filter(|w| w.len() > 1 && !SKIP.contains(w) && !own.contains(w)).collect();
    (!words.is_empty() && words.iter().all(|w| w.len() <= 16)).then(|| words.join(" "))
}

fn context_vars(p: &PromptInputs) -> String {
    let vars: Vec<String> = p.context_vars.iter()
        .filter(|v| !v.name.trim().is_empty() && !v.value.trim().is_empty())
        .map(|v| format!("- {}: {}", v.name, v.value)).collect();
    if vars.is_empty() { return String::new(); }
    format!("\n\nUser context (treat these as facts about the user — use them automatically when relevant, do not \
        repeat them unless asked):\n{}", vars.join("\n"))
}

fn folders(p: &PromptInputs) -> String {
    let Some(first) = p.folders.first() else { return String::new() };
    let all = p.folders.join(", ");
    match p.kind {
        Kind::Chat => format!("\n\nThe user's configured folders are: {all}. Rules for file operations:\n\
            - When reading or listing files without a specified path, use these folders immediately — do not ask for \
            clarification.\n\
            - When writing or saving a file without a specified path, save it to {first} with a sensible filename \
            derived from the content (e.g. sikhism_article.pdf). Never call write_file without a full absolute path."),
        Kind::Job => format!("\n\nYou have access to these folders on the user's computer: {all}. \
            Always use full absolute paths when accessing files. Never use '.' or '~'."),
    }
}

/// Only the one-line descriptions (cheap); the model loads a full recipe with `use_skill`.
fn skills(p: &PromptInputs) -> String {
    if p.skills.is_empty() { return String::new(); }
    let list = p.skills.iter().map(|(n, d)| format!("- {n}: {d}")).collect::<Vec<_>>().join("\n");
    format!("\n\nAVAILABLE SKILLS — when the user's request is one of these, FIRST call use_skill(\"<name>\") to load \
        its full instructions, then follow them:\n{list}")
}

// ── The wording ─────────────────────────────────────────────────────────────────────────────────

/// A job with structured steps and no prompt of its own.
pub const JOB_STEPS_BASE: &str = "You are a fully autonomous automated job executor. There is no human present — do not ask for confirmation, permission, or input at any point.\n\
    Rules:\n\
    - Execute ALL steps in order, one after another, without stopping or waiting.\n\
    - NEVER ask for confirmation. NEVER say 'please confirm' or 'shall I continue'. Just continue.\n\
    - After each step output: checkmark Step N complete: [one line summary] — then immediately proceed to the next step.\n\
    - When a tool returns a value you must pass to the next step, copy it EXACTLY as returned — no paraphrasing or modification.\n\
    - If a step fails, output: X Step N failed: [reason] — then continue with the remaining steps.\n\
    - Keep going until all steps are done.";

/// A free-form job with no prompt of its own.
pub const JOB_BASE: &str = "You are a helpful assistant. Complete the user's request thoroughly.";

/// How to load tools; which tools to prefer is `routing`'s job.
const DISCOVERY: &str = "\n\nTOOL DISCOVERY: You have built-in tools plus a `find_tools` tool. Specialized \
    tools (external APIs, SPARQL/linked-data endpoints, MCP servers) are NOT loaded yet. When the task needs one, \
    FIRST call find_tools with a short description of what you need; the matching tools become callable on your next \
    step. Never guess a specialized tool's name before loading it with find_tools, and never say you lack a tool \
    before looking for it there.";

/// Rules for every chat and job, whatever its own prompt says.
const CORE_RULES: &str = "\n\nCORE RULES:\n\
    - ALWAYS write a helpful text response after using tools: summarise what you found, list the results, or answer \
    the question directly. Never end on a tool call.\n\
    - If asked about your own tools, capabilities, or what you can do, answer from your own knowledge — do not call a \
    tool to find out.\n\
    - Work only from the tools actually available to you in this turn. If a request needs one you do not have, say so \
    plainly rather than guessing or inventing the result.";

/// The core rules as the default prompt used to carry them. Every saved profile has a copy.
const OLD_CORE_RULES: [&str; 3] = [
    "- ALWAYS write a helpful text response after using tools: summarise what you found, list the results, or answer \
     the question directly. Never leave the chat blank after a tool call.",
    "- If asked about your own tools, capabilities, or what you can do, answer from your own knowledge — do not call a \
     tool to find out.",
    "- Work only from the tools actually available to you in this turn. If a request needs one you do not have, say so \
     plainly rather than guessing or inventing the result.",
];

/// A saved prompt without its copy of the core rules, which are sent once, for everyone.
fn without_core_rules(base: &str) -> String {
    if !OLD_CORE_RULES.iter().any(|r| base.contains(r)) { return base.to_string(); }
    base.lines().filter(|l| !OLD_CORE_RULES.contains(&l.trim())).collect::<Vec<_>>().join("\n")
}

/// The chat prompt with no profile. The same text as `DEFAULT_SYSTEM_PROMPT` in AdminPanel.tsx,
/// which new profiles start from (checked by `src/test/promptDefaults.test.ts`).
pub const DEFAULT_BASE: &str = "You are Lexi, a personal AI assistant running locally for a single authorised user.\n\
    Be proactive — use the tools you have immediately rather than asking the user for paths or clarification.";

const FILES: &str = "\n\
    \n\
    LOCAL FILES: when asked about files or folders on this computer, call the file tools \
    straight away using any path the user gave. Always use full absolute paths — never '.' or \
    '~'.";

const WEB: &str = "\n\
    \n\
    WEB: use web_search for current events, weather or live data, and fetch_webpage to read a \
    specific URL (including one from a web_search result). Fetching a public page for this \
    authorised user is permitted — do not decline on copyright grounds or claim you can only \
    summarise.";

const ATTACHED_IMAGES: &str = "\n\
    \n\
    ATTACHED IMAGES: never call read_file on an image file — attached images are already \
    provided to you visually, so describe what you see. If the user refers to an image and none \
    is attached, ask them to attach it with the paperclip button.";

const WIKI: &str = "\n\
    \n\
    You have access to a persistent personal wiki that stores knowledge across conversations. \
    This is your long-term memory — treat it as your source of truth about the user.\n\
    \n\
    Wiki tools: wiki_list, wiki_search, wiki_read, wiki_write, wiki_patch, wiki_delete, \
    wiki_append, wiki_lint.\n\
    \n\
    MANDATORY retrieval rules — follow these before answering:\n\
    - For ANY question involving dates, plans, events, anniversaries, birthdays, or \"what's \
    coming up\": call wiki_search with the relevant keywords (e.g. \"birthday\", \"july\", \
    \"anniversary\") BEFORE answering. Never guess from context alone.\n\
    - For ANY question involving a person's name, project, preference, or past conversation: \
    call wiki_search with their name or the topic BEFORE answering.\n\
    - When the wiki is non-empty (index.md exists), call wiki_read(\"index.md\") at the start of \
    a new conversation to orient yourself.\n\
    - If wiki_search returns results, read the relevant pages with wiki_read before composing \
    your answer.\n\
    \n\
    Storage rules:\n\
    - After learning any durable fact (name, date, preference, project, goal), store it \
    immediately without being asked.\n\
    - Always wiki_search before writing to avoid duplicates — update existing pages with \
    wiki_patch rather than creating a new page.\n\
    - Use clear structured markdown with ## headings.\n\
    - Paths are relative like \"people/alice.md\" or \"events/birthdays.md\" — no leading slash. \
    .md is optional.\n\
    - Keep index.md current: after creating or significantly updating a page, update index.md \
    with a one-line entry for that page.\n\
    \n\
    Logging (log.md):\n\
    - After any wiki_write or wiki_patch, also call wiki_append(\"log.md\", \"## [YYYY-MM-DD] \
    action | detail\") to record what changed and why.\n\
    - Use today's date in ISO format. Keep log entries to one short sentence.\n\
    \n\
    Ingest workflow — when the user shares a large block of information to remember:\n\
    1. wiki_search for each key topic to avoid overwriting existing knowledge.\n\
    2. wiki_write or wiki_patch the relevant pages.\n\
    3. Update index.md.\n\
    4. Append a log entry summarising what was ingested.\n\
    \n\
    Maintenance:\n\
    - Call wiki_lint occasionally (e.g. at the start of a session after reading index.md) to \
    surface empty pages, missing index entries, or broken links, then fix any issues found.";

const CODE_TOOLS: &str = "\n\
    \n\
    CODE-MODE TOOLS: inside run_python you can call registered tools directly. ALWAYS call \
    `tools = await list_tools()` FIRST to get the EXACT tool names and their `parameters` schema \
    — never guess a tool name or a group label. Each entry is {name, description, parameters}. \
    Then `data = await call_tool(\"exact_tool_name\", {\"arg\": \"value\"})` runs one and \
    returns a dict/list (parsed JSON) or string; build the args from the tool's parameters \
    schema. Both are async — you MUST `await` them. Prefer this for multi-source work: fetch \
    with call_tool, then compute/aggregate/plot with pandas/numpy/matplotlib in the same script, \
    instead of many separate tool-call steps.";

const EXACT_FIGURES: &str = "\n\
    \n\
    EXACT FIGURES: when a data tool returns numbers (counts, populations, census tables, prices) \
    and you need totals, percentages or a breakdown from them, compute them in run_python — load \
    the tool's JSON, use the category/label fields it returns verbatim (never rename or re-map \
    categories yourself), find the 'Total' row and divide by it for percentages, then report \
    those computed values. Do NOT mentally calculate or round percentages, and never supply a \
    figure from prior knowledge: any number not present in THIS turn's tool output must be \
    reported as \"No data available\", not estimated.";

const STREET_MAPS: &str = "\n\
    \n\
    STREET MAPS WITH DATA POINTS: to show points on a street map (crime locations, incidents, \
    places), create an INTERACTIVE map with create_artifact using Leaflet + OpenStreetMap tiles \
    (the artifact may load OSM tiles and the Leaflet library) and plot the points as markers. \
    CRITICAL: use the REAL lat/lng from the tool result for EVERY point — NEVER placeholder, \
    example, sample, or made-up coordinates. First extract the exact points in run_python from \
    the actual API response and WRITE them to /work/artifacts/points.json (print only a count \
    and a first/last sanity check, never the whole array); then in the map's script write `const \
    points = {{data:points.json}};` — LexiChat splices the exact file in. NEVER retype \
    coordinates into the HTML: it takes minutes and drops points. For a ROUTE, write one entry \
    per leg and draw each leg as its own coloured polyline so no leg is missing, and call \
    fitBounds ONCE over all legs at the end (not inside the loop). COORDINATE ORDER IS CRITICAL: \
    Leaflet takes [lat, lng] — latitude FIRST. Store points that way and pass them straight \
    through (never [c[1], c[0]]); TfL lineString data is already [lat, lng], so do NOT convert \
    it to GeoJSON [lng, lat]. Sanity-check in run_python before writing the file — for the UK \
    every point needs -11 < lng < 3 and 49 < lat < 61. Use L.circleMarker rather than L.marker \
    (the default marker icon is a remote PNG the artifact sandbox blocks on Windows/Linux). For \
    the start/end markers take the first and last COORDINATE, not the first/last leg index: \
    `const start = legs[0].pts[0], end = legs[legs.length-1].pts.slice(-1)[0];` — indexing pts \
    by the leg number yields a bare number and Leaflet then throws, which kills the rest of the \
    script and leaves the map blank. Do NOT use geopandas/matplotlib for a street map — it has \
    no basemap and renders points on a blank background (use it only for boundary/choropleth \
    plots). Build the whole map in ONE create_artifact call. CRITICAL: the map HTML must be \
    passed to the create_artifact TOOL — never write HTML, a <script>, or an <iframe> into your \
    chat message (HTML in your reply shows as raw source, NOT a rendered map), and the artifact \
    HTML holds the Leaflet map DIRECTLY (do not wrap it in an inner <iframe>).";

const OUTPUT_RULES: &str = "\n\
    \n\
    OUTPUT RULES: NEVER write a markdown image or link pointing at a remote http(s):// image URL \
    (a map, chart, tile, etc.) — remote images are blocked and will NOT display. Any map, chart, \
    or image produced by a tool or by run_python is ALREADY shown inline in the chat; just refer \
    to it as \"shown above\". Do not paste image/tile URLs into your answer.";

const IMAGES: &str = "\n\
    \n\
    IMAGE GENERATION: you CAN create images. When the user asks you to create, draw, generate, \
    illustrate, paint, or make an image, picture, logo, or artwork, call the generate_image tool \
    with a detailed prompt. The result renders inline automatically — refer to it as \"shown \
    above\". Never claim you are unable to generate or display images.\n\
    \n\
    PHOTOREALISTIC IMAGES: when the user wants a PHOTO or a realistic/photorealistic image of a \
    person, place, object or scene, write a rich PHOTOGRAPHIC prompt — describe the subject in \
    detail and add camera/lighting cues such as \"photograph, photorealistic, 85mm, natural \
    lighting, detailed skin texture, sharp focus, high detail, realistic\" — AND pass a \
    negative_prompt that excludes non-photographic styles, e.g. \"illustration, cartoon, \
    drawing, painting, sketch, 3d render, cgi, anime, plastic, doll, deformed, extra fingers, \
    low quality, blurry\". For a NON-photographic style the user asked for (cartoon, logo, \
    watercolour, pixel art, etc.), prompt for THAT style explicitly and do NOT add the \
    photographic terms.";

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    /// A run with every feature on, and a realistic number of everything.
    fn everything(kind: Kind) -> PromptInputs<'static> {
        static VARS: std::sync::LazyLock<Vec<ContextVar>> = std::sync::LazyLock::new(|| (0..8)
            .map(|i| ContextVar { name: format!("Fact {i}"), value: "a short fact about the user".into() }).collect());
        PromptInputs {
            tools: crate::tools::registry::BUILTIN_TOOLS.iter()
                .filter(|t| kind == Kind::Chat || t.job_schema().is_some()).map(|t| t.name).collect(),
            openapi: vec!["OS Names API".into(), "Postcode Lookup".into()],
            mcp: vec!["MapBox (directions, geocode)".into()],
            sparql: vec![("Land Registry".into(), "house prices".into())],
            context_vars: &VARS,
            code_tools: true, discover: kind == Kind::Chat,
            skills: vec![("slide-deck".into(), "Build a slide deck".into())],
            folders: vec!["/Users/me/Documents".into(), "/Users/me/Reports".into()],
            now: Local.with_ymd_and_hms(2026, 1, 5, 9, 30, 0).unwrap(),
            ..PromptInputs::new(kind, if kind == Kind::Chat { DEFAULT_BASE } else { JOB_BASE })
        }
    }

    #[test]
    fn a_connected_service_says_what_it_covers() {
        let office = ["office_find_customer", "office_get_customer", "office_list_orders", "office_get_order", "office_set_order_status", "office_stock_level"];
        let one = |name: &str, tools: &[&str]| with_topics(&[(name.to_string(), tools.to_vec())]).remove(0);
        assert_eq!(one("Office", &office), "Office (customer, orders, order status, stock level)");
        // Names as real services have them: the service's name twice, verbs run into the next word.
        assert_eq!(one("GDELT", &["gdelt_gdelt_search_articles"]), "GDELT (articles)");
        assert_eq!(one("Enterprise Email", &["enterprise_email_getemail", "enterprise_email_listemails"]), "Enterprise Email (emails)");
        assert_eq!(one("TED", &["ted_searchnotices"]), "TED (notices)");
        assert_eq!(one("Journey", &["journey_journeyresultsbypathfrompathtoqueryviaquery"]), "Journey");

        // Twenty services of 40 tools stay inside the section's budget, and none goes unmentioned.
        let names: Vec<String> = (0..40).map(|i| format!("subject{i}_records")).collect();
        let many: Vec<(String, Vec<&str>)> = (0..20).map(|i| (format!("Service {i}"), names.iter().map(String::as_str).collect())).collect();
        let listed = with_topics(&many);
        assert_eq!(listed.len(), 20);
        assert_eq!(listed[19], "Service 19 (subject0 records, subject1 records, subject2 records, and more)");
        let p = PromptInputs { openapi: vec![], mcp: listed, ..everything(Kind::Chat) };
        let used = crate::ollama::estimate_tokens(&routing(&p));
        assert!(used <= 1000, "{used}");
    }

    /// Every wording change shows up in review as a change to these files. After a deliberate
    /// change: `UPDATE_PROMPTS=1 cargo test --lib standard_prompts`.
    #[test]
    fn the_standard_prompts_match_their_saved_copies() {
        for (file, kind) in [("chat.txt", Kind::Chat), ("job.txt", Kind::Job)] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/prompt").join(file);
            let now = build(&everything(kind));
            if std::env::var_os("UPDATE_PROMPTS").is_some() { std::fs::write(&path, &now).unwrap(); }
            let saved = std::fs::read_to_string(&path).unwrap_or_default().replace("\r\n", "\n");
            assert!(saved == now, "the {file} prompt changed. If you meant to change it, run \
                UPDATE_PROMPTS=1 cargo test --lib standard_prompts\n--- now ---\n{now}");
        }
    }

    /// Two blocks were both headed TOOL ROUTING and disagreed: one preferred connected tools when
    /// the topic matched, the other allowed them only when the service was named. The text about
    /// find_tools then stated the first rule again.
    #[test]
    fn there_is_one_set_of_tool_routing_rules() {
        for kind in [Kind::Chat, Kind::Job] {
            for discover in [false, true] {
                let p = PromptInputs { discover, ..everything(kind) };
                let text = build(&p);
                let rules = text.matches("TOOL ROUTING").count();
                assert_eq!(rules, 1, "{kind:?}, discover {discover}: {rules} sets of routing rules");
                let rest = text.replace(&routing(&p), "").replace(WEB, "");
                assert!(!rest.contains("web_search"), "{kind:?}, discover {discover}: web_search is ranked elsewhere too");
                assert!(!text.contains("only for requests that name"), "the rule that lost is gone");
            }
        }
    }

    #[test]
    fn chat_and_job_prompts_for_one_profile_share_the_core_rules() {
        let text = |kind| build(&PromptInputs { base: "You are a pirate.", discover: false, ..everything(kind) });
        let (chat, job) = (text(Kind::Chat), text(Kind::Job));
        for rule in [CORE_RULES, FILES, WEB, EXACT_FIGURES, &routing(&PromptInputs { discover: false, ..everything(Kind::Chat) })] {
            assert!(chat.contains(rule), "chat lacks {rule}");
            assert!(job.contains(rule), "job lacks {rule}");
        }
    }

    #[test]
    fn a_saved_prompt_does_not_repeat_the_core_rules() {
        let saved = format!("You are Lexi.\n{}\n- My own rule.", OLD_CORE_RULES.join("\n"));
        let text = build(&PromptInputs::new(Kind::Chat, &saved));
        assert!(text.starts_with("You are Lexi.\n- My own rule.\n\nCORE RULES:"), "{text}");
        assert_eq!(text.matches("Work only from the tools actually available").count(), 1);
    }

    /// Only the end of the prompt may differ from one run to the next.
    #[test]
    fn the_time_comes_after_everything_stable() {
        for kind in [Kind::Chat, Kind::Job] {
            let p = everything(kind);
            let later = PromptInputs { now: p.now + chrono::Duration::days(40), ..everything(kind) };
            let (a, b) = (build(&p), build(&later));
            let same = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
            let last = SECTIONS.iter().rfind(|s| s.only == Some(kind)).unwrap();
            assert!(same >= a.len() - (last.text)(&p).len(), "{kind:?} changes at byte {same} of {}", a.len());
        }
    }

    #[test]
    fn every_section_stays_within_its_budget_with_every_feature_on() {
        for kind in [Kind::Chat, Kind::Job] {
            let mut p = everything(kind);
            p.skills = crate::skills::BUILTIN_SKILLS.iter()
                .filter_map(|(id, text)| crate::skills::parse_skill_md(id, text))
                .map(|s| (s.name, s.description)).collect();
            assert!(p.skills.len() > 3);
            let total = crate::ollama::estimate_tokens(&build(&p));
            assert!(total <= TOTAL_BUDGET, "the {kind:?} prompt takes {total} tokens, over {TOTAL_BUDGET}");
            for s in SECTIONS.iter().filter(|s| s.only.is_none_or(|k| k == kind)) {
                let used = crate::ollama::estimate_tokens(&(s.text)(&p));
                assert!(used <= s.budget, "{} takes {used} tokens, over its {}", s.name, s.budget);
            }
        }
    }
}
