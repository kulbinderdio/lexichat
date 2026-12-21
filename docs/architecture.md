# Architecture

Detail moved out of `CLAUDE.md`. Line numbers drift; find code by function name.

## Layout

```
src/                        React/TypeScript frontend
  App.tsx                   Main chat UI, message state, model/profile selection, Tauri event listeners
  AdminPanel.tsx            All settings: profiles, tools, OpenAPI specs, MCP servers, auth, sandbox
  DebugPanel.tsx            Real-time agentic trace viewer (steps, tool calls, durations)
  App.css                   All styling

src-tauri/src/
  lib.rs                    Tauri command handlers, AppState, OAuth2 auth-code flow, data folder (dirs_path)
  ollama.rs                 Ollama / OpenAI-compatible chat, streaming, agent loop, tool dispatch routing
  tools.rs                  Built-in tools: file access and its sandbox, web search/fetch
  prompt.rs                 Every system prompt, chat and job, built from named sections
  journal.rs                A replayable record of every run
  tools/registry.rs         Every built-in tool defined once: schema, label, risk, time limit, handler
  openapi.rs                OpenAPI 3.0 spec parsing → tool generation, HTTP execution with auth
  mcp.rs                    MCP client (protocol 2025-06-18) — stdio and HTTP transports, JSON-RPC
  jobs.rs                   Scheduled jobs: schedule logic, execute_job, the scheduler tick
  test_rig.rs               Test-only: temp data folder, local web addresses, scripted model, mock app
```

## Chat → agent loop

1. `App.tsx send()` collects message + attachments + enabled tools → `invoke("send_message", { args: {...} })`
   - It sends only the profile's own prompt and context variables. `prompt.rs` builds the system prompt for chats and jobs alike from named sections (who it is for, when it applies, a token budget), stable text first and the date last so the model server's prompt cache survives. One section, `routing`, ranks the tools. Any wording change shows up in `src-tauri/src/prompt/*.txt`; refresh them with `UPDATE_PROMPTS=1 cargo test --lib standard_prompts`.
2. `lib.rs send_message` (body in `chat_turn`) base64-encodes images, gathers all active tool schemas, makes a `RunContext` for the turn → calls `ollama::agent_loop(setup, run, mode, app)`
3. `ollama::agent_loop` runs up to the profile's step limit (12 by default, `default_max_steps`; 0 = no limit, loop guards still stop runaways): streams the response via `agent-token` events, detects tool calls, dispatches them, appends results, loops
4. `dispatch_tool()` routes by name: built-ins first, then OpenAPI tools, then MCP tools
5. Frontend listeners in `App.tsx` handle `agent-token`, `agent-tool-call`, `agent-tool-result`, `agent-done`

### Per-run state (`run.rs`)

- `agent_loop` takes four things: an `AgentSetup` (model, prompt, tools, connectors, folders, limits; `AgentSetup::basic` gives the defaults), a `RunContext`, a `RunMode` and the app handle.
- `RunContext` is one run's own state: its conversation handle, cancel token, what its tool calls left to show (tool UI, images, image note, artifact), its drafted email, token and image counts, and code-mode access (`code`). Nothing a run produces sits on `AppState`, so a job's chart, draft email or tokens never reach a chat.
- `AppState.conversation` holds the current chat's conversation *handle*. New chat and opening a saved chat swap in a fresh one (`replace_chat`); a reply still finishing keeps writing to the old one. `chat_run` is the latest chat run (its tokens go to the usage record).
- `RunMode` is `Chat` or `Job(grants)` and names what differs: `shows_progress`, `unattended` (nudge a stalled model; no verify pass; a script waits with a timeout), `has_chat_folder`, and `asker` (the user, or the job's grants).
- `run_python` requests carry the run's id (`runs`, a registry of live runs); the webview sends it back with each `call_tool_from_code`, so a script uses its own run's permissions. With no id, the current chat run is used.

### The loop's steps and guards

- Before the loop: `prepare_workspace` (working folders, and every path `run_python` may reach).
- Top of each step: Stop, then `TurnBudget::spent` (total tool calls, wall clock, calls after an artifact).
- After the model asks for tools: `RepeatedCalls::record` (the same tool-call set again, in a row or apart: nudge, then force an answer).
- Before each call: `GUARDS_BEFORE_META_TOOLS` (`not_given_to_this_run`), then `answer_meta_tool` (`find_tools`, `use_skill`), then `GUARDS_AFTER_META_TOOLS` (`duplicate_artifact`, `repeated_python_code`, `tool_called_too_often`). A guard returns a `Refusal`: the note the model reads instead of a result, and what the chat shows. Each guard's comment records the failure it was added for. A tool over its cap, or whose server refused two connections (`note_unreachable`), is *withdrawn*: no longer offered to the model or returned by `find_tools` for the rest of the turn.
- `find_tools` (`search_tools`) loads a service whole when the query has a word of its name (whole words, endings ignored, so "OS" and "TfL" work and "and" does not find "Land Registry"). Other tools are ranked on name, then description. `STOPWORDS` are ignored; `GENERIC` words ("list", "data", "api") name no service and only break ties.
- After each call, `CallGuards::note_call` decides whether it counts toward that tool's cap. New arguments that worked and brought a result not seen before are progress and don't count; repeats, failures and answers already seen do. The web tools count every call. A tool that reaches its cap is withdrawn at once, with a note. `TurnBudget` still counts everything, and is checked for each call as well as each step, since one reply can ask for any number of calls.
- A run that reaches the step, call or time limit gets one last request without tools (`ensure_final_answer`), with at least two minutes for it. Jobs too.
- **Limits per model** (`ollama::ModelLimits`, `src/modelLimits.ts`): kept in `servers[].modelLimits[model]`, set in Admin → Models, sent as `send_message.model_limits` and copied into a job (`model_limits`) when it is saved. The loop puts them over the profile's values; anything unset keeps today's. For context size and reasoning, a choice in the chat's or profile's own settings comes first (`chosenContextSize`); jobs take reasoning only from the model.

## Tool name sanitization & prefixing

All tool names must be `[a-z0-9_]`, no leading/trailing underscores, max 64 chars (Ollama limit).
- **Built-in tools**: no prefix (`read_file`, `list_files`, `web_search`, etc.)
- **OpenAPI tools**: `{service_prefix}_{operation_id}` — prefix is the lowercased service name with " API"/" server" stripped and spaces → underscores. e.g. "Google Drive API" → `google_drive_`
- **MCP tools**: `{server_name_prefix}_{raw_tool_name}` — same sanitization applied to the server name

`openapi::tool_prefix()` and `openapi::sanitize_tool_name()` are shared by `openapi.rs` and `mcp.rs`.

## OpenAPI spec registration

1. User pastes spec JSON + base URL + auth in AdminPanel → `invoke("register_openapi_spec")`. The frontend also adds it to the global `toolRegistry.openapiSpecs` (see Profile scoping); the spec is not owned by a profile.
2. `openapi::parse_spec()` iterates `paths`, generates one tool per HTTP operation with a prefixed/sanitized name and a JSON schema from parameters + request body. **`base_url` is applied to every operation** (`execute` does `format!("{base}{path}")`); per-operation `servers` in the spec are ignored — so one spec = one host.
3. `AppState.openapi_specs` holds `RegisteredSpec { id, title, base_url, auth, tools }` — but only the **active profile's enabled subset**, (re)pushed by `syncServers()` → `set_openapi_specs()` on each profile switch.
4. At execution, `openapi::execute()` substitutes path params, appends query params, applies auth, returns JSON.
5. Before sending, args are coerced then checked against the tool schema (`mcp::validate_args_against_schema`, also used for MCP calls); a violation returns an `Error: invalid arguments …` result and no request is made. Fails open on uncompilable schemas and nulls.
6. A spec's optional `response_exclude` list (Admin → OpenAPI → "Drop response fields") is applied to every JSON response by `openapi::drop_response_fields` before it reaches the model or an offload file: bare key = any depth, dotted path = that path only (arrays stepped through).

## MCP server connection

1. User enters name + command (shell path) or HTTP URL + env vars + auth → `invoke("add_mcp_server")`
2. `MCPConnection::connect()`: spawns the process (stdio) or connects over HTTP; sends `initialize` (protocol `2025-06-18`) → `notifications/initialized` → `tools/list`
3. Tools are stored with both `raw_name` (sent to the server) and `name` (prefixed, used by the model)
4. `call_tool()` looks up `raw_name` from the prefixed `name` before sending JSON-RPC `tools/call`
5. A stdio server's output is read by one background task per server (`spawn_reader`), which hands each reply to the caller waiting for its id. No caller reads the pipe, so a call can time out or be stopped without corrupting the next reply. When the output ends, every waiting call gets the stderr tail and exit status.
6. `MCPConnection` is a cheap handle (`Arc` transport and tools). Callers clone it out of `mcp_connections` and release the map before calling, so one stuck server doesn't block the others. Every request waits at most the server's `call_timeout_secs` (default 120 s, `net::CALL_SECS`), including the handshake, and the error names the server and the limit.

## Profile scoping (registry model)

Tools are **not** copied per profile. They live once in a global registry —
`settings.toolRegistry` in `App.tsx` with `{ openapiSpecs, mcpServers, sparqlEndpoints }` —
and each profile only holds **enabled-ID references**: `enabledOpenapiSpecIds`,
`enabledMcpServerIds`, `enabledSparqlEndpointIds`, plus `enabledTools` (a built-in-tool
on/off map). Registering a spec/server (the OpenAPI/MCP/SPARQL tabs edit the global registry)
auto-enables it for the *active* profile; the per-profile enable checkboxes live in the
**profile editor** (Profiles tab), not the tool tabs. Legacy per-profile `openapiSpecs`/
`mcpServers` arrays are migrated to `enabled*Ids` on load (`loadSettings` in `App.tsx`).

On profile switch, `syncServers()`:
1. Filters the registry down to the active profile's enabled (and not-`enabled:false`) IDs, then pushes that subset to the Rust backend via `set_mcp_servers()` (drops old connections, connects new), `set_openapi_specs()`, and `set_sparql_endpoints()`. So `AppState` holds only the active profile's enabled tools.
2. MCP is *additionally* filtered at call time: `send_message` receives `enabled_mcp_server_ids` and narrows again inside `dispatch`.
3. The model is set to the profile's model only if that model exists in the fetched Ollama models list.
4. Conversation history is reset.

## Auth system (`mcp.rs`)

`AuthConfig` is an internally-tagged serde enum (`#[serde(tag = "type")]`) with variants: `none`, `bearer`, `apikey`, `basic`, `oauth2`. All variant names are lowercase (explicit `#[serde(rename)]` on each variant).

- `apply()` — sync, handles all types except OAuth2
- `apply_async()` — async, fetches the OAuth2 token then applies
- OAuth2 supports: a stored access_token (from the browser auth-code flow) with client-credentials fallback
- OAuth2 browser flow: the `oauth2_authorize` Tauri command binds a loopback TCP listener on a random port, opens the browser, waits for the callback, exchanges the code for tokens

## Scheduled jobs (`jobs.rs`)

- `spawn_scheduler` ticks every 30 s and starts each due job once (`in_flight` guard); `run_scheduled_job` runs one (the scheduler and "Run now" both use it): `execute_job`, record the `JobRun`, stamp `last_run_at`, emit `job-run-done`.
- `agent_loop` returns a `RunOutcome`: `completed`, `out_of_budget{limit}` (steps, tool calls, time, tool calls after the artifact), `cancelled`, `blocked{reason}` (a call refused for want of permission, the model repeating itself or a tool call) or, for an `Err`, `failed{error}`. `stream_chat` reports why it cut a response short. The run stores it as `JobRun.outcome` and `jobs::status_of` maps it to `status`: only `completed` is `Success`. `outcome` is optional so `job_runs.json` from older versions still loads (`load_runs` returns an empty list on any parse error).
- Before the first model call, a profile job parses every API spec (`load_job_specs`) and connects every MCP server in its snapshot; if one fails, the run fails and names it (harness item 10).
- Every job runs with a context size (`job_num_ctx`: the job's own, else the profile's snapshotted at save, else 32768), passed as `num_ctx`, so `fit_wire_to_context` trims old tool results and the system prompt is never cut by the server.
- A job's written reply ends the run unless it reads as an announced next step (`looks_like_continuation`) or ends on a structured step's "Step N complete" note (`ends_with_step_note`); those get up to `MAX_JOB_NUDGES` nudges that let the model either call the next tool or give its final report. The saved report is `job_report`: the longest reply after the last tool result, so a short sign-off never replaces it. If the report can't be saved to the job's output file, the run fails.
- Each job runs in its own conversation and `RunContext`, never `AppState::conversation`. With a `profile_context` it builds isolated OpenAPI specs and MCP connections, dropped after the run.
- **Memory between runs** (`job_memory.rs`, opt-in per job with `remember`): the run's prompt ends with when the last run started, how it ended, and the notes an earlier run saved, labelled as data. The model replaces them with `save_job_memory` (4,000 characters), a tool only such jobs get; like `find_tools` it is answered by the loop and is not in `BUILTIN_TOOLS`. The notes wait on `RunContext::job_notes` and are written to `job-memory/<job id>.json` only when the outcome is `completed`, finish conditions included. They go with the job, or with Clear memory in its form.
- A job may opt in to `run_python` with `allow_code_exec`; otherwise code execution is refused, because a background job cannot answer the interactive approval.
- Likewise a job may opt in to risky changes with `allow_changes` (deletes, overwrites, moves, API writes, untrusted MCP tools); without it they are refused at once with the reason, never parked waiting for an answer.

## Run journals (`journal.rs`)

Every chat reply and job run appends one JSON line per event (start, step, request summary, reply, call, approval, result, end) to its own file in `journals/<chat id>/` or `journals/job-<id>/`. On by default; the switch is the file `journals-off` in the data folder, read in Rust because jobs run before the window loads.

- Secrets come out before a line is written (`scrub`): every value the keychain gave this session, connector keys, fields named like a secret, and text shaped like a key. Images are left out.
- Journals go with their chat, job or cleared run history, after 14 days, or oldest first past 200 MB.
- `journal::replay` runs a journal through today's `agent_loop`. Model replies, tool results, approvals and the clock come from the file; guards, limits, nudges and selection are worked out afresh and compared. Nothing is contacted. To look into a bug: `LEXICHAT_REPLAY=/path/to/run.jsonl cargo test --lib replay_a_file -- --ignored --nocapture`.
- Anything new the loop takes from outside must go through `run.journal`, or replay will reach for the real thing. `ask_model` is the way to call the model from the loop.

## State persistence

- All settings live in `localStorage` via `saveSettings()` / `loadSettings()` in `App.tsx`. Tool definitions (OpenAPI specs, MCP servers, SPARQL endpoints) live once in the global `toolRegistry`; profiles reference them by ID, not by copy.
- The data folder is `lib.rs dirs_path()`: `<data_local_dir>/lexichat` (on macOS `~/Library/Application Support/lexichat`). It holds `allowed_dirs.json`, `scheduled_jobs.json`, `job_runs.json`, `conversations/`, `journals/`, `skills/`, `wiki-index.json`. The wiki is `<data_local_dir>/lexichat/wiki` (its `log.md` and `index.md` are kept by `wiki.rs`, not the model: each change is logged once, and a page the index doesn't mention gets one line added at the end; each page ends with a dated "Sources (kept by LexiChat)" record the tools never let the model change; deleted pages go to the hidden `.deleted/` folder with the index lines that linked to them, and the Memory Map restores them); usage and image-gen files are under `dirs::data_dir()` (the same folder except on Windows). Under `cargo test` all of these are temporary folders (`test_rig`).
- OAuth2 tokens are stored in the `AuthConfig` within the profile in localStorage.
- Saved files are crash-safe (`store.rs`). `write_atomic` writes `<name>.tmp`, flushes it to disk, keeps the previous version as `<name>.bak` (history index, jobs, run log) and renames into place; conversation files and the wiki index are atomic without a backup. `load_json` treats a missing file as a first run, moves a damaged one aside as `<name>.damaged-<time>`, loads the backup instead and queues a notice the chat shows (`take_storage_notices`, read when the history list loads). `store::lock(path)` is held across each load-change-save on the history index, the jobs file and the run log, so the scheduler and "Run now" can't drop each other's run records.

## Built-in tools (`tools.rs`)

`tools::registry::BUILTIN_TOOLS` defines every built-in once: what the model reads, its label, risk level, time limit, whether it is safe to repeat, whether jobs may have it, and its handler. `list_builtin_tools` serves it to the frontend (`src/builtinTools.ts`, which also decides what a chat is sent). `dispatch_builtin` and `dispatch_tool` run the entry's handler, and `policy.rs` reads its risk: a test checks that the policy asks for exactly the tools marked `Approve`. Jobs get the same schemas, except `run_python`, whose chat text would mislead a job. The wiki tools share one switch. (`CLAUDE.md` mirrors the list, checked by `src/test/claudeMdFacts.test.ts`.)

All file tools enforce the sandbox: `check_path()` canonicalizes the path and verifies it starts with an allowed directory. Images are blocked from `read_file` — users must attach them via the UI.

Tool results are capped at the profile's tool-result limit (see "Oversized tool-result offload" below).

## Frontend ↔ backend events

The backend emits via `app.emit()`; the frontend listens via Tauri `listen()` in `useEffect`:

| Event | Payload | Purpose |
|-------|---------|---------|
| `agent-token` | `{ delta }` | Streamed text chunk |
| `agent-tool-call` | `{ name, args_pretty }` | Tool invocation started |
| `agent-tool-result` | `{ name, result }` | Tool result (truncated) |
| `debug-step-start` | `{ step, tools }` | DebugPanel: step began |
| `debug-step-done` | `{ step, text, duration_ms }` | DebugPanel: step complete |
| `debug-run-done` | `{ total_ms, error? }` | DebugPanel: run complete |
| `agent-retry` | `{ step, attempt, error }` | Step is being re-sampled after an unparseable tool call; the frontend drops the failed attempt's partial text |
| `agent-done` | `{ error? }` | Agent loop finished |
| `job-run-done` | `JobRun` | A scheduled job finished |

## Non-obvious behaviours

- **Empty response nudging**: if the model returns empty text with no tool calls, the agent sends a follow-up nudge once to prompt a response.
- **Malformed tool-call retry**: models that emit XML-dialect tool calls (`<function=x><parameter=y>`, e.g. Qwen) sometimes drop a closing tag, and Ollama rejects the whole response with a Go parser error (`XML syntax error … element <parameter> closed by </function>`). This is a sampling slip, not a real failure, so `agent_loop` re-samples the step up to `MALFORMED_TOOL_CALL_RETRIES` (4) times before surfacing the error — otherwise one bad sample kills a run that had already done its work. Measured: `qwen3.6` fails this way in ~38% of samples once the tool list is large (39 tools), while qwen3.8 / glm-4.7-flash / gemma4 never did — so it is a per-model Ollama template fault, and switching model is the real fix.
- **Strict OpenAI-compatible servers**: `to_openai_messages` repairs history on the way out — a surplus tool result is dropped and an unanswered call gets a placeholder result — because such servers reject any tool call not followed immediately by exactly one result.
- **HTTP error surfacing**: `stream_chat` checks `resp.status().is_success()` and scans stream lines for `{"error":...}` — errors are returned as `Err(String)` so they surface in chat rather than silently dropping.
- **Model not found**: a profile's stored model is only applied if it exists in the current Ollama models list (prevents stale model names overriding the UI selection).
- **MCP HTTP transport**: supports both plain JSON and SSE (`text/event-stream`) responses for JSON-RPC.
- **OpenAPI `operationId` missing**: if an operation has no `operationId`, one is synthesised from HTTP method + path.
- **Oversized tool-result offload** (`ollama::offload_tool_result`): a tool result larger than the per-profile limit is truncated for the model's context, but when code execution is available the **full** result is also written to a file under a temp dir (`lexichat-tool-results/`), and the truncation marker tells the model the path and to use `run_python` to process it. `run_python` gets read access via `dispatch_paths` (sandbox_paths + that dir). This lets the model count/aggregate large API responses (e.g. hundreds of police-crime records) exactly instead of guessing from a truncated slice. Runs without code access — including jobs that have not opted in with `allow_code_exec` — get plain truncation (`cap_tool_result`).
- **Long chats** (`ollama::prepare_wire`, `compaction.rs`): each request is made to fit `num_ctx` in stages. Tool results repeated later are dropped, then old results shortened (`fit_wire_to_context`), and only if the request is still over three quarters of the context is the older part summarised by the model. The summary is `History::summary`, beside the messages and never in them; `compaction::view` swaps it in for the copy that is sent, in a user message labelled as information, with the current request kept word for word. It is saved with the chat, and dropped if an edit cuts back into what it covers. A cut never lands between a tool call and its results. File names are picked out by code, as small models lose them. If summarising fails, older messages are left out for that run only (`RunContext::stopgap`). The chat shows a marker (`agent-summary`) that opens to the summary. With no `num_ctx` nothing is trimmed or summarised.
- **The run's checklist** (`task_plan.rs`): once a turn has called a tool, the model is offered `update_plan`, a short list of steps with pending / in_progress / completed. Like `find_tools` it is answered by the loop, is not in `BUILTIN_TOOLS` and is not counted against the turn's tool calls. The list is held on `RunContext::plan`, shown in the chat as it changes (`agent-plan`), and added to the end of every request after trimming and summarising, so neither loses it. A chat run that ends any way but `completed` sends it once more with `stopped`, and the chat marks the steps not done.
- **Forced final answer** (`ensure_final_answer`): when a run ends without having written anything (a limit, the repeat breaker, the end of the steps), one tool-free completion is forced. It is trimmed to `num_ctx`, honours Stop and the turn deadline (with at least `FINAL_ANSWER_GRACE_SECS` of its own), and the answer is saved to the conversation after its user-role request, so the next message's history has it and stays user → assistant. Stop before any text removes the request.
- **Verification steps**: `verify_before_done` gets `VERIFY_EXTRA_STEPS` beyond `max_steps`, usable only once verification starts, so a good answer on the last step isn't followed by the step-limit error.
- **Outside-call limits** (`net.rs`, harness item 12): API and SPARQL requests use `net::client()` (10 s to connect) and `net::send` (120 s per attempt). A safe read (GET/HEAD/OPTIONS, or a SPARQL query without an update keyword) is retried up to 2 times on a timeout, 429, 502, 503 or 504, after 0.5 s then 1 s, or `Retry-After` when it is 30 s or less. A write is sent once. Tests shorten the limit with the `net::CALL_SECS_OVERRIDE` task-local.
- **Stop during a tool call**: `agent_loop` races every dispatch against the run's cancel token (`stop_pressed`); the abandoned call is closed out as cancelled by `close_unanswered_tool_calls`.
- **Failed tool calls**: `ollama::classify_tool_result` reads a result's first line (inside any untrusted-content label) and returns `failed` plus a kind (`tool_error`, `refused`, `unanswered`, `cancelled`, `network`, `http_error`, `blocked`, `needs_javascript`, `unknown_tool`, `bad_arguments`). It is sent on `agent-tool-result` and stored on job trace tool calls, and the chat, debug panel and job trace show the call as failed (`src/toolOutcome.ts`). An MCP result with `isError` becomes an `Error:` result naming the server; a call that fails on LexiChat's side (no reply in time, unreachable, HTTP error, bad arguments) carries `ToolCallResult.failure_kind` and becomes `Error (kind): …` instead, so the server isn't blamed for LexiChat giving up. An approval prompt nobody answers is `unanswered` ("Nobody answered…"), not `refused`; Stop while it waits is `cancelled`. `fetch_webpage` failures are `blocked`, `needs_javascript`, `http_error` or `network`. A failed result from outside gets an `Error (kind): …` line above its untrusted label, so the model reads the failure first.
- **Job finish conditions**: `ScheduledJob.finish_conditions` (`file_written`, `min_rows`, `report_not_empty`; paths may hold `{date}`) are checked by `jobs::check_finish_conditions` after a run that otherwise completed; a failure turns it into `Failed` naming every unmet condition. A file counts as written if modified no earlier than 2 s before the run started (coarse file-system clocks). Rows are CSV/TSV records after the header (quotes followed, so a quoted line break isn't a row), JSON list items, or non-blank text lines; .xlsx/.pdf/.docx can't be counted. The job designer suggests conditions (always `report_not_empty` when there's an output file), dropping ones it can't read and warning on paths outside the sandbox; the drafted job is never enabled, so the user confirms them in the form.
- **Web reader fallback (opt-in)**: `fetch_webpage` retries a blocked (401/403/429/451) or near-empty page through Jina Reader (`r.jina.ai`) only when `tools::WebOptions.reader_fallback` is on; otherwise it returns a "Could not fetch/read …" failure naming the setting. The setting (`settings.webReaderFallback`, Settings → Tools) is sent with each chat (`web_reader_fallback`), kept in the run's `RunContext.code.web` for code mode, and snapshotted into a job's `profile_context.web_reader_fallback` (absent = off). A bare number passed where `WebOptions` is expected means the search result count with the fallback off.
- **Unreadable tool arguments**: OpenAI-style arguments that aren't JSON are answered with an `Error (bad_arguments)` result; the tool is not run. Empty arguments are `{}` and run.
- **Streams and non-English text**: `stream_chat` buffers raw bytes and decodes whole lines, so a network chunk that splits a character loses nothing. Web page text is cut at 6,000 bytes on a character boundary (`tools::truncate_page`).
- **Per-run read cache** (`agent_loop`, `cache_effect`/`read_cache_key`): successful (`HTTP 2xx`) OpenAPI GET and SPARQL query results are cached for the rest of the run, keyed by tool + key-sorted args; a repeat call is served from it with a "reused, not re-fetched" note appended (after cap/offload, so offload files stay raw JSON). Any OpenAPI write clears it, and so does the start of the verification pass, so verification re-reads its sources. Not shared across turns, and not used by code-mode `call_tool` (`call_one_tool`). The loop breaker still stops a third identical call regardless.
- **Prompts waiting for the user** (`attention.rs`): an approval or key prompt holds an `attention::Waiting` guard while it waits. It counts in `AppState.waiting_prompts`, which drives the Dock badge and the menu-bar icon (amber dot, count beside it, tooltip, "Review request…" menu item). When the prompt opens with the window not in front, the Dock bounces once (taskbar flashes on Windows) and, unless `settings.promptNotifications` is false (`set_prompt_notifications`), a system notification shows the prompt's title — never its arguments. Dropping the guard (answered, timed out, stopped) clears everything. Tests read `attention::take_notified()` instead of showing notifications.
- **Approvals** (`policy.rs`, `ollama::seek_approval`): every call passes through `dispatch_tool`, which asks the policy first — so calls a script makes through `call_tool()` are covered too. Reads and new files run freely; deleting, overwriting or moving a file, `wiki_delete`, OpenAPI writes (not GET/HEAD/OPTIONS, nor a POST whose path the user ticked "Only reads data" for, in `read_only_paths`; jobs hold the marks as they were when saved), each `run_python` script, and MCP tools on servers the user has not marked trusted ask. A trusted server's tools run unless it marks one `destructiveHint`; a `readOnlyHint` from an untrusted server counts for nothing. The prompt (`agent-permission-request`, answered by `respond_permission`) is built from the resolved arguments — real path, request URL, decoded email recipient, server address — never the model's words. Prompts are keyed by id (`AppState.pending_approvals`), wait at most 300 s, end on Stop (`agent-permission-closed`), and no answer is a refusal. "Allow for this session" remembers one exact action (`ApprovalRequest::key`) in memory only. The "Run every Python script without asking" setting (`code_exec_unlocked`) skips only the script prompt. Jobs never prompt: see `allow_code_exec` / `allow_changes`, and `allowed_actions` (`policy::Allowed`), which grants single API/MCP tools or the overwriting of single files without the wider switch.
- **Undo for file changes** (`snapshots.rs`): before `write_file` overwrites a file (any format) or `move_file` lands on one, the original is copied to `<data>/snapshots/<id>/` — never beside it — and the change is refused if the copy fails. Moves are recorded even onto an empty spot, so they can be reversed. The result ends with `[undo id: …]`, which `ToolResultRow` turns into an Undo button (`undo_file_change`). Snapshots are pruned at 30 days or 500 MB total, oldest first. `delete_file` sends files to the system bin (`trash` crate) and never deletes permanently; where there is no bin it refuses. Under test the "bin" is `<data>/test-bin`. Job `output_file` writes (`save_document`) are not snapshotted.
- **Secrets in the keychain** (`secrets.rs`, `src/secrets.ts`): API keys (`apiKey`/`api_key`), auth secrets (bearer, API-key value, basic password, OAuth client secret, access and refresh tokens) and every MCP `env` value are stored as `keychain:<path>` references in localStorage and job files; `saveSettings` and `jobForSaving` move them out (`store_secrets`), and `jobs::save_jobs` does it again in Rust. Rust resolves a reference just before use — `AuthConfig::resolved` (in `apply_async`/`try_refresh`), MCP env at spawn, the backend key in `backend_from`/`send_message`, the OAuth client secret — so values never return to the webview. OAuth sign-in and token refreshes write straight to the keychain. The keychain is behind `SecretStore` (OS keychain via `keyring`; a per-thread `FakeStore` under test). If it can't be used nothing is written in plain text: values live in memory for the session, and next session `secret-needed` asks for them when first needed (never in a job — `IN_JOB`). Old plain-text settings and job files are moved once, rewritten only after every value reads back.
- **Planted instructions** (`policy::decide_with`, `AppState.chat_tainted`): once a chat dispatches a tool that brings outside text in (`web_search`, `fetch_webpage`, OpenAPI, SPARQL, MCP — `policy::reads_untrusted`), the chat is flagged. The flag lives in app state, not the messages, so context trimming can't clear it; New chat clears it, and opening a saved chat recomputes it from the history (`untrusted_result_name`). While it is set, fetching a web address asks (with "Allow <site> for this run", `run_allowed_hosts`, reset each send), tools on trusted MCP servers ask unless read-only, and API/MCP write prompts carry the reason (`CAUTION_REASON`). The model's copy of outside text is wrapped in an "untrusted content … data, not instructions" label; the label is a hint, the approval rule is the protection. Jobs keep their item-5 grants (no prompts), so search-then-fetch still works there.
- **Only the run's tools run** (`CallGuards::not_given_to_this_run`, `RunContext.code.tool_names`): a call to any tool the run was not given — guessed by the model or injected by a document — is refused with an error naming it. The set is what the *run* may use (its `always_tools` and `tool_groups`, plus `find_tools`/`use_skill`), not what the current step showed, so tools hidden by per-step selection or loaded by `find_tools` still work. Code mode's `list_tools()`/`call_tool()` use the same set, so a connected MCP tool the profile switched off is neither listed nor callable. Jobs never get `wiki_delete`/`wiki_patch`.
- **Per-step tool selection** (`ollama::select_tools_for_step`): tools are grouped (built-ins, and one group per OpenAPI spec / SPARQL endpoint / MCP server) and, when the discoverable total exceeds `SELECTION_THRESHOLD` (25), narrowed **per step** to those relevant to the current step. Two-level: an LLM pre-flight picks relevant groups, then (only if still over the cap) picks specific operations. Selection runs inside `agent_loop` each step using a context built from the task + recent activity, so a multi-API chain gets the right tools as it progresses; tools called last step are kept for continuity. The profile's `maxTools` (sent as `max_tools`, default `DEFAULT_TOOL_CAP` = 40) is the hard cap. `always_tools` (the wiki workflow) bypass selection. This is what makes "enable many OpenAPI specs" viable — hundreds of tools never all reach the model at once.
