# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**LexiChat** — a Tauri 2.x desktop app (React/TypeScript frontend, Rust backend): a local AI chat
and agent, powered by Ollama or any OpenAI-compatible server, with built-in file and web tools,
OpenAPI and SPARQL integrations, MCP servers, scheduled jobs and a wiki.

## Commands

Node is pinned in `.nvmrc`, Rust in `rust-toolchain.toml`. Ollama must be running for real chats.

```bash
npm install
npm run tauri dev       # Full app with HMR (Vite on port 1420)
npm run check           # Everything CI runs: types, ESLint, Clippy, Vitest, cargo test, Playwright
npm run lint            # ESLint + Clippy (-D warnings) only
npm run test            # Vitest       npm run test:rust   # cargo test
npm run test:e2e        # Playwright (first run: npx playwright install chromium)

# One test
cd src-tauri && cargo test --lib <name_substring>      # e.g. cargo test --lib duplicate_artifact
npx vitest run src/test/toolFailure.test.tsx
npx playwright test e2e/app.spec.ts -g "approval"

# Evaluation suite: real models, slow, not part of check (TESTING.md)
npm run eval -- --models qwen3.6:latest

# Release builds — see BUILDING.md (signing, notarization, Linux deps)
npm run tauri build -- --target universal-apple-darwin   # macOS (needs both apple targets)
npm run tauri build                                       # Windows / Linux
```

`npm run check` must pass before committing. A pushed `v*` tag runs it in CI and then builds a
draft release (publish with `gh release edit vX.Y.Z --draft=false`), so never tag unless asked.

## Hard rules

- **Tests never touch real data or the internet.** Under `cargo test`, `dirs_path()`, the wiki,
  usage and image-gen folders are temporary, and web tools point at a closed local port. Use
  `src-tauri/src/test_rig.rs`: `TempDataDir`, `WebAt::local`, `scripted_ollama`, `mock_app_with_state`,
  `stand_in_user` (answers approval prompts). Notifications are recorded, never shown
  (`attention::take_notified`).
- **Tauri IPC:** every command takes one `args` struct — `invoke("command_name", { args: { snake_case_fields } })`.
- **Tool names** are `[a-z0-9_]`, no leading/trailing `_`, max 64 chars. Built-ins have no prefix;
  OpenAPI and MCP tools are prefixed with their sanitized service/server name
  (`openapi::tool_prefix`, `openapi::sanitize_tool_name`).
- **CSP:** `dangerousDisableAssetCspModification: ["script-src"]` in `tauri.conf.json` is
  load-bearing — without it every artifact script silently fails. It is safe only because `src/`
  never renders raw HTML (no `dangerouslySetInnerHTML`, no `innerHTML =`). Adding raw-HTML
  rendering opens an XSS-to-IPC path. Read `docs/csp-and-artifacts.md` before touching either.
- **Keys:** a dev build keeps its keys in its own keychain entry ("LexiChat Dev"), never the installed
  app's. It still shares the data folder (chats, jobs, wiki) with the installed app.
- **Keep the agent loop's guards** and the comments explaining them; each records a real failure.
  They live in `ollama.rs`: `CallGuards` (per-call, two ordered lists), `TurnBudget`, `RepeatedCalls`.
- **Lint baselines** (`eslint.config.js`, `[lints]` in `src-tauri/Cargo.toml`) list rules that
  already failed. Fix and remove entries; never add new ones to silence fresh code.
- **Version bumps** touch six files (`package.json`, `package-lock.json` ×2, `src-tauri/Cargo.toml`,
  the `lexichat` entry only in `Cargo.lock`, `src/App.tsx` ×2, `website/index.html`).

## Key facts

Built-in tools: `list_files`, `read_file`, `get_file_info`, `search_files`, `search_in_files`, `list_directory_tree`, `write_file`, `create_directory`, `move_file`, `delete_file`, `find_old_files`, `web_search`, `compose_email`, `fetch_webpage`, `get_current_datetime`, `run_python`, `create_artifact`, `create_report`, `generate_image`

- Each is one entry in `tools::registry::BUILTIN_TOOLS` (schema, label, risk, timeout, handler), as
  are the `wiki_*` tools. The chat, the panels (`src/builtinTools.ts`), jobs, the dispatcher and the
  approval policy all read it: never list tools anywhere else. `claudeMdFacts.test.ts` checks this list.
- The agent loop (`ollama::agent_loop`) runs 12 steps by default (`default_max_steps`; 0 = no
  limit), with turn-level tool-call and wall-clock budgets on top.
- `agent_loop(setup, run, mode, app)`: `AgentSetup` (model, tools, limits; `AgentSetup::basic`
  gives defaults), `run::RunContext` (one run's conversation handle, cancel token, pending
  images/artifacts/email draft, tokens, code-mode access) and `run::RunMode` (`Chat` or
  `Job(grants)`). Anything a run produces belongs on its `RunContext`, never on `AppState`:
  chats and jobs run at the same time. Chats go through `lib::chat_turn`, jobs `jobs::execute_job`.
- Every system prompt is built in `prompt.rs` from named sections with token budgets; the loop and
  the frontend add nothing. After a deliberate wording change, refresh the saved copies with
  `UPDATE_PROMPTS=1 cargo test --lib standard_prompts` and read the diff.
- Each run is journalled (`journal.rs`) and can be replayed offline; see `docs/architecture.md`. In the
  agent loop, call the model through `ask_model` and note new outside inputs on `run.journal`.
- Tool results are labelled failed/ok by `ollama::classify_tool_result` (kinds shown via
  `src/toolOutcome.ts`); approval prompts go through `ollama::seek_approval` and
  `attention::prompt_waiting` (Dock badge, tray icon, notification).
- The MCP client speaks MCP `2025-06-18` (stdio and HTTP, JSON or SSE responses).
- Tools live once in a global registry (`settings.toolRegistry`); profiles hold enabled IDs.
  On profile switch `syncServers()` pushes only the active profile's enabled subset to Rust.
- Scheduled jobs (`jobs.rs`) run in isolated conversations and can opt in to `run_python`
  with `allow_code_exec`; otherwise code execution is refused.
- A job's steps are `text` or `tool` (instructions for the model, compiled into one prompt by
  `jobs::compile_steps`) or `fixed`: a tool call with JSON arguments that LexiChat makes itself,
  without the model (`job_steps.rs`). Fixed arguments may hold placeholders (`{{today}}`,
  `{{stepN}}`, `{{stepN.json.path}}`), checked by `save_job`. A job with a fixed step runs its steps
  in order: fixed calls through the agent loop's dispatch under the job's grants, and each run of
  model steps as its own agent loop. A job without fixed steps runs exactly as before. A step job
  that names tools connects only the MCP servers those tools come from (by name prefix).
- Settings live in `localStorage`; jobs, runs, chats, skills and allowed folders live in the
  data folder (`lib.rs dirs_path()`).

## Where to read more

- `docs/architecture.md` — layout, data flows, profile scoping, auth, jobs, persistence,
  backend events, and the non-obvious behaviours (malformed tool-call retry, result offload,
  read cache, per-step tool selection, strict-server history repair)
- `docs/csp-and-artifacts.md` — the CSP, map-tile exception, bundled Leaflet/Mermaid, and how to
  diagnose a blank artifact
- `TESTING.md` — test layers, mock seams, the shared rig
- `BUILDING.md` — platform dependencies, signing, CI/CD
- Harness improvement plan: kept locally in `lexichat-harness-plan/docs/harness-plan/` (not committed)
