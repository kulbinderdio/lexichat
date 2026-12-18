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

# Release builds — see BUILDING.md (signing, notarization, Linux deps)
npm run tauri build -- --target universal-apple-darwin   # macOS (needs both apple targets)
npm run tauri build                                       # Windows / Linux
```

`npm run check` must pass before committing. A pushed `v*` tag runs it in CI and then builds a
draft release, so never tag unless asked.

## Hard rules

- **Tests never touch real data or the internet.** Under `cargo test`, `dirs_path()`, the wiki,
  usage and image-gen folders are temporary, and web tools point at a closed local port. Use
  `src-tauri/src/test_rig.rs`: `TempDataDir`, `WebAt::local`, `scripted_ollama`, `mock_app_with_state`.
- **Tauri IPC:** every command takes one `args` struct — `invoke("command_name", { args: { snake_case_fields } })`.
- **Tool names** are `[a-z0-9_]`, no leading/trailing `_`, max 64 chars. Built-ins have no prefix;
  OpenAPI and MCP tools are prefixed with their sanitized service/server name
  (`openapi::tool_prefix`, `openapi::sanitize_tool_name`).
- **CSP:** `dangerousDisableAssetCspModification: ["script-src"]` in `tauri.conf.json` is
  load-bearing — without it every artifact script silently fails. It is safe only because `src/`
  never renders raw HTML (no `dangerouslySetInnerHTML`, no `innerHTML =`). Adding raw-HTML
  rendering opens an XSS-to-IPC path. Read `docs/csp-and-artifacts.md` before touching either.
- **Keep the agent loop's guards** and the comments explaining them; each records a real failure.
- **Lint baselines** (`eslint.config.js`, `[lints]` in `src-tauri/Cargo.toml`) list rules that
  already failed. Fix and remove entries; never add new ones to silence fresh code.
- **Version bumps** touch five files (`package.json`, `src-tauri/Cargo.toml`, the `lexichat` entry
  only in `Cargo.lock`, `src/App.tsx` ×2, `website/index.html`).

## Key facts

Built-in tools: `list_files`, `read_file`, `write_file`, `search_files`, `search_in_files`, `get_file_info`, `list_directory_tree`, `create_directory`, `move_file`, `delete_file`, `find_old_files`, `web_search`, `fetch_webpage`, `get_current_datetime`, `compose_email`, `generate_image`

- That list is `tools::all_builtin_schemas()`. `run_python` (Pyodide, in the webview) and the
  `wiki_*` tools are separate; checked by `src/test/claudeMdFacts.test.ts`.
- The agent loop (`ollama::agent_loop`) runs 12 steps by default (`default_max_steps`; 0 = no
  limit), with turn-level tool-call and wall-clock budgets on top.
- The MCP client speaks MCP `2025-06-18` (stdio and HTTP, JSON or SSE responses).
- Tools live once in a global registry (`settings.toolRegistry`); profiles hold enabled IDs.
  On profile switch `syncServers()` pushes only the active profile's enabled subset to Rust.
- Scheduled jobs (`jobs.rs`) run in isolated conversations and can opt in to `run_python`
  with `allow_code_exec`; otherwise code execution is refused.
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
