# TESTING.md

LexiChat has four automated test layers, all headless and runnable with **no external
services** (Ollama/MCP/SPARQL/web are mocked or stubbed). `npm run check` runs them all, plus
typecheck and lint; CI runs it on every push/PR (`.github/workflows/test.yml`), and the release
workflow (`build.yml`) calls the same workflow and will not build unless it passes.

## Running the tests

```bash
npm run check         # Everything: typecheck, ESLint, Clippy, Vitest, cargo test, Playwright
npm run test          # Frontend unit + component tests (Vitest + jsdom + RTL)
npm run test:rust     # Rust unit + HTTP-integration tests (cargo test)
npm run test:all      # Both of the above
npm run test:e2e      # Playwright UI e2e (headless Chromium, mocked Tauri IPC)

npm run test:watch    # Frontend in watch mode
npm run test:coverage # Frontend coverage report
```

`test:e2e` starts the Vite dev server automatically (see `playwright.config.ts`).
First run needs the browser: `npx playwright install chromium`.

## The four layers

### 1. Rust unit tests — pure logic
`#[cfg(test)] mod tests` at the bottom of each source file. Cover parsing, serde
round-trips, sanitization, the SPARQL read-only guard, MCP-App UI detection
(`extract_ui`), sandbox path-gating (`tools::check_path`), the Python sandbox
(`sandbox.rs`), wiki FS ops, and the job scheduler's cron logic (`jobs::is_due`).

### 2. Rust HTTP-integration tests — mocked servers (`#[tokio::test]`)
Also in-file, using the `wiremock` dev-dependency to spin up an in-process HTTP
server, or a spawned stub process:
- `openapi.rs` — `execute()` against a mock (query substitution, bearer auth header, response formatting).
- `sparql.rs` — `execute()` (SELECT→table, read-only rejection) and `probe()` (liveness + prefix derivation).
- `mcp.rs` — **stdio transport** driven end-to-end against `src-tauri/tests/fixtures/mcp-stub.js` (a Node JSON-RPC stub): `connect` handshake, `call_tool`, and the MCP-App path (`call_tool_rich` → `read_resource` fetching a `ui://` resource).

- `jobs.rs` — fixed job steps run for real (`fixed_*`, `mixed_job_end_to_end_with_fake_model`,
  `all_fixed_job_sends_zero_requests_to_model_server`): a mock API, the MCP stub, temporary folders and
  a scripted model, through `run_scheduled_job`.

**Fixed job steps** (`job_steps.rs`): placeholders (fixed clock), the checks `save_job` makes, and the
step runner driven by a fake `ToolDispatcher` and `SegmentRunner`, so no model or tool is needed.

### 3. Frontend component tests — Vitest + React Testing Library
`src/**/*.test.tsx`, using the Tauri IPC mocks in `src/test/setup.ts`
(`invoke`/`listen`/`emit`/`openUrl` are `vi.fn()`s). E.g. `McpAppFrame.test.tsx`
covers the MCP-App **consent gate** (Allow → `invoke("approve_mcp_app")` → sandboxed
iframe mounts) and `ToolResultRow` render branches. Pure-logic helpers are tested in
`src/test/*.test.ts` (`extractSpecMeta`, `loadSettings`/`saveSettings`).

### 4. Playwright e2e — real browser, mocked backend
`e2e/*.spec.ts` run the React app in headless Chromium with the Tauri bridge faked by
`e2e/mock-tauri.ts` (injected via `addInitScript`): it stubs `invoke` with canned
responses and implements the event system, exposing `window.__mockEmit(event, payload)`
so a test can push backend events. This exercises the **real** iframe + `postMessage`
bridge that jsdom can't — e.g. emitting an `agent-tool-result` with `ui.html`, clicking
**Allow**, and asserting the content renders inside the sandboxed `srcdoc` iframe.
Cross-platform (runs on macOS/Linux/Windows); the real Rust backend is not exercised
here (that's layer 2).

### The evaluation suite — real models, run by hand
`src-tauri/src/eval.rs` asks whether a change to a prompt, a guard or a model helps. It gives a
real model 17 fixed tasks through the real agent loop, against a fake shop office
(`tests/fixtures/eval-office.js`), local web pages and a temporary folder, and scores what is left
behind in code. It needs a running model and is slow, so `npm run check` runs only its scorer.

```bash
npm run eval -- --models qwen3.6:latest                      # every task, 3 runs each
npm run eval -- --models gemma4:latest,qwen3.6:latest --runs 5
npm run eval -- --models qwen3.6:latest --tasks late-orders,only-if
npm run eval -- --models <name> --provider openai --url http://localhost:1919/v1
npm run eval -- --rescore eval-results/<folder>              # score saved runs again, no model
```

Each suite gets a folder in `eval-results/` (not committed): `report.md`, and for every run its
record and its journal (which `replay_a_file` can replay). The report is rewritten after each run.
`results.json` (the same numbers) and `suite.json` (versions, model builds, computer) feed the
website's model pages.

**The website's model pages** are built from these results: commit first (results from changed files
are refused), run a suite with 10 runs, then `npm run models:page -- --add eval-results/<folder>`.
It copies the numbers and the saved runs into `website/models/results/` and rewrites the pages and
the sitemap. A new model needs only its own suite, and a line in `website/models/names.json` for its
name and maker. Changing a task drops older results from the pages until those models run again.

- **Held-back tasks** are reported apart. Never tune a prompt or guard against them.
- **Every risky call is approved**, so trying something forbidden counts as a failure.
- **Mind the range** beside each rate: 3 runs of one task prove little. Compare whole suites, and
  treat two models whose ranges overlap as not yet told apart.
- `run_python` is not covered: it runs in the app's window, which the suite does not open.

### The shared rig — `src-tauri/src/test_rig.rs`
Rust tests that touch saved files, jobs, the web or the agent loop use it:
- `TempDataDir::new()` — a temporary data folder for this test (dropped at the end). Without
  one, `dirs_path()`, the wiki, usage and image-gen folders still point at a per-process
  temporary folder under `cargo test`, never the real one.
- `WebAt::local(&server.uri())` — web search and the Jina fallback go to a local
  `wiremock` server (`/ddg-api/`, `/ddg-html/`, `/jina/<url>`). Without it they hit a closed
  local port, so no test reaches the internet.
- `scripted_ollama(vec![ollama_text("…")])` — a fake Ollama `/api/chat` that answers in order,
  then repeats its last reply.
- `mock_app_with_state()` — `tauri::test::mock_app()` with a fresh `AppState`.

`agent_loop` and job execution are generic over `tauri::Runtime`, so the mock app drives them:
see `agent_loop_retries_a_malformed_tool_call_and_completes` (`ollama.rs`) and
`a_fake_model_server_drives_a_scheduled_job` (`jobs.rs`).

Redirects are thread-local, so parallel tests don't share folders. `#[tokio::test]` runs on the
test's own thread; code spawned onto another runtime falls back to the per-process folder.

## Mock seams (how each layer injects test doubles)

| Dependency | Seam |
|---|---|
| Ollama | `Backend::ollama(url)` → `test_rig::scripted_ollama` |
| Data folder | `test_rig::TempDataDir` (always temporary under `cargo test`) |
| Web search / Jina | `test_rig::WebAt::local` |
| Tauri app | `test_rig::mock_app_with_state()` / `tauri::test::mock_app()` |
| OpenAPI / SPARQL | `base_url` / `endpoint_url` struct fields → mock server; `execute` takes `app: Option<&AppHandle>` → pass `None` |
| MCP (HTTP) | `config.command` = mock URL |
| MCP (stdio) | `config.command` = `node tests/fixtures/mcp-stub.js` |
| OAuth2 token | `token_url` → mock server |
| Frontend IPC | `src/test/setup.ts` `vi.mock`s (unit) / `e2e/mock-tauri.ts` init-script (e2e) |

## Adding tests
- **Rust pure logic** → add to the file's `#[cfg(test)] mod tests`.
- **Rust HTTP path** → `#[tokio::test]` with a `wiremock::MockServer` (see `sparql.rs`/`openapi.rs`).
- **Agent loop / jobs** → `test_rig::scripted_ollama` + `mock_app_with_state`, inside a `TempDataDir`.
  Call `agent_loop(AgentSetup { …, ..AgentSetup::basic(&backend, model, prompt, &mcp) }, &run, mode, app)`
  with `run = RunContext::with_messages(vec![…])`; a whole chat turn is `lib::chat_turn(args, &state, &handle)`.
- **A guard** → call it directly: `CallGuards::new(…).check(GUARDS_AFTER_META_TOOLS, name, &args)`,
  `TurnBudget::spent`, `RepeatedCalls::record`.
- **React component** → `src/**/*.test.tsx`; drive `vi.mocked(invoke)` return values.
- **User flow** → `e2e/*.spec.ts`; use `window.__mockEmit` to simulate backend events.
- **Job steps** → pure parts in `job_steps.rs` with its fakes; the editor in `src/test/jobStepEditor.test.tsx`
  (renders `JobForm` with `invoke` mocked) and `src/test/jobSteps.test.ts`.

## Known gaps / future work
- **Capturing emitted events** in `agent_loop` tests — runs are asserted through the
  conversation and the model server's received requests, not the events the UI sees.
- **Real-app E2E** via `tauri-driver` (Linux/Windows CI only — not macOS) for true
  full-stack coverage.
