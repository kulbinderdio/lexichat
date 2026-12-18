# LexiChat


<img width="1284" height="852" alt="image" src="https://github.com/user-attachments/assets/712aee36-6659-4fb5-b5cd-066c775e7dae" />



**Your private AI data assistant.**

LexiChat connects a local LLM to **your data** — REST APIs, SPARQL / linked-data endpoints, MCP servers, and local files — and runs on your machine via [Ollama](https://ollama.com). No cloud account, no subscriptions: your chats, files and model stay on your device. The features that contact outside services are listed under [What leaves your device](#what-leaves-your-device).

Built with Tauri 2.x (Rust backend) and a React/TypeScript frontend.

## Connect your data

LexiChat is built around bringing your own data to a private model. Each source becomes a tool the AI can call, all managed in Settings and scoped per profile:

| Source | What it does |
|--------|--------------|
| **Local files** | Sandboxed read / write / search over folders you explicitly allow |
| **REST APIs (OpenAPI)** | Paste an OpenAPI 3.x spec → one callable tool per operation |
| **SPARQL endpoints** | Query linked-data / RDF services (e.g. UK gov open data); auto-generated query + schema tools, primed with your prefixes and example queries |
| **MCP servers** | Connect Model Context Protocol servers (stdio or HTTP) |
| **Web search** | Built-in DuckDuckGo search, no API key |

Ships with ready-to-use SPARQL endpoints (HM Land Registry, OpenDataCommunities) and a built-in Wikipedia API. See the [Integrations guide](https://github.com/kulbinderdio/lexichat/blob/main/website/docs/integrations.html) for setup details.

## What leaves your device

Your chats, jobs, wiki and settings are stored only on your machine, and with Ollama the model runs locally too. These features do contact outside services, and only when you use them:

| Feature | What is sent, and where |
|---------|-------------------------|
| **Web search** (`web_search`) | Your search words, to DuckDuckGo |
| **Page fetching** (`fetch_webpage`) | A request for the page, to the site you asked for |
| **Jina Reader fallback** (off by default) | When a page blocks LexiChat or needs JavaScript, its address goes to the Jina Reader service (`r.jina.ai`), which loads the page and returns the text. Turn it on in Settings → Tools → "Fetch blocked pages through Jina Reader". With it off, LexiChat says the page couldn't be read |
| **Connected APIs, SPARQL endpoints and HTTP MCP servers** | The requests the assistant makes, with your keys, to the services you added |
| **A remote model server** | If you point LexiChat at an OpenAI-compatible or Anthropic server instead of a local Ollama, your conversation goes to that server |
| **Image generation** (first use) | Downloads the engine from GitHub and the model from Hugging Face |
| **Maps in artifacts** | Map tiles are loaded from the tile server |

Switch off a tool in Settings → Tools, or leave a connector out of a profile, and it isn't used.

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| [Node.js](https://nodejs.org) | 18+ | npm 9+ included |
| [Rust](https://rustup.rs) | stable | via `rustup` |
| [Ollama](https://ollama.com) | any | must be running locally |

### macOS-specific
Xcode Command Line Tools are required:
```bash
xcode-select --install
```

### Linux-specific
```bash
# Ubuntu/Debian
sudo apt install libgtk-3-dev libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf
```

### Windows-specific
[Microsoft Visual Studio C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (Desktop development with C++ workload).

---

## Development

```bash
# 1. Install JS dependencies
npm install

# 2. Make sure Ollama is running with a model pulled
ollama pull gemma3  # or any model of your choice

# 3. Start the app in dev mode (hot-reload for both frontend and backend)
npm run tauri dev
```

The Vite dev server runs on port 1420. Changes to `src/` hot-reload instantly; changes to `src-tauri/src/` trigger a Rust recompile.

---

## GitHub Actions — Building a Release

The CI/CD workflow builds installers for all platforms automatically. To trigger it:

```bash
# 1. Tag the commit you want to release
git tag v1.9.0

# 2. Push the tag — this kicks off the build
git push origin v1.9.0
```

GitHub Actions will run 4 parallel jobs (macOS, Windows, Linux x86-64, Linux ARM64). When all finish (typically 15–25 minutes), a **draft release** appears at:

**https://github.com/kulbinderdio/lexichat/releases**

Review the draft, edit the release notes if needed, then click **Publish release** to make it public.

You can also trigger a build manually without a tag from the **Actions** tab → **Build & Release** → **Run workflow**.

### Build outputs per platform

| Platform | Files attached to release |
|----------|--------------------------|
| macOS | `LexiChat_*_universal.dmg` (Intel + Apple Silicon) |
| Windows | `LexiChat_*_x64-setup.exe`, `LexiChat_*_x64_en-US.msi` |
| Linux x86-64 | `lexichat_*_amd64.deb`, `LexiChat_*_amd64.AppImage` |
| Linux ARM64 | `lexichat_*_arm64.deb`, `LexiChat_*_aarch64.AppImage` |

---

## Building locally

### macOS (universal binary — runs on both Intel and Apple Silicon)
```bash
rustup target add aarch64-apple-darwin x86_64-apple-darwin
npm run tauri build -- --target universal-apple-darwin
```

Output: `src-tauri/target/universal-apple-darwin/release/bundle/dmg/LexiChat_x.x.x_universal.dmg`

### macOS (current architecture only)
```bash
npm run tauri build
```

### Windows
```bash
npm run tauri build
```
Output: `src-tauri/target/release/bundle/msi/` (.msi installer) and `nsis/` (.exe installer)

### Linux
```bash
npm run tauri build
```
Output: `src-tauri/target/release/bundle/deb/` (.deb) and `appimage/` (.AppImage)

---

## Running Tests

All suites are headless and need **no external services** — Ollama, MCP servers, and
HTTP endpoints are mocked or stubbed.

```bash
npm run test          # Frontend: unit + React component tests (Vitest + jsdom)
npm run test:rust     # Rust: unit + HTTP-integration tests (cargo test)
npm run test:all      # Both of the above
npm run test:e2e      # End-to-end UI tests (Playwright, headless Chromium)

npm run test:coverage # Frontend coverage report
```

First e2e run needs the browser: `npx playwright install chromium`.

### What's covered

- **Rust unit** — parsing, serde, tool-name sanitization, SPARQL read-only guard, MCP-App UI detection, sandbox path-gating, wiki FS ops, job cron logic.
- **Rust integration** — real HTTP calls against an in-process mock (`wiremock`) for OpenAPI / SPARQL / MCP-HTTP, plus the MCP **stdio** transport driven end-to-end against a Node JSON-RPC stub (`src-tauri/tests/fixtures/mcp-stub.js`).
- **Frontend components** — React Testing Library with mocked Tauri IPC (`src/test/setup.ts`); e.g. the MCP-App consent gate.
- **End-to-end** — Playwright runs the real UI in a browser with the Tauri bridge mocked (`e2e/mock-tauri.ts`), exercising the real sandboxed-iframe / postMessage MCP-App flow.

**CI:** `.github/workflows/test.yml` runs the entire suite on every push and pull request. See **[TESTING.md](TESTING.md)** for the full breakdown, mock seams, and how to add tests.

---

## App Data

User settings are stored in `localStorage` within the app's WebView. The sandbox allowed-directories list is persisted at:

- **macOS**: `~/Library/Application Support/lexichat/allowed_dirs.json`
- **Linux**: `~/.local/share/lexichat/allowed_dirs.json`
- **Windows**: `%APPDATA%\lexichat\allowed_dirs.json`

> If upgrading from an older build named `ai-agent-cross`, the allowed directories list is migrated automatically on first launch.

---

## First-time Setup

1. Launch the app (`npm run tauri dev` or the built executable)
2. Ollama models are fetched automatically — select one from the dropdown
3. Open **Settings** (gear icon) to:
   - Create chat profiles with different models and system prompts
   - Enable/disable built-in file and web search tools
   - Register OpenAPI specs for external API access
   - Add SPARQL endpoints for linked-data queries
   - Connect MCP servers
   - Configure sandbox directories for file tool access

---

## Built-in Tools (local files & web)

These ship with the app and cover local-file access and web search. They sit alongside the external data connectors above (OpenAPI, SPARQL, MCP).

| Tool | Description |
|------|-------------|
| `read_file` | Read a file's contents |
| `write_file` | Write content to a file |
| `list_files` | List files in a directory |
| `search_files` | Find files by name pattern |
| `search_in_files` | Search file contents by regex |
| `get_file_info` | File metadata (size, dates) |
| `list_directory_tree` | Recursive directory tree |
| `create_directory` | Create a new directory |
| `move_file` | Move or rename a file |
| `delete_file` | Delete a file |
| `find_old_files` | Find files older than N days |
| `web_search` | DuckDuckGo web search |
| `compose_email` | Build a base64url-encoded RFC 2822 email (for Gmail API) |

All file tools are sandboxed — they only operate within directories you explicitly allow in Settings → Sandbox, plus files you attach to a chat. **With no folder set they can't access any file.** A profile without its own folder list uses the global folders; an imported profile starts with none. **Full disk access** (any file your account can reach) is a separate switch in the same tab — off by default, and never turned on by importing a profile.

**Approvals.** Reading runs freely, but anything that changes or sends asks first: deleting, overwriting or moving a file, deleting a wiki page, API writes, every Python script, and tools on MCP servers you haven't marked as trusted. The prompt shows the real file path, request address, email recipient or server — taken from the request itself, not from the assistant's description. "Allow for this session" covers that one exact action until LexiChat quits. Scheduled jobs can't ask, so they need **Allow changes without asking** (and **Allow this job to run code** for Python) switched on per job.

**Planted instructions.** Once a chat has read text from outside — a web page, search results, an API or MCP result — anything that could send your information out asks first, including opening another web address (you can allow a site for the rest of that reply). The prompt explains why. This lasts until you start a new chat.

**Keys.** API keys, tokens and MCP environment values are kept in the system keychain (macOS Keychain, Windows Credential Manager, Linux Secret Service), not in LexiChat's settings or job files. Where there's no keychain, LexiChat never falls back to plain text: it asks for a key the first time it's needed in a session and keeps it in memory until you quit.

**Undo.** Before the assistant overwrites a file or moves one on top of another, LexiChat keeps a copy in its own data folder, and an **Undo** button appears next to the change in the chat. Copies are kept for 30 days or until they reach 500 MB. Deleted files go to the system bin (Trash / Recycle Bin), never straight to permanent deletion — where there is no bin, the file is left alone.

---

## Architecture Overview

See [CLAUDE.md](CLAUDE.md) for a detailed technical architecture guide.

---

## License

LexiChat is dual-licensed:

- **Personal / open-source use**: [GNU AGPLv3](LICENSE) — free to use, modify, and distribute provided any derivative work is also released under AGPLv3.
- **Commercial use**: A separate commercial license is required if you use LexiChat in a proprietary product or service, or do not wish to comply with AGPLv3's copyleft terms.

For commercial licensing enquiries contact: info@lexi-chat.com

See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) for details.
