import { isRef } from "./secrets";
import { useState, useEffect, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open, save } from "@tauri-apps/plugin-dialog";
import { buildExportEnvelope, parseImport, mergeImport, type SkillBundle } from "./profileIO";
import { fileAccessFor } from "./fileAccess";
import { setModelLimit, type ModelLimits } from "./modelLimits";
import { ModelLimitsForm } from "./ModelLimitsForm";
import { useBuiltinTools, switchable, globallyOn } from "./builtinTools";
import { ChatParams, DEFAULT_CHAT_PARAMS, ChatParamsDefaults, AdvancedParamsContent } from "./ChatParamsPanel";

// ── Types ─────────────────────────────────────────────────────────────────────

export type AuthType = "none" | "bearer" | "apikey" | "basic" | "oauth2";

export interface AuthConfig {
  type: AuthType;
  bearer_token?: string;
  api_key_header?: string;
  api_key_value?: string;
  basic_username?: string;
  basic_password?: string;
  token_url?: string;
  client_id?: string;
  client_secret?: string;
  scope?: string;
  authorization_url?: string;
  access_token?: string;
  refresh_token?: string;
}

export const DEFAULT_AUTH: AuthConfig = { type: "none" };

export interface StoredMCPServer {
  id: string;
  name: string;
  command: string;
  args: string[];
  env: Record<string, string>;
  auth?: AuthConfig;
  enabledTools?: Record<string, boolean>;  // prefixed tool name → enabled; absent = enabled
  enable_apps?: boolean;                    // allow this server's tools to render MCP-App UIs
  trusted?: boolean;                        // its tools run without asking unless marked destructive
  call_timeout_secs?: number | null;        // longest wait for one reply; unset = 120 s
  // Grouping label for the MCP tab and the profile dialog, like an OpenAPI spec's. Blank =
  // Uncategorised. Layout only: never sent to the backend.
  category?: string;
}

export interface StoredOpenAPISpec {
  id: string;
  title: string;
  base_url: string;
  spec_json: string;
  auth?: AuthConfig;
  enabled?: boolean;
  // User-defined grouping label for the OpenAPI tab (free-text, like skill categories). Blank =
  // Uncategorised. Organizational metadata only — the backend/tool routing ignores it.
  category?: string;
  // Response fields dropped before a result reaches the model: a bare key (`_links`) at any depth,
  // or a dotted path (`results.geometry`, arrays stepped through). See openapi::drop_response_fields.
  response_exclude?: string[];
  // Paths of POST operations the user says only read data (a search): they run without asking,
  // and jobs may use them. See policy.rs.
  read_only_paths?: string[];
}

// IDs of built-in specs that ship with the app (user can disable but not delete)
export const BUILTIN_OPENAPI_SPEC_IDS = new Set(["builtin-wikipedia"]);

export interface SparqlExampleQuery {
  label: string;
  query: string;
}

export interface StoredSparqlEndpoint {
  id: string;
  title: string;
  endpoint_url: string;
  prefixes?: string;
  schema_summary?: string;
  example_queries?: SparqlExampleQuery[];
  usage_hint?: string;
  auth?: AuthConfig;
  enabled?: boolean;
  read_only?: boolean;
}

// IDs of built-in SPARQL endpoints that ship with the app (user can disable but not delete)
export const BUILTIN_SPARQL_ENDPOINT_IDS = new Set([
  "builtin-landregistry",
  "builtin-opendatacommunities",
]);

export interface ContextVar {
  name: string;
  value: string;
}

export interface ToolRegistry {
  mcpServers: StoredMCPServer[];
  openapiSpecs: StoredOpenAPISpec[];
  sparqlEndpoints: StoredSparqlEndpoint[];
}

export interface PromptPreset {
  id: string;
  name: string;
  body: string; // may contain {{variables}} the composer jumps to on insert
}

export interface Profile {
  id: string;
  name: string;
  systemPrompt: string;
  model: string;
  enabledTools: Record<string, boolean>;
  // Registry-based tool selection (replaces per-profile mcpServers/openapiSpecs)
  enabledMcpServerIds: string[];
  enabledOpenapiSpecIds: string[];
  enabledSparqlEndpointIds: string[];
  // Skills this profile surfaces. undefined = all loaded skills (backward compatible); a list = only
  // those; [] = none. Only matters when run_python is enabled (skills need the code sandbox).
  enabledSkillIds?: string[];
  toolAuthOverrides?: Record<string, AuthConfig>; // tool id → auth override for this profile
  // Legacy fields kept for migration only — will be undefined after first load
  mcpServers?: StoredMCPServer[];
  openapiSpecs?: StoredOpenAPISpec[];
  maxTools: number;
  chatParams?: ChatParams;
  contextVars?: ContextVar[];
  // Which registered server this profile's default model lives on. undefined = resolve by model.
  serverId?: string;
  host?: string; // legacy (pre-registry per-profile host override)
  allowedDirs?: string[];
  // Per-profile override for wiki memory. undefined = follow the global default.
  wikiEnabled?: boolean;
  // Max chars of a tool result fed back to the model. undefined = default (6000).
  toolResultLimit?: number;
  // Per-turn cap on web_search + fetch_webpage calls (runaway guard). undefined = default (10).
  webToolCap?: number;
  // Allow code (run_python) to call registered tools via call_tool() / list_tools() (code-mode).
  // Off unless opted in — it lets sandboxed Python invoke any tool this profile enables.
  allowCodeTools?: boolean;
  // Run this profile's MCP tools without an approval prompt, even ones their server calls
  // destructive. Off by default; never set by importing a profile.
  mcpWithoutAsking?: boolean;
  // "Verify before done": after a tool-using turn reaches its answer, run one grounded pass that
  // re-reads the state it claims to have changed and confirms or corrects the claim. Off by default;
  // guards against declaring success while having failed (or having done only part of a list).
  verifyBeforeDone?: boolean;
  // Reusable prompt/template presets for this profile, shown in the composer's Prompts menu.
  prompts?: PromptPreset[];
}

export type ProviderKind = "ollama" | "openai" | "anthropic";

// A configured inference server. Models from every server are shown together in the model
// dropdown (prefixed with `name`), and each chat is routed to its model's server.
export interface ServerConfig {
  id: string;
  name: string;               // short label; used as the dropdown prefix
  provider: ProviderKind;
  baseUrl: string;
  apiKey?: string;            // OpenAI-compatible only
  // Exactly what this endpoint returned on the last successful fetch — REPLACED each refresh, so
  // repointing the server at a different endpoint doesn't leave stale models behind. `undefined`
  // means "never fetched yet" (drives first-fetch auto-enable).
  catalog?: string[];
  // Models the user typed by hand (for endpoints that don't enumerate, e.g. Anthropic). Kept
  // separate from `catalog` so they survive a refetch. The Models-tab list = catalog ∪ manual.
  manualModels?: string[];
  // The curated subset actually shown in the chat dropdown. Small pools auto-enable all
  // (non-embedding); large ones start empty so the user picks. `undefined` = not curated yet.
  models?: string[];
  // Limits set for particular models, by model name (harness item 23). Kept through a refetch.
  modelLimits?: Record<string, ModelLimits>;
}

// Above this many chat models in a freshly-fetched catalog, don't auto-enable — make the user
// pick (otherwise a provider like OpenRouter dumps 300+ into the dropdown).
export const AUTO_ENABLE_MAX = 20;

// Heuristic: models that can't chat (embeddings / rerankers) so they're excluded from auto-enable
// and flagged in the Models tab. Name-based so it works across providers; the user can override.
export function isEmbeddingModel(name: string): boolean {
  return /(^|[-_/.])(embed|embedding|rerank|reranker|bge|gte|minilm|e5)\d*([-_/.]|$)|text-embedding|nomic-embed|mxbai-embed/i.test(name);
}

/// The full model pool for a server = what it returned last (`catalog`) ∪ hand-typed entries.
export function serverModelPool(s: ServerConfig): string[] {
  return [...new Set([...(s.catalog ?? []), ...(s.manualModels ?? [])])];
}

/// Fold a freshly-fetched model list into a server. `catalog` is REPLACED with exactly what the
/// endpoint returned (so repointing the server drops the old endpoint's models); hand-typed
/// entries in `manualModels` are preserved. First fetch auto-enables a small chat set (or none if
/// large); later fetches keep the user's curated set, pruned to what still exists. An empty fetch
/// is a no-op (an unreachable endpoint doesn't wipe the current list).
// A configured endpoint can carry a whole query in its URL (the TED endpoint ships a 3,975-char
// one), which wrapped across the row and pushed the controls out of view. Show the part that
// identifies the endpoint and note the rest, with the full value on hover and in the edit form.
function shortUrl(url: string): { shown: string; note: string } {
  const q = url.indexOf("?");
  if (q < 0) return { shown: url, note: "" };
  const params = new URLSearchParams(url.slice(q + 1));
  const hasQuery = params.has("query");
  const n = [...params.keys()].length;
  return {
    shown: url.slice(0, q),
    // Terse on the row; the full URL is on hover and in the edit form.
    note: hasQuery ? " · +query" : ` · +${n} param${n === 1 ? "" : "s"}`,
  };
}

export function reconcileCatalog(s: ServerConfig, fetched: string[]): ServerConfig {
  if (fetched.length === 0) return s;
  const pool = [...new Set([...fetched, ...(s.manualModels ?? [])])];
  let models: string[];
  if (s.catalog === undefined) {
    const chat = pool.filter(m => !isEmbeddingModel(m));
    models = chat.length <= AUTO_ENABLE_MAX ? chat : [];
  } else {
    models = (s.models ?? []).filter(m => pool.includes(m));
  }
  return { ...s, catalog: fetched, models };
}

export interface AppSettings {
  servers: ServerConfig[];
  // Legacy single-backend fields — kept for one-time migration into `servers`.
  host: string;
  provider?: ProviderKind;
  apiKey?: string;
  maxTools: number;
  webSearchResults: number;
  /** Retry blocked or JavaScript-only pages through the Jina Reader service (harness item 15).
   *  The service receives the page's address. Off unless turned on. */
  webReaderFallback?: boolean;
  maxSteps: number;
  models: string[];
  enabledTools: Record<string, boolean>;
  toolRegistry: ToolRegistry;
  profiles: Profile[];
  activeProfileId: string | null;
  chatParams?: ChatParams;
  allowedDirs?: string[];
  // Let file tools reach any file (harness item 2). Global only — never part of a profile, so an
  // import can't set it — and it applies only to profiles without their own folder list.
  fullDiskAccess?: boolean;
  // The one-time "file tools now need a folder" notice has been shown.
  sandboxNoticeShown?: boolean;
  wikiEnabled?: boolean;
  // When true, run_python scripts run without the per-script approval prompt (persisted here;
  // seeded into the Rust flag at startup via set_code_exec_unlocked). Other risky calls still ask.
  alwaysAllowCodeExec?: boolean;
  /** Show a system notification when a prompt needs the user and LexiChat isn't in front.
   *  On unless set to false. */
  promptNotifications?: boolean;
  // Capture the verbatim context in the debug panel, not just its size breakdown. Off by default:
  // a long research turn holds tens of MB of history in the renderer, and it puts every tool result
  // the run touched on screen.
  debugFullContext?: boolean;
  // Local offline image generation (stable-diffusion.cpp). Pushed to the Rust backend via
  // set_image_gen_config. Field names are snake_case to match the Rust struct 1:1.
  imageGen?: ImageGenConfig;
  // Legacy fields kept for migration only — will be undefined after first load
  mcpServers?: StoredMCPServer[];
  openapiSpecs?: StoredOpenAPISpec[];
}

// Mirrors the Rust `image_gen::ImageGenConfig` (snake_case for direct IPC pass-through).
export interface ImageGenConfig {
  binary_path?: string;
  model_path?: string;
  steps?: number;
  size?: number;
  cfg_scale?: number;
  extra_args?: string;
  // Component models (Qwen-Image, FLUX, SD3) ship as separate files rather than one checkpoint.
  // When any of these is set the backend switches from `-m` to `--diffusion-model`.
  vae_path?: string;
  text_encoder_path?: string;
  vision_path?: string;
  timeout_secs?: number;
}

// Curated, verified single-file models the user picks from (no URL hunting). Each carries its
// recommended generation params so selecting one "just works". All are ungated direct downloads.
// Mirrors Rust `image_gen::LocalModel` — a model file already in the models folder.
export interface LocalModel { name: string; path: string; size_mb: number; component: boolean; }

/// Pick the VAE and text encoder that belong with `modelName` from the files on disk.
///
/// Component sets are NOT interchangeable: pairing the Qwen-Image-2.1 model with Qwen-Image v1's
/// VAE fails every generation with "model metadata validation failed". Matching cannot be done by
/// name similarity, because each half comes from a different repo with its own naming
/// (`Qwen3VL-8B-Instruct-Q4_K_M.gguf` shares no words with `qwen_image_2.1-Q4_K.gguf`), so the
/// pairings are stated explicitly, per the stable-diffusion.cpp docs:
///   Qwen-Image 2.1 → qwen_image_2.1 VAE + Qwen3-VL text encoder
///   Qwen-Image v1  → Qwen_Image VAE     + Qwen2.5-VL text encoder
/// Returns empty strings when a half is missing, so the caller clears stale paths rather than
/// silently keeping another set's files.
export function pairComponents(modelName: string, files: LocalModel[]): { vae: string; textEncoder: string } {
  if (!/qwen[-_ ]?image/i.test(modelName)) return { vae: "", textEncoder: "" };
  // Only pair versions whose correct partners are known; guessing for an unreleased version would
  // reproduce the very mismatch this exists to prevent.
  const version = modelName.match(/(\d+\.\d+)/)?.[1] ?? "";
  if (version !== "" && version !== "2.1") return { vae: "", textEncoder: "" };

  const find = (test: RegExp) => files.find(f => f.component && test.test(f.name))?.path ?? "";
  return version === "2.1"
    ? { vae: find(/2\.1.*vae|vae.*2\.1/i), textEncoder: find(/qwen3-?vl/i) }
    // v1's own files carry no version token, so exclude anything that does.
    : { vae: find(/^(?!.*2\.1).*vae/i), textEncoder: find(/qwen2\.5-?vl/i) };
}

interface ModelPreset {
  id: string; name: string; blurb: string; sizeMb: number;
  url: string; filename: string; steps: number; size: number; cfg: number; licence: string;
  // Component models need a VAE and text encoder alongside the diffusion model. Each extra file
  // is downloaded in turn and wired to the matching config path.
  parts?: { role: "vae" | "text_encoder" | "vision"; url: string; filename: string; sizeMb: number }[];
}
const MODEL_PRESETS: ModelPreset[] = [
  { id: "sdxl-turbo", name: "SDXL-Turbo", blurb: "Fast (4 steps), good all-round quality at 1024px", sizeMb: 6938,
    url: "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors",
    filename: "sdxl_turbo.safetensors", steps: 4, size: 1024, cfg: 1, licence: "Stability (non-commercial)" },
  { id: "realvisxl", name: "RealVisXL 5.0 (photorealistic)", blurb: "Best for realistic photos & people · slower (~30 steps)", sizeMb: 6938,
    url: "https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors",
    filename: "realvisxl.safetensors", steps: 30, size: 1024, cfg: 5, licence: "OpenRAIL++-M" },
  { id: "sd15", name: "Stable Diffusion 1.5", blurb: "Smallest & quickest · classic look, less detail", sizeMb: 4265,
    url: "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors",
    filename: "sd15.safetensors", steps: 20, size: 512, cfg: 7, licence: "OpenRAIL-M" },
  { id: "sdxl-base", name: "SDXL 1.0 (base)", blurb: "Best quality · slower (~30 steps)", sizeMb: 6938,
    url: "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",
    filename: "sdxl_base.safetensors", steps: 30, size: 1024, cfg: 7, licence: "OpenRAIL++-M" },
  // Component model: 20B diffusion model + its own VAE + a 7B text encoder, ~16.8 GB in total and
  // wants a lot of RAM. Best-in-class text rendering (including non-Latin scripts). Apache-2.0,
  // so unlike Qwen-Image-2.1 (Qwen Research Licence, non-commercial only) it carries no usage
  // restriction — 2.1 can still be used by filling the Advanced paths in by hand.
  { id: "qwen-image", name: "Qwen-Image (renders text well)", sizeMb: 12466,
    blurb: "Accurate text in images · 3 files, ~16.8 GB total · needs 16 GB+ RAM",
    url: "https://huggingface.co/QuantStack/Qwen-Image-GGUF/resolve/main/Qwen_Image-Q4_K_M.gguf",
    filename: "Qwen_Image-Q4_K_M.gguf", steps: 20, size: 1024, cfg: 2.5, licence: "Apache-2.0",
    parts: [
      { role: "vae", filename: "Qwen_Image-VAE.safetensors", sizeMb: 246,
        url: "https://huggingface.co/QuantStack/Qwen-Image-GGUF/resolve/main/VAE/Qwen_Image-VAE.safetensors" },
      { role: "text_encoder", filename: "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf", sizeMb: 4465,
        url: "https://huggingface.co/mradermacher/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf" },
    ] },
];

// Dedicated Images tab: a friendly model picker up front; the technical knobs live under Advanced.
// Only shown when the generate_image master switch is on (see the Tools tab).
function ImageGenTab({ settings, onChange }: { settings: AppSettings; onChange: (s: AppSettings) => void }) {
  const ig: ImageGenConfig = settings.imageGen ?? {};
  const setIg = (patch: Partial<ImageGenConfig>) => onChange({ ...settings, imageGen: { ...ig, ...patch } });
  const [selId, setSelId] = useState<string>(MODEL_PRESETS[0].id);
  const [customUrl, setCustomUrl] = useState("");
  const [downloading, setDownloading] = useState(false);
  const [pct, setPct] = useState<number | null>(null);
  const [status, setStatus] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [engine, setEngine] = useState<{ supported: boolean; installed: boolean } | null>(null);
  const [engineDl, setEngineDl] = useState(false);
  const [enginePct, setEnginePct] = useState<number | null>(null);
  const [engineMsg, setEngineMsg] = useState("");
  // What's already downloaded — so switching model doesn't require re-downloading it.
  const [local, setLocal] = useState<LocalModel[]>([]);
  const refreshLocal = () => { invoke<LocalModel[]>("list_image_models").then(setLocal).catch(() => {}); };
  useEffect(() => { refreshLocal(); }, []);

  // A preset counts as installed when every file it needs is already on disk.
  const presetFiles = (p: ModelPreset) => [p.filename, ...(p.parts ?? []).map(x => x.filename)];
  const presetInstalled = (p: ModelPreset) =>
    presetFiles(p).every(f => local.some(l => l.name === f));

  // Switch to a model file from the Installed list.
  //
  // A bare diffusion model is NOT usable on its own: a component model (Qwen-Image, FLUX, SD3)
  // needs its VAE and text encoder too, and selecting one without them fails immediately with
  // "model metadata validation failed". So: if a preset ships this file, apply that preset's whole
  // wiring; otherwise treat it as a single-file checkpoint and CLEAR any component paths left over
  // from a previous selection (which would otherwise force the component form onto an SDXL file).
  const applyLocalModel = (m: LocalModel) => {
    const owning = MODEL_PRESETS.find(p => p.filename === m.name);
    if (owning && presetInstalled(owning)) { applyInstalledPreset(owning); return; }
    // Not a preset: pair it with the matching VAE/encoder on disk. Always writes all three paths,
    // so a previous set's files can never be left behind (which is what produced a Qwen-Image-2.1
    // model running with the Qwen-Image v1 VAE, failing at every generation).
    const { vae, textEncoder } = pairComponents(m.name, local);
    setIg({ model_path: m.path, vae_path: vae, text_encoder_path: textEncoder, vision_path: "" });
    const needsParts = /qwen[-_ ]?image|flux|sd3|chroma/i.test(m.name);
    if (needsParts && vae && textEncoder) {
      setStatus(`✓ Now using ${m.name} with ${vae.split("/").pop()} and ${textEncoder.split("/").pop()}`);
    } else if (needsParts) {
      setStatus(`Using ${m.name} — its VAE and text encoder are not on disk; set them under Advanced.`);
    } else {
      setStatus(`✓ Now using ${m.name}`);
    }
  };

  // Point the app at an already-downloaded preset without downloading anything.
  const applyInstalledPreset = (p: ModelPreset) => {
    const find = (f: string) => local.find(l => l.name === f)?.path ?? "";
    setIg({
      model_path: find(p.filename), steps: p.steps, size: p.size, cfg_scale: p.cfg,
      vae_path: find((p.parts ?? []).find(x => x.role === "vae")?.filename ?? ""),
      text_encoder_path: find((p.parts ?? []).find(x => x.role === "text_encoder")?.filename ?? ""),
      vision_path: find((p.parts ?? []).find(x => x.role === "vision")?.filename ?? ""),
    });
    setStatus(`✓ Now using ${p.name}`);
  };

  const refreshEngine = () => {
    invoke<{ supported: boolean; installed: boolean }>("image_engine_status").then(setEngine).catch(() => {});
  };
  useEffect(() => { refreshEngine(); }, []);
  useEffect(() => {
    const un = listen<{ received?: number; total?: number; done?: boolean; error?: string }>(
      "image-model-download", e => {
        const p = e.payload;
        if (p.done) return; // completion is handled by the awaited invoke below
        if (p.total && p.received != null) setPct(Math.round((p.received / p.total) * 100));
      });
    const un2 = listen<{ received?: number; total?: number; done?: boolean }>(
      "image-engine-download", e => {
        const p = e.payload;
        if (p.done) return;
        if (p.total && p.received != null) setEnginePct(Math.round((p.received / p.total) * 100));
      });
    return () => { un.then(f => f()); un2.then(f => f()); };
  }, []);

  const preset = MODEL_PRESETS.find(p => p.id === selId);
  const isCustom = selId === "custom";
  const activeModel = (ig.model_path ?? "").split(/[\\/]/).pop() || "none yet";

  const download = async () => {
    const url = (isCustom ? customUrl : preset?.url ?? "").trim();
    if (!url) return;
    const parts = (!isCustom && preset?.parts) || [];
    const total = 1 + parts.length;
    setDownloading(true); setPct(0); setStatus(total > 1 ? `Starting… (1/${total})` : "Starting…");
    try {
      const path = await invoke<string>("download_image_model",
        { args: { url, filename: isCustom ? undefined : preset?.filename } });
      // Point the app at exactly this model + apply the preset's recommended params. A component
      // model's extra files clear any stale paths from a previously selected set.
      const patch: Partial<ImageGenConfig> = preset && !isCustom
        ? { model_path: path, steps: preset.steps, size: preset.size, cfg_scale: preset.cfg,
            vae_path: "", text_encoder_path: "", vision_path: "" }
        : { model_path: path };

      // Each component is a separate download so progress stays meaningful on a ~17 GB set.
      for (let i = 0; i < parts.length; i++) {
        const part = parts[i];
        setPct(0);
        setStatus(`Downloading ${part.role.replace("_", " ")}… (${i + 2}/${total})`);
        const pp = await invoke<string>("download_image_model",
          { args: { url: part.url, filename: part.filename } });
        if (part.role === "vae") patch.vae_path = pp;
        else if (part.role === "text_encoder") patch.text_encoder_path = pp;
        else patch.vision_path = pp;
      }
      setIg(patch);
      refreshLocal();
      setPct(100); setStatus("✓ Ready to use");
    } catch (e) {
      setStatus("✕ " + String(e));
    }
    setDownloading(false);
  };
  const cancel = () => { invoke("cancel_image_model_download").catch(() => {}); };

  const installEngine = async () => {
    setEngineDl(true); setEnginePct(0); setEngineMsg("Downloading engine…");
    try { await invoke("download_image_engine"); setEngineMsg("✓ Engine installed"); refreshEngine(); }
    catch (e) { setEngineMsg("✕ " + String(e)); }
    setEngineDl(false);
  };

  const inputStyle: React.CSSProperties = { width: "100%", padding: "6px 8px", fontSize: 12, fontFamily: "monospace", boxSizing: "border-box" };
  const lbl: React.CSSProperties = { fontSize: 11, opacity: 0.75, marginBottom: 3, display: "block" };
  const btn: React.CSSProperties = { padding: "7px 14px", fontSize: 13, cursor: "pointer", whiteSpace: "nowrap" };

  return (
    <div className="admin-scroll">
      <section className="admin-section">
        <div className="admin-section-header">
          <span className="admin-section-icon">🎨</span>
          <span className="admin-section-title">IMAGE GENERATION</span>
        </div>
        <div style={{ padding: "12px 14px 16px", display: "flex", flexDirection: "column", gap: 14 }}>
          <span className="admin-row-sub">
            Create images offline on your own machine — no account, no cloud. Install the engine once, then pick a model.
          </span>

          {engine && !engine.supported && (
            <div style={{ background: "rgba(180,120,20,0.08)", border: "1px solid rgba(180,120,20,0.3)", borderRadius: 10, padding: "10px 12px", fontSize: 12 }}>
              Image generation isn't available on this platform yet (no prebuilt engine).
            </div>
          )}
          {engine && engine.supported && !engine.installed && (
            <div style={{ border: "1px solid var(--accent, #5b4bd6)", borderRadius: 10, padding: "12px 14px", display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ fontWeight: 600, fontSize: 13 }}>Step 1 — Install the image engine</div>
              <span className="admin-row-sub">A one-time ~50 MB download. It runs entirely on your machine; nothing is uploaded.</span>
              <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
                {engineDl
                  ? <button onClick={() => invoke("cancel_image_model_download").catch(() => {})} style={btn}>Cancel</button>
                  : <button onClick={installEngine} style={{ ...btn, fontWeight: 600 }}>Install engine</button>}
                <span className="admin-row-sub" style={{ fontSize: 11 }}>{engineDl ? `${enginePct ?? 0}%` : engineMsg}</span>
              </div>
              {engineDl && (
                <div style={{ height: 6, background: "rgba(128,128,128,0.25)", borderRadius: 3, overflow: "hidden" }}>
                  <div style={{ height: "100%", width: `${enginePct ?? 10}%`, background: "var(--accent, #5b4bd6)", transition: "width 0.2s" }} />
                </div>
              )}
            </div>
          )}
          {engine && engine.installed && (
            <span className="admin-row-sub" style={{ fontSize: 11, color: "#1a8a55" }}>✓ Image engine installed</span>
          )}

          <div>
            <label style={lbl}>Model</label>
            <select value={selId} onChange={e => setSelId(e.target.value)} disabled={downloading}
              style={{ ...inputStyle, fontFamily: "inherit" }}>
              {MODEL_PRESETS.map(p => <option key={p.id} value={p.id}>{p.name} — {(p.sizeMb / 1000).toFixed(1)} GB</option>)}
              <option value="custom">Custom URL…</option>
            </select>
            {preset && !isCustom && (
              <span className="admin-row-sub" style={{ display: "block", marginTop: 4 }}>{preset.blurb} · licence: {preset.licence}</span>
            )}
          </div>

          {isCustom && (
            <div>
              <label style={lbl}>Model URL (.safetensors / .gguf)</label>
              <input type="text" value={customUrl} onChange={e => setCustomUrl(e.target.value)} disabled={downloading}
                placeholder="https://…/model.safetensors" style={inputStyle} />
            </div>
          )}

          <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            {downloading
              ? <button onClick={cancel} style={btn}>Cancel</button>
              : preset && !isCustom && presetInstalled(preset)
                // Already on disk: switching must not mean re-downloading 16 GB.
                ? <>
                    <button onClick={() => applyInstalledPreset(preset)} style={{ ...btn, fontWeight: 600 }}>
                      Use this model
                    </button>
                    <button onClick={download} style={btn} title="Download the files again">
                      Re-download
                    </button>
                  </>
                : <button onClick={download} style={{ ...btn, fontWeight: 600 }}>Download &amp; use</button>}
            <span className="admin-row-sub" style={{ fontSize: 11 }}>
              {downloading ? `${pct ?? 0}% — large download, please wait` : `Active model: ${activeModel}`}
            </span>
          </div>
          {!downloading && preset && !isCustom && !presetInstalled(preset) && (
            <span className="admin-row-sub" style={{ fontSize: 11 }}>
              Not downloaded yet — picking it here does not switch model until you download it.
            </span>
          )}

          {local.filter(m => !m.component).length > 0 && (
            <div style={{ marginTop: 4 }}>
              <div className="admin-row-title" style={{ fontSize: 12, marginBottom: 4 }}>Installed models</div>
              {local.filter(m => !m.component).map(m => {
                const active = (ig.model_path ?? "") === m.path;
                return (
                  <div key={m.path} className="admin-row" style={{ paddingTop: 4, paddingBottom: 4, gap: 8 }}>
                    <div className="admin-row-text">
                      <span style={{ fontFamily: "monospace", fontSize: 11, fontWeight: active ? 700 : 400 }}>{m.name}</span>
                      <span className="admin-row-sub">{(m.size_mb / 1024).toFixed(1)} GB{active ? " · in use" : ""}</span>
                    </div>
                    {!active && (
                      <button style={btn} onClick={() => applyLocalModel(m)}>Use</button>
                    )}
                  </div>
                );
              })}
              <span className="admin-row-sub" style={{ fontSize: 11 }}>
                A component model also needs its VAE and text encoder set under Advanced — picking a
                preset above with “Use this model” sets all three at once.
              </span>
            </div>
          )}
          {downloading && (
            <div style={{ height: 6, background: "rgba(128,128,128,0.25)", borderRadius: 3, overflow: "hidden" }}>
              <div style={{ height: "100%", width: `${pct ?? 10}%`, background: "var(--accent, #5b4bd6)", transition: "width 0.2s" }} />
            </div>
          )}
          {status && !downloading && <span className="admin-row-sub" style={{ fontSize: 11 }}>{status}</span>}

          <button onClick={() => setShowAdvanced(v => !v)}
            style={{ background: "none", border: "none", padding: "2px 0", textAlign: "left", opacity: 0.7, fontSize: 12, cursor: "pointer" }}>
            {showAdvanced ? "▾" : "▸"} Advanced settings
          </button>
          {showAdvanced && (
            <div style={{ display: "flex", flexDirection: "column", gap: 12, paddingLeft: 8, borderLeft: "2px solid rgba(128,128,128,0.2)" }}>
              <div>
                <label style={lbl}>sd engine path</label>
                <input type="text" value={ig.binary_path ?? ""} placeholder="auto-detect (bundled engine)"
                  onChange={e => setIg({ binary_path: e.target.value })} style={inputStyle} />
              </div>
              <div>
                <label style={lbl}>Model path</label>
                <input type="text" value={ig.model_path ?? ""} placeholder="auto-detect (image-gen/models folder)"
                  onChange={e => setIg({ model_path: e.target.value })} style={inputStyle} />
              </div>
              <div>
                <label style={lbl}>VAE path <span style={{ fontWeight: 400, opacity: 0.65 }}>
                  (component models only — Qwen-Image, FLUX, SD3. Setting any of these three
                  switches the engine to --diffusion-model; VAEs are not interchangeable between
                  model families)</span></label>
                <input type="text" value={ig.vae_path ?? ""} placeholder="none — single-file checkpoint"
                  onChange={e => setIg({ vae_path: e.target.value })} style={inputStyle} />
              </div>
              <div>
                <label style={lbl}>Text encoder path <span style={{ fontWeight: 400, opacity: 0.65 }}>
                  (e.g. Qwen2.5-VL for Qwen-Image)</span></label>
                <input type="text" value={ig.text_encoder_path ?? ""} placeholder="none"
                  onChange={e => setIg({ text_encoder_path: e.target.value })} style={inputStyle} />
              </div>
              <div>
                <label style={lbl}>Vision projector path <span style={{ fontWeight: 400, opacity: 0.65 }}>
                  (mmproj-* — only for reference-image editing with a GGUF text encoder)</span></label>
                <input type="text" value={ig.vision_path ?? ""} placeholder="none"
                  onChange={e => setIg({ vision_path: e.target.value })} style={inputStyle} />
              </div>
              <div>
                <label style={lbl}>Timeout (seconds) <span style={{ fontWeight: 400, opacity: 0.65 }}>
                  (0 = automatic: 300s for single-file models, 2700s for component models, which
                  load several GB before sampling)</span></label>
                <input type="number" min={0} value={ig.timeout_secs ?? 0}
                  onChange={e => setIg({ timeout_secs: Number(e.target.value) || 0 })} style={inputStyle} />
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <div style={{ flex: 1 }}>
                  <label style={lbl}>Steps</label>
                  <input type="number" value={ig.steps ?? ""} placeholder="preset"
                    onChange={e => setIg({ steps: e.target.value ? Number(e.target.value) : undefined })} style={inputStyle} />
                </div>
                <div style={{ flex: 1 }}>
                  <label style={lbl}>Size (px)</label>
                  <input type="number" value={ig.size ?? ""} placeholder="preset"
                    onChange={e => setIg({ size: e.target.value ? Number(e.target.value) : undefined })} style={inputStyle} />
                </div>
                <div style={{ flex: 1 }}>
                  <label style={lbl}>CFG scale</label>
                  <input type="number" step="0.1" value={ig.cfg_scale ?? ""} placeholder="preset"
                    onChange={e => setIg({ cfg_scale: e.target.value ? Number(e.target.value) : undefined })} style={inputStyle} />
                </div>
              </div>
              <div>
                <label style={lbl}>Extra sd args (optional)</label>
                <input type="text" value={ig.extra_args ?? ""} placeholder="--vae path …"
                  onChange={e => setIg({ extra_args: e.target.value })} style={inputStyle} />
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}

interface SpecInfo {
  id: string;
  title: string;
  base_url: string;
  tool_count: number;
  tools: { name: string; description: string; method: string; path: string }[];
}

interface SparqlInfo {
  id: string;
  title: string;
  endpoint_url: string;
  tool_count: number;
  tools: string[];
}

interface SparqlDiscovery {
  live: boolean;
  message: string;
  suggested_prefixes: string;
  suggested_schema: string;
}

interface MCPServerInfo {
  id: string;
  name: string;
  command: string;
  args: string[];
  connected: boolean;
  tool_count: number;
  tools: { name: string; description: string; has_ui?: boolean }[];
  error?: string;
  enable_apps?: boolean;
}

interface Props {
  settings: AppSettings;
  onSave: (s: AppSettings) => void;
  onClose: () => void;
}

type Tab = "profiles" | "tools" | "images" | "skills" | "models" | "openapi" | "sparql" | "mcp" | "sandbox" | "server" | "defaults";

/** A loaded skill, from the `get_skills` command. */
export interface SkillInfo { id: string; name: string; description: string; category?: string; requires?: string[]; body?: string; builtin?: boolean; resources?: string[]; }

// Starting point for a new profile, and what the "Reset to default" button restores. Who the
// assistant is, and no more: src-tauri/src/prompt.rs adds the rules every chat and job gets, and
// guidance for the tools that are actually on.
export const DEFAULT_SYSTEM_PROMPT = `You are Lexi, a personal AI assistant running locally for a single authorised user.
Be proactive — use the tools you have immediately rather than asking the user for paths or clarification.`;

const uid = () => Math.random().toString(36).slice(2);

// ── Auth config form ──────────────────────────────────────────────────────────

function AuthConfigForm({ auth, onChange }: { auth: AuthConfig; onChange: (a: AuthConfig) => void }) {
  const [authorizing, setAuthorizing] = useState(false);
  const [authError, setAuthError] = useState("");

  // A value held in the system keychain shows as "saved"; typing replaces it (harness item 7).
  const inp = (label: string, value: string, field: keyof AuthConfig, placeholder?: string, isPassword?: boolean) => (
    <div className="field" style={{ marginTop: 6 }}>
      <label style={{ fontSize: 11 }}>{label}</label>
      <input
        className="admin-input"
        type={isPassword || isRef(value) ? "password" : "text"}
        value={isRef(value) ? "" : value}
        onChange={e => onChange({ ...auth, [field]: e.target.value })}
        placeholder={isRef(value) ? "Saved in the system keychain — type to replace" : placeholder}
        style={{ fontFamily: "monospace", fontSize: 11 }}
      />
    </div>
  );

  const authorize = async () => {
    setAuthorizing(true);
    setAuthError("");
    try {
      const result = await invoke<{ access_token: string; refresh_token: string }>("oauth2_authorize", {
        args: {
          authorization_url: auth.authorization_url ?? "",
          token_url: auth.token_url ?? "",
          client_id: auth.client_id ?? "",
          client_secret: auth.client_secret ?? "",
          scope: auth.scope ?? "",
        },
      });
      onChange({ ...auth, access_token: result.access_token, refresh_token: result.refresh_token });
    } catch (e) {
      setAuthError(String(e));
    }
    setAuthorizing(false);
  };

  const isAuthorized = auth.type === "oauth2" && !!auth.access_token;

  return (
    <div className="field" style={{ marginTop: 6 }}>
      <label>Authentication</label>
      <select
        className="admin-input"
        value={auth.type}
        onChange={e => onChange({ ...DEFAULT_AUTH, type: e.target.value as AuthType })}
        style={{ marginTop: 4 }}
      >
        <option value="none">None</option>
        <option value="bearer">Bearer Token</option>
        <option value="apikey">API Key (custom header)</option>
        <option value="basic">Basic Auth (username / password)</option>
        <option value="oauth2">OAuth2</option>
      </select>

      {auth.type === "bearer" && inp("Token", auth.bearer_token ?? "", "bearer_token", "sk-...")}

      {auth.type === "apikey" && <>
        {inp("Header name", auth.api_key_header ?? "", "api_key_header", "X-API-Key")}
        {inp("Header value", auth.api_key_value ?? "", "api_key_value", "your-api-key")}
      </>}

      {auth.type === "basic" && <>
        {inp("Username", auth.basic_username ?? "", "basic_username", "username")}
        {inp("Password", auth.basic_password ?? "", "basic_password", "password", true)}
      </>}

      {auth.type === "oauth2" && <>
        {inp("Authorization URL", auth.authorization_url ?? "", "authorization_url", "https://accounts.google.com/o/oauth2/auth")}
        {inp("Token URL", auth.token_url ?? "", "token_url", "https://oauth2.googleapis.com/token")}
        {inp("Client ID", auth.client_id ?? "", "client_id", "your-client-id")}
        {inp("Client Secret", auth.client_secret ?? "", "client_secret", "your-client-secret", true)}
        {inp("Scope", auth.scope ?? "", "scope", "https://www.googleapis.com/auth/drive.readonly")}

        <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 10 }}>
          <button
            className="btn primary"
            onClick={authorize}
            disabled={authorizing || !auth.authorization_url || !auth.token_url || !auth.client_id}
          >
            {authorizing ? "Waiting for browser…" : "Authorize in Browser"}
          </button>
          {isAuthorized && (
            <span style={{ fontSize: 11, color: "#4ade80" }}>✓ Authorized</span>
          )}
          {!isAuthorized && !authorizing && auth.client_id && (
            <span style={{ fontSize: 11, opacity: 0.45 }}>Not yet authorized</span>
          )}
        </div>
        {isAuthorized && (
          <button className="link-btn" style={{ marginTop: 4, fontSize: 10 }}
            onClick={() => onChange({ ...auth, access_token: "", refresh_token: "" })}>
            Revoke / re-authorize
          </button>
        )}
        {authError && <div style={{ color: "#f87171", fontSize: 11, marginTop: 4 }}>{authError}</div>}
      </>}
    </div>
  );
}

// ── Profiles tab ──────────────────────────────────────────────────────────────

function ProfilesTab({ settings, onChange }: { settings: AppSettings; onChange: (s: AppSettings) => void }) {
  const builtinTools = switchable(useBuiltinTools());
  const [selectedId, setSelectedId] = useState<string | null>(
    settings.profiles[0]?.id ?? null
  );
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<Profile | null>(null);
  const [collapsedSpecCats, setCollapsedSpecCats] = useState<Set<string>>(new Set());
  const [collapsedMcpCats, setCollapsedMcpCats] = useState<Set<string>>(new Set());
  // Skill catalogue — needed so an export can bundle the profile's custom (non-built-in) skills.
  const [allSkills, setAllSkills] = useState<SkillInfo[]>([]);
  useEffect(() => { invoke<SkillInfo[]>("get_skills").then(setAllSkills).catch(() => {}); }, []);

  const selected = settings.profiles.find(p => p.id === selectedId) ?? null;

  const newProfile = () => {
    const firstServer = (settings.servers ?? []).find(s => (s.models ?? []).length > 0);
    const p: Profile = {
      id: uid(),
      name: "New Profile",
      systemPrompt: DEFAULT_SYSTEM_PROMPT,
      model: firstServer?.models?.[0] ?? "",
      serverId: firstServer?.id,
      enabledTools: { ...settings.enabledTools },
      enabledMcpServerIds: [],
      enabledOpenapiSpecIds: [],
      enabledSparqlEndpointIds: [],
      maxTools: settings.maxTools,
    };
    setDraft(p);
    setEditing(true);
    setSelectedId(p.id);
  };

  const editProfile = (p: Profile) => {
    setDraft({ ...p });
    setEditing(true);
    setSelectedId(p.id);
  };

  const saveProfile = () => {
    if (!draft) return;
    const exists = settings.profiles.some(p => p.id === draft.id);
    const profiles = exists
      ? settings.profiles.map(p => p.id === draft.id ? draft : p)
      : [...settings.profiles, draft];
    onChange({ ...settings, profiles });
    setEditing(false);
  };

  const cancelEdit = () => {
    setEditing(false);
    setDraft(null);
    if (!settings.profiles.find(p => p.id === selectedId)) {
      setSelectedId(settings.profiles[0]?.id ?? null);
    }
  };

  const deleteProfile = (id: string) => {
    const profiles = settings.profiles.filter(p => p.id !== id);
    const activeProfileId = settings.activeProfileId === id ? null : settings.activeProfileId;
    onChange({ ...settings, profiles, activeProfileId });
    setSelectedId(profiles[0]?.id ?? null);
    setEditing(false);
    setDraft(null);
  };

  const setActive = (id: string | null) => {
    onChange({ ...settings, activeProfileId: id });
  };

  const [importError, setImportError] = useState("");
  const [importSummary, setImportSummary] = useState<string[]>([]);

  const exportProfile = async (profile: Profile) => {
    // Bundle the profile's CUSTOM skills (with their resource files) — built-ins resolve by id.
    const customIds = (profile.enabledSkillIds ?? []).filter(id => allSkills.some(s => s.id === id && !s.builtin));
    const bundledSkills = await Promise.all(
      customIds.map(id => invoke<SkillBundle>("export_skill_bundle", { id }).catch(() => null))
    ).then(list => list.filter((b): b is SkillBundle => !!b));
    const envelope = buildExportEnvelope(profile, settings.toolRegistry, bundledSkills);
    const json = JSON.stringify(envelope, null, 2);
    const defaultName = profile.name.replace(/[^a-z0-9_-]/gi, "_").toLowerCase();
    const path = await save({
      title: "Export Profile",
      defaultPath: `${defaultName}.json`,
      filters: [{ name: "JSON", extensions: ["json"] }],
    });
    if (!path) return;
    await invoke("write_file_text", { path, content: json });
  };

  const importProfile = async () => {
    setImportError(""); setImportSummary([]);
    const path = await open({ multiple: false, title: "Import Profile", filters: [{ name: "JSON", extensions: ["json"] }] });
    if (typeof path !== "string") return;
    let raw: string;
    try { raw = await invoke<string>("read_file_text", { path }); } catch { setImportError("Could not read file."); return; }
    let parsed: unknown;
    try { parsed = JSON.parse(raw); } catch { setImportError("File is not valid JSON."); return; }
    const bundle = parseImport(parsed);
    if (!bundle) { setImportError("Not a valid LexiChat profile file."); return; }
    // Install any bundled CUSTOM skills to disk first; import_skill returns the final id (it may
    // differ on a collision), so remap the profile's enabledSkillIds onto the installed ids.
    const skillWarnings: string[] = [];
    if (bundle.skills.length) {
      const remap: Record<string, string> = {};
      for (const s of bundle.skills) {
        try {
          const finalId = await invoke<string>("import_skill", { args: {
            id: s.id, name: s.name, description: s.description, category: s.category ?? "",
            requires: s.requires ?? [], body: s.body, resources: s.resources ?? [],
          } });
          if (finalId !== s.id) remap[s.id] = finalId;
        } catch (e) { skillWarnings.push(`Skill "${s.name}" couldn't be installed: ${e}`); }
      }
      if (Object.keys(remap).length && bundle.profile.enabledSkillIds) {
        bundle.profile.enabledSkillIds = bundle.profile.enabledSkillIds.map(id => remap[id] ?? id);
      }
      setAllSkills(await invoke<SkillInfo[]>("get_skills").catch(() => allSkills));
    }
    // Bundles the profile's APIs into the registry, re-links, and reports what still needs setup.
    const result = mergeImport(bundle, settings, uid());
    onChange(result.settings);
    setSelectedId(result.profileId);
    setImportSummary([...result.warnings, ...skillWarnings]);
  };

  const d = draft;

  return (
    <div style={{ display: "flex", height: "100%", overflow: "hidden" }}>
      {/* Profile list */}
      <div style={{
        width: 180, flexShrink: 0, borderRight: "1px solid var(--border)",
        display: "flex", flexDirection: "column", overflow: "hidden",
      }}>
        <div style={{ flex: 1, overflowY: "auto" }}>
          {settings.profiles.length === 0 && (
            <div className="admin-empty" style={{ padding: "16px 12px", fontSize: 11 }}>
              No profiles yet. Create one to save a custom assistant configuration.
            </div>
          )}
          {settings.profiles.map(p => (
            <div
              key={p.id}
              className={`profile-list-item ${selectedId === p.id ? "active" : ""}`}
              onClick={() => { setSelectedId(p.id); setEditing(false); setDraft(null); }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span style={{ fontSize: 13 }}>🤖</span>
                <span style={{ flex: 1, fontSize: 12, fontWeight: 500, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {p.name}
                </span>
                {settings.activeProfileId === p.id && (
                  <span style={{ fontSize: 9, color: "#4ade80", fontWeight: 700 }}>●</span>
                )}
              </div>
              {p.model && (
                <div style={{ fontSize: 10, opacity: 0.45, fontFamily: "monospace", marginTop: 2, paddingLeft: 19 }}>
                  {p.model.split(":")[0]}
                </div>
              )}
            </div>
          ))}
        </div>
        <div style={{ padding: 8, borderTop: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 6 }}>
          <button className="btn primary" style={{ width: "100%", fontSize: 11 }} onClick={newProfile}>
            + New Profile
          </button>
          <button className="btn" style={{ width: "100%", fontSize: 11 }} onClick={importProfile}>
            Import Profile
          </button>
          {importError && <div style={{ color: "#f87171", fontSize: 11 }}>{importError}</div>}
          {importSummary.length > 0 && (
            <div style={{ marginTop: 6, padding: "6px 8px", borderRadius: 6, fontSize: 10,
              background: "rgba(245,158,11,0.12)", border: "1px solid rgba(245,158,11,0.35)" }}>
              <div style={{ fontWeight: 600, marginBottom: 2 }}>Imported — a few things to finish:</div>
              <ul style={{ margin: 0, paddingLeft: 14 }}>
                {importSummary.map((w, i) => <li key={i}>{w}</li>)}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Detail / edit pane */}
      <div style={{ flex: 1, overflow: "hidden", display: "flex", flexDirection: "column" }}>
        {!selected && !editing && (
          <div className="admin-empty" style={{ margin: "auto" }}>Select a profile or create a new one.</div>
        )}

        {(selected || editing) && !editing && (
          <div style={{ flex: 1, overflowY: "auto", padding: "16px 20px" }}>
            <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", marginBottom: 16 }}>
              <div>
                <div style={{ fontSize: 16, fontWeight: 700 }}>{selected!.name}</div>
                {selected!.model && <div style={{ fontSize: 11, opacity: 0.5, fontFamily: "monospace", marginTop: 2 }}>{selected!.model}</div>}
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button className="btn" onClick={() => exportProfile(selected!)}>Export</button>
                <button className="btn" onClick={() => editProfile(selected!)}>Edit</button>
                <button
                  className="btn primary"
                  style={{ background: settings.activeProfileId === selected!.id ? "#4ade8033" : undefined,
                    borderColor: settings.activeProfileId === selected!.id ? "#4ade80" : undefined }}
                  onClick={() => setActive(settings.activeProfileId === selected!.id ? null : selected!.id)}
                >
                  {settings.activeProfileId === selected!.id ? "● Active" : "Set Active"}
                </button>
              </div>
            </div>

            <div className="field" style={{ marginBottom: 14 }}>
              <label>System Prompt</label>
              <div style={{
                background: "var(--surface2)", borderRadius: 6, padding: "8px 10px",
                fontSize: 11, fontFamily: "monospace", whiteSpace: "pre-wrap",
                lineHeight: 1.5, maxHeight: 160, overflowY: "auto", opacity: 0.8,
              }}>
                {selected!.systemPrompt}
              </div>
            </div>

            <div className="field field-sep" style={{ marginBottom: 14 }}>
              <label>Enabled Tools</label>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                {builtinTools.filter(t => selected!.enabledTools[t.name] !== false).map(t => (
                  <span key={t.name} style={{
                    fontSize: 10, padding: "2px 7px", borderRadius: 10,
                    background: "var(--purple-bg)", border: "1px solid var(--purple-border)", color: "var(--purple)"
                  }}>{t.icon} {t.label}</span>
                ))}
              </div>
            </div>

            {settings.toolRegistry.openapiSpecs.filter(s => !BUILTIN_OPENAPI_SPEC_IDS.has(s.id)).length > 0 && (
              <div className="field field-sep" style={{ marginBottom: 14 }}>
                <label>OpenAPI Services</label>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                  {settings.toolRegistry.openapiSpecs
                    .filter(s => selected!.enabledOpenapiSpecIds.includes(s.id))
                    .map(s => (
                      <span key={s.id} style={{
                        fontSize: 10, padding: "2px 7px", borderRadius: 10,
                        background: "var(--purple-bg)", border: "1px solid var(--purple-border)", color: "var(--purple)"
                      }}>🌐 {s.title}</span>
                    ))}
                  {settings.toolRegistry.openapiSpecs.filter(s => selected!.enabledOpenapiSpecIds.includes(s.id)).length === 0 && (
                    <span style={{ fontSize: 11, opacity: 0.5 }}>None selected</span>
                  )}
                </div>
              </div>
            )}

            {settings.toolRegistry.sparqlEndpoints.length > 0 && (
              <div className="field field-sep" style={{ marginBottom: 14 }}>
                <label>SPARQL Endpoints</label>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                  {settings.toolRegistry.sparqlEndpoints
                    .filter(s => (selected!.enabledSparqlEndpointIds ?? []).includes(s.id))
                    .map(s => (
                      <span key={s.id} style={{
                        fontSize: 10, padding: "2px 7px", borderRadius: 10,
                        background: "var(--purple-bg)", border: "1px solid var(--purple-border)", color: "var(--purple)"
                      }}>🔗 {s.title}</span>
                    ))}
                  {(selected!.enabledSparqlEndpointIds ?? []).filter(id => settings.toolRegistry.sparqlEndpoints.some(s => s.id === id)).length === 0 && (
                    <span style={{ fontSize: 11, opacity: 0.5 }}>None selected</span>
                  )}
                </div>
              </div>
            )}

            {settings.toolRegistry.mcpServers.length > 0 && (
              <div className="field field-sep" style={{ marginBottom: 14 }}>
                <label>MCP Servers</label>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                  {settings.toolRegistry.mcpServers
                    .filter(s => selected!.enabledMcpServerIds.includes(s.id))
                    .map(s => (
                      <span key={s.id} style={{
                        fontSize: 10, padding: "2px 7px", borderRadius: 10,
                        background: "var(--purple-bg)", border: "1px solid var(--purple-border)", color: "var(--purple)"
                      }}>🔌 {s.name}</span>
                    ))}
                  {settings.toolRegistry.mcpServers.filter(s => selected!.enabledMcpServerIds.includes(s.id)).length === 0 && (
                    <span style={{ fontSize: 11, opacity: 0.5 }}>None selected</span>
                  )}
                </div>
              </div>
            )}

            <button className="btn" style={{ color: "#f87171", borderColor: "#f8717133", marginTop: 8 }}
              onClick={() => deleteProfile(selected!.id)}>
              Delete Profile
            </button>
          </div>
        )}

        {editing && d && (
          <div style={{ flex: 1, overflowY: "auto", padding: "16px 20px" }}>
            <div className="field" style={{ marginBottom: 12 }}>
              <label>Profile Name</label>
              <input className="admin-input" value={d.name}
                onChange={e => setDraft({ ...d, name: e.target.value })}
                placeholder="e.g. Code Assistant" />
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label>System Prompt</label>
              <textarea className="admin-input" value={d.systemPrompt}
                onChange={e => setDraft({ ...d, systemPrompt: e.target.value })}
                rows={7} style={{ fontFamily: "monospace", fontSize: 11, resize: "vertical" }} />
              <button className="link-btn" style={{ marginTop: 4 }}
                onClick={() => setDraft({ ...d, systemPrompt: DEFAULT_SYSTEM_PROMPT })}>
                Reset to default
              </button>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label>Saved Prompts</label>
              <div style={{ fontSize: 12, color: "var(--text-secondary)", lineHeight: 1.5 }}>
                {(d.prompts?.length ?? 0) === 0
                  ? "No saved prompts. Add reusable prompts from the Prompts menu (library icon) next to the message box."
                  : `${d.prompts!.length} saved prompt${d.prompts!.length === 1 ? "" : "s"}. Manage them from the Prompts menu next to the message box; they travel with this profile on export.`}
              </div>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label>Default Model</label>
              <select className="admin-input"
                value={d.model ? `${d.serverId ?? ""}${d.model}` : ""}
                onChange={e => {
                  const v = e.target.value;
                  if (!v) { setDraft({ ...d, model: "", serverId: undefined }); return; }
                  const i = v.indexOf("");
                  setDraft({ ...d, serverId: v.slice(0, i), model: v.slice(i + 1) });
                }}>
                <option value="">— pick when chatting —</option>
                {(settings.servers ?? []).map(s => {
                  const ms = s.models ?? [];
                  if (ms.length === 0) return null;
                  return (
                    <optgroup key={s.id} label={s.name}>
                      {ms.map(m => <option key={s.id + m} value={`${s.id}${m}`}>{s.name} / {m}</option>)}
                    </optgroup>
                  );
                })}
              </select>
            </div>

            <div className="field field-sep" style={{ marginBottom: 12 }}>
              <label>Tools</label>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
                {builtinTools.map(t => (
                  <label key={t.name} style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", fontSize: 12 }}>
                    <input type="checkbox"
                      checked={d.enabledTools[t.name] !== false}
                      onChange={e => setDraft({ ...d, enabledTools: { ...d.enabledTools, [t.name]: e.target.checked } })}
                      className="admin-checkbox" />
                    <span>{t.icon}</span>
                    <span>{t.label}</span>
                  </label>
                ))}
              </div>
            </div>

            {settings.toolRegistry.openapiSpecs.length > 0 && (
              <div className="field field-sep" style={{ marginBottom: 12 }}>
                <label>OpenAPI Services</label>
                <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 6 }}>
                  Select which services this profile can access.
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {(() => {
                    const UNCAT = "Uncategorised";
                    const specs = settings.toolRegistry.openapiSpecs;
                    const grouped = new Map<string, typeof specs>();
                    for (const sp of specs) {
                      const cat = (sp.category || "").trim() || UNCAT;
                      if (!grouped.has(cat)) grouped.set(cat, []);
                      grouped.get(cat)!.push(sp);
                    }
                    const cats = [...grouped.keys()].sort((a, b) =>
                      a === UNCAT ? 1 : b === UNCAT ? -1 : a.localeCompare(b));
                    const single = cats.length === 1;
                    const specRow = (sp: typeof specs[number]) => (
                      <label key={sp.id} style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", fontSize: 12 }}>
                        <input type="checkbox" className="admin-checkbox"
                          checked={d.enabledOpenapiSpecIds.includes(sp.id)}
                          onChange={e => setDraft({ ...d, enabledOpenapiSpecIds: e.target.checked
                            ? [...d.enabledOpenapiSpecIds, sp.id]
                            : d.enabledOpenapiSpecIds.filter(id => id !== sp.id) })} />
                        <span>🌐 {sp.title}</span>
                        {BUILTIN_OPENAPI_SPEC_IDS.has(sp.id) && (
                          <span style={{ fontSize: 10, opacity: 0.4 }}>(built-in)</span>
                        )}
                      </label>
                    );
                    return cats.map(cat => {
                      const isCollapsed = !single && collapsedSpecCats.has(cat);
                      const items = grouped.get(cat)!;
                      return (
                        <div key={cat} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                          {!single && (
                            <button type="button" onClick={() => setCollapsedSpecCats(prev => {
                              const next = new Set(prev);
                              next.has(cat) ? next.delete(cat) : next.add(cat);
                              return next;
                            })} style={{ display: "flex", alignItems: "center", gap: 6, width: "100%", background: "none", border: "none", cursor: "pointer", padding: "4px 0", marginTop: 4, color: "var(--text-tertiary)", fontSize: 10, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                              <span style={{ fontSize: 8, transform: isCollapsed ? "rotate(-90deg)" : "none", transition: "transform .12s" }}>▼</span>
                              {cat}
                              <span style={{ fontWeight: 400, opacity: 0.7 }}>({items.length})</span>
                            </button>
                          )}
                          {!isCollapsed && items.map(specRow)}
                        </div>
                      );
                    });
                  })()}
                </div>
              </div>
            )}

            {settings.toolRegistry.sparqlEndpoints.length > 0 && (
              <div className="field field-sep" style={{ marginBottom: 12 }}>
                <label>SPARQL Endpoints</label>
                <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 6 }}>
                  Select which linked-data endpoints this profile can query.
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {settings.toolRegistry.sparqlEndpoints.map(sp => (
                    <label key={sp.id} style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", fontSize: 12 }}>
                      <input type="checkbox" className="admin-checkbox"
                        checked={(d.enabledSparqlEndpointIds ?? []).includes(sp.id)}
                        onChange={e => setDraft({ ...d, enabledSparqlEndpointIds: e.target.checked
                          ? [...(d.enabledSparqlEndpointIds ?? []), sp.id]
                          : (d.enabledSparqlEndpointIds ?? []).filter(id => id !== sp.id) })} />
                      <span>🔗 {sp.title}</span>
                      {BUILTIN_SPARQL_ENDPOINT_IDS.has(sp.id) && (
                        <span style={{ fontSize: 10, opacity: 0.4 }}>(built-in)</span>
                      )}
                    </label>
                  ))}
                </div>
              </div>
            )}

            {settings.toolRegistry.mcpServers.length > 0 && (
              <div className="field field-sep" style={{ marginBottom: 12 }}>
                <label>MCP Servers</label>
                <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 6 }}>
                  Select which MCP servers this profile can use.
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {(() => {
                    const groups = groupByCategory(settings.toolRegistry.mcpServers, s => s.category);
                    const single = groups.length === 1;
                    return groups.map(([cat, items]) => {
                      const isCollapsed = !single && collapsedMcpCats.has(cat);
                      return (
                        <div key={cat} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                          {!single && (
                            <button type="button" onClick={() => setCollapsedMcpCats(prev => {
                              const next = new Set(prev);
                              next.has(cat) ? next.delete(cat) : next.add(cat);
                              return next;
                            })} style={{ display: "flex", alignItems: "center", gap: 6, width: "100%", background: "none", border: "none", cursor: "pointer", padding: "4px 0", marginTop: 4, color: "var(--text-tertiary)", fontSize: 10, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                              <span style={{ fontSize: 8, transform: isCollapsed ? "rotate(-90deg)" : "none", transition: "transform .12s" }}>▼</span>
                              {cat}
                              <span style={{ fontWeight: 400, opacity: 0.7 }}>({items.length})</span>
                            </button>
                          )}
                          {!isCollapsed && items.map(srv => (
                            <label key={srv.id} style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", fontSize: 12 }}>
                              <input type="checkbox" className="admin-checkbox"
                                checked={d.enabledMcpServerIds.includes(srv.id)}
                                onChange={e => setDraft({ ...d, enabledMcpServerIds: e.target.checked
                                  ? [...d.enabledMcpServerIds, srv.id]
                                  : d.enabledMcpServerIds.filter(id => id !== srv.id) })} />
                              <span>🔌 {srv.name}</span>
                            </label>
                          ))}
                        </div>
                      );
                    });
                  })()}
                </div>
              </div>
            )}

            <div className="field field-sep" style={{ marginBottom: 12 }}>
              <label>Max Tools per Query</label>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 4 }}>
                <button className="stepper-btn" onClick={() => setDraft({ ...d, maxTools: Math.max(5, d.maxTools - 5) })}>−</button>
                <span style={{ fontFamily: "monospace", fontSize: 14, fontWeight: 600, minWidth: 28, textAlign: "center" }}>{d.maxTools}</span>
                <button className="stepper-btn" onClick={() => setDraft({ ...d, maxTools: Math.min(100, d.maxTools + 5) })}>+</button>
              </div>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
                <input type="checkbox" className="admin-checkbox"
                  checked={(d.wikiEnabled ?? settings.wikiEnabled) === true}
                  onChange={e => setDraft({ ...d, wikiEnabled: e.target.checked })} />
                <span>🧠 Persistent Wiki Memory</span>
              </label>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4 }}>
                Give this profile the wiki tools to store and recall knowledge across chats.
                {d.wikiEnabled == null && " Currently following the global default."}
              </div>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label>Tool Result Limit (characters)</label>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 4 }}>
                <button className="stepper-btn"
                  onClick={() => setDraft({ ...d, toolResultLimit: Math.max(2000, (d.toolResultLimit ?? 6000) - 2000) })}>−</button>
                <span style={{ fontFamily: "monospace", fontSize: 14, fontWeight: 600, minWidth: 52, textAlign: "center" }}>{d.toolResultLimit ?? 6000}</span>
                <button className="stepper-btn"
                  onClick={() => setDraft({ ...d, toolResultLimit: Math.min(50000, (d.toolResultLimit ?? 6000) + 2000) })}>+</button>
              </div>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4 }}>
                How much of each tool/API response the model sees before it's truncated. Raise it for
                data-heavy APIs that return large JSON (e.g. Parliament membership lists); lower it to
                save context. Default 6000.
              </div>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label>Web Tool Call Limit (per turn)</label>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 4 }}>
                <button className="stepper-btn"
                  onClick={() => setDraft({ ...d, webToolCap: Math.max(2, (d.webToolCap ?? 10) - 2) })}>−</button>
                <span style={{ fontFamily: "monospace", fontSize: 14, fontWeight: 600, minWidth: 28, textAlign: "center" }}>{d.webToolCap ?? 10}</span>
                <button className="stepper-btn"
                  onClick={() => setDraft({ ...d, webToolCap: Math.min(50, (d.webToolCap ?? 10) + 2) })}>+</button>
              </div>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4 }}>
                Max <code>web_search</code> + <code>fetch_webpage</code> calls in a single turn — a runaway
                guard. Raise it for research/scraping that legitimately fetches many pages; the overall
                per-turn tool cap still applies. Default 10.
              </div>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label className="admin-checkbox-label" style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
                <input type="checkbox" className="admin-checkbox"
                  checked={d.allowCodeTools === true}
                  onChange={e => setDraft({ ...d, allowCodeTools: e.target.checked })} />
                <span>🛠️ Allow code to call tools</span>
              </label>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4 }}>
                Let sandboxed Python (run_python) call this profile's registered tools via
                <code> call_tool()</code> / <code>list_tools()</code> — the model can fetch, chain and
                aggregate across APIs/MCP in one code block. Off by default: it lets code invoke any
                tool this profile enables. Requires the run_python master switch.
              </div>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label className="admin-checkbox-label" style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
                <input type="checkbox" className="admin-checkbox"
                  checked={d.mcpWithoutAsking === true}
                  onChange={e => setDraft({ ...d, mcpWithoutAsking: e.target.checked })} />
                <span>🔌 Run MCP tools without asking</span>
              </label>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4 }}>
                In chats with this profile, its MCP servers' tools run with no approval prompt, even
                ones a server marks as destructive. Other tools (file changes, Python, APIs) still ask,
                and scheduled jobs still need their own permissions. Only for servers you trust
                completely, such as apps in a sandboxed container: it covers every MCP server this
                profile uses, including ones you add later. Importing a profile never switches it on.
              </div>
              {d.mcpWithoutAsking === true && (
                <div role="alert" style={{ fontSize: 11, color: "#b45309", marginTop: 4 }}>
                  On: the model can change or delete things through these servers without asking you.
                </div>
              )}
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <label className="admin-checkbox-label" style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
                <input type="checkbox" className="admin-checkbox"
                  checked={d.verifyBeforeDone === true}
                  onChange={e => setDraft({ ...d, verifyBeforeDone: e.target.checked })} />
                <span>✅ Verify before reporting done</span>
              </label>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginTop: 4 }}>
                After a turn that used tools reaches its answer, run one extra grounded pass that
                re-reads the state it claims to have changed and confirms — or corrects — the result.
                Guards against declaring success while having failed, or summarising a partial list as
                complete. Adds a short "Verifying…" step; off by default. Best for tasks that write
                data or must cover a whole list.
              </div>
            </div>

            <div className="field field-sep" style={{ marginBottom: 12 }}>
              <label>Chat Defaults</label>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 8 }}>
                New chats in this profile start with these settings (can still be changed per chat).
              </div>
              <ChatParamsDefaults
                params={d.chatParams ?? DEFAULT_CHAT_PARAMS}
                onChange={cp => setDraft({ ...d, chatParams: cp })}
              />
              {d.chatParams && (
                <button className="link-btn" style={{ marginTop: 4 }}
                  onClick={() => setDraft({ ...d, chatParams: undefined })}>
                  Reset to global defaults
                </button>
              )}
            </div>

            <div className="field field-sep" style={{ marginBottom: 12 }}>
              <label>Context Variables</label>
              <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 8, lineHeight: 1.5 }}>
                Name/value pairs injected into every conversation as facts about you. The AI uses them automatically when relevant — e.g. <em>location</em>, <em>timezone</em>, <em>name</em>, <em>occupation</em>.
              </div>
              <ContextVarsEditor
                vars={d.contextVars ?? []}
                onChange={vars => setDraft({ ...d, contextVars: vars })}
              />
            </div>

            <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
              <button className="btn" onClick={cancelEdit}>Cancel</button>
              <button className="btn primary" onClick={saveProfile} disabled={!d.name.trim()}>Save Profile</button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ── Context Vars Editor ───────────────────────────────────────────────────────

const SUGGESTED_VARS = [
  { name: "name",         placeholder: "e.g. Alex" },
  { name: "location",     placeholder: "e.g. Gravesend, UK" },
  { name: "timezone",     placeholder: "e.g. Europe/London" },
  { name: "language",     placeholder: "e.g. British English" },
  { name: "units",        placeholder: "e.g. metric" },
  { name: "currency",     placeholder: "e.g. GBP" },
  { name: "date_format",  placeholder: "e.g. DD/MM/YYYY" },
  { name: "occupation",   placeholder: "e.g. Software Developer" },
  { name: "expertise",    placeholder: "e.g. expert / intermediate / beginner" },
  { name: "os",           placeholder: "e.g. macOS Sequoia" },
  { name: "stack",        placeholder: "e.g. Rust, TypeScript, React" },
  { name: "current_project", placeholder: "e.g. LexiChat — Tauri/Rust AI app" },
  { name: "company",      placeholder: "e.g. Acme Ltd" },
  { name: "industry",     placeholder: "e.g. Technology" },
  { name: "writing_tone", placeholder: "e.g. professional but friendly" },
  { name: "interests",    placeholder: "e.g. history, cycling, jazz" },
];

function ContextVarsEditor({ vars, onChange }: { vars: ContextVar[]; onChange: (v: ContextVar[]) => void }) {
  const [showSuggestions, setShowSuggestions] = useState(false);

  const update = (i: number, field: "name" | "value", val: string) => {
    const next = vars.map((v, idx) => idx === i ? { ...v, [field]: val } : v);
    onChange(next);
  };

  const remove = (i: number) => onChange(vars.filter((_, idx) => idx !== i));

  const add = (name = "", value = "") => onChange([...vars, { name, value }]);

  const addSuggestion = (name: string) => {
    if (!vars.some(v => v.name === name)) add(name, "");
    setShowSuggestions(false);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      {vars.map((v, i) => (
        <div key={i} style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <input
            className="admin-input"
            value={v.name}
            onChange={e => update(i, "name", e.target.value)}
            placeholder="name"
            style={{ width: 130, flexShrink: 0, fontFamily: "monospace", fontSize: 11 }}
          />
          <input
            className="admin-input"
            value={v.value}
            onChange={e => update(i, "value", e.target.value)}
            placeholder={SUGGESTED_VARS.find(s => s.name === v.name)?.placeholder ?? "value"}
            style={{ flex: 1, fontSize: 12 }}
          />
          <button
            className="icon-btn"
            onClick={() => remove(i)}
            title="Remove"
            style={{ flexShrink: 0, color: "var(--text-tertiary)" }}
          >✕</button>
        </div>
      ))}

      <div style={{ display: "flex", gap: 6, marginTop: 2, position: "relative" }}>
        <button className="btn" style={{ fontSize: 11 }} onClick={() => add()}>+ Add variable</button>
        <button className="btn" style={{ fontSize: 11 }} onClick={() => setShowSuggestions(s => !s)}>
          Suggestions ▾
        </button>
        {showSuggestions && (
          <div style={{
            position: "absolute", top: "calc(100% + 4px)", left: 0, zIndex: 50,
            background: "var(--bg-primary)", border: "1px solid var(--border)",
            borderRadius: 10, padding: "6px 0", minWidth: 200,
            boxShadow: "0 8px 24px rgba(0,0,0,0.15)", maxHeight: 260, overflowY: "auto"
          }}>
            {SUGGESTED_VARS.map(s => {
              const already = vars.some(v => v.name === s.name);
              return (
                <button
                  key={s.name}
                  onClick={() => !already && addSuggestion(s.name)}
                  style={{
                    display: "flex", alignItems: "center", justifyContent: "space-between",
                    width: "100%", padding: "6px 12px", background: "none", border: "none",
                    cursor: already ? "default" : "pointer", textAlign: "left",
                    opacity: already ? 0.4 : 1, gap: 8,
                  }}
                >
                  <span style={{ fontFamily: "monospace", fontSize: 11 }}>{s.name}</span>
                  {already && <span style={{ fontSize: 10, color: "var(--text-tertiary)" }}>added</span>}
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

// ── Tools tab ─────────────────────────────────────────────────────────────────

interface JournalStatus { enabled: boolean; runs: number; bytes: number; keep_days: number }

/** Run journals (harness item 20). The switch lives in Rust, not in `settings`: scheduled jobs
 *  run before this window has loaded, and must not record when it is off. */
export function RunJournalSetting() {
  const [status, setStatus] = useState<JournalStatus | null>(null);
  const [error, setError] = useState("");
  const run = (command: string, args?: Record<string, unknown>) =>
    invoke<JournalStatus>(command, args).then(s => { setStatus(s ?? null); setError(""); }, e => setError(String(e)));
  useEffect(() => { void run("journal_status"); }, []);
  const deleteAll = () => {
    if (confirm("Delete all run journals? Your chats and job results are kept. This can't be undone.")) void run("delete_journals");
  };
  const size = status ? (status.bytes < 1e6 ? `${Math.ceil(status.bytes / 1e3)} KB` : `${(status.bytes / 1e6).toFixed(1)} MB`) : "";
  return (
    <div className="admin-row">
      <label style={{ display: "contents", cursor: "pointer" }}>
        <input type="checkbox" className="admin-checkbox" checked={status?.enabled === true} disabled={!status}
          onChange={e => void run("set_journal_enabled", { args: { enabled: e.target.checked } })} />
        <span className="tool-icon">📓</span>
        <div className="admin-row-text">
          <span className="admin-row-title">Keep a journal of each run</span>
          <span className="admin-row-sub">
            Records what the model said, the tools it called and their results, so a problem can be looked into later.
            Journals stay on this computer, with keys and tokens removed, for {status?.keep_days ?? 14} days. Deleting a chat or
            job deletes its journals. Changes apply from the next run.
            {status && status.runs > 0 && ` Now: ${status.runs} ${status.runs === 1 ? "run" : "runs"}, ${size}.`}
          </span>
          {error && <span className="admin-row-sub" role="alert" style={{ color: "#ef4444" }}>{error}</span>}
        </div>
      </label>
      {status && status.runs > 0 && <button className="btn" onClick={deleteAll}>Delete all</button>}
    </div>
  );
}

export function ToolsTab({ settings, onChange }: { settings: AppSettings; onChange: (s: AppSettings) => void }) {
  const builtinTools = switchable(useBuiltinTools());
  const setToolEnabled = (name: string, val: boolean) =>
    onChange({ ...settings, enabledTools: { ...settings.enabledTools, [name]: val } });
  const setMaxTools = (v: number) => onChange({ ...settings, maxTools: v });
  const setWebSearchResults = (v: number) => onChange({ ...settings, webSearchResults: v });
  const setMaxSteps = (v: number) => onChange({ ...settings, maxSteps: v });
  const setWikiEnabled = (val: boolean) => onChange({ ...settings, wikiEnabled: val });

  return (
    <div className="admin-scroll">
      <section className="admin-section">
        <div className="admin-section-header">
          <span className="admin-section-icon">⚡</span>
          <span className="admin-section-title">BUILT-IN</span>
        </div>
        {builtinTools.map(t => (
          <label key={t.name} className="admin-row" style={{ cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={globallyOn(t, settings.enabledTools)}
              onChange={e => setToolEnabled(t.name, e.target.checked)}
              className="admin-checkbox"
            />
            <span className="tool-icon">{t.icon}</span>
            <div className="admin-row-text">
              <span className="admin-row-title">{t.label}</span>
              <span className="admin-row-sub">
                {t.name === "run_python"
                  ? "Global master switch. Executes LLM-written Python in a sandbox; asks for approval before the first run each session. Profiles can opt out individually."
                  : t.name === "generate_image"
                  ? "Global master switch. Creates images offline via a local stable-diffusion.cpp model — no cloud, no separate app. Turn on, then set it up in the 🎨 Images tab."
                  : t.name}
              </span>
            </div>
          </label>
        ))}
        {settings.enabledTools.fetch_webpage !== false && (
          <label className="admin-row" style={{ cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={settings.webReaderFallback === true}
              onChange={e => onChange({ ...settings, webReaderFallback: e.target.checked })}
              className="admin-checkbox"
              data-testid="web-reader-fallback"
            />
            <span className="tool-icon">🌍</span>
            <div className="admin-row-text">
              <span className="admin-row-title">Fetch blocked pages through Jina Reader</span>
              <span className="admin-row-sub">Off by default. When a page blocks LexiChat or needs JavaScript, send its address to the Jina Reader service (r.jina.ai), which loads the page on its servers and returns the text. Jina sees every address sent this way. Applies to chats and to jobs saved afterwards.</span>
            </div>
          </label>
        )}
        {settings.enabledTools.run_python === true && (
          <label className="admin-row" style={{ cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={settings.alwaysAllowCodeExec === true}
              onChange={e => onChange({ ...settings, alwaysAllowCodeExec: e.target.checked })}
              className="admin-checkbox"
            />
            <span className="tool-icon">🔓</span>
            <div className="admin-row-text">
              <span className="admin-row-title">Run every Python script without asking</span>
              <span className="admin-row-sub">Off by default: each script the assistant writes is shown to you before it runs. When on, every script runs unseen, with access to your allowed folders and attached files. Deletes, overwrites, sends and API writes a script asks for still need your approval.</span>
            </div>
          </label>
        )}
        <label className="admin-row" style={{ cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={settings.promptNotifications !== false}
            onChange={e => onChange({ ...settings, promptNotifications: e.target.checked })}
            className="admin-checkbox"
            data-testid="prompt-notifications"
          />
          <span className="tool-icon">🔔</span>
          <div className="admin-row-text">
            <span className="admin-row-title">Notify me when LexiChat needs my OK</span>
            <span className="admin-row-sub">On by default. When a tool needs your approval (or a key) and LexiChat isn't in front, show a system notification. The Dock badge and the menu-bar icon show it either way.</span>
          </div>
        </label>
      </section>

      <section className="admin-section">
        <div className="admin-section-header">
          <span className="admin-section-icon">📖</span>
          <span className="admin-section-title">WIKI MEMORY</span>
        </div>
        <label className="admin-row" style={{ cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={settings.wikiEnabled === true}
            onChange={e => setWikiEnabled(e.target.checked)}
            className="admin-checkbox"
          />
          <span className="tool-icon">📖</span>
          <div className="admin-row-text">
            <span className="admin-row-title">Persistent Wiki Memory (global default)</span>
            <span className="admin-row-sub">Gives the model wiki_read, wiki_write, wiki_append, wiki_patch, wiki_search, wiki_list, wiki_delete and wiki_lint tools to store and recall knowledge across conversations. Stored as markdown files in LexiChat's data folder. Individual profiles can override this in their settings.</span>
          </div>
        </label>
      </section>

      <section className="admin-section">
        <div className="admin-section-header">
          <span className="admin-section-icon">🔍</span>
          <span className="admin-section-title">DEBUGGING</span>
        </div>
        <label className="admin-row" style={{ cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={settings.debugFullContext === true}
            onChange={e => onChange({ ...settings, debugFullContext: e.target.checked })}
            className="admin-checkbox"
          />
          <span className="tool-icon">🔍</span>
          <div className="admin-row-text">
            <span className="admin-row-title">Capture full context in the Debug panel</span>
            <span className="admin-row-sub">The Debug panel always shows how big each step's context is and what it is made of. Turn this on to also capture the text itself — every system prompt, tool schema and message exactly as sent. Off by default: a long tool-heavy turn holds tens of MB in memory, and everything the run touched (API responses, file contents) appears on screen.</span>
          </div>
        </label>
        <RunJournalSetting />
      </section>

      <section className="admin-section">
        <div className="admin-section-header">
          <span className="admin-section-icon">⚙</span>
          <span className="admin-section-title">QUERY SETTINGS</span>
        </div>
        <div className="admin-row" style={{ flexDirection: "column", alignItems: "flex-start", gap: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, width: "100%" }}>
            <div style={{ flex: 1 }}>
              <div className="admin-row-title">Tools sent to model per query</div>
              <div className="admin-row-sub">Only the most relevant tools are selected when this limit is exceeded.</div>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button className="stepper-btn" onClick={() => setMaxTools(Math.max(5, settings.maxTools - 5))}>−</button>
              <span style={{ fontSize: 14, fontWeight: 600, fontFamily: "monospace", minWidth: 28, textAlign: "center" }}>{settings.maxTools}</span>
              <button className="stepper-btn" onClick={() => setMaxTools(Math.min(100, settings.maxTools + 5))}>+</button>
            </div>
          </div>
          {settings.maxTools !== 30 && (
            <button className="link-btn" onClick={() => setMaxTools(30)}>Reset to default (30)</button>
          )}
        </div>
        <div className="admin-row" style={{ flexDirection: "column", alignItems: "flex-start", gap: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, width: "100%" }}>
            <div style={{ flex: 1 }}>
              <div className="admin-row-title">Web search results</div>
              <div className="admin-row-sub">Number of results returned per web_search call.</div>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button className="stepper-btn" onClick={() => setWebSearchResults(Math.max(1, settings.webSearchResults - 1))}>−</button>
              <span style={{ fontSize: 14, fontWeight: 600, fontFamily: "monospace", minWidth: 28, textAlign: "center" }}>{settings.webSearchResults}</span>
              <button className="stepper-btn" onClick={() => setWebSearchResults(Math.min(20, settings.webSearchResults + 1))}>+</button>
            </div>
          </div>
          {settings.webSearchResults !== 10 && (
            <button className="link-btn" onClick={() => setWebSearchResults(10)}>Reset to default (10)</button>
          )}
        </div>
        <div className="admin-row" style={{ flexDirection: "column", alignItems: "flex-start", gap: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, width: "100%" }}>
            <div style={{ flex: 1 }}>
              <div className="admin-row-title">Max agent steps</div>
              <div className="admin-row-sub">Tool-calling rounds the agent may take before it must answer. Raise for deep multi-source research, or set to No limit (runaway loops are still stopped by the built-in loop guards).</div>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button className="stepper-btn" disabled={settings.maxSteps === 0}
                onClick={() => setMaxSteps(Math.max(5, (settings.maxSteps ?? 20) - 5))}>−</button>
              <span style={{ fontSize: 14, fontWeight: 600, fontFamily: "monospace", minWidth: 40, textAlign: "center" }}>
                {settings.maxSteps === 0 ? "∞" : (settings.maxSteps ?? 20)}
              </span>
              <button className="stepper-btn" disabled={settings.maxSteps === 0}
                onClick={() => setMaxSteps(Math.min(200, (settings.maxSteps ?? 20) + 5))}>+</button>
            </div>
          </div>
          <div style={{ display: "flex", gap: 12 }}>
            <button className="link-btn" onClick={() => setMaxSteps(settings.maxSteps === 0 ? 20 : 0)}>
              {settings.maxSteps === 0 ? "Set a numeric limit" : "No limit (∞)"}
            </button>
            {settings.maxSteps !== 20 && settings.maxSteps !== 0 && (
              <button className="link-btn" onClick={() => setMaxSteps(20)}>Reset to default (20)</button>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}

// ── Models tab ────────────────────────────────────────────────────────────────

// One installed Ollama model's runtime facts (size on disk, whether it's currently loaded).
interface ManagedInfo { size: number; loaded: boolean }
// Live progress of a model pull.
interface PullState { name: string; status: string; completed: number; total: number }

function fmtSize(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return bytes > 0 ? `${Math.round(bytes / 1e3)} KB` : "";
}

function ModelsTab({ settings, onChange }: { settings: AppSettings; onChange: (s: AppSettings) => void }) {
  const [newModel, setNewModel] = useState<Record<string, string>>({});
  const [search, setSearch] = useState<Record<string, string>>({});
  const [refreshing, setRefreshing] = useState("");
  // The model whose limits are open, as [server id, model name].
  const [openLimits, setOpenLimits] = useState<[string, string] | null>(null);
  // Ollama runtime facts per server: modelName -> {size, loaded}. Only local servers have these.
  const [managed, setManaged] = useState<Record<string, Record<string, ManagedInfo>>>({});
  // In-flight pull per server (null = none). Progress arrives on the "model-pull" event.
  const [pull, setPull] = useState<Record<string, PullState | null>>({});
  const servers = settings.servers ?? [];

  const patch = (id: string, p: Partial<ServerConfig>) =>
    onChange({ ...settings, servers: servers.map(s => s.id === id ? { ...s, ...p } : s) });

  // Load Ollama sizes + loaded status for every local server on open.
  const loadManaged = async (s: ServerConfig) => {
    if (s.provider !== "ollama") return;
    try {
      const rows = await invoke<{ name: string; size: number; loaded: boolean }[]>(
        "list_managed_models", { args: { base_url: s.baseUrl, provider: s.provider, api_key: null } });
      setManaged(prev => ({ ...prev, [s.id]: Object.fromEntries(rows.map(r => [r.name, { size: r.size, loaded: r.loaded }])) }));
    } catch { /* server unreachable */ }
  };
  useEffect(() => { servers.forEach(loadManaged); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Only one pull runs at a time (shared cancel flag), so a ref to the pulling server is enough to
  // route the anonymous "model-pull" events without stale-closure gymnastics.
  const pullingServer = useRef<string | null>(null);
  const serversRef = useRef(servers); serversRef.current = servers;
  useEffect(() => {
    const un = listen<{ name: string; status?: string; completed?: number; total?: number; done?: boolean; error?: string }>(
      "model-pull", e => {
        const sid = pullingServer.current;
        if (!sid) return;
        const p = e.payload;
        if (p.done) {
          pullingServer.current = null;
          setPull(prev => ({ ...prev, [sid]: null }));
          if (p.error) alert(`Pull failed: ${p.error}`);
          const srv = serversRef.current.find(s => s.id === sid);
          if (srv) { loadManaged(srv); refresh(srv); }
        } else {
          setPull(prev => ({ ...prev, [sid]: { name: p.name, status: p.status ?? "", completed: p.completed ?? 0, total: p.total ?? 0 } }));
        }
      });
    return () => { un.then(f => f()); };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const doPull = async (s: ServerConfig, name: string) => {
    name = name.trim();
    if (!name || pullingServer.current) return;
    pullingServer.current = s.id;
    setPull(prev => ({ ...prev, [s.id]: { name, status: "starting", completed: 0, total: 0 } }));
    setNewModel(n => ({ ...n, [s.id]: "" }));
    try { await invoke("pull_ollama_model", { args: { base_url: s.baseUrl, name } }); }
    catch { pullingServer.current = null; setPull(prev => ({ ...prev, [s.id]: null })); }
  };
  const cancelPull = () => invoke("cancel_ollama_pull").catch(() => {});
  const doDelete = async (s: ServerConfig, name: string) => {
    if (!confirm(`Delete the model "${name}" from disk? This frees its space and cannot be undone.`)) return;
    try {
      await invoke("delete_ollama_model", { args: { base_url: s.baseUrl, name } });
      // Drop it from the curated/manual sets too, so it doesn't linger in the picker.
      patch(s.id, {
        models: (s.models ?? []).filter(m => m !== name),
        manualModels: (s.manualModels ?? []).filter(m => m !== name),
      });
      loadManaged(s); refresh(s);
    } catch (e) { alert(`Could not delete: ${e}`); }
  };

  const toggle = (s: ServerConfig, m: string, on: boolean) => {
    const enabled = new Set(s.models ?? []);
    if (on) enabled.add(m); else enabled.delete(m);
    patch(s.id, { models: [...enabled] });
  };

  const addManual = (s: ServerConfig) => {
    const name = (newModel[s.id] ?? "").trim();
    if (!name) return;
    const manualModels = (s.manualModels ?? []).includes(name) ? (s.manualModels ?? []) : [...(s.manualModels ?? []), name];
    const models       = (s.models       ?? []).includes(name) ? (s.models       ?? []) : [...(s.models       ?? []), name];
    patch(s.id, { manualModels, models });
    setNewModel(n => ({ ...n, [s.id]: "" }));
  };

  const refresh = async (s: ServerConfig) => {
    setRefreshing(s.id);
    try {
      const fetched = await invoke<string[]>("get_models",
        { args: { base_url: s.baseUrl, provider: s.provider, api_key: s.apiKey ?? null } });
      const next = reconcileCatalog(s, fetched);
      patch(s.id, { catalog: next.catalog, models: next.models });
    } catch { }
    setRefreshing("");
  };

  return (
    <div className="admin-scroll" style={{ padding: "16px 20px" }}>
      {servers.length === 0 && <div className="admin-empty">No servers configured. Add one in the Server tab.</div>}
      {servers.map(s => {
        const pool = serverModelPool(s);
        const enabled = new Set(s.models ?? []);
        const q = (search[s.id] ?? "").toLowerCase();
        const shown = pool.filter(m => m.toLowerCase().includes(q));
        const shownChat = shown.filter(m => !isEmbeddingModel(m));
        return (
          <section key={s.id} className="admin-section" style={{ marginBottom: 22 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
              <span style={{ fontSize: 13, fontWeight: 600 }}>{s.name}</span>
              <span style={{ fontSize: 11, opacity: 0.5 }}>{enabled.size} enabled / {pool.length} available</span>
              <div style={{ flex: 1 }} />
              <button className="btn" onClick={() => refresh(s)} disabled={refreshing === s.id}>{refreshing === s.id ? "…" : "↻ Refresh"}</button>
            </div>

            {pool.length > 8 && (
              <input className="admin-input" style={{ marginBottom: 6 }} value={search[s.id] ?? ""}
                onChange={e => setSearch(v => ({ ...v, [s.id]: e.target.value }))}
                placeholder={`Search ${pool.length} models…`} />
            )}

            {pool.length > 0 && (
              <div style={{ display: "flex", gap: 12, marginBottom: 6 }}>
                <button className="link-btn" onClick={() => patch(s.id, { models: [...new Set([...(s.models ?? []), ...shownChat])] })}>
                  Enable all chat{q ? " (shown)" : ""}
                </button>
                <button className="link-btn" onClick={() => patch(s.id, { models: (s.models ?? []).filter(m => !shown.includes(m)) })}>
                  Disable {q ? "shown" : "all"}
                </button>
              </div>
            )}

            <div style={{ maxHeight: openLimits?.[0] === s.id ? 560 : 280, overflowY: "auto", border: "1px solid var(--border-color,#333)", borderRadius: 6 }}>
              {shown.length === 0
                ? <div className="admin-empty" style={{ padding: 10 }}>{pool.length === 0 ? "No models yet — Refresh or add one below." : "No matches."}</div>
                : shown.map(m => {
                    const embed = isEmbeddingModel(m);
                    const info = managed[s.id]?.[m];
                    const isOllama = s.provider === "ollama";
                    const limits = s.modelLimits?.[m];
                    const limitsOpen = openLimits?.[0] === s.id && openLimits[1] === m;
                    return (
                      <div key={m}>
                      <label className="admin-row" style={{ cursor: "pointer", opacity: embed && !enabled.has(m) ? 0.55 : 1 }}>
                        <input type="checkbox" checked={enabled.has(m)} onChange={e => toggle(s, m, e.target.checked)} />
                        <span style={{ flex: 1, fontFamily: "monospace", fontSize: 12 }}>{m}</span>
                        {info?.loaded && <span style={{ fontSize: 10, color: "#3f9d58", border: "1px solid currentColor", borderRadius: 4, padding: "0 4px" }}>loaded</span>}
                        {embed && <span style={{ fontSize: 10, opacity: 0.6, border: "1px solid currentColor", borderRadius: 4, padding: "0 4px" }}>embedding</span>}
                        {!embed && (
                          <button className="link-btn" aria-expanded={limitsOpen} title={`Limits for ${m}`}
                            style={limits ? { color: "var(--accent)" } : undefined}
                            onClick={e => { e.preventDefault(); e.stopPropagation(); setOpenLimits(limitsOpen ? null : [s.id, m]); }}>
                            {limits ? "Limits set" : "Limits"}
                          </button>
                        )}
                        {isOllama && info && info.size > 0 && (
                          <span style={{ fontSize: 11, opacity: 0.6, fontVariantNumeric: "tabular-nums", minWidth: 54, textAlign: "right" }}>{fmtSize(info.size)}</span>
                        )}
                        {isOllama && info && (
                          <button className="icon-btn danger" title="Delete this model from disk"
                            onClick={e => { e.preventDefault(); e.stopPropagation(); doDelete(s, m); }}>✕</button>
                        )}
                      </label>
                      {limitsOpen && (
                        <ModelLimitsForm model={m} limits={limits ?? {}}
                          onChange={(key, value) => onChange({ ...settings, servers: setModelLimit(servers, s.id, m, key, value) })}
                          onClear={() => patch(s.id, { modelLimits: Object.fromEntries(Object.entries(s.modelLimits ?? {}).filter(([name]) => name !== m)) })} />
                      )}
                      </div>
                    );
                  })
              }
            </div>

            {s.provider === "ollama" ? (
              // Local runtime: pull installs the model (streamed), so this is a download, not just
              // a label. A pull in flight shows a progress bar with cancel.
              pull[s.id] ? (
                <div style={{ marginTop: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, marginBottom: 4 }}>
                    <span style={{ fontFamily: "monospace" }}>{pull[s.id]!.name}</span>
                    <span style={{ opacity: 0.6 }}>{pull[s.id]!.status}</span>
                    {pull[s.id]!.total > 0 && (
                      <span style={{ opacity: 0.6, fontVariantNumeric: "tabular-nums" }}>
                        {fmtSize(pull[s.id]!.completed)} / {fmtSize(pull[s.id]!.total)}
                      </span>
                    )}
                    <div style={{ flex: 1 }} />
                    <button className="btn" onClick={cancelPull}>Cancel</button>
                  </div>
                  <div style={{ height: 6, background: "var(--surface2,#333)", borderRadius: 3, overflow: "hidden" }}>
                    <div style={{ height: "100%", background: "var(--accent,#6366f1)", borderRadius: 3,
                      width: pull[s.id]!.total > 0 ? `${Math.min(100, (pull[s.id]!.completed / pull[s.id]!.total) * 100)}%` : "30%",
                      transition: "width 0.2s" }} />
                  </div>
                </div>
              ) : (
                <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                  <input className="admin-input" style={{ flex: 1 }} value={newModel[s.id] ?? ""}
                    onChange={e => setNewModel(n => ({ ...n, [s.id]: e.target.value }))}
                    placeholder="Pull a model — e.g. llama3.2, qwen2.5:14b, mistral…"
                    onKeyDown={e => e.key === "Enter" && doPull(s, newModel[s.id] ?? "")} />
                  <button className="btn" onClick={() => doPull(s, newModel[s.id] ?? "")} disabled={!(newModel[s.id] ?? "").trim()}>↓ Pull</button>
                </div>
              )
            ) : (
              <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                <input className="admin-input" style={{ flex: 1 }} value={newModel[s.id] ?? ""}
                  onChange={e => setNewModel(n => ({ ...n, [s.id]: e.target.value }))}
                  placeholder="Add a model by name (e.g. claude-opus-4-8)…"
                  onKeyDown={e => e.key === "Enter" && addManual(s)} />
                <button className="btn" onClick={() => addManual(s)} disabled={!(newModel[s.id] ?? "").trim()}>Add</button>
              </div>
            )}
          </section>
        );
      })}
    </div>
  );
}

// ── OpenAPI tab ───────────────────────────────────────────────────────────────

interface SpecMeta {
  title?: string;
  baseUrl?: string;
  tokenUrl?: string;
  authorizationUrl?: string;
  scopes?: string;
}

export function extractSpecMeta(json: string): SpecMeta {
  try {
    const s = JSON.parse(json);
    let extractedTitle: string | undefined;
    let extractedBaseUrl: string | undefined;
    let extractedTokenUrl: string | undefined;
    let extractedAuthorizationUrl: string | undefined;
    let extractedScopes: string | undefined;

    // Title: info.title
    if (typeof s?.info?.title === "string" && s.info.title.trim()) {
      extractedTitle = s.info.title.trim();
    }

    // OpenAPI 3.x: servers[0].url
    if (Array.isArray(s?.servers) && s.servers.length > 0) {
      const url = s.servers[0]?.url;
      if (typeof url === "string" && url.trim()) {
        extractedBaseUrl = url.trim().replace(/\/$/, "");
      }
    }

    // Swagger 2.0 fallback: host + basePath + schemes
    if (!extractedBaseUrl && typeof s?.host === "string") {
      const scheme = Array.isArray(s.schemes) && s.schemes.length > 0 ? s.schemes[0] : "https";
      const basePath = typeof s.basePath === "string" ? s.basePath.replace(/\/$/, "") : "";
      extractedBaseUrl = `${scheme}://${s.host}${basePath}`;
    }

    // OpenAPI 3.x: components.securitySchemes — find first OAuth2 scheme
    const schemes3 = s?.components?.securitySchemes;
    if (schemes3 && typeof schemes3 === "object") {
      for (const scheme of Object.values(schemes3) as Record<string, unknown>[]) {
        if (scheme?.type !== "oauth2") continue;
        const flows = scheme.flows as Record<string, { tokenUrl?: string; scopes?: Record<string, string> }> | undefined;
        if (!flows) continue;
        // Prefer authorizationCode (needs browser), then clientCredentials, then others
        const flow = flows.authorizationCode ?? flows.clientCredentials ?? flows.password ?? flows.implicit;
        if (flow) {
          if (flow.tokenUrl) extractedTokenUrl = flow.tokenUrl;
          const authUrl = (flow as { authorizationUrl?: string }).authorizationUrl;
          if (authUrl) extractedAuthorizationUrl = authUrl;
          if (flow.scopes) extractedScopes = Object.keys(flow.scopes).join(" ");
          break;
        }
      }
    }

    // Swagger 2.0: securityDefinitions
    // Prefer flow=accessCode (has both authorizationUrl + tokenUrl) over implicit (no tokenUrl)
    if (!extractedTokenUrl) {
      const defs = s?.securityDefinitions;
      if (defs && typeof defs === "object") {
        const defValues = Object.values(defs) as Record<string, unknown>[];
        // First pass: prefer accessCode / authorizationCode flows (have tokenUrl)
        for (const def of defValues) {
          if (def?.type === "oauth2" && typeof def.tokenUrl === "string") {
            extractedTokenUrl = def.tokenUrl as string;
            if (typeof def.authorizationUrl === "string")
              extractedAuthorizationUrl = def.authorizationUrl as string;
            if (def.scopes && typeof def.scopes === "object")
              extractedScopes = Object.keys(def.scopes as object).join(" ");
            break;
          }
        }
        // Second pass: implicit flows only have authorizationUrl (no tokenUrl)
        if (!extractedAuthorizationUrl) {
          for (const def of defValues) {
            if (def?.type === "oauth2" && typeof def.authorizationUrl === "string") {
              extractedAuthorizationUrl = def.authorizationUrl as string;
              if (!extractedScopes && def.scopes && typeof def.scopes === "object")
                extractedScopes = Object.keys(def.scopes as object).join(" ");
              break;
            }
          }
        }
      }
    }

    return { title: extractedTitle, baseUrl: extractedBaseUrl, tokenUrl: extractedTokenUrl, authorizationUrl: extractedAuthorizationUrl, scopes: extractedScopes };
  } catch {
    return {};
  }
}

// Scrolls a form into view when it opens, so it is never left out of sight below a long list.
function useScrollToForm(open: boolean, which: string | null = null) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (open) ref.current?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  }, [open, which]);
  return ref;
}

// `inProfile`: the active profile's API ids, or null with no profile. Only those reach the chat,
// but this tab reads every saved spec, so it can show any API's endpoints.
export function OpenAPITab({ stored, onChange, inProfile }: {
  stored: StoredOpenAPISpec[]; onChange: (s: StoredOpenAPISpec[]) => void; inProfile?: string[] | null;
}) {
  const [specs, setSpecs] = useState<SpecInfo[]>([]);
  const [read, setRead] = useState(false); // the saved specs have been read once
  const [showAdd, setShowAdd] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const addRef = useScrollToForm(showAdd);
  const [title, setTitle] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [specJson, setSpecJson] = useState("");
  const [auth, setAuth] = useState<AuthConfig>(DEFAULT_AUTH);
  const [category, setCategory] = useState("");
  const [excludeText, setExcludeText] = useState(""); // comma-separated response_exclude rules
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [collapsedCats, setCollapsedCats] = useState<Set<string>>(new Set()); // collapsed category groups
  const [query, setQuery] = useState("");

  // Distinct categories already in use (for the add/edit datalist).
  const categories = [...new Set(stored.map(s => (s.category || "").trim()).filter(Boolean))].sort();

  // Read every saved spec, not just the ones the active profile has loaded.
  useEffect(() => {
    invoke<SpecInfo[]>("get_spec_tools", { specs: stored }).then(r => setSpecs(r ?? [])).catch(() => {}).finally(() => setRead(true));
  }, [stored]);

  const resetForm = () => {
    setTitle(""); setBaseUrl(""); setSpecJson(""); setAuth(DEFAULT_AUTH); setCategory(""); setExcludeText(""); setError("");
    setEditingId(null); setShowAdd(false);
  };

  const handleSpecJson = (json: string) => {
    setSpecJson(json);
    const { title: t, baseUrl: u, tokenUrl, authorizationUrl, scopes } = extractSpecMeta(json);
    if (t && !title.trim()) setTitle(t);
    if (u && !baseUrl.trim()) setBaseUrl(u);
    if (tokenUrl) {
      setAuth(prev => ({
        ...prev,
        type: "oauth2",
        token_url: prev.token_url || tokenUrl,
        authorization_url: prev.authorization_url || authorizationUrl || "",
        scope: prev.scope || scopes || "",
      }));
    }
  };

  const startEdit = (id: string) => {
    const storedSpec = stored.find(s => s.id === id);
    if (!storedSpec) return;
    setEditingId(id);
    setTitle(storedSpec.title);
    setBaseUrl(storedSpec.base_url);
    setSpecJson(storedSpec.spec_json);
    setAuth(storedSpec.auth ?? DEFAULT_AUTH);
    setCategory(storedSpec.category ?? "");
    setExcludeText((storedSpec.response_exclude ?? []).join(", "));
    setError("");
    setShowAdd(false);
  };

  const excludeRules = () => excludeText.split(",").map(r => r.trim()).filter(Boolean);

  const add = async () => {
    if (!title.trim() || !baseUrl.trim() || !specJson.trim()) return;
    setLoading(true);
    setError("");
    try {
      const info = await invoke<SpecInfo>("register_openapi_spec", {
        args: { title: title.trim(), base_url: baseUrl.trim(), spec_json: specJson.trim(), auth, response_exclude: excludeRules() }
      });
      const entry: StoredOpenAPISpec = { id: info.id, title: title.trim(), base_url: baseUrl.trim(), spec_json: specJson.trim(), auth, category: category.trim() || undefined, response_exclude: excludeRules().length ? excludeRules() : undefined };
      setSpecs(prev => [...prev, info]);
      onChange([...stored, entry]);
      resetForm();
    } catch (e) {
      setError(String(e));
    }
    setLoading(false);
  };

  const saveEdit = async () => {
    if (!editingId || !title.trim() || !baseUrl.trim() || !specJson.trim()) return;
    setLoading(true);
    setError("");
    try {
      // Remove old, register new with same stored JSON but updated metadata
      const read_only_paths = stored.find(s => s.id === editingId)?.read_only_paths;
      await invoke("remove_openapi_spec", { id: editingId });
      const info = await invoke<SpecInfo>("register_openapi_spec", {
        args: { id: editingId, title: title.trim(), base_url: baseUrl.trim(), spec_json: specJson.trim(), auth, response_exclude: excludeRules(), read_only_paths: read_only_paths ?? [] }
      });
      const entry: StoredOpenAPISpec = { id: info.id, title: title.trim(), base_url: baseUrl.trim(), spec_json: specJson.trim(), auth, category: category.trim() || undefined, response_exclude: excludeRules().length ? excludeRules() : undefined, read_only_paths };
      setSpecs(prev => prev.filter(s => s.id !== editingId).concat(info));
      onChange(stored.filter(s => s.id !== editingId).concat(entry));
      resetForm();
    } catch (e) {
      setError(String(e));
    }
    setLoading(false);
  };

  const remove = async (id: string) => {
    await invoke("remove_openapi_spec", { id });
    setSpecs(prev => prev.filter(s => s.id !== id));
    onChange(stored.filter(s => s.id !== id));
    if (editingId === id) resetForm();
  };

  const setReadOnly = (spec: StoredOpenAPISpec, path: string, on: boolean) => {
    const others = (spec.read_only_paths ?? []).filter(p => p !== path);
    onChange(stored.map(s => s.id === spec.id ? { ...s, read_only_paths: on ? [...others, path] : others } : s));
  };

  const toggleExpand = (id: string) =>
    setExpanded(prev => { const s = new Set(prev); s.has(id) ? s.delete(id) : s.add(id); return s; });

  const methodColor = (m: string) => ({ GET: "#4ade80", POST: "#60a5fa", PUT: "#fb923c", PATCH: "#facc15", DELETE: "#f87171" }[m] ?? "#888");

  // Filter by search (title, base URL, category, or any tool name/path), then group by category
  // (Uncategorised last). Order within a group is insertion order.
  const q = query.trim().toLowerCase();
  const filteredStored = q
    ? stored.filter(s => {
        const spec = specs.find(sp => sp.id === s.id);
        return s.title.toLowerCase().includes(q)
          || (s.base_url || "").toLowerCase().includes(q)
          || (s.category || "").toLowerCase().includes(q)
          || (spec?.tools || []).some(t => t.name.toLowerCase().includes(q) || (t.path || "").toLowerCase().includes(q));
      })
    : stored;
  const UNCAT = "Uncategorised";
  const grouped = new Map<string, StoredOpenAPISpec[]>();
  for (const s of filteredStored) {
    const c = (s.category || "").trim() || UNCAT;
    if (!grouped.has(c)) grouped.set(c, []);
    grouped.get(c)!.push(s);
  }
  const sortedCats = [...grouped.keys()].sort((a, b) =>
    a === UNCAT ? 1 : b === UNCAT ? -1 : a.localeCompare(b));

  return (
    <div className="admin-scroll">
      <section className="admin-section">
        <div className="admin-section-header" style={{ justifyContent: "space-between" }}>
          <span><span className="admin-section-icon">🌐</span> <span className="admin-section-title">OPENAPI SERVICES</span></span>
          {!showAdd && !editingId && <button className="btn" onClick={() => setShowAdd(true)}>+ Add spec</button>}
        </div>
        <div className="admin-row-sub" style={{ padding: "0 16px 10px" }}>
          Connect external REST APIs described by an OpenAPI spec — each operation becomes a tool the model can call. Paste a spec to add one, and group them with categories.
        </div>
        {stored.length > 0 && (
          <div style={{ display: "flex", padding: "0 16px 4px" }}>
            <input className="admin-input" style={{ flex: 1 }} value={query} onChange={e => setQuery(e.target.value)}
              placeholder={`Search ${stored.length} spec${stored.length === 1 ? "" : "s"}… (title, URL, category, tool)`} />
          </div>
        )}
        {specs.length === 0 && !showAdd && (
          <div className="admin-empty">No OpenAPI specs registered. Add one to call external APIs.</div>
        )}
        {q && filteredStored.length === 0 && (
          <div className="admin-row-sub" style={{ padding: "8px 16px" }}>No specs match "{query}".</div>
        )}
      </section>

        {showAdd && (
          <div ref={addRef}>
          <section className="admin-section" style={{ padding: "12px 16px" }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="field">
                <label>OpenAPI JSON Spec</label>
                <textarea className="admin-input" value={specJson} onChange={e => handleSpecJson(e.target.value)}
                  placeholder='Paste your OpenAPI JSON spec here — title and base URL will be extracted automatically'
                  style={{ minHeight: 120, resize: "vertical", fontFamily: "monospace", fontSize: 11 }} />
              </div>
              <div className="field">
                <label>Title</label>
                <input className="admin-input" value={title} onChange={e => setTitle(e.target.value)} placeholder="e.g. My API" />
              </div>
              <div className="field">
                <label>Base URL</label>
                <input className="admin-input" value={baseUrl} onChange={e => setBaseUrl(e.target.value)} placeholder="https://api.example.com" />
              </div>
              <div className="field">
                <label>Category <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>(optional — type a new name to create one, or pick an existing)</span></label>
                <input className="admin-input" list="openapi-category-list" value={category} onChange={e => setCategory(e.target.value)} placeholder="e.g. Finance, Weather, Internal" />
                <datalist id="openapi-category-list">{categories.map(c => <option key={c} value={c} />)}</datalist>
              </div>
              <div className="field">
                <label>Drop response fields <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>(optional, comma-separated — removed before the model sees a result; a name like <code>_links</code> matches at any depth, a path like <code>results.geometry</code> only there)</span></label>
                <input className="admin-input" value={excludeText} onChange={e => setExcludeText(e.target.value)} placeholder="e.g. _links, results.geometry, meta.raw" />
              </div>
              <AuthConfigForm auth={auth} onChange={setAuth} />
              {error && <div style={{ color: "#f87171", fontSize: 12 }}>{error}</div>}
              <div style={{ display: "flex", gap: 8 }}>
                <button className="btn" onClick={resetForm}>Cancel</button>
                <button className="btn primary" onClick={add} disabled={loading || !title.trim() || !baseUrl.trim() || !specJson.trim()}>
                  {loading ? "Parsing…" : "Add Spec"}
                </button>
              </div>
            </div>
          </section>
          </div>
        )}

      {sortedCats.map(cat => {
         const isCollapsed = !q && collapsedCats.has(cat); // searching forces groups open
         return (
         <div key={cat} style={{ marginBottom: 6 }}>
          <button
            onClick={() => setCollapsedCats(prev => { const n = new Set(prev); n.has(cat) ? n.delete(cat) : n.add(cat); return n; })}
            style={{ display: "flex", alignItems: "center", gap: 6, width: "100%", background: "none", border: "none", cursor: "pointer", padding: "6px 4px", color: "var(--text-secondary)", fontSize: 11, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
            <span style={{ fontSize: 9, transform: isCollapsed ? "rotate(-90deg)" : "none", transition: "transform .12s" }}>▼</span>
            {cat}
            <span style={{ color: "var(--text-tertiary)", fontWeight: 400 }}>({grouped.get(cat)!.length})</span>
          </button>
          {!isCollapsed && grouped.get(cat)!.map(storedSpec => {
          const isBuiltin = BUILTIN_OPENAPI_SPEC_IDS.has(storedSpec.id);
          const isEnabled = storedSpec.enabled !== false;
          const rustSpec = specs.find(s => s.id === storedSpec.id);

          const toggleEnabled = () =>
            onChange(stored.map(s => s.id === storedSpec.id ? { ...s, enabled: !isEnabled } : s));

          return (
          <section key={storedSpec.id} className="admin-section" style={{ opacity: isEnabled ? 1 : 0.55 }}>
            <div className="admin-row">
              {(isEnabled || isBuiltin) && (
                <button className="icon-btn" onClick={() => toggleExpand(storedSpec.id)} style={{ fontSize: 9 }}>
                  {expanded.has(storedSpec.id) ? "▼" : "▶"}
                </button>
              )}
              <div style={{ flex: 1, minWidth: 0 }}>
                <div className="admin-row-title">
                  {storedSpec.title}
                  {isBuiltin && (
                    <span style={{ fontSize: 9, marginLeft: 6, opacity: 0.45, fontWeight: 400 }}>built-in</span>
                  )}
                </div>
                <div className="admin-row-sub url" title={storedSpec.base_url}>
                  {shortUrl(storedSpec.base_url || "").shown}
                  {!isEnabled ? " · disabled"
                    : rustSpec ? ` · ${rustSpec.tool_count} tools${inProfile === null ? " · no profile active"
                        : inProfile && !inProfile.includes(storedSpec.id) ? " · not in this profile" : ""}`
                    : read ? " · couldn't read this spec" : " · loading…"}
                </div>
              </div>
              {isBuiltin ? (
                <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, cursor: "pointer" }}>
                  <input type="checkbox" checked={isEnabled} onChange={toggleEnabled} />
                  {isEnabled ? "On" : "Off"}
                </label>
              ) : (
                <>
                  <button className="btn" style={{ fontSize: 11, padding: "3px 8px" }}
                    onClick={() => editingId === storedSpec.id ? resetForm() : startEdit(storedSpec.id)}>
                    {editingId === storedSpec.id ? "Cancel" : "Edit"}
                  </button>
                  <button className="icon-btn danger" onClick={() => remove(storedSpec.id)}>✕</button>
                </>
              )}
            </div>

            {editingId === storedSpec.id && (
              <div style={{ padding: "8px 16px 12px", borderTop: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 8 }}>
                <div className="field">
                  <label>OpenAPI JSON Spec</label>
                  <textarea className="admin-input" value={specJson} onChange={e => handleSpecJson(e.target.value)}
                    style={{ minHeight: 100, resize: "vertical", fontFamily: "monospace", fontSize: 11 }} />
                </div>
                <div className="field">
                  <label>Title</label>
                  <input className="admin-input" value={title} onChange={e => setTitle(e.target.value)} />
                </div>
                <div className="field">
                  <label>Base URL</label>
                  <input className="admin-input" value={baseUrl} onChange={e => setBaseUrl(e.target.value)} />
                </div>
                <div className="field">
                  <label>Category <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>(optional — type a new name or pick an existing one)</span></label>
                  <input className="admin-input" list="openapi-category-list" value={category} onChange={e => setCategory(e.target.value)} placeholder="e.g. Finance, Weather, Internal" />
                  <datalist id="openapi-category-list">{categories.map(c => <option key={c} value={c} />)}</datalist>
                </div>
                <div className="field">
                  <label>Drop response fields <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>(optional, comma-separated — removed before the model sees a result; a name like <code>_links</code> matches at any depth, a path like <code>results.geometry</code> only there)</span></label>
                  <input className="admin-input" value={excludeText} onChange={e => setExcludeText(e.target.value)} placeholder="e.g. _links, results.geometry, meta.raw" />
                </div>
                <AuthConfigForm auth={auth} onChange={setAuth} />
                {error && <div style={{ color: "#f87171", fontSize: 12 }}>{error}</div>}
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="btn" onClick={resetForm}>Cancel</button>
                  <button className="btn primary" onClick={saveEdit}
                    disabled={loading || !title.trim() || !baseUrl.trim() || !specJson.trim()}>
                    {loading ? "Saving…" : "Save Changes"}
                  </button>
                </div>
              </div>
            )}

            {!editingId && isEnabled && expanded.has(storedSpec.id) && rustSpec && (
              <div style={{ paddingLeft: 28 }}>
                {rustSpec.tools.some(t => t.method === "POST") && (
                  <div className="admin-row-sub" style={{ padding: "4px 16px 6px 0" }}>
                    POST requests ask before they run, and jobs can't use them unless they may make changes. Tick "Only reads data" for a search or lookup that changes nothing. For a job you already have, open it and save it again to pick this up.
                  </div>
                )}
                {rustSpec.tools.map(t => (
                  <div key={t.name} className="admin-row" style={{ paddingTop: 4, paddingBottom: 4 }}>
                    <span style={{ fontSize: 10, fontWeight: 700, color: methodColor(t.method),
                      background: methodColor(t.method) + "22", padding: "1px 5px", borderRadius: 3, minWidth: 42, textAlign: "center", flexShrink: 0 }}>
                      {t.method}
                    </span>
                    <div className="admin-row-text">
                      <span style={{ fontFamily: "monospace", fontSize: 11, fontWeight: 600 }}>{t.name}</span>
                      <span className="admin-row-sub">{t.path}</span>
                    </div>
                    {t.method === "POST" && (
                      <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, cursor: "pointer", flexShrink: 0, marginLeft: "auto" }}
                        title="Tick this for a search or lookup that changes nothing. It then runs without asking, in chats and in jobs. Never tick it for anything that sends, saves or deletes.">
                        <input type="checkbox" checked={(storedSpec.read_only_paths ?? []).includes(t.path)}
                          onChange={e => setReadOnly(storedSpec, t.path, e.target.checked)} />
                        Only reads data
                      </label>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>
          );
          })}
         </div>
         );
        })}

    </div>
  );
}

// ── SPARQL tab ────────────────────────────────────────────────────────────────

export function SparqlTab({ stored, onChange }: { stored: StoredSparqlEndpoint[]; onChange: (s: StoredSparqlEndpoint[]) => void }) {
  const [infos, setInfos] = useState<SparqlInfo[]>([]);
  const [showAdd, setShowAdd] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const addRef = useScrollToForm(showAdd);
  const [title, setTitle] = useState("");
  const [endpointUrl, setEndpointUrl] = useState("");
  const [prefixes, setPrefixes] = useState("");
  const [schemaSummary, setSchemaSummary] = useState("");
  const [usageHint, setUsageHint] = useState("");
  const [examples, setExamples] = useState<SparqlExampleQuery[]>([]);
  const [readOnly, setReadOnly] = useState(true);
  const [auth, setAuth] = useState<AuthConfig>(DEFAULT_AUTH);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [discovering, setDiscovering] = useState(false);
  const [discoverMsg, setDiscoverMsg] = useState("");
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  // Compute tool info statelessly from the displayed endpoints so it shows
  // regardless of which profile is active (Rust's registered state is profile-scoped).
  useEffect(() => {
    invoke<SparqlInfo[]>("get_sparql_tools", { endpoints: stored }).then(setInfos).catch(() => {});
  }, [stored]);

  const resetForm = () => {
    setTitle(""); setEndpointUrl(""); setPrefixes(""); setSchemaSummary(""); setUsageHint("");
    setExamples([]); setReadOnly(true); setAuth(DEFAULT_AUTH);
    setError(""); setDiscoverMsg(""); setEditingId(null); setShowAdd(false);
  };

  const startEdit = (id: string) => {
    const ep = stored.find(s => s.id === id);
    if (!ep) return;
    setEditingId(id);
    setTitle(ep.title);
    setEndpointUrl(ep.endpoint_url);
    setPrefixes(ep.prefixes ?? "");
    setSchemaSummary(ep.schema_summary ?? "");
    setUsageHint(ep.usage_hint ?? "");
    setExamples(ep.example_queries ?? []);
    setReadOnly(ep.read_only !== false);
    setAuth(ep.auth ?? DEFAULT_AUTH);
    setError(""); setDiscoverMsg(""); setShowAdd(false);
  };

  const argsForRegister = () => ({
    title: title.trim(),
    endpoint_url: endpointUrl.trim(),
    prefixes,
    schema_summary: schemaSummary,
    example_queries: examples.filter(e => e.query.trim()),
    usage_hint: usageHint,
    auth,
    read_only: readOnly,
  });

  const entryFromArgs = (id: string): StoredSparqlEndpoint => ({
    id, title: title.trim(), endpoint_url: endpointUrl.trim(),
    prefixes, schema_summary: schemaSummary,
    example_queries: examples.filter(e => e.query.trim()),
    usage_hint: usageHint,
    auth, read_only: readOnly,
  });

  const discover = async () => {
    if (!endpointUrl.trim()) return;
    setDiscovering(true);
    setDiscoverMsg("");
    setError("");
    try {
      const res = await invoke<SparqlDiscovery>("discover_sparql_endpoint", {
        args: { endpoint_url: endpointUrl.trim(), auth },
      });
      setDiscoverMsg(res.message);
      if (res.live) {
        if (res.suggested_prefixes && !prefixes.trim()) setPrefixes(res.suggested_prefixes);
        if (res.suggested_schema && !schemaSummary.trim()) setSchemaSummary(res.suggested_schema);
      }
    } catch (e) {
      setDiscoverMsg(`Discovery failed: ${String(e)}`);
    }
    setDiscovering(false);
  };

  const add = async () => {
    if (!title.trim() || !endpointUrl.trim()) return;
    setLoading(true);
    setError("");
    try {
      const info = await invoke<SparqlInfo>("register_sparql_endpoint", { args: argsForRegister() });
      setInfos(prev => [...prev, info]);
      onChange([...stored, entryFromArgs(info.id)]);
      resetForm();
    } catch (e) {
      setError(String(e));
    }
    setLoading(false);
  };

  const saveEdit = async () => {
    if (!editingId || !title.trim() || !endpointUrl.trim()) return;
    setLoading(true);
    setError("");
    try {
      await invoke("remove_sparql_endpoint", { id: editingId });
      const info = await invoke<SparqlInfo>("register_sparql_endpoint", { args: argsForRegister() });
      setInfos(prev => prev.filter(s => s.id !== editingId).concat(info));
      onChange(stored.filter(s => s.id !== editingId).concat(entryFromArgs(info.id)));
      resetForm();
    } catch (e) {
      setError(String(e));
    }
    setLoading(false);
  };

  const remove = async (id: string) => {
    await invoke("remove_sparql_endpoint", { id });
    setInfos(prev => prev.filter(s => s.id !== id));
    onChange(stored.filter(s => s.id !== id));
    if (editingId === id) resetForm();
  };

  const toggleExpand = (id: string) =>
    setExpanded(prev => { const s = new Set(prev); s.has(id) ? s.delete(id) : s.add(id); return s; });

  const setExample = (i: number, patch: Partial<SparqlExampleQuery>) =>
    setExamples(prev => prev.map((e, idx) => idx === i ? { ...e, ...patch } : e));

  const formBody = (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div className="field">
        <label>Title</label>
        <input className="admin-input" value={title} onChange={e => setTitle(e.target.value)} placeholder="e.g. HM Land Registry" />
      </div>
      <div className="field">
        <label>SPARQL Endpoint URL</label>
        <input className="admin-input" value={endpointUrl} onChange={e => setEndpointUrl(e.target.value)}
          placeholder="https://landregistry.data.gov.uk/landregistry/query" style={{ fontFamily: "monospace", fontSize: 11 }} />
      </div>
      <div>
        <button className="btn" onClick={discover} disabled={discovering || !endpointUrl.trim()}>
          {discovering ? "Testing…" : "Test & discover"}
        </button>
        {discoverMsg && <div style={{ fontSize: 11, marginTop: 4, opacity: 0.8 }}>{discoverMsg}</div>}
      </div>
      <div className="field">
        <label>When to use (topics)</label>
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 4 }}>
          What questions this endpoint answers. The model uses this to pick this tool over web search.
        </div>
        <input className="admin-input" value={usageHint} onChange={e => setUsageHint(e.target.value)}
          placeholder="e.g. UK property sold prices, house price index, address-level transactions" />
      </div>
      <div className="field">
        <label>Prefixes</label>
        <textarea className="admin-input" value={prefixes} onChange={e => setPrefixes(e.target.value)}
          placeholder={"PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\nPREFIX ukhpi: <http://landregistry.data.gov.uk/def/ukhpi/>"}
          style={{ minHeight: 70, resize: "vertical", fontFamily: "monospace", fontSize: 11 }} />
      </div>
      <div className="field">
        <label>Schema / vocabulary summary</label>
        <textarea className="admin-input" value={schemaSummary} onChange={e => setSchemaSummary(e.target.value)}
          placeholder="Describe the key classes and properties the model should use, or paste an ontology summary."
          style={{ minHeight: 90, resize: "vertical", fontFamily: "monospace", fontSize: 11 }} />
      </div>
      <div className="field">
        <label>Example queries</label>
        <div style={{ fontSize: 11, color: "var(--text-tertiary)", marginBottom: 6 }}>
          Real example queries are the most valuable context for the model.
        </div>
        {examples.map((ex, i) => (
          <div key={i} style={{ display: "flex", flexDirection: "column", gap: 4, marginBottom: 8, border: "1px solid var(--border)", borderRadius: 6, padding: 8 }}>
            <div style={{ display: "flex", gap: 6 }}>
              <input className="admin-input" value={ex.label} onChange={e => setExample(i, { label: e.target.value })}
                placeholder="Label (e.g. Recent price-paid records)" style={{ flex: 1 }} />
              <button className="icon-btn danger" onClick={() => setExamples(prev => prev.filter((_, idx) => idx !== i))}>✕</button>
            </div>
            <textarea className="admin-input" value={ex.query} onChange={e => setExample(i, { query: e.target.value })}
              placeholder="SELECT ?s WHERE { ?s ?p ?o } LIMIT 10"
              style={{ minHeight: 60, resize: "vertical", fontFamily: "monospace", fontSize: 11 }} />
          </div>
        ))}
        <button className="btn" onClick={() => setExamples(prev => [...prev, { label: "", query: "" }])}>+ Add example query</button>
      </div>
      <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
        <input type="checkbox" checked={readOnly} onChange={e => setReadOnly(e.target.checked)} />
        Read-only (reject INSERT/DELETE/DROP and other update operations)
      </label>
      <AuthConfigForm auth={auth} onChange={setAuth} />
      {error && <div style={{ color: "#f87171", fontSize: 12 }}>{error}</div>}
    </div>
  );

  return (
    <div className="admin-scroll" style={{ display: "flex", flexDirection: "column", height: "100%" }}>
      <div style={{ flex: 1 }}>
        {stored.length === 0 && !showAdd && (
          <div className="admin-empty">No SPARQL endpoints registered. Add one to query linked-data services.</div>
        )}

        {showAdd && (
          <div ref={addRef}>
          <section className="admin-section" style={{ padding: "12px 16px" }}>
            {formBody}
            <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
              <button className="btn" onClick={resetForm}>Cancel</button>
              <button className="btn primary" onClick={add} disabled={loading || !title.trim() || !endpointUrl.trim()}>
                {loading ? "Saving…" : "Add Endpoint"}
              </button>
            </div>
          </section>
          </div>
        )}

        {stored.map(ep => {
          const isBuiltin = BUILTIN_SPARQL_ENDPOINT_IDS.has(ep.id);
          const isEnabled = ep.enabled !== false;
          const info = infos.find(s => s.id === ep.id);

          const toggleEnabled = () =>
            onChange(stored.map(s => s.id === ep.id ? { ...s, enabled: !isEnabled } : s));

          return (
          <section key={ep.id} className="admin-section" style={{ opacity: isEnabled ? 1 : 0.55 }}>
            <div className="admin-row">
              <button className="icon-btn" onClick={() => toggleExpand(ep.id)} style={{ fontSize: 9 }}>
                {expanded.has(ep.id) ? "▼" : "▶"}
              </button>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div className="admin-row-title">
                  {ep.title}
                  {isBuiltin && <span style={{ fontSize: 9, marginLeft: 6, opacity: 0.45, fontWeight: 400 }}>built-in</span>}
                </div>
                <div className="admin-row-sub url" title={ep.endpoint_url}>
                  {shortUrl(ep.endpoint_url).shown}
                  <span style={{ opacity: 0.7 }}>{shortUrl(ep.endpoint_url).note}</span>
                  {info ? ` · ${info.tool_count} tools` : isEnabled ? " · loading…" : " · disabled"}
                </div>
              </div>
              {isBuiltin ? (
                <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, cursor: "pointer" }}>
                  <input type="checkbox" checked={isEnabled} onChange={toggleEnabled} />
                  {isEnabled ? "On" : "Off"}
                </label>
              ) : (
                <>
                  <button className="btn" style={{ fontSize: 11, padding: "3px 8px" }}
                    onClick={() => editingId === ep.id ? resetForm() : startEdit(ep.id)}>
                    {editingId === ep.id ? "Cancel" : "Edit"}
                  </button>
                  <button className="icon-btn danger" onClick={() => remove(ep.id)}>✕</button>
                </>
              )}
            </div>

            {editingId === ep.id && (
              <div style={{ padding: "8px 16px 12px", borderTop: "1px solid var(--border)" }}>
                {formBody}
                <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                  <button className="btn" onClick={resetForm}>Cancel</button>
                  <button className="btn primary" onClick={saveEdit} disabled={loading || !title.trim() || !endpointUrl.trim()}>
                    {loading ? "Saving…" : "Save Changes"}
                  </button>
                </div>
              </div>
            )}

            {!editingId && expanded.has(ep.id) && (
              <div style={{ padding: "8px 16px 12px 28px", borderTop: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 10, fontSize: 11 }}>
                {info && info.tools.length > 0 && (
                  <div>
                    <div style={{ fontWeight: 700, opacity: 0.6, marginBottom: 3 }}>Generated tools</div>
                    {info.tools.map(name => (
                      <div key={name} style={{ fontFamily: "monospace", fontWeight: 600 }}>{name}</div>
                    ))}
                  </div>
                )}
                {(ep.usage_hint ?? "").trim() && (
                  <div>
                    <div style={{ fontWeight: 700, opacity: 0.6, marginBottom: 3 }}>When to use</div>
                    <span style={{ opacity: 0.85 }}>{ep.usage_hint}</span>
                  </div>
                )}
                <div>
                  <div style={{ fontWeight: 700, opacity: 0.6, marginBottom: 3 }}>Read-only</div>
                  <span>{ep.read_only !== false ? "Yes — updates (INSERT/DELETE/…) are rejected" : "No — update queries are allowed"}</span>
                </div>
                {(ep.prefixes ?? "").trim() && (
                  <div>
                    <div style={{ fontWeight: 700, opacity: 0.6, marginBottom: 3 }}>Prefixes</div>
                    <pre style={{ margin: 0, whiteSpace: "pre-wrap", fontFamily: "monospace", fontSize: 11, opacity: 0.85 }}>{ep.prefixes}</pre>
                  </div>
                )}
                {(ep.schema_summary ?? "").trim() && (
                  <div>
                    <div style={{ fontWeight: 700, opacity: 0.6, marginBottom: 3 }}>Schema / vocabulary</div>
                    <pre style={{ margin: 0, whiteSpace: "pre-wrap", fontFamily: "monospace", fontSize: 11, opacity: 0.85 }}>{ep.schema_summary}</pre>
                  </div>
                )}
                {(ep.example_queries ?? []).length > 0 && (
                  <div>
                    <div style={{ fontWeight: 700, opacity: 0.6, marginBottom: 3 }}>Example queries</div>
                    {(ep.example_queries ?? []).map((ex, i) => (
                      <div key={i} style={{ marginBottom: 6 }}>
                        <div style={{ fontWeight: 600, marginBottom: 2 }}>{ex.label || `Example ${i + 1}`}</div>
                        <pre style={{ margin: 0, whiteSpace: "pre-wrap", fontFamily: "monospace", fontSize: 11, opacity: 0.85, background: "var(--code-bg, rgba(127,127,127,0.08))", padding: 6, borderRadius: 4 }}>{ex.query}</pre>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>
          );
        })}

      </div>
      {!showAdd && !editingId && (
        <div className="admin-footer-bar">
          <button className="btn primary" onClick={() => setShowAdd(true)}>+ Add SPARQL Endpoint</button>
        </div>
      )}
    </div>
  );
}

// ── MCP tab ───────────────────────────────────────────────────────────────────

export function MCPTab({ stored, onChange }: { stored: StoredMCPServer[]; onChange: (s: StoredMCPServer[]) => void }) {
  const [servers, setServers] = useState<MCPServerInfo[]>([]);
  const [showAdd, setShowAdd] = useState(false);
  const [name, setName] = useState("");
  const [command, setCommand] = useState("");
  const [argsStr, setArgsStr] = useState("");
  const [envStr, setEnvStr] = useState("");
  const [enableApps, setEnableApps] = useState(false);
  const [auth, setAuth] = useState<AuthConfig>(DEFAULT_AUTH);
  const [category, setCategory] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const addRef = useScrollToForm(showAdd, editingId);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [collapsedCats, setCollapsedCats] = useState<Set<string>>(new Set());
  const [reconnecting, setReconnecting] = useState<Set<string>>(new Set());
  const categories = [...new Set(stored.map(s => (s.category ?? "").trim()).filter(Boolean))].sort();
  // Headings only once some server has a category: until then it stays one plain list.
  const groups: [string | null, StoredMCPServer[]][] = categories.length
    ? groupByCategory(stored, s => s.category) : [[null, stored]];

  const isHttp = command.startsWith("http");

  useEffect(() => {
    invoke<MCPServerInfo[]>("list_mcp_servers").then(setServers).catch(() => {});
  }, []);

  const closeForm = () => {
    setShowAdd(false); setEditingId(null); setError("");
    setName(""); setCommand(""); setArgsStr(""); setEnvStr(""); setEnableApps(false); setAuth(DEFAULT_AUTH); setCategory("");
  };

  // Open the form pre-filled with a server's config, to edit it (e.g. re-enter credentials
  // that were stripped on import, or fix a command).
  const startEdit = (srv: StoredMCPServer) => {
    setEditingId(srv.id);
    setName(srv.name);
    setCommand(srv.command);
    setArgsStr((srv.args ?? []).join(" "));
    setEnvStr(Object.entries(srv.env ?? {}).map(([k, v]) => `${k}=${v}`).join("\n"));
    setEnableApps(srv.enable_apps ?? false);
    setAuth(srv.auth ?? DEFAULT_AUTH);
    setCategory(srv.category ?? "");
    setError("");
    setShowAdd(true);
  };

  const add = async () => {
    if (!name.trim() || !command.trim()) return;
    setLoading(true);
    setError("");
    try {
      const cmdArgs = argsStr.trim() ? argsStr.split(/\s+/) : [];
      const env: Record<string,string> = {};
      for (const line of envStr.split("\n")) {
        const [k, ...v] = line.split("=");
        if (k?.trim()) env[k.trim()] = v.join("=").trim();
      }
      const effectiveAuth = isHttp ? auth : DEFAULT_AUTH;
      // Trust was given to one program: it survives an edit only if the command is unchanged.
      const prevSrv = editingId ? stored.find(s => s.id === editingId) : undefined;
      const trusted = !!prevSrv?.trusted && prevSrv.command === command.trim()
        && JSON.stringify(prevSrv.args ?? []) === JSON.stringify(cmdArgs);
      const info = await invoke<MCPServerInfo>("add_mcp_server", {
        args: { ...(editingId ? { id: editingId } : {}), name: name.trim(), command: command.trim(), args: cmdArgs, env, auth: effectiveAuth, enable_apps: enableApps, trusted,
          call_timeout_secs: prevSrv?.call_timeout_secs ?? null }
      });
      // Editing preserves the per-tool enable map; adding starts fresh.
      const prevTools = editingId ? stored.find(s => s.id === editingId)?.enabledTools : undefined;
      const entry: StoredMCPServer = { id: info.id, name: name.trim(), command: command.trim(), args: cmdArgs, env, auth: effectiveAuth, enable_apps: enableApps, trusted, enabledTools: prevTools,
        call_timeout_secs: prevSrv?.call_timeout_secs ?? null, category: category.trim() || undefined };
      if (editingId) {
        setServers(prev => prev.map(s => s.id === info.id ? info : s));
        onChange(stored.map(s => s.id === editingId ? entry : s));
      } else {
        setServers(prev => [...prev, info]);
        onChange([...stored, entry]);
      }
      closeForm();
    } catch (e) {
      setError(String(e));
    }
    setLoading(false);
  };

  const remove = async (id: string) => {
    await invoke("remove_mcp_server", { id });
    setServers(prev => prev.filter(s => s.id !== id));
    onChange(stored.filter(s => s.id !== id));
  };

  const reconnect = async (id: string) => {
    setReconnecting(prev => new Set([...prev, id]));
    try {
      const inRust = servers.some(s => s.id === id);
      let updated: MCPServerInfo;
      if (!inRust) {
        // Server was evicted from Rust state (e.g. not enabled in active profile).
        // Re-register it using the stored config and the same ID so dispatch works.
        const storedSrv = stored.find(s => s.id === id);
        if (!storedSrv) return;
        updated = await invoke<MCPServerInfo>("add_mcp_server", { args: {
          id: storedSrv.id, name: storedSrv.name, command: storedSrv.command,
          args: storedSrv.args, env: storedSrv.env ?? {}, auth: storedSrv.auth,
          enable_apps: storedSrv.enable_apps ?? false,
          trusted: storedSrv.trusted ?? false,
          call_timeout_secs: storedSrv.call_timeout_secs ?? null,
        }});
      } else {
        updated = await invoke<MCPServerInfo>("reconnect_mcp_server", { id });
      }
      setServers(prev => {
        const exists = prev.some(s => s.id === id);
        return exists ? prev.map(s => s.id === id ? updated : s) : [...prev, updated];
      });
    } catch { }
    setReconnecting(prev => { const s = new Set(prev); s.delete(id); return s; });
  };

  const toggleExpand = (id: string) =>
    setExpanded(prev => { const s = new Set(prev); s.has(id) ? s.delete(id) : s.add(id); return s; });

  const isToolEnabled = (storedSrv: StoredMCPServer | undefined, toolName: string) =>
    storedSrv?.enabledTools?.[toolName] !== false;

  const toggleTool = (serverId: string, toolName: string, enabled: boolean) => {
    const updated = stored.map(s =>
      s.id !== serverId ? s : { ...s, enabledTools: { ...(s.enabledTools ?? {}), [toolName]: enabled } }
    );
    onChange(updated);
  };

  const form = (
          <div ref={addRef}>
          <section className="admin-section" style={{ padding: "12px 16px" }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="field"><label>Server name</label>
                <input className="admin-input" value={name} onChange={e => setName(e.target.value)} placeholder="My MCP Server" />
              </div>
              <div className="field">
                <label>Command or URL</label>
                <input className="admin-input" value={command} onChange={e => setCommand(e.target.value)}
                  placeholder="https://example.com/mcp  or  npx -y @mcp/server" style={{ fontFamily: "monospace" }} />
                {command.startsWith("http") && (
                  <span style={{ fontSize: 10, color: "#4ade80", marginTop: 2 }}>✓ Remote HTTP server</span>
                )}
              </div>
              {!isHttp && (
                <div className="field"><label>Arguments (space-separated)</label>
                  <input className="admin-input" value={argsStr} onChange={e => setArgsStr(e.target.value)}
                    placeholder="-y @modelcontextprotocol/server-filesystem /path" style={{ fontFamily: "monospace" }} />
                </div>
              )}
              <div className="field"><label>Environment variables (KEY=VALUE per line, optional)</label>
                <textarea className="admin-input" value={envStr} onChange={e => setEnvStr(e.target.value)}
                  placeholder={"API_KEY=abc123\nBASE_URL=https://..."} rows={3}
                  style={{ fontFamily: "monospace", fontSize: 11, resize: "vertical" }} />
              </div>
              {isHttp && <AuthConfigForm auth={auth} onChange={setAuth} />}
              <div className="field"><label htmlFor="mcp-category">Category</label>
                <input id="mcp-category" className="admin-input" list="mcp-category-list" value={category}
                  onChange={e => setCategory(e.target.value)} placeholder="Optional, e.g. OSINT, Design (blank = Uncategorised)" />
                <datalist id="mcp-category-list">{categories.map(c => <option key={c} value={c} />)}</datalist>
              </div>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input type="checkbox" checked={enableApps} onChange={e => setEnableApps(e.target.checked)} />
                Enable interactive apps (UI) — lets this server render sandboxed HTML in chat
              </label>
              {error && <div style={{ color: "#f87171", fontSize: 12 }}>{error}</div>}
              <div style={{ display: "flex", gap: 8 }}>
                <button className="btn" onClick={closeForm}>Cancel</button>
                <button className="btn primary" onClick={add} disabled={loading || !name.trim() || !command.trim()}>
                  {loading ? "Connecting…" : editingId ? "Save changes" : "Add Server"}
                </button>
              </div>
            </div>
          </section>
          </div>
  );

  return (
    <div className="admin-scroll" style={{ display: "flex", flexDirection: "column", height: "100%" }}>
      <div style={{ flex: 1 }}>
        {stored.length === 0 && !showAdd && (
          <div className="admin-empty">No MCP servers connected. Add a server to extend LexiChat with custom tools.</div>
        )}

        {showAdd && !editingId && form}

        {groups.map(([cat, items]) => {
          const isCollapsed = cat !== null && collapsedCats.has(cat);
          return (
          <div key={cat ?? ""} style={{ marginBottom: cat ? 6 : 0 }}>
          {cat !== null && (
            <button
              onClick={() => setCollapsedCats(prev => { const n = new Set(prev); n.has(cat) ? n.delete(cat) : n.add(cat); return n; })}
              style={{ display: "flex", alignItems: "center", gap: 6, width: "100%", background: "none", border: "none", cursor: "pointer", padding: "6px 4px", color: "var(--text-secondary)", fontSize: 11, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
              <span style={{ fontSize: 9, transform: isCollapsed ? "rotate(-90deg)" : "none", transition: "transform .12s" }}>▼</span>
              {cat}
              <span style={{ color: "var(--text-tertiary)", fontWeight: 400 }}>({items.length})</span>
            </button>
          )}
        {!isCollapsed && items.map(storedSrv => {
          // Overlay runtime connection status from Rust state (may be absent if server
          // is not enabled in the active profile — that's fine, show as "Not active").
          const srv = servers.find(s => s.id === storedSrv.id);
          const connected = srv?.connected ?? false;
          const srvError = srv?.error ?? null;
          const tools = srv?.tools ?? [];
          const tool_count = srv?.tool_count ?? 0;
          return (
          <section key={storedSrv.id} className="admin-section">
            <div className="admin-row">
              <button className="icon-btn" onClick={() => toggleExpand(storedSrv.id)} style={{ fontSize: 9 }}>
                {expanded.has(storedSrv.id) ? "▼" : "▶"}
              </button>
              <span style={{ fontSize: 14, marginRight: 2 }}>🖧</span>
              <div style={{ flex: 1 }}>
                <div className="admin-row-title">{storedSrv.name}</div>
                <div className="admin-row-sub" style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <span style={{ fontFamily: "monospace" }}>{storedSrv.command}</span>
                  <span style={{ color: connected ? "#4ade80" : srvError ? "#f87171" : "#888",
                    fontSize: 10, background: (connected ? "#4ade80" : srvError ? "#f87171" : "#888") + "22",
                    padding: "1px 6px", borderRadius: 10 }}>
                    {connected ? (() => {
                      const enabledCount = tools.filter(t => isToolEnabled(storedSrv, t.name)).length;
                      return enabledCount === tool_count
                        ? `✓ ${tool_count} tools`
                        : `✓ ${enabledCount}/${tool_count} tools`;
                    })() : srvError ? "✕ Error" : "Not active"}
                  </span>
                </div>
              </div>
              {!connected && (
                <button className="btn" style={{ fontSize: 11, padding: "3px 8px" }}
                  onClick={() => reconnect(storedSrv.id)} disabled={reconnecting.has(storedSrv.id)}>
                  {reconnecting.has(storedSrv.id) ? "…" : "↻"}
                </button>
              )}
              <button className="btn" style={{ fontSize: 11, padding: "3px 8px" }}
                onClick={() => startEdit(storedSrv)}>Edit</button>
              <button className="icon-btn danger" onClick={() => remove(storedSrv.id)}>✕</button>
            </div>
            {showAdd && editingId === storedSrv.id && form}
            {expanded.has(storedSrv.id) && (
              <div style={{ paddingLeft: 28 }}>
                {srvError && <div style={{ fontSize: 11, color: "#f87171", padding: "4px 16px" }}>{srvError}</div>}
                <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, padding: "4px 0", cursor: "pointer" }}>
                  <input type="checkbox" checked={storedSrv.enable_apps ?? false}
                    onChange={e => onChange(stored.map(s => s.id === storedSrv.id ? { ...s, enable_apps: e.target.checked } : s))} />
                  Interactive apps (UI){tools.some(t => t.has_ui) ? " · this server offers app tools" : ""}
                </label>
                <label style={{ display: "flex", alignItems: "flex-start", gap: 6, fontSize: 11, padding: "4px 0", cursor: "pointer" }}
                  title="Untrusted: every call to this server asks first. Trusted: its tools run without asking, except ones the server marks as destructive.">
                  <input type="checkbox" checked={storedSrv.trusted ?? false}
                    onChange={e => onChange(stored.map(s => s.id === storedSrv.id ? { ...s, trusted: e.target.checked } : s))} />
                  <span>Trust this server
                    <span style={{ display: "block", opacity: 0.7 }}>
                      Its tools run without asking, except ones it marks as destructive. Off: every call asks first.
                    </span>
                  </span>
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, padding: "4px 0" }}
                  title="How long to wait for one reply before giving up. Raise it for honestly slow servers, such as image generation. Takes effect on the next connect.">
                  <span style={{ flex: 1 }}>Reply time limit (seconds)</span>
                  <input type="number" min={1} aria-label="Reply time limit" placeholder="120"
                    value={storedSrv.call_timeout_secs ?? ""} style={{ width: 70 }}
                    onChange={e => {
                      const n = Math.floor(Number(e.target.value));
                      const v = e.target.value && n > 0 ? n : null;
                      onChange(stored.map(s => s.id === storedSrv.id ? { ...s, call_timeout_secs: v } : s));
                    }} />
                </label>
                {tools.length > 0 && (
                  <div style={{ paddingBottom: 4, display: "flex", gap: 8 }}>
                    <button className="btn" style={{ fontSize: 10, padding: "1px 7px" }}
                      onClick={() => onChange(stored.map(s => s.id !== storedSrv.id ? s : {
                        ...s, enabledTools: Object.fromEntries(tools.map(t => [t.name, true]))
                      }))}>All</button>
                    <button className="btn" style={{ fontSize: 10, padding: "1px 7px" }}
                      onClick={() => onChange(stored.map(s => s.id !== storedSrv.id ? s : {
                        ...s, enabledTools: Object.fromEntries(tools.map(t => [t.name, false]))
                      }))}>None</button>
                  </div>
                )}
                {tools.map(t => {
                  const enabled = isToolEnabled(storedSrv, t.name);
                  return (
                    <label key={t.name} className="admin-row" style={{ cursor: "pointer", paddingTop: 3, paddingBottom: 3 }}>
                      <input
                        type="checkbox"
                        checked={enabled}
                        onChange={e => toggleTool(storedSrv.id, t.name, e.target.checked)}
                        style={{ marginRight: 6, accentColor: "var(--purple)" }}
                      />
                      <div className="admin-row-text">
                        <span style={{ fontFamily: "monospace", fontSize: 11, fontWeight: 600 }}>{t.name}</span>
                        {t.description && <span className="admin-row-sub">{t.description}</span>}
                      </div>
                    </label>
                  );
                })}
              </div>
            )}
          </section>
          );
        })}
          </div>
          );
        })}

      </div>
      {!showAdd && (
        <div className="admin-footer-bar">
          <button className="btn primary" onClick={() => setShowAdd(true)}>+ Add MCP Server</button>
        </div>
      )}
    </div>
  );
}

// ── Skills tab ────────────────────────────────────────────────────────────────
// Skills are on-demand capability recipes (the model loads one via use_skill). Built-ins are
// app-managed (re-seeded, read-only — duplicate to edit); custom skills can be created/edited/deleted.
// Per active profile you also choose which surface (undefined enabledSkillIds = all).
type SkillDraft = { id: string; name: string; description: string; category: string; needsPython: boolean; body: string; isNew: boolean };
const UNCATEGORISED = "Uncategorised";

/// Items grouped by their category, groups sorted by name with Uncategorised (a blank category)
/// last; order within a group is the items' own order.
function groupByCategory<T>(items: T[], category: (t: T) => string | undefined): [string, T[]][] {
  const groups = new Map<string, T[]>();
  for (const t of items) {
    const c = (category(t) ?? "").trim() || UNCATEGORISED;
    if (!groups.has(c)) groups.set(c, []);
    groups.get(c)!.push(t);
  }
  return [...groups.entries()].sort(([a], [b]) =>
    a === UNCATEGORISED ? 1 : b === UNCATEGORISED ? -1 : a.localeCompare(b));
}
const skillSlug = (name: string) => name.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "skill";
const uniqueSkillId = (base: string, taken: string[]) => {
  if (!taken.includes(base)) return base;
  let n = 2; while (taken.includes(`${base}-${n}`)) n++; return `${base}-${n}`;
};

function SkillsTab({ skills, profile, onToggle, onReload }:
  { skills: SkillInfo[]; profile: Profile | null; onToggle: (id: string, on: boolean) => void; onReload: () => void }) {
  const [editing, setEditing] = useState<SkillDraft | null>(null);
  const [viewing, setViewing] = useState<SkillInfo | null>(null);
  const [query, setQuery] = useState("");
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const enabled = profile ? new Set(profile.enabledSkillIds ?? skills.map(s => s.id)) : new Set(skills.map(s => s.id));
  // Distinct categories in use (for the editor's move-to dropdown).
  const categories = [...new Set(skills.map(s => (s.category || "").trim()).filter(Boolean))].sort();

  const save = async () => {
    if (!editing || !editing.name.trim()) return;
    const id = editing.isNew ? uniqueSkillId(skillSlug(editing.name), skills.map(s => s.id)) : editing.id;
    try {
      await invoke("save_skill", { args: {
        id, name: editing.name.trim(), description: editing.description.trim(),
        category: editing.category.trim(),
        requires: editing.needsPython ? ["run_python"] : [], body: editing.body,
      } });
      setEditing(null); onReload();
    } catch (e) { alert(`Couldn't save skill: ${e}`); }
  };
  const del = async (id: string, name: string) => {
    if (!confirm(`Delete the "${name}" skill? This can't be undone.`)) return;
    try { await invoke("delete_skill", { id }); onReload(); } catch (e) { alert(`Couldn't delete: ${e}`); }
  };
  const addResource = async (skillId: string) => {
    const path = await open({ multiple: false, title: "Add resource file" });
    if (typeof path !== "string") return;
    const name = path.split(/[/\\]/).pop() || "file";
    try {
      const b64 = await invoke<string>("read_file_base64", { path });
      await invoke("add_skill_resource", { args: { id: skillId, name, b64 } });
      onReload();
    } catch (e) { alert(`Couldn't add resource: ${e}`); }
  };
  const removeResource = async (skillId: string, name: string) => {
    try { await invoke("remove_skill_resource", { args: { id: skillId, name } }); onReload(); } catch (e) { alert(String(e)); }
  };
  const editCustom = (s: SkillInfo) => setEditing({ id: s.id, name: s.name, description: s.description, category: s.category ?? "", needsPython: !!s.requires?.includes("run_python"), body: s.body ?? "", isNew: false });
  const duplicate  = (s: SkillInfo) => setEditing({ id: "", name: `${s.name} copy`, description: s.description, category: s.category ?? "", needsPython: !!s.requires?.includes("run_python"), body: s.body ?? "", isNew: true });
  const blank = (): SkillDraft => ({ id: "", name: "", description: "", category: "", needsPython: true, body: "# How to do it\n\nDescribe the exact steps here. Save any output to /work/out/.\n", isNew: true });

  if (viewing) {
    return (
      <div className="admin-scroll">
        <section className="admin-section">
          <div className="admin-section-header" style={{ justifyContent: "space-between" }}>
            <span><span className="admin-section-icon">👁</span> <span className="admin-section-title" style={{ fontFamily: "monospace" }}>{viewing.name}</span></span>
            <button className="link-btn" onClick={() => setViewing(null)}>← Back</button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10, padding: 4 }}>
            <div className="admin-row-sub">{viewing.description}</div>
            <div style={{ fontSize: 11, color: "var(--text-tertiary)" }}>
              {viewing.builtin && "Built-in · "}
              {(viewing.category || "").trim() && `${viewing.category} · `}
              {viewing.requires?.length ? `Requires: ${viewing.requires.join(", ")}` : "No tool requirements (works anywhere)"}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <span className="admin-row-title">Resource files <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>— staged into <span style={{ fontFamily: "monospace" }}>/work/skills/</span> for run_python (e.g. a <span style={{ fontFamily: "monospace" }}>.pptx</span> template)</span></span>
              {(skills.find(s => s.id === viewing.id)?.resources ?? []).map(r => (
                <div key={r} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
                  <span style={{ fontFamily: "monospace" }}>📎 {r}</span>
                  <button className="link-btn" style={{ color: "var(--danger, #dc2626)" }} onClick={() => removeResource(viewing.id, r)}>remove</button>
                </div>
              ))}
              {(skills.find(s => s.id === viewing.id)?.resources ?? []).length === 0 && <span className="admin-row-sub">No resource files attached.</span>}
              <button className="btn" style={{ alignSelf: "flex-start" }} onClick={() => addResource(viewing.id)}>+ Add file</button>
            </div>
            <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase", letterSpacing: "0.04em" }}>Instructions</div>
            <pre style={{ margin: 0, maxHeight: 360, overflow: "auto", padding: "10px 12px", fontSize: 12, lineHeight: 1.5, background: "var(--surface2)", border: "1px solid var(--border)", borderRadius: 6, color: "var(--text)", fontFamily: "'SF Mono','Fira Code',monospace", whiteSpace: "pre-wrap", wordBreak: "break-word" }}>{viewing.body || "(no instructions)"}</pre>
            <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
              <button className="btn" onClick={() => setViewing(null)}>Close</button>
              <button className="btn primary" onClick={() => { const s = viewing; setViewing(null); duplicate(s); }}>Duplicate to edit</button>
            </div>
          </div>
        </section>
      </div>
    );
  }

  if (editing) {
    return (
      <div className="admin-scroll">
        <section className="admin-section">
          <div className="admin-section-header">
            <span className="admin-section-icon">📝</span>
            <span className="admin-section-title">{editing.isNew ? "NEW SKILL" : `EDIT: ${editing.id}`}</span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 12, padding: 4 }}>
            <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span className="admin-row-title">Name</span>
              <input className="admin-input" value={editing.name} placeholder="gantt-chart"
                onChange={e => setEditing({ ...editing, name: e.target.value })} />
            </label>
            <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span className="admin-row-title">Description <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>(the only line the model always sees — make it specific)</span></span>
              <input className="admin-input" value={editing.description} placeholder="Build a Gantt chart from a task list with start/end dates. Use for project timelines."
                onChange={e => setEditing({ ...editing, description: e.target.value })} />
            </label>
            <label className="admin-row" style={{ cursor: "pointer", padding: "2px 0" }}>
              <input type="checkbox" className="admin-checkbox" checked={editing.needsPython}
                onChange={e => setEditing({ ...editing, needsPython: e.target.checked })} />
              <div className="admin-row-text">
                <span className="admin-row-title">Needs the Run Python sandbox</span>
                <span className="admin-row-sub">Tick if the recipe runs code (builds files, charts, maps). Leave off for writing-only skills so they work anywhere.</span>
              </div>
            </label>
            <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span className="admin-row-title">Category <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>(type a new name to create one, or pick an existing category; blank = Uncategorised)</span></span>
              <input className="admin-input" list="skill-category-list" value={editing.category}
                placeholder="e.g. Finance"
                onChange={e => setEditing({ ...editing, category: e.target.value })} />
              <datalist id="skill-category-list">
                {categories.map(c => <option key={c} value={c} />)}
              </datalist>
            </label>
            <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span className="admin-row-title">Instructions (Markdown)</span>
              <textarea value={editing.body} onChange={e => setEditing({ ...editing, body: e.target.value })}
                spellCheck={false} rows={14}
                style={{ width: "100%", padding: "8px 10px", fontSize: 12, lineHeight: 1.5, background: "var(--surface2)", border: "1px solid var(--border)", borderRadius: 6, color: "var(--text)", fontFamily: "'SF Mono','Fira Code',monospace", resize: "vertical" }} />
            </label>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <span className="admin-row-title">Resource files <span style={{ fontWeight: 400, color: "var(--text-tertiary)" }}>— a template or helper; staged into <span style={{ fontFamily: "monospace" }}>/work/skills/</span> when the skill runs</span></span>
              {editing.isNew
                ? <span className="admin-row-sub" style={{ fontStyle: "italic" }}>Save the skill first, then re-open it to attach resource files.</span>
                : <>
                    {(skills.find(s => s.id === editing.id)?.resources ?? []).map(r => (
                      <div key={r} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
                        <span style={{ fontFamily: "monospace" }}>📎 {r}</span>
                        <button className="link-btn" style={{ color: "var(--danger, #dc2626)" }} onClick={() => removeResource(editing.id, r)}>remove</button>
                      </div>
                    ))}
                    {(skills.find(s => s.id === editing.id)?.resources ?? []).length === 0 && <span className="admin-row-sub">No resource files yet.</span>}
                    <button className="btn" style={{ alignSelf: "flex-start" }} onClick={() => addResource(editing.id)}>+ Add file</button>
                  </>}
            </div>
            <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
              <button className="btn" onClick={() => setEditing(null)}>Cancel</button>
              <button className="btn primary" disabled={!editing.name.trim() || !editing.description.trim()} onClick={save}>Save skill</button>
            </div>
          </div>
        </section>
      </div>
    );
  }

  // Filter by search, then group by category (empty → Uncategorised), categories sorted with
  // Uncategorised last; skills sorted by name within each.
  const q = query.trim().toLowerCase();
  const filtered = q
    ? skills.filter(s => s.name.toLowerCase().includes(q) || s.description.toLowerCase().includes(q) || (s.category || "").toLowerCase().includes(q))
    : skills;
  const groups = new Map<string, SkillInfo[]>();
  for (const s of filtered) {
    const cat = (s.category || "").trim() || UNCATEGORISED;
    (groups.get(cat) ?? groups.set(cat, []).get(cat)!).push(s);
  }
  const groupNames = [...groups.keys()].sort((a, b) =>
    a === UNCATEGORISED ? 1 : b === UNCATEGORISED ? -1 : a.localeCompare(b));

  const row = (s: SkillInfo) => (
    <div key={s.id} className="admin-row" style={{ alignItems: "flex-start", gap: 8 }}>
      <input type="checkbox" className="admin-checkbox" disabled={!profile} checked={enabled.has(s.id)}
        onChange={e => onToggle(s.id, e.target.checked)} style={{ marginTop: 3 }} title={profile ? "Offer this skill in the active profile" : "Set a profile active to toggle"} />
      <div className="admin-row-text" style={{ flex: 1 }}>
        <span className="admin-row-title" style={{ fontFamily: "monospace" }}>
          {s.name}
          {s.builtin && <span style={{ marginLeft: 6, fontSize: 9, fontWeight: 600, color: "var(--purple)", background: "var(--purple-bg)", border: "1px solid var(--purple-border)", borderRadius: 4, padding: "1px 4px", fontFamily: "system-ui" }}>BUILT-IN</span>}
          {!!s.requires?.includes("run_python") && <span style={{ marginLeft: 6, fontSize: 9, color: "var(--text-tertiary)", fontFamily: "system-ui" }}>🐍 needs Python</span>}
        </span>
        <span className="admin-row-sub">{s.description}</span>
      </div>
      <div style={{ display: "flex", gap: 4, flexShrink: 0 }}>
        <button className="link-btn" onClick={() => setViewing(s)} title="See the full recipe (read-only)">View</button>
        {s.builtin
          ? <button className="link-btn" onClick={() => duplicate(s)} title="Copy to a new editable skill">Duplicate</button>
          : <>
              <button className="link-btn" onClick={() => editCustom(s)}>Edit</button>
              <button className="link-btn" style={{ color: "var(--danger, #dc2626)" }} onClick={() => del(s.id, s.name)}>Delete</button>
            </>}
      </div>
    </div>
  );

  return (
    <div className="admin-scroll">
      <section className="admin-section">
        <div className="admin-section-header" style={{ justifyContent: "space-between" }}>
          <span><span className="admin-section-icon">📚</span> <span className="admin-section-title">SKILLS</span></span>
          <button className="btn" onClick={() => setEditing(blank())}>+ New skill</button>
        </div>
        <div className="admin-row-sub" style={{ padding: "0 4px 10px" }}>
          On-demand recipes the model loads with <span style={{ fontFamily: "monospace" }}>use_skill</span> when a task calls for one — only their one-line descriptions sit in the prompt.{" "}
          {profile ? <>Tick which ones <strong>{profile.name}</strong> offers.</> : <>Set a profile active (Profiles tab) to choose which it offers; all are available by default.</>}
        </div>
        <div style={{ display: "flex", padding: "0 16px 8px" }}>
          <input className="admin-input" value={query} onChange={e => setQuery(e.target.value)}
            placeholder={`Search ${skills.length} skills…`} />
        </div>
        {skills.length === 0 && <div className="admin-row-sub" style={{ padding: 8 }}>No skills loaded.</div>}
        {skills.length > 0 && filtered.length === 0 && <div className="admin-row-sub" style={{ padding: 8 }}>No skills match "{query}".</div>}
        {groupNames.map(cat => {
          const items = groups.get(cat)!.sort((a, b) => a.name.localeCompare(b.name));
          // When searching, force sections open so matches are always visible.
          const isCollapsed = !q && collapsed.has(cat);
          return (
            <div key={cat} style={{ marginBottom: 6 }}>
              <button
                onClick={() => setCollapsed(prev => { const n = new Set(prev); n.has(cat) ? n.delete(cat) : n.add(cat); return n; })}
                style={{ display: "flex", alignItems: "center", gap: 6, width: "100%", background: "none", border: "none", cursor: "pointer", padding: "6px 4px", color: "var(--text-secondary)", fontSize: 11, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                <span style={{ fontSize: 9, transform: isCollapsed ? "rotate(-90deg)" : "none", transition: "transform .12s" }}>▼</span>
                {cat}
                <span style={{ color: "var(--text-tertiary)", fontWeight: 400 }}>({items.length})</span>
              </button>
              {!isCollapsed && items.map(row)}
            </div>
          );
        })}
      </section>
    </div>
  );
}

// ── Sandbox tab ───────────────────────────────────────────────────────────────

function SandboxTab({ dirs, onChange, profileName, inherits, fullDiskAccess, onFullDiskAccess }: {
  dirs: string[];
  onChange: (dirs: string[]) => void;
  /** The active profile, if any — its folders are what this tab edits. */
  profileName?: string;
  /** This context uses the global folders (and the global full-disk-access switch). */
  inherits: boolean;
  fullDiskAccess: boolean;
  onFullDiskAccess: (on: boolean) => void;
}) {
  const [loading, setLoading] = useState(false);

  const addFolder = async () => {
    setLoading(true);
    try {
      const selected = await open({ directory: true, multiple: false, title: "Select a folder to allow" });
      if (typeof selected === "string" && selected && !dirs.includes(selected)) {
        onChange([...dirs, selected]);
      }
    } catch { }
    setLoading(false);
  };

  const removeDir = (path: string) => {
    onChange(dirs.filter(d => d !== path));
  };

  return (
    <div className="admin-scroll" style={{ display: "flex", flexDirection: "column", height: "100%" }}>
      <div style={{ flex: 1 }}>
        <div style={{ padding: "16px 20px 8px", fontSize: 12, opacity: 0.6, lineHeight: 1.5 }}>
          File tools can only access folders listed here, plus files you attach to a chat.
          {profileName && (
            <span style={{ display: "block", marginTop: 6 }}>
              {inherits
                ? <>Profile <b>{profileName}</b> uses the global folders. Adding or removing one gives it its own list.</>
                : <>These folders belong to profile <b>{profileName}</b> only.</>}
            </span>
          )}
          {dirs.length === 0 && !(inherits && fullDiskAccess) && (
            <span style={{ color: "#fb923c", display: "block", marginTop: 6 }}>
              No folders selected — file tools can't access any files. Add a folder to grant access.
            </span>
          )}
        </div>
        {dirs.length > 0 && (
          <section className="admin-section">
            {dirs.map(dir => (
              <div key={dir} className="admin-row">
                <span style={{ fontSize: 16, marginRight: 2, opacity: 0.7 }}>📁</span>
                <span style={{ flex: 1, fontFamily: "monospace", fontSize: 11, wordBreak: "break-all" }}>{dir}</span>
                <button className="icon-btn danger" onClick={() => removeDir(dir)} title="Remove">✕</button>
              </div>
            ))}
          </section>
        )}
      </div>
      <section className="admin-section" style={{ padding: "12px 20px" }}>
        <label style={{ display: "flex", alignItems: "flex-start", gap: 8, fontSize: 12, cursor: inherits ? "pointer" : "default", opacity: inherits ? 1 : 0.5 }}>
          <input type="checkbox" checked={fullDiskAccess} disabled={!inherits}
            onChange={e => onFullDiskAccess(e.target.checked)} style={{ marginTop: 2 }} />
          <span>
            <b>Full disk access</b> — let file tools read, write, move and delete <i>any</i> file
            your account can reach, not just the folders above. Off by default; never switched on
            by importing a profile.
            {!inherits && <span style={{ display: "block", marginTop: 4 }}>Not available to a profile with its own folder list.</span>}
            {inherits && fullDiskAccess && (
              <span style={{ color: "#fb923c", display: "block", marginTop: 4 }}>On — the model can change or delete any of your files.</span>
            )}
          </span>
        </label>
      </section>
      <div className="admin-footer-bar">
        <button className="btn primary" onClick={addFolder} disabled={loading}>
          {loading ? "…" : "+ Add Folder"}
        </button>
      </div>
    </div>
  );
}

// ── Server tab ────────────────────────────────────────────────────────────────

// Starter connections for well-known inference APIs. Selecting one fills provider + URL and
// flags whether an API key is expected; every field stays editable afterwards.
interface Preset { label: string; provider: ProviderKind; baseUrl: string; needsKey: boolean }
const SERVER_PRESETS: Preset[] = [
  { label: "Ollama (local)",            provider: "ollama", baseUrl: "http://localhost:11434",        needsKey: false },
  { label: "OpenAI",                    provider: "openai", baseUrl: "https://api.openai.com/v1",     needsKey: true  },
  { label: "Anthropic",                 provider: "anthropic", baseUrl: "https://api.anthropic.com/v1", needsKey: true },
  { label: "Google Gemini (OpenAI-compat)", provider: "openai", baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai", needsKey: true },
  { label: "Groq",                      provider: "openai", baseUrl: "https://api.groq.com/openai/v1", needsKey: true  },
  { label: "Together",                  provider: "openai", baseUrl: "https://api.together.xyz/v1",    needsKey: true  },
  { label: "OpenRouter",                provider: "openai", baseUrl: "https://openrouter.ai/api/v1",   needsKey: true  },
  { label: "Mistral",                   provider: "openai", baseUrl: "https://api.mistral.ai/v1",      needsKey: true  },
  { label: "LM Studio / llama.cpp / vLLM (local)", provider: "openai", baseUrl: "http://localhost:1234/v1", needsKey: false },
];

function ServerTab({ settings, onChange }: {
  settings: AppSettings;
  onChange: (s: AppSettings) => void;
}) {
  const [testState, setTestState] = useState<Record<string, string>>({});
  const servers = settings.servers ?? [];

  const update = (id: string, patch: Partial<ServerConfig>) => {
    // Changing where a server points invalidates its fetched catalog — clear it (and the enabled
    // set) so stale models from the old endpoint don't linger; the next fetch reseeds. Hand-typed
    // models are kept.
    const resetsCatalog = "baseUrl" in patch || "provider" in patch;
    onChange({ ...settings, servers: servers.map(s => {
      if (s.id !== id) return s;
      const next = { ...s, ...patch };
      if (resetsCatalog) { next.catalog = undefined; next.models = []; }
      return next;
    }) });
  };
  const remove = (id: string) =>
    onChange({ ...settings, servers: servers.filter(s => s.id !== id) });
  const add = () =>
    onChange({ ...settings, servers: [...servers,
      { id: crypto.randomUUID(), name: `Server ${servers.length + 1}`, provider: "ollama", baseUrl: "http://localhost:11434" }] });

  const test = async (s: ServerConfig) => {
    setTestState(t => ({ ...t, [s.id]: "testing" }));
    try {
      const list = await invoke<string[]>("get_models",
        { args: { base_url: s.baseUrl, provider: s.provider, api_key: s.apiKey ?? null } });
      setTestState(t => ({ ...t, [s.id]: `ok:${list.length}` }));
    } catch (e) { setTestState(t => ({ ...t, [s.id]: `err:${String(e)}` })); }
  };

  return (
    <div className="admin-scroll" style={{ padding: "20px 20px 0" }}>
      <div className="server-section">
        <h3 className="server-heading">Inference Servers</h3>
        <p className="server-note" style={{ marginTop: 0 }}>
          Add any Ollama or OpenAI-compatible endpoint (OpenAI, Anthropic, Groq, OpenRouter, Together, Mistral,
          or local servers like LM Studio / llama.cpp / vLLM). Models from every server appear together in the
          model dropdown, prefixed with the server name, and each chat is routed to its model's server. Keys are
          stored locally.
        </p>

        {servers.map(s => {
          const st = testState[s.id] ?? "";
          return (
            <div key={s.id} style={{ border: "1px solid var(--border-color, #333)", borderRadius: 8, padding: 12, marginTop: 12 }}>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <input className="admin-input" style={{ flex: "0 0 150px" }} value={s.name}
                  onChange={e => update(s.id, { name: e.target.value })} placeholder="Server name" />
                <select className="admin-input" style={{ flex: "0 0 140px" }} value={s.provider}
                  onChange={e => update(s.id, { provider: e.target.value as ProviderKind })}>
                  <option value="ollama">Ollama</option>
                  <option value="openai">OpenAI-compatible</option>
                  <option value="anthropic">Anthropic</option>
                </select>
                <select className="admin-input" style={{ flex: 1 }}
                  value={SERVER_PRESETS.find(p => p.provider === s.provider && p.baseUrl === s.baseUrl)?.label ?? ""}
                  onChange={e => { const p = SERVER_PRESETS.find(x => x.label === e.target.value); if (p) update(s.id, { provider: p.provider, baseUrl: p.baseUrl }); }}>
                  <option value="">Preset…</option>
                  {SERVER_PRESETS.map(p => <option key={p.label} value={p.label}>{p.label}</option>)}
                </select>
                <button className="icon-btn danger" onClick={() => remove(s.id)} title="Remove server">✕</button>
              </div>
              <input className="admin-input" style={{ fontFamily: "monospace", marginTop: 8 }} value={s.baseUrl}
                onChange={e => update(s.id, { baseUrl: e.target.value })}
                placeholder={s.provider === "anthropic" ? "https://api.anthropic.com/v1" : s.provider === "openai" ? "https://api.openai.com/v1" : "http://localhost:11434"} />
              {s.provider !== "ollama" && (
                <input className="admin-input" type="password" style={{ fontFamily: "monospace", marginTop: 8 }} value={isRef(s.apiKey) ? "" : s.apiKey ?? ""}
                  onChange={e => update(s.id, { apiKey: e.target.value || undefined })}
                  placeholder={isRef(s.apiKey) ? "Saved in the system keychain — type to replace"
                    : s.provider === "anthropic" ? "Anthropic API key (sk-ant-…)" : "API key (blank for keyless local servers)"} />
              )}
              <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 8 }}>
                <button className="btn" onClick={() => test(s)} disabled={st === "testing"}>Test</button>
                {st === "testing" && <span style={{ fontSize: 12, opacity: 0.6 }}>Testing…</span>}
                {st.startsWith("ok:") && <span style={{ fontSize: 12, color: "#4ade80" }}>✓ {st.slice(3)} models</span>}
                {st.startsWith("err:") && <span style={{ fontSize: 12, color: "#f87171" }}>✕ {st.slice(4)}</span>}
              </div>
            </div>
          );
        })}

        <button className="btn" style={{ marginTop: 12 }} onClick={add}>+ Add Server</button>
      </div>
    </div>
  );
}

// ── Defaults tab ─────────────────────────────────────────────────────────────

function DefaultsTab({ settings, onChange }: { settings: AppSettings; onChange: (s: AppSettings) => void }) {
  const params = settings.chatParams ?? DEFAULT_CHAT_PARAMS;
  const setParams = (p: ChatParams) => onChange({ ...settings, chatParams: p });

  return (
    <div className="admin-scroll" style={{ padding: "16px 20px" }}>
      <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4 }}>Global Chat Defaults</div>
      <div style={{ fontSize: 11, color: "var(--text-secondary)", marginBottom: 16, lineHeight: 1.5 }}>
        New chats use these settings. Profiles can override them, and you can always change them per-chat using the sliders icon in the input bar.
      </div>

      <section style={{ marginBottom: 20 }}>
        <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: 12 }}>Presets</div>
        <ChatParamsDefaults params={params} onChange={setParams} />
      </section>

      <div style={{ height: 1, background: "var(--border)", marginBottom: 20 }} />

      <section>
        <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: 12 }}>Advanced</div>
        <AdvancedParamsContent draft={params} onChange={setParams} />
      </section>

      {settings.chatParams && (
        <button className="link-btn" style={{ marginTop: 16 }}
          onClick={() => onChange({ ...settings, chatParams: undefined })}>
          Reset all to factory defaults
        </button>
      )}
    </div>
  );
}

// ── Admin Panel modal ─────────────────────────────────────────────────────────

export function AdminPanel({ settings, onSave, onClose }: Props) {
  const [tab, setTab] = useState<Tab>("tools");
  const [draft, setDraft] = useState<AppSettings>({ ...settings, servers: [...(settings.servers ?? [])], models: [...(settings.models ?? [])] });

  // The active profile (if any) or global settings is the "context" for MCP/OpenAPI/Sandbox/Server tabs
  const activeProfile = draft.profiles.find(p => p.id === draft.activeProfileId) ?? null;

  // Skills are loaded from disk by the backend (built-ins seeded there); fetch the catalogue for the
  // Skills tab. Per-profile enablement: undefined = all; a list = only those.
  const [availableSkills, setAvailableSkills] = useState<SkillInfo[]>([]);
  const reloadSkills = () => invoke<SkillInfo[]>("get_skills").then(setAvailableSkills).catch(() => {});
  useEffect(() => { reloadSkills(); }, []);
  const toggleSkill = (skillId: string, on: boolean) => {
    if (!activeProfile) return;
    setDraft(d => ({ ...d, profiles: d.profiles.map(p => {
      if (p.id !== activeProfile.id) return p;
      const cur = p.enabledSkillIds ?? availableSkills.map(s => s.id); // undefined = all enabled
      const next = on ? [...new Set([...cur, skillId])] : cur.filter(id => id !== skillId);
      return { ...p, enabledSkillIds: next };
    }) }));
  };
  // Tools are now stored globally in toolRegistry; profiles reference by ID
  const ctxMCP     = draft.toolRegistry.mcpServers;
  const ctxOpenAPI = draft.toolRegistry.openapiSpecs;
  const ctxSparql  = draft.toolRegistry.sparqlEndpoints;
  // What the file tools actually get for this context (harness item 2): a profile without its own
  // list inherits the global folders and the full-disk-access switch.
  const ctxAccess  = fileAccessFor(activeProfile, draft);
  const ctxDirs    = ctxAccess.dirs;
  const ctxInherits = !activeProfile || activeProfile.allowedDirs === undefined;

  const setCtxMCP = (servers: StoredMCPServer[]) => {
    setDraft(d => {
      // Auto-enable any newly added servers in the active profile so they
      // aren't immediately excluded by syncServers after clicking Done.
      const prevIds = new Set(d.toolRegistry.mcpServers.map(s => s.id));
      const newIds = servers.filter(s => !prevIds.has(s.id)).map(s => s.id);
      const profiles = newIds.length > 0 && d.activeProfileId
        ? d.profiles.map(p => p.id === d.activeProfileId
            ? { ...p, enabledMcpServerIds: [...(p.enabledMcpServerIds ?? []), ...newIds] }
            : p)
        : d.profiles;
      return { ...d, toolRegistry: { ...d.toolRegistry, mcpServers: servers }, profiles };
    });
  };
  const setCtxOpenAPI = (specs: StoredOpenAPISpec[]) => {
    setDraft(d => {
      // Auto-enable any newly added specs in the active profile.
      const prevIds = new Set(d.toolRegistry.openapiSpecs.map(s => s.id));
      const newIds = specs.filter(s => !prevIds.has(s.id)).map(s => s.id);
      const profiles = newIds.length > 0 && d.activeProfileId
        ? d.profiles.map(p => p.id === d.activeProfileId
            ? { ...p, enabledOpenapiSpecIds: [...(p.enabledOpenapiSpecIds ?? []), ...newIds] }
            : p)
        : d.profiles;
      return { ...d, toolRegistry: { ...d.toolRegistry, openapiSpecs: specs }, profiles };
    });
  };
  const setCtxSparql = (endpoints: StoredSparqlEndpoint[]) => {
    setDraft(d => {
      // Auto-enable any newly added endpoints in the active profile.
      const prevIds = new Set(d.toolRegistry.sparqlEndpoints.map(s => s.id));
      const newIds = endpoints.filter(s => !prevIds.has(s.id)).map(s => s.id);
      const profiles = newIds.length > 0 && d.activeProfileId
        ? d.profiles.map(p => p.id === d.activeProfileId
            ? { ...p, enabledSparqlEndpointIds: [...(p.enabledSparqlEndpointIds ?? []), ...newIds] }
            : p)
        : d.profiles;
      return { ...d, toolRegistry: { ...d.toolRegistry, sparqlEndpoints: endpoints }, profiles };
    });
  };
  const setCtxDirs = (dirs: string[]) => {
    if (activeProfile) {
      setDraft(d => ({ ...d, profiles: d.profiles.map(p => p.id === activeProfile.id ? { ...p, allowedDirs: dirs } : p) }));
    } else {
      setDraft(d => ({ ...d, allowedDirs: dirs }));
    }
  };
  // The Images tab only appears once image generation is switched on (keeps the bar clean otherwise).
  const imageGenEnabled = draft.enabledTools?.generate_image === true;
  const tabs: { id: Tab; icon: string; label: string }[] = [
    { id: "profiles", icon: "🤖",  label: "Profiles" },
    { id: "tools",    icon: "⚡",  label: "Tools" },
    ...(imageGenEnabled ? [{ id: "images" as Tab, icon: "🎨", label: "Images" }] : []),
    { id: "skills",   icon: "📚",  label: "Skills" },
    { id: "models",   icon: "🖥",  label: "Models" },
    { id: "openapi",  icon: "🌐",  label: "OpenAPI" },
    { id: "sparql",   icon: "🔗",  label: "SPARQL" },
    { id: "mcp",      icon: "🔌",  label: "MCP" },
    { id: "sandbox",  icon: "🔒",  label: "Sandbox" },
    { id: "server",   icon: "⚙️",  label: "Server" },
    { id: "defaults", icon: "🎛",  label: "Defaults" },
  ];

  // If the Images tab is open and image generation gets switched off, fall back to Tools so the
  // content area isn't left blank.
  useEffect(() => {
    if (tab === "images" && !imageGenEnabled) setTab("tools");
  }, [tab, imageGenEnabled]);

  const saveAndClose = () => { onSave(draft); onClose(); };

  return (
    // The panel batches edits into `draft`, so it only closes via the Done button (which
    // saves). A backdrop click is deliberately ignored so an accidental click outside can't
    // dismiss it and lose the changes.
    <div className="modal-overlay">
      <div className="admin-modal" onClick={e => e.stopPropagation()}>
        <div className="admin-header">
          <span className="admin-title">Admin</span>
          <button className="btn primary" onClick={saveAndClose}>Done</button>
        </div>
        <div className="admin-tabbar">
          {tabs.map(t => (
            <button key={t.id} className={`admin-tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>
              <span>{t.icon}</span>
              <span>{t.label}</span>
            </button>
          ))}
        </div>
        <div className="admin-divider" />
        {activeProfile && ["mcp","openapi","sparql","tools","skills","sandbox","server"].includes(tab) && (
          <div style={{ padding: "4px 16px", background: "var(--purple-bg)", borderBottom: "1px solid var(--purple-border)", fontSize: 11, color: "var(--purple)", display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
            <span>🤖</span> Profile: <strong>{activeProfile.name}</strong>
          </div>
        )}
        <div className="admin-content">
          {tab === "profiles" && <ProfilesTab settings={draft} onChange={setDraft} />}
          {tab === "tools"   && <ToolsTab   settings={draft} onChange={setDraft} />}
          {tab === "images"  && <ImageGenTab settings={draft} onChange={setDraft} />}
          {tab === "skills"  && <SkillsTab  skills={availableSkills} profile={activeProfile} onToggle={toggleSkill} onReload={reloadSkills} />}
          {tab === "models"  && <ModelsTab  settings={draft} onChange={setDraft} />}
          {tab === "openapi" && <OpenAPITab stored={ctxOpenAPI} onChange={setCtxOpenAPI} inProfile={activeProfile ? activeProfile.enabledOpenapiSpecIds : null} />}
          {tab === "sparql"  && <SparqlTab stored={ctxSparql} onChange={setCtxSparql} />}
          {tab === "mcp"     && <MCPTab stored={ctxMCP} onChange={setCtxMCP} />}
          {tab === "sandbox" && (
            <SandboxTab
              dirs={ctxDirs}
              onChange={setCtxDirs}
              profileName={activeProfile?.name}
              inherits={ctxInherits}
              fullDiskAccess={draft.fullDiskAccess === true}
              onFullDiskAccess={on => setDraft(d => ({ ...d, fullDiskAccess: on }))}
            />
          )}
          {tab === "server"  && <ServerTab  settings={draft} onChange={setDraft} />}
          {tab === "defaults" && <DefaultsTab settings={draft} onChange={setDraft} />}
        </div>
      </div>
    </div>
  );
}
