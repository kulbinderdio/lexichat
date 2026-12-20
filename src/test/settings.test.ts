import { describe, it, expect, beforeEach, vi } from "vitest";
import { loadSettings, saveSettings } from "../App";
import { reconcileCatalog } from "../AdminPanel";
import { DEFAULT_CHAT_PARAMS } from "../ChatParamsPanel";
import { resolveProfileContext } from "../JobsPanel";
import { chosenContextSize, limitsFor, setModelLimit } from "../modelLimits";
import type { Profile } from "../AdminPanel";

const DEFAULT_HOST = "http://localhost:11434";

beforeEach(() => {
  localStorage.clear();
});

describe("loadSettings", () => {
  it("returns defaults when localStorage is empty", () => {
    const s = loadSettings();
    expect(s.host).toBe(DEFAULT_HOST);
    expect(s.models).toEqual([]);
    expect(s.profiles).toEqual([]);
    expect(s.activeProfileId).toBeNull();
    expect(s.maxTools).toBe(30);
  });

  it("defaults include empty toolRegistry", () => {
    const s = loadSettings();
    expect(s.toolRegistry).toBeDefined();
    expect(s.toolRegistry.mcpServers).toEqual([]);
    // openapiSpecs may contain built-in specs (Wikipedia etc.) so just check it's an array
    expect(Array.isArray(s.toolRegistry.openapiSpecs)).toBe(true);
  });

  it("merges saved values over defaults", () => {
    localStorage.setItem("lexi_settings", JSON.stringify({ host: "http://localhost:1234" }));
    const s = loadSettings();
    expect(s.host).toBe("http://localhost:1234");
    expect(s.maxTools).toBe(30);
    expect(s.models).toEqual([]);
  });

  it("returns defaults for corrupted JSON", () => {
    localStorage.setItem("lexi_settings", "not valid json {{{");
    const s = loadSettings();
    expect(s.host).toBe(DEFAULT_HOST);
  });

  it("preserves saved profiles (new format)", () => {
    const profiles = [{
      id: "p1", name: "Work", systemPrompt: "", model: "llama3", maxTools: 30,
      enabledTools: {}, enabledMcpServerIds: [], enabledOpenapiSpecIds: [],
    }];
    localStorage.setItem("lexi_settings", JSON.stringify({
      profiles,
      toolRegistry: { mcpServers: [], openapiSpecs: [] },
    }));
    const s = loadSettings();
    expect(s.profiles).toHaveLength(1);
    expect(s.profiles[0].id).toBe("p1");
    expect(s.profiles[0].enabledMcpServerIds).toEqual([]);
    expect(s.profiles[0].enabledOpenapiSpecIds).toEqual([]);
  });

  it("preserves saved enabledTools", () => {
    localStorage.setItem("lexi_settings", JSON.stringify({
      enabledTools: { read_file: false, list_files: true, web_search: false },
    }));
    const s = loadSettings();
    expect(s.enabledTools.read_file).toBe(false);
    expect(s.enabledTools.web_search).toBe(false);
  });
});

describe("migration from legacy format", () => {
  it("migrates top-level mcpServers/openapiSpecs into toolRegistry", () => {
    const legacy = {
      host: DEFAULT_HOST,
      mcpServers: [{ id: "mcp1", name: "My Server", command: "node server.js", args: [], env: {} }],
      openapiSpecs: [{ id: "spec1", title: "My API", base_url: "https://api.example.com", spec_json: "{}", enabled: true }],
      profiles: [],
    };
    localStorage.setItem("lexi_settings", JSON.stringify(legacy));
    const s = loadSettings();
    expect(s.toolRegistry.mcpServers).toHaveLength(1);
    expect(s.toolRegistry.mcpServers[0].id).toBe("mcp1");
    // spec1 plus any built-in specs
    expect(s.toolRegistry.openapiSpecs.some(sp => sp.id === "spec1")).toBe(true);
    expect(s.mcpServers).toBeUndefined();
    expect(s.openapiSpecs).toBeUndefined();
  });

  it("migrates per-profile mcpServers/openapiSpecs into registry and ID lists", () => {
    const legacy = {
      host: DEFAULT_HOST,
      mcpServers: [],
      openapiSpecs: [],
      profiles: [{
        id: "p1", name: "Work", systemPrompt: "", model: "", maxTools: 30, enabledTools: {},
        mcpServers: [{ id: "mcp1", name: "S1", command: "s1", args: [], env: {} }],
        openapiSpecs: [{ id: "spec1", title: "T1", base_url: "https://t1.example.com", spec_json: "{}", enabled: true }],
      }],
    };
    localStorage.setItem("lexi_settings", JSON.stringify(legacy));
    const s = loadSettings();
    expect(s.toolRegistry.mcpServers.some(m => m.id === "mcp1")).toBe(true);
    expect(s.toolRegistry.openapiSpecs.some(sp => sp.id === "spec1")).toBe(true);
    expect(s.profiles[0].enabledMcpServerIds).toContain("mcp1");
    expect(s.profiles[0].enabledOpenapiSpecIds).toContain("spec1");
    expect((s.profiles[0] as any).mcpServers).toBeUndefined();
    expect((s.profiles[0] as any).openapiSpecs).toBeUndefined();
  });

  it("deduplicates tools that appear in both global and profile", () => {
    const sharedMcp = { id: "mcp1", name: "Shared", command: "s", args: [], env: {} };
    const legacy = {
      host: DEFAULT_HOST,
      mcpServers: [sharedMcp],
      openapiSpecs: [],
      profiles: [{
        id: "p1", name: "Work", systemPrompt: "", model: "", maxTools: 30, enabledTools: {},
        mcpServers: [sharedMcp],
        openapiSpecs: [],
      }],
    };
    localStorage.setItem("lexi_settings", JSON.stringify(legacy));
    const s = loadSettings();
    expect(s.toolRegistry.mcpServers.filter(m => m.id === "mcp1")).toHaveLength(1);
  });

  it("skips migration when toolRegistry already present", () => {
    const modern = {
      host: DEFAULT_HOST,
      toolRegistry: {
        mcpServers: [{ id: "mcp1", name: "S", command: "s", args: [], env: {} }],
        openapiSpecs: [],
      },
      profiles: [{ id: "p1", name: "Work", systemPrompt: "", model: "", maxTools: 30,
        enabledTools: {}, enabledMcpServerIds: ["mcp1"], enabledOpenapiSpecIds: [] }],
    };
    localStorage.setItem("lexi_settings", JSON.stringify(modern));
    const s = loadSettings();
    expect(s.toolRegistry.mcpServers).toHaveLength(1);
    expect(s.profiles[0].enabledMcpServerIds).toEqual(["mcp1"]);
  });
});

describe("saveSettings + loadSettings round-trip", () => {
  it("persists host change", () => {
    const s = loadSettings();
    saveSettings({ ...s, host: "http://remote:11434" });
    expect(loadSettings().host).toBe("http://remote:11434");
  });

  it("persists model list", () => {
    const s = loadSettings();
    saveSettings({ ...s, models: ["gemma4:9b", "llama3.2"] });
    expect(loadSettings().models).toEqual(["gemma4:9b", "llama3.2"]);
  });

  it("persists activeProfileId", () => {
    const s = loadSettings();
    saveSettings({ ...s, activeProfileId: "profile-abc" });
    expect(loadSettings().activeProfileId).toBe("profile-abc");
  });

  it("persists maxTools", () => {
    const s = loadSettings();
    saveSettings({ ...s, maxTools: 10 });
    expect(loadSettings().maxTools).toBe(10);
  });

  it("overwrites previous save", () => {
    const s = loadSettings();
    saveSettings({ ...s, host: "http://first:11434" });
    saveSettings({ ...s, host: "http://second:11434" });
    expect(loadSettings().host).toBe("http://second:11434");
  });

  it("round-trips toolRegistry with servers and specs", () => {
    const s = loadSettings();
    const updated = {
      ...s,
      toolRegistry: {
        mcpServers: [{ id: "m1", name: "Test", command: "test", args: [], env: {} }],
        openapiSpecs: [{ id: "sp1", title: "API", base_url: "https://api.example.com", spec_json: "{}", enabled: true }],
      },
    };
    saveSettings(updated);
    const loaded = loadSettings();
    expect(loaded.toolRegistry.mcpServers).toHaveLength(1);
    expect(loaded.toolRegistry.mcpServers[0].id).toBe("m1");
    expect(loaded.toolRegistry.openapiSpecs.some(sp => sp.id === "sp1")).toBe(true);
  });

  it("round-trips profile enabledMcpServerIds and enabledOpenapiSpecIds", () => {
    const s = loadSettings();
    const profile = {
      id: "p1", name: "Dev", systemPrompt: "", model: "", maxTools: 30,
      enabledTools: {}, enabledMcpServerIds: ["m1"], enabledOpenapiSpecIds: ["sp1"],
    };
    // The registry must actually hold what the profile enables — load-time pruning drops
    // references to entries that no longer exist (see the dangling-id test below).
    saveSettings({
      ...s,
      toolRegistry: {
        ...s.toolRegistry,
        mcpServers: [{ id: "m1", name: "Test", command: "test", args: [], env: {} }],
        openapiSpecs: [...s.toolRegistry.openapiSpecs,
          { id: "sp1", title: "API", base_url: "https://api.example.com", spec_json: "{}", enabled: true }],
      },
      profiles: [profile],
    });
    const loaded = loadSettings();
    expect(loaded.profiles[0].enabledMcpServerIds).toEqual(["m1"]);
    expect(loaded.profiles[0].enabledOpenapiSpecIds).toEqual(["sp1"]);
  });

  // Deleting a spec/server from the registry leaves dead ids behind in every profile that had it
  // enabled — they render as nothing but make a profile look configured when it isn't. Observed in
  // the wild: 31 dead references across 8 profiles, three of which had NO live specs left at all.
  it("prunes enabled-ids whose registry entry no longer exists, keeping live ones", () => {
    const s = loadSettings();
    saveSettings({
      ...s,
      toolRegistry: {
        ...s.toolRegistry,
        mcpServers: [{ id: "live-m", name: "Live", command: "x", args: [], env: {} }],
        openapiSpecs: [...s.toolRegistry.openapiSpecs,
          { id: "live-sp", title: "Live API", base_url: "https://api.example.com", spec_json: "{}", enabled: true }],
      },
      profiles: [{
        id: "p1", name: "Dev", systemPrompt: "", model: "", maxTools: 30, enabledTools: {},
        enabledMcpServerIds: ["live-m", "deleted-m"],
        enabledOpenapiSpecIds: ["live-sp", "deleted-sp"],
        enabledSparqlEndpointIds: ["deleted-q"],
      }],
    });
    const p = loadSettings().profiles[0];
    expect(p.enabledOpenapiSpecIds).toEqual(["live-sp"]);
    expect(p.enabledMcpServerIds).toEqual(["live-m"]);
    expect(p.enabledSparqlEndpointIds).toEqual([]);
  });
});

// Harness item 7: keys, tokens and MCP environment values live in the system keychain. Settings
// and job files hold only `keychain:` references; the values go to Rust via store_secrets.
describe("secrets stay out of localStorage and job files", () => {
  const SECRETS = ["SEC-server-key", "SEC-legacy-key", "SEC-bearer", "SEC-env", "SEC-pw",
                   "SEC-client", "SEC-access", "SEC-refresh", "SEC-override"];

  function withSecrets() {
    const s = loadSettings();
    s.servers = [{ id: "srv1", name: "OpenAI", provider: "openai", baseUrl: "https://api.example", apiKey: "SEC-server-key" } as never];
    (s as { apiKey?: string }).apiKey = "SEC-legacy-key";
    s.toolRegistry = {
      ...s.toolRegistry,
      mcpServers: [{ id: "m1", name: "GitHub", command: "npx gh", args: [], env: { GITHUB_TOKEN: "SEC-env" },
        auth: { type: "basic", basic_username: "me", basic_password: "SEC-pw" } }],
      openapiSpecs: [...s.toolRegistry.openapiSpecs,
        { id: "gh", title: "GH", baseUrl: "https://api.example", specJson: "{}", enabled: true,
          auth: { type: "oauth2", client_id: "cid", client_secret: "SEC-client", access_token: "SEC-access", refresh_token: "SEC-refresh" } } as never],
    };
    s.profiles = [{ id: "p1", name: "Work", toolAuthOverrides: { gh: { type: "bearer", bearer_token: "SEC-override" } } } as never];
    return s;
  }

  it("saving settings leaves no key or token in localStorage, and hands them to the keychain", async () => {
    const { invoke } = await import("@tauri-apps/api/core");
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockResolvedValue({ saved: 9, problem: null });

    saveSettings(withSecrets());

    const raw = localStorage.getItem("lexi_settings") ?? "";
    for (const secret of SECRETS) expect(raw).not.toContain(secret);
    expect(raw).toContain("keychain:settings/toolRegistry/mcpServers/m1/env/GITHUB_TOKEN");
    expect(raw).toContain("\"basic_username\":\"me\""); // non-secrets stay
    const stored = vi.mocked(invoke).mock.calls.find(c => c[0] === "store_secrets")?.[1] as { args: { secrets: Record<string, string> } };
    expect(Object.values(stored.args.secrets).sort()).toEqual(SECRETS.filter(x => x !== "SEC-bearer").sort());
  });

  it("a job sent for saving carries references, not the values", async () => {
    const { jobForSaving } = await import("../JobsPanel");
    const { invoke } = await import("@tauri-apps/api/core");
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockResolvedValue({ saved: 2, problem: null });
    const job = jobForSaving({
      id: "j1", name: "Digest", profile_context: {
        openapi_specs: [{ id: "gh", auth: { type: "bearer", bearer_token: "SEC-bearer" } }],
        mcp_servers: [{ id: "m1", env: { GITHUB_TOKEN: "SEC-env" } }],
      },
    } as never);
    const text = JSON.stringify(job);
    for (const secret of SECRETS) expect(text).not.toContain(secret);
    expect(vi.mocked(invoke).mock.calls.some(c => c[0] === "store_secrets")).toBe(true);
  });
});

// Harness item 23: limits belong to a model on a server.
describe("limits for one model", () => {
  const servers = [
    { id: "a", name: "A", provider: "ollama" as const, baseUrl: "http://a", catalog: ["small", "big"], models: ["small", "big"],
      modelLimits: { big: { total_calls: 60 } } },
    { id: "b", name: "B", provider: "openai" as const, baseUrl: "http://b", catalog: ["small"], models: ["small"] },
  ];

  it("changing one model's limits leaves other models alone", () => {
    const changed = setModelLimit(setModelLimit(servers, "a", "small", "calls_per_tool", 4), "a", "small", "reasoning", "off");
    saveSettings({ ...loadSettings(), servers: changed });
    const saved = loadSettings().servers;
    expect(limitsFor(saved, "a", "small")).toEqual({ calls_per_tool: 4, reasoning: "off" });
    expect(limitsFor(saved, "a", "big")).toEqual({ total_calls: 60 });
    expect(limitsFor(saved, "b", "small")).toBeUndefined(); // the same name on another server
    expect(limitsFor(saved, undefined, "small")).toEqual({ calls_per_tool: 4, reasoning: "off" });

    // Emptying a field goes back to the usual value, and a refreshed model list keeps the rest.
    const cleared = setModelLimit(changed, "a", "big", "total_calls", undefined);
    expect(cleared[0].modelLimits).toEqual({ small: { calls_per_tool: 4, reasoning: "off" } });
    expect(reconcileCatalog(changed[0], ["small", "big", "new"]).modelLimits).toEqual(changed[0].modelLimits);
  });

  it("a context size chosen in the chat or profile comes before the model's", () => {
    const limits = { num_ctx: 8192 };
    expect(chosenContextSize(DEFAULT_CHAT_PARAMS, undefined)).toBeUndefined();
    expect(chosenContextSize(DEFAULT_CHAT_PARAMS, limits)).toBe(8192);
    expect(chosenContextSize({ ...DEFAULT_CHAT_PARAMS, numCtx: 16384 }, limits)).toBe(16384);
    expect(chosenContextSize({ ...DEFAULT_CHAT_PARAMS, contextSize: "long" }, limits)).toBe(131072);
    const profile = { id: "p", name: "P", enabledTools: {}, model: "small" } as unknown as Profile;
    expect(resolveProfileContext(profile, [], [], [], [], [], [], false, false, limits).num_ctx).toBe(8192);
  });
});
