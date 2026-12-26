import { describe, it, expect } from "vitest";
import { buildExportEnvelope, parseImport, mergeImport, dedupeRegistry } from "../profileIO";
import type { Profile, AppSettings, StoredOpenAPISpec, StoredMCPServer } from "../AdminPanel";
import { fileAccessFor } from "../fileAccess";
import { resolveProfileContext } from "../JobsPanel";

const spec = (id: string): StoredOpenAPISpec => ({
  id, title: `Spec ${id}`, base_url: "https://api.example.com", spec_json: "{}",
  auth: { type: "apikey", api_key_header: "X-Key", api_key_value: "SECRET-123" },
});
const mcp = (id: string): StoredMCPServer => ({
  id, name: `Srv ${id}`, command: "/usr/local/bin/thing", args: [],
  env: { API_TOKEN: "SECRET-ENV" },
  auth: { type: "bearer", bearer_token: "SECRET-BEARER" },
});
const profile = (over: Partial<Profile> = {}): Profile => ({
  id: "p1", name: "Research", systemPrompt: "you research", model: "qwen3.6:latest",
  enabledTools: {}, enabledMcpServerIds: ["m1"], enabledOpenapiSpecIds: ["s1", "builtin-wikipedia"],
  enabledSparqlEndpointIds: [], maxTools: 30, allowedDirs: ["/Users/dio/secret"], ...over,
});
const settings = (over: Partial<AppSettings> = {}): AppSettings => ({
  host: "http://localhost:11434", models: [], profiles: [], activeProfileId: null,
  maxTools: 30, maxSteps: 20, webSearchResults: 10, enabledTools: {},
  toolRegistry: { openapiSpecs: [spec("s1")], sparqlEndpoints: [], mcpServers: [mcp("m1")] },
  ...over,
} as AppSettings);

describe("buildExportEnvelope", () => {
  it("bundles enabled APIs with all secrets stripped and no built-ins or local paths", () => {
    const env = buildExportEnvelope(profile(), settings().toolRegistry);
    const json = JSON.stringify(env);
    expect(json).not.toContain("SECRET-123");
    expect(json).not.toContain("SECRET-ENV");
    expect(json).not.toContain("SECRET-BEARER");
    expect(json).not.toContain("/Users/dio/secret");
    // The API definition is still there (just without the key), built-in id is not bundled.
    expect(env.toolRegistry.openapiSpecs.map(s => s.id)).toEqual(["s1"]);
    expect(env.toolRegistry.openapiSpecs[0].auth?.type).toBe("apikey");   // shape kept
    expect(env.toolRegistry.openapiSpecs[0].auth?.api_key_value).toBeUndefined(); // secret gone
    expect(env.toolRegistry.mcpServers[0].env).toEqual({ API_TOKEN: "" }); // key kept, value blanked
    expect(env.profile.allowedDirs).toEqual([]);
  });
});

describe("parseImport", () => {
  it("accepts v2, v1 (profile-only), and rejects junk", () => {
    const v2 = buildExportEnvelope(profile(), settings().toolRegistry);
    expect(parseImport(v2)?.openapiSpecs).toHaveLength(1);
    expect(parseImport({ lexichat_export_version: 1, profile: profile() })?.openapiSpecs).toEqual([]);
    expect(parseImport({ foo: "bar" })).toBeNull();
    expect(parseImport({ lexichat_export_version: 2, profile: { name: "x" } })).toBeNull(); // no systemPrompt
  });
});

describe("mergeImport", () => {
  it("adds bundled APIs, keeps enabled-id references resolving, and flags credentials", () => {
    const env = buildExportEnvelope(profile(), settings().toolRegistry);
    const bundle = parseImport(env)!;
    // Fresh install: empty registry, model not installed.
    const target = settings({ toolRegistry: { openapiSpecs: [], sparqlEndpoints: [], mcpServers: [] }, models: [] });
    const res = mergeImport(bundle, target, "new-id");

    // The spec the profile references is now in the registry (referential integrity).
    expect(res.settings.toolRegistry.openapiSpecs.map(s => s.id)).toContain("s1");
    const imported = res.settings.profiles.at(-1)!;
    expect(imported.enabledOpenapiSpecIds).toContain("s1");
    expect(imported.id).toBe("new-id");
    expect(imported.allowedDirs).toEqual([]);
    expect(res.warnings.some(w => w.includes("Re-enter credentials"))).toBe(true);
    expect(res.warnings.some(w => w.includes("qwen3.6"))).toBe(true); // model missing
  });

  // Harness item 2: an imported profile starts with an empty folder list, and an empty list
  // used to mean "every file". It must mean no file access, in chat and in jobs alike — even if
  // the bundle was crafted to carry folders or a full-access flag, and even if this machine has
  // full disk access switched on for its own profiles.
  it("an imported profile with no folders gets no file access", () => {
    const env = buildExportEnvelope(profile(), settings().toolRegistry);
    const bundle = parseImport(env)!;
    (bundle.profile as any).allowedDirs = ["/"];
    (bundle.profile as any).fullDiskAccess = true;
    const target = settings({ allowedDirs: ["/Users/dio/Documents"], fullDiskAccess: true });
    const res = mergeImport(bundle, target, "new-id");
    const imported = res.settings.profiles.at(-1)!;

    expect(fileAccessFor(imported, res.settings)).toEqual({ dirs: [], fullDiskAccess: false });
    // Jobs follow the same rule as chat: no falling back to the global folders.
    const job = resolveProfileContext(imported, [], [], [], res.settings.allowedDirs);
    expect(job.allowed_dirs).toEqual([]);
    expect(job.full_disk_access).toBe(false);
  });

  it("an imported profile never brings 'Run MCP tools without asking'", () => {
    const env = buildExportEnvelope(profile(), settings().toolRegistry);
    const bundle = parseImport(env)!;
    (bundle.profile as any).mcpWithoutAsking = true;
    const imported = mergeImport(bundle, settings(), "new-id").settings.profiles.at(-1)!;
    expect(imported.mcpWithoutAsking).toBeUndefined();
  });

  it("a profile without its own folder list inherits the global folders and switch", () => {
    const s = settings({ allowedDirs: ["/Users/dio/Documents"], fullDiskAccess: true });
    const own = profile({ allowedDirs: undefined });
    expect(fileAccessFor(own, s)).toEqual({ dirs: ["/Users/dio/Documents"], fullDiskAccess: true });
    expect(fileAccessFor(undefined, settings())).toEqual({ dirs: [], fullDiskAccess: false });
  });

  it("does not duplicate an API already in the registry", () => {
    const env = buildExportEnvelope(profile(), settings().toolRegistry);
    const bundle = parseImport(env)!;
    // Target already has s1.
    const target = settings();
    const res = mergeImport(bundle, target, "new-id");
    expect(res.settings.toolRegistry.openapiSpecs.filter(s => s.id === "s1")).toHaveLength(1);
  });
});

describe("import dedup (content-based, not just id)", () => {
  const dupSpec = (id: string): StoredOpenAPISpec => ({
    id, title: "Members API", base_url: "https://members-api.parliament.uk", spec_json: "{}",
    auth: { type: "none" },
  });

  it("mergeImport reuses an existing API instead of adding a content-duplicate, and remaps the profile", () => {
    const base = settings({
      toolRegistry: { openapiSpecs: [dupSpec("existing")], sparqlEndpoints: [], mcpServers: [] },
    });
    // Same API (title + base_url) but a different generated id — the bug that produced dupes.
    const bundle = {
      profile: profile({ enabledOpenapiSpecIds: ["imported"] }),
      openapiSpecs: [dupSpec("imported")], sparqlEndpoints: [], mcpServers: [],
    };
    const result = mergeImport(bundle as any, base, "new-p");
    expect(result.settings.toolRegistry.openapiSpecs.map(s => s.id)).toEqual(["existing"]); // no dup
    const imported = result.settings.profiles.at(-1)!;
    expect(imported.enabledOpenapiSpecIds).toContain("existing");     // remapped onto survivor
    expect(imported.enabledOpenapiSpecIds).not.toContain("imported");
  });
});

describe("dedupeRegistry", () => {
  const dupSpec = (id: string): StoredOpenAPISpec => ({
    id, title: "Members API", base_url: "https://members-api.parliament.uk", spec_json: "{}",
    auth: { type: "none" },
  });

  it("collapses existing content-duplicate specs and remaps every profile", () => {
    const s = settings({
      toolRegistry: { openapiSpecs: [dupSpec("a"), dupSpec("b")], sparqlEndpoints: [], mcpServers: [] },
      profiles: [profile({ enabledOpenapiSpecIds: ["b"] })],
    });
    const out = dedupeRegistry(s);
    expect(out.toolRegistry.openapiSpecs.map(x => x.id)).toEqual(["a"]);   // b collapsed into a
    expect(out.profiles[0].enabledOpenapiSpecIds).toEqual(["a"]);          // b -> a remap
  });

  it("returns the same object when there are no duplicates", () => {
    const s = settings();
    expect(dedupeRegistry(s)).toBe(s);
  });
});
