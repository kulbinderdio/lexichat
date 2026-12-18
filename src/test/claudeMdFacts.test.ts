import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

/**
 * Harness item 1: CLAUDE.md is what an agent reads first, and it had drifted from the code —
 * "10 steps", "MCP 2024-11-05" and a 12-tool list, against 12, 2025-06-18 and 16 in the code.
 * Each fact below is read from the code, so the doc cannot drift silently again.
 */
const root = resolve(__dirname, "..", "..");
const read = (f: string) => readFileSync(resolve(root, f), "utf8");
const claude = read("CLAUDE.md");

/** Names in `tools::all_builtin_schemas()` — the built-ins every profile can switch on. */
function builtinToolNames(): string[] {
  const src = read("src-tauri/src/tools.rs");
  const body = src.match(/pub fn all_builtin_schemas\(\)[^{]*\{([\s\S]*?)\n\}/);
  if (!body) throw new Error("all_builtin_schemas not found in tools.rs");
  // `schema(...)` and `schema_no_params(...)` (e.g. get_current_datetime) both build one tool.
  return [...body[1].matchAll(/schema(?:_no_params)?\("([a-z_]+)"/g)].map(m => m[1]);
}

describe("CLAUDE.md matches the code", () => {
  it("lists exactly the built-in tools", () => {
    const line = claude.split("\n").find(l => l.startsWith("Built-in tools:"));
    expect(line, 'CLAUDE.md needs a "Built-in tools:" line').toBeDefined();
    const documented = [...line!.matchAll(/`([a-z_]+)`/g)].map(m => m[1]).sort();
    const code = builtinToolNames();
    expect(code.length, "parser found no tools").toBeGreaterThan(0);
    expect(documented).toEqual([...code].sort());
  });

  it("states the default step limit", () => {
    const code = read("src-tauri/src/lib.rs").match(/fn default_max_steps\(\) -> usize \{ (\d+) \}/);
    expect(code, "default_max_steps not found in lib.rs").not.toBeNull();
    const stated = [...claude.matchAll(/(\d+) steps by default/g)].map(m => m[1]);
    expect(stated.length, 'CLAUDE.md should say "N steps by default"').toBeGreaterThan(0);
    for (const s of stated) expect(s).toBe(code![1]);
    expect(claude, "no stale MAX_STEPS=10").not.toMatch(/MAX_STEPS=10|up to 10 steps/);
  });

  it("states the MCP protocol version the client sends", () => {
    const sent = [...read("src-tauri/src/mcp.rs").matchAll(/"protocolVersion":\s*"(\d{4}-\d{2}-\d{2})"/g)]
      .map(m => m[1]);
    // The client's own handshake comes before the test fixtures in the file.
    const version = sent[0];
    expect(version).toBeDefined();
    const stated = [...claude.matchAll(/MCP `?(\d{4}-\d{2}-\d{2})`?/g)].map(m => m[1]);
    expect(stated.length, "CLAUDE.md should name the MCP protocol version").toBeGreaterThan(0);
    for (const s of stated) expect(s).toBe(version);
  });
});
