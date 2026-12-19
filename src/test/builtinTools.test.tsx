import { describe, it, expect, vi, beforeEach } from "vitest";
import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { render, screen } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import type { AppSettings } from "../AdminPanel";
import type { BuiltinTool } from "../builtinTools";

// Harness item 18: the built-in tools come from the backend's registry. The app used to keep its
// own lists, and they drifted: three tools were sent that no checkbox could turn off.
const tool = (name: string, over: Partial<BuiltinTool> = {}): BuiltinTool => ({
  name, label: `Label of ${name}`, icon: "🔧", group: "builtin", risk: "read",
  without_profile: false, opt_in: false, in_jobs: true,
  schema: { type: "function", function: { name, description: "", parameters: {} } }, ...over,
});
const TOOLS = [
  tool("reader", { without_profile: true }),
  tool("deleter", { risk: "approve" }),
  tool("coder", { opt_in: true }),
  tool("page", { without_profile: true, in_jobs: false }),
  tool("wiki_find", { group: "wiki" }),
];

// A fresh module each time: it keeps the list once loaded.
async function fresh() {
  vi.resetModules();
  return import("../builtinTools");
}

beforeEach(() => { vi.mocked(invoke).mockReset(); });

describe("built-in tools", () => {
  it("the Settings checkboxes are the registry's tools, without the wiki set", async () => {
    vi.resetModules();
    const core = await import("@tauri-apps/api/core");
    vi.mocked(core.invoke).mockImplementation(async cmd => cmd === "list_builtin_tools" ? TOOLS : null);
    const { ToolsTab } = await import("../AdminPanel");
    const settings = { enabledTools: { reader: false } } as unknown as AppSettings;
    render(<ToolsTab settings={settings} onChange={() => {}} />);
    expect(await screen.findByRole("checkbox", { name: /Label of deleter/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Label of reader/ })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Label of coder/ }), "opt-in").not.toBeChecked();
    expect(screen.queryByText("Label of wiki_find")).toBeNull();
  });

  it("no source file keeps its own list of tool schemas", () => {
    const src = resolve(__dirname, "..");
    const copies = readdirSync(src).filter(f => /\.tsx?$/.test(f))
      .filter(f => /function: \{ name: "|name: "read_file"/.test(readFileSync(resolve(src, f), "utf8")));
    expect(copies).toEqual([]);
  });

  it("sends a chat what its switches allow", async () => {
    const { chatTools } = await fresh();
    const names = (...a: [Record<string, boolean>, Record<string, boolean> | null, boolean]) =>
      chatTools(TOOLS, ...a).map(t => t.function.name);
    // No profile: the read-only defaults, plus an opt-in tool whose global switch is on.
    expect(names({}, null, false)).toEqual(["reader", "page"]);
    expect(names({ coder: true, reader: false }, null, false)).toEqual(["coder", "page"]);
    // A profile: everything it has not turned off; the global switches gate only opt-in tools.
    expect(names({ reader: false }, {}, false)).toEqual(["reader", "deleter", "page"]);
    expect(names({ coder: true }, { deleter: false }, true)).toEqual(["reader", "coder", "page", "wiki_find"]);
    expect(names({ coder: true }, { coder: false }, false)).toEqual(["reader", "deleter", "page"]);
  });

  it("offers a job's steps only tools a job can run", async () => {
    const { jobStepTools } = await fresh();
    expect(jobStepTools(TOOLS).map(t => t.name)).toEqual(["reader", "deleter"]);
  });

  it("asks once, and asks again after a failure", async () => {
    vi.resetModules();
    const core = await import("@tauri-apps/api/core");
    const inv = vi.mocked(core.invoke);
    inv.mockReset();
    inv.mockRejectedValueOnce(new Error("not ready")).mockResolvedValue(TOOLS);
    const { loadBuiltinTools } = await import("../builtinTools");
    await expect(loadBuiltinTools()).rejects.toThrow("not ready");
    expect(await loadBuiltinTools()).toHaveLength(5);
    await loadBuiltinTools();
    expect(inv).toHaveBeenCalledTimes(2);
  });
});
