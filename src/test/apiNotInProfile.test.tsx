import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { OpenAPITab, type StoredOpenAPISpec } from "../AdminPanel";

// The OpenAPI tab shows every saved API's endpoints, whichever profile is active. It used to show
// only the APIs the active profile had loaded, and "loading…" for ever for the rest.
const spec = (id: string, title: string): StoredOpenAPISpec => ({ id, title, base_url: `https://${id}.example`, spec_json: "{}" });
const MEMBERS = spec("members", "Members API");
const BILLS = spec("bills", "Bills API");
const BROKEN = spec("broken", "Broken API");
const info = (s: StoredOpenAPISpec, names: string[]) => ({ id: s.id, title: s.title, base_url: s.base_url, tool_count: names.length,
  tools: names.map(name => ({ name, description: "", method: "GET", path: `/${name}` })) });

describe("the OpenAPI tab", () => {
  beforeEach(() => {
    vi.mocked(invoke).mockReset();
    // Reads the saved specs themselves; a spec that can't be read is left out.
    vi.mocked(invoke).mockImplementation(async (cmd, a) =>
      cmd === "get_spec_tools" ? (a as { specs: StoredOpenAPISpec[] }).specs.flatMap(s =>
        s.id === "members" ? [info(s, ["members_search", "members_get", "members_photo"])]
        : s.id === "bills" ? [info(s, ["bills_search", "bills_get"])] : [])
      : cmd === "list_openapi_specs" ? [] : undefined);
  });

  it("shows the endpoints of an API the profile doesn't use, and says it isn't in the profile", async () => {
    render(<OpenAPITab stored={[MEMBERS, BILLS]} onChange={vi.fn()} inProfile={["members"]} />);
    expect(await screen.findByText(/3 tools/)).toBeTruthy();
    expect(screen.getByText(/2 tools · not in this profile/)).toBeTruthy();
    expect(screen.queryByText(/loading…/)).toBeNull();
    fireEvent.click(screen.getAllByRole("button", { name: "▶" })[1]);
    expect(screen.getByText("bills_search")).toBeTruthy();
  });

  it("shows them with no profile active too", async () => {
    render(<OpenAPITab stored={[BILLS]} onChange={vi.fn()} inProfile={null} />);
    expect(await screen.findByText(/2 tools · no profile active/)).toBeTruthy();
  });

  it("says when a spec can't be read, instead of loading for ever", async () => {
    render(<OpenAPITab stored={[MEMBERS, BROKEN]} onChange={vi.fn()} inProfile={["members", "broken"]} />);
    await screen.findByText(/3 tools/);
    expect(screen.getByText(/couldn't read this spec/)).toBeTruthy();
    expect(screen.queryByText(/loading…/)).toBeNull();
  });
});

describe("editing an API", () => {
  it("keeps its id, so profiles that use it still have it", async () => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async (cmd, a) =>
      cmd === "register_openapi_spec" ? info({ ...MEMBERS, id: (a as { args: { id?: string } }).args.id ?? "new-id" }, ["members_get"])
      : cmd === "get_spec_tools" ? [info(MEMBERS, ["members_get"])] : undefined);
    const onChange = vi.fn();
    render(<OpenAPITab stored={[MEMBERS]} onChange={onChange} inProfile={["members"]} />);
    await screen.findByText(/1 tools/);
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.click(screen.getByRole("button", { name: "Save Changes" }));
    await vi.waitFor(() => expect(onChange).toHaveBeenCalled());
    expect(onChange.mock.calls[0][0].map((s: StoredOpenAPISpec) => s.id)).toEqual(["members"]);
    expect(vi.mocked(invoke)).toHaveBeenCalledWith("register_openapi_spec", { args: expect.objectContaining({ id: "members" }) });
  });
});
