import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { MCPTab, AdminPanel, type StoredMCPServer, type AppSettings } from "../AdminPanel";

// With twenty-odd MCP servers the list was one long run with no way to file them. A server now
// takes an optional category, like an OpenAPI spec: the MCP tab and the profile dialog group the
// servers under it, Uncategorised last. The category is layout only: nothing sent to Rust changes.

const srv = (id: string, name: string, category?: string): StoredMCPServer =>
  ({ id, name, command: "docker", args: [], env: {}, ...(category ? { category } : {}) });

const servers = [
  srv("m1", "Shodan", "OSINT"),
  srv("m2", "Playwright"),
  srv("m3", "cadcraft", "ArtCraft"),
  srv("m4", "photocraft", "ArtCraft"),
];

// Headings are buttons whose text starts with the category name and ends with "(count)".
const heading = (cat: string) => screen.getByRole("button", { name: new RegExp(`^\\W*${cat}\\s*\\(\\d+\\)$`) });
const before = (a: Element, b: Element) => !!(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);

describe("MCP server categories", () => {
  beforeEach(() => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async (cmd: string, a?: any) =>
      cmd === "add_mcp_server"
        ? { id: a.args.id ?? "new", name: a.args.name, command: a.args.command, args: [], connected: true, error: null, tool_count: 0, tools: [] }
        : []);
  });

  it("groups the MCP tab by category, Uncategorised last, and a heading folds its group", () => {
    render(<MCPTab stored={servers} onChange={vi.fn()} />);
    const art = heading("ArtCraft"), osint = heading("OSINT"), none = heading("Uncategorised");
    expect(art.textContent).toContain("(2)");
    expect(before(art, osint) && before(osint, none)).toBe(true);
    expect(before(art, screen.getByText("cadcraft")) && before(screen.getByText("photocraft"), osint)).toBe(true);
    expect(before(none, screen.getByText("Playwright"))).toBe(true);

    fireEvent.click(art);
    expect(screen.queryByText("cadcraft")).toBeNull();
    expect(screen.getByText("Shodan")).toBeTruthy();
    fireEvent.click(art);
    expect(screen.getByText("cadcraft")).toBeTruthy();
  });

  it("shows no headings while no server has a category", () => {
    render(<MCPTab stored={[srv("a", "One"), srv("b", "Two")]} onChange={vi.fn()} />);
    expect(screen.queryByRole("button", { name: /Uncategorised/ })).toBeNull();
    expect(screen.getByText("One")).toBeTruthy();
  });

  it("saves the category typed in the add form, and suggests ones already used", async () => {
    const onChange = vi.fn();
    const { container } = render(<MCPTab stored={servers} onChange={onChange} />);
    fireEvent.click(screen.getByRole("button", { name: "+ Add MCP Server" }));
    const options = [...container.querySelectorAll("datalist option")].map(o => (o as HTMLOptionElement).value);
    expect(options).toEqual(["ArtCraft", "OSINT"]);

    fireEvent.change(screen.getByPlaceholderText("My MCP Server"), { target: { value: "filmcraft" } });
    fireEvent.change(screen.getByPlaceholderText(/npx -y @mcp\/server/), { target: { value: "docker" } });
    fireEvent.change(screen.getByLabelText("Category"), { target: { value: " ArtCraft " } });
    fireEvent.click(screen.getByRole("button", { name: "Add Server" }));

    await waitFor(() => expect(onChange).toHaveBeenCalled());
    const saved: StoredMCPServer[] = onChange.mock.calls[0][0];
    expect(saved.find(s => s.name === "filmcraft")?.category).toBe("ArtCraft");
    // Layout only: the category is never sent to the backend.
    const sent = vi.mocked(invoke).mock.calls.find(c => c[0] === "add_mcp_server")![1] as any;
    expect(sent.args).not.toHaveProperty("category");
  });

  it("edits a server's category, and a blank one files it under Uncategorised", async () => {
    const onChange = vi.fn();
    render(<MCPTab stored={servers} onChange={onChange} />);
    fireEvent.click(screen.getAllByRole("button", { name: "Edit" })[0]); // cadcraft, first in ArtCraft
    const box = screen.getByLabelText("Category") as HTMLInputElement;
    expect(box.value).toBe("ArtCraft");
    fireEvent.change(box, { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(onChange).toHaveBeenCalled());
    const saved: StoredMCPServer[] = onChange.mock.calls[0][0];
    expect(saved.find(s => s.id === "m3")?.category).toBeUndefined();
    expect(saved.find(s => s.id === "m3")?.name).toBe("cadcraft");
  });

  it("groups the MCP servers in the profile dialog too", async () => {
    const settings = {
      servers: [], models: [], enabledTools: {}, activeProfileId: "p1",
      profiles: [{ id: "p1", name: "Research", systemPrompt: "", model: "", enabledTools: {},
        enabledMcpServerIds: ["m3"], enabledOpenapiSpecIds: [], enabledSparqlEndpointIds: [], maxTools: 20 }],
      toolRegistry: { openapiSpecs: [], sparqlEndpoints: [], mcpServers: servers },
    } as unknown as AppSettings;
    render(<AdminPanel settings={settings} onSave={vi.fn()} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /Profiles/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));

    const art = heading("ArtCraft");
    const cad = screen.getByRole("checkbox", { name: /cadcraft/ }) as HTMLInputElement;
    expect(cad.checked).toBe(true);
    expect(before(art, cad) && before(cad, heading("OSINT"))).toBe(true);
    expect(before(heading("Uncategorised"), screen.getByRole("checkbox", { name: /Playwright/ }))).toBe(true);

    fireEvent.click(art);
    expect(screen.queryByRole("checkbox", { name: /cadcraft/ })).toBeNull();
  });
});
