import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { OpenAPITab, SparqlTab, MCPTab } from "../AdminPanel";

// The add form opened below the whole list, out of sight once a few items were saved.
// It opens above the list now, and an MCP server's edit form opens under that server.
const before = (a: Element, b: Element) => !!(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
const three = <T,>(make: (n: number) => T) => [1, 2, 3].map(make);

describe("the add form", () => {
  beforeEach(() => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async () => []);
  });

  it("opens above the saved OpenAPI specs", async () => {
    render(<OpenAPITab stored={three(n => ({ id: `s${n}`, title: `Spec ${n}`, base_url: "https://x", spec_json: "{}" }))} onChange={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "+ Add spec" }));
    expect(before(screen.getByText("OpenAPI JSON Spec"), screen.getByText("Spec 1"))).toBe(true);
  });

  it("opens above the saved SPARQL endpoints", async () => {
    render(<SparqlTab stored={three(n => ({ id: `e${n}`, title: `Endpoint ${n}`, endpoint_url: "https://x/sparql" }))} onChange={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "+ Add SPARQL Endpoint" }));
    expect(before(screen.getByRole("button", { name: "Add Endpoint" }), screen.getByText("Endpoint 1"))).toBe(true);
  });

  it("opens above the saved MCP servers, and edits a server under its own row", async () => {
    render(<MCPTab stored={three(n => ({ id: `m${n}`, name: `Server ${n}`, command: `cmd${n}`, args: [], env: {}, enabled: true }))} onChange={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "+ Add MCP Server" }));
    expect(before(screen.getByRole("button", { name: "Add Server" }), screen.getByText("Server 1"))).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.click(screen.getAllByRole("button", { name: "Edit" })[1]);
    const save = screen.getByRole("button", { name: "Save changes" });
    expect(before(screen.getByText("Server 2"), save)).toBe(true);
    expect(before(save, screen.getByText("Server 3"))).toBe(true);
  });
});
