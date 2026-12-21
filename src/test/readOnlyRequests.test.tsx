import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { OpenAPITab, type StoredOpenAPISpec } from "../AdminPanel";

const tool = (name: string, method: string, path: string) => ({ name, description: "", method, path });
const TOOLS = [tool("ted_search", "POST", "/search"), tool("ted_order", "POST", "/order"),
  tool("ted_get", "GET", "/notice"), tool("ted_delete", "DELETE", "/notice")];
const SPEC: StoredOpenAPISpec = { id: "ted", title: "TED", base_url: "https://x", spec_json: "{}" };

describe("marking a request as read-only", () => {
  beforeEach(() => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async (cmd) =>
      cmd === "list_openapi_specs" || cmd === "get_spec_tools" ? [{ id: "ted", title: "TED", base_url: "https://x", tool_count: 4, tools: TOOLS }]
      : cmd === "register_openapi_spec" ? { id: "ted2", title: "TED", base_url: "https://x", tool_count: 4, tools: TOOLS } : undefined);
  });

  it("is offered for POST only, and saves the path", async () => {
    const onChange = vi.fn();
    render(<OpenAPITab stored={[SPEC]} onChange={onChange} />);
    await screen.findByText(/4 tools/);
    fireEvent.click(screen.getByRole("button", { name: "▶" }));
    expect(screen.getAllByRole("checkbox", { name: "Only reads data" })).toHaveLength(2);
    const row = screen.getByText("ted_search").closest<HTMLElement>(".admin-row")!;
    fireEvent.click(within(row).getByRole("checkbox"));
    expect(onChange).toHaveBeenCalledWith([{ ...SPEC, read_only_paths: ["/search"] }]);
  });

  it("survives editing the service, and can be taken back", async () => {
    const onChange = vi.fn();
    render(<OpenAPITab stored={[{ ...SPEC, read_only_paths: ["/search"] }]} onChange={onChange} />);
    await screen.findByText(/4 tools/);
    fireEvent.click(screen.getByRole("button", { name: "▶" }));
    const row = screen.getByText("ted_search").closest<HTMLElement>(".admin-row")!;
    fireEvent.click(within(row).getByRole("checkbox"));
    expect(onChange).toHaveBeenLastCalledWith([{ ...SPEC, read_only_paths: [] }]);

    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.click(screen.getByRole("button", { name: "Save Changes" }));
    await vi.waitFor(() => expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({ id: "ted2", read_only_paths: ["/search"] })]));
    expect(invoke).toHaveBeenCalledWith("register_openapi_spec", { args: expect.objectContaining({ read_only_paths: ["/search"] }) });
  });
});
