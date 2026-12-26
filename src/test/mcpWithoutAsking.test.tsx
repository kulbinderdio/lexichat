import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { AdminPanel, type AppSettings } from "../AdminPanel";

// A profile can run its MCP tools without an approval prompt: off unless ticked, with a warning
// while it is on, and saved with the profile (the chat sends it as mcp_without_asking).
describe("Run MCP tools without asking", () => {
  beforeEach(() => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async () => []);
  });

  it("is off by default, warns while on, and saves with the profile", async () => {
    const settings = {
      servers: [], models: [], enabledTools: {}, activeProfileId: "p1",
      profiles: [{ id: "p1", name: "ArtCraft Creator", systemPrompt: "", model: "", enabledTools: {},
        enabledMcpServerIds: [], enabledOpenapiSpecIds: [], enabledSparqlEndpointIds: [], maxTools: 20 }],
      toolRegistry: { openapiSpecs: [], sparqlEndpoints: [], mcpServers: [] },
    } as unknown as AppSettings;
    const onSave = vi.fn();
    render(<AdminPanel settings={settings} onSave={onSave} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /Profiles/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));

    const box = screen.getByRole("checkbox", { name: /Run MCP tools without asking/ }) as HTMLInputElement;
    expect(box.checked).toBe(false);
    expect(screen.queryByRole("alert")).toBeNull();
    fireEvent.click(box);
    expect(screen.getByRole("alert").textContent).toMatch(/without asking you/);

    fireEvent.click(screen.getByRole("button", { name: "Save Profile" }));
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSave).toHaveBeenCalled();
    const saved: AppSettings = onSave.mock.calls.at(-1)![0];
    expect(saved.profiles[0].mcpWithoutAsking).toBe(true);
  });
});
