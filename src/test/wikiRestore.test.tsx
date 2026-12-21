import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { WikiGraphPanel } from "../WikiGraphPanel";

// Harness item 28: a deleted wiki page is moved aside, not removed, and the Memory Map lists it
// with a Restore button.
describe("recently deleted wiki pages", () => {
  let deleted = [{ id: "20261221-101500-000000001", path: "people/alice.md", deleted_at: "2026-12-21T10:15:00+00:00" }];
  beforeEach(() => {
    deleted = [{ id: "20261221-101500-000000001", path: "people/alice.md", deleted_at: "2026-12-21T10:15:00+00:00" }];
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async (cmd, a) => {
      if (cmd === "get_wiki_graph") return { nodes: [], links: [], related: [], unindexed: false };
      if (cmd === "list_deleted_wiki_pages") return deleted;
      if (cmd === "restore_wiki_page") {
        const id = (a as { args: { id: string } }).args.id;
        deleted = deleted.filter(d => d.id !== id);
        return "Restored 'people/alice.md'.";
      }
      return undefined;
    });
  });

  it("lists a deleted page and restores it", async () => {
    render(<WikiGraphPanel onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Recently deleted (1)" }));
    expect(screen.getByText("people/alice.md")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Restore people/alice.md" }));
    await waitFor(() => expect(invoke).toHaveBeenCalledWith("restore_wiki_page", { args: { id: "20261221-101500-000000001" } }));
    await waitFor(() => expect(screen.queryByText("people/alice.md")).toBeNull());
    expect(screen.queryByRole("button", { name: /Recently deleted/ })).toBeNull();
  });
});
