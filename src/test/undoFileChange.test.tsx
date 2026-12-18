import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { invoke } from "@tauri-apps/api/core";
import { ToolResultRow } from "../App";

// Harness item 6: a file change the backend kept a copy of shows an Undo button next to its result.
describe("Undo for file changes", () => {
  beforeEach(() => { vi.mocked(invoke).mockReset(); });

  it("offers Undo for a kept change and restores it by id", async () => {
    vi.mocked(invoke).mockResolvedValue("Restored the previous version of '/docs/a.txt'.");
    render(<ToolResultRow name="write_file" onSend={() => {}} onAttach={() => {}}
      result="Written 4 bytes to '/docs/a.txt' The previous version was kept and can be restored. [undo id: 18a2f-3]" />);

    expect(screen.queryByText(/undo id/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Undo/ }));
    expect(invoke).toHaveBeenCalledWith("undo_file_change", { args: { id: "18a2f-3" } });
    await waitFor(() => expect(screen.getByText(/Restored the previous version/)).toBeInTheDocument());
  });

  it("offers nothing for a change with no copy (a new file)", () => {
    render(<ToolResultRow name="write_file" onSend={() => {}} onAttach={() => {}}
      result="Written 2 bytes to '/docs/new.txt'" />);
    expect(screen.queryByRole("button", { name: /Undo/ })).not.toBeInTheDocument();
  });
});
