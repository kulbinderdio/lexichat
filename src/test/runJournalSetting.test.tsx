import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { RunJournalSetting } from "../AdminPanel";

// Harness item 20: the switch and the journals live in Rust; this only shows and changes them.
describe("the run journal setting", () => {
  const inv = vi.mocked(invoke);
  let now = { enabled: true, runs: 2, bytes: 1_500_000, keep_days: 14 };
  beforeEach(() => {
    now = { enabled: true, runs: 2, bytes: 1_500_000, keep_days: 14 };
    inv.mockReset();
    inv.mockImplementation(async (cmd, args) => {
      if (cmd === "set_journal_enabled") now = { ...now, enabled: (args as { args: { enabled: boolean } }).args.enabled };
      if (cmd === "delete_journals") now = { ...now, runs: 0, bytes: 0 };
      return now;
    });
  });

  it("shows what is kept and can be turned off", async () => {
    render(<RunJournalSetting />);
    const box = await screen.findByRole("checkbox", { name: /Keep a journal/ });
    await waitFor(() => expect(box).toBeChecked());
    expect(screen.getByText(/2 runs, 1\.5 MB/)).toBeInTheDocument();
    fireEvent.click(box);
    await waitFor(() => expect(box).not.toBeChecked());
    expect(inv).toHaveBeenCalledWith("set_journal_enabled", { args: { enabled: false } });
  });

  it("deletes them only once confirmed", async () => {
    const ask = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<RunJournalSetting />);
    const button = await screen.findByRole("button", { name: "Delete all" });
    fireEvent.click(button);
    expect(inv).not.toHaveBeenCalledWith("delete_journals", undefined);
    ask.mockReturnValue(true);
    fireEvent.click(button);
    await waitFor(() => expect(screen.queryByRole("button", { name: "Delete all" })).toBeNull());
    ask.mockRestore();
  });

  it("says so when the switch could not be changed", async () => {
    render(<RunJournalSetting />);
    const box = await screen.findByRole("checkbox");
    await waitFor(() => expect(box).toBeEnabled());
    inv.mockRejectedValueOnce("disk full");
    fireEvent.click(box);
    expect(await screen.findByRole("alert")).toHaveTextContent("disk full");
    expect(box).toBeChecked();
  });
});
