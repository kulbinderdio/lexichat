import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { JobMemory } from "../JobsPanel";
import type { ScheduledJob } from "../jobTypes";

// Harness item 25.
describe("a job's memory", () => {
  const job = { id: "j1" } as ScheduledJob;
  beforeEach(() => vi.mocked(invoke).mockReset());

  it("is off until switched on", () => {
    vi.mocked(invoke).mockResolvedValue(null);
    const set = vi.fn();
    render(<JobMemory job={job} set={set} />);
    const box = screen.getByRole("checkbox", { name: /Remember between runs/ });
    expect(box).not.toBeChecked();
    fireEvent.click(box);
    expect(set).toHaveBeenCalledWith({ remember: true });
    expect(screen.queryByRole("button", { name: "Clear memory" })).toBeNull();
  });

  it("shows the saved notes and clears them", async () => {
    vi.mocked(invoke).mockResolvedValue({ saved_at: new Date().toISOString(), text: "reported: A-1" });
    render(<JobMemory job={{ ...job, remember: true }} set={vi.fn()} />);
    await screen.findByText("reported: A-1");
    fireEvent.click(screen.getByRole("button", { name: "Clear memory" }));
    await waitFor(() => expect(screen.queryByText("reported: A-1")).toBeNull());
    expect(invoke).toHaveBeenLastCalledWith("clear_job_memory", { args: { job_id: "j1" } });
  });
});
