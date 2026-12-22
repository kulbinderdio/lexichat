import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { RunRow } from "../JobsPanel";
import type { JobRun } from "../jobTypes";

// Harness item 9: each way a job run can end looks different in the panel; only a finished run is green.
const base: JobRun = {
  id: "r", job_id: "j", job_name: "Digest", started_at: "2026-12-18T07:00:00Z",
  finished_at: "2026-12-18T07:01:00Z", duration_ms: 60000, status: "Success",
  output: "Done.", error: null, trace: [], profile_name: null,
};

describe("Job run outcomes", () => {
  it("shows a stopped job differently from a finished one", () => {
    const { unmount } = render(<RunRow run={{ ...base, outcome: { kind: "completed" } }} />);
    const done = screen.getByTestId("run-outcome");
    expect(done).toHaveTextContent("Finished");
    const doneTone = done.dataset.tone;
    unmount();

    render(<RunRow run={{ ...base, status: "Error", error: "Stopped before finishing.", outcome: { kind: "cancelled" } }} />);
    const stopped = screen.getByTestId("run-outcome");
    expect(stopped).toHaveTextContent("Stopped");
    expect(stopped.dataset.tone).not.toBe(doneTone);
  });

  it("names each other outcome", () => {
    const cases: [JobRun["outcome"], RegExp][] = [
      [{ kind: "out_of_budget", limit: "steps" }, /Out of budget/],
      [{ kind: "blocked", reason: "Refused: no permission" }, /Blocked/],
      [{ kind: "failed", error: "HTTP 500" }, /Failed/],
    ];
    for (const [outcome, label] of cases) {
      const { unmount } = render(<RunRow run={{ ...base, status: "Error", outcome }} />);
      expect(screen.getByTestId("run-outcome")).toHaveTextContent(label);
      unmount();
    }
  });

  it("falls back to the status for runs saved by older versions", () => {
    render(<RunRow run={{ ...base, status: "Error", error: "HTTP 500" }} />);
    expect(screen.getByTestId("run-outcome")).toHaveTextContent("Failed");
  });
});

describe("deleting one run", () => {
  it("removes just that run from the history", async () => {
    const { fireEvent } = await import("@testing-library/react");
    const onDelete = vi.fn();
    render(<RunRow run={{ ...base, id: "run-7" }} onDelete={onDelete} />);
    fireEvent.click(screen.getByTestId("run-outcome"));
    fireEvent.click(screen.getByRole("button", { name: "Delete this run" }));
    expect(onDelete).toHaveBeenCalledWith("run-7");
  });
});
