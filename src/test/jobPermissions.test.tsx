import { describe, it, expect, vi } from "vitest";
import { useState } from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { open } from "@tauri-apps/plugin-dialog";
import { JobPermissions } from "../JobsPanel";
import type { ScheduledJob } from "../jobTypes";

vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: vi.fn() }));

const SEND = { name: "telegram_sendmessage", service: "Telegram", asks: "POST /sendMessage" };

function Editing({ start, spy, usesPython = false }: { start: Partial<ScheduledJob>; spy: (p: Partial<ScheduledJob>) => void; usesPython?: boolean }) {
  const [job, setJob] = useState(start as ScheduledJob);
  return <JobPermissions job={job} set={p => { setJob(j => ({ ...j, ...p })); spy(p); }} usesPython={usesPython} options={[SEND]} />;
}

describe("a job's permissions", () => {
  it("allows one request, and takes it back", () => {
    const spy = vi.fn();
    render(<Editing start={{}} spy={spy} />);
    const box = screen.getByRole("checkbox", { name: /telegram_sendmessage/ });
    expect(box).not.toBeChecked();
    fireEvent.click(box);
    expect(spy).toHaveBeenLastCalledWith({ allowed_actions: [{ kind: "tool", tool: "telegram_sendmessage" }] });
    fireEvent.click(box);
    expect(spy).toHaveBeenLastCalledWith({ allowed_actions: [] });
  });

  it("allows overwriting one file, chosen from disk", async () => {
    const spy = vi.fn();
    vi.mocked(open).mockResolvedValue("/d/history.txt");
    render(<Editing start={{}} spy={spy} />);
    fireEvent.click(screen.getByRole("button", { name: /File it may overwrite/ }));
    await waitFor(() => expect(spy).toHaveBeenLastCalledWith({ allowed_actions: [{ kind: "overwrite", path: "/d/history.txt" }] }));
    fireEvent.click(screen.getByRole("button", { name: "Remove /d/history.txt" }));
    expect(spy).toHaveBeenLastCalledWith({ allowed_actions: [] });
  });

  it("hides the list when all changes are allowed, and still lists a tool the job lost", () => {
    const start: Partial<ScheduledJob> = { allowed_actions: [{ kind: "tool", tool: "old_send" }] };
    render(<Editing start={start} spy={vi.fn()} />);
    expect(screen.getByRole("checkbox", { name: /old_send/ })).toBeChecked();
    fireEvent.click(screen.getByRole("checkbox", { name: /Allow changes without asking/ }));
    expect(screen.queryByRole("checkbox", { name: /old_send/ })).toBeNull();
  });

  it("offers the code switch only to a job that uses Python", () => {
    const { unmount } = render(<Editing start={{}} spy={vi.fn()} />);
    expect(screen.queryByRole("checkbox", { name: /run code/ })).toBeNull();
    unmount();
    render(<Editing start={{}} spy={vi.fn()} usesPython />);
    expect(screen.getByRole("checkbox", { name: /run code/ })).toBeInTheDocument();
  });
});
