import { describe, it, expect } from "vitest";
import { jobContextSize, JOB_DEFAULT_NUM_CTX } from "../jobTypes";
import { resolveProfileContext } from "../JobsPanel";
import type { Profile } from "../AdminPanel";

// Harness item 10: a job's context size is its own, else its profile's, else 32768.
describe("job context size", () => {
  const ctx = (num_ctx: number | null) => ({
    ollama_host: "", allowed_dirs: [], full_disk_access: false, openapi_specs: [], mcp_servers: [],
    disabled_mcp_tools: [], snapshot_at: "", num_ctx,
  });

  it("prefers the job's own size, then the profile's, then 32768", () => {
    expect(jobContextSize({ num_ctx: 16384, profile_context: ctx(131072) })).toBe(16384);
    expect(jobContextSize({ num_ctx: null, profile_context: ctx(131072) })).toBe(131072);
    expect(jobContextSize({ num_ctx: undefined, profile_context: null })).toBe(JOB_DEFAULT_NUM_CTX);
    expect(JOB_DEFAULT_NUM_CTX).toBe(32768);
  });

  it("snapshots the profile's size when the job is saved", () => {
    const base = { id: "p", name: "P", enabledTools: {}, model: "m" } as unknown as Profile;
    expect(resolveProfileContext(base, [], [], []).num_ctx).toBe(32768);
    const extended = { ...base, chatParams: { style: "balanced", responseLength: "auto", contextSize: "long" } } as Profile;
    expect(resolveProfileContext(extended, [], [], []).num_ctx).toBe(131072);
  });
});
