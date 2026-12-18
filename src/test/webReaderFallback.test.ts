import { describe, it, expect } from "vitest";
import { resolveProfileContext } from "../JobsPanel";
import type { Profile } from "../AdminPanel";

// Harness item 15: jobs carry the "Fetch blocked pages through Jina Reader" setting, off by default.
describe("Jina Reader fallback for jobs", () => {
  const profile = { id: "p", name: "General" } as Profile;

  it("is off in a job snapshot unless turned on", () => {
    expect(resolveProfileContext(profile, [], [], []).web_reader_fallback).toBe(false);
    expect(resolveProfileContext(profile, [], [], [], [], [], [], false, true).web_reader_fallback).toBe(true);
  });
});
