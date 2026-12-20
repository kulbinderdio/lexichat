import { describe, it, expect } from "vitest";
import { withSummaryMarker, sanitizeLoadedMessages } from "../App";

// Harness item 26.
describe("the marker where older messages were summarised", () => {
  const chat = [
    { id: "1", role: "user" as const, text: "hi" },
    { id: "2", role: "assistant" as const, text: "", streaming: true },
  ];

  it("goes above the reply being written, once per summary", () => {
    const marked = withSummaryMarker(chat, { upto: 12, text: "Decisions: blue", failed: false });
    expect(marked.map(m => m.role)).toEqual(["user", "notice", "assistant"]);
    expect(marked[1].summary?.text).toBe("Decisions: blue");
    expect(withSummaryMarker(marked, { upto: 12, text: "Decisions: blue", failed: false })).toBe(marked);
    expect(withSummaryMarker(marked, { upto: 30, text: "Later", failed: false })).toHaveLength(4);
  });

  it("stays when a saved chat is opened again", () => {
    const marked = withSummaryMarker(chat, { upto: 12, text: "s", failed: false });
    expect(sanitizeLoadedMessages(marked).map(m => m.role)).toEqual(["user", "notice"]);
  });

  it("says so when the summary failed", () => {
    expect(withSummaryMarker(chat, { upto: 12, failed: true })[1].text).toMatch(/couldn't be summarised/);
  });
});
