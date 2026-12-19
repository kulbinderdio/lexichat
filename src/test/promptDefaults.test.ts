import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { DEFAULT_SYSTEM_PROMPT } from "../AdminPanel";

// Harness item 19: prompts are built in Rust. A new profile starts from an editable copy of the
// default, so that one text exists twice.
describe("the default prompt", () => {
  it("is the same for a new profile as for a chat with no profile", () => {
    const rust = readFileSync(resolve(__dirname, "../../src-tauri/src/prompt.rs"), "utf8");
    const literal = rust.match(/pub const DEFAULT_BASE: &str = "((?:[^"\\]|\\[\s\S])*)";/)![1];
    const text = literal.replace(/\\\n\s*/g, "").replace(/\\n/g, "\n").replace(/\\"/g, '"');
    expect(DEFAULT_SYSTEM_PROMPT).toBe(text);
  });
});
