import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { ToolResultRow } from "../App";
import { describeToolFailure } from "../toolOutcome";

// Harness item 13: a failed tool call is shown as a failure, not as a result.
describe("Failed tool calls", () => {
  it("shows a failed call as a failure with its kind", () => {
    render(<ToolResultRow name="disk_fail" onSend={() => {}} onAttach={() => {}}
      result="Error: the MCP server 'Disk' reported that the tool failed:\ndisk full"
      failed errorKind="tool_error" />);
    const row = screen.getByTestId("tool-failed");
    expect(row).toHaveTextContent("Failed");
    expect(row).toHaveTextContent("disk full");
    expect(screen.queryByText("✓")).not.toBeInTheDocument();
  });

  it("shows a failed call with a JSON body as a failure, not as data", () => {
    render(<ToolResultRow name="shop_get_stock" onSend={() => {}} onAttach={() => {}}
      result={'HTTP 503\n{"error": "busy"}'} failed errorKind="http_error" />);
    expect(screen.getByTestId("tool-failed")).toHaveTextContent("server error");
  });

  it("still shows a successful call as a result", () => {
    render(<ToolResultRow name="write_file" onSend={() => {}} onAttach={() => {}}
      result="Written 4 bytes to '/docs/a.txt'" />);
    expect(screen.queryByTestId("tool-failed")).not.toBeInTheDocument();
    expect(screen.getByText("✓")).toBeInTheDocument();
  });

  it("names every kind of failure in plain words", () => {
    for (const k of ["tool_error", "refused", "unanswered", "cancelled", "network", "http_error", "blocked",
                     "needs_javascript", "unknown_tool", "bad_arguments", "not_connected"]) {
      expect(describeToolFailure(k)).not.toMatch(/_/);
    }
    expect(describeToolFailure(undefined)).toBe("Failed");
     expect(describeToolFailure("unanswered")).toBe("Not run — no answer");
    expect(describeToolFailure("blocked")).toBe("Failed — blocked by the site");
    expect(describeToolFailure("not_connected")).toBe("Not run — server not connected");
  });
});
