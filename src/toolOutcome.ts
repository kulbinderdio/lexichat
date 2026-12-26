/** Harness item 13: how a failed tool call is named in the chat, the debug panel and the job trace.
 *  The kinds come from `ollama::classify_tool_result` in the backend. */
const LABELS: Record<string, string> = {
  tool_error: "Failed",
  refused: "Refused",
  unanswered: "Not run — no answer",
  cancelled: "Cancelled",
  network: "Failed — no reply",
  http_error: "Failed — server error",
  blocked: "Failed — blocked by the site",
  needs_javascript: "Failed — page needs JavaScript",
  unknown_tool: "Failed — unknown tool",
  bad_arguments: "Not run — unreadable arguments",
  not_connected: "Not run — server not connected",
};

export function describeToolFailure(kind: string | null | undefined): string {
  return (kind && LABELS[kind]) || "Failed";
}
