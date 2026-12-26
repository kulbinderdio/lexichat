#!/usr/bin/env node
// Minimal MCP server stub for integration tests. Speaks JSON-RPC (newline-delimited)
// over stdin/stdout: initialize → tools/list → tools/call → resources/read.
// Includes an MCP-App tool (show_ui) that declares a ui:// resource.

let buf = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buf += chunk;
  let idx;
  while ((idx = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, idx).trim();
    buf = buf.slice(idx + 1);
    if (line) { try { handle(JSON.parse(line)); } catch { /* ignore */ } }
  }
});

function send(obj) { process.stdout.write(JSON.stringify(obj) + "\n"); }

function handle(msg) {
  const { id, method, params } = msg;
  if (id === undefined || id === null) return; // notification (e.g. notifications/initialized)

  if (method === "initialize") {
    return send({ jsonrpc: "2.0", id, result: {
      protocolVersion: "2025-06-18",
      capabilities: { resources: {} },
      serverInfo: { name: "stub", version: "0" },
    }});
  }
  if (method === "tools/list") {
    return send({ jsonrpc: "2.0", id, result: { tools: [
      { name: "echo", description: "Echo text", inputSchema: { type: "object", properties: { text: { type: "string" } } } },
      { name: "report_env", description: "Report selected env vars the process was spawned with",
        inputSchema: { type: "object", properties: { keys: { type: "array", items: { type: "string" } } } } },
      { name: "fail", description: "Always fails (for error tests)", inputSchema: { type: "object" } },
      { name: "hang", description: "Never replies (for timeout tests)", inputSchema: { type: "object" } },
      { name: "show_ui", description: "Show a UI", inputSchema: { type: "object" }, _meta: { ui: { resourceUri: "ui://stub/app" } } },
      { name: "whoami", description: "This process's id (tells a restarted server from the same one)", inputSchema: { type: "object" } },
      { name: "quit", description: "Exits the process (a server that died)", inputSchema: { type: "object" } },
      // Like FilmCraft's command_list: the schema doesn't forbid other arguments, but the server
      // refuses them with JSON-RPC -32602.
      { name: "strict_list", description: "Lists things; refuses unknown arguments",
        inputSchema: { type: "object", properties: { filter: { type: ["string", "null"] }, enabled_only: { type: ["boolean", "null"] } } } },
    ] }});
  }
  if (method === "tools/call") {
    const name = params && params.name;
    // Reports the environment the process was actually spawned with, so a test can prove the
    // configured env vars reach the child rather than assuming they do.
    if (name === "report_env") {
      const keys = (params.arguments && params.arguments.keys) || [];
      const seen = {};
      for (const k of keys) if (process.env[k] !== undefined) seen[k] = process.env[k];
      return send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: JSON.stringify(seen) }] } });
    }
    if (name === "hang") return; // never answers: a stuck tool
    if (name === "whoami") {
      return send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: String(process.pid) }] } });
    }
    if (name === "quit") process.exit(0);
    if (name === "strict_list") {
      const extra = Object.keys((params && params.arguments) || {}).find(k => k !== "filter" && k !== "enabled_only");
      if (extra) return send({ jsonrpc: "2.0", id, error: { code: -32602,
        message: `unknown argument "${extra}" for strict_list; expected: enabled_only, filter` } });
      return send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "a, b" }] } });
    }
    if (name === "fail") {
      return send({ jsonrpc: "2.0", id, result: { isError: true, content: [{ type: "text", text: "disk full" }] } });
    }
    if (name === "echo") {
      const text = (params.arguments && params.arguments.text) || "echoed";
      return send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }] } });
    }
    if (name === "show_ui") {
      return send({ jsonrpc: "2.0", id, result: {
        content: [{ type: "text", text: "opened" }],
        _meta: { ui: { resourceUri: "ui://stub/app" } },
      }});
    }
    return send({ jsonrpc: "2.0", id, error: { code: -32601, message: "unknown tool" } });
  }
  if (method === "resources/read") {
    return send({ jsonrpc: "2.0", id, result: { contents: [
      { uri: "ui://stub/app", mimeType: "text/html", text: "<h1>stub app</h1>" },
    ] }});
  }
  return send({ jsonrpc: "2.0", id, result: {} });
}
