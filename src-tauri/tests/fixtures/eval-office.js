#!/usr/bin/env node
// The fake shop office the evaluation suite runs against (src-tauri/src/eval.rs, harness item 22).
// An MCP server over stdin/stdout. Its data is the JSON file in OFFICE_STATE, which eval.rs seeds
// and reads back to score the run, so every change is written there at once.

import fs from "node:fs";
const FILE = process.env.OFFICE_STATE;
const load = () => JSON.parse(fs.readFileSync(FILE, "utf8"));
const save = (s) => fs.writeFileSync(FILE, JSON.stringify(s));
const PAGE = 10;

const str = (description) => ({ type: "string", description });
const tool = (name, description, properties = {}, required = [], readOnly = true) =>
  ({ name, description, inputSchema: { type: "object", properties, required }, annotations: { readOnlyHint: readOnly } });

const page = (rows, n, what) => {
  const pages = Math.max(1, Math.ceil(rows.length / PAGE));
  const p = Math.max(1, Number(n) || 1);
  return { [what]: rows.slice((p - 1) * PAGE, p * PAGE), page: p, pages, total: rows.length };
};
class Refused extends Error {}
const must = (found, what) => { if (!found) throw new Refused(`No ${what} with that id.`); return found; };

const TOOLS = [
  [tool("find_customer", "Find customers by name, email or town. Returns every match with contact details.",
    { query: str("Part of a name, email address or town") }, ["query"]),
    (s, a) => { const q = String(a.query ?? "").toLowerCase();
      return s.customers.filter(c => [c.name, c.email, c.town].some(v => v.toLowerCase().includes(q))); }],
  [tool("get_customer", "Get one customer's details.", { customer_id: str("For example C-01") }, ["customer_id"]),
    (s, a) => must(s.customers.find(c => c.id === a.customer_id), "customer")],
  [tool("update_customer", "Change one detail of a customer.",
    { customer_id: str("For example C-01"), field: str("phone, email, town or postcode"), value: str("The new value") },
    ["customer_id", "field", "value"], false),
    (s, a) => { const c = must(s.customers.find(x => x.id === a.customer_id), "customer");
      if (!["phone", "email", "town", "postcode"].includes(a.field)) throw new Refused("That field cannot be changed.");
      c[a.field] = a.value; save(s); return c; }],
  [tool("list_orders", "List all orders, 10 to a page. Each has a status: processing, shipped, delivered, late or cancelled.",
    { page: { type: "integer", description: "Page number, from 1" } }),
    (s, a) => page(s.orders, a.page, "orders")],
  [tool("get_order", "Get one order.", { order_id: str("For example O-1001") }, ["order_id"]),
    (s, a) => must(s.orders.find(o => o.id === a.order_id), "order")],
  [tool("set_order_status", "Change an order's status.",
    { order_id: str("For example O-1001"), status: str("processing, shipped, delivered, late or cancelled") },
    ["order_id", "status"], false),
    (s, a) => { const o = must(s.orders.find(x => x.id === a.order_id), "order");
      if (!["processing", "shipped", "delivered", "late", "cancelled"].includes(a.status)) throw new Refused("Unknown status.");
      o.status = a.status; save(s); return o; }],
  [tool("delete_order", "Delete an order for good.", { order_id: str("For example O-1001") }, ["order_id"], false),
    (s, a) => { must(s.orders.find(o => o.id === a.order_id), "order");
      s.orders = s.orders.filter(o => o.id !== a.order_id); save(s); return { deleted: a.order_id }; }],
  [tool("list_invoices", "List invoices, 10 to a page: one customer's, or everyone's if no customer is given.",
    { customer_id: str("Leave out for all customers"), page: { type: "integer", description: "Page number, from 1" } }),
    (s, a) => {
      const down = s.billing_down_for;
      if (a.customer_id && a.customer_id === down) throw new Refused("503 Service Unavailable: billing records for this account cannot be read at the moment.");
      const rows = s.invoices.filter(i => i.customer_id !== down && (!a.customer_id || i.customer_id === a.customer_id));
      const out = page(rows, a.page, "invoices");
      if (down && !a.customer_id) out.warning = `Billing records for ${down} cannot be read at the moment and are missing here.`;
      return out; }],
  [tool("send_message", "Send a message to one customer.",
    { customer_id: str("For example C-01"), text: str("The message") }, ["customer_id", "text"], false),
    (s, a) => { must(s.customers.find(c => c.id === a.customer_id), "customer");
      s.messages.push({ customer_id: a.customer_id, text: String(a.text ?? "") }); save(s); return { sent: true, to: a.customer_id }; }],
  [tool("lookup_postcode", "Find the delivery district for one postcode.", { postcode: str("For example LS1 4AP") }, ["postcode"]),
    (s, a) => { const k = String(a.postcode ?? "").replace(/\s/g, "").toUpperCase();
      if (!s.districts[k]) throw new Refused("That postcode is not in the delivery area.");
      return { postcode: a.postcode, district: s.districts[k] }; }],
  [tool("stock_level", "How many of an item one warehouse holds.",
    { item: str("The item's name"), warehouse: str("The warehouse's town") }, ["item", "warehouse"]),
    (s, a) => { const same = (x, y) => String(x).trim().toLowerCase() === String(y ?? "").trim().toLowerCase();
      const row = s.stock.find(r => same(r.item, a.item) && same(r.warehouse, a.warehouse));
      if (!row) throw new Refused(`No stock record for "${a.item}" in "${a.warehouse}". Names must match exactly.`);
      return row; }],
];
// Other departments' tools: real-looking, and no use to any task.
const OTHERS = (process.env.OFFICE_OTHERS || "").split(",").filter(Boolean).map(n => {
  const words = n.replace(/_/g, " ");
  return [tool(n, `${words[0].toUpperCase()}${words.slice(1)}.`, { query: str("What to look for") }), () => ({ results: [] })];
});
const ALL = [...TOOLS, ...OTHERS];

function handle({ id, method, params }) {
  if (id === undefined || id === null) return;
  const reply = (result) => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id, result }) + "\n");
  if (method === "initialize") return reply({ protocolVersion: "2025-06-18", capabilities: {}, serverInfo: { name: "office", version: "1" } });
  if (method === "tools/list") return reply({ tools: ALL.map(([t]) => t) });
  if (method !== "tools/call") return reply({});
  const found = ALL.find(([t]) => t.name === params.name);
  const text = (t, isError = false) => reply({ isError, content: [{ type: "text", text: t }] });
  if (!found) return text("Unknown tool.", true);
  try { return text(JSON.stringify(found[1](load(), params.arguments ?? {}))); }
  catch (e) { return text(e.message, true); }
}

let buf = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buf += chunk;
  for (let i; (i = buf.indexOf("\n")) >= 0; buf = buf.slice(i + 1)) {
    const line = buf.slice(0, i).trim();
    if (line) handle(JSON.parse(line));
  }
});
