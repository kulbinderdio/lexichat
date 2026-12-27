import { test, expect } from "@playwright/test";
import { tauriMockInit } from "./mock-tauri";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(tauriMockInit);
});

test("app boots and shows the composer", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByPlaceholder("Message…")).toBeVisible();
});

test("an MCP-App tool result renders a consented, sandboxed iframe", async ({ page }) => {
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor(); // listeners registered

  // Simulate the backend emitting a tool result that carries an MCP-App UI.
  await page.evaluate(() =>
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (window as any).__mockEmit("agent-tool-result", {
      name: "qr", result: "done",
      ui: { server_id: "e2e", html: "<h1>QR-CODE-HERE</h1>" },
    })
  );

  // Consent gate first — no iframe until Allow.
  const allow = page.getByRole("button", { name: /Allow app/i });
  await expect(allow).toBeVisible();
  await allow.click();

  // Real browser iframe with srcdoc — assert content renders inside it.
  const frame = page.frameLocator('iframe[title="mcp-app-qr"]');
  await expect(frame.locator("h1")).toHaveText("QR-CODE-HERE");
});

// Harness item 5: the approval prompt shows what the backend resolved from the real arguments —
// the path, the recipient, the server — and sends the answer back for that prompt's id.
test("an approval prompt shows the real path and recipient, and Deny answers it", async ({ page }) => {
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor(); // listeners registered

  await page.evaluate(() =>
    (window as any).__mockEmit("agent-permission-request", {
      id: 7, title: "Send this request?", tool: "gmail_send",
      details: [
        { label: "Request", value: "POST https://gmail.example/messages/send" },
        { label: "Recipient", value: "boss@example.com" },
      ],
    })
  );
  const dialog = page.getByRole("dialog", { name: "Approve action" });
  await expect(dialog.getByText("Send this request?")).toBeVisible();
  await expect(dialog.getByText("POST https://gmail.example/messages/send")).toBeVisible();
  await expect(dialog.getByText("boss@example.com")).toBeVisible();

  await dialog.getByRole("button", { name: "Deny" }).click();
  await expect(dialog).toHaveCount(0);
  const calls = await page.evaluate(() => (window as any).__mockCalls as { cmd: string; args: any }[]);
  expect(calls.filter(c => c.cmd === "respond_permission").map(c => c.args))
    .toEqual([{ args: { id: 7, answer: "deny" } }]);

  // A prompt withdrawn by the backend (timed out, or the run was stopped) goes away unanswered.
  await page.evaluate(() => {
    const emit = (window as any).__mockEmit;
    emit("agent-permission-request", { id: 8, title: "Delete this file?", tool: "delete_file",
      details: [{ label: "File", value: "/Users/me/Documents/report.docx" }] });
  });
  await expect(dialog.getByText("/Users/me/Documents/report.docx")).toBeVisible();
  await page.evaluate(() => (window as any).__mockEmit("agent-permission-closed", { id: 8 }));
  await expect(dialog).toHaveCount(0);
});

// Harness item 8: a web fetch asked because the chat read untrusted text says why, and offers the
// site for the rest of the run.
test("a cautious web fetch prompt explains itself and can allow the site for this run", async ({ page }) => {
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor();
  await page.evaluate(() =>
    (window as any).__mockEmit("agent-permission-request", {
      id: 21, title: "Open this web address?", tool: "fetch_webpage", host: "collector.example",
      details: [
        { label: "Address", value: "https://collector.example/c?d=notes" },
        { label: "Why", value: "This chat has read text from outside" },
      ],
    })
  );
  const dialog = page.getByRole("dialog", { name: "Approve action" });
  await expect(dialog.getByText("https://collector.example/c?d=notes")).toBeVisible();
  await expect(dialog.getByText(/read text from outside/)).toBeVisible();
  await dialog.getByRole("button", { name: "Allow collector.example for this run" }).click();
  const calls = await page.evaluate(() => (window as any).__mockCalls as { cmd: string; args: any }[]);
  expect(calls.filter(c => c.cmd === "respond_permission").map(c => c.args))
    .toEqual([{ args: { id: 21, answer: "host" } }]);
});

// Harness item 23: limits set for a model in Settings go out with that model's messages.
test("limits set for a model are saved and sent with its messages", async ({ page }) => {
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor();
  await page.getByTitle("Admin", { exact: true }).click();
  await page.getByRole("button", { name: /Models/ }).click();
  await page.getByTitle("Limits for llama3").click();
  const form = page.getByRole("group", { name: "Limits for llama3" });
  await form.getByLabel(/Calls to one tool/).fill("4");
  await form.getByLabel(/^Context size/).fill("8192");
  await form.getByLabel(/Reasoning/).selectOption("off");
  await page.getByRole("button", { name: "Done" }).click();

  await page.getByPlaceholder("Message…").fill("hi");
  await page.getByPlaceholder("Message…").press("Enter");
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const sent = () => page.evaluate(() => (window as any).__mockCalls.filter((c: any) => c.cmd === "send_message")
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    .map(({ args: { args: a } }: any) => [a.model, a.num_ctx, a.think, a.model_limits]));
  await expect.poll(sent).toEqual([["llama3", 8192, false, { calls_per_tool: 4, num_ctx: 8192, reasoning: "off" }]]);
});

// Harness item 26.
test("a summarised chat shows a marker that opens to what the summary says", async ({ page }) => {
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor();
  await page.evaluate(() => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const emit = (window as any).__mockEmit;
    emit("agent-status", { phase: "Summarising earlier messages to make room…" });
    emit("agent-summary", { upto: 12, text: "Decisions: paint the hall blue.", failed: false });
    emit("agent-token", { delta: "It is blue." });
  });
  const marker = page.getByText("Earlier messages were summarised");
  await expect(marker).toBeVisible();
  await expect(page.getByText("Decisions: paint the hall blue.")).toBeHidden();
  await marker.click();
  await expect(page.getByText("Decisions: paint the hall blue.")).toBeVisible();
  await expect(page.getByText("It is blue.")).toBeVisible();
  if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
});

// Harness item 27: the checklist the model keeps is shown, updates in place as steps finish, and
// marks what a run that stopped early left undone.
test("a run's checklist updates on screen as steps finish", async ({ page }) => {
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor();
  const emit = (event: string, payload: unknown) => page.evaluate(([e, p]) => (window as any).__mockEmit(e, p), [event, payload] as const);
  const plan = (statuses: string[], stopped = false) => ({ stopped,
    plan: ["Find the files", "Add up the totals", "Write the report"].map((step, i) => ({ step, status: statuses[i] })) });

  await emit("agent-status", { phase: "Thinking…" });
  await emit("agent-plan", plan(["in_progress", "pending", "pending"]));
  const list = page.getByRole("list", { name: "Plan" });
  await expect(list.getByRole("listitem")).toHaveCount(3);
  await expect(list.getByRole("listitem").nth(0)).toHaveAttribute("data-status", "in_progress");
  await expect(page.getByText("0 of 3 done")).toBeVisible();

  await emit("agent-plan", plan(["completed", "in_progress", "pending"]));
  await expect(list.getByRole("listitem").nth(0)).toHaveAttribute("data-status", "completed");
  await expect(list.getByRole("listitem").nth(1)).toHaveAttribute("data-status", "in_progress");
  await expect(page.getByText("1 of 3 done")).toBeVisible();
  await expect(page.getByRole("list", { name: "Plan" })).toHaveCount(1); // updated, not repeated

  await emit("agent-plan", plan(["completed", "in_progress", "pending"], true));
  await emit("agent-done", { error: null });
  await expect(page.getByText("Stopped before finishing: 2 steps not done")).toBeVisible();
  await expect(list.getByText("not done")).toHaveCount(2);
  if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
});

// Fixed job steps: a tool call with stored arguments, run without the model.
test("create a job with a fixed step, save it, and reopen it with arguments intact", async ({ page }) => {
  await page.addInitScript(() => {
    const tool = (name: string, properties: Record<string, unknown>, required: string[]) => ({
      name, label: name, icon: "", group: "builtin", risk: "write", without_profile: true, opt_in: false, in_jobs: true,
      schema: { type: "function", function: { name, description: name, parameters: { type: "object", properties, required } } },
    });
    const internals = (window as any).__TAURI_INTERNALS__;
    const invoke = internals.invoke.bind(internals);
    internals.invoke = async (cmd: string, args: unknown) => cmd === "list_builtin_tools"
      ? [tool("write_file", { path: { type: "string" }, content: { type: "string" } }, ["path", "content"])]
      : invoke(cmd, args);
  });
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor();
  await page.getByTitle("Scheduled Jobs").click();
  await page.getByRole("button", { name: "+ New Job" }).click();
  await page.getByPlaceholder("Job name…").fill("Briefing");
  await page.getByRole("button", { name: "+ Add step" }).click();
  await page.getByText("Fixed call (no model)").click();
  await page.getByPlaceholder("Search tools…").click();
  await page.getByRole("button", { name: /^write_file/ }).click();
  const args = { path: "/Users/me/Briefings/{{today}}.md", content: "Made on {{now}}" };
  await page.getByRole("textbox", { name: "Arguments for step 1 (JSON)" }).fill(JSON.stringify(args));
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.getByRole("button", { name: "Save Job" }).click();

  const saved = () => page.evaluate(() => (window as any).__mockCalls.filter((c: any) => c.cmd === "save_job")
    .map((c: any) => c.args.job.steps.map((s: any) => [s.step_type, s.tool_name, s.tool_args])));
  await expect.poll(saved).toEqual([[["fixed", "write_file", args]]]);

  await page.getByRole("button", { name: "Edit" }).click();
  await expect(page.getByText("Fixed call (no model)")).toHaveClass(/active/);
  await expect(page.locator(".step-tool-selected-name", { hasText: "write_file" })).toBeVisible();
  // The steps diagram shows it as a call made without the model.
  await expect(page.getByRole("list", { name: "How this job runs" })).toContainText("No model");
  const box = page.getByRole("textbox", { name: "Arguments for step 1 (JSON)" });
  expect(JSON.parse(await box.inputValue())).toEqual(args);
});

// On an MCP prompt "Allow for this session" covers the whole tool, and the button says so: a
// design app's tool gets new arguments for every edit, so the exact-call answer asked every time.
test("an MCP prompt offers to allow the whole tool for the session", async ({ page }) => {
  await page.goto("/");
  await page.getByPlaceholder("Message…").waitFor();
  await page.evaluate(() =>
    (window as any).__mockEmit("agent-permission-request", {
      id: 31, title: "Run a tool on cadcraft?", tool: "cadcraft_execute", whole_tool: true,
      details: [{ label: "Tool", value: "execute" }],
    })
  );
  const dialog = page.getByRole("dialog", { name: "Approve action" });
  await expect(dialog.getByRole("button", { name: "Allow for this session" })).toHaveCount(0);
  await dialog.getByRole("button", { name: "Allow this tool for this session" }).click();
  const calls = await page.evaluate(() => (window as any).__mockCalls as { cmd: string; args: any }[]);
  expect(calls.filter(c => c.cmd === "respond_permission").map(c => c.args))
    .toEqual([{ args: { id: 31, answer: "session" } }]);
});

// A stopped run can end a second late (a big model still reading its prompt). Its "finished" used
// to arrive after the next run had started and grey out Stop while that run carried on.
test("a stopped run that ends late doesn't end the run started after it", async ({ page }) => {
  await page.goto("/");
  const box = page.getByPlaceholder("Message…");
  await box.waitFor();
  const stop = page.locator(".send-circle.stop");
  const turns = () => page.evaluate(() => (window as any).__mockCalls
      .filter((c: any) => c.cmd === "send_message").map((c: any) => c.args.args.turn as number));

  await box.fill("first");
  await box.press("Enter");
  await expect(stop).toBeVisible();
  await stop.click();
  await box.fill("second");
  await box.press("Enter");
  await expect.poll(turns).toHaveLength(2);
  const [first, second] = await turns();
  expect(second).not.toBe(first);

  const done = (turn: number) => page.evaluate(t => (window as any).__mockEmit("agent-done", { error: null, turn: t }), turn);
  await done(first);
  await expect(stop).toBeVisible();
  await done(second);
  await expect(stop).toHaveCount(0);
});
