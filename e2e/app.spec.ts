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
