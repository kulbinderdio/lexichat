// Main-thread manager for the Pyodide worker. Loads the worker once (kept warm for the
// life of the app), serialises run requests, and resolves each with the worker's result.
// The heavy WASM runtime lives entirely in the worker; this file is a thin RPC shim.
//
// Robustness: any failure to create/load the worker or initialise Pyodide is turned into an
// error result (never a hang) so the model/user sees a diagnostic. A load watchdog bounds
// cold-start.

import { invoke } from "@tauri-apps/api/core";

export interface PyFile { path: string; b64: string }
/** A text payload written to /work/artifacts, for a create_artifact `{{data:name}}` token. `error`
 *  is set instead of `text` when the file was too large to carry. */
export interface PyDataFile { name: string; text: string; error?: string }
export interface PyResult {
  output: string;
  images: string[];              // base64 PNGs (matplotlib figures)
  outFiles: { name: string; b64: string }[]; // files written to /work/out
  dataFiles: PyDataFile[];       // text written to /work/artifacts, for {{data:name}}
  error: string | null;
}

const LOAD_TIMEOUT_MS = 90_000;
// Hard ceiling on a single run_python. Pyodide is WASM on a single-threaded worker with no
// preemption, so a runaway (infinite loop, stuck C-ext) cannot be interrupted — the ONLY way to
// abort it is to terminate the worker and respawn. This bounds that.
const RUN_TIMEOUT_MS = 300_000;

let worker: Worker | null = null;
let ready: Promise<void> | null = null;
let loadError: string | null = null;
let seq = 0;
const pending = new Map<number, (r: PyResult) => void>();

// Code-mode: bound how many tools one run_python call may invoke, so a runaway loop can't hammer
// an API. Reset at the start of each run.
const MAX_TOOL_CALLS_PER_RUN = 200;
let toolCallsRemaining = 0;
// The backend run the current script belongs to (harness item 17), sent back with each call_tool
// so code mode uses that run's permissions. One script runs at a time in the worker.
let currentRunId: number | null = null;

// Observability (dev control): a log of code-mode tool calls, drained by the harness after a run.
let codeToolLog: { name: string; ok: boolean }[] = [];
export function drainCodeToolCalls(): { name: string; ok: boolean }[] {
  const c = codeToolLog; codeToolLog = []; return c;
}

// The worker asked to call a registered tool (code-mode `call_tool`). Route it to Rust
// (`call_tool_from_code`, which enforces the profile opt-in + allowlist) and post the reply back.
async function handleCallTool(msg: { callId: number; name: string; args: string }): Promise<void> {
  if (!worker) return;
  const { callId, name } = msg;
  if (toolCallsRemaining <= 0) {
    worker.postMessage({ type: "call-tool-result", callId,
      error: "call_tool budget exceeded for this run (200 calls)." });
    return;
  }
  toolCallsRemaining--;
  try {
    let parsedArgs: unknown = {};
    try { parsedArgs = msg.args ? JSON.parse(msg.args) : {}; } catch { parsedArgs = {}; }
    const result = await invoke("call_tool_from_code", { call: { name, args: parsedArgs, run_id: currentRunId } });
    codeToolLog.push({ name, ok: true });
    worker.postMessage({ type: "call-tool-result", callId, result: JSON.stringify(result) });
  } catch (e) {
    codeToolLog.push({ name, ok: false });
    worker.postMessage({ type: "call-tool-result", callId, error: String(e) });
  }
}

function fail(msg: string): void {
  loadError = msg;
  console.error("[pyodide]", msg);
}

function ensureWorker(): Promise<void> {
  if (ready) return ready;
  ready = new Promise<void>((resolve) => {
    let settled = false;
    const done = () => { if (!settled) { settled = true; clearTimeout(watchdog); resolve(); } };
    const watchdog = setTimeout(() => {
      fail(`Pyodide worker did not finish loading within ${LOAD_TIMEOUT_MS / 1000}s.`);
      done();
    }, LOAD_TIMEOUT_MS);

    try {
      console.log("[pyodide] creating worker…");
      // Module worker (WKWebView doesn't support classic workers). Same-origin, native ESM.
      worker = new Worker("/pyodide-worker.js", { type: "module" });
    } catch (e) {
      fail("Failed to create the Pyodide worker: " + String(e));
      done();
      return;
    }

    worker.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      if (msg?.type === "ready") { console.log("[pyodide] runtime ready"); done(); return; }
      if (msg?.type === "init-error") { fail("Pyodide failed to initialise: " + msg.error); done(); return; }
      if (msg?.type === "call-tool") { void handleCallTool(msg); return; }
      if (msg?.type === "result") {
        const cb = pending.get(msg.id);
        if (cb) { pending.delete(msg.id); cb(msg as PyResult); }
      }
    };
    worker.onerror = (e: ErrorEvent) => {
      fail("Pyodide worker error: " + (e.message || "failed to load /pyodide-worker.js"));
      done();
    };
  });
  return ready;
}

/** Pre-load Pyodide so the first real call (or a scheduled job) doesn't pay cold-start. */
export function warmPyodide(): void { void ensureWorker(); }

/** Hard-kill the Pyodide worker and respawn a fresh one. The only reliable way to stop a runaway
 *  (CPU-bound loop / stuck C-extension) since WASM can't be interrupted. Any in-flight runs resolve
 *  with `reason` so callers never hang. A new runtime warms in the background. */
export function terminatePyodide(reason: string): void {
  if (worker) { try { worker.terminate(); } catch { /* already gone */ } }
  worker = null; ready = null; loadError = null;
  const stuck = [...pending.values()];
  pending.clear();
  for (const cb of stuck) cb({ output: "", images: [], outFiles: [], dataFiles: [], error: reason });
  void ensureWorker(); // respawn so the next run isn't cold
}

/** Abort an in-flight run_python (e.g. the Stop button). No-op if nothing is running, so it doesn't
 *  needlessly reset a warm, idle worker. */
export function abortPyodideRun(): void {
  if (pending.size > 0) terminatePyodide("run_python aborted — the sandbox was reset.");
}

/** Execute Python in the sandbox with a staged workspace. Never rejects — errors come back on `.error`. */
// `reset` (default true) wipes the /work workspace before running. The agent loop passes false for
// run_python calls after the first in a turn, so files written earlier in the turn persist.
export async function runPython(code: string, files: PyFile[], reset = true, runId: number | null = null): Promise<PyResult> {
  await ensureWorker();
  currentRunId = runId;
  if (loadError || !worker) {
    return { output: "", images: [], outFiles: [], dataFiles: [], error: loadError ?? "Pyodide worker unavailable." };
  }
  const id = ++seq;
  toolCallsRemaining = MAX_TOOL_CALLS_PER_RUN; // reset code-mode call budget per run
  return new Promise<PyResult>((resolve) => {
    let done = false;
    const finish = (r: PyResult) => { if (done) return; done = true; clearTimeout(timer); pending.delete(id); resolve(r); };
    // Runaway guard: if the worker doesn't return within RUN_TIMEOUT_MS, kill and respawn it (the
    // stuck WASM can't be interrupted otherwise) and surface a clear error.
    const timer = setTimeout(() => {
      finish({ output: "", images: [], outFiles: [], dataFiles: [],
        error: `run_python exceeded ${RUN_TIMEOUT_MS / 1000}s and was aborted — the sandbox was reset. Simplify the code or process less data.` });
      terminatePyodide("run_python timed out — the sandbox was reset.");
    }, RUN_TIMEOUT_MS);
    pending.set(id, finish);
    worker!.postMessage({ type: "run", id, code, files, reset });
  });
}
