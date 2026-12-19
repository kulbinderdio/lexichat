#!/usr/bin/env node
// Runs the evaluation suite (src-tauri/src/eval.rs) against real models. See TESTING.md.
//
//   npm run eval -- --models qwen3.6:latest,gemma4:latest [--runs 3] [--tasks late-orders,only-if]
//   npm run eval -- --models my-model --provider openai --url http://localhost:1919/v1
//   npm run eval -- --rescore eval-results/<folder>     score saved runs again, without a model
import { spawn } from "node:child_process";
import { resolve, join } from "node:path";
import { parseArgs } from "node:util";

const root = resolve(import.meta.dirname, "..");
const text = { type: "string" };
const { values: v } = parseArgs({ options: { models: text, runs: text, tasks: text, url: text, provider: text, rescore: text } });
if (!v.models && !v.rescore) {
  console.error("Which models? For example: npm run eval -- --models qwen3.6:latest");
  process.exit(1);
}
const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
const out = v.rescore ? resolve(v.rescore) : join(root, "eval-results", stamp);
const env = { ...process.env, LEXICHAT_EVAL_OUT: out, LEXICHAT_EVAL_RESCORE: v.rescore ? "1" : "" };
for (const k of ["models", "runs", "tasks", "url", "provider"]) env[`LEXICHAT_EVAL_${k.toUpperCase()}`] = v[k] ?? "";
const run = spawn("cargo", ["test", "--lib", "run_the_suite", "--", "--ignored", "--nocapture"],
  { cwd: join(root, "src-tauri"), env, stdio: "inherit" });
run.on("exit", code => process.exit(code ?? 1));
