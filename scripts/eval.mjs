#!/usr/bin/env node
// Runs the evaluation suite (src-tauri/src/eval.rs) against real models. See TESTING.md.
//
//   npm run eval -- --models qwen3.6:latest,gemma4:latest [--runs 3] [--tasks late-orders,only-if]
//   npm run eval -- --models my-model --provider openai --url http://localhost:1919/v1
//   npm run eval -- --rescore eval-results/<folder>     score saved runs again, without a model
//
// Each suite's folder also gets suite.json, saying what the results depend on: LexiChat's version and
// commit, the model builds, Ollama's version and this computer's chip and memory (nothing that
// identifies it). scripts/models-page.mjs turns a folder into pages for the website.
import { spawn, execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { cpus, totalmem, platform, arch } from "node:os";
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
if (!v.rescore) {
  const git = (...a) => { try { return execFileSync("git", a, { cwd: root, encoding: "utf8" }).trim(); } catch { return ""; } };
  const base = (v.url || "http://localhost:11434").replace(/\/+$/, "");
  const ask = async path => { try { return await (await fetch(base + path)).json(); } catch { return {}; } };
  const show = async model => { try { return await (await fetch(`${base}/api/show`, { method: "POST", body: JSON.stringify({ model }) })).json(); } catch { return {}; } };
  const ollama = !v.provider || v.provider === "ollama";
  const [tags, version] = ollama ? await Promise.all([ask("/api/tags"), ask("/api/version")]) : [{}, {}];
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, "suite.json"), JSON.stringify({
    date: new Date().toISOString().slice(0, 10),
    lexichat: JSON.parse(readFileSync(join(root, "package.json"), "utf8")).version,
    commit: git("rev-parse", "HEAD"),
    // Changed files mean the commit alone can't reproduce the results.
    modified: git("status", "--porcelain", "--untracked-files=no") !== "",
    released: git("tag", "--points-at", "HEAD").split("\n").find(t => /^v\d/.test(t)) ?? null,
    server: ollama ? `Ollama ${version.version ?? "(version unknown)"}` : "OpenAI-compatible server",
    computer: { chip: cpus()[0]?.model ?? "unknown", memory_gb: Math.round(totalmem() / 2 ** 30), system: `${platform()} ${arch()}` },
    models: Object.fromEntries(await Promise.all(v.models.split(",").map(async name => {
      const m = tags.models?.find(m => m.name === name || m.name === `${name}:latest`);
      if (!m) return [name, {}];
      // The model list leaves size and quantization blank for some models (MLX ones); /api/show has them.
      const shown = m.details?.parameter_size && m.details?.quantization_level ? {} : await show(m.name);
      const detail = k => m.details?.[k] || shown.details?.[k] || null;
      return [name, { digest: m.digest, size_gb: Math.round(m.size / 1e8) / 10, parameters: detail("parameter_size"),
        quantization: detail("quantization_level"), runner: detail("runner") }];
    }))),
  }, null, 2));
}
const run = spawn("cargo", ["test", "--lib", "run_the_suite", "--", "--ignored", "--nocapture"],
  { cwd: join(root, "src-tauri"), env, stdio: "inherit" });
run.on("exit", code => process.exit(code ?? 1));
