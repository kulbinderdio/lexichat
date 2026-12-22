import type { ModelLimits } from "./modelLimits";
export type JobScheduleType = "Daily" | "Interval" | "Weekly" | "Manual";

export interface JobSchedule {
  type: JobScheduleType;
  hour?: number;
  minute?: number;
  hours?: number;
  weekday?: number;
}

export interface JobOpenAPISpec {
  id: string;
  title: string;
  base_url: string;
  spec_json: string;
  auth?: import("./AdminPanel").AuthConfig;
  response_exclude?: string[];
  read_only_paths?: string[];
}

export interface JobMCPServer {
  id: string;
  name: string;
  command: string;
  args: string[];
  env: Record<string, string>;
  auth?: import("./AdminPanel").AuthConfig;
  /** The user trusted this server when the job was saved: its tools run unprompted unless destructive. */
  trusted?: boolean;
  /** The server's reply limit in seconds when the job was saved; unset = 120. */
  call_timeout_secs?: number | null;
}

/** `text` and `tool` steps go to the model; a `fixed` step is a tool call LexiChat makes itself,
 * with its arguments stored as JSON (placeholders allowed), and no model involved. */
export interface JobStep {
  id: string;
  step_type: "text" | "tool" | "fixed";
  /** For a fixed step, only a label. */
  instruction?: string;
  tool_name?: string;
  /** Tool steps only. */
  tool_hint?: string;
  /** Fixed steps only: the call's arguments, a JSON object. Absent in jobs saved before fixed steps. */
  tool_args?: Record<string, unknown> | null;
}

export function isFixedStep(step: JobStep): boolean {
  return step.step_type === "fixed";
}

/** The date placeholders a fixed step's arguments may use (local time). */
export const DATE_PLACEHOLDERS = ["today", "yesterday", "now", "this_month", "last_month"] as const;

/** For each step, whether later steps can use its output (as `job_steps::has_output` in Rust): a
 *  fixed step's is its tool's result; a run of model steps has one output, its last step's. */
export function stepsWithOutput(steps: JobStep[]): boolean[] {
  return steps.map((s, i) => isFixedStep(s) || i + 1 >= steps.length || isFixedStep(steps[i + 1]));
}

/** Every tool a job's steps name, tool and fixed steps alike, once each, in order. */
export function jobToolNames(steps: JobStep[]): string[] {
  return [...new Set(steps.filter(s => (s.step_type === "tool" || isFixedStep(s)) && s.tool_name).map(s => s.tool_name!))];
}

/** A placeholder: `{{name}}` with letters, digits, `_`, `.` and `-` only, as LexiChat reads them. */
const PLACEHOLDER = /\{\{([A-Za-z0-9_.-]+)\}\}/g;
const WHOLE_PLACEHOLDER = /^\{\{[A-Za-z0-9_.-]+\}\}$/;

function placeholderProblem(name: string, stepNo: number, hasOutput: boolean[]): string | null {
  if ((DATE_PLACEHOLDERS as readonly string[]).includes(name)) return null;
  const m = /^step(\d+)(?:\.json(?:\.[A-Za-z0-9_-]+)*)?$/.exec(name);
  if (!m) return `{{${name}}} is not a placeholder LexiChat knows.`;
  const n = Number(m[1]);
  if (n === 0) return `{{${name}}} refers to step 0: steps are numbered from 1.`;
  if (n === stepNo) return `{{${name}}} refers to this step itself.`;
  if (n > stepNo) return `{{${name}}} refers to step ${n}, a later step.`;
  if (!hasOutput[n - 1]) return `{{${name}}} refers to step ${n}, which has no output of its own: in a run of model steps, only the last one has one.`;
  return null;
}

interface ArgSchema { type?: string | string[]; properties?: Record<string, ArgSchema>; required?: string[] }

function fits(v: unknown, type: string): boolean {
  const numeric = typeof v === "number" || (typeof v === "string" && v.trim() !== "" && !isNaN(Number(v)));
  switch (type) {
    case "string": return typeof v === "string";
    case "number": return numeric;
    case "integer": return numeric && Number.isInteger(Number(v));
    case "boolean": return typeof v === "boolean" || v === "true" || v === "false";
    case "object": return !!v && typeof v === "object" && !Array.isArray(v);
    case "array": return Array.isArray(v);
    default: return true;
  }
}

/** The first field that doesn't fit the tool's schema: a missing required one, or one of the wrong
 *  type. A value that is one placeholder is only known when the job runs, so it passes here;
 *  LexiChat checks it again on save and before the call. */
function schemaProblem(args: Record<string, unknown>, schema: ArgSchema): string | null {
  for (const r of schema.required ?? []) if (args[r] === undefined || args[r] === null) return `“${r}” is required.`;
  for (const [k, v] of Object.entries(args)) {
    const p = schema.properties?.[k];
    if (!p || v === null || (typeof v === "string" && WHOLE_PLACEHOLDER.test(v))) continue;
    const types = (Array.isArray(p.type) ? p.type : p.type ? [p.type] : []).filter(t => t !== "null");
    if (types.length && !types.some(t => fits(v, t))) return `“${k}” should be ${types.join(" or ")}.`;
  }
  return null;
}

function strings(v: unknown, out: string[]) {
  if (typeof v === "string") out.push(v);
  else if (Array.isArray(v)) v.forEach(x => strings(x, out));
  else if (v && typeof v === "object") Object.values(v).forEach(x => strings(x, out));
}

/** The placeholders in a fixed step's arguments: the earlier steps whose output it uses, and the
 *  other placeholders (dates), each once, in order. */
export function placeholdersIn(args: unknown): { steps: number[]; other: string[] } {
  const found: string[] = [];
  strings(args, found);
  const steps: number[] = [], other: string[] = [];
  for (const text of found)
    for (const m of text.matchAll(PLACEHOLDER)) {
      const n = /^step(\d+)/.exec(m[1]);
      if (n) { if (!steps.includes(Number(n[1]))) steps.push(Number(n[1])); }
      else if (!other.includes(m[0])) other.push(m[0]);
    }
  return { steps, other };
}

/** What is wrong with the fixed step at `index`, or null. `argsText` is its arguments as typed.
 *  `available` is the tools this job can run (null while they load); `schema` its tool's
 *  arguments schema, if known (MCP tools are checked when the job runs). */
export function fixedStepProblem(steps: JobStep[], index: number, argsText: string,
  opts: { available: Set<string> | null; schema?: unknown; allowCodeExec: boolean }): string | null {
  const tool = (steps[index].tool_name ?? "").trim();
  if (!tool) return "Pick the tool this step calls.";
  let args: unknown;
  try { args = JSON.parse(argsText); } catch (e) { return `The arguments are not valid JSON: ${(e as Error).message}`; }
  if (!args || typeof args !== "object" || Array.isArray(args))
    return 'The arguments must be a JSON object, such as {"path": "/notes.md"}, or {} for none.';
  if (opts.available && !opts.available.has(tool)) return `${tool} is not available to this job.`;
  if (tool === "run_python" && !opts.allowCodeExec)
    return "run_python only runs in a job with 'Allow this job to run code' switched on (under Permissions).";
  const hasOutput = stepsWithOutput(steps);
  const found: string[] = [];
  strings(args, found);
  for (const text of found)
    for (const m of text.matchAll(PLACEHOLDER)) {
      const problem = placeholderProblem(m[1], index + 1, hasOutput);
      if (problem) return problem;
    }
  return opts.schema ? schemaProblem(args as Record<string, unknown>, opts.schema as ArgSchema) : null;
}

export interface JobProfileContext {
  ollama_host: string;
  allowed_dirs: string[];
  full_disk_access: boolean;
  openapi_specs: JobOpenAPISpec[];
  mcp_servers: JobMCPServer[];
  disabled_mcp_tools: string[];
  snapshot_at: string;
  /** The profile's context size when the job was saved (harness item 10). */
  num_ctx?: number | null;
  /** Retry blocked or JavaScript-only pages through Jina Reader (harness item 15). Absent = off. */
  web_reader_fallback?: boolean;
}

export interface ScheduledJob {
  id: string;
  name: string;
  enabled: boolean;
  schedule: JobSchedule;
  prompt: string;
  model: string;
  system_prompt: string | null;
  enabled_builtin_tools: string[];
  output_file: string | null;
  created_at: string;
  last_run_at: string | null;
  profile_id: string | null;
  profile_name: string | null;
  profile_context: JobProfileContext | null;
  steps?: JobStep[];
  /** Run a Daily/Weekly slot missed while the machine was asleep. Defaults to true. */
  catch_up?: boolean;
  /** Let this job run `run_python`. Code execution is otherwise gated behind an interactive
   *  approval a background job can never answer, so without this a job given run_python fails
   *  on every call. Off by default: it means model-written Python runs unattended. */
  allow_code_exec?: boolean;
  /** Let this job delete, overwrite or move files and make API / MCP writes. A job can't answer
   *  the approval prompt a chat would show, so without this those calls are refused. Off by default. */
  allow_changes?: boolean;
  /** Without `allow_changes`: the particular requests and files this job may act on. */
  allowed_actions?: AllowedAction[];
  /** Context size for this job's model. Unset: the profile's, else 32768 (see jobContextSize). */
  num_ctx?: number | null;
  /** What must be true when the run ends; checked after the run (harness item 16). */
  finish_conditions?: FinishCondition[];
  /** Limits set for the job's model in Admin → Models, as they were when it was saved (harness item 23). */
  model_limits?: ModelLimits | null;
  /** Tell each run how the last one ended, and let it leave notes for the next (harness item 25). */
  remember?: boolean;
}

/** A job's notes for its next run. Mirrors `job_memory::Memory`. */
export interface JobMemoryNotes { saved_at: string; text: string }

/** One action a job may take without asking. Mirrors `policy::Allowed`. */
export type AllowedAction = { kind: "tool"; tool: string } | { kind: "overwrite"; path: string };

/** A result a job promises (harness item 16). Mirrors `jobs::FinishCondition`. A path may hold
 *  `{date}`, the run's date as YYYY-MM-DD. */
export type FinishCondition =
  | { kind: "file_written"; path: string }
  | { kind: "min_rows"; path: string; rows: number }
  | { kind: "report_not_empty" };

export function describeFinishCondition(c: FinishCondition): string {
  switch (c.kind) {
    case "file_written": return `${c.path || "(no file chosen)"} is written during the run`;
    case "min_rows": return `${c.path || "(no file chosen)"} has at least ${c.rows} data row${c.rows === 1 ? "" : "s"}`;
    case "report_not_empty": return "The report is not empty";
  }
}

export const JOB_DEFAULT_NUM_CTX = 32768;

/** The context size a job runs with: its own, else its profile's when saved, else its model's,
 *  else 32768.
 *  Mirrors `jobs::job_num_ctx` in Rust. */
export function jobContextSize(job: Pick<ScheduledJob, "num_ctx" | "profile_context" | "model_limits">): number {
  const own = job.num_ctx;
  if (own && own > 0) return own;
  const prof = job.profile_context?.num_ctx;
  if (prof && prof > 0) return prof;
  const model = job.model_limits?.num_ctx;
  if (model && model > 0) return model;
  return JOB_DEFAULT_NUM_CTX;
}

export interface TraceToolCall {
  name: string;
  args: string;
  result: string | null;
  /** The call failed (harness item 13). Absent in runs saved by older versions. */
  failed?: boolean;
  error_kind?: string | null;
}

export interface TraceStep {
  step: number;
  llm_text: string | null;
  tool_calls: TraceToolCall[];
  /** A fixed step, run by LexiChat without the model. Absent in older runs. */
  without_model?: boolean;
}

export interface JobRun {
  id: string;
  job_id: string;
  job_name: string;
  started_at: string;
  finished_at: string;
  duration_ms: number;
  status: "Success" | "Error";
  output: string;
  error: string | null;
  trace: TraceStep[];
  profile_name: string | null;
  /** How the run ended. Missing on runs saved before outcomes were recorded. */
  outcome?: RunOutcome | null;
}

/** Mirrors `ollama::RunOutcome`. */
export type RunOutcome =
  | { kind: "completed" }
  | { kind: "out_of_budget"; limit: string }
  | { kind: "cancelled" }
  | { kind: "blocked"; reason: string }
  | { kind: "failed"; error: string };

export type OutcomeTone = "ok" | "warn" | "stopped" | "error";

/** Badge text, tone and hover text for a run. Only a finished run is green (harness item 9). */
export function describeOutcome(run: Pick<JobRun, "status" | "outcome">): { label: string; tone: OutcomeTone; title: string } {
  const o = run.outcome;
  if (!o) {
    return run.status === "Success"
      ? { label: "✓ Finished", tone: "ok", title: "Finished" }
      : { label: "✕ Failed", tone: "error", title: "Failed" };
  }
  switch (o.kind) {
    case "completed":     return { label: "✓ Finished", tone: "ok", title: "The job finished" };
    case "out_of_budget": return { label: "◐ Out of budget", tone: "warn", title: `Hit its ${o.limit} limit before finishing` };
    case "cancelled":     return { label: "■ Stopped", tone: "stopped", title: "Stopped before finishing" };
    case "blocked":       return { label: "⊘ Blocked", tone: "warn", title: o.reason };
    case "failed":        return { label: "✕ Failed", tone: "error", title: o.error };
  }
}

export const OUTCOME_COLOURS: Record<OutcomeTone, string> = {
  ok: "#4ade80", warn: "#fbbf24", stopped: "#94a3b8", error: "#f87171",
};
