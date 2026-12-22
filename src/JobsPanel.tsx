import { describeToolFailure } from "./toolOutcome";
import React, { useState, useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { Profile, ServerConfig, StoredMCPServer } from "./AdminPanel";
import { chosenContextSize, limitsFor, type ModelLimits } from "./modelLimits";
import { fileAccessFor } from "./fileAccess";
import { useBuiltinTools, loadBuiltinTools, jobStepTools, type BuiltinTool } from "./builtinTools";
import { resolveParams, DEFAULT_CHAT_PARAMS } from "./ChatParamsPanel";
import { externalize, storeSecrets } from "./secrets";
import { open, save } from "@tauri-apps/plugin-dialog";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ScheduledJob, JobRun, JobSchedule, TraceStep, JobStep } from "./jobTypes";
import { describeOutcome, OUTCOME_COLOURS, jobContextSize, isFixedStep, jobToolNames, stepsWithOutput, fixedStepProblem, placeholdersIn, DATE_PLACEHOLDERS, type AllowedAction, type FinishCondition, type JobMemoryNotes } from "./jobTypes";
import { dayKey, keyToDate, prevOccurrence, expectedDays, cellState,
         type CellState } from "./runCalendar";

// Backend response shapes for tool discovery
interface SpecInfoLocal {
  id: string; title: string; tool_count: number;
  /** `parameters`: the tool's arguments schema, for checking a fixed step. */
  tools: { name: string; description: string; method: string; path: string; parameters?: unknown }[];
}
interface MCPServerInfoLocal {
  id: string; name: string; connected: boolean;
  tools: { name: string; description: string }[];
}
interface ToolOption {
  name: string; label: string; description: string;
  category: "builtin" | "openapi" | "mcp"; service?: string;
  /** The API or MCP server it belongs to. */
  sourceId?: string;
  /** "POST /send", for an API request that would ask in a chat. MCP tools may ask, so count too. */
  asks?: string;
  /** Its arguments schema, when known (not for MCP tools): fixed steps are checked against it. */
  schema?: unknown;
}

// ── Constants ─────────────────────────────────────────────────────────────────

const WEEKDAYS = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"];

function builtinOption(bt: BuiltinTool): ToolOption {
  return { name: bt.name, label: bt.label, description: bt.label, category: "builtin", schema: bt.schema.function.parameters };
}

function buildToolOptions(
  builtins: BuiltinTool[],
  specs: SpecInfoLocal[],
  readOnlyPaths: Map<string, string[]>,
  mcpServers: MCPServerInfoLocal[],
): ToolOption[] {
  const opts: ToolOption[] = [];
  // Show every built-in tool — the step builder is explicit about which tools to call,
  // so the profile's "enabled" filter doesn't apply here.
  for (const bt of builtins)
    opts.push(builtinOption(bt));
  for (const sp of specs)
    for (const t of sp.tools)
      opts.push({ name: t.name, label: t.name, description: t.description, category: "openapi", service: sp.title, sourceId: sp.id, schema: t.parameters,
        asks: t.method === "GET" || (t.method === "POST" && readOnlyPaths.get(sp.id)?.includes(t.path)) ? undefined : `${t.method} ${t.path}` });
  for (const srv of mcpServers)
    for (const t of srv.tools)
      opts.push({ name: t.name, label: t.name, description: t.description, category: "mcp", service: srv.name, sourceId: srv.id, asks: "MCP tool" });
  return opts;
}

/** The preview of a job's steps. Without fixed steps: the one prompt the model is sent. With them:
 *  each fixed call, and each run of model steps with the prompt it is sent. */
export function compileStepsPreview(steps: JobStep[]): string {
  if (!steps.some(isFixedStep)) return compileModelSteps(steps);
  const parts: string[] = [];
  for (let i = 0; i < steps.length;) {
    if (isFixedStep(steps[i])) {
      parts.push(`Step ${i + 1} — Runs without the model: \`${steps[i].tool_name || "(no tool chosen)"}\` with ${JSON.stringify(steps[i].tool_args ?? {})}`);
      i++;
      continue;
    }
    let last = i;
    while (last + 1 < steps.length && !isFixedStep(steps[last + 1])) last++;
    const which = i === last ? `Step ${i + 1}` : `Steps ${i + 1}–${last + 1}`;
    parts.push(`${which} — sent to the model:\n${compileModelSteps(steps.slice(i, last + 1))}`);
    i = last + 1;
  }
  return parts.join("\n\n");
}

const listOf = (ns: number[]) => ns.length === 1 ? `step ${ns[0]}`
  : `steps ${ns.slice(0, -1).join(", ")} and ${ns[ns.length - 1]}`;

/** A picture of how a job runs: each fixed call, and each run of model steps as one box, in order,
 *  with what each uses from earlier steps. */
export function StepFlow({ steps, available = null }: {
  steps: JobStep[];
  /** The tools this job can run, if known: any other is marked. */
  available?: Set<string> | null;
}) {
  const toolName = (name: string) => available && !available.has(name)
    ? <><code style={{ color: "var(--danger, #c0392b)" }}>{name}</code><span style={{ color: "var(--danger, #c0392b)" }}> (not available to this job)</span></>
    : <code>{name}</code>;
  const hasOutput = stepsWithOutput(steps);
  const boxes: { first: number; last: number }[] = [];
  for (let i = 0; i < steps.length;) {
    let last = i;
    if (!isFixedStep(steps[i])) while (last + 1 < steps.length && !isFixedStep(steps[last + 1])) last++;
    boxes.push({ first: i, last });
    i = last + 1;
  }
  const tag = (text: string, colour: string) => (
    <span style={{ fontSize: 9, fontWeight: 700, letterSpacing: 0.4, textTransform: "uppercase", padding: "1px 6px",
      borderRadius: 6, color: colour, border: `1px solid ${colour}`, marginLeft: 6 }}>{text}</span>
  );
  return (
    <ol aria-label="How this job runs" style={{ listStyle: "none", margin: 0, padding: 0, display: "flex", flexWrap: "wrap", alignItems: "stretch", rowGap: 8 }}>
      {boxes.map(({ first, last }, b) => {
        const fixed = isFixedStep(steps[first]);
        const which = first === last ? `Step ${first + 1}` : `Steps ${first + 1}–${last + 1}`;
        const earlier = hasOutput.slice(0, first).flatMap((has, k) => has ? [k + 1] : []);
        const uses = fixed ? placeholdersIn(steps[first].tool_args ?? {}) : null;
        return (
          <li key={steps[first].id} style={{ display: "flex", alignItems: "center" }}>
            {b > 0 && <div aria-hidden style={{ color: "var(--text-tertiary)", fontSize: 14, padding: "0 6px" }}>→</div>}
            <div style={{ borderRadius: 8, padding: "6px 8px", fontSize: 11, width: 180, alignSelf: "stretch", boxSizing: "border-box",
              overflow: "hidden", overflowWrap: "anywhere",
              border: `1px solid ${fixed ? "var(--border)" : "var(--purple-border, var(--border))"}`,
              background: fixed ? "var(--surface)" : "var(--purple-bg, var(--surface))" }}>
              <div style={{ display: "flex", alignItems: "center", fontWeight: 600 }}>
                {which}
                {fixed ? tag("⚙ No model", "var(--text-secondary)") : tag("✦ Model", "var(--purple, var(--accent))")}
              </div>
              {fixed ? (
                <div style={{ marginTop: 4 }}>
                  {steps[first].tool_name ? toolName(steps[first].tool_name) : <code>(no tool chosen)</code>}
                  {steps[first].instruction?.trim() && <span style={{ color: "var(--text-secondary)" }}> — {steps[first].instruction}</span>}
                </div>
              ) : (
                <div style={{ margin: "4px 0 0" }}>
                  {steps.slice(first, last + 1).map(s => (
                    <div key={s.id} style={{ color: "var(--text-secondary)" }}>• {" "}
                      {s.step_type === "tool" && s.tool_name && <>Calls {toolName(s.tool_name)}{s.instruction?.trim() ? " — " : ""}</>}
                      {(s.instruction ?? "").trim().slice(0, 90)}{(s.instruction ?? "").trim().length > 90 ? "…" : ""}
                      {!(s.instruction ?? "").trim() && !(s.step_type === "tool" && s.tool_name) && <em>(no instruction yet)</em>}
                    </div>
                  ))}
                </div>
              )}
              {(() => {
                const notes: string[] = [];
                if (!fixed && earlier.length) notes.push(`Reads the output of ${listOf(earlier)}`);
                if (uses?.steps.length) notes.push(`Uses ${listOf(uses.steps)}`);
                if (!notes.length && !uses?.other.length) return null;
                return (
                  <div style={{ marginTop: 4, fontSize: 10, color: "var(--text-tertiary)" }}>
                    {notes.join(" · ")}{notes.length && uses?.other.length ? " · " : ""}
                    {uses?.other.map(p => <code key={p} style={{ marginRight: 4 }}>{p}</code>)}
                  </div>
                );
              })()}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

function compileModelSteps(steps: JobStep[]): string {
  if (!steps.length) return "";
  const n = steps.length;
  const lines = [
    `Execute the following ${n} step${n === 1 ? "" : "s"} IN ORDER. Do not skip any step.`,
    `After each step output: ✓ Step N complete: [one line summary]`,
    "",
  ];
  steps.forEach((step, i) => {
    const instr = (step.instruction ?? "").trim();
    lines.push(`STEP ${i + 1} — ${instr}`);
    if (step.step_type === "tool") {
      if (step.tool_name) lines.push(`Call tool: ${step.tool_name}`);
      const hint = (step.tool_hint ?? "").trim();
      if (hint) lines.push(`Arguments hint: ${hint}`);
    }
    lines.push("");
  });
  return lines.join("\n").trimEnd();
}

const pad = (n: number) => String(n).padStart(2, "0");

function uid() {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

function scheduleLabel(s: JobSchedule): string {
  if (s.type === "Daily")    return `Daily at ${pad(s.hour!)}:${pad(s.minute!)}`;
  if (s.type === "Interval") return `Every ${s.hours}h`;
  if (s.type === "Weekly")   return `${WEEKDAYS[s.weekday!]?.slice(0,3)} ${pad(s.hour!)}:${pad(s.minute!)}`;
  return "Manual";
}

function relativeTime(iso: string): string {
  const d = new Date(iso);
  const diff = Date.now() - d.getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 2)   return "just now";
  if (mins < 60)  return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24)   return `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  if (days < 7)   return `${days}d ago`;
  return d.toLocaleDateString();
}

function formatDuration(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

export function resolveProfileContext(
  profile: Profile,
  selectedSpecIds: string[],
  selectedMcpIds: string[],
  disabledMcpTools: string[],
  globalAllowedDirs: string[] = [],
  registrySpecs: import("./AdminPanel").StoredOpenAPISpec[] = [],
  registryMcp: import("./AdminPanel").StoredMCPServer[] = [],
  globalFullDiskAccess = false,
  webReaderFallback = false,
  modelLimits?: ModelLimits,
): import("./jobTypes").JobProfileContext {
  // Same rule as chat (harness item 2): an explicitly empty profile list means no file access;
  // it no longer falls back to the global folders.
  const access = fileAccessFor(profile, { allowedDirs: globalAllowedDirs, fullDiskAccess: globalFullDiskAccess });
  return {
    ollama_host: profile.host ?? "http://localhost:11434",
    allowed_dirs: access.dirs,
    full_disk_access: access.fullDiskAccess,
    openapi_specs: registrySpecs
      .filter(s => s.enabled !== false && selectedSpecIds.includes(s.id))
      .map(s => ({ id: s.id, title: s.title, base_url: s.base_url, spec_json: s.spec_json, auth: s.auth, response_exclude: s.response_exclude, read_only_paths: s.read_only_paths })),
    mcp_servers: registryMcp
      .filter(s => selectedMcpIds.includes(s.id))
      .map(s => ({ id: s.id, name: s.name, command: s.command, args: s.args ?? [], env: s.env ?? {}, auth: s.auth,
        trusted: s.trusted === true, call_timeout_secs: s.call_timeout_secs ?? null })),
    disabled_mcp_tools: disabledMcpTools,
    snapshot_at: new Date().toISOString(),
    // The profile's context size, so a job without its own runs like the profile's chats.
    num_ctx: chosenContextSize(profile.chatParams ?? DEFAULT_CHAT_PARAMS, modelLimits)
      ?? resolveParams(DEFAULT_CHAT_PARAMS).numCtx ?? null,
    // The global "Fetch blocked pages through Jina Reader" setting (harness item 15). Off by default.
    web_reader_fallback: webReaderFallback,
  };
}

/** The job as it should be saved: secrets in its profile snapshot replaced by keychain
 *  references (harness item 7), with the values handed to the keychain. Rust's save_jobs applies
 *  the same rule again, so scheduled_jobs.json never holds a secret. */
export function jobForSaving(job: ScheduledJob): ScheduledJob {
  if (!job.profile_context) return job;
  const { stored, secrets } = externalize(job.profile_context, `job/${job.id}/profile_context`);
  void storeSecrets(secrets);
  return { ...job, profile_context: stored };
}

function blankJob(profile: Profile | null = null): ScheduledJob {
  const enabledBuiltins = profile
    ? Object.entries(profile.enabledTools ?? {}).filter(([, v]) => v !== false).map(([k]) => k)
    : ["web_search"];
  return {
    id: uid(),
    name: "",
    enabled: true,
    schedule: { type: "Daily", hour: 9, minute: 0 },
    prompt: "",
    model: profile?.model ?? "",
    system_prompt: profile?.systemPrompt ?? null,
    enabled_builtin_tools: enabledBuiltins,
    output_file: null,
    created_at: new Date().toISOString(),
    last_run_at: null,
    profile_id: profile?.id ?? null,
    profile_name: profile?.name ?? null,
    profile_context: null,
    steps: [],
    catch_up: true,
    allow_code_exec: false,
    allow_changes: false,
    allowed_actions: [],
    finish_conditions: [],
    remember: false,
  };
}

/** Whether a job remembers between runs, what it holds now, and a way to clear it (harness item 25). */
export function JobMemory({ job, set }: { job: ScheduledJob; set: (patch: Partial<ScheduledJob>) => void }) {
  const [notes, setNotes] = useState<JobMemoryNotes | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let open = true;
    invoke<JobMemoryNotes | null>("get_job_memory", { args: { job_id: job.id } })
      .then(n => { if (open) setNotes(n); }).catch(() => {});
    return () => { open = false; };
  }, [job.id]);
  const clear = async () => {
    try {
      await invoke("clear_job_memory", { args: { job_id: job.id } });
      setNotes(null);
      setProblem("");
    } catch (e) { setProblem(String(e)); }
  };
  const note = { display: "block", fontSize: 10, color: "var(--text-tertiary)" } as const;
  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", marginTop: 4, display: "flex", flexDirection: "column", gap: 8 }}>
      <label style={{ display: "flex", alignItems: "flex-start", gap: 6, fontSize: 12, cursor: "pointer",
        textTransform: "none", letterSpacing: "normal", fontWeight: 400, color: "var(--text)" }}>
        <input type="checkbox" checked={job.remember === true} style={{ accentColor: "var(--purple)", marginTop: 2 }}
          onChange={e => set({ remember: e.target.checked })} />
        <span>
          Remember between runs
          <span style={note}>
            Each run is told when the last one ran and how it ended, and can leave short notes for the next,
            so a daily job can report only what is new. A run that fails leaves the old notes as they were.
          </span>
        </span>
      </label>
      {notes && (
        <div style={{ borderTop: "1px solid var(--border)", paddingTop: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
            <span style={{ flex: 1 }}>Notes saved {relativeTime(notes.saved_at)}</span>
            <button type="button" className="btn" style={{ fontSize: 11, padding: "3px 8px" }} onClick={clear}>Clear memory</button>
          </div>
          <div style={{ marginTop: 6, maxHeight: 140, overflowY: "auto", whiteSpace: "pre-wrap", overflowWrap: "anywhere",
            fontSize: 11, color: "var(--text-secondary)" }}>{notes.text}</div>
        </div>
      )}
      {problem && <div style={{ color: "#f87171", fontSize: 11 }}>Could not clear the memory: {problem}</div>}
    </div>
  );
}

/** What a job may do that a chat would ask about first. A job can't ask, so it is settled here.
 *  Shown for every job: the switches used to sit in the free-form tool list, out of reach of jobs
 *  made of steps. */
export function JobPermissions({ job, set, usesPython, options }: {
  job: ScheduledJob; set: (patch: Partial<ScheduledJob>) => void; usesPython: boolean;
  options: { name: string; service?: string; asks?: string }[];
}) {
  const allowed = job.allowed_actions ?? [];
  const change = (v: AllowedAction[]) => set({ allowed_actions: v });
  const picked = allowed.flatMap(a => (a.kind === "tool" ? [a.tool] : []));
  // A picked tool the job no longer has stays listed, so it can be taken back.
  const tools = [...options, ...picked.filter(n => !options.some(o => o.name === n)).map(name => ({ name, service: undefined, asks: "not among this job's tools now" }))];
  const files = allowed.flatMap(a => (a.kind === "overwrite" ? [a.path] : []));
  const addFile = async () => {
    const path = await open({ title: "File this job may overwrite", multiple: false });
    if (typeof path === "string" && !files.includes(path)) change([...allowed, { kind: "overwrite", path }]);
  };
  const note = { display: "block", fontSize: 10, color: "var(--text-tertiary)" } as const;
  // `.field label` is a heading style (small capitals); these are sentences and exact tool names.
  const row = { display: "flex", alignItems: "flex-start", gap: 6, fontSize: 12, cursor: "pointer",
    textTransform: "none", letterSpacing: "normal", fontWeight: 400, color: "var(--text)" } as const;
  const box = { accentColor: "var(--purple)", marginTop: 2 } as const;
  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", marginTop: 4, display: "flex", flexDirection: "column", gap: 8 }}>
      {usesPython && (
        <label style={row}>
          <input type="checkbox" checked={job.allow_code_exec === true} style={box}
            onChange={e => set({ allow_code_exec: e.target.checked })} />
          <span>
            Allow this job to run code
            <span style={note}>
              Needed for run_python: the job runs Python written by the model with nobody watching.
            </span>
          </span>
        </label>
      )}
      <label style={row}>
        <input type="checkbox" checked={job.allow_changes === true} style={box}
          onChange={e => set({ allow_changes: e.target.checked })} />
        <span>
          Allow changes without asking
          <span style={note}>
            Everything a chat would ask about first: deleting, overwriting and moving files, and every
            request or tool that can change something. Off: only what you pick below.
          </span>
        </span>
      </label>
      {!job.allow_changes && (
        <div style={{ borderTop: "1px solid var(--border)", paddingTop: 8 }}>
          <div style={{ fontSize: 12 }}>
            Allow only these
            <span style={note}>The job still decides what to send, and to whom. Everything else is refused.</span>
          </div>
          {tools.length > 0 && (
            <div style={{ maxHeight: 180, overflowY: "auto", marginTop: 6, display: "flex", flexDirection: "column", gap: 4 }}>
              {tools.map(t => (
                <label key={t.name} style={row}>
                  <input type="checkbox" checked={picked.includes(t.name)} style={box}
                    onChange={e => change(e.target.checked ? [...allowed, { kind: "tool", tool: t.name }]
                      : allowed.filter(a => !(a.kind === "tool" && a.tool === t.name)))} />
                  <span><span style={{ fontFamily: "monospace", fontSize: 11 }}>{t.name}</span>
                    <span style={note}>{[t.service, t.asks].filter(Boolean).join(" · ")}</span></span>
                </label>
              ))}
            </div>
          )}
          {files.map(f => (
            <div key={f} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, marginTop: 6 }}>
              <span style={{ flexShrink: 0 }}>Overwrite:</span>
              <span style={{ flex: 1, fontFamily: "monospace", fontSize: 11, overflowWrap: "anywhere" }}>{f}</span>
              <button className="btn" aria-label={`Remove ${f}`} title="Remove"
                onClick={() => change(allowed.filter(a => !(a.kind === "overwrite" && a.path === f)))}>✕</button>
            </div>
          ))}
          <button className="btn" style={{ marginTop: 6 }} onClick={addFile}>+ File it may overwrite</button>
        </div>
      )}
    </div>
  );
}

/** Edit a job's finish conditions (harness item 16): what must be true when a run ends. */
export function FinishConditionsEditor({ value, onChange }: {
  value: FinishCondition[]; onChange: (v: FinishCondition[]) => void;
}) {
  const update = (i: number, c: FinishCondition) => onChange(value.map((x, j) => (j === i ? c : x)));
  const remove = (i: number) => onChange(value.filter((_, j) => j !== i));
  const hasReport = value.some(c => c.kind === "report_not_empty");
  const input = { fontFamily: "monospace", fontSize: 11 } as const;
  return (
    <div>
      {value.map((c, i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4, fontSize: 12 }}>
          {c.kind === "report_not_empty" ? (
            <span style={{ flex: 1 }}>The report is not empty</span>
          ) : (
            <>
              <span style={{ flexShrink: 0 }}>{c.kind === "file_written" ? "Written this run:" : "Rows in:"}</span>
              <input className="admin-input" style={{ ...input, flex: 1 }} aria-label="Condition file"
                value={c.path} placeholder="/path/to/file-{date}.csv"
                onChange={e => update(i, { ...c, path: e.target.value })} />
              {c.kind === "min_rows" && (
                <>
                  <span style={{ flexShrink: 0 }}>at least</span>
                  <input type="number" min={1} aria-label="Minimum data rows" style={{ width: 60 }}
                    value={c.rows}
                    onChange={e => update(i, { ...c, rows: Math.max(0, Math.floor(Number(e.target.value) || 0)) })} />
                </>
              )}
            </>
          )}
          <button className="btn" aria-label="Remove condition" title="Remove" onClick={() => remove(i)}>✕</button>
        </div>
      ))}
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 4 }}>
        <button className="btn" onClick={() => onChange([...value, { kind: "file_written", path: "" }])}>+ File is written</button>
        <button className="btn" onClick={() => onChange([...value, { kind: "min_rows", path: "", rows: 1 }])}>+ File has rows</button>
        {!hasReport && (
          <button className="btn" onClick={() => onChange([...value, { kind: "report_not_empty" }])}>+ Report is not empty</button>
        )}
      </div>
    </div>
  );
}

function nextRunLabel(job: ScheduledJob): string {
  if (!job.enabled) return "Disabled";
  const s = job.schedule;
  const now = new Date();
  if (s.type === "Manual") return "Manual only";
  if (s.type === "Interval") {
    if (!job.last_run_at) return "Within 30 seconds";
    const next = new Date(new Date(job.last_run_at).getTime() + (s.hours ?? 1) * 3600_000);
    return next <= now ? "Due now" : `Next: ${next.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
  }
  if (s.type === "Daily" || s.type === "Weekly") {
    const h = pad(s.hour ?? 0), m = pad(s.minute ?? 0);
    const prev = prevOccurrence(s, now);
    // Mirrors is_due in jobs.rs: outstanding when nothing has run since the last slot.
    const baseline = new Date(job.last_run_at ?? job.created_at);
    if (prev && baseline < prev) {
      if (job.catch_up === false) {
        return now.getTime() - prev.getTime() < 2 * 60_000 ? "Running soon…" : "Missed";
      }
      return "Due now";
    }
    const next = prev ? new Date(prev) : now;
    next.setDate(next.getDate() + (s.type === "Weekly" ? 7 : 1));
    if (s.type === "Weekly") {
      const days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"];
      return `Next: ${days[s.weekday ?? 0]} ${h}:${m}`;
    }
    return `Next: ${next.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" })} ${h}:${m}`;
  }
  return "";
}


function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    month: "short", day: "numeric",
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

// ── Props ─────────────────────────────────────────────────────────────────────

interface Props {
  models: string[];
  profiles: Profile[];
  activeProfileId: string | null;
  globalOpenapiSpecs: import("./AdminPanel").StoredOpenAPISpec[];
  globalMcpServers: import("./AdminPanel").StoredMCPServer[];
  globalEnabledTools: Record<string, boolean>;
  globalAllowedDirs: string[];
  globalFullDiskAccess?: boolean;
  globalWebReaderFallback?: boolean;
  /** For the limits set for a job's model. */
  servers?: ServerConfig[];
  onClose: () => void;
}

// ── Main component ────────────────────────────────────────────────────────────

export function JobsPanel({ models, profiles, activeProfileId, globalOpenapiSpecs, globalMcpServers, globalEnabledTools, globalAllowedDirs, globalFullDiskAccess = false, globalWebReaderFallback = false, servers = [], onClose }: Props) {
  const [tab, setTab]               = useState<"jobs" | "history">("jobs");
  const [jobs, setJobs]             = useState<ScheduledJob[]>([]);
  const [runs, setRuns]             = useState<JobRun[]>([]);
  const [editingJob, setEditingJob] = useState<ScheduledJob | null>(null);
  const [runningIds, setRunningIds] = useState<Set<string>>(new Set());
  const [filterJobId, setFilterJobId] = useState<string | null>(null);
  const [error, setError]           = useState("");
  const [designWarnings, setDesignWarnings] = useState<string[]>([]);

  useEffect(() => {
    invoke<ScheduledJob[]>("get_jobs").then(setJobs).catch(() => {});
    invoke<JobRun[]>("get_job_runs", { jobId: null }).then(setRuns).catch(() => {});

    // Listen for job completions — updates history and clears running state
    // regardless of whether this panel is open or was closed mid-run.
    const unlisten = listen<JobRun>("job-run-done", e => {
      const run = e.payload;
      setRuns(prev => prev.some(r => r.id === run.id) ? prev : [run, ...prev]);
      setRunningIds(prev => { const s = new Set(prev); s.delete(run.job_id); return s; });
      // Refresh job list to pick up updated last_run_at
      invoke<ScheduledJob[]>("get_jobs").then(setJobs).catch(() => {});
    });
    return () => { unlisten.then(f => f()); };
  }, []);

  const saveJob = async (job: ScheduledJob) => {
    try {
      await invoke("save_job", { job: jobForSaving(job) });
      setJobs(prev => {
        const idx = prev.findIndex(j => j.id === job.id);
        return idx >= 0 ? prev.map(j => j.id === job.id ? job : j) : [...prev, job];
      });
      setEditingJob(null);
    } catch (e) {
      setError(String(e));
    }
  };

  const deleteJob = async (id: string) => {
    await invoke("delete_job", { id });
    setJobs(prev => prev.filter(j => j.id !== id));
  };

  // Draft a job from a plain-English goal. When `dryRun` is false, open it in the normal
  // form for review. When true, save it (disabled) and run it once so the user can see the
  // real artifact before enabling the schedule. The backend never enables anything itself.
  const designJob = async (goal: string, model: string, dryRun: boolean) => {
    const tool_catalog = jobStepTools(await loadBuiltinTools()).map(t => ({ name: t.name, description: t.label }));
    const ap = profiles.find(p => p.id === activeProfileId) ?? null;
    const res = await invoke<{ job: ScheduledJob; warnings: string[] }>("draft_job_from_goal", {
      args: {
        goal, model,
        allowed_dirs: globalAllowedDirs,
        tool_catalog,
        profile_id: ap?.id ?? null,
        profile_name: ap?.name ?? null,
      },
    });
    setDesignWarnings(res.warnings);

    if (!dryRun) {
      setEditingJob(res.job);
      return;
    }

    // Persist disabled, then dry-run and show the result in Run History.
    const job = res.job;
    await invoke("save_job", { job: jobForSaving(job) });
    setJobs(prev => [...prev, job]);
    setFilterJobId(job.id);
    setTab("history");
    runNow(job.id);
  };

  // Fire-and-forget — the job runs in Rust until completion.
  // Closing the panel NEVER interrupts it; result arrives via job-run-done event.
  const runNow = (id: string) => {
    setRunningIds(prev => new Set([...prev, id]));
    setError("");
    invoke("run_job_now", { id }).catch((e: unknown) => {
      setError(String(e));
      setRunningIds(prev => { const s = new Set(prev); s.delete(id); return s; });
    });
  };

  const clearRuns = async () => {
    await invoke("clear_job_runs", { jobId: filterJobId ?? null });
    setRuns(filterJobId ? runs.filter(r => r.job_id !== filterJobId) : []);
  };

  const deleteRun = async (id: string) => {
    try {
      await invoke("delete_job_run", { args: { id } });
      setRuns(prev => prev.filter(r => r.id !== id));
    } catch (e) { setError(String(e)); }
  };

  const filteredRuns = filterJobId ? runs.filter(r => r.job_id === filterJobId) : runs;

  return (
    <div className="jobs-page">

      {/* Page header — back button + title + running indicator */}
      <div className="jobs-page-header">
        <button className="btn icon-only" onClick={onClose} title="Back to chat"
          style={{ marginRight: 4 }}>
          ← Chat
        </button>
        <span className="jobs-page-title">
          Scheduled Jobs
          {runningIds.size > 0 && (
            <span style={{ fontSize: 11, color: "var(--accent)", marginLeft: 8, fontWeight: 400 }}>
              · {runningIds.size} running…
            </span>
          )}
        </span>
        {/* Tabs sit in the header row on the right */}
        <div className="jobs-page-tabs">
          <button className={`admin-tab ${tab === "jobs" ? "active" : ""}`} onClick={() => setTab("jobs")}>
            Scheduled Jobs
            {jobs.length > 0 && <span className="tab-count">{jobs.length}</span>}
          </button>
          <button className={`admin-tab ${tab === "history" ? "active" : ""}`} onClick={() => setTab("history")}>
            Run History
            {runs.length > 0 && <span className="tab-count">{runs.length}</span>}
          </button>
        </div>
      </div>
      <div className="admin-divider" />

      {/* AI-designer review notes — shown over the pre-filled form (or the dry-run result) */}
      {designWarnings.length > 0 && (
        <div style={{ margin: "8px 16px", padding: "8px 12px", borderRadius: 8,
          background: "rgba(245,158,11,0.12)", border: "1px solid rgba(245,158,11,0.35)", fontSize: 12 }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>⚠ Review before saving</div>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {designWarnings.map((w, i) => <li key={i} style={{ marginBottom: 2 }}>{w}</li>)}
          </ul>
        </div>
      )}

      {/* Content — fills remaining height */}
      <div className="jobs-page-content">
        {tab === "jobs" && (
          <JobsTab
            jobs={jobs}
            models={models}
            profiles={profiles}
            globalOpenapiSpecs={globalOpenapiSpecs}
            globalMcpServers={globalMcpServers}
            globalEnabledTools={globalEnabledTools}
            globalAllowedDirs={globalAllowedDirs}
            globalFullDiskAccess={globalFullDiskAccess}
            globalWebReaderFallback={globalWebReaderFallback}
            servers={servers}
            activeProfileId={activeProfileId}
            editingJob={editingJob}
            runningIds={runningIds}
            error={error}
            onEdit={j => { setDesignWarnings([]); setEditingJob(j); }}
            onSave={saveJob}
            onCancel={() => { setDesignWarnings([]); setEditingJob(null); }}
            onDelete={deleteJob}
            onRunNow={runNow}
            onDesign={designJob}
            onNew={() => {
              setDesignWarnings([]);
              const ap = profiles.find(p => p.id === activeProfileId) ?? null;
              setEditingJob(blankJob(ap ?? null));
            }}
            onToggle={j => saveJob({ ...j, enabled: !j.enabled })}
          />
        )}
        {tab === "history" && (
          <HistoryTab
            runs={filteredRuns}
            allRuns={runs}
            jobs={jobs}
            filterJobId={filterJobId}
            onFilterChange={setFilterJobId}
            onClear={clearRuns}
            onDeleteRun={deleteRun}
          />
        )}
      </div>

    </div>
  );
}

// ── Jobs tab ──────────────────────────────────────────────────────────────────

function JobsTab({ jobs, models, profiles, globalOpenapiSpecs, globalMcpServers, globalEnabledTools, globalAllowedDirs, globalFullDiskAccess, globalWebReaderFallback, servers, activeProfileId, editingJob, runningIds, error, onEdit, onSave, onCancel, onDelete, onRunNow, onDesign, onNew, onToggle }: {
  jobs: ScheduledJob[];
  models: string[];
  profiles: Profile[];
  globalOpenapiSpecs: import("./AdminPanel").StoredOpenAPISpec[];
  globalMcpServers: import("./AdminPanel").StoredMCPServer[];
  globalEnabledTools: Record<string, boolean>;
  globalAllowedDirs: string[];
  globalFullDiskAccess: boolean;
  globalWebReaderFallback: boolean;
  servers: ServerConfig[];
  activeProfileId: string | null;
  editingJob: ScheduledJob | null;
  runningIds: Set<string>;
  error: string;
  onEdit: (j: ScheduledJob) => void;
  onSave: (j: ScheduledJob) => void;
  onCancel: () => void;
  onDelete: (id: string) => void;
  onRunNow: (id: string) => void;
  onDesign: (goal: string, model: string, dryRun: boolean) => Promise<void>;
  onNew: () => void;
  onToggle: (j: ScheduledJob) => void;
}) {
  const [designOpen, setDesignOpen] = useState(false);
  const [goal, setGoal] = useState("");
  const activeModel = profiles.find(p => p.id === activeProfileId)?.model || models[0] || "";
  const [designModel, setDesignModel] = useState(activeModel);
  const [designBusy, setDesignBusy] = useState(false);
  const [designErr, setDesignErr] = useState("");

  const runDesign = async (dryRun: boolean) => {
    if (!goal.trim() || !designModel) return;
    setDesignBusy(true);
    setDesignErr("");
    try {
      // On success: opens the pre-filled form, or (dryRun) saves disabled + runs + shows history.
      await onDesign(goal.trim(), designModel, dryRun);
    } catch (e) {
      setDesignErr(String(e));
    } finally {
      setDesignBusy(false);
    }
  };

  if (editingJob) {
    return (
      <div style={{ flex: 1, display: "flex", flexDirection: "column", minHeight: 0, overflow: "hidden" }}>
        <JobForm job={editingJob} models={models} profiles={profiles}
          globalOpenapiSpecs={globalOpenapiSpecs} globalMcpServers={globalMcpServers}
          globalEnabledTools={globalEnabledTools} globalAllowedDirs={globalAllowedDirs}
          globalFullDiskAccess={globalFullDiskAccess}
            globalWebReaderFallback={globalWebReaderFallback}
            servers={servers}
          onSave={onSave} onCancel={onCancel} error={error} />
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", overflow: "hidden" }}>
      <div style={{ flex: 1, overflowY: "auto" }}>
        {jobs.length === 0 && (
          <div className="admin-empty">No scheduled jobs yet. Create one to run prompts automatically.</div>
        )}
        {jobs.map(job => (
          <div key={job.id} className="job-row">
            {/* Enable toggle */}
            <input
              type="checkbox"
              checked={job.enabled}
              onChange={() => onToggle(job)}
              style={{ accentColor: "var(--accent)", flexShrink: 0 }}
            />
            {/* Info */}
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="job-row-name">{job.name}</div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 2 }}>
                <span className="job-schedule-pill">{scheduleLabel(job.schedule)}</span>
                {job.profile_name && (
                  <span style={{ fontSize: 10, padding: "1px 6px", borderRadius: 8, background: "var(--surface2)", color: "var(--text-secondary)" }}>
                    {job.profile_name}
                  </span>
                )}
                <span style={{ fontSize: 10, color: "var(--text-tertiary)" }}>
                  {job.last_run_at ? `Last run ${relativeTime(job.last_run_at)}` : "Never run"}
                </span>
                <span style={{ fontSize: 10, color: "var(--accent)", fontWeight: 500 }}>
                  {nextRunLabel(job)}
                </span>
                {job.profile_context && (() => {
                  const stale = Date.now() - new Date(job.profile_context!.snapshot_at).getTime() > 7 * 86400_000;
                  return stale ? (
                    <span title="Profile may have changed. Edit job to refresh snapshot." style={{ fontSize: 10, color: "#f59e0b", cursor: "help" }}>⚠ stale</span>
                  ) : null;
                })()}
              </div>
            </div>
            {/* Actions */}
            <button className="btn" style={{ fontSize: 11, padding: "3px 8px" }} onClick={() => onEdit(job)}>Edit</button>
            <button
              className="btn"
              style={{ fontSize: 11, padding: "3px 8px", minWidth: 60 }}
              onClick={() => onRunNow(job.id)}
              disabled={runningIds.has(job.id)}
            >
              {runningIds.has(job.id) ? "…" : "▶ Run"}
            </button>
            <button className="icon-btn danger" onClick={() => onDelete(job.id)}>✕</button>
          </div>
        ))}
        {error && <div style={{ padding: "8px 16px", color: "#f87171", fontSize: 12 }}>{error}</div>}
      </div>
      {/* Footer */}
      <div style={{ padding: 12, borderTop: "1px solid var(--border)" }}>
        {designOpen && (
          <div style={{ marginBottom: 8, padding: 10, borderRadius: 10, background: "var(--surface2)", border: "1px solid var(--border)" }}>
            <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 6 }}>Describe what you want, and LexiChat will draft the job for you.</div>
            <textarea
              className="admin-input"
              rows={3}
              value={goal}
              onChange={e => setGoal(e.target.value)}
              placeholder="e.g. Every weekday at 7am, brief me on UK energy policy from gov.uk and Hansard, skip anything you already covered, and save it as a PDF in ~/Briefings."
              style={{ width: "100%", resize: "vertical", fontSize: 12 }}
            />
            <div style={{ marginTop: 6 }}>
              <select className="admin-input" value={designModel} onChange={e => setDesignModel(e.target.value)}
                style={{ width: "100%", fontSize: 11 }}>
                {models.map(m => <option key={m} value={m}>{m}</option>)}
              </select>
            </div>
            <div style={{ display: "flex", gap: 6, alignItems: "center", marginTop: 6 }}>
              <button className="btn" style={{ flex: 1, fontSize: 11 }} disabled={designBusy || !goal.trim() || !designModel}
                onClick={() => runDesign(false)}>
                {designBusy ? "Drafting…" : "✨ Draft it"}
              </button>
              <button className="btn primary" style={{ flex: 1, fontSize: 11 }} disabled={designBusy || !goal.trim() || !designModel}
                onClick={() => runDesign(true)}>
                {designBusy ? "Working…" : "Draft & dry-run"}
              </button>
            </div>
            {designErr && <div style={{ color: "#f87171", fontSize: 11, marginTop: 6 }}>{designErr}</div>}
            <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 6 }}>
              Both leave the job <strong>disabled</strong> — it won't run on a schedule until you enable it.
              "Draft &amp; dry-run" saves it and runs it once now so you can see the result.
            </div>
          </div>
        )}
        <div style={{ display: "flex", gap: 8 }}>
          <button className="btn" style={{ flex: 1, fontSize: 12 }}
            onClick={() => { setDesignErr(""); setDesignOpen(o => !o); }}>
            {designOpen ? "Close" : "✨ Design with AI"}
          </button>
          <button className="btn primary" style={{ flex: 1, fontSize: 12 }} onClick={onNew}>
            + New Job
          </button>
        </div>
        <p style={{ fontSize: 10, color: "var(--text-tertiary)", textAlign: "center", margin: "6px 0 0" }}>
          Jobs run while this app is open.
        </p>
      </div>
    </div>
  );
}

// ── Step Builder ──────────────────────────────────────────────────────────────

function StepBuilder({ steps, onChange, toolOptions, fixedToolOptions, toolsLoading, allowCodeExec, onProblemsChange }: {
  steps: JobStep[];
  onChange: (steps: JobStep[]) => void;
  toolOptions: ToolOption[];
  /** The tools a fixed step may call: the ones this job can run. Empty while they load. */
  fixedToolOptions: ToolOption[];
  toolsLoading: boolean;
  allowCodeExec: boolean;
  /** How many fixed steps have a problem: the job can't be saved until there are none. */
  onProblemsChange: (count: number) => void;
}) {
  const [previewOpen, setPreviewOpen] = useState(false);
  const [diagramOpen, setDiagramOpen] = useState(true);
  const [searchState, setSearchState] = useState<Record<string, string>>({});
  const [dropdownOpen, setDropdownOpen] = useState<string | null>(null);
  // A fixed step's arguments as typed: kept here while they aren't a JSON object yet.
  const [argsText, setArgsText] = useState<Record<string, string>>({});
  const textOf = (step: JobStep) => argsText[step.id] ?? JSON.stringify(step.tool_args ?? {}, null, 2);
  const available = fixedToolOptions.length ? new Set(fixedToolOptions.map(t => t.name)) : null;
  const hasOutput = stepsWithOutput(steps);
  const problems: Record<string, string> = {};
  steps.forEach((step, i) => {
    // A tool step's tool must be one the job can run: the model is offered no other.
    if (step.step_type === "tool" && step.tool_name && available && !available.has(step.tool_name)) {
      problems[step.id] = `${step.tool_name} is not available to this job: it isn't in the job's profile. Pick another tool.`;
      return;
    }
    // A text step with nothing in it would still be sent to the model.
    if (step.step_type === "text" && !(step.instruction ?? "").trim()) {
      problems[step.id] = `Step ${i + 1} has no instruction yet: write one, or delete the step.`;
      return;
    }
    if (!isFixedStep(step)) return;
    const problem = fixedStepProblem(steps, i, textOf(step), { available, allowCodeExec,
      schema: fixedToolOptions.find(t => t.name === step.tool_name)?.schema });
    if (problem) problems[step.id] = problem;
  });
  const problemCount = Object.keys(problems).length;
  useEffect(() => { onProblemsChange(problemCount); }, [problemCount, onProblemsChange]);
  const editArgs = (id: string, text: string) => {
    setArgsText(prev => ({ ...prev, [id]: text }));
    try {
      const parsed = JSON.parse(text);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) updateStep(id, { tool_args: parsed });
    } catch { /* shown as a problem until it parses */ }
  };
  const forgetArgs = (id: string) => setArgsText(prev => { const next = { ...prev }; delete next[id]; return next; });

  const addStep = () => onChange([...steps, { id: uid(), step_type: "text", instruction: "", tool_name: undefined, tool_hint: undefined }]);
  const deleteStep = (id: string) => onChange(steps.filter(s => s.id !== id));
  const updateStep = (id: string, patch: Partial<JobStep>) => onChange(steps.map(s => s.id === id ? { ...s, ...patch } : s));
  const moveStep = (i: number, dir: -1 | 1) => {
    const j = i + dir;
    if (j < 0 || j >= steps.length) return;
    const c = [...steps]; [c[i], c[j]] = [c[j], c[i]]; onChange(c);
  };

  // Group filtered options for display
  const getGroups = (id: string, options: ToolOption[]) => {
    const q = (searchState[id] ?? "").toLowerCase();
    const filtered = q
      ? options.filter(t => t.name.toLowerCase().includes(q) || (t.service ?? "").toLowerCase().includes(q) || t.description.toLowerCase().includes(q))
      : options;
    const groups: Record<string, ToolOption[]> = {};
    for (const t of filtered) {
      const key = t.category === "builtin" ? "Built-in" : (t.service ?? t.category);
      (groups[key] ??= []).push(t);
    }
    return groups;
  };

  return (
    <div className="step-builder">
      {steps.length === 0 && (
        <div className="step-builder-empty">No steps yet — add one below to build your job.</div>
      )}

      {steps.map((step, i) => {
        const fixed = isFixedStep(step);
        const groups = getGroups(step.id, fixed ? fixedToolOptions : toolOptions);
        const isOpen = dropdownOpen === step.id;

        return (
          <div key={step.id} className="step-row">
            <div className="step-row-left">
              <span className="step-num-badge">{i + 1}</span>
              <div className="step-move-buttons">
                <button className="step-move-btn" onClick={() => moveStep(i, -1)} disabled={i === 0}>▲</button>
                <button className="step-move-btn" onClick={() => moveStep(i, 1)} disabled={i === steps.length - 1}>▼</button>
              </div>
            </div>

            <div className="step-row-body">
              {/* Type + delete row */}
              <div className="step-type-row">
                <label className={`step-type-chip${step.step_type === "text" ? " active" : ""}`}>
                  <input type="radio" name={`t-${step.id}`} checked={step.step_type === "text"}
                    onChange={() => { forgetArgs(step.id); updateStep(step.id, { step_type: "text", tool_name: undefined, tool_hint: undefined, tool_args: undefined }); }} />
                  Text instruction
                </label>
                <label className={`step-type-chip${step.step_type === "tool" ? " active" : ""}`}>
                  <input type="radio" name={`t-${step.id}`} checked={step.step_type === "tool"}
                    onChange={() => { forgetArgs(step.id); updateStep(step.id, { step_type: "tool", tool_args: undefined }); }} />
                  Tool call
                </label>
                <label className={`step-type-chip${fixed ? " active" : ""}`}
                  title="LexiChat makes this call itself, with these exact arguments: no model involved">
                  <input type="radio" name={`t-${step.id}`} checked={fixed}
                    onChange={() => updateStep(step.id, { step_type: "fixed", tool_hint: undefined, tool_args: step.tool_args ?? {} })} />
                  Fixed call (no model)
                </label>
                <button className="step-delete-btn" onClick={() => deleteStep(step.id)}>✕</button>
              </div>

              {/* Tool selector */}
              {(step.step_type === "tool" || fixed) && (
                <div className="step-tool-select" style={{ position: "relative" }}>
                  <div className="step-tool-search-wrap">
                    <input
                      className="admin-input step-tool-search"
                      placeholder={toolsLoading ? "Loading tools…" : "Search tools…"}
                      value={searchState[step.id] ?? ""}
                      onFocus={() => setDropdownOpen(step.id)}
                      // Close on click-away/tab-out. Options use onMouseDown+preventDefault, so
                      // picking one doesn't blur first — selection still registers.
                      onBlur={() => setDropdownOpen(null)}
                      onKeyDown={e => { if (e.key === "Escape") { setDropdownOpen(null); e.currentTarget.blur(); } }}
                      onChange={e => setSearchState(prev => ({ ...prev, [step.id]: e.target.value }))}
                    />
                    {step.tool_name && (
                      <span className="step-tool-selected-name">{step.tool_name}</span>
                    )}
                  </div>
                  {isOpen && (
                    <div className="step-tool-dropdown">
                      {Object.entries(groups).map(([group, opts]) => (
                        <div key={group}>
                          <div className="step-tool-group-label">{group}</div>
                          {opts.map(opt => (
                            <button key={opt.name} className="step-tool-option"
                              onMouseDown={e => { e.preventDefault();
                                updateStep(step.id, { tool_name: opt.name });
                                setSearchState(prev => ({ ...prev, [step.id]: "" }));
                                setDropdownOpen(null);
                              }}>
                              <span className="step-tool-option-name">{opt.name}</span>
                              {opt.description && <span className="step-tool-option-desc">{opt.description.slice(0, 70)}{opt.description.length > 70 ? "…" : ""}</span>}
                            </button>
                          ))}
                        </div>
                      ))}
                      {Object.keys(groups).length === 0 && (
                        <div className="step-tool-empty">No matching tools</div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* Arg hints */}
              {step.step_type === "tool" && (
                <textarea className="admin-input step-hint-area"
                  value={step.tool_hint ?? ""}
                  onChange={e => updateStep(step.id, { tool_hint: e.target.value || undefined })}
                  placeholder={"Argument hints, one per line:\nsearch_query: cat:cs.AI AND all:transformer\nmax_results: 5"}
                  rows={4}
                  style={{ resize: "vertical" }}
                />
              )}

              {/* A fixed step's arguments, exactly as they will be sent */}
              {fixed && (
                <>
                  <textarea className="admin-input step-hint-area" aria-label={`Arguments for step ${i + 1} (JSON)`}
                    value={textOf(step)} onChange={e => editArgs(step.id, e.target.value)}
                    placeholder={'{"path": "/Users/me/Briefings/{{today}}.md", "content": "{{step2}}"}'}
                    rows={4} spellCheck={false} style={{ resize: "vertical", fontFamily: "var(--font-mono, monospace)" }} />
                  <div role="note" aria-label={`Placeholders for step ${i + 1}`} style={{ fontSize: 10, color: "var(--text-tertiary)", lineHeight: 1.6 }}>
                    Placeholders: {DATE_PLACEHOLDERS.map(d => <code key={d} style={{ marginRight: 4 }}>{`{{${d}}}`}</code>)}
                    {hasOutput.slice(0, i).some(Boolean)
                      ? <> · earlier output: {hasOutput.slice(0, i).map((has, k) => has &&
                          <code key={k} style={{ marginRight: 4 }}>{`{{step${k + 1}}}`}</code>)} (add .json.name to read one value from JSON output)</>
                      : <> · no earlier step has an output yet</>}
                  </div>
                </>
              )}

              {problems[step.id] && <div role="alert" className="step-error" style={{ fontSize: 11, color: "var(--danger, #c0392b)" }}>{problems[step.id]}</div>}

              {/* Instruction */}
              <textarea className="admin-input step-instruction-area"
                value={step.instruction ?? ""}
                onChange={e => updateStep(step.id, { instruction: e.target.value || undefined })}
                placeholder={fixed ? "A label for this step (optional; the model never sees it)"
                  : step.step_type === "tool"
                  ? "Context for this step (e.g. extract the headline and article URL)"
                  : "Instruction for the LLM (e.g. Write a report using the information gathered above)"}
                rows={2}
                onClick={() => setDropdownOpen(null)}
              />
            </div>
          </div>
        );
      })}

      <button className="btn step-add-btn" onClick={addStep}>+ Add step</button>

      {steps.length > 0 && (
        <div className="step-preview-section">
          <button className="job-trace-toggle" onClick={() => setDiagramOpen(o => !o)} aria-expanded={diagramOpen}>
            <span style={{ fontSize: 11, fontWeight: 600 }}>How this job runs</span>
            <span style={{ marginLeft: "auto", fontSize: 10, opacity: 0.4 }}>{diagramOpen ? "▲" : "▼"}</span>
          </button>
          {diagramOpen && <div style={{ marginTop: 6 }}><StepFlow steps={steps} available={available} /></div>}
        </div>
      )}

      {steps.length > 0 && (
        <div className="step-preview-section">
          <button className="job-trace-toggle" onClick={() => setPreviewOpen(o => !o)}>
            <span style={{ fontSize: 11, fontWeight: 600 }}>Preview compiled prompt</span>
            <span style={{ marginLeft: "auto", fontSize: 10, opacity: 0.4 }}>{previewOpen ? "▲" : "▼"}</span>
          </button>
          {previewOpen && <pre className="step-preview-pre">{compileStepsPreview(steps)}</pre>}
        </div>
      )}
    </div>
  );
}

// ── Job form ──────────────────────────────────────────────────────────────────

function ToolSection({ title, defaultOpen = false, children }: { title: string; defaultOpen?: boolean; children: React.ReactNode }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div style={{ borderTop: "1px solid var(--border-light)", marginTop: 6 }}>
      <button className="job-trace-toggle" onClick={() => setOpen(o => !o)}>
        <span style={{ fontSize: 11, fontWeight: 600 }}>{title}</span>
        <span style={{ marginLeft: "auto", fontSize: 10, opacity: 0.4 }}>{open ? "▲" : "▼"}</span>
      </button>
      {open && <div style={{ paddingLeft: 4, paddingTop: 4 }}>{children}</div>}
    </div>
  );
}

function MCPServerToolToggle({ srv, checked, disabledTools, onToggleServer, onToggleTool }: {
  srv: StoredMCPServer; checked: boolean; disabledTools: string[];
  onToggleServer: (c: boolean) => void; onToggleTool: (name: string, enabled: boolean) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const toolNames = Object.keys(srv.enabledTools ?? {});
  return (
    <div style={{ marginBottom: 4 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <input type="checkbox" checked={checked} onChange={e => onToggleServer(e.target.checked)} style={{ accentColor: "var(--purple)" }} />
        <span style={{ fontSize: 12, fontWeight: 600, flex: 1 }}>🖧 {srv.name}</span>
        {checked && toolNames.length > 0 && (
          <button style={{ fontSize: 10, background: "none", border: "none", color: "var(--text-tertiary)", cursor: "pointer" }}
            onClick={() => setExpanded(o => !o)}>
            {toolNames.length} tools {expanded ? "▲" : "▼"}
          </button>
        )}
      </div>
      {checked && expanded && toolNames.map(name => (
        <label key={name} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, paddingLeft: 20, cursor: "pointer", marginTop: 2 }}>
          <input type="checkbox" checked={!disabledTools.includes(name)}
            onChange={e => onToggleTool(name, e.target.checked)} style={{ accentColor: "var(--purple)" }} />
          <span style={{ fontFamily: "monospace" }}>{name}</span>
        </label>
      ))}
    </div>
  );
}

export function JobForm({ job: initial, models, profiles, globalOpenapiSpecs, globalMcpServers, globalEnabledTools, globalAllowedDirs, globalFullDiskAccess, globalWebReaderFallback, servers, onSave, onCancel, error }: {
  job: ScheduledJob; models: string[]; profiles: Profile[];
  globalOpenapiSpecs: import("./AdminPanel").StoredOpenAPISpec[];
  globalMcpServers: import("./AdminPanel").StoredMCPServer[];
  globalEnabledTools: Record<string, boolean>;
  globalAllowedDirs: string[];
  globalFullDiskAccess: boolean;
  globalWebReaderFallback: boolean;
  servers: ServerConfig[];
  onSave: (j: ScheduledJob) => void; onCancel: () => void;
  /** A rejected save. The form stays open on failure, and this is the only branch rendered
   *  then — without it the Save button just appears to do nothing. */
  error?: string;
}) {
  const builtinTools = useBuiltinTools();
  const [job, setJob] = useState<ScheduledJob>({ ...initial, model: initial.model || models[0] || "", steps: initial.steps ?? [] });
  const set = (patch: Partial<ScheduledJob>) => setJob(j => ({ ...j, ...patch }));
  const setSched = (patch: Partial<JobSchedule>) => set({ schedule: { ...job.schedule, ...patch } });

  // Changing the schedule TYPE must produce a complete variant, not a merge. Rust's JobSchedule is
  // an internally-tagged enum, so Weekly without `weekday` (or Daily without `hour`) fails to
  // deserialize and save_job rejects the whole job — which looked like a dead Save button.
  // The number inputs' `?? 9` fallbacks only affect what is displayed; they never reach state
  // until the field is edited, so the defaults have to be written here.
  const setSchedType = (type: JobSchedule["type"]) => {
    const p = job.schedule;
    const next: JobSchedule =
      type === "Daily"    ? { type, hour: p.hour ?? 9, minute: p.minute ?? 0 }
    : type === "Weekly"   ? { type, weekday: p.weekday ?? 0, hour: p.hour ?? 9, minute: p.minute ?? 0 }
    : type === "Interval" ? { type, hours: p.hours ?? 4 }
    :                       { type };
    set({ schedule: next });
  };

  // Step builder mode — auto-detect from initial data
  const [promptMode, setPromptMode] = useState<"freeform" | "steps">(
    // Default to steps for new jobs; existing jobs with a prompt but no steps stay freeform
    initial.steps?.length ? "steps" : (initial.prompt ? "freeform" : "steps")
  );

  // Tool discovery for step builder
  const [toolOptions, setToolOptions] = useState<ToolOption[]>([]);
  const [toolsLoading, setToolsLoading] = useState(false);

  const selectedProfile = profiles.find(p => p.id === job.profile_id) ?? null;
  const modelLimits = limitsFor(servers, selectedProfile?.model === job.model ? selectedProfile.serverId : undefined, job.model);

  // When no profile is selected, show all registry tools; when a profile is selected, show its enabled subset
  const effectiveOpenAPI  = selectedProfile
    ? globalOpenapiSpecs.filter(s => s.enabled !== false && selectedProfile.enabledOpenapiSpecIds.includes(s.id))
    : globalOpenapiSpecs.filter(s => s.enabled !== false);
  const effectiveMcp      = selectedProfile
    ? globalMcpServers.filter(s => selectedProfile.enabledMcpServerIds.includes(s.id))
    : globalMcpServers;
  const effectiveBuiltins = selectedProfile ? (selectedProfile.enabledTools ?? {}) : globalEnabledTools;
  void !selectedProfile; // isGlobal — no longer directly used in JSX

  const loadToolOptions = async () => {
    setToolsLoading(true);
    try {
      // Registry is the single source of truth — no need to aggregate across profiles
      const allSpecs = globalOpenapiSpecs.filter(s => s.enabled !== false);
      const allMcp   = globalMcpServers;

      // Parse OpenAPI tools via the stateless command (no AppState mutation)
      const specs: SpecInfoLocal[] = allSpecs.length > 0
        ? await invoke<SpecInfoLocal[]>("get_spec_tools", { specs: allSpecs })
        : [];

      // MCP tools: merge stored tool names (from enabledTools map) with any
      // live tool lists from currently connected servers
      const connectedMcp = await invoke<MCPServerInfoLocal[]>("list_mcp_servers").catch(() => [] as MCPServerInfoLocal[]);
      const connectedById = new Map(connectedMcp.map(s => [s.id, s]));

      const mcpTools: MCPServerInfoLocal[] = allMcp.map(srv => {
        const live = connectedById.get(srv.id);
        // Prefer live tool list (has descriptions); fall back to stored enabledTools keys
        if (live && live.tools.length > 0) return live;
        return {
          id: srv.id, name: srv.name, connected: false,
          tools: Object.keys(srv.enabledTools ?? {}).map(name => ({ name, description: "" })),
        };
      });

      setToolOptions(buildToolOptions(jobStepTools(await loadBuiltinTools()), specs,
        new Map(allSpecs.map(s => [s.id, s.read_only_paths ?? []])), mcpTools));
    } catch { /* ignore */ }
    setToolsLoading(false);
  };

  useEffect(() => { loadToolOptions(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Seed tool selections from the current profile's effective tools.
  // Always start from the full current profile list so newly-added specs/servers
  // are included by default — the old snapshot IDs might be a stale subset.
  const seedSpecIds  = () => effectiveOpenAPI.map(s => s.id);
  const seedMcpIds   = () => effectiveMcp.map(s => s.id);
  const seedDisabled = () => job.profile_context?.disabled_mcp_tools ?? effectiveMcp.flatMap(srv => Object.entries(srv.enabledTools ?? {}).filter(([,en]) => !en).map(([n]) => n));

  const [selSpecIds,  setSelSpecIds]  = useState<string[]>(seedSpecIds);
  const [selMcpIds,   setSelMcpIds]   = useState<string[]>(seedMcpIds);
  const [disabledMcp, setDisabledMcp] = useState<string[]>(seedDisabled);

  const toggleTool = (name: string) => {
    const has = job.enabled_builtin_tools.includes(name);
    set({ enabled_builtin_tools: has ? job.enabled_builtin_tools.filter(t => t !== name) : [...job.enabled_builtin_tools, name] });
  };

  const refreshSnapshot = (p: Profile | null) => {
    const specs = p
      ? globalOpenapiSpecs.filter(s => s.enabled !== false && p.enabledOpenapiSpecIds.includes(s.id))
      : globalOpenapiSpecs.filter(s => s.enabled !== false);
    const mcps = p
      ? globalMcpServers.filter(s => p.enabledMcpServerIds.includes(s.id))
      : globalMcpServers;
    setSelSpecIds(specs.map(s => s.id));
    setSelMcpIds(mcps.map(s => s.id));
    setDisabledMcp(mcps.flatMap(srv => Object.entries(srv.enabledTools ?? {}).filter(([,en]) => !en).map(([n]) => n)));
  };

  const pickOutputFile = async () => {
    const ext = job.output_file?.split(".").pop() ?? "txt";
    const filters = ext === "docx" ? [{ name: "Word", extensions: ["docx"] }] : ext === "pdf" ? [{ name: "PDF", extensions: ["pdf"] }] : [{ name: "Text / Markdown", extensions: ["txt", "md"] }];
    const path = await save({ title: "Job output file", filters });
    if (path) set({ output_file: path });
  };

  // Fixed steps with a problem (bad JSON, a tool the job can't run, …) block saving.
  const [stepProblems, setStepProblems] = useState(0);
  const canSave = job.name.trim() && job.model && (
    promptMode === "freeform" ? job.prompt.trim().length > 0 : (job.steps ?? []).length > 0 && stepProblems === 0
  );

  const handleSave = () => {
    let profile_context: import("./jobTypes").JobProfileContext | null = null;
    if (selectedProfile) {
      profile_context = resolveProfileContext(selectedProfile, selSpecIds, selMcpIds, disabledMcp, globalAllowedDirs, globalOpenapiSpecs, globalMcpServers, globalFullDiskAccess, globalWebReaderFallback, modelLimits);
    } else if (effectiveOpenAPI.length > 0 || effectiveMcp.length > 0) {
      // Build context from global settings so the job carries its tool snapshot
      profile_context = {
        ollama_host: globalAllowedDirs.length > 0 ? "" : "",  // uses AppState host at run time
        allowed_dirs: globalAllowedDirs,
        full_disk_access: globalFullDiskAccess,
        openapi_specs: effectiveOpenAPI.filter(s => selSpecIds.includes(s.id)).map(s => ({
          id: s.id, title: s.title, base_url: s.base_url, spec_json: s.spec_json, auth: s.auth, response_exclude: s.response_exclude, read_only_paths: s.read_only_paths,
        })),
        mcp_servers: effectiveMcp.filter(s => selMcpIds.includes(s.id)).map(s => ({
          id: s.id, name: s.name, command: s.command, args: s.args ?? [], env: s.env ?? {}, auth: s.auth,
        })),
        disabled_mcp_tools: disabledMcp,
        snapshot_at: new Date().toISOString(),
      };
    }
    onSave({
      ...job,
      profile_context,
      model_limits: modelLimits ?? null,
      // Exclusive: only persist the active mode's data so Rust execution is deterministic
      prompt: promptMode === "freeform" ? job.prompt : "",
      steps:  promptMode === "steps"    ? (job.steps ?? []) : [],
    });
  };

  // Open when there is something to see — including finish conditions the designer suggested,
  // which the user should confirm before saving.
  const [advancedOpen, setAdvancedOpen] = useState(!!job.output_file || (job.finish_conditions?.length ?? 0) > 0
    || (job.allowed_actions?.length ?? 0) > 0);

  // In steps mode, derive the tool list from the steps themselves
  const stepsToolNames = promptMode === "steps" ? jobToolNames(job.steps ?? []) : null;

  // A fixed step may call what the job can run: built-in tools jobs may have, and the tools of the
  // APIs and MCP servers in its snapshot (MCP tools switched off there excepted).
  // Tool steps: the same, without opt-in built-ins (those are given to the whole job instead).
  const inJob = (t: ToolOption) => (t.category === "openapi" && selSpecIds.includes(t.sourceId!))
    || (t.category === "mcp" && selMcpIds.includes(t.sourceId!) && !disabledMcp.includes(t.name));
  const stepToolOptions = toolOptions.filter(t => t.category === "builtin" || inJob(t));
  // Empty until the built-in tools have loaded, which leaves the check for later.
  const fixedToolOptions: ToolOption[] = builtinTools.length === 0 ? [] : [
    ...builtinTools.filter(t => t.in_jobs).map(builtinOption),
    ...toolOptions.filter(inJob),
  ];

  // Summary shown in the Advanced accordion header
  const toolSummary = (() => {
    if (stepsToolNames !== null) {
      return stepsToolNames.length > 0 ? stepsToolNames.join(", ") : "derived from steps";
    }
    const nb = job.enabled_builtin_tools.length;
    const ns = selSpecIds.length;
    const nm = selMcpIds.length;
    const parts = [];
    if (nb > 0) parts.push(`${nb} built-in`);
    if (ns > 0) parts.push(`${ns} API`);
    if (nm > 0) parts.push(`${nm} MCP`);
    return parts.length ? parts.join(" · ") : "none";
  })();

  return (
    <div style={{ flex: 1, overflowY: "auto", minHeight: 0 }}>
    <div style={{ padding: "16px 20px", display: "flex", flexDirection: "column", gap: 12 }}>

      {/* ── Row 1: Name + Enabled ── */}
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <input className="admin-input" style={{ flex: 1, fontWeight: 600 }}
          value={job.name} onChange={e => set({ name: e.target.value })} placeholder="Job name…" />
        <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, flexShrink: 0, cursor: "pointer" }}>
          <input type="checkbox" checked={job.enabled} onChange={e => set({ enabled: e.target.checked })} style={{ accentColor: "var(--accent)" }} />
          Enabled
        </label>
      </div>

      {/* ── Row 2: Profile + Model side by side ── */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, alignItems: "start" }}>
        <div className="field" style={{ margin: 0 }}>
          <label>
            Tool connections
            <span style={{ fontWeight: 400, opacity: 0.5, marginLeft: 5, fontSize: 10 }}>
              (provides Gmail, MCP, etc.)
            </span>
          </label>
          <select className="admin-input" value={job.profile_id ?? ""}
            onChange={e => {
              const p = profiles.find(x => x.id === e.target.value) ?? null;
              set({
                profile_id: p?.id ?? null,
                profile_name: p?.name ?? null,
                model: p?.model ?? job.model,
                system_prompt: p?.systemPrompt ?? null,
                enabled_builtin_tools: p
                  ? Object.entries(p.enabledTools ?? {}).filter(([,v]) => v !== false).map(([k]) => k)
                  : Object.entries(globalEnabledTools).filter(([,v]) => v !== false).map(([k]) => k),
              });
              refreshSnapshot(p);
              loadToolOptions();
            }}>
            <option value="">Global</option>
            {profiles.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          {job.profile_context && (
            <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 3 }}>
              <span style={{ fontSize: 9, color: "var(--text-tertiary)" }}>
                Snapshot {new Date(job.profile_context.snapshot_at).toLocaleDateString([], { month: "short", day: "numeric" })}
              </span>
              <button className="btn" style={{ fontSize: 9, padding: "1px 5px" }} onClick={() => refreshSnapshot(selectedProfile)}>
                Refresh
              </button>
            </div>
          )}
        </div>
        <div className="field" style={{ margin: 0 }}>
          <label>Model</label>
          <select className="admin-input" value={job.model} onChange={e => set({ model: e.target.value })}>
            {models.map(m => <option key={m} value={m}>{m}</option>)}
          </select>
        </div>
      </div>

      {/* ── Row 3: Schedule ── */}
      <div className="field" style={{ margin: 0 }}>
        <label>Schedule</label>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <select className="admin-input" style={{ width: "auto" }} value={job.schedule.type}
            onChange={e => setSchedType(e.target.value as JobSchedule["type"])}>
            <option value="Daily">Daily</option>
            <option value="Interval">Every N hours</option>
            <option value="Weekly">Weekly</option>
            <option value="Manual">Manual only</option>
          </select>
          {(job.schedule.type === "Daily" || job.schedule.type === "Weekly") && <>
            {job.schedule.type === "Weekly" && (
              <select className="admin-input" style={{ width: "auto" }} value={job.schedule.weekday ?? 0}
                onChange={e => setSched({ weekday: Number(e.target.value) })}>
                {WEEKDAYS.map((d, i) => <option key={i} value={i}>{d}</option>)}
              </select>
            )}
            <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>at</span>
            <input type="number" className="admin-input" style={{ width: 52 }} min={0} max={23}
              value={job.schedule.hour ?? 9} onChange={e => setSched({ hour: Number(e.target.value) })} />
            <span style={{ fontSize: 12 }}>:</span>
            <input type="number" className="admin-input" style={{ width: 52 }} min={0} max={59}
              value={job.schedule.minute ?? 0} onChange={e => setSched({ minute: Number(e.target.value) })} />
          </>}
          {job.schedule.type === "Interval" && <>
            <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>every</span>
            <input type="number" className="admin-input" style={{ width: 60 }} min={1}
              value={job.schedule.hours ?? 4} onChange={e => setSched({ hours: Number(e.target.value) })} />
            <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>hours</span>
          </>}
          {(job.schedule.type === "Daily" || job.schedule.type === "Weekly") && (
            <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, cursor: "pointer",
                            color: "var(--text-secondary)" }}
              title="If the machine was asleep or busy at the scheduled time, run as soon as it wakes. Only ever one catch-up run, however long it was off.">
              <input type="checkbox" checked={job.catch_up !== false}
                onChange={e => set({ catch_up: e.target.checked })} />
              Run if missed
            </label>
          )}
        </div>
      </div>

      {/* ── Divider ── */}
      <div style={{ borderTop: "1px solid var(--border-light)", margin: "2px 0" }} />

      {/* ── Prompt / Step builder (main content) ── */}
      <div className="field" style={{ margin: 0 }}>
        <div className="step-mode-toggle">
          <button className={`step-mode-btn${promptMode === "steps" ? " active" : ""}`}
            onClick={() => setPromptMode("steps")}>Step builder</button>
        </div>
        {promptMode === "freeform" ? (
          <textarea className="admin-input" value={job.prompt} onChange={e => set({ prompt: e.target.value })}
            placeholder="What should Lexi do each time this runs?" style={{ minHeight: 90, resize: "vertical" }} />
        ) : (
          <>
            {job.profile_id && (
              <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginBottom: 4 }}>
                Tool dropdown reflects the currently active profile's connections. Ensure the target profile is active when creating this job.
              </div>
            )}
            <StepBuilder steps={job.steps ?? []} onChange={s => set({ steps: s })}
              toolOptions={stepToolOptions} fixedToolOptions={fixedToolOptions} toolsLoading={toolsLoading}
              allowCodeExec={!!job.allow_code_exec} onProblemsChange={setStepProblems} />
          </>
        )}
      </div>

      {/* ── System Prompt ── */}
      <div className="field" style={{ margin: 0 }}>
        <label>
          System Prompt
          <span style={{ fontWeight: 400, opacity: 0.5, marginLeft: 5 }}>(optional)</span>
        </label>
        <textarea
          className="admin-input"
          value={job.system_prompt ?? ""}
          onChange={e => set({ system_prompt: e.target.value || null })}
          placeholder={promptMode === "steps"
            ? "Leave blank to use the built-in step executor prompt.\nOverride here to customise the agent's behaviour for this job."
            : "Leave blank to use the default assistant prompt.\nOverride here to customise the agent's behaviour for this job."}
          style={{ minHeight: 70, resize: "vertical", fontSize: 11, fontFamily: "monospace" }}
        />
        {job.system_prompt && (
          <div style={{ fontSize: 10, color: "var(--accent)", marginTop: 2 }}>
            Custom system prompt active — the profile's system prompt will not be used.
          </div>
        )}
        {!job.system_prompt && (
          <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginTop: 2 }}>
            {promptMode === "steps"
              ? "Using built-in step executor prompt (autonomous, no confirmation, strict step order)."
              : "Using default assistant prompt."}
          </div>
        )}
      </div>

      {/* ── Advanced (collapsible) ── */}
      <div style={{ border: "1px solid var(--border)", borderRadius: 8, overflow: "hidden" }}>
        <button
          onClick={() => setAdvancedOpen(o => !o)}
          style={{ width: "100%", display: "flex", alignItems: "center", gap: 8, padding: "8px 12px",
            background: "var(--surface2)", border: "none", cursor: "pointer", textAlign: "left" }}>
          <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)" }}>Advanced</span>
          <span style={{ fontSize: 10, color: "var(--text-tertiary)", fontWeight: 400 }}>
            Tools: {toolSummary}{job.output_file ? " · output file set" : ""}{job.remember ? " · remembers" : ""}
            {(job.finish_conditions?.length ?? 0) > 0 ? ` · ${job.finish_conditions!.length} finish check${job.finish_conditions!.length === 1 ? "" : "s"}` : ""}
          </span>
          <span style={{ marginLeft: "auto", fontSize: 10, opacity: 0.4 }}>{advancedOpen ? "▲" : "▼"}</span>
        </button>

        {advancedOpen && (
          <div style={{ padding: "12px 14px", display: "flex", flexDirection: "column", gap: 12 }}>

            {/* Tools — read-only summary in steps mode, full selector in freeform */}
            <div className="field" style={{ margin: 0 }}>
              <label>Tools</label>
              {stepsToolNames !== null ? (
                // Steps mode: tools are derived automatically from step tool_names
                <div style={{ marginTop: 4 }}>
                  {stepsToolNames.length > 0 ? (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 4 }}>
                      {stepsToolNames.map(n => (
                        <span key={n} style={{ fontSize: 10, fontFamily: "monospace", fontWeight: 600, padding: "2px 7px", borderRadius: 5, background: "var(--purple-bg)", color: "var(--purple)", border: "1px solid var(--purple-border)" }}>{n}</span>
                      ))}
                    </div>
                  ) : (
                    <div style={{ fontSize: 12, color: "var(--text-tertiary)", fontStyle: "italic" }}>Add tool call steps above to specify tools.</div>
                  )}
                  <div style={{ fontSize: 10, color: "var(--text-tertiary)" }}>
                    Tools are derived automatically from the steps above — only tools named in steps are sent to the model.
                  </div>
                </div>
              ) : (
                // Freeform mode: full manual tool selector
                <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "6px 10px", marginTop: 4 }}>
                  <ToolSection title="Built-in tools" defaultOpen>
                    <div className="job-tool-grid">
                      {jobStepTools(builtinTools).filter(t => effectiveBuiltins[t.name] !== false).map(t => (
                        <label key={t.name} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                          <input type="checkbox" checked={job.enabled_builtin_tools.includes(t.name)}
                            onChange={() => toggleTool(t.name)} style={{ accentColor: "var(--purple)" }} />
                          {t.icon} {t.label}
                        </label>
                      ))}
                    </div>
                    <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12,
                                    marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
                      <span style={{ flex: 1 }}>
                        Context size (tokens)
                        <span style={{ display: "block", fontSize: 10, color: "var(--text-tertiary)" }}>
                          How much the model keeps in view. Older tool results are trimmed to fit, so a
                          long job keeps its instructions. Blank uses the profile's size, else the model's, else 32768.
                        </span>
                      </span>
                      <input type="number" min={2048} step={1024} aria-label="Context size"
                        value={job.num_ctx ?? ""}
                        placeholder={String(jobContextSize({ num_ctx: null, model_limits: modelLimits, profile_context: selectedProfile
                          ? resolveProfileContext(selectedProfile, [], [], [], [], [], [], false, false, modelLimits) : null }))}
                        onChange={e => set({ num_ctx: e.target.value ? Math.max(0, Math.floor(Number(e.target.value))) || null : null })}
                        style={{ width: 90 }} />
                    </label>
                  </ToolSection>
                  {effectiveOpenAPI.length > 0 && (
                    <ToolSection title="OpenAPI / REST services" defaultOpen>
                      {effectiveOpenAPI.map(sp => (
                        <label key={sp.id} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, cursor: "pointer", padding: "3px 0" }}>
                          <input type="checkbox" checked={selSpecIds.includes(sp.id)}
                            onChange={e => setSelSpecIds(prev => e.target.checked ? [...prev, sp.id] : prev.filter(x => x !== sp.id))}
                            style={{ accentColor: "var(--accent)" }} />
                          <span style={{ fontWeight: 600 }}>{sp.title}</span>
                          <span style={{ fontSize: 10, color: "var(--text-tertiary)" }}>{sp.base_url}</span>
                        </label>
                      ))}
                    </ToolSection>
                  )}
                  {effectiveMcp.length > 0 && (
                    <ToolSection title="MCP servers">
                      {effectiveMcp.map(srv => (
                        <MCPServerToolToggle key={srv.id} srv={srv}
                          checked={selMcpIds.includes(srv.id)} disabledTools={disabledMcp}
                          onToggleServer={c => setSelMcpIds(prev => c ? [...prev, srv.id] : prev.filter(x => x !== srv.id))}
                          onToggleTool={(n, en) => setDisabledMcp(prev => en ? prev.filter(x => x !== n) : [...prev, n])}
                        />
                      ))}
                    </ToolSection>
                  )}
                </div>
              )}
            </div>


            <div className="field" style={{ margin: 0 }}>
              <label>Permissions</label>
              <JobPermissions job={job} set={set}
                usesPython={stepsToolNames ? stepsToolNames.includes("run_python") : job.enabled_builtin_tools.includes("run_python")}
                options={toolOptions.filter(t => t.asks && (stepsToolNames ? stepsToolNames.includes(t.name)
                  : (t.category === "openapi" ? selSpecIds : selMcpIds).includes(t.sourceId!) && !disabledMcp.includes(t.name)))} />
            </div>

            <div className="field" style={{ margin: 0 }}>
              <label>Memory</label>
              <JobMemory job={job} set={set} />
            </div>

            {/* Output file */}
            <div className="field" style={{ margin: 0 }}>
              <label>Save output to file <span style={{ fontWeight: 400, opacity: 0.5 }}>(optional)</span></label>
              <div style={{ display: "flex", gap: 8 }}>
                <input className="admin-input" style={{ flex: 1, fontFamily: "monospace", fontSize: 11 }}
                  value={job.output_file ?? ""} onChange={e => set({ output_file: e.target.value || null })} placeholder="/path/to/output.md" />
                <button className="btn" style={{ flexShrink: 0 }} onClick={pickOutputFile}>Browse…</button>
              </div>
            </div>

            {/* Finish conditions (harness item 16) */}
            <div className="field" style={{ margin: 0 }}>
              <label>Finish conditions <span style={{ fontWeight: 400, opacity: 0.5 }}>(optional)</span></label>
              <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginBottom: 6 }}>
                Checked after each run. If one isn't met, the run is marked failed and says which.
                Use {"{date}"} in a path for the run's date (YYYY-MM-DD). CSV rows are counted after the header.
              </div>
              <FinishConditionsEditor value={job.finish_conditions ?? []}
                onChange={v => set({ finish_conditions: v })} />
            </div>

          </div>
        )}
      </div>

      {/* ── Actions ── */}
      <div style={{ display: "flex", gap: 8, paddingTop: 2 }}>
        <button className="btn" onClick={onCancel}>Cancel</button>
        {error && (
          <div style={{ color: "#f87171", fontSize: 12, marginRight: "auto", maxWidth: 460 }}>
            Could not save: {error}
          </div>
        )}
        <button className="btn primary" disabled={!canSave} onClick={handleSave}>Save Job</button>
      </div>
    </div>
    </div>
  );
}

// ── History tab ───────────────────────────────────────────────────────────────

function HistoryTab({ runs, allRuns, jobs, filterJobId, onFilterChange, onClear, onDeleteRun }: {
  runs: JobRun[];
  allRuns: JobRun[];
  jobs: ScheduledJob[];
  filterJobId: string | null;
  onFilterChange: (id: string | null) => void;
  onClear: () => void;
  onDeleteRun: (id: string) => void;
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", overflow: "hidden" }}>
      {/* Controls bar */}
      <div style={{ padding: "8px 16px", display: "flex", alignItems: "center", gap: 8, borderBottom: "1px solid var(--border-light)", flexShrink: 0 }}>
        <select className="admin-input" style={{ flex: 1 }} value={filterJobId ?? ""}
          onChange={e => onFilterChange(e.target.value || null)}>
          <option value="">All jobs</option>
          {jobs.map(j => <option key={j.id} value={j.id}>{j.name}</option>)}
        </select>
        <button className="btn" style={{ fontSize: 11, padding: "3px 8px", color: "#f87171" }} onClick={onClear}>
          Clear
        </button>
      </div>

      {/* Run calendar + runs list */}
      <div style={{ flex: 1, overflowY: "auto" }}>
        {allRuns.length > 0 && (
          <RunCalendar jobs={jobs} runs={allRuns} onPickJob={onFilterChange} />
        )}
        {runs.length === 0 && (
          <div className="admin-empty">No run history yet. Run a job to see results here.</div>
        )}
        {runs.map(run => <RunRow key={run.id} run={run} onDelete={onDeleteRun} />)}
      </div>
    </div>
  );
}


// ── Run calendar ──────────────────────────────────────────────────────────────
// A job × day matrix for the last GRID_DAYS days. Unlike a GitHub contribution
// graph — which ramps colour by COUNT — the useful signal for scheduled jobs is
// the OUTCOME, and above all a slot that was expected and produced nothing. Rows
// are jobs so a silent job is attributable at a glance rather than averaged away.

const GRID_DAYS = 84;   // 12 weeks — matches what run retention can honestly cover
const CELL = 11;        // px
const GAP  = 2;         // px
const PITCH = CELL + GAP;

function RunCalendar({ jobs, runs, onPickJob }: {
  jobs: ScheduledJob[];
  runs: JobRun[];
  onPickJob: (id: string | null) => void;
}) {
  const [sel, setSel] = useState<{ jobId: string; day: string; x: number; y: number } | null>(null);

  const now = new Date();
  const days: string[] = [];
  {
    const d = new Date(now);
    d.setHours(0, 0, 0, 0);
    d.setDate(d.getDate() - (GRID_DAYS - 1));
    for (let i = 0; i < GRID_DAYS; i++) {
      days.push(dayKey(d));
      d.setDate(d.getDate() + 1);
    }
  }
  const from = keyToDate(days[0]);
  const to   = keyToDate(days[days.length - 1]);

  // job → day → runs
  const byJobDay = new Map<string, Map<string, JobRun[]>>();
  const countByJob = new Map<string, number>();
  for (const r of runs) {
    countByJob.set(r.job_id, (countByJob.get(r.job_id) ?? 0) + 1);
    const k = dayKey(new Date(r.started_at));
    let m = byJobDay.get(r.job_id);
    if (!m) { m = new Map(); byJobDay.set(r.job_id, m); }
    const list = m.get(k);
    if (list) list.push(r); else m.set(k, [r]);
  }

  // Only jobs that either still exist or have runs in the window are worth a row.
  const rows = jobs.filter(j => (byJobDay.get(j.id)?.size ?? 0) > 0 || j.enabled);
  if (rows.length === 0) return null;

  const stateOf = (job: ScheduledJob, day: string, expected: Set<string> | null): CellState =>
    cellState({
      day,
      dayRuns: byJobDay.get(job.id)?.get(day) ?? [],
      totalRunsForJob: countByJob.get(job.id) ?? 0,
      oldestRetainedDay: [...(byJobDay.get(job.id)?.keys() ?? [])].sort()[0],
      expected,
    });

  const cellStyle = (st: CellState): React.CSSProperties => {
    const base: React.CSSProperties = {
      width: CELL, height: CELL, borderRadius: 2, boxSizing: "border-box",
      padding: 0, border: "none", cursor: st === "idle" ? "default" : "pointer",
    };
    if (st === "ran")     return { ...base, background: "#22c55e" };
    if (st === "failed")  return { ...base, background: "#f87171" };
    if (st === "missed")  return { ...base, background: "transparent", border: "1.5px solid #f59e0b" };
    if (st === "unknown") return { ...base, background: "transparent", border: "1px dotted var(--border)" };
    return { ...base, background: "var(--border-light)" };
  };

  // Month label at each column whose day is the 1st (or the very first column).
  const monthLabels = days.map((k, i) => {
    const d = keyToDate(k);
    if (i !== 0 && d.getDate() !== 1) return null;
    return { i, text: d.toLocaleDateString([], { month: "short" }) };
  }).filter(Boolean) as { i: number; text: string }[];

  const selRuns = sel ? (byJobDay.get(sel.jobId)?.get(sel.day) ?? []) : [];
  const selJob  = sel ? rows.find(j => j.id === sel.jobId) ?? null : null;

  return (
    <div style={{ padding: "10px 16px 4px", borderBottom: "1px solid var(--border-light)" }}>
      <div style={{ display: "flex", alignItems: "baseline", gap: 8, marginBottom: 6 }}>
        <span style={{ fontSize: 11, fontWeight: 600, textTransform: "uppercase",
                       letterSpacing: "0.04em", color: "var(--text-secondary)" }}>
          Last 12 weeks
        </span>
        <span style={{ fontSize: 11, color: "var(--text-tertiary)" }}>
          {runs.length} run{runs.length === 1 ? "" : "s"}
        </span>
      </div>

      <div style={{ overflowX: "auto", paddingBottom: 4 }}>
        <div style={{ display: "inline-block", minWidth: "min-content" }}>
          {/* Month ruler */}
          <div style={{ display: "flex", marginLeft: 148, height: 14, position: "relative" }}>
            {monthLabels.map(m => (
              <span key={m.i} style={{ position: "absolute", left: m.i * PITCH, fontSize: 10,
                                       color: "var(--text-tertiary)", whiteSpace: "nowrap" }}>
                {m.text}
              </span>
            ))}
          </div>

          {rows.map(job => {
            const expected = expectedDays(job, from, to, now);
            // A row with no expectations can never show a missed cell. Say why, so an
            // all-blank row reads as "nothing was due" rather than "this is broken".
            const why = !job.enabled ? "off"
              : job.schedule.type === "Manual"   ? "manual"
              : job.schedule.type === "Interval" ? "interval"
              : null;
            return (
              <div key={job.id} style={{ display: "flex", alignItems: "center", marginBottom: GAP,
                                         opacity: job.enabled ? 1 : 0.55 }}>
                <button
                  onClick={() => onPickJob(job.id)}
                  title={`${job.name} — ${scheduleLabel(job.schedule)}${
                    why ? `. No missed-run tracking for ${why === "off" ? "a disabled job" : `${why} schedules`}` : ""
                  }. Click to filter the list below.`}
                  style={{ width: 140, marginRight: 8, display: "flex", justifyContent: "flex-end",
                           alignItems: "baseline", gap: 4, background: "none", border: "none",
                           padding: 0, cursor: "pointer", fontSize: 11, color: "var(--text-secondary)",
                           whiteSpace: "nowrap", overflow: "hidden" }}>
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                    {job.name || "(unnamed)"}
                  </span>
                  {why && (
                    <span style={{ fontSize: 9, color: "var(--text-tertiary)", border: "1px solid var(--border)",
                                   borderRadius: 3, padding: "0 3px", flexShrink: 0 }}>
                      {why}
                    </span>
                  )}
                </button>
                <div style={{ display: "flex", gap: GAP }}>
                  {days.map(day => {
                    const st = stateOf(job, day, expected);
                    const list = byJobDay.get(job.id)?.get(day) ?? [];
                    const label = keyToDate(day).toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" });
                    const title =
                      st === "missed"  ? `${label} — expected at ${pad(job.schedule.hour ?? 0)}:${pad(job.schedule.minute ?? 0)}, no run recorded`
                      : st === "unknown" ? `${label} — beyond retained history`
                      : list.length     ? `${label} — ${list.length} run${list.length === 1 ? "" : "s"}, ${list.some(r => describeOutcome(r).tone !== "ok") ? "not all finished" : "all finished"}`
                      : `${label} — not scheduled`;
                    return (
                      <button key={day} title={title} style={cellStyle(st)}
                        onClick={e => {
                          if (st === "idle") return;
                          const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
                          setSel({ jobId: job.id, day, x: r.left, y: r.bottom + 6 });
                        }} />
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Legend */}
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 6, fontSize: 10,
                    color: "var(--text-tertiary)", flexWrap: "wrap" }}>
        <Legend swatch={cellStyle("ran")}     text="ran" />
        <Legend swatch={cellStyle("failed")}  text="failed" />
        <Legend swatch={cellStyle("missed")}  text="expected, no run" />
        <Legend swatch={cellStyle("idle")}    text="not scheduled" />
        <Legend swatch={cellStyle("unknown")} text="beyond history" />
      </div>

      {sel && (
        <>
          {/* click-away */}
          <div onClick={() => setSel(null)}
               style={{ position: "fixed", inset: 0, zIndex: 200 }} />
          {/* --surface is the app's opaque popover background (see .save-menu-dropdown);
              anything translucent here lets the run list read through the panel. */}
          <div style={{ position: "fixed", left: Math.min(sel.x, window.innerWidth - 320), top: sel.y,
                        zIndex: 201, width: 300, maxHeight: 300, overflowY: "auto",
                        background: "var(--surface)", color: "var(--text)",
                        border: "1px solid var(--border)", borderRadius: 8,
                        boxShadow: "0 8px 32px rgba(0,0,0,0.45)", padding: "10px 12px" }}>
            <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 2 }}>
              {keyToDate(sel.day).toLocaleDateString([], { weekday: "long", month: "short", day: "numeric" })}
            </div>
            <div style={{ fontSize: 10, color: "var(--text-tertiary)", marginBottom: 6 }}>
              {selJob?.name}
            </div>
            {selRuns.length === 0 && selJob && (
              <div style={{ fontSize: 11, color: "#f59e0b" }}>
                No run recorded. Expected at {pad(selJob.schedule.hour ?? 0)}:{pad(selJob.schedule.minute ?? 0)}
                {selJob.catch_up === false && " (catch-up off — a missed slot is skipped)"}.
              </div>
            )}
            {selRuns
              .slice()
              .sort((a, b) => a.started_at.localeCompare(b.started_at))
              .map(r => (
              <div key={r.id} style={{ display: "flex", gap: 6, alignItems: "baseline", padding: "3px 0",
                                       borderTop: "1px solid var(--border-light)" }}>
                <span style={{ width: 7, height: 7, borderRadius: "50%", flexShrink: 0,
                               background: OUTCOME_COLOURS[describeOutcome(r).tone] }} />
                <span style={{ fontSize: 11, fontFamily: "monospace" }}>
                  {new Date(r.started_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                </span>
                <span style={{ fontSize: 10, color: "var(--text-tertiary)" }}>
                  {(r.duration_ms / 1000).toFixed(1)}s
                </span>
                <span style={{ fontSize: 10, color: "var(--text-secondary)", overflow: "hidden",
                               textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {r.error ? r.error.slice(0, 60) : r.output.slice(0, 60)}
                </span>
              </div>
            ))}
            {selRuns.length > 0 && (
              <button className="btn" style={{ fontSize: 10, padding: "2px 6px", marginTop: 6 }}
                onClick={() => { onPickJob(sel.jobId); setSel(null); }}>
                Show in list
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
}

function Legend({ swatch, text }: { swatch: React.CSSProperties; text: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
      <span style={{ ...swatch, cursor: "default", display: "inline-block" }} />
      {text}
    </span>
  );
}

function buildDebugReport(run: JobRun): string {
  const lines: string[] = [];
  lines.push("=== Job Run Debug Report ===");
  lines.push(`Job:      ${run.job_name}`);
  lines.push(`Status:   ${run.status}`);
  lines.push(`Outcome:  ${describeOutcome(run).title}`);
  lines.push(`Profile:  ${run.profile_name ?? "Global"}`);
  lines.push(`Started:  ${run.started_at}`);
  lines.push(`Finished: ${run.finished_at}`);
  lines.push(`Duration: ${run.duration_ms}ms`);
  lines.push("");

  if (run.trace.length > 0) {
    lines.push("=== EXECUTION TRACE ===");
    for (const step of run.trace) {
      lines.push("");
      lines.push(`STEP ${step.step + 1}`);
      if (step.llm_text) {
        lines.push(step.without_model ? "  FIXED (run without the model):" : "  LLM:");
        for (const l of step.llm_text.split("\n")) lines.push(`    ${l}`);
      }
      for (const tc of step.tool_calls) {
        lines.push(`  TOOL: ${tc.name}${tc.failed ? ` (${describeToolFailure(tc.error_kind)})` : ""}`);
        if (tc.args && tc.args !== "{}") {
          lines.push("  ARGS:");
          for (const l of tc.args.split("\n")) lines.push(`    ${l}`);
        }
        if (tc.result) {
          lines.push("  RESULT:");
          for (const l of tc.result.split("\n")) lines.push(`    ${l}`);
        }
      }
    }
    lines.push("");
  }

  lines.push("=== FINAL OUTPUT ===");
  lines.push(run.output || "(no output)");

  if (run.error) {
    lines.push("");
    lines.push("=== ERROR ===");
    lines.push(run.error);
  }

  return lines.join("\n");
}

export function RunRow({ run, onDelete }: { run: JobRun; onDelete?: (id: string) => void }) {
  const [expanded,  setExpanded]  = useState(false);
  const [showTrace, setShowTrace] = useState(false);
  const [copied,    setCopied]    = useState(false);
  const [copiedDebug, setCopiedDebug] = useState(false);
  const toolCount = run.trace.reduce((n, s) => n + s.tool_calls.length, 0);
  const stepCount = run.trace.length;
  const preview   = run.output.slice(0, 120) + (run.output.length > 120 ? "…" : "");
  const badge     = describeOutcome(run);
  const colour    = OUTCOME_COLOURS[badge.tone];

  const copyOutput = async (e: React.MouseEvent) => {
    e.stopPropagation();
    await navigator.clipboard.writeText(run.output);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const copyDebugReport = async (e: React.MouseEvent) => {
    e.stopPropagation();
    await navigator.clipboard.writeText(buildDebugReport(run));
    setCopiedDebug(true);
    setTimeout(() => setCopiedDebug(false), 2000);
  };

  return (
    <div className="job-run-row">
      {/* ── Header ── */}
      <div style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}
           onClick={() => setExpanded(e => !e)}>
        {/* Status badge */}
        <span data-testid="run-outcome" data-tone={badge.tone} title={badge.title} style={{
          fontSize: 10, fontWeight: 700, padding: "2px 7px", borderRadius: 8, flexShrink: 0,
          background: `${colour}1f`, color: colour, border: `1px solid ${colour}40`,
        }}>
          {badge.label}
        </span>

        {/* Job name */}
        <span style={{ fontSize: 12, fontWeight: 600, flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {run.job_name}
        </span>

        {/* Profile badge */}
        {run.profile_name && (
          <span style={{ fontSize: 10, padding: "1px 6px", borderRadius: 8, background: "var(--surface2)", color: "var(--text-secondary)", flexShrink: 0 }}>
            {run.profile_name}
          </span>
        )}

        {/* Timing */}
        <div style={{ textAlign: "right", flexShrink: 0 }}>
          <div style={{ fontSize: 10, color: "var(--text-secondary)" }}>{formatDateTime(run.started_at)}</div>
          <div style={{ fontSize: 10, color: "var(--text-tertiary)" }}>
            → {formatDateTime(run.finished_at)} · {formatDuration(run.duration_ms)}
          </div>
        </div>

        <span style={{ fontSize: 10, opacity: 0.4, flexShrink: 0 }}>{expanded ? "▲" : "▼"}</span>
      </div>

      {/* ── Collapsed: output preview ── */}
      {!expanded && run.output && (
        <div className="job-run-preview">{preview}</div>
      )}

      {/* ── Expanded ── */}
      {expanded && (
        <div style={{ paddingTop: 8 }} onClick={e => e.stopPropagation()}>

          {/* Copy full debug report — prominent, always visible when expanded */}
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginBottom: 8 }}>
            {onDelete && (
              <button className="copy-btn" style={{ fontSize: 11, color: "#f87171" }} aria-label="Delete this run"
                title="Remove this run from the history" onClick={() => onDelete(run.id)}>
                ✕ Delete run
              </button>
            )}
            <button
              className={`copy-btn${copiedDebug ? " copied" : ""}`}
              style={{ fontSize: 11, gap: 5 }}
              onClick={copyDebugReport}
            >
              {copiedDebug ? "✓ Copied" : "⧉ Copy debug report"}
            </button>
          </div>

          {/* Error */}
          {run.error && <div className="job-run-error">{run.error}</div>}

          {/* Debug trace — collapsible section */}
          {stepCount > 0 && (
            <div style={{ marginBottom: 8 }}>
              <button
                className="job-trace-toggle"
                onClick={() => setShowTrace(t => !t)}
              >
                <span>🔍 Debug trace</span>
                <span style={{ fontSize: 10, color: "var(--text-tertiary)", marginLeft: 6 }}>
                  {stepCount} step{stepCount !== 1 ? "s" : ""} · {toolCount} tool call{toolCount !== 1 ? "s" : ""}
                </span>
                <span style={{ marginLeft: "auto", fontSize: 10, opacity: 0.4 }}>
                  {showTrace ? "▲" : "▼"}
                </span>
              </button>
              {showTrace && (
                <div className="job-trace" style={{ marginTop: 6 }}>
                  {run.trace.map(step => <TraceStepView key={step.step} step={step} />)}
                </div>
              )}
            </div>
          )}

          {/* Final output — always shown */}
          <div className="job-trace-label">Output</div>
          <div className="job-run-expanded">
            {run.output
              ? <ReactMarkdown remarkPlugins={[remarkGfm]}>{run.output}</ReactMarkdown>
              : <span style={{ color: "var(--text-tertiary)", fontStyle: "italic" }}>No text output recorded.</span>
            }
          </div>
          {run.output && (
            <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 6 }}>
              <button
                className={`copy-btn${copied ? " copied" : ""}`}
                onClick={copyOutput}
              >
                {copied ? "✓ Copied" : "⧉ Copy output"}
              </button>
            </div>
          )}

        </div>
      )}
    </div>
  );
}

function TraceStepView({ step }: { step: TraceStep }) {
  const [openTool, setOpenTool] = useState<number | null>(null);

  return (
    <div className="job-trace-step">
      <div className="job-trace-step-header">
        <span className="job-trace-step-num">Step {step.step + 1}</span>
        {step.without_model && <span style={{ fontSize: 10, color: "var(--text-tertiary)", marginLeft: 6 }}>Run without the model</span>}
      </div>

      {/* LLM text, or a fixed step's label */}
      {step.llm_text && (
        <div className="job-trace-llm">
          <span className="job-trace-tag llm">{step.without_model ? "FIXED" : "LLM"}</span>
          <span className="job-trace-llm-text">{step.llm_text}</span>
        </div>
      )}

      {/* Tool calls */}
      {step.tool_calls.map((tc, i) => (
        <div key={i} className="job-trace-tool">
          <div className="job-trace-tool-header"
               onClick={e => { e.stopPropagation(); setOpenTool(openTool === i ? null : i); }}>
            <span className="job-trace-tag tool">TOOL</span>
            <span className="job-trace-tool-name">{tc.name}</span>
            {tc.failed && (
              <span data-testid="trace-tool-failed" style={{ color: "#ef4444", fontWeight: 600, fontSize: 11, marginLeft: 8 }}>
                ✗ {describeToolFailure(tc.error_kind)}
              </span>
            )}
            <span style={{ marginLeft: "auto", fontSize: 10, opacity: 0.4 }}>{openTool === i ? "▲" : "▼"}</span>
          </div>
          {openTool === i && (
            <div className="job-trace-tool-body">
              {tc.args && tc.args !== "{}" && (
                <div className="job-trace-section">
                  <div className="job-trace-section-label">Args</div>
                  <pre className="job-trace-pre">{tc.args}</pre>
                </div>
              )}
              {tc.result && (
                <div className="job-trace-section">
                  <div className="job-trace-section-label">Result</div>
                  <pre className="job-trace-pre">
                    {tc.result.slice(0, 1500)}{tc.result.length > 1500 ? "\n…[truncated]" : ""}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
