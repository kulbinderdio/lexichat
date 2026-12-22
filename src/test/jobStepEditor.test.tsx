import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, within, waitFor } from "@testing-library/react";
import { invoke } from "@tauri-apps/api/core";
import { JobForm, compileStepsPreview } from "../JobsPanel";
import { jobToolNames, type JobStep, type ScheduledJob } from "../jobTypes";

vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: vi.fn() }));

const builtin = (name: string, properties: Record<string, unknown> = {}, required: string[] = []) => ({
  name, label: name, icon: "", group: "builtin", risk: "read", without_profile: true, opt_in: false, in_jobs: true,
  schema: { type: "function", function: { name, description: name, parameters: { type: "object", properties, required } } },
});
const BUILTINS = [
  builtin("get_current_datetime"),
  builtin("web_search", { query: { type: "string" } }, ["query"]),
  builtin("write_file", { path: { type: "string" }, content: { type: "string" } }, ["path", "content"]),
  builtin("run_python", { code: { type: "string" } }, ["code"]),
];

const step = (s: Partial<JobStep>): JobStep => ({ id: Math.random().toString(36).slice(2), step_type: "text", instruction: "", ...s });

function renderForm(steps: JobStep[], extra: Partial<ScheduledJob> = {}) {
  const job = {
    id: "j1", name: "Daily", enabled: true, schedule: { type: "Manual" }, prompt: "", model: "m",
    system_prompt: null, enabled_builtin_tools: [], output_file: null, created_at: "", last_run_at: null,
    steps, ...extra,
  } as unknown as ScheduledJob;
  const onSave = vi.fn();
  render(<JobForm job={job} models={["m"]} profiles={[]} globalOpenapiSpecs={[]} globalMcpServers={[]}
    globalEnabledTools={{}} globalAllowedDirs={[]} globalFullDiskAccess={false} globalWebReaderFallback={false}
    servers={[]} onSave={onSave} onCancel={vi.fn()} />);
  return onSave;
}
const argsBox = (n: number) => screen.getByRole("textbox", { name: `Arguments for step ${n} (JSON)` });
const saveButton = () => screen.getByRole("button", { name: "Save Job" });

describe("the job step editor", () => {
  beforeEach(() => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async (cmd: string) => {
      if (cmd === "list_builtin_tools") return BUILTINS;
      if (cmd === "get_spec_tools" || cmd === "list_mcp_servers") return [];
      return null;
    });
  });

  it("step editor shows a Fixed option", () => {
    renderForm([step({ instruction: "Say hi" })]);
    expect(screen.getByRole("radio", { name: /Fixed call/ })).toBeInTheDocument();
  });

  it("fixed step shows a JSON arguments editor instead of the hint", () => {
    renderForm([step({ step_type: "tool", tool_name: "web_search", tool_hint: "news" })]);
    expect(screen.getByPlaceholderText(/Argument hints/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: /Fixed call/ }));
    expect(screen.queryByPlaceholderText(/Argument hints/)).toBeNull();
    expect(argsBox(1)).toHaveValue("{}");
  });

  it("invalid JSON shows an error and disables save", async () => {
    const onSave = renderForm([step({ step_type: "fixed", tool_name: "get_current_datetime", tool_args: {} })]);
    await screen.findByText("get_current_datetime", { selector: ".step-tool-selected-name" });
    expect(saveButton()).toBeEnabled();
    fireEvent.change(argsBox(1), { target: { value: "{ \"a\": " } });
    expect(await screen.findByRole("alert")).toHaveTextContent(/not valid JSON/);
    await waitFor(() => expect(saveButton()).toBeDisabled());
    fireEvent.change(argsBox(1), { target: { value: "{}" } });
    expect(screen.queryByRole("alert")).toBeNull();
    expect(saveButton()).toBeEnabled();
    fireEvent.click(saveButton());
    expect(onSave.mock.calls[0][0].steps[0].tool_args).toEqual({});
  });

  it("arguments failing the tool schema show the field error", async () => {
    renderForm([step({ step_type: "fixed", tool_name: "write_file", tool_args: { path: "/b/{{today}}.md" } })]);
    expect(await screen.findByRole("alert")).toHaveTextContent(/content/);
    await waitFor(() => expect(saveButton()).toBeDisabled());
    fireEvent.change(argsBox(1), { target: { value: '{"path": 5, "content": "hi"}' } });
    expect(await screen.findByRole("alert")).toHaveTextContent(/path/);
    fireEvent.change(argsBox(1), { target: { value: '{"path": "/b/{{today}}.md", "content": "hi"}' } });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("placeholder help lists dates and steps that have output", async () => {
    renderForm([
      step({ step_type: "fixed", tool_name: "get_current_datetime", tool_args: {} }),
      step({ instruction: "a" }), step({ instruction: "b" }),
      step({ step_type: "fixed", tool_name: "write_file", tool_args: { path: "/b/x.md", content: "{{step3}}" } }),
    ]);
    const help = screen.getByRole("note", { name: "Placeholders for step 4" });
    for (const p of ["{{today}}", "{{yesterday}}", "{{now}}", "{{this_month}}", "{{last_month}}", "{{step1}}", "{{step3}}"])
      expect(within(help).getByText(p, { exact: false })).toBeInTheDocument();
    expect(within(help).queryByText("{{step2}}", { exact: false })).toBeNull();
    // A placeholder pointing at a step with no output of its own is an error.
    fireEvent.change(argsBox(4), { target: { value: '{"path": "/b/x.md", "content": "{{step2}}"}' } });
    expect(await screen.findByRole("alert")).toHaveTextContent(/step 2/);
  });

  it("switching Tool to Fixed keeps the tool name", () => {
    renderForm([step({ step_type: "tool", tool_name: "web_search" })]);
    const picked = () => screen.getByText("web_search", { selector: ".step-tool-selected-name" });
    fireEvent.click(screen.getByRole("radio", { name: /Fixed call/ }));
    expect(picked()).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: /Tool call/ }));
    expect(picked()).toBeInTheDocument();
  });

  it("switching to Text clears tool fields", () => {
    const onSave = renderForm([step({ step_type: "fixed", tool_name: "write_file", tool_args: { path: "/x", content: "y" } })]);
    fireEvent.click(screen.getByRole("radio", { name: /Text instruction/ }));
    expect(screen.queryByText("write_file")).toBeNull();
    fireEvent.change(screen.getByPlaceholderText(/Instruction for the LLM/), { target: { value: "Say hi" } });
    fireEvent.click(saveButton());
    const saved = onSave.mock.calls[0][0].steps[0];
    expect([saved.step_type, saved.tool_name, saved.tool_hint, saved.tool_args]).toEqual(["text", undefined, undefined, undefined]);
  });

  it("preview shows fixed steps as running without the model", () => {
    const steps = [
      step({ step_type: "fixed", tool_name: "get_current_datetime", tool_args: {} }),
      step({ instruction: "Say what day it is" }),
      step({ step_type: "tool", tool_name: "web_search", tool_hint: "news" }),
      step({ step_type: "fixed", tool_name: "write_file", tool_args: { path: "/b/x.md", content: "{{step3}}" } }),
    ];
    const preview = compileStepsPreview(steps);
    expect(preview).toContain("Step 1 — Runs without the model: `get_current_datetime` with {}");
    expect(preview).toContain('Step 4 — Runs without the model: `write_file` with {"path":"/b/x.md","content":"{{step3}}"}');
    expect(preview).toContain("Steps 2–3 — sent to the model:");
    expect(preview).toContain("STEP 1 — Say what day it is");
    expect(preview).toContain("Call tool: web_search");
    // Without fixed steps: the same preview as before.
    expect(compileStepsPreview(steps.slice(1, 3))).toBe(
      "Execute the following 2 steps IN ORDER. Do not skip any step.\nAfter each step output: ✓ Step N complete: [one line summary]\n\n" +
      "STEP 1 — Say what day it is\n\nSTEP 2 — \nCall tool: web_search\nArguments hint: news");
  });

  it("fixed steps' tools are included in the job's tool names", () => {
    expect(jobToolNames([
      step({ step_type: "tool", tool_name: "web_search" }), step({ step_type: "fixed", tool_name: "run_python", tool_args: {} }),
      step({ instruction: "x" }), step({ step_type: "fixed", tool_name: "web_search", tool_args: {} }),
    ])).toEqual(["web_search", "run_python"]);
    // The code switch is offered for a fixed run_python step.
    renderForm([step({ step_type: "fixed", tool_name: "run_python", tool_args: { code: "print(1)" } })]);
    fireEvent.click(screen.getByRole("button", { name: /Advanced/ }));
    expect(screen.getByRole("checkbox", { name: /run code/ })).toBeInTheDocument();
    // The summary of the job's tools names it too.
    expect(screen.getByRole("button", { name: /Advanced/ })).toHaveTextContent("run_python");
  });
});

describe("an empty text step", () => {
  it("is flagged and blocks saving until it has an instruction", async () => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async (cmd: string) => cmd === "list_builtin_tools" ? BUILTINS
      : cmd === "get_spec_tools" || cmd === "list_mcp_servers" ? [] : null);
    renderForm([step({ instruction: "Say hi" }), step({ instruction: "" })]);
    expect(await screen.findByRole("alert")).toHaveTextContent("Step 2 has no instruction yet");
    await waitFor(() => expect(saveButton()).toBeDisabled());
    fireEvent.change(screen.getAllByPlaceholderText(/Instruction for the LLM/)[1], { target: { value: "Write it up" } });
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
    expect(saveButton()).toBeEnabled();
  });
});

describe("tools from another profile", () => {
  const spec = (id: string) => ({ id, title: id.toUpperCase(), base_url: "https://x", spec_json: "{}", enabled: true });
  const SPECS = [spec("a"), spec("b")];
  const general = { id: "p", name: "General", enabledOpenapiSpecIds: ["a"], enabledMcpServerIds: [], enabledTools: {} };
  function renderWithProfile(steps: JobStep[]) {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockImplementation(async (cmd: string) => {
      if (cmd === "list_builtin_tools") return BUILTINS;
      if (cmd === "get_spec_tools") return SPECS.map(s => ({ id: s.id, title: s.title, tool_count: 1,
        tools: [{ name: `${s.id}_get`, description: `${s.title} lookup`, method: "GET", path: "/x", parameters: { type: "object" } }] }));
      if (cmd === "list_mcp_servers") return [];
      return null;
    });
    const job = { id: "j1", name: "Daily", enabled: true, schedule: { type: "Manual" }, prompt: "", model: "m", profile_id: "p",
      system_prompt: null, enabled_builtin_tools: [], output_file: null, created_at: "", last_run_at: null, steps } as unknown as ScheduledJob;
    render(<JobForm job={job} models={["m"]} profiles={[general] as never} globalOpenapiSpecs={SPECS as never} globalMcpServers={[]}
      globalEnabledTools={{}} globalAllowedDirs={[]} globalFullDiskAccess={false} globalWebReaderFallback={false}
      servers={[]} onSave={vi.fn()} onCancel={vi.fn()} />);
  }

  it("the tool picker only offers tools the job's profile has", async () => {
    renderWithProfile([step({ step_type: "tool" })]);
    fireEvent.focus(screen.getByPlaceholderText(/Search tools…|Loading tools…/));
    expect(await screen.findByRole("button", { name: /^a_get/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^web_search/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^b_get/ })).toBeNull();
  });

  it("a tool step naming a tool the job can't run shows why and disables save", async () => {
    renderWithProfile([step({ step_type: "tool", tool_name: "b_get" }), step({ instruction: "Write it up" })]);
    expect(await screen.findByRole("alert")).toHaveTextContent("b_get is not available to this job");
    await waitFor(() => expect(saveButton()).toBeDisabled());
  });
});

describe("a run's trace", () => {
  it("marks fixed steps as run without the model", async () => {
    const { RunRow } = await import("../JobsPanel");
    const { container } = render(<RunRow run={{
      id: "r", job_id: "j", job_name: "Briefing", started_at: "2026-12-18T07:00:00Z", finished_at: "2026-12-18T07:01:00Z",
      duration_ms: 60000, status: "Success", output: "Done.", error: null, profile_name: null,
      trace: [
        { step: 0, llm_text: "Step 1: Get the date", without_model: true,
          tool_calls: [{ name: "get_current_datetime", args: "{}", result: "2026-12-18 07:00", failed: false, error_kind: null }] },
        { step: 1, llm_text: "It is Friday.", tool_calls: [] },
      ],
    }} />);
    fireEvent.click(screen.getByTestId("run-outcome"));
    fireEvent.click(screen.getByRole("button", { name: /Debug trace/ }));
    const steps = container.querySelectorAll(".job-trace-step");
    expect(steps[0]).toHaveTextContent("Run without the model");
    expect(steps[0]).not.toHaveTextContent("LLM");
    expect(steps[1]).toHaveTextContent("LLM");
    expect(steps[1]).not.toHaveTextContent("Run without the model");
  });
});

describe("the steps diagram", () => {
  it("draws fixed calls and model runs in order, with what each uses", async () => {
    const { StepFlow } = await import("../JobsPanel");
    render(<StepFlow steps={[
      step({ step_type: "fixed", tool_name: "police_crimes", tool_args: { date: "{{last_month}}" }, instruction: "Get crimes" }),
      step({ instruction: "Write a five-line briefing from the results above." }),
      step({ step_type: "tool", tool_name: "web_search", tool_hint: "news" }),
      step({ step_type: "fixed", tool_name: "write_file", tool_args: { path: "/b/{{today}}.md", content: "{{step3}}" } }),
    ]} />);
    const diagram = screen.getByRole("list", { name: "How this job runs" });
    const boxes = within(diagram).getAllByRole("listitem");
    expect(boxes).toHaveLength(3);
    expect(boxes[0]).toHaveTextContent("Step 1");
    expect(boxes[0]).toHaveTextContent("No model");
    expect(boxes[0]).toHaveTextContent("police_crimes");
    expect(boxes[0]).toHaveTextContent("Get crimes");
    expect(boxes[1]).toHaveTextContent("Steps 2–3");
    expect(boxes[1]).toHaveTextContent("Model");
    expect(boxes[1]).toHaveTextContent("Write a five-line briefing");
    expect(boxes[1]).toHaveTextContent("web_search");
    expect(boxes[1]).toHaveTextContent("Reads the output of step 1");
    expect(boxes[2]).toHaveTextContent("write_file");
    expect(boxes[2]).toHaveTextContent("Uses step 3");
    expect(boxes[2]).toHaveTextContent("{{today}}");
  });

  it("marks a tool the job can't run, and an empty step", async () => {
    const { StepFlow } = await import("../JobsPanel");
    render(<StepFlow available={new Set(["get_current_datetime", "write_file"])} steps={[
      step({ step_type: "fixed", tool_name: "get_current_datetime", tool_args: {} }),
      step({ step_type: "tool", tool_name: "police_crime_crimecategories" }),
      step({ step_type: "fixed", tool_name: "write_file", tool_args: { path: "/b/x.md", content: "{{step2}}" } }),
      step({ instruction: "  " }),
    ]} />);
    const boxes = within(screen.getByRole("list", { name: "How this job runs" })).getAllByRole("listitem");
    expect(boxes[1]).toHaveTextContent("police_crime_crimecategories (not available to this job)");
    expect(boxes[0]).not.toHaveTextContent("not available");
    expect(boxes[2]).not.toHaveTextContent("not available");
    expect(boxes[3]).toHaveTextContent("(no instruction yet)");
  });

  it("shows a job without fixed steps as one model run", async () => {
    const { StepFlow } = await import("../JobsPanel");
    render(<StepFlow steps={[step({ instruction: "a" }), step({ step_type: "tool", tool_name: "web_search" })]} />);
    const boxes = within(screen.getByRole("list", { name: "How this job runs" })).getAllByRole("listitem");
    expect(boxes).toHaveLength(1);
    expect(boxes[0]).toHaveTextContent("Steps 1–2");
    expect(boxes[0]).not.toHaveTextContent("Reads the output");
  });
});
