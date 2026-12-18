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
}

export interface JobStep {
  id: string;
  step_type: "text" | "tool";
  instruction?: string;
  tool_name?: string;
  tool_hint?: string;
}

export interface JobProfileContext {
  ollama_host: string;
  allowed_dirs: string[];
  full_disk_access: boolean;
  openapi_specs: JobOpenAPISpec[];
  mcp_servers: JobMCPServer[];
  disabled_mcp_tools: string[];
  snapshot_at: string;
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
}

export interface TraceToolCall {
  name: string;
  args: string;
  result: string | null;
}

export interface TraceStep {
  step: number;
  llm_text: string | null;
  tool_calls: TraceToolCall[];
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
}
