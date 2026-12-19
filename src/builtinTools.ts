import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";

export interface ToolSchema {
  type: string;
  function: { name: string; description: string; parameters: unknown; };
}

/** A built-in tool, from the backend's registry (`tools::registry`): the only place they are defined. */
export interface BuiltinTool {
  name: string;
  label: string;
  icon: string;
  /** "wiki" tools share the wiki switch; the rest have their own checkbox. */
  group: "builtin" | "wiki";
  risk: "read" | "web" | "write" | "approve";
  /** Offered to a chat with no profile. */
  without_profile: boolean;
  /** Off until its global switch is turned on (a security or set-up choice). */
  opt_in: boolean;
  in_jobs: boolean;
  schema: ToolSchema;
}

let loading: Promise<BuiltinTool[]> | null = null;

/** The built-in tools, fetched once. A failure is not kept, so the next call tries again. */
export function loadBuiltinTools(): Promise<BuiltinTool[]> {
  loading ??= invoke<BuiltinTool[]>("list_builtin_tools").then(tools => {
    if (!Array.isArray(tools)) throw new Error("The list of built-in tools could not be loaded.");
    return tools;
  }).catch(e => { loading = null; throw e; });
  return loading;
}

/** The built-in tools for a panel: empty until they have loaded. */
export function useBuiltinTools(): BuiltinTool[] {
  const [tools, setTools] = useState<BuiltinTool[]>([]);
  useEffect(() => {
    let live = true;
    loadBuiltinTools().then(t => { if (live) setTools(t); }, () => {});
    return () => { live = false; };
  }, []);
  return tools;
}

/** Tools with a checkbox of their own. */
export const switchable = (tools: BuiltinTool[]) => tools.filter(t => t.group === "builtin");

/** Whether a tool's global switch is on: opt-in tools must be turned on, the rest turned off. */
export const globallyOn = (t: BuiltinTool, enabled: Record<string, boolean>) =>
  t.opt_in ? enabled[t.name] === true : enabled[t.name] !== false;

/**
 * The built-ins a chat is sent. `profile` is the active profile's switches, or null with no
 * profile: then only the read-only defaults, plus any opt-in tool whose global switch is on.
 * With a profile, its own switches decide, except that an opt-in tool also needs the global one.
 */
export function chatTools(tools: BuiltinTool[], global: Record<string, boolean>,
  profile: Record<string, boolean> | null, wikiEnabled: boolean): ToolSchema[] {
  return tools.filter(t => {
    if (t.group === "wiki") return wikiEnabled;
    if (!profile) return (t.opt_in || t.without_profile) && globallyOn(t, global);
    return profile[t.name] !== false && (!t.opt_in || globallyOn(t, global));
  }).map(t => t.schema);
}

/** The built-ins a job's step can name: opt-in and wiki tools are given to the whole job instead. */
export const jobStepTools = (tools: BuiltinTool[]) =>
  switchable(tools).filter(t => t.in_jobs && !t.opt_in);
