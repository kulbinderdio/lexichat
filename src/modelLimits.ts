// Limits and settings kept for one model (harness item 23). Small models need tighter ones than
// large models, so they belong to the model, not to the app or the profile.
import type { ServerConfig } from "./AdminPanel";
import { resolveParams, type ChatParams } from "./ChatParamsPanel";

/** Mirrors `ollama::ModelLimits` in Rust. Whatever is absent keeps the profile's, the chat's or
 *  the built-in value. */
export interface ModelLimits {
  num_ctx?: number;
  reasoning?: "on" | "off";
  max_tools?: number;
  max_steps?: number;
  calls_per_tool?: number;
  web_calls?: number;
  total_calls?: number;
  minutes?: number;
}

export type NumberLimit = Exclude<keyof ModelLimits, "reasoning">;

/** The number fields, as Settings shows them. `usual` is what applies when the field is empty. */
export const NUMBER_LIMITS: { key: NumberLimit; label: string; hint: string; usual: string; max: number }[] = [
  { key: "num_ctx", label: "Context size (tokens)", usual: "profile's", max: 2_000_000,
    hint: "How much the model keeps in view. A size chosen in the chat's own settings comes first." },
  { key: "max_tools", label: "Tools offered at a time", usual: "profile's", max: 200,
    hint: "Small models choose better from fewer tools." },
  { key: "max_steps", label: "Steps", usual: "Tools tab's", max: 1000,
    hint: "Rounds of tool calls before it must answer. Empty uses Max agent steps in the Tools tab, or 25 for a job." },
  { key: "calls_per_tool", label: "Calls to one tool without progress", usual: "8", max: 1000,
    hint: "Counts repeats, failures and answers already seen. Calls that bring something new don't count. A tool that runs other tools (an MCP gateway) counts each of those on its own." },
  { key: "web_calls", label: "Web searches, and pages read", usual: "profile's", max: 1000,
    hint: "The most of each in one turn." },
  { key: "total_calls", label: "All tool calls", usual: "30", max: 1000,
    hint: "The most in one turn, whatever they bring back." },
  { key: "minutes", label: "Minutes", usual: "30", max: 1440,
    hint: "The longest a turn may run. It always gets up to two more minutes to write its answer." },
];

/** `servers` with one limit of one model changed. Undefined (or not a positive number) clears it. */
export function setModelLimit<K extends keyof ModelLimits>(
  servers: ServerConfig[], serverId: string, model: string, key: K, value: ModelLimits[K] | undefined,
): ServerConfig[] {
  return servers.map(s => {
    if (s.id !== serverId) return s;
    const limits: ModelLimits = { ...s.modelLimits?.[model] };
    if (value === undefined || (typeof value === "number" && !(value > 0))) delete limits[key];
    else limits[key] = value;
    const modelLimits = { ...s.modelLimits, [model]: limits };
    if (Object.keys(limits).length === 0) delete modelLimits[model];
    return { ...s, modelLimits };
  });
}

/** The server a model runs on: the one asked for, else the first that offers it. */
export function serverForModel(servers: ServerConfig[], serverId: string | undefined, model: string): ServerConfig | undefined {
  if (serverId) { const s = servers.find(x => x.id === serverId); if (s) return s; }
  return servers.find(s => (s.models ?? []).includes(model)) ?? servers[0];
}

export function limitsFor(servers: ServerConfig[], serverId: string | undefined, model: string): ModelLimits | undefined {
  return serverForModel(servers, serverId, model)?.modelLimits?.[model];
}

/** The context size asked for: one chosen in the chat's or profile's settings, else the model's
 *  own. Undefined when neither is set, so the caller's usual default applies. */
export function chosenContextSize(params: ChatParams, limits: ModelLimits | undefined): number | undefined {
  if (params.numCtx !== undefined || params.contextSize === "long") return resolveParams(params).numCtx;
  return limits?.num_ctx;
}
