import { describe, it, expect } from "vitest";
import { isFixedStep, type JobStep, type ScheduledJob, type TraceStep } from "../jobTypes";

describe("job steps", () => {
  it("jobTypes accepts fixed steps and old jobs", () => {
    const fixed: JobStep = {
      id: "f1", step_type: "fixed", tool_name: "weather_forecast",
      tool_args: { location: "SW1A 1AA", when: "{{today}}" },
    };
    // A job saved before fixed steps: no tool_args anywhere.
    const old = JSON.parse(`{"steps":[{"id":"s1","step_type":"text","instruction":"Hi"},
      {"id":"s2","step_type":"tool","tool_name":"read_file","tool_hint":"path=/x"}]}`) as Pick<ScheduledJob, "steps">;
    expect(isFixedStep(fixed)).toBe(true);
    expect(old.steps!.map(isFixedStep)).toEqual([false, false]);
    expect(old.steps![1].tool_args).toBeUndefined();
    const trace: TraceStep = { step: 0, llm_text: null, tool_calls: [], without_model: true };
    expect(trace.without_model).toBe(true);
  });
});
