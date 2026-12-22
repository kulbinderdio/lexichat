//! Fixed job steps: tool calls whose arguments are stored as JSON, which LexiChat makes itself,
//! in order, with no model involved. Only `text` and `tool` steps go to the model.

#[cfg(test)]
mod tests {
    use crate::jobs::{compile_steps, JobStep};

    fn step(id: &str, step_type: &str, instruction: Option<&str>, tool: Option<&str>, hint: Option<&str>) -> JobStep {
        serde_json::from_value(serde_json::json!({
            "id": id, "step_type": step_type, "instruction": instruction, "tool_name": tool, "tool_hint": hint,
        })).unwrap()
    }

    // ── Phase 1: data model and compatibility ─────────────────────────────────

    /// Written before fixed steps existed: what text and tool steps compile to must not change.
    #[test]
    fn compile_steps_unchanged_for_text_and_tool_steps() {
        let steps = vec![
            step("a", "text", Some("Look at the inbox"), None, None),
            step("b", "tool", Some("Read the notes"), Some("read_file"), Some("path=/tmp/notes.md")),
            step("c", "tool", None, Some("get_current_datetime"), Some("   ")),
            step("d", "text", Some("  Write a summary  "), None, None),
        ];
        assert_eq!(compile_steps(&steps), "Execute the following 4 steps IN ORDER. Do not skip any step.\n\
After each step output: checkmark Step N complete: [one line summary]\n\n\
STEP 1 — Look at the inbox\n\n\
STEP 2 — Read the notes\nCall tool: read_file\nArguments hint: path=/tmp/notes.md\n\n\
STEP 3 — \nCall tool: get_current_datetime\n\n\
STEP 4 — Write a summary");
        assert_eq!(compile_steps(&steps[..1]), "Execute the following 1 step IN ORDER. Do not skip any step.\n\
After each step output: checkmark Step N complete: [one line summary]\n\n\
STEP 1 — Look at the inbox");
    }

    /// A job saved by the current version, before fixed steps.
    const OLD_JOB: &str = r#"{
        "id": "j1", "name": "Morning", "enabled": true, "schedule": { "type": "Manual" },
        "prompt": "", "model": "m", "system_prompt": null, "enabled_builtin_tools": [],
        "output_file": null, "created_at": "2026-12-01T08:00:00Z", "last_run_at": null,
        "steps": [
            { "id": "s1", "step_type": "text", "instruction": "Say hello" },
            { "id": "s2", "step_type": "tool", "instruction": "Read it", "tool_name": "read_file", "tool_hint": "path=/x" }
        ]
    }"#;

    #[test]
    fn old_job_without_tool_args_loads_unchanged() {
        let job: crate::jobs::ScheduledJob = serde_json::from_str(OLD_JOB).unwrap();
        assert_eq!(job.steps.len(), 2);
        assert!(job.steps.iter().all(|s| s.tool_args.is_none()));
        assert_eq!(job.steps[1].tool_name.as_deref(), Some("read_file"));
        assert_eq!(job.steps[1].tool_hint.as_deref(), Some("path=/x"));
    }

    #[test]
    fn fixed_step_round_trips_through_json() {
        let fixed: JobStep = serde_json::from_value(serde_json::json!({
            "id": "f1", "step_type": "fixed", "instruction": "Get crimes", "tool_name": "police_street_crimes",
            "tool_args": { "lat": 51.5, "lng": -0.12, "date": "{{last_month}}", "nested": { "a": [1, "{{step1}}"] } },
        })).unwrap();
        let back: JobStep = serde_json::from_str(&serde_json::to_string(&fixed).unwrap()).unwrap();
        assert_eq!(back.step_type, "fixed");
        assert_eq!(back.tool_name.as_deref(), Some("police_street_crimes"));
        assert_eq!(back.tool_args, fixed.tool_args);
        assert_eq!(back.tool_args.unwrap()["nested"]["a"][1], "{{step1}}");
    }

    #[test]
    fn old_job_run_without_new_trace_field_loads() {
        let run: crate::jobs::JobRun = serde_json::from_value(serde_json::json!({
            "id": "r1", "job_id": "j1", "job_name": "Morning",
            "started_at": "2026-12-01T08:00:00Z", "finished_at": "2026-12-01T08:01:00Z", "duration_ms": 60000,
            "status": "Success", "output": "Hello", "error": null,
            "trace": [{ "step": 0, "llm_text": "Hi", "tool_calls": [{ "name": "read_file", "args": "{}", "result": "x" }] }],
        })).unwrap();
        assert_eq!(run.trace.len(), 1);
        assert!(!run.trace[0].without_model);
    }
}
