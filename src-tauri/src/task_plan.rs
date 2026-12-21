//! A run's checklist (harness item 27).
//!
//! On long runs the user could not see what was done and what was left, and small models lost
//! track. One tool sets the checklist; it is held on the run, shown in the chat as it changes, and
//! repeated at the end of every request so trimming and summarising never lose it. A run that stops
//! early shows which steps were left undone.
//!
//! The tool is offered only once the model is using tools in a turn: a simple question answered in
//! one step never sees it, so it can't waste a step there.

use serde::{Deserialize, Serialize};

pub const TOOL: &str = "update_plan";
const MAX_STEPS: usize = 10;
const MAX_STEP_CHARS: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status { Pending, InProgress, Completed }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub step: String,
    pub status: Status,
}

pub type Plan = Vec<Step>;

pub fn tool_schema() -> crate::ollama::ToolSchema {
    serde_json::from_value(serde_json::json!({ "type": "function", "function": {
        "name": TOOL,
        "description": "Keep a short checklist for a task that takes several steps, so the user can see \
            your progress. Send the whole list each time: mark a step in_progress when you start it and \
            completed when it is done. Not needed for a quick question. You can call it alongside other tools.",
        "parameters": { "type": "object", "required": ["plan"], "properties": {
            "plan": { "type": "array", "description": format!("The steps, in order (at most {MAX_STEPS})."),
                "items": { "type": "object", "required": ["step", "status"], "properties": {
                    "step": { "type": "string", "description": "What this step does, in a few words." },
                    "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] },
                } } }
        } }
    } })).expect("a valid schema")
}

/// Read a call to the tool: the new checklist, or why it was refused.
pub fn check(args: &serde_json::Value) -> Result<Plan, String> {
    let bad = |why: &str| Err(format!("Error: {why} Send update_plan a 'plan' list of {{\"step\", \"status\"}}, \
        where status is pending, in_progress or completed. The plan was not changed."));
    let Some(items) = args.get("plan").and_then(|p| p.as_array()) else { return bad("there was no 'plan' list."); };
    if items.is_empty() { return bad("the list was empty."); }
    if items.len() > MAX_STEPS { return bad(&format!("it had {} steps; keep it to {MAX_STEPS}.", items.len())); }
    let mut plan = Vec::new();
    for item in items {
        let Ok(mut step) = serde_json::from_value::<Step>(item.clone()) else { return bad("a step could not be read."); };
        step.step = step.step.trim().chars().take(MAX_STEP_CHARS).collect();
        if step.step.is_empty() { return bad("a step had no text."); }
        plan.push(step);
    }
    Ok(plan)
}

/// What the model is told after an update.
pub fn answer(plan: &Plan) -> String {
    let left = plan.iter().filter(|s| s.status != Status::Completed).count();
    if left == 0 { "Plan updated: every step is done. Give your final answer.".into() }
    else { format!("Plan updated: {left} of {} steps left. Carry on with the next one.", plan.len()) }
}

/// Whether any step is still to do.
pub fn unfinished(plan: &Plan) -> bool { plan.iter().any(|s| s.status != Status::Completed) }

/// The checklist as the model sees it at the end of each request.
pub fn reminder(plan: &Plan) -> String {
    let lines: Vec<String> = plan.iter().map(|s| format!("- {}: {}", match s.status {
        Status::Completed => "done", Status::InProgress => "doing", Status::Pending => "to do",
    }, s.step)).collect();
    format!("\n\n[Your plan so far (update it with {TOOL} as you go):\n{}]", lines.join("\n"))
}

/// Add the checklist to the end of a request. It goes on the last message, after trimming and
/// summarising, so it is always there; the saved history is not changed.
pub fn add_to(wire: &mut [crate::ollama::WireMessage], plan: Option<&Plan>) {
    let Some(plan) = plan.filter(|p| !p.is_empty()) else { return };
    if let Some(last) = wire.last_mut().filter(|m| m.role == "tool" || m.role == "user") {
        let text = last.content.get_or_insert_with(String::new);
        text.push_str(&reminder(plan));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_is_read_checked_and_shown() {
        let args = serde_json::json!({ "plan": [
            { "step": "Find the files", "status": "completed" },
            { "step": "  Add up the totals ", "status": "in_progress" },
            { "step": "Write the report", "status": "pending" } ] });
        let plan = check(&args).unwrap();
        assert_eq!(plan[1].step, "Add up the totals");
        assert!(unfinished(&plan));
        assert_eq!(answer(&plan), "Plan updated: 2 of 3 steps left. Carry on with the next one.");
        assert_eq!(reminder(&plan), "\n\n[Your plan so far (update it with update_plan as you go):\n\
            - done: Find the files\n- doing: Add up the totals\n- to do: Write the report]");
        for bad in [serde_json::json!({}), serde_json::json!({ "plan": [] }),
            serde_json::json!({ "plan": [{ "step": "x", "status": "maybe" }] }),
            serde_json::json!({ "plan": [{ "step": " ", "status": "pending" }] })] {
            assert!(check(&bad).unwrap_err().contains("was not changed"), "{bad}");
        }
    }
}
