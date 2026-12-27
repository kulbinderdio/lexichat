//! Per-run state (harness item 17).
//!
//! Draft emails, chart images, artifacts, token counts and code-mode permissions used to sit in
//! single slots on `AppState`, shared by every run. A job's chart could appear in a chat, a chat
//! could send a job's draft, and a job's tokens were counted against the chat. Each run now has
//! its own `RunContext`, and its own conversation handle: New chat swaps a fresh handle into
//! `AppState`, so a reply still finishing writes into the old one.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, LockResult, Mutex, MutexGuard, Weak};

use crate::ollama::{ArtifactPayload, ToolUiPayload, WireMessage};

/// A conversation's history, shared by the chat and the run writing to it.
pub type Conversation = Arc<History>;

/// The messages, and beside them the summary sent in place of the oldest (harness item 26). The
/// messages are never shortened. Locks like the plain list of messages it mostly is.
pub struct History {
    messages: Mutex<Vec<WireMessage>>,
    pub summary: Mutex<Option<crate::compaction::Summary>>,
}

impl std::ops::Deref for History {
    type Target = Mutex<Vec<WireMessage>>;
    fn deref(&self) -> &Self::Target { &self.messages }
}

impl History {
    /// Drop message `len` and everything after it, and the summary if it covers any of that.
    pub fn truncate(&self, len: usize) {
        self.messages.lock().unwrap().truncate(len);
        let mut summary = self.summary.lock().unwrap();
        if summary.as_ref().is_some_and(|s| s.upto >= len) { *summary = None; }
    }
}

pub fn new_conversation(messages: Vec<WireMessage>) -> Conversation {
    Arc::new(History { messages: Mutex::new(messages), summary: Mutex::new(None) })
}

/// What a tool call left for the chat to show with its result. Taken by the agent loop for the
/// `agent-tool-result` event.
#[derive(Default)]
pub struct RunOutputs {
    pub tool_ui: Option<ToolUiPayload>,
    pub images: Vec<String>,
    pub image_note: Option<String>,
    pub artifact: Option<ArtifactPayload>,
}

/// What Python started by this run may call through code mode's `call_tool`.
pub struct CodeAccess {
    /// The profile lets code call tools.
    pub allowed: bool,
    /// Built-ins callable from code (enabled ones, minus run_python and find_tools).
    pub builtins: HashSet<String>,
    /// Every tool this run was given; code may only list and call these.
    pub tool_names: HashSet<String>,
    pub web: crate::tools::WebOptions,
}

impl Default for CodeAccess {
    fn default() -> Self {
        Self { allowed: false, builtins: HashSet::new(), tool_names: HashSet::new(), web: 10.into() }
    }
}

pub struct RunContext {
    /// Identifies the run to callbacks from the webview (code mode's `call_tool`).
    pub id: u64,
    pub conversation: Conversation,
    pub cancel: Arc<AtomicBool>,
    pub outputs: Mutex<RunOutputs>,
    /// A message compose_email built, waiting for the send tool (its base64 is too big to pass
    /// through the model).
    pub email_draft: Mutex<Option<String>>,
    /// Prompt and completion tokens of this run's model calls.
    pub tokens: Mutex<(u64, u64)>,
    /// Images generated this run, for stable file names.
    pub image_count: Mutex<u32>,
    pub code: Mutex<CodeAccess>,
    /// Notes a job's model asked to keep for its next run; saved only if this one succeeds
    /// (`job_memory`).
    pub job_notes: Mutex<Option<String>>,
    /// The checklist the model keeps with `update_plan` (harness item 27).
    pub plan: Mutex<Option<crate::task_plan::Plan>>,
    /// Where the request this run is working on sits in the conversation.
    pub task: std::sync::atomic::AtomicUsize,
    /// Used in place of the conversation's summary when making one failed. For this run only:
    /// the next message tries again.
    pub stopgap: Mutex<Option<crate::compaction::Summary>>,
    /// The run's record on disk (harness item 20); off unless the caller turns it on.
    pub journal: crate::journal::Journal,
    /// The chat's profile runs its MCP tools without asking ("Run MCP tools without asking").
    /// Chats only: a job's MCP calls still need its grants.
    pub mcp_without_asking: AtomicBool,
    /// The chat window's number for this run (its stream epoch), echoed on `agent-done`: a
    /// stopped run can end after the next one has started, and the window must not take its
    /// "finished" for the new run's. 0 for jobs and tests.
    pub window_turn: std::sync::atomic::AtomicU64,
}

impl RunContext {
    pub fn new(conversation: Conversation, cancel: Arc<AtomicBool>) -> Arc<Self> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Arc::new(Self {
            id: SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            conversation,
            cancel,
            outputs: Mutex::new(RunOutputs::default()),
            email_draft: Mutex::new(None),
            tokens: Mutex::new((0, 0)),
            image_count: Mutex::new(0),
            code: Mutex::new(CodeAccess::default()),
            job_notes: Mutex::new(None),
            plan: Mutex::new(None),
            task: Default::default(),
            stopgap: Mutex::new(None),
            journal: Default::default(),
            mcp_without_asking: AtomicBool::new(false),
            window_turn: Default::default(),
        })
    }

    /// A run over `messages` that is never cancelled (jobs set their own; tests use this).
    pub fn with_messages(messages: Vec<WireMessage>) -> Arc<Self> {
        Self::new(new_conversation(messages), Arc::new(AtomicBool::new(false)))
    }

    /// The run's history (shorthand for `conversation.lock()`).
    pub fn lock(&self) -> LockResult<MutexGuard<'_, Vec<WireMessage>>> {
        self.conversation.lock()
    }

    pub fn take_outputs(&self) -> RunOutputs {
        std::mem::take(&mut *self.outputs.lock().unwrap())
    }

    pub fn add_tokens(&self, prompt: u64, completion: u64) {
        let mut t = self.tokens.lock().unwrap();
        t.0 += prompt;
        t.1 += completion;
    }

    pub fn tokens(&self) -> (u64, u64) {
        *self.tokens.lock().unwrap()
    }
}

/// Runs that callbacks from the webview may need to find, by id. Weak: a finished run is gone.
#[derive(Default)]
pub struct RunRegistry(Mutex<HashMap<u64, Weak<RunContext>>>);

impl RunRegistry {
    pub fn register(&self, run: &Arc<RunContext>) {
        let mut runs = self.0.lock().unwrap();
        runs.retain(|_, r| r.strong_count() > 0);
        runs.insert(run.id, Arc::downgrade(run));
    }

    pub fn find(&self, id: u64) -> Option<Arc<RunContext>> {
        self.0.lock().unwrap().get(&id).and_then(Weak::upgrade)
    }
}

/// How a chat run and a job run differ (harness item 17). Replaces a bare `silent` flag, which
/// stood for several different things.
#[derive(Debug, Clone, PartialEq)]
pub enum RunMode {
    /// A chat: someone is watching and can answer.
    Chat,
    /// A scheduled job: nobody is watching; what it may do was granted in advance.
    Job(crate::policy::JobGrants),
}

impl RunMode {
    /// Stream tokens, tool calls and results to the chat window (and the debug panel).
    pub fn shows_progress(&self) -> bool { matches!(self, RunMode::Chat) }

    /// Nobody can type "continue" or answer a prompt: a model that stops mid-task is nudged, and
    /// a slow script is waited for with a timeout rather than the chat's Stop button.
    pub fn unattended(&self) -> bool { matches!(self, RunMode::Job(_)) }

    /// The run belongs to a chat with its own working-files folder (jobs use a swept temp dir).
    pub fn has_chat_folder(&self) -> bool { matches!(self, RunMode::Chat) }

    /// Who answers approval prompts: the user, or the job's grants.
    pub fn asker(&self) -> crate::policy::Asker {
        match self {
            RunMode::Chat => crate::policy::Asker::User,
            RunMode::Job(grants) => crate::policy::Asker::Job(grants.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Harness item 26: editing an old message must not leave a summary of what was cut away.
    #[test]
    fn cutting_a_chat_back_drops_a_summary_of_the_lost_part() {
        let m = WireMessage { role: "user".into(), content: Some("x".into()), tool_calls: None, tool_call_id: None, name: None, images: None };
        let chat = new_conversation(vec![m; 10]);
        let s = crate::compaction::Summary { upto: 6, text: "s".into(), files: vec![] };
        *chat.summary.lock().unwrap() = Some(s.clone());
        chat.truncate(8);
        assert_eq!(*chat.summary.lock().unwrap(), Some(s));
        chat.truncate(4);
        assert_eq!((chat.lock().unwrap().len(), chat.summary.lock().unwrap().clone()), (4, None));
    }
}
