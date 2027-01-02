//! What the window changes about conversations, on its way to the host.
//!
//! A conversation is the host's. `App::doc` holds the object the host last gave, and an edit made here shows at once: it
//! goes to the host as what it changed ([`ConversationEdit`]), the host makes the same change to the conversation as it
//! stands there, and what it then has takes this one's place ([`App::adopt_conversation`]). So whatever comes from the
//! host is taken as it is, with only the edits it has not had yet made to it again.
//!
//! Commands go one after another, in the order they were given, so creation, edits and deletion cannot overtake each
//! other, and what is read back is never older than what was sent.

use std::collections::HashMap;
use std::time::Duration;

use serde_json::{json, Value};

use agent_host::conversation_edit::ConversationEdit;

use crate::doc::{call_host, DocBackend, SerialQueue};
use crate::model::{Conversation, Shared};
use crate::timers::TimerId;
use crate::{App, Task};

/// How long an edit waits for the next one, so a stretch of them is one write.
const EDIT_DEBOUNCE: Duration = Duration::from_millis(250);

/// Edits to one conversation the host has not had yet, oldest first.
struct Unsent {
    workspace_id: String,
    edits: Vec<ConversationEdit>,
    timer: TimerId,
}

#[derive(Default)]
pub(crate) struct ConversationSyncState {
    unsent: HashMap<String, Unsent>,
    /// Why the host last refused a write, by conversation, cleared after one it took.
    failures: HashMap<String, String>,
    queue: Option<SerialQueue>,
}

fn sync(app: &mut App) -> &mut ConversationSyncState {
    app.local::<ConversationSyncState>()
}

/// A failed barrier still lets the command through: the host then refuses it with its own reason, which is the one
/// worth recording.
fn await_workspace(task: &Task, workspace_id: &str) {
    let id = workspace_id.to_owned();
    let holds = task.update(move |app| app.host_holds_workspace(&id));
    if !holds {
        let _ = task.flush_document_store(false);
    }
}

/// The three commands that carry a conversation: straight to the host, as the object it is, or to what stands in for it.
fn load(task: &Task, backend: Option<&DocBackend>, conversation_id: &str) -> Result<Option<Shared<Conversation>>, String> {
    let Some(backend) = backend else { return task.host().conversation(conversation_id) };
    backend("load_conversation", json!({ "conversationId": conversation_id })).and_then(|value| parse("load_conversation", value))
}

fn create(task: &Task, backend: Option<&DocBackend>, workspace_id: &str, conversation: &Conversation) -> Result<Shared<Conversation>, String> {
    let Some(backend) = backend else { return task.host().create_conversation(workspace_id, conversation) };
    backend("create_conversation", json!({ "workspaceId": workspace_id, "conversation": conversation })).and_then(|value| parse("create_conversation", value))
}

fn edit(task: &Task, backend: Option<&DocBackend>, workspace_id: &str, conversation_id: &str, edits: &[ConversationEdit]) -> Result<Shared<Conversation>, String> {
    let Some(backend) = backend else { return task.host().edit_conversation(workspace_id, conversation_id, edits) };
    let edits: Vec<Value> = edits.iter().map(|edit| json!({ "before": edit.before, "after": edit.after })).collect();
    backend("edit_conversation", json!({ "workspaceId": workspace_id, "conversationId": conversation_id, "edits": edits })).and_then(|value| parse("edit_conversation", value))
}

fn parse<T: serde::de::DeserializeOwned>(command: &str, value: Value) -> Result<T, String> {
    serde_json::from_value(value).map_err(|error| format!("{command}: {error}"))
}

/// Takes the host's answer to a write: the conversation as stored, or why it was refused. A refused edit is on screen but
/// not with the host, so the host's own takes its place, and no run uses what the host does not have.
fn settle_write(task: &Task, backend: Option<&DocBackend>, conversation_id: &str, written: Result<Shared<Conversation>, String>) {
    let (stored, failure) = match written {
        Ok(stored) => (Some(stored), None),
        Err(error) => {
            eprintln!("A conversation change could not be written to the host: {error}");
            let reason = if error.trim().is_empty() { "The host refused this conversation write".to_owned() } else { error };
            (load(task, backend, conversation_id).ok().flatten(), Some(reason))
        }
    };
    let id = conversation_id.to_owned();
    task.update(move |app| {
        match failure {
            Some(reason) => sync(app).failures.insert(id, reason),
            None => sync(app).failures.remove(&id),
        };
        if let Some(stored) = stored {
            app.adopt_conversation(stored);
        }
    });
}

impl App {
    fn enqueue_conversation_command(&mut self, job: impl FnOnce(&Task, Option<&DocBackend>) + Send + 'static) {
        let task = self.task();
        let backend = self.doc_backend();
        let queue = sync(self).queue.get_or_insert_with(|| SerialQueue::new("korat-conversation-sync"));
        queue.push(Box::new(move || job(&task, backend.as_ref())));
    }

    /// Puts the host's conversation in the window's place, with the edits it has not had yet made to it again. One whose
    /// body is unloaded takes everything but the body: bringing that back is for when the conversation is opened, not a
    /// side effect of a write's answer.
    pub(crate) fn adopt_conversation(&mut self, mut conversation: Shared<Conversation>) {
        let unloaded = self.unloaded.contains(&conversation.id);
        if unloaded {
            conversation = conversation.without_body().into();
        }
        if let Some(unsent) = sync(self).unsent.get(&conversation.id) {
            for edit in &unsent.edits {
                if unloaded {
                    edit.apply_head(&mut conversation);
                } else {
                    edit.apply(&mut conversation);
                }
            }
        }
        let id = conversation.id.clone();
        let taken = self.update_document_if(|doc| {
            let slot = doc.workspaces.iter_mut().flat_map(|workspace| workspace.conversations.iter_mut()).find(|candidate| candidate.id == id);
            let Some(slot) = slot.filter(|slot| !Shared::same(slot, &conversation)) else { return false };
            *slot = conversation;
            true
        });
        if taken {
            self.mark_body_dirty(&id);
        }
    }

    /// A conversation, a fork's included, was created. `ordered_ids` is the workspace's new sidebar order.
    pub fn sync_conversation_created(&mut self, workspace_id: &str, conversation: Shared<Conversation>, ordered_ids: Vec<String>) {
        let workspace_id = workspace_id.to_owned();
        self.enqueue_conversation_command(move |task, backend| {
            await_workspace(task, &workspace_id);
            let created = create(task, backend, &workspace_id, &conversation);
            let accepted = created.is_ok();
            settle_write(task, backend, &conversation.id, created);
            if accepted {
                if let Err(error) = call_host(task, backend, "reorder_conversations", json!({ "workspaceId": workspace_id, "conversationIds": ordered_ids })) {
                    eprintln!("The order of a new conversation could not be written to the host: {error}");
                }
            }
        });
    }

    /// A conversation was deleted. Edits to it that have not left yet are dropped.
    pub fn sync_conversation_deleted(&mut self, workspace_id: &str, conversation_id: &str) {
        self.take_unsent(conversation_id);
        sync(self).failures.remove(conversation_id);
        let args = json!({ "workspaceId": workspace_id, "conversationId": conversation_id });
        self.enqueue_conversation_command(move |task, backend| {
            if let Err(error) = call_host(task, backend, "delete_conversation", args) {
                eprintln!("A conversation deletion could not be written to the host: {error}");
            }
        });
    }

    /// The window changed a conversation. Edits go out together once there has been none for [`EDIT_DEBOUNCE`].
    pub(crate) fn sync_conversation_edited(&mut self, workspace_id: &str, edit: ConversationEdit) {
        let id = edit.after.id.clone();
        let commit_id = id.clone();
        let timer = self.set_timer(EDIT_DEBOUNCE, move |app| app.commit_conversation(&commit_id));
        let mut edits = match sync(self).unsent.remove(&id) {
            Some(unsent) => {
                self.clear_timer(unsent.timer);
                unsent.edits
            }
            None => Vec::new(),
        };
        match edits.last_mut() {
            // Nothing came between it and the edit before, so the two are one, but for one that changes the timeline: the host
            // may have to leave that out, and nothing else with it.
            Some(last) if Shared::same(&last.after, &edit.before) && last.touches_body() == edit.touches_body() => last.after = edit.after,
            _ => edits.push(edit),
        }
        sync(self).unsent.insert(id, Unsent { workspace_id: workspace_id.to_owned(), edits, timer });
    }

    /// The sidebar order changed, or a conversation moved workspaces.
    pub fn sync_conversations_reordered(&mut self, workspace_id: &str, ordered_ids: Vec<String>) {
        let workspace_id = workspace_id.to_owned();
        self.enqueue_conversation_command(move |task, backend| {
            // Moving a conversation into a project added in the same event is a reorder of that project.
            await_workspace(task, &workspace_id);
            if let Err(error) = call_host(task, backend, "reorder_conversations", json!({ "workspaceId": workspace_id, "conversationIds": ordered_ids })) {
                eprintln!("The conversation order could not be written to the host: {error}");
            }
        });
    }

    fn take_unsent(&mut self, conversation_id: &str) -> Option<(String, Vec<ConversationEdit>)> {
        let unsent = sync(self).unsent.remove(conversation_id)?;
        self.clear_timer(unsent.timer);
        Some((unsent.workspace_id, unsent.edits))
    }

    /// Sends a conversation's edits, those included that are made before its turn in the queue comes.
    pub(crate) fn commit_conversation(&mut self, conversation_id: &str) {
        let id = conversation_id.to_owned();
        self.enqueue_conversation_command(move |task, backend| {
            let taken = id.clone();
            let Some((workspace_id, edits)) = task.update(move |app| app.take_unsent(&taken)) else { return };
            await_workspace(task, &workspace_id);
            let written = edit(task, backend, &workspace_id, &id, &edits);
            settle_write(task, backend, &id, written);
        });
    }

    /// Waits for every command given so far, sending the edits still waiting for more. Call before starting a run, so the
    /// user's message is stored.
    pub fn flush_conversation_sync(&mut self, done: impl FnOnce(&mut App) + Send + 'static) {
        let waiting: Vec<String> = sync(self).unsent.keys().cloned().collect();
        for id in waiting {
            self.commit_conversation(&id);
        }
        self.enqueue_conversation_command(move |task, _| task.post(done));
    }

    /// Reads a conversation from the host in its turn among the writes, so what comes back holds everything sent before.
    /// `done` runs on the queue's thread.
    pub(crate) fn read_conversation(&mut self, conversation_id: &str, done: impl FnOnce(&Task, Result<Option<Shared<Conversation>>, String>) + Send + 'static) {
        let id = conversation_id.to_owned();
        self.enqueue_conversation_command(move |task, backend| {
            let loaded = load(task, backend, &id);
            done(task, loaded);
        });
    }

    /// Reads a conversation from the host and shows it as it is there: after a run, whose rows the host wrote.
    pub(crate) fn refresh_conversation(&mut self, conversation_id: &str) {
        self.read_conversation(conversation_id, |task, loaded| {
            if let Ok(Some(conversation)) = loaded {
                task.post(move |app| app.adopt_conversation(conversation));
            }
        });
    }

    /// Why the host last refused a write to this conversation, until it takes one.
    pub fn conversation_write_failure(&mut self, conversation_id: &str) -> Option<String> {
        sync(self).failures.get(conversation_id).cloned()
    }
}

impl Task {
    /// [`App::flush_conversation_sync`], for a task thread.
    pub fn flush_conversation_sync(&self) {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.post(move |app| {
            app.flush_conversation_sync(move |_| {
                let _ = tx.send(());
            });
        });
        let _ = rx.recv();
    }

    /// [`App::read_conversation`], for a task thread.
    pub(crate) fn read_conversation(&self, conversation_id: &str) -> Result<Option<Shared<Conversation>>, String> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let id = conversation_id.to_owned();
        self.post(move |app| {
            app.read_conversation(&id, move |_, loaded| {
                let _ = tx.send(loaded);
            });
        });
        rx.recv().unwrap_or_else(|_| Err("the app is closing".to_owned()))
    }
}
