//! An edit to a conversation, as what it changed.
//!
//! The window edits the conversation it is showing and hands the edit over as the conversation before it and after it.
//! The host makes the same change to its own, which may hold more by then: a row the run wrote, a title the helper model
//! gave. So an edit never carries what it did not touch, and never puts back what it had not heard of.

use std::collections::{HashMap, HashSet};

use crate::model::{ContextItem, Conversation, ConversationSettings, Shared};

/// One change to a conversation: the same object before and after it.
#[derive(Clone, Debug)]
pub struct ConversationEdit {
    pub before: Shared<Conversation>,
    pub after: Shared<Conversation>,
}

/// Gives `$onto` every listed field that differs between `$before` and `$after`. All fields of the type are named, under
/// `apart` where they are not simply taken over, so that a new one does not compile until it is placed.
macro_rules! take_changed {
    ($type:ident, $before:expr, $after:expr, $onto:expr; $($field:ident),+; apart $($apart:ident),*) => {{
        let $type { $($field: _,)+ $($apart: _,)* } = $after;
        $(if $before.$field != $after.$field {
            $onto.$field = $after.$field.clone();
        })+
    }};
}

impl ConversationEdit {
    /// Whether the edit reaches the timeline or a branch, and not only what the conversation says of itself.
    pub fn touches_body(&self) -> bool {
        self.before.contexts != self.after.contexts || self.before.branches != self.after.branches
    }

    /// Makes the change to `onto`, body included.
    pub fn apply(&self, onto: &mut Conversation) {
        self.apply_head(onto);
        merge(&self.before.contexts, &self.after.contexts, &mut onto.contexts, ContextItem::id);
        merge(&self.before.branches, &self.after.branches, &mut onto.branches, |branch| branch.id.as_str());
    }

    /// Makes the change to everything but the timeline and the branches.
    pub fn apply_head(&self, onto: &mut Conversation) {
        let (before, after) = (&*self.before, &*self.after);
        take_changed!(
            Conversation, before, after, onto;
            title, updated_at, queue_paused, worktrees, run_target, parent_conversation_id, fork_of, handoff_of,
            preset_id, template_id, attached_workspaces, additional_directories;
            apart id, created_at, settings, contexts, branches, queued_messages, user_aborted_tasks
        );
        let (from, to) = (&before.settings, &after.settings);
        take_changed!(
            ConversationSettings, from, to, onto.settings;
            enabled_tools, workflow_tools, hook_ids, skill_ids, mcp_ids, tool_description_file_id, agent_ids, agent_definitions,
            allow_roleless_subagents, web_search, web_search_enabled, subagent_messaging_enabled, reasoning_effort,
            security_level, plan_mode_enabled, global_memory_enabled, project_memory_enabled, skill_tool_enabled,
            mcp_tool_discovery_enabled, host_message_container, file_write_guards_enabled, environment_prompt_enabled,
            compaction_method, legacy_sandbox, tool_lock;
            apart
        );
        merge(&before.queued_messages, &after.queued_messages, &mut onto.queued_messages, |message| message.id.as_str());
        merge(&before.user_aborted_tasks, &after.user_aborted_tasks, &mut onto.user_aborted_tasks, |task| task.id.as_str());
    }
}

/// Makes the change from `before` to `after` to a list that may have moved on: what the edit added, rewrote, took out or
/// reordered. Rows only `onto` has stay behind the row they follow, and a row it no longer has does not come back.
fn merge<T: Clone + PartialEq>(before: &[T], after: &[T], onto: &mut Vec<T>, id: impl Fn(&T) -> &str) {
    if before == after {
        return;
    }
    if onto.as_slice() == before {
        *onto = after.to_vec();
        return;
    }
    let was: HashMap<&str, &T> = before.iter().map(|item| (id(item), item)).collect();
    let held: HashMap<&str, &T> = onto.iter().map(|item| (id(item), item)).collect();
    let mut result: Vec<&T> = Vec::with_capacity(onto.len().max(after.len()));
    for item in after {
        match (was.get(id(item)), held.get(id(item))) {
            // Untouched by the edit, so as the host has it.
            (Some(was), Some(held)) if *was == item => result.push(held),
            // Gone since.
            (Some(_), None) => {}
            _ => result.push(item),
        }
    }
    let placed: HashSet<&str> = result.iter().map(|item| id(item)).collect();
    let mut previous: Option<&str> = None;
    for item in onto.iter() {
        if !placed.contains(id(item)) {
            if was.contains_key(id(item)) {
                // Taken out by the edit.
                continue;
            }
            let at = previous.and_then(|previous| result.iter().position(|held| id(held) == previous)).map_or(0, |at| at + 1);
            result.insert(at, item);
        }
        previous = Some(id(item));
    }
    let merged: Vec<T> = result.into_iter().cloned().collect();
    *onto = merged;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(id: &str, content: &str) -> ContextItem {
        serde_json::from_value(serde_json::json!({ "id": id, "kind": "user", "content": content, "createdAt": "" })).unwrap()
    }

    fn conversation(contexts: &[(&str, &str)]) -> Conversation {
        let mut conversation: Conversation = serde_json::from_value(serde_json::json!({
            "id": "c", "title": "t", "createdAt": "", "updatedAt": "", "settings": { "enabledTools": [] }, "contexts": []
        }))
        .unwrap();
        conversation.contexts = contexts.iter().map(|(id, content)| text(id, content)).collect();
        conversation
    }

    fn edit(before: &Conversation, change: impl FnOnce(&mut Conversation)) -> ConversationEdit {
        let mut after = before.clone();
        change(&mut after);
        ConversationEdit { before: before.clone().into(), after: after.into() }
    }

    fn rows(conversation: &Conversation) -> Vec<(String, String)> {
        conversation
            .contexts
            .iter()
            .map(|item| match item {
                ContextItem::User { id, content, .. } => (id.clone(), content.clone()),
                _ => unreachable!(),
            })
            .collect()
    }

    fn pairs(rows: &[(&str, &str)]) -> Vec<(String, String)> {
        rows.iter().map(|(id, content)| ((*id).to_owned(), (*content).to_owned())).collect()
    }

    #[test]
    fn an_edit_changes_only_what_it_touched() {
        let seen = conversation(&[("a", "1")]);
        let switched = edit(&seen, |conversation| {
            conversation.settings.skill_tool_enabled = !conversation.settings.skill_tool_enabled;
            conversation.queue_paused = true;
        });
        assert!(!switched.touches_body());
        // Meanwhile the host titled it, moved another setting and wrote a row.
        let mut host = conversation(&[("a", "1"), ("b", "2")]);
        host.title = "named by the helper".into();
        host.settings.plan_mode_enabled = true;
        let expected = {
            let mut expected = host.clone();
            expected.settings.skill_tool_enabled = switched.after.settings.skill_tool_enabled;
            expected.queue_paused = true;
            expected
        };
        switched.apply(&mut host);
        assert_eq!(host, expected);
    }

    #[test]
    fn a_timeline_edit_lands_among_rows_the_window_had_not_seen() {
        let seen = conversation(&[("a", "1"), ("b", "2"), ("c", "3")]);
        let mut host = conversation(&[("a", "1"), ("b", "2 rewritten by the host"), ("new", "x"), ("c", "3")]);
        let change = edit(&seen, |conversation| {
            conversation.contexts[0] = text("a", "1 edited");
            conversation.contexts.remove(2);
            conversation.contexts.push(text("d", "4"));
        });
        assert!(change.touches_body());
        change.apply(&mut host);
        assert_eq!(rows(&host), pairs(&[("a", "1 edited"), ("b", "2 rewritten by the host"), ("new", "x"), ("d", "4")]));
    }

    #[test]
    fn a_move_keeps_a_new_row_behind_the_one_it_follows() {
        let seen = conversation(&[("a", "1"), ("b", "2"), ("c", "3")]);
        let mut host = conversation(&[("a", "1"), ("b", "2"), ("after-b", "x"), ("c", "3")]);
        edit(&seen, |conversation| conversation.contexts.rotate_right(1)).apply(&mut host);
        assert_eq!(rows(&host), pairs(&[("c", "3"), ("a", "1"), ("b", "2"), ("after-b", "x")]));
    }

    #[test]
    fn a_row_the_host_dropped_does_not_come_back() {
        let seen = conversation(&[("a", "1"), ("b", "2")]);
        let mut host = conversation(&[("b", "2")]);
        edit(&seen, |conversation| {
            conversation.contexts[0] = text("a", "edited too late");
            conversation.contexts.push(text("c", "3"));
        })
        .apply(&mut host);
        assert_eq!(rows(&host), pairs(&[("b", "2"), ("c", "3")]));
    }

    #[test]
    fn the_queue_takes_an_added_message_and_loses_a_sent_one() {
        let message = |id: &str| serde_json::from_value(serde_json::json!({ "id": id, "content": id, "createdAt": "" })).unwrap();
        let mut seen = conversation(&[]);
        seen.queued_messages = vec![message("one"), message("two")];
        let mut host = seen.clone();
        // Steered into the run before the edit arrived.
        host.queued_messages.remove(0);
        edit(&seen, |conversation| conversation.queued_messages.push(message("three"))).apply(&mut host);
        assert_eq!(host.queued_messages.iter().map(|message| message.id.as_str()).collect::<Vec<_>>(), ["two", "three"]);
    }
}
