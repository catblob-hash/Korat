//! Conversation templates.
//!
//! A template is a saved message queue that can be replayed as the opening
//! history of a conversation or of a subagent role.
//!
//! Capture reads settled trunk rows only. A streaming row is the source's
//! current round, half written, and not history a template should claim.

use crate::{conversation_fork::fork_contexts, model::ContextItem};

/// The token a template's user messages use to say where the caller's own input
/// belongs. Only `agent_spawn` substitutes it; applying a template to a
/// conversation leaves it verbatim, because there is no input to place.
pub const INPUT_PLACEHOLDER: &str = "{input}";

/// Copies a template body for a conversation, renewing every id. An empty
/// template instantiates to an empty history rather than an error: a template
/// with nothing in it is a legal, if useless, template.
pub fn instantiate(contexts: &[ContextItem]) -> Result<Vec<ContextItem>, String> {
    let Some(last) = contexts.last() else {
        return Ok(Vec::new());
    };
    let mut instantiated =
        fork_contexts(contexts, last.id(), crate::conversation_fork::template_id)?;
    // A fork carries the provider call id over, because a fork happens once into
    // a conversation of its own. A template does not: the same body can be
    // applied twice into one conversation, and then both copies would claim the
    // same id — two `tool_use` blocks with one id in a single request. Cards
    // placed from a template therefore mint a digest from their own fresh id,
    // which is unique by construction.
    for context in &mut instantiated {
        if let ContextItem::Tool {
            provider_call_id, ..
        } = context
        {
            *provider_call_id = None;
        }
    }
    Ok(instantiated)
}

/// Takes a conversation's trunk as a template body.
///
/// The rows are kept exactly as they are: real results, diffs, images,
/// durations and subagent records.
///
/// An empty history is refused: the host refuses an empty template on every
/// other path too, and a preset that opened with nothing would be no template.
pub fn capture(contexts: &[ContextItem]) -> Result<Vec<ContextItem>, String> {
    if contexts.is_empty() {
        return Err(crate::ui_text::pick("这段对话还没有消息，不能作为对话模板", "This conversation has no messages yet, so it cannot become a template").into());
    }
    Ok(contexts.to_vec())
}

/// How many `{input}` placeholders the template's user messages hold in total.
fn placeholder_count(contexts: &[ContextItem]) -> usize {
    contexts
        .iter()
        .filter_map(|context| match context {
            ContextItem::User { content, .. } => Some(content),
            _ => None,
        })
        .map(|content| content.matches(INPUT_PLACEHOLDER).count())
        .sum()
}

/// Places a subagent's task into its seeded template history.
///
/// Exactly one `{input}` across all of the template's user messages substitutes
/// in place, and nothing is appended. Zero placeholders append the task as a
/// final user message, which is also what a child with no template gets. Two or
/// more are ignored and likewise append: several placeholders give no single
/// answer to which one the caller meant, and quietly filling all of them would
/// repeat the task as many times as the template happens to mention it.
///
/// `new_id` and `created_at` are supplied by the caller so this stays a pure
/// function over the seeding decision, which is the part worth testing.
pub fn seed_with_task(
    contexts: Vec<ContextItem>,
    task: &str,
    new_id: impl FnOnce(&str) -> String,
    created_at: String,
) -> Vec<ContextItem> {
    let mut contexts = contexts;
    if placeholder_count(&contexts) == 1 {
        for context in &mut contexts {
            if let ContextItem::User { content, .. } = context {
                if content.contains(INPUT_PLACEHOLDER) {
                    *content = content.replacen(INPUT_PLACEHOLDER, task, 1);
                    return contexts;
                }
            }
        }
    }
    contexts.push(ContextItem::User {
        id: new_id("subagent-task"),
        content: task.to_owned(),
        images: Vec::new(),
        files: Vec::new(),
        created_at,
    });
    contexts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::default_document,
        state::AppState,
        storage::validate_save_transition,
    };

    /// Puts `contexts` into a second conversation and asks whether the document
    /// would save. This is the gate a renderer-side copy fails.
    fn saves_into_a_second_conversation(
        contexts: Vec<ContextItem>,
        state: &AppState,
    ) -> Result<(), String> {
        let previous = default_document();
        let mut next = previous.clone();
        let mut target = previous.workspaces[0].conversations[0].clone();
        target.id = "conv_template_target".into();
        target.contexts = contexts;
        target.branches.clear();
        next.workspaces[0].conversations.push(target);
        validate_save_transition(&previous, &next, state).map(|_| ())
    }

    #[test]
    fn an_instantiated_template_carries_tool_cards_the_target_can_persist() {
        let document = default_document();
        let workspace = &document.workspaces[0];
        let body = &workspace.conversations[0].contexts;
        assert!(
            body.iter().any(|c| matches!(c, ContextItem::Tool { .. })),
            "invalid fixture: the template's text must hold a tool card, or this test proves nothing"
        );
        let state = AppState::default();

        let instantiated = instantiate(body)
            .expect("applying the template should not fail");

        assert_eq!(instantiated.len(), body.len(), "the whole template must be copied");
        assert!(
            instantiated
                .iter()
                .zip(body)
                .all(|(copy, source)| copy.id() != source.id()),
            "every context must get a new identity"
        );
        saves_into_a_second_conversation(instantiated, &state)
            .expect("the applied text must be storable");
    }

    #[test]
    fn a_captured_conversation_keeps_its_tool_cards_and_applies_into_another() {
        let document = default_document();
        let workspace = &document.workspaces[0];
        let body = &workspace.conversations[0].contexts;
        assert!(
            body.iter().any(|c| matches!(c, ContextItem::Tool { .. })),
            "invalid fixture: the conversation must hold a tool card, or this test proves nothing"
        );

        let captured = capture(body).expect("a conversation with messages can become a template");
        assert_eq!(&captured, body, "what is captured is the host's own history, every context as it is");
        crate::storage::validate_template_contexts(&captured).expect("the captured text must be a valid template");

        let state = AppState::default();
        let instantiated = instantiate(&captured)
            .expect("a captured template must be applicable");
        saves_into_a_second_conversation(instantiated, &state)
            .expect("a tool card captured and applied must be storable in the target conversation");
    }

    #[test]
    fn an_empty_conversation_is_not_captured() {
        let error = capture(&[]).expect_err("an empty conversation cannot become a template");
        assert!(!error.is_empty(), "the refusal must give its reason");
    }

    #[test]
    fn an_empty_template_instantiates_to_an_empty_history() {
        let instantiated =
            instantiate(&[]).expect("an empty template is a valid template");
        assert!(instantiated.is_empty());
    }

    fn user(id: &str, content: &str) -> ContextItem {
        ContextItem::User {
            id: id.into(),
            content: content.into(),
            images: Vec::new(),
            files: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".into(),
        }
    }

    fn assistant(id: &str, content: &str) -> ContextItem {
        ContextItem::Assistant {
            id: id.into(),
            content: content.into(),
            round: None,
            model_turn_id: None,
            interrupted: false,
            sources: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".into(),
        }
    }

    fn seeded(contexts: Vec<ContextItem>, task: &str) -> Vec<ContextItem> {
        seed_with_task(
            contexts,
            task,
            |prefix| format!("{prefix}_new"),
            "2026-01-01T00:00:00Z".into(),
        )
    }

    fn bodies(contexts: &[ContextItem]) -> Vec<&str> {
        contexts
            .iter()
            .map(|context| match context {
                ContextItem::User { content, .. } | ContextItem::Assistant { content, .. } => {
                    content.as_str()
                }
                _ => "",
            })
            .collect()
    }

    #[test]
    fn one_placeholder_substitutes_in_place_and_appends_nothing() {
        let seeded = seeded(
            vec![user("a", "Review this: {input}"), assistant("b", "Sure.")],
            "the diff",
        );
        assert_eq!(bodies(&seeded), ["Review this: the diff", "Sure."]);
    }

    #[test]
    fn the_placeholder_may_sit_in_any_user_message() {
        let seeded = seeded(
            vec![
                user("a", "You are a reviewer."),
                assistant("b", "Understood."),
                user("c", "Now review {input} carefully."),
            ],
            "PR 12",
        );
        assert_eq!(
            bodies(&seeded),
            [
                "You are a reviewer.",
                "Understood.",
                "Now review PR 12 carefully."
            ]
        );
    }

    #[test]
    fn no_placeholder_appends_the_task_as_the_final_user_message() {
        let seeded = seeded(vec![user("a", "You are a reviewer.")], "review this");
        assert_eq!(bodies(&seeded), ["You are a reviewer.", "review this"]);
        assert!(matches!(seeded[1], ContextItem::User { .. }));
    }

    #[test]
    fn two_placeholders_are_ignored_and_the_task_is_appended_verbatim() {
        // Both survive untouched: ignoring the mechanism means leaving the text
        // alone, not blanking placeholders the user can still see and fix.
        let seeded = seeded(
            vec![user("a", "{input}"), user("b", "again: {input}")],
            "the task",
        );
        assert_eq!(bodies(&seeded), ["{input}", "again: {input}", "the task"]);
    }

    #[test]
    fn two_placeholders_in_one_message_are_ignored_too() {
        // The rule counts across the whole template, not per message.
        let seeded = seeded(vec![user("a", "{input} and {input}")], "the task");
        assert_eq!(bodies(&seeded), ["{input} and {input}", "the task"]);
    }

    #[test]
    fn a_placeholder_outside_a_user_message_does_not_count() {
        // Only user messages carry the caller's input, so an assistant example
        // that happens to mention the token is prose, not a slot.
        let seeded = seeded(
            vec![
                user("a", "Review {input}."),
                assistant("b", "I saw {input}."),
            ],
            "PR 12",
        );
        assert_eq!(bodies(&seeded), ["Review PR 12.", "I saw {input}."]);
    }

    #[test]
    fn an_empty_template_reduces_to_the_task_alone() {
        let seeded = seeded(Vec::new(), "just the task");
        assert_eq!(bodies(&seeded), ["just the task"]);
    }
}
