//! A second conversation on screen: the one in the side panel, beside the one the page is about.
//!
//! Everything a conversation's view, its composer and what they start do is about "the active conversation". While the side one's
//! part of the page is built, that is the side one ([`App::as_conversation`]), and so it is for whatever comes of it later: its
//! handlers and painters run as it (`fluent::el::scoped`, which also keeps its keys apart from the other's), and so do the jobs,
//! timers and answers they wait for.

use std::any::Any;

use crate::app::Boxed;
use crate::App;

/// Which conversation something runs as, other than the one the page is about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Acting {
    pub(crate) workspace_id: String,
    pub(crate) conversation_id: String,
    scope: u64,
}

impl Acting {
    /// What `job` is when it runs as this conversation. By then it may have become the one the page is about, or be gone.
    pub(crate) fn carry(acting: &Option<Self>, job: Boxed) -> Boxed {
        match acting.clone() {
            None => job,
            Some(acting) => Box::new(move |app| app.run_as(Some(acting), job)),
        }
    }
}

/// What is kept of each conversation on screen, where it once was kept of the one there was: the last few of them.
pub struct ByConversation<T>(Vec<(String, T)>);

impl<T> Default for ByConversation<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T: Default> ByConversation<T> {
    pub fn of(&mut self, conversation_id: &str) -> &mut T {
        const KEPT: usize = 4;
        let at = self.0.iter().position(|(id, _)| id == conversation_id).unwrap_or_else(|| {
            if self.0.len() >= KEPT {
                self.0.remove(0);
            }
            self.0.push((conversation_id.to_owned(), T::default()));
            self.0.len() - 1
        });
        &mut self.0[at].1
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

fn enter_scope(app: &mut dyn Any, scope: u64) {
    if let Some(app) = app.downcast_mut::<App>() {
        app.acting = app.scopes.get(&scope).cloned();
    }
}

impl App {
    /// Which conversation this runs as, for what is asked now and answered in another place: a window it opens.
    pub fn acting(&self) -> Option<Acting> {
        self.acting.clone()
    }

    /// Whether this runs as the side panel's conversation.
    pub fn is_beside(&self) -> bool {
        self.acting.is_some()
    }

    /// Runs `f`, and what comes of it, with this as the active conversation. `None` when there is no such conversation.
    pub fn as_conversation<R>(&mut self, conversation_id: &str, f: impl FnOnce(&mut App) -> R) -> Option<R> {
        let workspace_id = self.workspace_of_conversation(conversation_id)?.id.clone();
        let scope = fluent::el::scoped(0, || fluent::el::hash_key(("conversation beside", conversation_id)));
        let acting = Acting { workspace_id, conversation_id: conversation_id.to_owned(), scope };
        self.scopes.insert(scope, acting.clone());
        fluent::el::on_enter_scope(enter_scope);
        Some(self.act(Some(acting), f))
    }

    /// Runs `f` as what [`Self::acting`] said, unless that has become the active conversation itself.
    pub fn run_as<R>(&mut self, acting: Option<Acting>, f: impl FnOnce(&mut App) -> R) -> R {
        let acting = acting.filter(|acting| self.main_conversation_id().as_deref() != Some(acting.conversation_id.as_str()));
        self.act(acting, f)
    }

    /// Runs `f` for the page itself, whatever this runs as.
    pub fn as_main<R>(&mut self, f: impl FnOnce(&mut App) -> R) -> R {
        self.act(None, f)
    }

    fn act<R>(&mut self, acting: Option<Acting>, f: impl FnOnce(&mut App) -> R) -> R {
        let scope = acting.as_ref().map_or(0, |acting| acting.scope);
        let before = std::mem::replace(&mut self.acting, acting);
        let answer = fluent::el::scoped(scope, || f(self));
        self.acting = before;
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::test_support::{app_with, conversation, pump_until, text};
    use serde_json::Value;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    fn app(tag: &str) -> (App, String) {
        let mut app = app_with(Arc::new(|_, _| Ok(Value::Null)), tag);
        for id in ["b", "a"] {
            let mut c = conversation(id);
            c.contexts = vec![text(&format!("{id}-u"), "user")];
            app.doc.workspaces[0].conversations.insert(0, c.into());
        }
        let workspace = app.doc.workspaces[0].id.clone();
        app.select_conversation(&workspace, "a");
        (app, workspace)
    }

    #[test]
    fn what_the_side_conversation_starts_stays_about_it() {
        let (mut app, _) = app("acting");
        static HEARD: AtomicBool = AtomicBool::new(false);
        let (page, side) = (fluent::el::hash_key("box"), app.as_conversation("b", |app| {
            assert_eq!(app.active_conversation_id().as_deref(), Some("b"));
            assert_eq!(app.as_main(|app| app.active_conversation_id()).as_deref(), Some("a"));
            app.update_active_conversation(|conversation| conversation.settings.plan_mode_enabled = true);
            app.set_timer(Duration::from_millis(1), |app| {
                assert_eq!(app.active_conversation_id().as_deref(), Some("b"), "a timer");
                app.spawn(|task| task.post(|app| {
                    assert_eq!(app.active_conversation_id().as_deref(), Some("b"), "a task's answer");
                    HEARD.store(true, Ordering::Relaxed);
                }));
            });
            fluent::el::hash_key("box")
        }).unwrap());
        assert_ne!(page, side, "its keys are its own");
        assert_eq!(app.active_conversation_id().as_deref(), Some("a"));
        pump_until(&mut app, "the timer and the task", |_| HEARD.load(Ordering::Relaxed));
        assert!(app.conversation("b").unwrap().settings.plan_mode_enabled && !app.conversation("a").unwrap().settings.plan_mode_enabled);
        assert!(app.as_conversation("gone", |_| ()).is_none());
    }

    #[test]
    fn opening_another_conversation_from_the_side_one_opens_it_on_the_page() {
        let (mut app, workspace) = app("acting-open");
        app.as_conversation("b", |app| {
            app.select_conversation(&workspace, "b");
            assert!(!app.is_beside());
        });
        assert_eq!(app.active_conversation_id().as_deref(), Some("b"));
        // What it had started as the side one now runs for the page.
        let acting = app.as_conversation("b", |app| app.acting()).unwrap();
        app.run_as(acting, |app| assert!(!app.is_beside() && fluent::el::scope() == 0));
    }
}
