//! The client side of Korat: the state the upstream renderer kept in React and `src/lib`, and its link to the host.
//!
//! Views are written with `fluent::el`: a function from `&mut App` to an `El<App>`.

mod app;
pub mod acting;
pub mod i18n;
pub mod doc;
pub mod memory_pool;
pub mod conversation_bodies;
pub mod conversation_sync;
pub mod conversation_forks;
pub mod conversation_branches;
pub mod conversation_tree;
pub mod selection;
pub mod drafts;
pub mod workspaces;
pub mod machine_shells;
pub mod ui_store;
pub mod timers;
pub mod presets;
pub mod reach;
pub mod tool_defaults;
pub mod tool_lock;
pub mod task_tools;
pub mod model_capabilities;
pub mod agent_roles;
pub mod settings_flags;
pub mod auto_compact;
pub mod appearance;
pub mod side_panes;
pub mod shortcuts;
pub mod look;
pub mod file_mention;
pub mod pins;
pub mod runs;

pub use app::{App, Channel, StartOptions, Task};
pub use i18n::{t, tf};
pub use agent_host::conversation_edit::ConversationEdit;
pub use agent_host::model;
pub use agent_host::askpass_main;
pub use agent_host::browser_page_label;
#[cfg(debug_assertions)]
pub use agent_host::tool_words;
/// MCP servers the app that embeds the client puts in while it runs.
pub use agent_host::workflow_tools;
/// Keys of providers the app that embeds the client keeps itself.
pub use agent_host::outside_keys;
pub use agent_host::ssh_machine;
/// The sign-in to a ChatGPT account, for the app that embeds the client to use for its own requests.
pub use agent_host::codex_oauth;

/// How many threads the host runs its tasks on, before [`App::start`]: see `tauri::async_runtime::set_worker_threads`.
pub fn set_host_threads(threads: usize) {
    tauri::async_runtime::set_worker_threads(threads);
}
pub use agent_host::native::{prepare_process, Host, HostConfig, StartError};

/// What a view file starts with.
pub mod prelude {
    pub use crate::{model, t, tf, App, Channel, Task};
    pub use fluent::el::*;
    pub use fluent::theme::*;
    pub use fluent::ui::{rect, CursorKind, Icon, Key, KeyPress, Rect, Ui};
    pub use fluent::TextEdit;
    pub use serde_json::{json, Value};
    pub use std::rc::Rc;
    pub use std::sync::Arc;

    pub type E = fluent::el::El<App>;
    pub type MenuItem = fluent::el::MenuRow<App>;
}
