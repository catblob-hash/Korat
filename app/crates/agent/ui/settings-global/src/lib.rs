//! The Agent's settings, a page each, for the app's settings window: [`page_body`] draws one, [`open`] and [`close`] begin
//! and end its state. [`provider_body`] is one provider's side of the providers page, for the app's own list of them. The
//! two windows opened from a gear beside a workspace or a machine are here too.

pub mod appearance;
pub mod dependencies;
pub mod effects;
pub mod logic;
pub mod machine_dialogs;
pub mod ssh_machine_dialogs;
pub mod permissions_page;
pub mod providers;
mod providers_format {
    pub use crate::providers::format_bytes;
}
pub mod sandbox;
pub mod secret_field;
pub mod shell;
pub mod shortcuts_page;
pub mod usage_page;
pub mod web_search_behavior;
pub mod web_search_page;
pub mod widgets;
pub mod workspace_settings;

pub use effects::{message_type, window_refocused, with_code_theme};
pub use machine_dialogs::{machine_settings_dialog, MachineSettingsProps};
pub use shell::{close, current_view, is_open, open, page_body, provider_body, select_view, SettingsView};
pub use workspace_settings::{workspace_settings_dialog, WorkspaceSettingsProps};

/// The language is one switch for the process, and tests run at once: what asserts on wording holds this while it does.
#[cfg(test)]
pub(crate) fn language_for_test(english: bool) -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    agent_client::i18n::set(if english { agent_client::i18n::Lang::EN } else { agent_client::i18n::Lang::ZH });
    guard
}
