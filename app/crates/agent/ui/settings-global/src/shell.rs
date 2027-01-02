//! Which page of the Agent's settings is up, and that page's body.

use agent_client::prelude::*;

use crate::logic::session::SettingsSession;
use crate::widgets::*;
use crate::{appearance, dependencies, permissions_page, providers, shortcuts_page, usage_page, web_search_page};

/// The pages, and the retired ids that still lead to one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SettingsView {
    Appearance,
    Providers,
    SearchProviders,
    Shortcuts,
    Usage,
    Dependencies,
    Permissions,
    /// The local helper model: its uses, the build it runs, its prompts. (It was a part of Appearance.)
    LocalModel,
}

impl SettingsView {
    /// Retired view IDs remain valid entry points and redirect to active pages. Execution environments were retired as
    /// a page: a machine's settings open from the gear beside it, and environment variables belong to each workspace.
    pub fn from_wire(id: &str) -> Self {
        match id {
            "web_search" | "search_providers" => Self::SearchProviders,
            "advanced" | "memory" | "general" | "execution_environments" | "appearance" => Self::Appearance,
            "hooks" | "capability_catalog" | "agents" | "conversation_presets" | "mcp" | "skills" | "providers" => Self::Providers,
            "shortcuts" => Self::Shortcuts,
            "usage" => Self::Usage,
            "dependencies" => Self::Dependencies,
            "permissions" => Self::Permissions,
            "local_model" => Self::LocalModel,
            _ => Self::Appearance,
        }
    }

    pub fn key(self) -> u64 {
        self as u64 + 1
    }
}

/// One opening of the window: closing it ends the session and whatever pages asked the host in it.
#[derive(Default)]
pub struct WindowState {
    pub view: Option<SettingsView>,
    pub session: SettingsSession,
}

/// Opens the window on a page, the way `openGlobalSettings(view)` does.
pub fn open(app: &mut App, view: SettingsView) {
    let window = app.local::<WindowState>();
    if window.view.is_none() {
        window.session = SettingsSession::default();
    }
    window.view = Some(view);
    repaint();
}

/// Closes it. Every page's state goes with it, and answers still on their way find themselves stale.
pub fn close(app: &mut App) {
    let view = app_view(app);
    leave_page(app, view);
    *app.local::<WindowState>() = WindowState::default();
    repaint();
}

pub fn is_open(app: &mut App) -> bool {
    app.local::<WindowState>().view.is_some()
}

pub fn current_view(app: &mut App) -> Option<SettingsView> {
    app.local::<WindowState>().view
}

fn app_view(app: &mut App) -> Option<SettingsView> {
    app.local::<WindowState>().view
}

/// What React does when a page unmounts: its state goes, and its running work no longer has anywhere to report.
fn leave_page(app: &mut App, view: Option<SettingsView>) {
    match view {
        Some(SettingsView::Providers) => providers::unmount(app),
        Some(SettingsView::SearchProviders) => web_search_page::unmount(app),
        Some(SettingsView::Appearance) => appearance::unmount(app),
        Some(SettingsView::Shortcuts) => shortcuts_page::unmount(app),
        Some(SettingsView::Usage) => usage_page::unmount(app),
        Some(SettingsView::Dependencies) => dependencies::unmount(app),
        Some(SettingsView::LocalModel) => appearance::local_model_unmount(app),
        Some(SettingsView::Permissions) | None => {}
    }
}

pub fn select_view(app: &mut App, next: SettingsView) {
    let previous = app_view(app);
    if previous == Some(next) {
        return;
    }
    leave_page(app, previous);
    app.local::<WindowState>().view = Some(next);
    repaint();
}

/// One page, as it scrolls, for the app's page of settings. Its state comes and goes with [`open`] and [`close`].
pub fn page_body(app: &mut App, view: SettingsView) -> E {
    let content = match view {
        SettingsView::Appearance => appearance::appearance_settings(app),
        SettingsView::Providers => providers::api_provider_settings(app),
        SettingsView::SearchProviders => web_search_page::web_search_settings(app),
        SettingsView::Shortcuts => shortcuts_page::shortcut_settings(app),
        SettingsView::Usage => usage_page::usage_settings(app),
        SettingsView::Dependencies => dependencies::dependency_settings(app),
        SettingsView::Permissions => permissions_page::permissions_settings(app),
        SettingsView::LocalModel => appearance::local_model_page(app),
    };
    // A rail page scrolls its own columns; every other page scrolls as one.
    let scrolling = !matches!(view, SettingsView::Providers | SettingsView::SearchProviders);
    let body = if scrolling { col().key(("settings-content", view.key())).flex1().min_w(0.0).min_h(0.0).scroll_y().child(col().w_full().max_w(PAGE_W).child(content)) } else { col().key(("settings-content", view.key())).flex1().min_w(0.0).min_h(0.0).child(content) };
    body.child(clipboard_pump())
}

/// One provider's side of the providers page, with no list beside it ([`providers::provider_page`]): for a caller with a
/// list of its own that the provider is in.
pub fn provider_body(app: &mut App, provider_id: &str) -> E {
    col().key(("settings-content", "provider")).flex1().min_w(0.0).min_h(0.0).child(providers::provider_page(app, provider_id)).child(clipboard_pump())
}
