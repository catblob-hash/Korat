mod support;

use agent_settings_global::{open, SettingsView};
use support::{open_page as view, *};

#[test]
fn every_page_renders_in_a_real_host() {
    let dir = TempDir::new("smoke");
    let mut app = start_app(&dir.0);
    let mut rig = Rig::new();
    // The seed selects Claude Agent, whose panel starts the CLI and asks it for the login; a test has no business doing that.
    let codex = app.doc.assets.api_providers.iter().find(|p| p.family == agent_client::model::ProviderFamily::OpenaiCodex).unwrap().id.clone();
    open_without_network(&mut app, &codex);
    for page in [SettingsView::Appearance, SettingsView::Providers, SettingsView::SearchProviders, SettingsView::Shortcuts, SettingsView::Usage, SettingsView::Dependencies, SettingsView::Permissions] {
        open(&mut app, page);
        rig.settle(&mut app, &view);
        std::thread::sleep(std::time::Duration::from_millis(30));
        rig.settle(&mut app, &view);
        assert!(on_screen(("settings-content", page as u64 + 1)), "{page:?}");
    }
}

// ---------------------------------------------------------------- accessibility

/// Each page with a client listening: everything a person can reach has a name.
#[test]
fn every_page_names_every_control_it_has() {
    let dir = TempDir::new("a11y-sweep");
    let mut app = start_app(&dir.0);
    let mut rig = Rig::new();
    let codex = app.doc.assets.api_providers.iter().find(|p| p.family == agent_client::model::ProviderFamily::OpenaiCodex).unwrap().id.clone();
    open_without_network(&mut app, &codex);
    for page in [SettingsView::Appearance, SettingsView::Providers, SettingsView::SearchProviders, SettingsView::Shortcuts, SettingsView::Usage, SettingsView::Dependencies, SettingsView::Permissions] {
        open(&mut app, page);
        rig.settle(&mut app, &view);
        std::thread::sleep(std::time::Duration::from_millis(30));
        let tree = a11y_tree(&mut rig, &mut app, &view);
        assert_eq!(a11y_unnamed(&tree), Vec::<String>::new(), "{page:?}");
        let stops = a11y_tab_stops(&mut rig, &mut app, &view);
        assert!(!stops.is_empty(), "{page:?}");
        assert!(stops.iter().all(|stop| !stop.ends_with("\"\"")), "{page:?}: {stops:#?}");
        rig.mem.focus = 0;
    }
    fluent::el::set_a11y_active(false);
}
