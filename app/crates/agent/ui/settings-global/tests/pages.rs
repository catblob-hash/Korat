//! The other pages, driven through a real host: Appearance, search providers, shortcuts, dependencies.

mod support;

use std::time::Duration;

use fluent::el::{hash_key, rect_of};
use agent_client::i18n::Lang;
use agent_client::model::{SearchProviderKind, ShortcutPreference, ThemePreference};
use agent_client::prelude::*;
use agent_settings_global::dependencies::{self, tool_name_error};
use agent_settings_global::logic::store;
use agent_settings_global::secret_field::{field_state, Identity};
use agent_settings_global::logic::web_search::SearchCredentialSlot;
use agent_settings_global::permissions_page::{self, DiskAccess, KeychainAccess, PermissionsSnapshot};
use agent_settings_global::{close, message_type, open, select_view, with_code_theme, SettingsView};
use support::{open_page as view, *};

fn on_page(name: &str, page: SettingsView) -> (TempDir, App, Rig) {
    let dir = TempDir::new(name);
    let mut app = start_app(&dir.0);
    open(&mut app, page);
    let mut rig = Rig::new();
    rig.scroller = Some(("settings-content", page as u64 + 1));
    rig.settle(&mut app, &view);
    (dir, app, rig)
}

#[test]
fn the_theme_and_the_language_chosen_are_the_apps() {
    use agent_client::look::{self, Look};
    let (_d, mut app, mut rig) = on_page("look", SettingsView::Appearance);
    let code = look::get().code;
    look::set(Look { theme: ThemePreference::Day, language: Some(Lang::ZH), code });
    look::take_chosen();
    rig.choose(&mut app, &view, "app-theme", 2);
    assert_eq!(look::take_chosen(), Some(Look { theme: ThemePreference::Night, language: Some(Lang::ZH), code }));
    rig.choose(&mut app, &view, "app-language", 0);
    assert_eq!(look::take_chosen().map(|look| look.language), Some(None));
    assert_eq!(look::take_chosen(), None, "said once");
}

#[test]
fn a_code_theme_reaches_the_tokens_and_leaves_the_rest() {
    let (_d, mut app, mut rig) = on_page("code-theme", SettingsView::Appearance);
    let before = with_code_theme(fluent::Theme::light(), &app.doc.global_settings.appearance);
    rig.choose(&mut app, &view, ("code-theme", agent_client::appearance::CodeThemeScheme::Day as u8), 1);
    assert_ne!(app.doc.global_settings.appearance.code_theme_day, "korat-light");
    let after = with_code_theme(fluent::Theme::light(), &app.doc.global_settings.appearance);
    assert_ne!(before.code, after.code);
    assert!(!after.code.adaptive);
    assert_eq!((before.accent, before.mica_base), (after.accent, after.mica_base));
}

#[test]
fn the_message_font_size_commits_on_release_only() {
    let (_d, mut app, mut rig) = on_page("font", SettingsView::Appearance);
    rig.reveal(&mut app, &view, "font-size-slider");
    let track = rect_of("font-size-slider").unwrap();
    rig.input.pointer = Some((track.x + 2.0, track.y + 10.0));
    rig.frame(&mut app, &view);
    rig.input.pressed = true;
    rig.input.down = true;
    rig.frame(&mut app, &view);
    rig.input.pointer = Some((track.right() - 1.0, track.y + 10.0));
    rig.frame(&mut app, &view);
    assert_eq!(app.doc.global_settings.appearance.message_font_size, 14, "dragging does not persist every pixel");
    rig.input.down = false;
    rig.input.released = true;
    rig.frame(&mut app, &view);
    rig.settle(&mut app, &view);
    assert_eq!(app.doc.global_settings.appearance.message_font_size, 22);
    assert_eq!(message_type(&app).size, 22.0);
}

#[test]
fn a_send_shortcut_that_collides_moves_the_newline_shortcut() {
    let (_d, mut app, mut rig) = on_page("shortcut", SettingsView::Appearance);
    assert_eq!(app.doc.global_settings.appearance.newline_shortcut, ["Shift", "Enter"]);
    rig.choose(&mut app, &view, ("composer-shortcut", "send"), 1);
    let a = &app.doc.global_settings.appearance;
    assert_eq!(a.send_shortcut, ["Shift", "Enter"]);
    assert_eq!(a.newline_shortcut, ["Enter"]);
}

#[test]
fn search_provider_rows_write_the_whole_catalog_and_keys_live_in_their_slot() {
    let (_d, mut app, mut rig) = on_page("search", SettingsView::SearchProviders);
    rig.click(&mut app, &view, ("search-row", "searxng"));
    rig.click(&mut app, &view, ("search-enabled", "searxng"));
    assert_eq!(app.doc.assets.web_search.providers.len(), 10);
    assert!(app.doc.assets.web_search.providers.iter().find(|p| p.kind == SearchProviderKind::Searxng).unwrap().enabled);
    // A trailing comma survives in the field, and what's stored is the parse.
    rig.type_in(&mut app, &view, ("search-engines", "searxng"), "google, ");
    assert_eq!(app.doc.assets.web_search.providers.iter().find(|p| p.kind == SearchProviderKind::Searxng).unwrap().engines, ["google"]);
    rig.type_in(&mut app, &view, ("search-basic-user", "searxng"), "me");
    assert_eq!(app.doc.assets.web_search.providers.iter().find(|p| p.kind == SearchProviderKind::Searxng).unwrap().basic_auth_username, "me");

    rig.click(&mut app, &view, ("search-row", "tavily"));
    assert!(field_rect(("search-host", "tavily")).is_some());
    let id = Identity { provider_kind: "tavily".into(), slot: SearchCredentialSlot::ApiKey };
    rig.type_in(&mut app, &view, ("secret", "tavily", "apiKey"), "search-test-key");
    rig.click_away(&mut app, &view);
    let wait = id.clone();
    rig.until(&mut app, &view, "the save", move |app| field_state(app, &wait).0.is_none() && field_state(app, &wait).1 == 15);
    let status = app.host.invoke_blocking("get_search_key_status", json!({ "providerKind": "tavily", "slot": "apiKey" })).unwrap();
    assert_eq!(status["configured"], json!(true));
    rig.click(&mut app, &view, ("secret-reveal", "tavily", "apiKey"));
    let wait = id.clone();
    rig.until(&mut app, &view, "the read", move |app| field_state(app, &wait).2);
    assert_eq!(field_state(&mut app, &id).0.as_deref(), Some("search-test-key"));
    rig.select_all_and_type(&mut app, &view, "");
    let r = field_rect(("secret", "tavily", "apiKey")).unwrap();
    rig.click_at(&mut app, &view, r.x + 10.0, r.y + 5.0);
    rig.select_all_and_type(&mut app, &view, "");
    rig.click_away(&mut app, &view);
    let wait = id.clone();
    rig.until(&mut app, &view, "the deletion", move |app| field_state(app, &wait).1 == 0);
    let status = app.host.invoke_blocking("get_search_key_status", json!({ "providerKind": "tavily", "slot": "apiKey" })).unwrap();
    assert_eq!(status["configured"], json!(false));
}

fn shortcuts(app: &App) -> &std::collections::BTreeMap<String, ShortcutPreference> {
    &app.doc.global_settings.shortcuts
}

// ShortcutSettings.test.tsx
#[test]
fn refuses_a_recorded_binding_that_conflicts_with_another_enabled_command() {
    let (_d, mut app, mut rig) = on_page("conflict", SettingsView::Shortcuts);
    rig.click(&mut app, &view, ("shortcut-binding", "conversation.create"));
    assert!(on_screen(("shortcut-recording", "conversation.create")));
    rig.press(&mut app, &view, Key::Char(','), |k| k.cmd = true);
    assert!(shortcuts(&app).is_empty(), "nothing changes");
    let page = app.local::<agent_settings_global::shortcuts_page::ShortcutsState>();
    assert_eq!(page.conflict, Some(("conversation.create", "app.settings.open")));
}

#[test]
fn persists_a_valid_free_binding_and_enables_its_command() {
    let (_d, mut app, mut rig) = on_page("record", SettingsView::Shortcuts);
    rig.click(&mut app, &view, ("shortcut-binding", "conversation.create"));
    rig.press(&mut app, &view, Key::Char('Y'), |k| {
        k.ctrl = true;
        k.shift = true;
    });
    assert_eq!(shortcuts(&app).get("conversation.create"), Some(&ShortcutPreference { binding: vec!["Control".into(), "Shift".into(), "KeyY".into()], enabled: true }));
    assert!(on_screen(("shortcut-undo", "conversation.create")));
    assert!(!on_screen(("shortcut-recording", "conversation.create")));
}

#[test]
fn a_command_with_no_binding_has_nothing_to_turn_on() {
    let (_d, _app, _rig) = on_page("nobinding", SettingsView::Shortcuts);
    assert!(rect_of(("shortcut-binding", "conversation.stop")).is_some());
    assert!(rect_of(("shortcut-enabled", "conversation.stop")).is_none());
}

#[test]
fn undoes_a_command_by_removing_its_sparse_override() {
    let (_d, mut app, mut rig) = on_page("undo", SettingsView::Shortcuts);
    store::change(&mut app, |doc| {
        doc.global_settings.shortcuts.insert("app.settings.open".into(), ShortcutPreference { binding: vec!["Control".into(), "KeyK".into()], enabled: false });
    });
    rig.settle(&mut app, &view);
    rig.click(&mut app, &view, ("shortcut-undo", "app.settings.open"));
    assert!(shortcuts(&app).is_empty());
}

#[test]
fn cancels_recording_on_escape_without_changing_the_binding() {
    let (_d, mut app, mut rig) = on_page("escape", SettingsView::Shortcuts);
    rig.click(&mut app, &view, ("shortcut-binding", "conversation.create"));
    rig.press(&mut app, &view, Key::Escape, |_| {});
    assert!(shortcuts(&app).is_empty());
    assert!(on_screen(("shortcut-binding", "conversation.create")));
    assert_eq!(agent_settings_global::current_view(&mut app), Some(SettingsView::Shortcuts), "Escape went to the recorder, not the window");
}

#[test]
fn enable_all_refuses_a_partial_update_on_a_conflict() {
    let (_d, mut app, mut rig) = on_page("bulk", SettingsView::Shortcuts);
    store::change(&mut app, |doc| {
        doc.global_settings.shortcuts.insert("message.copy_last".into(), ShortcutPreference { binding: vec!["Meta".into(), "Comma".into()], enabled: false });
        doc.global_settings.shortcuts.insert("panel.close".into(), ShortcutPreference { binding: vec!["Control".into(), "Comma".into()], enabled: false });
    });
    rig.settle(&mut app, &view);
    let before = shortcuts(&app).clone();
    let visible: Vec<_> = agent_client::shortcuts::SHORTCUT_COMMANDS.iter().collect();
    agent_settings_global::shortcuts_page::set_visible_enabled(&mut app, &visible, true);
    rig.settle(&mut app, &view);
    assert_eq!(shortcuts(&app), &before, "nothing is written");
    assert!(app.local::<agent_settings_global::shortcuts_page::ShortcutsState>().conflict.is_some());
    agent_settings_global::shortcuts_page::set_visible_enabled(&mut app, &visible, false);
    assert!(shortcuts(&app).values().all(|p| !p.enabled));
}

// DependencySettings.test.tsx
#[test]
fn the_dependencies_page_detects_and_offers_no_install() {
    let (_d, mut app, mut rig) = on_page("deps", SettingsView::Dependencies);
    rig.until(&mut app, &view, "the probe", |app| app.local::<dependencies::DependenciesState>().snapshots.is_some());
    rig.settle(&mut app, &view);
    let snapshots = app.local::<dependencies::DependenciesState>().snapshots.clone().unwrap();
    assert!(!snapshots.is_empty());
    assert!(snapshots.iter().all(|s| s.builtin), "{snapshots:?}");
    assert!(!on_screen(("tool-delete", snapshots[0].name.as_str())), "built-ins can't be deleted");
    let existing = snapshots[0].name.to_lowercase();
    rig.click(&mut app, &view, "tool-add");
    rig.type_in(&mut app, &view, "tool-name", &existing);
    rig.type_in(&mut app, &view, "tool-executable", "another");
    rig.click(&mut app, &view, "tool-submit");
    assert!(app.doc.global_settings.environment_tools.is_empty(), "a name that exists is refused");
    let known = [existing].into_iter().collect();
    assert_eq!(tool_name_error("custom", &known), "");
    rig.type_in(&mut app, &view, "tool-name", "custom-cli");
    rig.type_in(&mut app, &view, "tool-version-args", "-V --short");
    rig.click(&mut app, &view, "tool-submit");
    assert_eq!(app.doc.global_settings.environment_tools.len(), 1);
    assert_eq!(app.doc.global_settings.environment_tools[0].version_args, ["-V", "--short"]);
    rig.until(&mut app, &view, "the new tool in the snapshot", |app| app.local::<dependencies::DependenciesState>().snapshots.as_ref().is_some_and(|s| s.iter().any(|t| t.name == "custom-cli")));
    rig.settle(&mut app, &view);
    rig.click(&mut app, &view, ("tool-delete", "custom-cli"));
    assert!(app.doc.global_settings.environment_tools.is_empty());
}

#[test]
fn the_usage_page_reads_the_ledger_and_switches_views() {
    let (_d, mut app, mut rig) = on_page("usage", SettingsView::Usage);
    rig.until(&mut app, &view, "the ledger", |_| on_screen("usage-heatmap"));
    rig.settle(&mut app, &view);
    rig.click(&mut app, &view, ("usage-seg", 2u64));
    rig.settle(&mut app, &view);
    assert!(!on_screen("usage-heatmap"));
    close(&mut app);
    rig.settle(&mut app, &view);
}

// CodexLoginPanel.test.tsx, as far as a real host answers without a browser or a network.
#[test]
fn the_codex_row_shows_its_sign_in_and_has_no_key_or_address_of_its_own() {
    let dir = TempDir::new("codex");
    let mut app = start_app(&dir.0);
    let row = agent_client::model::ApiProvider { id: "provider_codex".into(), name: "OpenAI Codex".into(), enabled: false, family: agent_client::model::ProviderFamily::OpenaiCodex, base_url: String::new(), family_settings: Default::default(), notes: String::new(), models: vec![], active_model_id: None };
    store::change(&mut app, |doc| {
        doc.assets.api_providers = vec![row];
        doc.global_settings.active_provider_id = None;
    });
    open(&mut app, SettingsView::Providers);
    let mut rig = Rig::new();
    rig.settle(&mut app, &view);
    rig.until(&mut app, &view, "the sign-in status", |app| agent_settings_global::providers::state(app).codex.status.is_some() || agent_settings_global::providers::state(app).codex.error.is_some());
    rig.settle(&mut app, &view);
    assert_eq!(agent_settings_global::providers::state(&mut app).codex.error, None);
    assert!(on_screen("codex-sign-in"));
    assert!(field_rect(("provider-key", "provider_codex")).is_none());
    assert!(field_rect(("provider-address", "provider_codex")).is_none());
    // The drawer holds the one address a Codex row has: a local test stub's.
    rig.click(&mut app, &view, "provider-options");
    assert!(field_rect(("provider-stub", "provider_codex")).is_some());
}

fn workspace_view(app: &mut App) -> E {
    use agent_settings_global::{workspace_settings_dialog, WorkspaceSettingsProps};
    #[derive(Default)]
    struct Stored {
        vars: std::collections::BTreeMap<String, String>,
        sandbox: Option<agent_client::model::SandboxSettings>,
    }
    let stored = app.local::<Stored>();
    let (vars, sandbox) = (stored.vars.clone(), stored.sandbox.clone());
    let dialog = workspace_settings_dialog(
        app,
        WorkspaceSettingsProps {
            name: "proj".into(),
            machine: None,
            path: "/tmp/proj".into(),
            ssh_machines: vec![],
            vars,
            sandbox,
            on_change_vars: Rc::new(|app, v| app.local::<Stored>().vars = v),
            on_change_sandbox: Rc::new(|app, v| app.local::<Stored>().sandbox = Some(v)),
            on_close: Rc::new(|_| {}),
        },
    );
    // The test reads back what the handlers wrote.
    let (count, enabled) = {
        let s = app.local::<Stored>();
        (s.vars.len(), s.sandbox.as_ref().is_some_and(|b| b.enabled))
    };
    app.local::<WorkspaceProbe>().vars = count;
    app.local::<WorkspaceProbe>().sandbox_on = enabled;
    div().w_full().h_full().child(dialog)
}

#[derive(Default)]
struct WorkspaceProbe {
    vars: usize,
    sandbox_on: bool,
}

// SandboxSettings.test.tsx and WorkspaceSettings.tsx
#[test]
fn a_workspaces_window_asks_its_machine_and_saves_only_what_parses() {
    let dir = TempDir::new("workspace");
    let mut app = start_app(&dir.0);
    let mut rig = Rig::new();
    rig.settle(&mut app, &workspace_view);
    rig.until(&mut app, &workspace_view, "the machine's answer", |app| app.local::<agent_settings_global::sandbox::SandboxPageState>().support.is_some());
    // A test binary has no agent next to it, so this may read as "not available"; either way the page has the answer.
    let support = app.local::<agent_settings_global::sandbox::SandboxPageState>().support.clone().unwrap();
    eprintln!("sandbox here: {support:?}");
    assert!(support.available || !support.detail.is_empty(), "{support:?}");
    rig.click(&mut app, &workspace_view, "sandbox-enabled");
    rig.settle(&mut app, &workspace_view);
    assert!(app.local::<WorkspaceProbe>().sandbox_on);
    let scope = hash_key("/tmp/proj");
    rig.scroller = Some(Sheet::<App>::body_key("workspace-settings"));
    rig.type_in(&mut app, &workspace_view, ("env-input", scope), "A=1");
    rig.press(&mut app, &workspace_view, Key::Enter, |_| {});
    rig.input.text = "B=2".to_owned();
    rig.settle(&mut app, &workspace_view);
    assert_eq!(app.local::<WorkspaceProbe>().vars, 2);
    // A draft that doesn't parse keeps the last that did.
    rig.select_all_and_type(&mut app, &workspace_view, "BASH_ENV=x");
    rig.settle(&mut app, &workspace_view);
    assert_eq!(app.local::<WorkspaceProbe>().vars, 2);
}

fn machine_view(app: &mut App) -> E {
    use agent_settings_global::{machine_settings_dialog, MachineSettingsProps};
    let dialog = machine_settings_dialog(
        app,
        MachineSettingsProps {
            machine: None,
            ssh_machines: vec![],
            projects: 0,
            conversations: 0,
            instances: None,
            on_set_agent_shell: Rc::new(|_, _| {}),
            on_save_ssh_machine: Rc::new(|_, _| {}),
            on_delete_ssh_machine: Rc::new(|_, _| {}),
            on_close: Rc::new(|_| {}),
        },
    );
    div().w_full().h_full().child(dialog)
}

#[test]
fn this_machines_window_probes_its_shells() {
    let dir = TempDir::new("machine");
    let mut app = start_app(&dir.0);
    let mut rig = Rig::new();
    rig.settle(&mut app, &machine_view);
    rig.click(&mut app, &machine_view, "machine-probe");
    rig.until(&mut app, &machine_view, "the probe", |_| !on_screen("machine-probe") || fluent::el::rect_of("machine-probe").is_some());
    for _ in 0..100 {
        rig.frame(&mut app, &machine_view);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(on_screen(Sheet::<App>::close_key("machine-settings")));
}

// AppearanceSettings.test.tsx: the local model, as far as a real host answers offline (a page of its own now).
#[test]
fn turning_a_use_on_without_a_model_asks_first_and_declining_leaves_it_off() {
    use agent_settings_global::appearance::local_model_status;
    let (_d, mut app, mut rig) = on_page("local", SettingsView::LocalModel);
    rig.until(&mut app, &view, "the status", |app| local_model_status(app).is_some());
    rig.settle(&mut app, &view);
    let status = local_model_status(&mut app).unwrap();
    rig.click(&mut app, &view, ("local-use", "subagents"));
    if status.recommended.is_none() {
        assert!(!app.doc.global_settings.appearance.local_model.subagents, "this machine can't run it, so every switch is off and disabled");
        return;
    }
    assert!(app.doc.global_settings.appearance.local_model.subagents, "it turns no use on by itself, so nothing to download");
    assert!(!on_screen("variant-cancel"));
    rig.click(&mut app, &view, ("local-use", "titles"));
    assert!(on_screen("variant-cancel"), "a use needs a model: which build?");
    rig.click(&mut app, &view, "variant-cancel");
    assert!(!app.doc.global_settings.appearance.local_model.titles);
    rig.click(&mut app, &view, "local-manage");
    rig.until(&mut app, &view, "the default prompts", |app| field_rect(("local-prompt", "title")).is_some() && !app.doc.global_settings.appearance.local_model.title_prompt.is_empty() || field_rect(("local-prompt", "title")).is_some());
    rig.scroller = None;
    rig.type_in(&mut app, &view, ("local-prompt", "title"), "Name it briefly.");
    assert_eq!(app.doc.global_settings.appearance.local_model.title_prompt, "Name it briefly.");
    rig.click(&mut app, &view, ("local-prompt-reset", "title"));
    assert_eq!(app.doc.global_settings.appearance.local_model.title_prompt, "");
}

// SecretField.tsx: its identity is what resets it, so a key on screen doesn't wait there for the row to come back.
#[test]
fn a_secret_on_screen_goes_when_another_row_is_selected() {
    let (_d, mut app, mut rig) = on_page("secret-identity", SettingsView::SearchProviders);
    rig.click(&mut app, &view, ("search-row", "tavily"));
    let id = Identity { provider_kind: "tavily".into(), slot: SearchCredentialSlot::ApiKey };
    rig.type_in(&mut app, &view, ("secret", "tavily", "apiKey"), "search-test-key");
    rig.click_away(&mut app, &view);
    let wait = id.clone();
    rig.until(&mut app, &view, "the save", move |app| field_state(app, &wait).1 == 15);
    rig.click(&mut app, &view, ("secret-reveal", "tavily", "apiKey"));
    let wait = id.clone();
    rig.until(&mut app, &view, "the read", move |app| field_state(app, &wait).2);
    rig.click(&mut app, &view, ("search-row", "exa"));
    rig.click(&mut app, &view, ("search-row", "tavily"));
    let (draft, _, visible) = field_state(&mut app, &id);
    assert_eq!((draft, visible), (None, false));
    let wait = id.clone();
    rig.until(&mut app, &view, "the mask", move |app| field_state(app, &wait).1 > 0);
}

// CodexLoginPanel.tsx unmounts with its provider: no poll goes on behind another row, and coming back reads the status again.
#[test]
fn leaving_the_codex_row_ends_its_panel_and_coming_back_starts_it_over() {
    use agent_client::model::{ApiProvider, ProviderFamily};
    let dir = TempDir::new("codex-leave");
    let mut app = start_app(&dir.0);
    let row = |id: &str, family| ApiProvider { id: id.into(), name: id.into(), enabled: false, family, base_url: String::new(), family_settings: Default::default(), notes: String::new(), models: vec![], active_model_id: None };
    let rows = vec![row("provider_codex", ProviderFamily::OpenaiCodex), row("provider_other", ProviderFamily::OpenaiChat)];
    store::change(&mut app, |doc| {
        doc.assets.api_providers = rows;
        doc.global_settings.active_provider_id = None;
    });
    open(&mut app, SettingsView::Providers);
    let mut rig = Rig::new();
    rig.settle(&mut app, &view);
    let read = |app: &mut App| agent_settings_global::providers::state(app).codex.status.is_some();
    rig.until(&mut app, &view, "the sign-in status", read);
    rig.click(&mut app, &view, ("provider-row", "provider_other"));
    assert!(agent_settings_global::providers::state(&mut app).codex.status.is_none(), "the panel's state went with it");
    assert!(agent_settings_global::providers::state(&mut app).codex.for_provider.is_none());
    rig.click(&mut app, &view, ("provider-row", "provider_codex"));
    assert_eq!(agent_settings_global::providers::state(&mut app).codex.for_provider.as_deref(), Some("provider_codex"), "asked again");
    rig.until(&mut app, &view, "the status again", read);
}

// DependencySettings' dialog is one form: Enter in any field submits it.
#[test]
fn enter_in_any_field_of_the_add_tool_dialog_submits_it() {
    let (_d, mut app, mut rig) = on_page("deps-enter", SettingsView::Dependencies);
    rig.click(&mut app, &view, "tool-add");
    rig.type_in(&mut app, &view, "tool-name", "custom-cli");
    rig.type_in(&mut app, &view, "tool-executable", "custom");
    rig.press(&mut app, &view, Key::Enter, |_| {});
    assert_eq!(app.doc.global_settings.environment_tools.last().map(|t| t.name.as_str()), Some("custom-cli"));
    assert!(!on_screen("tool-submit"), "and closes");
}

// ---------------------------------------------------------------- accessibility

#[test]
fn the_appearance_page_says_what_each_control_sets() {
    let _language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner());
    let (_d, mut app, mut rig) = on_page("a11y-appearance", SettingsView::Appearance);
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::ComboBox, t("主题", "Theme"));
    a11y_is(&tree, Role::ComboBox, t("浅色主题下的代码外观", "Code appearance in the light theme"));
    a11y_is(&tree, Role::ComboBox, t("应用语言", "Application language"));
    a11y_is(&tree, Role::ComboBox, t("发送快捷键", "Send shortcut"));
    let size = a11y_is(&tree, Role::Slider, t("消息字号", "Message font size"));
    assert!(size.numeric_value().is_some() && size.min_numeric_value().is_some() && size.max_numeric_value().is_some());
    fluent::el::set_a11y_active(false);
}

#[test]
fn shortcuts_say_what_a_binding_does_and_a_conflict_is_an_alert() {
    let _language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner());
    let (_d, mut app, mut rig) = on_page("a11y-shortcuts", SettingsView::Shortcuts);
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::ComboBox, t("筛选快捷键分组", "Filter shortcut groups"));
    assert_eq!(a11y_named(&tree, t("更多快捷键操作", "More shortcut actions")).has_popup(), Some(accesskit::HasPopup::Menu));
    let [settings, command] = [0, 1].map(|n| &agent_client::shortcuts::SHORTCUT_COMMANDS[n]);
    let label = command.label();
    assert!(rect_of(("shortcut-row", settings.id)).is_some() && rect_of(("shortcut-binding", settings.id)).is_none(), "the application's own keys are only read");
    a11y_is(&tree, Role::Button, &tf("修改「{name}」的快捷键", "Change shortcut for “{name}”", &[("name", &label)]));
    a11y_is(&tree, Role::Switch, &tf("启用「{name}」", "Enable “{name}”", &[("name", &label)]));
    fluent::el::set_a11y_active(false);
}

#[test]
fn the_usage_page_is_tabs_a_range_and_a_picture_that_says_what_it_shows() {
    let _language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner());
    let (_d, mut app, mut rig) = on_page("a11y-usage", SettingsView::Usage);
    rig.until(&mut app, &view, "the ledger", |_| on_screen("usage-heatmap"));
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::Region, t("使用统计", "Usage statistics"));
    a11y_is(&tree, Role::TabList, t("统计视图", "Statistics view"));
    assert_eq!(a11y_is(&tree, Role::Tab, t("总览", "Overview")).is_selected(), Some(true));
    assert_eq!(a11y_is(&tree, Role::Tab, t("模型", "Models")).is_selected(), Some(false));
    a11y_is(&tree, Role::Group, t("统计区间", "Statistics range"));
    assert!(a11y_named(&tree, t("30 天", "30d")).toggled().is_some());
    let heatmap = tree.iter().map(|(_, node)| node).find(|node| node.role() == Role::Image && a11y_name(node).contains("26")).expect("the heatmap has a name");
    assert!(heatmap.children().is_empty(), "its cells are one picture");
    fluent::el::set_a11y_active(false);
}

/// Coming back to a page that was read once does not start it over: it is there with what it knows, and looks again behind it.
#[test]
fn a_page_come_back_to_is_there_at_once() {
    let _language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner());
    let (_d, mut app, mut rig) = on_page("come-back", SettingsView::Usage);
    rig.until(&mut app, &view, "the ledger", |_| on_screen("usage-heatmap"));
    select_view(&mut app, SettingsView::Dependencies);
    rig.until(&mut app, &view, "the tools", |_| rect_of("tool-cards").is_some());
    for _ in 0..2 {
        select_view(&mut app, SettingsView::Usage);
        rig.frame(&mut app, &view);
        assert!(on_screen("usage-heatmap"));
        select_view(&mut app, SettingsView::Dependencies);
        rig.frame(&mut app, &view);
        assert!(rect_of("tool-cards").is_some());
        assert!(app.local::<dependencies::DependenciesState>().probing, "it looks again");
    }
}

#[test]
fn a_title_is_as_high_up_whatever_its_control_is() {
    use agent_settings_global::widgets::setting_row;
    let (_d, mut app, mut rig) = on_page("title-line", SettingsView::Appearance);
    let mut at = |high: f32| {
        let view = move |_: &mut App| col().w(500.0).child(setting_row("Title", None, div().key("control").size(100.0, high), false).key("row"));
        rig.frame(&mut app, &view);
        let glyphs = rig.scene.layers.iter().flat_map(|l| &l.glyphs).map(|g| g.pos[1]).fold(f32::MAX, f32::min);
        (glyphs - rect_of("row").unwrap().y, rect_of("row").unwrap().h)
    };
    let one = at(28.0);
    let two = at(80.0);
    assert!(two.1 > one.1 + 40.0, "{one:?} {two:?}");
    assert_eq!(one.0, two.0);
}

#[test]
fn a_dependency_with_a_bad_name_is_marked_on_the_field_and_says_why() {
    let _language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner());
    let (_d, mut app, mut rig) = on_page("a11y-deps", SettingsView::Dependencies);
    rig.click(&mut app, &view, "tool-add");
    rig.type_in(&mut app, &view, "tool-name", "bad name");
    let tree = a11y_tree(&mut rig, &mut app, &view);
    let name = a11y_is(&tree, Role::TextInput, t("名称", "Name"));
    assert!(name.invalid().is_some());
    assert_eq!(toast_words().len(), 1, "{:?}", toast_words());
    // Added as it is, it says so again.
    clear_toasts();
    agent_settings_global::dependencies::submit_tool(&mut app);
    assert_eq!(toast_words().len(), 1, "{:?}", toast_words());
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    fluent::el::set_a11y_active(false);
}

#[test]
fn the_windows_opened_from_a_gear_name_their_controls_and_tab_goes_round_them() {
    let _language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner());
    let dir = TempDir::new("a11y-windows");
    let mut app = start_app(&dir.0);
    let mut rig = Rig::new();
    rig.settle(&mut app, &workspace_view);
    rig.until(&mut app, &workspace_view, "the machine's answer", |app| app.local::<agent_settings_global::sandbox::SandboxPageState>().support.is_some());
    let tree = a11y_tree(&mut rig, &mut app, &workspace_view);
    a11y_is(&tree, Role::MultilineTextInput, t("环境变量", "Environment variables"));
    a11y_is(&tree, Role::Switch, t("在沙箱中运行命令", "Run commands in the sandbox"));
    a11y_is(&tree, Role::ComboBox, t("网络", "Network"));
    a11y_is(&tree, Role::MultilineTextInput, t("额外可写目录", "Further writable directories"));
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    let stops = a11y_tab_stops(&mut rig, &mut app, &workspace_view);
    assert!(stops.iter().all(|stop| !stop.ends_with("\"\"")), "{stops:#?}");
    fluent::el::set_a11y_active(false);

    let dir = TempDir::new("a11y-machine");
    let mut app = start_app(&dir.0);
    let mut rig = Rig::new();
    let tree = a11y_tree(&mut rig, &mut app, &machine_view);
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    assert!(tree.iter().any(|(_, node)| node.role() == Role::Dialog && !a11y_name(node).is_empty()));
    a11y_named(&tree, t("还没有工作区在这台机器上", "No workspace on this machine yet"));
    fluent::el::set_a11y_active(false);
}

#[test]
fn the_local_models_window_names_its_builds_and_prompts() {
    let _language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner());
    let (_d, mut app, mut rig) = on_page("a11y-local", SettingsView::LocalModel);
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::Switch, t("也用于子代理", "Also for subagents"));
    rig.click(&mut app, &view, "local-manage");
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::Dialog, t("本地小模型", "Local model"));
    a11y_is(&tree, Role::Region, t("模型", "Models"));
    a11y_is(&tree, Role::MultilineTextInput, t("会话标题的前置提示词", "Prompt for conversation titles"));
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    fluent::el::set_a11y_active(false);
}

// ---------------------------------------------------------------- permissions

fn permission_answers(app: &mut App, full_disk_access: DiskAccess, keychain: KeychainAccess) {
    let s = permissions_page::state(app);
    s.started = true;
    s.snapshot = Some(PermissionsSnapshot { full_disk_access, keychain, app_bundle: Some("/Applications/Korat.app".to_owned()), ad_hoc_signed: false });
}

#[test]
fn the_page_offers_what_is_missing_and_nothing_that_is_not() {
    let (_d, mut app, mut rig) = on_page("permissions-rows", SettingsView::Appearance);
    permission_answers(&mut app, DiskAccess::Denied, KeychainAccess::NeedsPermission);
    open(&mut app, SettingsView::Permissions);
    rig.settle(&mut app, &view);
    assert!(on_screen(("permission-disk", "page")));
    assert!(on_screen(("permission-reveal", "page")), "the app is there to drag into the list");
    assert!(on_screen(("permission-keychain", "page")));

    permission_answers(&mut app, DiskAccess::Granted, KeychainAccess::Granted);
    rig.settle(&mut app, &view);
    assert!(on_screen(("permission-disk", "page")), "the way to turn it back off stays");
    assert!(!on_screen(("permission-reveal", "page")));
    assert!(!on_screen(("permission-keychain", "page")));

    // "Allow" works until the app quits, and the row says so and offers the way to make it stick.
    permission_answers(&mut app, DiskAccess::Granted, KeychainAccess::ThisLaunchOnly);
    rig.settle(&mut app, &view);
    assert!(on_screen(("permission-keychain", "page")));
}

/// The host's answer, over the real command: the keychain's is "not here", since a test never installs the vault.
#[test]
fn the_page_asks_the_host_and_allow_comes_back_without_the_real_keychain() {
    let (_d, mut app, mut rig) = on_page("permissions-host", SettingsView::Permissions);
    rig.until(&mut app, &view, "the first answer", |app| permissions_page::state(app).snapshot.is_some());
    assert_eq!(permissions_page::state(&mut app).snapshot.as_ref().unwrap().keychain, KeychainAccess::NotApplicable);

    permissions_page::state(&mut app).snapshot.as_mut().unwrap().keychain = KeychainAccess::NeedsPermission;
    rig.settle(&mut app, &view);
    rig.click(&mut app, &view, ("permission-keychain", "page"));
    rig.until(&mut app, &view, "the answer to Allow", |app| !permissions_page::state(app).asking_keychain);
    assert_eq!(permissions_page::state(&mut app).snapshot.as_ref().unwrap().keychain, KeychainAccess::NotApplicable);

    // Only the panes the app declares reach the system.
    let refused = app.host.invoke_blocking("open_privacy_settings", json!({ "pane": "https://example.com" })).unwrap_err();
    assert!(refused.contains("privacy settings page"), "the pane itself is what's refused, not the call: {refused}");
}
