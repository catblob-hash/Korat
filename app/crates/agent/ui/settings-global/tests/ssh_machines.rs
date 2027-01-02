//! The SSH machine dialogs, over an app that looks at machines itself (as Korat does), so nothing here logs in anywhere.

mod support;

use std::sync::{Arc, Mutex, OnceLock};

use fluent::el::rect_of;
use fluent::ui::Key;
use agent_client::machine_shells::ShellBackend;
use agent_client::model::{RunTarget, SshMachineConfig};
use agent_client::prelude::*;
use agent_client::i18n::Lang;
use agent_client::ssh_machine::{self, Endpoint, Machines, Reach, Seen};
use agent_settings_global::ssh_machine_dialogs::add_ssh_machine_dialog;
use agent_settings_global::{machine_settings_dialog, MachineSettingsProps};
use support::*;

/// `new` wants its host key trusted, `locked` this computer's key let in, `off` does not answer.
#[derive(Default)]
struct Fake {
    looks: Mutex<Vec<(Endpoint, bool)>>,
    let_in: Mutex<Vec<String>>,
}

impl Machines for Fake {
    fn look(&self, at: &Endpoint, trust_new: bool) -> Result<Seen, Reach> {
        self.looks.lock().unwrap().push((at.clone(), trust_new));
        match at.host.rsplit('@').next().unwrap() {
            "new" if !trust_new => Err(Reach::HostKey),
            "locked" if !self.let_in.lock().unwrap().contains(&at.host) => Err(Reach::Auth),
            "off" => Err(Reach::Unreachable("Operation timed out".into())),
            host => Ok(Seen { os: "Linux".into(), shells: vec![("bash".into(), "/usr/bin/bash".into()), ("sh".into(), "/usr/bin/sh".into())], about: [(Lang::ZH, format!("{host} 这台机器")), (Lang::EN, format!("The machine {host}"))].into_iter().collect() }),
        }
    }
    fn add_key(&self, at: &Endpoint, password: &str) -> Result<(), String> {
        if password != "right" {
            return Err("not that one".into());
        }
        self.let_in.lock().unwrap().push(at.host.clone());
        Ok(())
    }
}

/// One at a time: the fake and the home folder are the process's.
static SERIAL: Mutex<()> = Mutex::new(());

fn fake() -> &'static Arc<Fake> {
    static FAKE: OnceLock<Arc<Fake>> = OnceLock::new();
    FAKE.get_or_init(|| {
        let home = std::env::temp_dir().join(format!("korat-ssh-home-{}", std::process::id()));
        std::fs::create_dir_all(home.join(".ssh")).unwrap();
        std::fs::write(home.join(".ssh/config"), "Host box new have\n  User me\nHost *.lan\n").unwrap();
        unsafe { std::env::set_var("HOME", &home) };
        let fake = Arc::new(Fake::default());
        ssh_machine::set(fake.clone());
        fake
    })
}

fn machine(id: &str, name: &str, host: &str) -> SshMachineConfig {
    SshMachineConfig { id: id.into(), name: name.into(), host: host.into(), created_at: "2026-01-01T00:00:00.000Z".into(), updated_at: "2026-01-01T00:00:00.000Z".into(), ..SshMachineConfig::default() }
}

#[derive(Default)]
struct Open {
    adding: bool,
    window: Option<String>,
    instances: Option<Vec<String>>,
    registered: Vec<SshMachineConfig>,
    saved: Option<SshMachineConfig>,
    deleted: Option<String>,
    shell: Option<ShellBackend>,
}

/// The dialogs as the shell opens them: only while something has one open.
fn view(app: &mut App) -> E {
    let page = div().w_full().h_full();
    let o = app.local::<Open>();
    let (registered, instances) = (o.registered.clone(), o.instances.clone());
    if o.adding {
        let save = Rc::new(|app: &mut App, saved| {
            let o = app.local::<Open>();
            (o.saved, o.adding) = (Some(saved), false);
        });
        return page.child(add_ssh_machine_dialog(app, &registered, save, Rc::new(|app: &mut App| app.local::<Open>().adding = false)));
    }
    let Some(id) = o.window.clone() else { return page };
    page.child(machine_settings_dialog(
        app,
        MachineSettingsProps {
            machine: Some(RunTarget::Ssh { machine_id: id }),
            ssh_machines: registered,
            projects: 2,
            conversations: 1,
            instances,
            on_set_agent_shell: Rc::new(|app, shell| app.local::<Open>().shell = Some(shell)),
            on_save_ssh_machine: Rc::new(|app, saved| app.local::<Open>().saved = Some(saved)),
            on_delete_ssh_machine: Rc::new(|app, id| app.local::<Open>().deleted = Some(id)),
            on_close: Rc::new(|app| app.local::<Open>().window = None),
        },
    ))
}

fn start(name: &str, open: Open) -> (std::sync::MutexGuard<'static, ()>, TempDir, App, Rig) {
    let serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    fake().looks.lock().unwrap().clear();
    fake().let_in.lock().unwrap().clear();
    let dir = TempDir::new(name);
    let mut app = start_app(&dir.0);
    *app.local::<Open>() = open;
    let mut rig = Rig::new();
    rig.settle(&mut app, &view);
    (serial, dir, app, rig)
}

fn adding(registered: Vec<SshMachineConfig>) -> Open {
    Open { adding: true, registered, ..Open::default() }
}

fn window(machine: SshMachineConfig, instances: Option<Vec<String>>) -> Open {
    Open { window: Some(machine.id.clone()), registered: vec![machine], instances, ..Open::default() }
}

fn names(rig: &mut Rig, app: &mut App) -> Vec<String> {
    let mut all = a11y_names(&a11y_tree(rig, app, &view));
    all.extend(toast_words());
    all
}

fn until_says(rig: &mut Rig, app: &mut App, zh: &str, en: &str) {
    for _ in 0..200 {
        if names(rig, app).iter().any(|name| name.contains(zh) || name.contains(en)) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("never said {zh} / {en}: {:?}", names(rig, app));
}

#[test]
fn a_host_of_the_ssh_configuration_is_added_with_a_click() {
    let (_s, _d, mut app, mut rig) = start("ssh-tile", adding(vec![machine("have", "have", "have")]));
    assert!(on_screen(("ssh-host", "box".to_owned())));
    assert!(!on_screen(("ssh-host", "have".to_owned())), "one that is registered is not offered again");
    assert!(!on_screen(("ssh-host", "*.lan".to_owned())));
    rig.click(&mut app, &view, ("ssh-host", "box".to_owned()));
    until_says(&mut rig, &mut app, "box 这台机器", "The machine box");
    rig.click(&mut app, &view, "ssh-save");
    let saved = app.local::<Open>().saved.clone().expect("saved");
    assert_eq!((saved.name.as_str(), saved.host.as_str(), saved.port, saved.identity_file.as_str(), saved.options.as_str()), ("box", "box", 0, "", ""));
    assert!(saved.id.starts_with("sshm"));
}

/// Closed, so that the next one starts over.
fn gone(rig: &mut Rig, app: &mut App) {
    *app.local::<Open>() = Open::default();
    rig.settle(app, &view);
}

/// The answer comes to a dialog that has room for it: what was about to be pressed stays where it is.
#[test]
fn an_answer_moves_no_button() {
    for host in ["me@box", "me@new", "me@off"] {
        let (_s, _d, mut app, mut rig) = start("ssh-steady", adding(Vec::new()));
        let at = rect_of("ssh-save").unwrap();
        assert!(!on_screen("ssh-seen"), "nothing stands in for the answer");
        rig.type_in(&mut app, &view, ("ssh", "host"), host);
        rig.press(&mut app, &view, Key::Enter, |_| {});
        rig.until(&mut app, &view, "the answer", |_| on_screen("ssh-seen"));
        rig.settle(&mut app, &view);
        let now = rect_of("ssh-save").unwrap();
        assert_eq!((at.x, at.y), (now.x, now.y), "{host}");
        gone(&mut rig, &mut app);
    }
    let one = machine("one", "one", "me@box");
    for instances in [None, Some(vec!["a".to_owned()])] {
        let (_s, _d, mut app, mut rig) = start("ssh-steady-window", window(one.clone(), instances));
        let dialog = || rect_of(("sheet", hash_key("ssh-machine"))).map(|r| (r.y, r.h));
        let at = dialog();
        rig.until(&mut app, &view, "the answer", |_| on_screen("ssh-seen") && on_screen("ssh-agent-shell"));
        rig.settle(&mut app, &view);
        assert!(at.is_some() && at == dialog(), "{at:?}, then {:?}", dialog());
        gone(&mut rig, &mut app);
    }
}

#[test]
fn what_is_typed_is_looked_at_when_the_field_is_left() {
    let (_s, _d, mut app, mut rig) = start("ssh-typed", adding(vec![]));
    rig.type_in(&mut app, &view, ("ssh", "host"), "me@else");
    assert!(fake().looks.lock().unwrap().is_empty(), "not at every letter");
    rig.press(&mut app, &view, Key::Enter, |_| {});
    until_says(&mut rig, &mut app, "else 这台机器", "The machine else");
    assert_eq!(fake().looks.lock().unwrap().len(), 1);
    // The whole command, under the advanced options.
    rig.click(&mut app, &view, "ssh-advanced");
    rig.type_in(&mut app, &view, ("ssh", "command"), "ssh -p 2222 -i ~/.ssh/box -J gate me@far");
    rig.type_in(&mut app, &view, ("ssh", "name"), "Far one");
    until_says(&mut rig, &mut app, "far 这台机器", "The machine far");
    rig.click(&mut app, &view, "ssh-save");
    let saved = app.local::<Open>().saved.clone().expect("saved");
    assert_eq!((saved.name.as_str(), Endpoint::of_machine(&saved)), ("Far one", Endpoint { host: "me@far".into(), port: 2222, identity_file: "~/.ssh/box".into(), options: "-J gate".into() }));
}

#[test]
fn a_login_that_needs_one_step_offers_it() {
    let (_s, _d, mut app, mut rig) = start("ssh-steps", adding(vec![]));
    rig.click(&mut app, &view, ("ssh-host", "new".to_owned()));
    rig.until(&mut app, &view, "the host key asked for", |_| on_screen("ssh-trust"));
    rig.click(&mut app, &view, "ssh-trust");
    until_says(&mut rig, &mut app, "new 这台机器", "The machine new");
    assert_eq!(fake().looks.lock().unwrap().iter().map(|(_, trust)| *trust).collect::<Vec<_>>(), [false, true], "trusted only when told so");

    rig.type_in(&mut app, &view, ("ssh", "host"), "me@locked");
    rig.press(&mut app, &view, Key::Enter, |_| {});
    rig.until(&mut app, &view, "the password asked for", |_| field_rect("ssh-password").is_some());
    rig.type_in(&mut app, &view, "ssh-password", "wrong");
    rig.press(&mut app, &view, Key::Enter, |_| {});
    until_says(&mut rig, &mut app, "not that one", "not that one");
    rig.type_in(&mut app, &view, "ssh-password", "right");
    rig.click(&mut app, &view, "ssh-add-key");
    until_says(&mut rig, &mut app, "locked 这台机器", "The machine locked");

    // One that is off can be added all the same.
    rig.type_in(&mut app, &view, ("ssh", "host"), "me@off");
    rig.press(&mut app, &view, Key::Enter, |_| {});
    until_says(&mut rig, &mut app, "连不上 me@off", "Cannot reach me@off");
    rig.click(&mut app, &view, "ssh-save");
    assert_eq!(app.local::<Open>().saved.as_ref().map(|m| m.name.as_str()), Some("off"));
}

#[test]
fn a_machine_added_again_is_the_one_there_is() {
    let (_s, _d, mut app, mut rig) = start("ssh-again", adding(vec![machine("m1", "mine", "me@build")]));
    rig.type_in(&mut app, &view, ("ssh", "host"), "me@build");
    rig.click(&mut app, &view, "ssh-save");
    assert_eq!(app.local::<Open>().saved, Some(machine("m1", "mine", "me@build")));
}

#[test]
fn a_machines_window_starts_over_each_time_it_opens() {
    let build = SshMachineConfig { port: 2222, ..machine("m1", "build", "me@build") };
    let (_s, _d, mut app, mut rig) = start("ssh-window", window(build, None));
    rig.type_in(&mut app, &view, ("ssh", "host"), "me@edited");
    rig.click(&mut app, &view, "ssh-cancel");
    rig.settle(&mut app, &view);
    assert!(!on_screen("ssh-save"), "cancelled");
    app.local::<Open>().window = Some("m1".into());
    rig.settle(&mut app, &view);
    // What was typed went with the window it was typed in.
    until_says(&mut rig, &mut app, "build 这台机器", "The machine build");
    rig.click(&mut app, &view, "ssh-save");
    let saved = app.local::<Open>().saved.clone().expect("saved");
    assert_eq!((saved.id.as_str(), saved.name.as_str(), saved.host.as_str(), saved.port), ("m1", "build", "me@build", 2222));
}

#[test]
fn delete_stands_apart_from_the_other_two_and_asks_first() {
    let (_s, _d, mut app, mut rig) = start("ssh-delete", window(machine("m1", "build", "me@build"), None));
    let (delete, cancel, save) = (rect_of("ssh-delete").unwrap(), rect_of("ssh-cancel").unwrap(), rect_of("ssh-save").unwrap());
    assert!(cancel.x - delete.right() > 50.0, "{delete:?} {cancel:?}");
    assert_eq!(save.x - cancel.right(), 8.0, "{cancel:?} {save:?}");
    rig.click(&mut app, &view, "ssh-delete");
    assert!(on_screen("ssh-delete-confirm"));
    rig.click(&mut app, &view, "ssh-delete-cancel");
    assert!(on_screen("ssh-save"));
    rig.click(&mut app, &view, "ssh-delete");
    rig.click(&mut app, &view, "ssh-delete-confirm");
    assert_eq!(app.local::<Open>().deleted.as_deref(), Some("m1"));
}

#[test]
fn a_machine_of_the_apps_instances_says_what_it_is_and_has_nothing_to_type() {
    let (_s, _d, mut app, mut rig) = start("ssh-instances", window(machine("m1", "box", "me@box"), Some(vec!["Krea".into(), "海报".into()])));
    until_says(&mut rig, &mut app, "box 这台机器", "The machine box");
    let names = names(&mut rig, &mut app);
    assert!(names.iter().any(|name| name.contains("Krea") && name.contains("海报")), "{names:?}");
    assert!(field_rect(("ssh", "host")).is_none() && !on_screen("ssh-advanced"));
    assert!(!on_screen("ssh-save") && !on_screen("ssh-delete"), "it goes with its instances");
    // Its shell is chosen there and then.
    rig.choose(&mut app, &view, "machine-agent-shell", 1);
    assert_eq!(app.local::<Open>().shell, Some(ShellBackend::Sh));
}

#[test]
fn a_screen_reader_is_told_what_each_field_is() {
    use accesskit::Role;
    let (_s, _d, mut app, mut rig) = start("ssh-a11y", window(machine("m1", "build", "me@locked"), None));
    rig.click(&mut app, &view, "ssh-advanced");
    rig.until(&mut app, &view, "the password asked for", |_| field_rect("ssh-password").is_some());
    let tree = a11y_tree(&mut rig, &mut app, &view);
    for (zh, en) in [("主机", "Host"), ("名称", "Name"), ("密钥位置", "Key"), ("ssh 命令", "ssh command")] {
        assert!(tree.iter().any(|(_, node)| node.role() == Role::TextInput && [zh, en].iter().any(|name| a11y_name(node) == *name)), "{zh}: {:?}", a11y_names(&tree));
    }
    assert!(tree.iter().any(|(_, node)| node.role() == Role::PasswordInput));
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    fluent::el::set_a11y_active(false);
}
