//! The app's services, API providers and machines as they reach the document.

use agent_client::i18n::Lang;
use agent_client::machine_shells::{Endpoint, Reach};
use agent_client::model::{AttachedWorkspace, RunTarget, SshMachineConfig};
use agent_client::prelude::*;
use agent_client::ssh_machine::Seen;
use agent_client::model::{ApiProvider, ProviderFamily};
use agent_page::offers::{instances_on, plan_machines, set_api_providers, set_provider, take, take_machines, At, Machine, Model, Plan, Served, PROVIDER};

use crate::rig::*;

fn served(models: &[&str]) -> Served {
    let models = models.iter().map(|id| Model { id: (*id).to_owned(), max_model_len: Some(65536), max_output_tokens: Some(32768), sees: None }).collect();
    Served { base_url: "http://127.0.0.1:50123".into(), api_key: "k1".into(), models }
}

fn active(app: &App) -> (Option<String>, Option<String>) {
    let provider = app.doc.assets.api_providers.iter().find(|p| p.id == PROVIDER);
    (app.doc.global_settings.active_provider_id.clone(), provider.and_then(|p| p.active_model_id.clone()))
}

#[test]
fn the_services_are_a_provider_and_the_choice_among_them_outlives_a_service() {
    let (_rig, mut app) = Rig::new("korat");
    let mut gone = None;
    assert!(!set_provider(&mut app.doc, &served(&[]), &mut gone), "nothing to offer yet, no provider");
    app.doc.global_settings.active_provider_id = None;

    assert!(set_provider(&mut app.doc, &served(&["a", "b"]), &mut gone));
    let provider = app.doc.assets.api_providers[0].clone();
    assert_eq!((provider.id.as_str(), provider.base_url.as_str(), provider.enabled), (PROVIDER, "http://127.0.0.1:50123/k1/v1", true));
    assert_eq!((provider.models[0].context_window, provider.models[0].max_output_tokens), (Some(65536), Some(32768)));
    assert_eq!(active(&app), (Some("korat".into()), Some("a".into())), "nothing else to talk to: it is chosen");
    assert!(!set_provider(&mut app.doc, &served(&["a", "b"]), &mut gone), "the same again changes nothing");

    // What was set here for a model stays; what Korat says of it follows Korat.
    app.doc.assets.api_providers[0].active_model_id = Some("b".into());
    app.doc.assets.api_providers[0].models[1].name = "mine".into();
    let mut shorter = served(&["a", "b"]);
    shorter.models[1].max_model_len = Some(32768);
    assert!(set_provider(&mut app.doc, &shorter, &mut gone));
    let b = &app.doc.assets.api_providers[0].models[1];
    assert_eq!((b.name.as_str(), b.context_window), ("mine", Some(32768)));
    assert_eq!(active(&app).1.as_deref(), Some("b"));

    // Its service goes: another stands in, and it is back with the service.
    set_provider(&mut app.doc, &served(&["a"]), &mut gone);
    assert_eq!(active(&app).1.as_deref(), Some("a"));
    set_provider(&mut app.doc, &served(&[]), &mut gone);
    assert_eq!(active(&app), (Some("korat".into()), None));
    set_provider(&mut app.doc, &served(&["a", "b"]), &mut gone);
    assert_eq!((active(&app).1.as_deref(), gone.is_none()), (Some("b"), true));
    // Unless another was chosen meanwhile.
    set_provider(&mut app.doc, &served(&["a", "c"]), &mut gone);
    app.doc.assets.api_providers[0].active_model_id = Some("c".into());
    set_provider(&mut app.doc, &served(&["a", "b", "c"]), &mut gone);
    assert_eq!(active(&app).1.as_deref(), Some("c"));
}

#[test]
fn a_service_reads_images_when_its_instance_says_so() {
    let (_rig, mut app) = Rig::new("korat-sees");
    let mut gone = None;
    let mut told = |app: &mut App, sees: Option<bool>| {
        let mut s = served(&["a"]);
        s.models[0].sees = sees;
        set_provider(&mut app.doc, &s, &mut gone);
        agent_client::model_capabilities::supports_vision(&app.doc.assets.api_providers[0].models[0])
    };
    assert_eq!([None, Some(true), None, Some(false), None].map(|s| told(&mut app, s)), [false, true, true, false, false], "what was said last holds while the instance is closed");
}

#[test]
fn a_provider_in_use_stays_the_one_in_use() {
    let (_rig, mut app) = Rig::new("korat-other");
    set_provider(&mut app.doc, &served(&["a"]), &mut None);
    let mut other = app.doc.assets.api_providers.remove(0);
    other.id = "other".into();
    app.doc.assets.api_providers.push(other);
    app.doc.global_settings.active_provider_id = Some("other".into());
    set_provider(&mut app.doc, &served(&["a"]), &mut None);
    assert_eq!(active(&app), (Some("other".into()), Some("a".into())));
}

fn api(id: &str, models: &[&str]) -> ApiProvider {
    let models: Vec<Value> = models.iter().map(|id| json!({ "id": id })).collect();
    serde_json::from_value(json!({ "id": id, "name": id, "family": "openai_responses", "baseUrl": "https://api.openai.com/v1", "models": models })).unwrap()
}

/// The providers but the Claude Agent, and that one's id (there is one of it).
fn ids(app: &App) -> Vec<String> {
    app.doc.assets.api_providers.iter().filter(|p| p.family != ProviderFamily::ClaudeAgent).map(|p| p.id.clone()).collect()
}

fn claude(app: &App) -> String {
    let all: Vec<&ApiProvider> = app.doc.assets.api_providers.iter().filter(|p| p.family == ProviderFamily::ClaudeAgent).collect();
    assert_eq!(all.len(), 1, "one Claude Agent");
    all[0].id.clone()
}

#[test]
fn the_providers_of_korats_api_settings_are_the_list() {
    let (_rig, mut app) = Rig::new("korat-api");
    set_provider(&mut app.doc, &served(&["a"]), &mut None);
    // Two of the document's own: one with no models (as the document starts with), one with some.
    app.doc.assets.api_providers.push(api("empty", &[]));
    app.doc.assets.api_providers.push(api("mine", &["m"]));
    app.doc.global_settings.active_provider_id = Some("empty".into());

    assert!(set_api_providers(&mut app.doc, vec![api("korat-api-openai", &["gpt", "o"]), api("elsewhere", &["x"])], 1));
    assert_eq!(ids(&app), ["korat", "korat-api-openai", "mine"], "Korat's service, then its API providers; only an id of those is taken");
    let first = claude(&app);
    assert_eq!(app.doc.assets.api_providers[2].id, first, "the Claude Agent stays, with no models, where Korat lists it");
    let openai = &app.doc.assets.api_providers[1];
    assert_eq!((openai.active_model_id.as_deref(), app.doc.global_settings.active_provider_id.as_deref()), (Some("gpt"), Some("korat")), "the chosen one gone: the first of use");

    // The model chosen stays while it is there.
    app.doc.assets.api_providers[1].active_model_id = Some("o".into());
    app.doc.global_settings.active_provider_id = Some("korat-api-openai".into());
    assert!(!set_api_providers(&mut app.doc, vec![api("korat-api-openai", &["gpt", "o"])], 1), "the same again changes nothing");
    set_api_providers(&mut app.doc, vec![api("korat-api-openai", &["gpt"])], 0);
    assert_eq!(app.doc.assets.api_providers[1].id, first, "put before it there, it is before it here");
    set_api_providers(&mut app.doc, vec![api("korat-api-openai", &["gpt"])], 1);
    assert_eq!(app.doc.assets.api_providers[1].active_model_id.as_deref(), Some("gpt"));
    set_api_providers(&mut app.doc, Vec::new(), 0);
    assert_eq!((ids(&app), app.doc.global_settings.active_provider_id.as_deref()), (vec!["korat".to_owned(), "mine".to_owned()], Some("korat")));
    assert_eq!(claude(&app), first, "the same one");
}

#[test]
fn none_of_use_leaves_no_provider_chosen_that_is_gone() {
    // (the document is not saved with one: it is the Claude Agent, which there is always one of)
    let (_rig, mut app) = Rig::new("korat-api-none");
    app.doc.assets.api_providers = vec![api("empty", &[])];
    app.doc.global_settings.active_provider_id = Some("empty".into());
    assert!(set_api_providers(&mut app.doc, Vec::new(), 0));
    assert!(ids(&app).is_empty());
    assert_eq!(app.doc.global_settings.active_provider_id, Some(claude(&app)));
}

fn on(host: &str, key: &str, options: &str, instances: &[&str]) -> Machine {
    Machine { at: At { local: false, host: host.into(), key: key.into(), options: options.into() }, instances: instances.iter().map(|name| (*name).to_owned()).collect() }
}

#[test]
fn a_machine_of_korats_instances_is_one_here_reached_as_korat_reaches_it() {
    let here = Machine { at: At { local: true, ..At::default() }, instances: vec!["here".into()] };
    let machines = [here, on("me@box", "~/.ssh/box", "-p 2222", &["box"])];
    let plan = plan_machines(&[], &machines, &[]);
    assert_eq!(plan.save.len(), 1, "this computer is no SSH machine");
    let m = &plan.save[0];
    assert_eq!((m.name.as_str(), m.host.as_str(), m.port, m.identity_file.as_str()), ("box", "me@box", 2222, "~/.ssh/box"));
    assert_eq!((plan.machines.as_slice(), plan.ours.as_slice(), plan.gone.as_slice()), (&[(m.id.clone(), vec!["box".to_owned()])][..], &[m.id.clone()][..], &[][..]));
    assert!(plan_machines(&plan.save, &machines, &plan.ours).save.is_empty(), "the same again changes nothing");

    // Several instances on one machine, by one way or another, are one machine; the first says how it is reached.
    let two = [on("me@box", "", "-p 2222 -J gate", &["a"]), on("me@box", "k", "-p2222", &["b"]), on("me@box", "", "", &["c"])];
    let plan = plan_machines(&[], &two, &[]);
    assert_eq!(plan.save.iter().map(|m| (m.name.as_str(), m.port, m.options.as_str())).collect::<Vec<_>>(), [("box", 2222, "-J gate"), ("me@box", 0, "")], "a way through another host is carried too");
    assert_eq!(plan.machines.iter().map(|(_, names)| names.join(" ")).collect::<Vec<_>>(), ["a b", "c"]);

    // One the user registered is that machine, by their name for it, and follows the instance while it is there.
    let mine = SshMachineConfig { id: "m".into(), name: "mine".into(), host: "me@box".into(), port: 2222, ..SshMachineConfig::default() };
    let plan = plan_machines(std::slice::from_ref(&mine), &machines, &[]);
    assert_eq!((plan.save[0].id.as_str(), plan.save[0].name.as_str(), plan.save[0].identity_file.as_str()), ("m", "mine", "~/.ssh/box"));
    assert!(plan.ours.is_empty(), "and stays when the instance goes");
    assert!(plan_machines(std::slice::from_ref(&mine), &[], &[]).gone.is_empty());

    // What the document could not hold is left out.
    assert_eq!(plan_machines(&[], &[on("-oProxyCommand=x", "", "", &["x"]), on("a b", "", "", &["y"]), on("", "", "", &["z"])], &[]), Plan::default());
    let full: Vec<SshMachineConfig> = (0..64).map(|i| SshMachineConfig { id: format!("m{i}"), name: format!("m{i}"), host: format!("h{i}"), ..SshMachineConfig::default() }).collect();
    assert!(plan_machines(&full, &machines, &[]).save.is_empty());
}

/// An app that looks at machines itself: nothing here logs in anywhere.
struct Looks;

impl agent_client::ssh_machine::Machines for Looks {
    fn look(&self, at: &Endpoint, _: bool) -> Result<Seen, Reach> {
        Ok(Seen { os: "Linux".into(), shells: vec![("bash".into(), "/usr/bin/bash".into())], about: [(Lang::ZH, format!("{} 的显卡", at.host)), (Lang::EN, format!("{}'s GPU", at.host))].into_iter().collect() })
    }
    fn add_key(&self, _: &Endpoint, _: &str) -> Result<(), String> {
        Ok(())
    }
}

#[test]
fn an_instances_machine_comes_with_no_service_and_goes_with_the_instance() {
    agent_client::ssh_machine::set(std::sync::Arc::new(Looks));
    let (mut rig, mut app) = Rig::new("korat-machines");
    let hosts = |app: &App| app.doc.assets.execution_environments.ssh_machines.iter().map(|m| m.host.clone()).collect::<Vec<_>>();
    take_machines(&mut app, &[on("me@box", "", "", &["Krea"]), on("me@used", "", "", &["LLM"])]);
    assert_eq!(hosts(&app), ["me@box", "me@used"]);
    let ids: Vec<String> = app.doc.assets.execution_environments.ssh_machines.iter().map(|m| m.id.clone()).collect();
    assert_eq!(instances_on(&mut app, &ids[0]), Some(vec!["Krea".to_owned()]));

    // The host looks at it with the app's own probe, and keeps what that said.
    let key = format!("ssh:{}", ids[0]);
    rig.until(&mut app, "the look at it", |app| app.machine_shells().contains_key(&key));
    assert_eq!(app.machine_shells()[&key].words(), "me@box's GPU");
    assert!(app.doc.assets.execution_environments.ssh_machines[0].agent_shell.is_some(), "its shell is chosen with it");

    // Another address there is another machine here; one a workspace is on stays when its instance goes, as the user's own.
    let target = RunTarget::Ssh { machine_id: ids[1].clone() };
    app.update_document_if(|doc| {
        doc.workspaces[0].additional_workspaces.push(AttachedWorkspace { machine: Some(target), path: "/srv".into() });
        true
    });
    take_machines(&mut app, &[on("me@moved", "", "", &["Krea"])]);
    assert_eq!(hosts(&app), ["me@used", "me@moved"]);
    assert_eq!(instances_on(&mut app, &ids[1]), None);
    take_machines(&mut app, &[]);
    assert_eq!(hosts(&app), ["me@used"]);
}

/// Through the host: it keeps the provider, with the key in its address and none in the credential store.
#[test]
fn the_host_takes_the_provider() {
    let (_rig, mut app) = Rig::new("korat-host");
    take(&mut app, served(&["a"]));
    let saved = Rc::new(std::cell::RefCell::new(None));
    let (tx, rx) = std::sync::mpsc::channel();
    app.flush_latest_document(false, move |_, result| drop(tx.send(result)));
    for _ in 0..500 {
        app.tick();
        if let Ok(result) = rx.try_recv() {
            *saved.borrow_mut() = Some(result);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(*saved.borrow(), Some(Ok(())));
    assert_eq!(app.doc.assets.api_providers[0].base_url, "http://127.0.0.1:50123/k1/v1");
}
