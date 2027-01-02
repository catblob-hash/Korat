//! What the rest of the app offers the Agent: the language models its instances serve, as a provider named Korat; the
//! machines the instances are on, as SSH machines; and the providers of the API settings, with their keys in the app's
//! credential store.
//!
//! The provider stays as it was while nothing is served, so that what was chosen is still chosen when it is back.

use agent_client::machine_shells::Endpoint;
use agent_client::model::{ApiProvider, AppDocument, ModelCapability, ModelProfile, ProviderFamily, ReasoningContent, RunTarget, SshMachineConfig};
use agent_client::prelude::*;
use agent_client::runs::util::{create_id, now_iso};
use agent_settings_global::logic::workspace_env::{validate_ssh_machine, MAX_MACHINE_NAME_CHARS};

/// The provider's id.
pub const PROVIDER: &str = "korat";
/// The ids of the SSH machines registered for instances.
const MACHINES_KEY: &str = "korat.instance-machines";

/// What the gateway serves the Agent, and where.
#[derive(Clone, Debug, Default)]
pub struct Served {
    pub base_url: String,
    pub api_key: String,
    pub models: Vec<Model>,
}

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub id: String,
    pub max_model_len: Option<u64>,
    pub max_output_tokens: Option<u64>,
    /// whether it reads images (None: its instance does not say now)
    pub sees: Option<bool>,
}

#[derive(Clone, Debug, Default)]
pub struct Machine {
    pub at: At,
    /// The names of the instances on it.
    pub instances: Vec<String>,
}

/// How Korat reaches a machine: this computer, or what `ssh` is given.
#[derive(Clone, Debug, Default)]
pub struct At {
    pub local: bool,
    pub host: String,
    /// an identity file
    pub key: String,
    /// more arguments, as typed
    pub options: String,
}

#[derive(Default)]
struct Offers {
    /// The model chosen before its service went, and the one in its place: it comes back with the service.
    gone: Option<(String, Option<String>)>,
    /// The SSH machines that instances are on now, and which are on each.
    machines: Vec<(String, Vec<String>)>,
}

/// Takes the models served now.
pub fn take(app: &mut App, served: Served) {
    if served.base_url.is_empty() || served.api_key.is_empty() {
        return;
    }
    let mut gone = app.local::<Offers>().gone.take();
    app.update_document_if(|doc| set_provider(doc, &served, &mut gone));
    app.local::<Offers>().gone = gone;
}

/// The instances on this SSH machine, which is here for them; `None` for a machine registered here.
pub fn instances_on(app: &mut App, machine_id: &str) -> Option<Vec<String>> {
    app.local::<Offers>().machines.iter().find(|(id, _)| id == machine_id).map(|(_, instances)| instances.clone())
}

/// The machines the instances are on, now: each is an SSH machine here, reached as the instance is. One registered for
/// an instance goes with the last there, unless a workspace is on it.
pub fn take_machines(app: &mut App, machines: &[Machine]) {
    let ours: Vec<String> = app.ui_store().get_json(MACHINES_KEY).unwrap_or_default();
    let plan = plan_machines(&app.doc.assets.execution_environments.ssh_machines, machines, &ours);
    app.local::<Offers>().machines = plan.machines;
    for machine in plan.save {
        crate::dialogs::machines::save_ssh_machine(app, machine);
    }
    let mut kept = plan.ours;
    for id in plan.gone {
        let usage = agent_client::workspaces::machine_usage(&app.doc.workspaces, Some(&RunTarget::Ssh { machine_id: id.clone() }));
        // (one in use stays, as a machine registered here)
        if usage.projects == 0 && usage.conversations == 0 {
            crate::dialogs::machines::delete_ssh_machine(app, &id);
        }
        kept.retain(|kept| *kept != id);
    }
    if kept != ours {
        app.ui_store_update(|store| store.set_json(MACHINES_KEY, &kept));
    }
}

/// The provider as the services make it. A name or a capability set here for a model stays, as does the choice of a
/// model while its service is there. Answers whether anything changed.
pub fn set_provider(doc: &mut AppDocument, served: &Served, gone: &mut Option<(String, Option<String>)>) -> bool {
    let at = doc.assets.api_providers.iter().position(|p| p.id == PROVIDER);
    if at.is_none() && served.models.is_empty() {
        return false;
    }
    let old = at.map(|i| doc.assets.api_providers[i].clone());
    let mut provider = old.clone().unwrap_or_else(|| ApiProvider { id: PROVIDER.to_owned(), name: "Korat".to_owned(), enabled: true, family: ProviderFamily::OpenaiCompatible, base_url: String::new(), family_settings: Default::default(), notes: String::new(), models: Vec::new(), active_model_id: None });
    provider.family = ProviderFamily::OpenaiCompatible;
    // (the gateway takes its key as the first part of the path too. It is a new one each time the app starts, so it has no
    // place in the credential store, which might ask the user for it, and a local address needs no other)
    provider.base_url = format!("{}/{}/v1", served.base_url.trim_end_matches('/'), served.api_key);
    let mut models: Vec<ModelProfile> = Vec::new();
    for model in served.models.iter().filter(|m| !m.id.trim().is_empty()) {
        if models.iter().any(|m| m.id == model.id) {
            continue;
        }
        let known = provider.models.iter().find(|m| m.id == model.id).cloned();
        let mut profile = known.unwrap_or_else(|| ModelProfile { id: model.id.clone(), name: String::new(), group: String::new(), context_window: None, max_output_tokens: None, capabilities: Default::default(), reasoning_content: ReasoningContent::Plaintext, prompt_cache: true, cache_ttl_minutes: None });
        profile.context_window = model.max_model_len.filter(|n| *n > 0);
        profile.max_output_tokens = model.max_output_tokens.filter(|n| *n > 0);
        match model.sees {
            Some(true) => drop(profile.capabilities.insert(ModelCapability::ImageRecognition)),
            Some(false) => drop(profile.capabilities.remove(&ModelCapability::ImageRecognition)),
            // (as it was: the instance of a service that is not open)
            None => {}
        }
        models.push(profile);
    }
    provider.models = models;

    let has = |id: &str| provider.models.iter().any(|m| m.id == id);
    let chosen = provider.active_model_id.clone();
    provider.active_model_id = match (&*gone, &chosen) {
        // (nothing else was chosen meanwhile)
        (Some((was, instead)), now) if instead == now && has(was) => Some(was.clone()),
        (_, Some(now)) if has(now) => chosen.clone(),
        _ => provider.models.first().map(|m| m.id.clone()),
    };
    if let Some(was) = chosen
        && !has(&was)
    {
        // (the first of several that went one after the other is the one the user chose)
        let first = gone.take().filter(|(_, instead)| instead.as_deref() == Some(&was)).map_or(was, |(first, _)| first);
        *gone = Some((first, provider.active_model_id.clone()));
    } else if gone.as_ref().is_some_and(|(was, instead)| provider.active_model_id.as_ref() == Some(was) || provider.active_model_id != *instead) {
        *gone = None;
    }

    let mut changed = old.as_ref() != Some(&provider);
    match at {
        Some(i) => doc.assets.api_providers[i] = provider,
        None => doc.assets.api_providers.insert(0, provider),
    }
    // With nothing to talk to so far, it is this one.
    let active = doc.global_settings.active_provider_id.as_deref();
    let usable = doc.assets.api_providers.iter().any(|p| Some(p.id.as_str()) == active && (p.id == PROVIDER || p.enabled && p.active_model_id.is_some()));
    if at.is_none() && !usable {
        doc.global_settings.active_provider_id = Some(PROVIDER.to_owned());
        changed = true;
    }
    changed
}

/// The start of the ids of the providers of the API settings.
pub const API: &str = "korat-api-";

/// Takes the providers of the API settings, in their order there, after its own service. They are the Agent's list of
/// providers, with the Claude Agent, which is listed with them (`page::claude_agent_page`): there is one of it. No page shows
/// another of the document's own, so one of those that holds no models goes (the Codex row the
/// document starts with), and one that holds some stays as it was. Their keys are read from
/// the app's store (`agent_client::outside_keys`).
pub fn take_api(app: &mut App, providers: Vec<ApiProvider>, claude_at: usize) {
    app.update_document_if(|doc| set_api_providers(doc, providers, claude_at));
}

/// The providers as [`take_api`] leaves them. The model chosen of a provider stays while it is there. With the chosen
/// provider gone or of no use, it is the first that is of use (none of use: the one chosen if it is there, else the first
/// there is, else none). The Claude Agent stands after the first `claude_at` of them, where it is listed. Answers
/// whether anything changed.
pub fn set_api_providers(doc: &mut AppDocument, providers: Vec<ApiProvider>, claude_at: usize) -> bool {
    let old = std::mem::take(&mut doc.assets.api_providers);
    let mut new: Vec<ApiProvider> = old.iter().filter(|p| p.id == PROVIDER).cloned().collect();
    for mut provider in providers.into_iter().filter(|p| p.id.starts_with(API)) {
        if new.iter().any(|p| p.id == provider.id) {
            continue;
        }
        let was = old.iter().find(|p| p.id == provider.id).and_then(|p| p.active_model_id.clone());
        let has = |id: &String| provider.models.iter().any(|m| &m.id == id);
        provider.active_model_id = was.filter(has).or_else(|| provider.models.first().map(|m| m.id.clone()));
        new.push(provider);
    }
    let claude = |p: &ApiProvider| p.family == ProviderFamily::ClaudeAgent;
    new.extend(old.iter().filter(|p| p.id != PROVIDER && !p.id.starts_with(API) && (claude(p) || !p.models.is_empty())).cloned());
    let mut new = agent_settings_global::logic::codex_provider::ensure_claude_agent_provider(new);
    if let Some(i) = new.iter().position(claude) {
        let its = new.remove(i);
        let at = usize::from(new.first().is_some_and(|p| p.id == PROVIDER)) + claude_at;
        new.insert(at.min(new.len()), its);
    }

    let usable = |p: &ApiProvider| p.id == PROVIDER || p.enabled && p.active_model_id.is_some();
    let active = doc.global_settings.active_provider_id.clone();
    let there = new.iter().find(|p| Some(&p.id) == active.as_ref());
    let now = match there {
        Some(p) if usable(p) => active.clone(),
        // (never one that is gone: the document is not saved with one)
        _ => new.iter().find(|p| usable(p)).or(there).or(new.first()).map(|p| p.id.clone()),
    };
    let changed = old != new || now != active;
    doc.assets.api_providers = new;
    doc.global_settings.active_provider_id = now;
    changed
}

/// What becomes of the list of SSH machines.
#[derive(Debug, Default, PartialEq)]
pub struct Plan {
    /// To register, or registered already and reached another way now.
    pub save: Vec<SshMachineConfig>,
    /// The machine of each place instances are at, with the instances' names.
    pub machines: Vec<(String, Vec<String>)>,
    /// The ids of those registered for instances, the new ones with them.
    pub ours: Vec<String>,
    /// Those of them that no instance is on any more.
    pub gone: Vec<String>,
}

/// `have` as the instances' `machines` leave it. A machine is one place, a host and its port, whatever way it is reached and however
/// many instances are on it; one the user registered already is that machine, by the name it has.
pub fn plan_machines(have: &[SshMachineConfig], machines: &[Machine], ours: &[String]) -> Plan {
    let mut plan = Plan { ours: ours.iter().filter(|id| have.iter().any(|m| m.id == **id)).cloned().collect(), ..Plan::default() };
    let mut places: Vec<(String, u16)> = Vec::new();
    for Machine { at, instances } in machines.iter().filter(|m| !m.at.local) {
        let at = Endpoint::new(&at.host, &at.key, &at.options);
        let place = at.place();
        if let Some(i) = places.iter().position(|p| *p == place) {
            plan.machines[i].1.extend(instances.iter().cloned());
            continue;
        }
        let known = have.iter().find(|m| Endpoint::of_machine(m).place() == place);
        let short = at.host.rsplit('@').next().unwrap_or(&at.host);
        let taken = |name: &str| have.iter().chain(&plan.save).any(|m| m.name == name);
        let name: String = known.map_or(if taken(short) { at.host.as_str() } else { short }, |m| &m.name).chars().take(MAX_MACHINE_NAME_CHARS).collect();
        // (one the document would not be saved with)
        if validate_ssh_machine(&name, &at, known.is_none(), have.len() + plan.save.len()).is_err() {
            continue;
        }
        let now = now_iso();
        let mut machine = known.cloned().unwrap_or_else(|| SshMachineConfig { id: create_id("sshm"), name, created_at: now.clone(), ..SshMachineConfig::default() });
        if known.is_none() {
            plan.ours.push(machine.id.clone());
        }
        places.push(place);
        plan.machines.push((machine.id.clone(), instances.clone()));
        if Endpoint::of_machine(&machine) != at {
            (machine.host, machine.port, machine.identity_file, machine.options, machine.updated_at) = (at.host, at.port, at.identity_file, at.options, now);
            plan.save.push(machine);
        }
    }
    plan.gone = plan.ours.iter().filter(|id| !plan.machines.iter().any(|(there, _)| there == *id)).cloned().collect();
    plan
}
