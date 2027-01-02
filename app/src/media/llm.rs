//! The language models of the providers: a leader's built in at its address, one of the user's own
//! at its address, where its format has them. What is kept of them is `Settings::llm`; asking them is
//! `crate::api::client`'s, with the address and the key made here. They are the Agent's providers too ([`for_agent`]).

use std::collections::BTreeMap;

use fluent::el::repaint;

#[cfg(feature = "desktop")]
use agent_client::model::{ApiProvider, FamilySetting, ModelCapability, ModelProfile, ProviderFamily};
// (the start of the id of a provider in the Agent's list, before its id here)
#[cfg(feature = "desktop")]
use agent_page::offers::API as AGENT;

use super::*;
use crate::api::{self, Format, Trial, client};

/// Where a provider's language models are asked.
#[derive(Clone, Debug, PartialEq)]
pub struct At {
    pub format: Format,
    /// Its address (a part of a key may go into it: `{cred.resource}`).
    pub base: String,
    /// The key it is asked with (its id; none: there is none yet).
    pub key: Option<String>,
    /// It lists its models.
    pub lists: bool,
    /// The name of the key's first part.
    first: String,
    /// Its keys are ChatGPT accounts: signed in to, nothing in the credential store, asked as Codex asks.
    pub account: bool,
}

/// An address with a format's path after it, where it is not there yet.
fn joined(base: &str, path: &str) -> String {
    let base = base.trim().trim_end_matches('/');
    let last = |s: &str| s.rsplit('/').next().unwrap_or_default().to_owned();
    if path.is_empty() || base.ends_with(path) || last(base) == last(path) { base.to_owned() } else { format!("{base}{path}") }
}

/// What the address of a provider of the user's asks language models in, and where.
fn door(o: &Own) -> Option<(Format, String, bool)> {
    if o.base.trim().is_empty() {
        return None;
    }
    // (a ChatGPT account is signed in to, which one's own is not)
    let l = catalog::provider(o.format()).filter(|p| !matches!(p.auth, Auth::Chatgpt {}))?.llm.as_ref()?;
    Some((l.format, joined(&o.base, &l.path), l.list))
}

/// Whether an address answers with a list of models when it is asked as a format asks for its language models.
pub(super) fn answers(format: &Provider, base: &str, key: &str) -> bool {
    let Some(l) = format.llm.as_ref().filter(|l| l.list) else { return false };
    let p = api::Provider { format: l.format, base: joined(base, &l.path), key: Some(key.to_owned()), ..api::Provider::default() };
    client::models(&p).is_ok_and(|m| !m.is_empty())
}

/// Whether a provider has language models at all (its format has them, its address yet to be typed or not).
pub fn has(s: &Saved, provider: &str) -> bool {
    match s.media.own.iter().find(|o| o.id == provider) {
        Some(o) => catalog::provider(o.format()).is_some_and(|p| p.llm.is_some() && !matches!(p.auth, Auth::Chatgpt {})),
        None => catalog::provider(provider).is_some_and(|p| p.builtin && p.llm.is_some()),
    }
}

/// Where a provider's language models are asked (none: it has none, or no address yet).
pub fn at(s: &Saved, provider: &str) -> Option<At> {
    let key = keys_of(s, provider).find(|k| k.has_key).or_else(|| keys_of(s, provider).next());
    let (format, base, lists, account) = match s.media.own.iter().find(|o| o.id == provider) {
        Some(o) => {
            let (format, base, lists) = door(o)?;
            (format, base, lists, false)
        }
        None => {
            let p = catalog::provider(provider).filter(|p| p.builtin)?;
            let l = p.llm.as_ref()?;
            let region = key.map(|k| k.region.as_str()).filter(|r| !r.is_empty()).unwrap_or(&p.base);
            (l.format, joined(region, &l.path), l.list, matches!(p.auth, Auth::Chatgpt {}))
        }
    };
    let first = cred_of(s, provider).first().map_or_else(|| "key".to_owned(), |c| c.key.clone());
    // (its parts in plain sight are the key's in the settings)
    let mut base = base;
    for (part, v) in key.map(|k| &k.plain).into_iter().flatten() {
        base = base.replace(&format!("{{cred.{part}}}"), v);
    }
    Some(At { format, base, key: key.filter(|k| k.has_key).map(|k| k.id.clone()), lists, first, account })
}

/// What the client asks it with: the key read from the credential store, its other parts put into the address (a
/// ChatGPT account's token, refreshed when it is about to end, and what goes with it).
fn wire(at: &At) -> Result<api::Provider, String> {
    if at.account {
        let id = at.key.as_deref().ok_or("还没登录 ChatGPT")?;
        let (mut key, mut headers) = (String::new(), Vec::new());
        for (k, v) in super::chatgpt::headers(id)? {
            match v.strip_prefix("Bearer ").filter(|_| k.eq_ignore_ascii_case("authorization")) {
                Some(token) => key = token.to_owned(),
                None => headers.push((k, v)),
            }
        }
        return Ok(api::Provider { format: at.format, base: at.base.clone(), key: Some(key), headers, ..api::Provider::default() });
    }
    let parts = match &at.key {
        Some(id) => keys::get(&store_id(id))?.map(|s| parts_of(&s, &at.first)).unwrap_or_default(),
        None => BTreeMap::new(),
    };
    let mut base = at.base.clone();
    for (k, v) in &parts {
        base = base.replace(&format!("{{cred.{k}}}"), v);
    }
    if base.contains("{cred.") {
        return Err("密钥还缺一部分".into());
    }
    let key = parts.get(&at.first).cloned().unwrap_or_default();
    Ok(api::Provider { format: at.format, base, key: Some(key), ..api::Provider::default() })
}

/// Everything a provider lists where its language models are asked, the media models too (a thread's work).
pub(super) fn listed(at: &At) -> Result<Vec<api::Model>, String> {
    wire(at).and_then(|p| client::models(&p))
}

/// Changes the language models kept of a provider, and saves them.
pub fn change(app: &mut App, provider: &str, f: impl FnOnce(&mut Vec<api::Model>)) {
    let all = &mut app.saved.media.llm;
    f(all.entry(provider.to_owned()).or_default());
    if all.get(provider).is_some_and(|v| v.is_empty()) {
        all.remove(provider);
    }
    app.save();
    repaint();
}

/// Keeps models of a provider's list, or lets them go.
pub fn keep(app: &mut App, provider: &str, list: &[api::Model], on: bool) {
    change(app, provider, |kept| {
        for m in list {
            match (on, kept.iter().position(|k| k.id == m.id)) {
                (true, None) => kept.push(m.clone()),
                (false, Some(i)) => drop(kept.remove(i)),
                _ => {}
            }
        }
    });
}

/// What the page holds of a provider that is gone.
pub(super) fn forget(app: &mut App, provider: &str) {
    let desk = &mut app.api;
    desk.listing.remove(provider);
    desk.found.remove(provider);
    desk.list_errors.remove(provider);
    desk.trials.retain(|(p, _), _| p != provider);
    desk.editing = desk.editing.take().filter(|e| e.provider != provider);
}

/// Asks a provider for its language models. What it answers waits in `api::Desk::found`, without the media models of
/// its list; what is known of the ones kept is filled in.
pub fn list(app: &mut App, provider: &str) {
    let Some(was) = at(&app.saved, provider).filter(|a| a.lists) else { return };
    let id = provider.to_owned();
    if app.demo || !app.api.listing.insert(id.clone()) {
        return;
    }
    app.api.list_errors.remove(&id);
    repaint();
    app.spawn(move |task| {
        // (Codex lists the models of a ChatGPT account for a version of its client)
        let models = |p: &api::Provider| match was.account {
            true => client::models_at(&format!("{}/models?client_version={}", p.base.trim_end_matches('/'), super::chatgpt::CLIENT_VERSION), p),
            false => client::models(p),
        };
        let r = wire(&was).and_then(|p| models(&p)).map(|all| all.into_iter().filter(|m| !reach::is_media(&m.id)).collect::<Vec<_>>());
        task.post(move |app| {
            app.api.listing.remove(&id);
            // (pointed elsewhere meanwhile: that answer is not its)
            if at(&app.saved, &id).as_ref() == Some(&was) {
                match r {
                    Ok(found) if found.is_empty() => drop(app.api.list_errors.insert(id, "它的列表里没有语言模型".into())),
                    Ok(found) => {
                        change(app, &id, |kept| {
                            for m in kept {
                                if let Some(said) = found.iter().find(|f| f.id == m.id) {
                                    api::fill(m, said);
                                }
                            }
                        });
                        app.api.found.insert(id, found);
                    }
                    Err(e) => drop(app.api.list_errors.insert(id, e)),
                }
            }
            repaint();
        });
    });
}

/// Asks a model for a word, to see that it answers.
pub fn try_model(app: &mut App, provider: &str, model: &str) {
    let Some(was) = at(&app.saved, provider) else { return };
    let key = (provider.to_owned(), model.to_owned());
    if app.demo || app.api.trials.get(&key) == Some(&Trial::Running) {
        return;
    }
    app.api.trials.insert(key.clone(), Trial::Running);
    repaint();
    app.spawn(move |task| {
        let began = std::time::Instant::now();
        // (Codex wants what it is told to be, and takes no most)
        let ask = match was.account {
            true => client::Ask { system: "Answer in one word.".into(), turns: vec![client::Turn::user("Reply with OK.")], ..client::Ask::default() },
            false => client::Ask { turns: vec![client::Turn::user("Reply with OK.")], most: Some(64), ..client::Ask::default() },
        };
        let r = wire(&was).and_then(|p| client::ask(&p, &key.1, &ask, &mut |_| true));
        let ms = began.elapsed().as_millis() as u64;
        task.post(move |app| {
            let went = match r {
                Ok(_) => Trial::Done(ms),
                Err(e) => Trial::Failed(e),
            };
            app.api.trials.insert(key, went);
            repaint();
        });
    });
}

// ---------------------------------------------------------------- the Agent's

/// A provider of the Agent's list, and what it is asked with.
#[cfg(feature = "desktop")]
#[derive(Clone, Debug, PartialEq)]
pub struct ForAgent {
    pub provider: ApiProvider,
    pub key: Cred,
}

/// What a provider of the Agent's is asked with.
#[cfg(feature = "desktop")]
#[derive(Clone, Debug, PartialEq)]
pub enum Cred {
    /// Nothing: one of the user's own on this network.
    None,
    /// A key: its id and the name of its first part.
    Key { id: String, first: String },
    /// A ChatGPT account (its id), as Codex is asked.
    Account(String),
}

/// The Agent's list of providers: those turned on with language models kept that can be asked (with a key, or one of
/// the user's own on this network), in the order they are listed here. An address with a part of a key in it is as it is
/// here: [`filled`] puts the part in.
#[cfg(feature = "desktop")]
pub fn for_agent(s: &Saved) -> Vec<ForAgent> {
    order(s).iter().filter_map(|id| for_agent_one(s, id, &named(s, id))).collect()
}

/// A provider's name as it is shown (one of the user's own as it was typed).
#[cfg(feature = "desktop")]
fn named(s: &Saved, id: &str) -> String {
    match s.media.own.iter().find(|o| o.id == id) {
        Some(o) => o.name.clone(),
        None => catalog::provider(id).map(|p| crate::i18n::tr(&p.name).to_string()).unwrap_or_default(),
    }
}

/// How many of them come before the Agent's Claude Agent, which stands among them where it is listed here.
#[cfg(feature = "desktop")]
pub fn before_claude<'a>(s: &Saved, all: impl Iterator<Item = &'a ApiProvider>) -> usize {
    let order = order(s);
    let at = |id: &str| order.iter().position(|x| x == id);
    let claude = at(CLAUDE);
    all.filter(|p| at(p.id.trim_start_matches(AGENT)) < claude).count()
}

#[cfg(feature = "desktop")]
fn for_agent_one(s: &Saved, id: &str, name: &str) -> Option<ForAgent> {
    let kept = s.media.llm.get(id).filter(|m| !m.is_empty() && Side::Llm.on(s, id))?;
    let at = at(s, id)?;
    let own = s.media.own.iter().any(|o| o.id == id);
    if at.key.is_none() && !(own && api::is_local(&at.base)) {
        return None;
    }
    let family = if at.account { ProviderFamily::OpenaiCodex } else { family_of(at.format) };
    let mut settings = BTreeMap::new();
    if let Some(region) = bedrock_region(&at.base).filter(|_| family == ProviderFamily::Bedrock) {
        settings.insert(FamilySetting::Region, region);
    }
    let reasoning = agent_client::model_capabilities::normalize_reasoning_content(&serde_json::Value::Null, family);
    let models = kept
        .iter()
        .map(|m| ModelProfile {
            id: m.id.clone(),
            name: m.name.trim().to_owned(),
            group: m.group.clone(),
            context_window: (m.context > 0).then_some(m.context),
            max_output_tokens: (m.output > 0).then_some(m.output),
            capabilities: if m.vision { [ModelCapability::ImageRecognition].into() } else { Default::default() },
            reasoning_content: reasoning,
            prompt_cache: true,
            cache_ttl_minutes: None,
        })
        .collect();
    // (one of the user's with no name yet is called by its address)
    let name = if name.trim().is_empty() { at.base.split("://").last().unwrap_or_default().trim_end_matches('/').to_owned() } else { name.trim().to_owned() };
    // (Codex's address is the Agent's to know)
    let base_url = if at.account { String::new() } else { at.base.clone() };
    let provider = ApiProvider { id: format!("{AGENT}{id}"), name, enabled: true, family, base_url, family_settings: settings, notes: String::new(), models, active_model_id: None };
    let key = match at.key {
        Some(key) if at.account => Cred::Account(key),
        Some(id) => Cred::Key { id, first: at.first },
        None => Cred::None,
    };
    Some(ForAgent { provider, key })
}

/// The Agent's name for a format. Vertex is asked as here, with a key and no project (its express mode), which the
/// Agent's Gemini format does at Vertex's address.
#[cfg(feature = "desktop")]
fn family_of(f: Format) -> ProviderFamily {
    match f {
        Format::OpenaiResponses => ProviderFamily::OpenaiResponses,
        Format::OpenaiChat => ProviderFamily::OpenaiChat,
        Format::Anthropic => ProviderFamily::Anthropic,
        Format::Google | Format::Vertex => ProviderFamily::Google,
        Format::Xai => ProviderFamily::Xai,
        Format::Azure => ProviderFamily::Azure,
        Format::Bedrock => ProviderFamily::Bedrock,
        Format::OpenaiCompatible => ProviderFamily::OpenaiCompatible,
    }
}

/// The AWS region in a Bedrock address (`bedrock-runtime.us-east-1.amazonaws.com`), which the Agent asks for.
#[cfg(feature = "desktop")]
fn bedrock_region(base: &str) -> Option<String> {
    let host = base.split("://").last()?.split(['/', ':']).next()?;
    let region = host.strip_prefix("bedrock-runtime.")?.strip_suffix(".amazonaws.com")?;
    (!region.is_empty() && !region.contains('.')).then(|| region.to_owned())
}

/// The Agent's providers with the parts of their keys put into their addresses (read from the credential store: only one
/// with such an address is read); one whose key lacks the part is left out.
#[cfg(feature = "desktop")]
pub fn filled(all: &[ForAgent]) -> Vec<ApiProvider> {
    let mut out = Vec::new();
    for one in all {
        let mut p = one.provider.clone();
        if p.base_url.contains("{cred.") {
            let parts = match &one.key {
                Cred::Key { id, first } => keys::get(&store_id(id)).ok().flatten().map(|s| parts_of(&s, first)).unwrap_or_default(),
                _ => BTreeMap::new(),
            };
            for (k, v) in &parts {
                p.base_url = p.base_url.replace(&format!("{{cred.{k}}}"), v);
            }
            if p.base_url.contains("{cred.") {
                continue;
            }
        }
        out.push(p);
    }
    out
}

/// What the Agent's providers are asked with, by their ids there.
#[cfg(feature = "desktop")]
pub type AgentKeys = Arc<Mutex<BTreeMap<String, Cred>>>;

/// Says which keys the Agent's providers are asked with.
#[cfg(feature = "desktop")]
pub fn set_agent_keys(to: &AgentKeys, all: &[ForAgent]) {
    *to.lock().unwrap_or_else(|p| p.into_inner()) = all.iter().map(|f| (f.provider.id.clone(), f.key.clone())).collect();
}

/// The key of one of the Agent's providers from here, read from the credential store when the Agent asks for it
/// (`agent_client::outside_keys`); `None` for a provider that is not from here.
#[cfg(feature = "desktop")]
pub fn agent_key(of: &AgentKeys, id: &str) -> Option<Result<Option<String>, String>> {
    let key = match of.lock().unwrap_or_else(|p| p.into_inner()).get(id) {
        Some(key) => key.clone(),
        // (one no longer here: it has no key, rather than one of the Agent's)
        None => return id.starts_with(AGENT).then_some(Ok(None)),
    };
    let Cred::Key { id: key, first } = key else { return Some(Ok(None)) };
    Some(keys::get(&store_id(&key)).map(|stored| stored.and_then(|s| parts_of(&s, &first).remove(&first)).filter(|k| !k.trim().is_empty())))
}

/// Where the sign-in of one of the Agent's providers from here is, when it is a ChatGPT account
/// (`agent_client::codex_oauth::set_outside`); `None` for any other.
#[cfg(feature = "desktop")]
pub fn agent_session(of: &AgentKeys, id: &str) -> Option<(&'static agent_client::codex_oauth::CodexOauthHost, String)> {
    match of.lock().unwrap_or_else(|p| p.into_inner()).get(id) {
        Some(Cred::Account(account)) => super::chatgpt::session(account),
        _ => None,
    }
}

// ---------------------------------------------------------------- the settings of an earlier version

/// The catalogue's format of a language-model format at an address, and the address without the format's path.
fn format_at(format: Format, base: &str) -> (&'static str, String) {
    let official = |p: &str| reach::official(base).is_some_and(|(o, _)| o.id == p);
    let id = match format {
        Format::OpenaiResponses => "openai",
        Format::OpenaiChat if official("openai") => "openai",
        Format::OpenaiChat | Format::OpenaiCompatible => COMMON,
        Format::Anthropic => "anthropic",
        Format::Google if official("gemini") => "gemini",
        Format::Google => "gemini-compatible",
        Format::Xai => "xai",
        Format::Azure => "azure",
        Format::Bedrock => "bedrock",
        Format::Vertex => "vertex",
    };
    let path = catalog::provider(id).and_then(|p| p.llm.as_ref()).map_or("", |l| l.path.as_str());
    let base = base.trim().trim_end_matches('/');
    (id, base.strip_suffix(path).filter(|_| !path.is_empty()).unwrap_or(base).to_owned())
}

/// Language-model providers of an earlier version of the settings, made providers of these: one at a leader's address
/// gives it its key and models, another is one of the user's own. Their keys move in the credential store.
pub fn take_old(app: &mut App) {
    let old = std::mem::take(&mut app.saved.providers);
    if old.is_empty() {
        return;
    }
    let mut moved = Vec::new();
    for p in old {
        let (protocol, base) = format_at(p.format, &p.root().unwrap_or_else(|_| p.base.clone()));
        let (to, region) = match reach::known(&base) {
            Some((lead, region)) if lead.llm.is_some() => (lead.id.clone(), region),
            _ => {
                let id = format!("own-{}", p.id);
                app.saved.media.own.push(Own { id: id.clone(), name: p.name.clone(), protocol: protocol.to_owned(), base, models: Vec::new() });
                (id, String::new())
            }
        };
        if p.has_key {
            let taken: Vec<String> = keys_of(&app.saved, &to).map(|k| k.name.clone()).collect();
            let name = (1..).map(|n| n.to_string()).find(|n| !taken.contains(n)).unwrap_or_default();
            app.saved.media.keys.push(Key { id: p.id.clone(), provider: to.clone(), name, region, has_key: true, ..Key::default() });
            moved.push(p.id.clone());
        }
        let kept = app.saved.media.llm.entry(to).or_default();
        for m in p.models {
            if kept.iter().all(|k| k.id != m.id) {
                kept.push(m);
            }
        }
    }
    app.save();
    if !app.demo && !moved.is_empty() {
        app.spawn(move |_| {
            for id in moved {
                if let Ok(Some(k)) = keys::get(&id)
                    && keys::set(&store_id(&id), &k).is_ok()
                {
                    let _ = keys::set(&id, "");
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s_with(own: Vec<Own>, keys: Vec<Key>) -> Saved {
        let mut s = Saved::default();
        s.media.own = own;
        s.media.keys = keys;
        s
    }

    #[test]
    fn a_leader_is_asked_at_its_keys_region_in_its_format() {
        let k = Key { id: "k".into(), provider: "dashscope".into(), region: "https://dashscope-intl.aliyuncs.com".into(), has_key: true, ..Key::default() };
        let at = at(&s_with(Vec::new(), vec![k]), "dashscope").unwrap();
        assert_eq!((at.format, at.base.as_str(), at.key.as_deref()), (Format::OpenaiChat, "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", Some("k")));
        let s = s_with(Vec::new(), Vec::new());
        assert_eq!(super::at(&s, "gemini").unwrap().base, "https://generativelanguage.googleapis.com/v1beta");
        assert_eq!(super::at(&s, "anthropic").unwrap().format, Format::Anthropic);
        assert!(super::at(&s, "chatgpt").is_some_and(|a| a.account && a.key.is_none()) && has(&s, "chatgpt"), "its language models are asked with an account");
        assert!(super::at(&s, "bfl").is_none(), "a format is not built in");
        assert!(!super::at(&s, "zhipu").unwrap().lists && super::at(&s, "moonshot").unwrap().lists, "one with no list has its models typed in");
    }

    #[test]
    fn ones_own_is_asked_at_its_address_in_its_format() {
        let own = |protocol: &str, base: &str| s_with(vec![Own { id: "own-1".into(), protocol: protocol.into(), base: base.into(), ..Own::default() }], Vec::new());
        let at = at(&own("", "https://relay.example/v1/"), "own-1").unwrap();
        assert_eq!((at.format, at.base.as_str(), at.key), (Format::OpenaiCompatible, "https://relay.example/v1", None));
        assert_eq!(super::at(&own("gemini-compatible", "https://relay.example/gemini"), "own-1").unwrap().base, "https://relay.example/gemini/v1beta");
        assert_eq!(super::at(&own("gemini-compatible", "https://relay.example/gemini/v1beta"), "own-1").unwrap().base, "https://relay.example/gemini/v1beta");
        assert_eq!(super::at(&own("zhipu", "https://open.bigmodel.cn/api"), "own-1").unwrap().base, "https://open.bigmodel.cn/api/paas/v4");
        let only_media = own("bfl", "https://api.bfl.ai");
        assert!(super::at(&only_media, "own-1").is_none() && !has(&only_media, "own-1"));
        assert!(has(&own("", ""), "own-1") && super::at(&own("", ""), "own-1").is_none(), "an address yet to be typed");
    }

    #[test]
    fn a_key_of_parts_fills_the_address_and_is_sent_by_its_first() {
        crate::api::keys::keep_in_memory();
        keys::set(&store_id("az"), r#"{"key":"k-1","resource":"mine"}"#).unwrap();
        let at = At { format: Format::Azure, base: "https://{cred.resource}.services.ai.azure.com/openai".into(), key: Some("az".into()), lists: true, first: "key".into(), account: false };
        let p = wire(&at).unwrap();
        assert_eq!((p.base.as_str(), p.key.as_deref()), ("https://mine.services.ai.azure.com/openai", Some("k-1")));
        assert!(wire(&At { key: None, ..at }).unwrap_err().contains("缺"));
    }

    #[cfg(feature = "desktop")]
    #[test]
    fn the_agents_providers_are_those_with_models_kept_that_can_be_asked() {
        crate::api::keys::keep_in_memory();
        let m = |id: &str| vec![api::Model { id: id.into(), ..api::Model::default() }];
        let key = |id: &str, provider: &str| Key { id: id.into(), provider: provider.into(), has_key: true, ..Key::default() };
        let own = |id: &str, name: &str, protocol: &str, base: &str| Own { id: id.into(), name: name.into(), protocol: protocol.into(), base: base.into(), ..Own::default() };
        let mut s = s_with(
            vec![
                own("own-here", "", "", "http://localhost:11434/v1"),
                own("own-far", "Far", "", "https://relay.example/v1"),
                own("own-az", "Az", "azure", "https://{cred.resource}.services.ai.azure.com"),
                own("own-br", "Br", "bedrock", "https://bedrock-runtime.eu-west-1.amazonaws.com"),
            ],
            vec![key("ag-vx", "vertex"), key("ag-az", "own-az"), key("ag-br", "own-br")],
        );
        for (p, id) in [("own-here", "a"), ("own-far", "b"), ("own-az", "c"), ("own-br", "d"), ("vertex", "e"), ("gemini", "f")] {
            s.media.llm.insert(p.into(), m(id));
        }
        let all = for_agent(&s);
        let ids: Vec<&str> = all.iter().map(|f| f.provider.id.as_str()).collect();
        assert_eq!(ids, ["korat-api-own-here", "korat-api-own-az", "korat-api-own-br", "korat-api-vertex"], "one far with no key is not; nor one with no models kept, nor one with no key");
        let here = &all[0];
        assert_eq!((here.provider.name.as_str(), here.key.clone(), here.provider.family), ("localhost:11434/v1", Cred::None, ProviderFamily::OpenaiCompatible), "one of the user's on this network needs no key, nor a name");
        assert_eq!(all[2].provider.family_settings.get(&FamilySetting::Region).map(String::as_str), Some("eu-west-1"));
        let vertex = &all[3].provider;
        assert_eq!((vertex.family, vertex.base_url.as_str()), (ProviderFamily::Google, "https://aiplatform.googleapis.com/v1/publishers/google"), "Vertex with a key, as Gemini at its address");

        // A part of a key goes into the address; one without it is left out.
        keys::set(&store_id("ag-az"), r#"{"key":"k-1","resource":"mine"}"#).unwrap();
        let bases: Vec<String> = filled(&all).into_iter().map(|p| p.base_url).collect();
        assert_eq!(bases[1], "https://mine.services.ai.azure.com/openai");
        keys::set(&store_id("ag-az"), r#"{"key":"k-1"}"#).unwrap();
        assert_eq!(filled(&all).len(), 3);

        // Asked with the key's first part, read when it is asked.
        let to = AgentKeys::default();
        set_agent_keys(&to, &all);
        assert_eq!(agent_key(&to, "korat-api-own-az"), Some(Ok(Some("k-1".into()))));
        assert_eq!(agent_key(&to, "korat-api-own-here"), Some(Ok(None)));
        assert_eq!(agent_key(&to, "korat-api-gone"), Some(Ok(None)), "one no longer here has none");
        assert_eq!(agent_key(&to, "provider_1"), None, "one of the Agent's own is not asked here");
        assert!(agent_session(&to, "korat-api-own-az").is_none(), "a key is no sign-in");

        // A ChatGPT account is asked as Codex asks: at the Agent's own address, its sign-in here.
        crate::media::chatgpt::set_root(&std::env::temp_dir().join(format!("korat-llm-chatgpt-{}", std::process::id())));
        s.media.keys.push(Key { id: "ag-gpt".into(), provider: "chatgpt".into(), name: "cat@example.com".into(), has_key: true, ..Key::default() });
        s.media.llm.insert("chatgpt".into(), m("gpt-5.5-codex"));
        let all = for_agent(&s);
        let gpt = all.iter().find(|f| f.provider.id == "korat-api-chatgpt").unwrap();
        assert_eq!((gpt.provider.family, gpt.provider.base_url.as_str(), gpt.key.clone()), (ProviderFamily::OpenaiCodex, "", Cred::Account("ag-gpt".into())));
        set_agent_keys(&to, &all);
        assert_eq!(agent_key(&to, "korat-api-chatgpt"), Some(Ok(None)), "no key");
        assert_eq!(agent_session(&to, "korat-api-chatgpt").map(|(_, id)| id).as_deref(), Some("ag-gpt"));
    }

    #[test]
    fn the_settings_of_an_earlier_version_are_taken_whole() {
        crate::api::keys::keep_in_memory();
        keys::set("old-a", "sk-a").unwrap();
        let mut app = App::new(std::env::temp_dir().join(format!("korat-llm-old-{}", std::process::id())), std::sync::Arc::new(|| {}));
        let m = |id: &str| api::Model { id: id.into(), ..api::Model::default() };
        app.saved.providers = vec![
            api::Provider { id: "old-a".into(), name: "Anthropic".into(), format: Format::Anthropic, base: "https://api.anthropic.com/v1".into(), has_key: true, models: vec![m("claude-x")], ..api::Provider::default() },
            api::Provider { id: "old-b".into(), name: "Here".into(), format: Format::OpenaiCompatible, base: "http://localhost:11434/v1".into(), models: vec![m("qwen")], ..api::Provider::default() },
            api::Provider { id: "old-c".into(), name: "Relay".into(), format: Format::Google, base: "https://relay.example/v1beta".into(), ..api::Provider::default() },
        ];
        take_old(&mut app);
        let s = &app.saved;
        assert!(s.providers.is_empty());
        assert!(matches!(&s.media.keys[..], [k] if k.id == "old-a" && k.provider == "anthropic" && k.has_key));
        assert_eq!(s.media.llm["anthropic"][0].id, "claude-x");
        let own: Vec<(&str, &str, &str)> = s.media.own.iter().map(|o| (o.name.as_str(), o.protocol.as_str(), o.base.as_str())).collect();
        assert_eq!(own, [("Here", COMMON, "http://localhost:11434/v1"), ("Relay", "gemini-compatible", "https://relay.example")]);
        assert_eq!(at(s, "own-old-c").unwrap().base, "https://relay.example/v1beta");
        assert_eq!(s.media.llm["own-old-b"][0].id, "qwen");
    }
}
