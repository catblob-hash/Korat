//! Media models behind APIs: which there are and who runs them (`catalog`), the user's keys and own providers (in the
//! settings), and a node's requests carried out (`run`). The nodes themselves are `graph::n_api`'s.

pub mod catalog;
#[cfg_attr(not(feature = "desktop"), path = "chatgpt_off.rs")]
pub mod chatgpt;
mod cues;
pub mod llm;
pub mod reach;
pub mod run;
mod sign;
mod table;
mod template;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use fluent::el::repaint;
use serde::{Deserialize, Serialize};

pub use catalog::{Auth, Kind, Model, Provider, catalog, choice_text};
pub use run::{File, Go, Item, Via, typed};
pub use template::Names;

use crate::api::keys;
use crate::app::{App, Dialog, Saved, SettingsTab};
use crate::ui::el::toast_error;

/// Where results are kept, in the data folder.
pub fn store(data_dir: &Path) -> PathBuf {
    data_dir.join("api")
}

/// At start, before any node holds a result: the accounts' folder said, and the results kept cut back to their room.
pub fn start(data_dir: &Path) {
    chatgpt::set_root(data_dir);
    let store = store(data_dir);
    std::thread::spawn(move || run::prune(&store, 8 << 30));
}

// ---------------------------------------------------------------- what is saved

/// What the settings keep: the keys (not what they are: that is in the system's credential store) and the user's own
/// providers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub keys: Vec<Key>,
    pub own: Vec<Own>,
    /// What was set of the providers' own options (by provider, then option); the others are as the catalogue has them.
    pub options: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    /// The language models kept of each provider (by its id).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub llm: BTreeMap<String, Vec<crate::api::Model>>,
    /// The media models of each provider built in (by its id), as its list had them or as they were picked: it has
    /// those and no others. One of the user's own keeps its in `Own::models`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub has: BTreeMap<String, Vec<OwnModel>>,
    /// The providers turned on (built in or the user's own) for their media models: only they run any. None in settings of a
    /// version before there was a switch, where every one was ([`Settings::settle`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on: Option<BTreeSet<String>>,
    /// The ones turned on for their language models: only theirs are the Agent's. None in settings of a version with one
    /// switch for both kinds: those of `on`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_llm: Option<BTreeSet<String>>,
    /// The providers as the user put them (all there were, by their ids; none: nobody moved any). See [`order`].
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
}

impl Settings {
    /// Whether a provider's switch on a page is on ([`Side::on`] says whether it is on for what the page is for).
    fn is_on(&self, side: Side, provider: &str) -> bool {
        let on = match side {
            Side::Llm => self.on_llm.as_ref().or(self.on.as_ref()),
            Side::Media => self.on.as_ref(),
        };
        on.is_none_or(|on| on.contains(provider))
    }

    /// Settings read from a version before the switch: the providers that could be asked stay on (those with a key filled
    /// in, and the user's own), the others are off. From one with a switch for both kinds of models: each kind has it as it
    /// was.
    pub fn settle(&mut self) {
        if self.on.is_none() {
            let mut on: BTreeSet<String> = self.keys.iter().filter(|k| k.has_key).map(|k| k.provider.clone()).collect();
            on.extend(self.own.iter().map(|o| o.id.clone()));
            self.on = Some(on);
        }
        if self.on_llm.is_none() {
            self.on_llm = self.on.clone();
        }
    }

    pub fn set_on(&mut self, side: Side, provider: &str, to: bool) {
        self.settle();
        let on = match side {
            Side::Llm => &mut self.on_llm,
            Side::Media => &mut self.on,
        };
        let on = on.get_or_insert_with(BTreeSet::new);
        if to {
            on.insert(provider.to_owned());
        } else {
            on.remove(provider);
        }
    }

    /// The same on both pages.
    pub fn set_both(&mut self, provider: &str, to: bool) {
        for side in Side::ALL {
            self.set_on(side, provider, to);
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Key {
    pub id: String,
    pub provider: String,
    pub name: String,
    /// The address of its region ("": the provider's first).
    pub region: String,
    /// Its parts in plain sight (no secret: a workspace's id), kept here and not with the key.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub plain: BTreeMap<String, String>,
    /// It is filled in (signed in, for an account).
    pub has_key: bool,
}

/// A provider the user set up: an address that speaks a known provider's protocol, and the models it has.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "OwnFile")]
pub struct Own {
    pub id: String,
    pub name: String,
    /// A catalogue provider's id: whose requests its address takes ("": the common one's).
    pub protocol: String,
    pub base: String,
    pub models: Vec<OwnModel>,
}

impl Own {
    /// The format its address speaks.
    pub fn format(&self) -> &str {
        if self.protocol.is_empty() { COMMON } else { &self.protocol }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OwnModel {
    /// The model's key in the catalogue.
    pub key: String,
    /// What this provider calls it ("": as its protocol does).
    pub id: String,
    /// Whose requests it takes here, where its provider's list says that is not the provider's own format ("": that one).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub protocol: String,
    /// Where that protocol starts here ("": where the provider's address puts it).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub base: String,
    /// Its names there by use, where it lists one for each (`…-i2v`, `…-t2v`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tasks: Vec<Task>,
}

/// A provider of the user's as the settings have it: one of an earlier version had several addresses, each with a format
/// or none (its models' own, as its list told).
#[derive(Default, Deserialize)]
#[serde(default)]
struct OwnFile {
    id: String,
    name: String,
    protocol: String,
    base: String,
    doors: Vec<Door>,
    models: Vec<OwnModel>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct Door {
    protocol: String,
    base: String,
}

impl From<OwnFile> for Own {
    fn from(f: OwnFile) -> Own {
        let mut o = Own { id: f.id, name: f.name, protocol: f.protocol, base: f.base, models: f.models };
        let Some(first) = f.doors.first().filter(|_| o.base.is_empty() && o.protocol.is_empty()) else { return o };
        (o.protocol, o.base) = (if first.protocol.is_empty() { COMMON.to_owned() } else { first.protocol.clone() }, first.base.clone());
        // (a model that was asked at another of its addresses keeps that one; at a first address with a format of its
        // own, every model was asked in it)
        for m in &mut o.models {
            let Some(model) = catalog::model(&m.key) else { continue };
            let ways = f.doors.iter().enumerate().filter_map(|(i, d)| {
                let open = d.protocol.is_empty();
                let p = catalog::provider(if !open {
                    &d.protocol
                } else if m.protocol.is_empty() {
                    COMMON
                } else {
                    &m.protocol
                })?;
                Some((i, p, route_of(p, model)?, open))
            });
            match ways.min_by_key(|(_, p, r, open)| (p.id != m.protocol, r.model == "*", *open)) {
                Some((i, p, _, open)) if i > 0 => (m.protocol, m.base) = (p.id.clone(), if open { reach::base_at(p, &f.doors[i].base) } else { door_base(p, &f.doors[i].base) }),
                _ if !first.protocol.is_empty() => m.protocol.clear(),
                _ => {}
            }
        }
        o
    }
}

pub use catalog::Task;

/// The protocol a new provider of the user's speaks.
pub const COMMON: &str = "openai-compatible";
/// The format of a provider that speaks none of ours: only its address, and the headers its key goes in.
pub const CUSTOM: &str = "custom";

// ---------------------------------------------------------------- their two pages

/// A page of the settings with the providers on it: with their language models, or with their media models. A provider
/// that has both is on both, with the same keys; each page has a switch of its own for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Llm,
    Media,
}

impl Side {
    pub const ALL: [Side; 2] = [Side::Llm, Side::Media];

    /// The other page.
    pub fn other(self) -> Side {
        match self {
            Side::Llm => Side::Media,
            Side::Media => Side::Llm,
        }
    }

    /// Whether a format has models of this page's kind. (One that has none of either kind has requests of the user's own,
    /// which are the media nodes'.)
    pub fn speaks(self, format: &Provider) -> bool {
        match self {
            Side::Llm => format.llm.is_some(),
            Side::Media => !format.routes.is_empty() || format.llm.is_none(),
        }
    }

    /// Whether a provider (built in or the user's own) is on this page.
    pub fn has(self, s: &Saved, provider: &str) -> bool {
        let own = s.media.own.iter().find(|o| o.id == provider);
        match self {
            Side::Llm => provider == CLAUDE || llm::has(s, provider),
            Side::Media => match own {
                Some(o) => !o.models.is_empty() || catalog::provider(o.format()).is_none_or(|p| self.speaks(p)),
                None => catalog::provider(provider).is_some_and(|p| p.builtin && self.speaks(p)),
            },
        }
    }

    /// Whether a provider is turned on for what this page is for: by its switch here, or where it is only on the other page
    /// (a media node's own request asks one with language models alone), by the one there.
    pub fn on(self, s: &Saved, provider: &str) -> bool {
        let at = if self.has(s, provider) { self } else { self.other() };
        s.media.is_on(at, provider)
    }
}

/// Turns a provider that got its first key on, on both pages. One that is on on either stays as it was set.
fn first_key(s: &mut Saved, provider: &str) {
    if !Side::ALL.iter().any(|side| side.on(s, provider)) {
        s.media.set_both(provider, true);
    }
}

/// Picks a provider on the pages it is on; where the one in view is not one of them, the other is shown.
pub fn show(app: &mut App, provider: &str) {
    for side in Side::ALL.into_iter().filter(|side| side.has(&app.saved, provider)) {
        app.media_desk.pick(side, provider);
        if app.settings == SettingsTab::Api(side.other()) && !side.other().has(&app.saved, provider) {
            app.settings = SettingsTab::Api(side);
        }
    }
}

// ---------------------------------------------------------------- their order

/// The Agent's Claude Agent among the providers: the Agent's host's, which only the Agent asks.
pub const CLAUDE: &str = "claude-agent";

/// The providers in the order they are listed, here and in the Agent: as the user put them. By themselves they are the
/// user's own as they were added, then the ones built in by name; one nobody moved yet comes after the one it follows
/// there.
pub fn order(s: &Saved) -> Vec<String> {
    let mut known: Vec<(String, String)> = catalog().providers.iter().filter(|p| p.builtin).map(|p| (crate::i18n::tr(&p.name).to_lowercase(), p.id.clone())).collect();
    known.push(("claude agent".into(), CLAUDE.into()));
    known.sort();
    let usual: Vec<String> = s.media.own.iter().map(|o| o.id.clone()).chain(known.into_iter().map(|(_, id)| id)).collect();
    let mut out: Vec<String> = s.media.order.iter().filter(|id| usual.contains(id)).cloned().collect();
    for (i, id) in usual.iter().enumerate().filter(|(_, id)| !s.media.order.contains(id)) {
        let at = usual[..i].iter().rev().find_map(|before| out.iter().position(|x| x == before)).map_or(0, |k| k + 1);
        out.insert(at, id.clone());
    }
    out
}

/// Puts a provider next to another one (`after` it, or before).
pub fn put(app: &mut App, id: &str, next: &str, after: bool) {
    let mut all = order(&app.saved);
    all.retain(|x| x != id);
    let Some(at) = all.iter().position(|x| x == next) else { return };
    all.insert(at + usize::from(after), id.to_owned());
    app.saved.media.order = all;
    app.save();
    repaint();
}

/// Moves a provider by one place among those `listed` with it.
pub fn nudge(app: &mut App, id: &str, down: bool, listed: &[String]) {
    let next = listed.iter().position(|x| x == id).and_then(|i| if down { listed.get(i + 1) } else { listed.get(i.checked_sub(1)?) });
    if let Some(next) = next {
        put(app, id, next, down);
    }
}

// ---------------------------------------------------------------- who runs a model

/// Everyone who runs a model: the providers built in that have it, its maker first, then the user's own that have it;
/// of those turned on for them. A provider has the models its list had or that were picked for it, and no others.
pub fn vias(s: &Saved, m: &'static Model) -> Vec<Via> {
    if run::custom::is(m) {
        return every(s);
    }
    let mut known: Vec<&'static Provider> = catalog().providers.iter().filter(|p| p.builtin && s.media.has.get(&p.id).is_some_and(|v| v.iter().any(|x| x.key == m.key)) && Side::Media.on(s, &p.id)).collect();
    // (the maker's, the one named after it before another of its own: OpenAI before ChatGPT)
    known.sort_by_key(|p| (!makes(p, m), !p.name.eq_ignore_ascii_case(&m.maker)));
    let mut v: Vec<Via> = known.into_iter().filter_map(|p| has_via(&shelf_of(s, p), m, false)).collect();
    for o in s.media.own.iter().filter(|o| Side::Media.on(s, &o.id)) {
        v.extend(has_via(o, m, true));
    }
    v
}

/// Every provider turned on, in the order they are listed, as the user's own requests ask them: at their address, with
/// their way of taking a key. (Not an account, which has no address of its own.)
fn every(s: &Saved) -> Vec<Via> {
    let on = order(s).into_iter().filter(|id| Side::Media.on(s, id)).filter_map(|id| Some((shelf(s, &id)?, s.media.own.iter().any(|o| o.id == id))));
    on.filter_map(|(o, own)| {
        let proto = catalog::provider(o.format()).filter(|p| own || !matches!(p.auth, Auth::Chatgpt {}))?;
        Some(Via { provider: o.id, name: o.name, proto, route: run::custom::route(), model: String::new(), base: o.base, tasks: Vec::new(), own })
    })
    .collect()
}

/// Whether a provider is a model's maker (it runs no one else's, or is named as the maker).
fn makes(p: &Provider, m: &Model) -> bool {
    static FIRST: catalog::Once<HashMap<&'static str, HashSet<&'static str>>> = catalog::Once::new();
    let makers = FIRST.get(|| catalog().providers.iter().map(|p| (p.id.as_str(), p.routes.iter().filter_map(|r| catalog::model(&r.model)).map(|m| m.maker.as_str()).collect())).collect());
    makers.get(p.id.as_str()).is_some_and(|s| s.len() == 1 && s.contains(m.maker.as_str())) || p.name.eq_ignore_ascii_case(&m.maker)
}

/// A provider built in as one of the user's own is: at its address, in its own format, with the models it was given.
fn shelf_of(s: &Saved, p: &'static Provider) -> Own {
    Own { id: p.id.clone(), name: p.name.clone(), protocol: p.id.clone(), base: p.base.clone(), models: s.media.has.get(&p.id).cloned().unwrap_or_default() }
}

/// Any provider (built in or the user's own) as one of the user's own is, for what is the same of both: its address, its
/// format, the media models it has.
pub fn shelf(s: &Saved, provider: &str) -> Option<Own> {
    match s.media.own.iter().find(|o| o.id == provider) {
        Some(o) => Some(o.clone()),
        None => catalog::provider(provider).filter(|p| p.builtin).map(|p| shelf_of(s, p)),
    }
}

/// How a provider runs a model it has: in the protocol its list told where that knows the model, else in the
/// provider's own format (`own`: one of the user's, which at a maker's own address has every model of the maker's too).
fn has_via(o: &Own, m: &'static Model, own: bool) -> Option<Via> {
    let whole = OwnModel { key: m.key.clone(), ..OwnModel::default() };
    let home = || at_home(o).filter(|p| own && p.route(m, false).is_some()).map(|_| &whole);
    let has = o.models.iter().find(|x| x.key == m.key).or_else(home)?;
    let (base, p, r) = ways(o, m, has).min_by_key(|(_, p, r)| (p.id != has.protocol, r.model == "*"))?;
    let id = if has.id.trim().is_empty() { &r.id } else { has.id.trim() };
    Some(Via { provider: o.id.clone(), name: o.name.clone(), proto: p, route: r, model: if id.is_empty() { m.key.clone() } else { id.to_owned() }, base, tasks: if has.id.trim().is_empty() { has.tasks.clone() } else { Vec::new() }, own })
}

/// How one of the user's own runs a model it has.
pub(crate) fn own_via(o: &Own, m: &'static Model) -> Option<Via> {
    has_via(o, m, true)
}

/// The ways a provider of the user's can run a model it has: where, in whose protocol, by which route. In the protocol
/// its list told for the model (where that starts at this address), and in the provider's own format.
fn ways(o: &Own, m: &'static Model, has: &OwnModel) -> impl Iterator<Item = (String, &'static Provider, &'static catalog::Route)> {
    let said = catalog::provider(&has.protocol).filter(|p| p.id != o.format());
    let said = said.and_then(|p| Some((if has.base.is_empty() { reach::base_at(p, &o.base) } else { has.base.clone() }, p, route_of(p, m)?)));
    let own = catalog::provider(o.format()).and_then(|p| Some((door_base(p, &o.base), p, route_of(p, m)?)));
    said.into_iter().chain(own)
}

/// The format of a provider of the user's whose address is its maker's own service (none for a relay).
pub fn at_home(o: &Own) -> Option<&'static Provider> {
    catalog::provider(o.format()).filter(|p| reach::official(&o.base).is_some_and(|(at, _)| at.id == p.id))
}

/// A protocol's route for a model: its own, or the one for any model where that can do what the model is for.
fn route_of(p: &'static Provider, m: &'static Model) -> Option<&'static catalog::Route> {
    let r = p.route(m, true)?;
    let has = |k: &String| m.widgets.iter().any(|w| w.key == *k) || m.inputs.iter().any(|i| i.key == *k);
    let gone = without(r, m);
    let needed = m.inputs.iter().filter(|i| i.required).map(|i| i.key.as_str()).chain(m.widgets.iter().filter(|w| w.required).map(|w| w.key.as_str()));
    (r.model != "*" || ((r.having.is_empty() || r.having.iter().any(has)) && needed.into_iter().all(|k| !gone.contains(k)))).then_some(r)
}

/// An address typed for a protocol: one with no path gets the protocol's own (`/v1`).
fn door_base(p: &Provider, typed: &str) -> String {
    let typed = typed.trim().trim_end_matches('/');
    let path = |s: &str| s.split_once("://").and_then(|(_, r)| r.split_once('/')).map(|(_, p)| p.to_owned()).unwrap_or_default();
    let own = path(&p.base);
    if path(typed).is_empty() && !own.is_empty() { format!("{typed}/{own}") } else { typed.to_owned() }
}

/// Whether anything can run a model: a service of the catalogue, or a provider of one's own that has it, by one of the
/// protocols.
pub fn runnable(all: &'static catalog::Catalog, m: &'static Model) -> bool {
    let own = || all.providers.iter().find(|p| p.id == Own::default().format()).is_some_and(|p| route_of(p, m).is_some());
    all.providers.iter().any(|p| p.route(m, false).is_some()) || own()
}

/// Whether a provider (as [`shelf`] has it) can run a model in its format.
pub fn own_can(o: &Own, m: &'static Model) -> bool {
    catalog::provider(o.format()).is_some_and(|p| route_of(p, m).is_some())
}

pub fn provider_name(s: &Saved, id: &str) -> Option<String> {
    s.media.own.iter().find(|o| o.id == id).map(|o| o.name.clone()).or_else(|| catalog::provider(id).map(|p| p.name.clone()))
}

/// The keys of a provider that are filled in, in order.
pub fn keys_of<'a>(s: &'a Saved, provider: &'a str) -> impl Iterator<Item = &'a Key> + 'a {
    s.media.keys.iter().filter(move |k| k.provider == provider && k.has_key)
}

/// One of the user's own on this network, or whose way of taking a key is the user's to say: it is asked with no key.
fn keyless(v: &Via) -> bool {
    v.own && (crate::api::is_local(&v.base) || matches!(v.proto.auth, Auth::Lines { .. }))
}

/// What a node can ask a model with: every key filled in of a provider that has it, its maker's first; a provider of
/// the user's on this network that has no key, by its own id.
pub fn choices(s: &Saved, m: &'static Model) -> Vec<String> {
    let mut out = Vec::new();
    for v in vias(s, m) {
        let before = out.len();
        out.extend(keys_of(s, &v.provider).map(|k| k.id.clone()));
        if out.len() == before && keyless(&v) {
            out.push(v.provider);
        }
    }
    out
}

/// What a node starts with: the first of its choices (None while there is none).
pub fn first_choice(s: &Saved, m: &'static Model) -> Option<String> {
    choices(s, m).into_iter().next()
}

/// The provider a node names (none named: the model's first), and how it is asked.
pub fn via(s: &Saved, m: &'static Model, provider: &str) -> Result<Via, String> {
    let all = vias(s, m);
    if provider.is_empty() {
        return all.into_iter().next().ok_or_else(|| format!("没有提供商有 {}", m.title));
    }
    match all.into_iter().find(|v| v.provider == provider) {
        Some(v) => Ok(v),
        None => Err(match provider_name(s, provider) {
            Some(n) if !Side::Media.on(s, provider) => format!("「{}」没启用", crate::i18n::tr(&n)),
            Some(n) => format!("「{n}」没有 {}", m.title),
            None => "这台电脑上没有这个提供商".into(),
        }),
    }
}

/// Who a node's choice asks and with which key: a key (its provider is the one asked), or a provider of the user's on
/// this network that takes none. Never another key in place of the one chosen.
pub fn chosen<'a>(s: &'a Saved, m: &'static Model, choice: &str) -> Result<(Via, Option<&'a Key>), String> {
    if choice.is_empty() {
        return Err(why_none(s, m));
    }
    if let Some(k) = s.media.keys.iter().find(|k| k.id == choice) {
        let v = via(s, m, &k.provider)?;
        return if k.has_key { Ok((v, Some(k))) } else { Err(format!("{} 的密钥「{}」没填", v.name, k.name)) };
    }
    match s.media.own.iter().find(|o| o.id == choice) {
        Some(_) => via(s, m, choice).and_then(|v| if keyless(&v) { Ok((v, None)) } else { Err(format!("{} 没有密钥", v.name)) }),
        None => Err("选的密钥不在了".into()),
    }
}

/// Why nothing can ask a model: no provider has it, or none of those that have it has a key.
pub fn why_none(s: &Saved, m: &'static Model) -> String {
    let all = vias(s, m);
    if run::custom::is(m) {
        return "还没有密钥：在设置的 API 里加".into();
    }
    if all.is_empty() {
        return format!("还没有提供商有 {}：在设置的 API 里拉取或挑选", m.title);
    }
    let names: Vec<String> = all.iter().map(|v| crate::i18n::tr(&v.name).to_string()).collect();
    format!("{} 没有密钥", crate::i18n::list_in(crate::i18n::lang(), &names))
}

/// Reads a key's parts from the credential store (a thread's work).
pub fn secret(id: &str, proto: &Provider, own: bool) -> Result<BTreeMap<String, String>, String> {
    if matches!(proto.auth, Auth::Chatgpt {}) && !own {
        return Ok(BTreeMap::new());
    }
    let stored = keys::get(&store_id(id))?.ok_or("密钥不在钥匙串里了")?;
    Ok(parts_of(&stored, proto.cred.first().map_or("key", |c| c.key.as_str())))
}

/// A key as it is stored: its parts by name (a key of one part: that part, by the name of the first).
pub(crate) fn parts_of(stored: &str, first: &str) -> BTreeMap<String, String> {
    match serde_json::from_str::<BTreeMap<String, String>>(stored) {
        Ok(all) => all,
        Err(_) => BTreeMap::from([(first.to_owned(), stored.to_owned())]),
    }
}

/// What a key of a provider consists of: a built-in one's parts; for one of the user's, those of the format its address
/// speaks.
pub fn cred_of(s: &Saved, provider: &str) -> Vec<&'static catalog::Cred> {
    let format = s.media.own.iter().find(|o| o.id == provider).map_or(provider, |o| o.format());
    catalog::provider(format).map(|p| p.cred.iter().collect()).unwrap_or_default()
}

pub(crate) fn store_id(key: &str) -> String {
    format!("media/{key}")
}

// ---------------------------------------------------------------- a provider's own options

/// Under what a provider's options are kept: its id; for one of the user's, with the protocol whose options they are.
pub fn options_id(provider: &str, proto: &Provider) -> String {
    if provider == proto.id { provider.to_owned() } else { format!("{provider}/{}", proto.id) }
}

/// An option as it stands (`at`: what `options_id` says).
pub fn option(s: &Saved, at: &str, o: &catalog::Opt) -> serde_json::Value {
    let set = s.media.options.get(at).and_then(|m| m.get(&o.key));
    // (a choice that is no longer one is as if it was never made)
    set.filter(|v| o.kind != catalog::Wk::Choice || o.of.contains(v)).cloned().unwrap_or_else(|| o.def.clone())
}

/// All of them, as the templates read them.
pub fn options(s: &Saved, v: &Via) -> serde_json::Map<String, serde_json::Value> {
    let at = options_id(&v.provider, v.proto);
    v.proto.options.iter().map(|o| (o.key.clone(), option(s, &at, o))).collect()
}

/// Those that change what a request makes: what was made with others is not its result.
pub fn marks(v: &Via, all: &serde_json::Map<String, serde_json::Value>) -> BTreeMap<String, serde_json::Value> {
    let asked = |key: &str| {
        let name = format!("opt.{key}");
        let has = |s: String| s.contains(&name);
        has(format!("{:?}", v.route)) || has(serde_json::json!(v.proto.headers).to_string()) || v.route.asks().iter().filter_map(|a| v.proto.flows.get(a.flow)).any(|f| has(format!("{f:?}")))
    };
    v.proto.options.iter().filter(|o| o.changes && asked(&o.key)).filter_map(|o| Some((o.key.clone(), all.get(&o.key)?.clone()))).collect()
}

// ---------------------------------------------------------------- what a provider does only with something else

/// What is wrong with an item for a provider, by the rules of its route.
pub fn broken(v: &Via, m: &'static Model, item: &Item) -> Option<String> {
    if v.route.rules.is_empty() {
        return None;
    }
    let mut n = Names::default();
    for (k, x) in &item.values {
        n.plain.insert(k.clone(), choice_text(x));
        n.set(k, x.clone());
    }
    for (k, f) in &item.files {
        n.set(k, serde_json::json!(vec![true; f.len()]));
    }
    let widget = |k: &str| m.widgets.iter().find(|w| w.key == k);
    // (`image>1`: two of them at least)
    let label = |k: &str| {
        let k = template::cond_name(k);
        crate::i18n::tr(m.inputs.iter().find(|i| i.key == k).map(|i| i.label().0).or_else(|| widget(k).map(|w| w.label().0)).unwrap_or_default())
    };
    for r in v.route.rules.iter().filter(|r| n.all_hold(&r.when)) {
        if !r.needs.is_empty() && !r.needs.iter().any(|k| n.holds(k)) {
            let all: Vec<String> = r.needs.iter().map(|k| label(k).to_string() + &k.split_once('>').and_then(|(_, n)| n.parse::<u32>().ok()).map(|n| format!(" ×{}", n + 1)).unwrap_or_default()).collect();
            let all = all.join(&crate::i18n::tr("」或「"));
            return Some(if r.needs.iter().any(|k| widget(template::cond_name(k)).is_none()) { format!("{} 上要接「{all}」", v.name) } else { format!("{} 上要填「{all}」", v.name) });
        }
        for (k, of) in r.of.iter().filter(|(k, _)| !v.route.lacks.contains(k)) {
            let now = item.values.get(k).cloned().unwrap_or_default();
            if !among(of, &now) {
                let all: Vec<String> = of.iter().map(|x| crate::i18n::tr(&choice_text(x)).to_string()).collect();
                return Some(format!("这样用，{} 的「{}」只能是 {}", v.name, label(k), all.join(" / ")));
            }
        }
        for (k, (a, b)) in &r.range {
            if item.values.get(k).and_then(serde_json::Value::as_f64).is_some_and(|x| !(*a..=*b).contains(&x)) {
                return Some(format!("这样用，{} 的「{}」只能是 {a}–{b}", v.name, label(k)));
            }
        }
    }
    None
}

// ---------------------------------------------------------------- what a provider does not do

/// The inputs (by their names on the node: `image`, `image_2`) and widgets a provider has nothing for.
pub fn lacks(v: &Via, m: &'static Model) -> Arc<HashSet<&'static str>> {
    without(v.route, m)
}

fn without(r: &'static catalog::Route, m: &'static Model) -> Arc<HashSet<&'static str>> {
    type Known = HashMap<(usize, usize), Arc<HashSet<&'static str>>>;
    static KNOWN: OnceLock<Mutex<Known>> = OnceLock::new();
    let at = (std::ptr::from_ref(r) as usize, std::ptr::from_ref(m) as usize);
    let mut known = KNOWN.get_or_init(Mutex::default).lock().unwrap_or_else(|p| p.into_inner());
    known
        .entry(at)
        .or_insert_with(|| {
            let mut used = BTreeSet::new();
            if r.model == "*" {
                for a in r.asks() {
                    template::roots(a.body, &mut used);
                    template::roots(&serde_json::json!([a.path]), &mut used);
                    used.extend(a.when.iter().map(|c| template::cond_name(c).to_owned()));
                }
            }
            let gone = |k: &str| r.lacks.iter().any(|l| l == k) || (r.model == "*" && !used.contains(k));
            let mut out: HashSet<&'static str> = m.widgets.iter().map(|w| w.key.as_str()).filter(|k| gone(k)).collect();
            for i in &m.inputs {
                let most = if gone(&i.key) { 0 } else { r.max.get(&i.key).copied().unwrap_or(i.max) };
                out.extend(slots(i).into_iter().skip(most));
            }
            Arc::new(out)
        })
        .clone()
}

/// A widget's value as a provider takes it. One left at the model's own default where the provider has no such choice
/// (or a narrower range) is the nearest it has; one that was set stays what it is, and is an error where it does not go.
pub fn fits(r: &catalog::Route, w: &catalog::Widget, v: Option<serde_json::Value>) -> Option<serde_json::Value> {
    let at_default = v.as_ref().is_none_or(|v| *v == w.def || v.as_f64().is_some_and(|a| w.def.as_f64() == Some(a)));
    if !at_default {
        return v;
    }
    if let Some(of) = r.of.get(&w.key) {
        let now = v.clone().unwrap_or_default();
        return if of.is_empty() || among(of, &now) { v } else { of.first().filter(|x| !x.is_null()).cloned() };
    }
    if let (Some((a, b)), Some(n)) = (r.range.get(&w.key), v.as_ref().and_then(serde_json::Value::as_f64)) {
        let near = n.clamp(*a, *b);
        return if near == n {
            v
        } else if near.fract() == 0.0 {
            Some(serde_json::json!(near as i64))
        } else {
            Some(serde_json::json!(near))
        };
    }
    v
}

/// Whether a value is one of a list (a number however it is written: 5 and 5.0).
pub fn among(of: &[serde_json::Value], v: &serde_json::Value) -> bool {
    of.iter().any(|x| x == v || x.as_f64().is_some_and(|a| v.as_f64() == Some(a)))
}

/// What an input is called on the node: `image`, or `image_1` … `image_n`.
pub fn slots(i: &'static catalog::Input) -> Vec<&'static str> {
    static NAMES: OnceLock<Mutex<HashMap<(usize, usize), &'static str>>> = OnceLock::new();
    if i.max <= 1 {
        return vec![&i.key];
    }
    let mut names = NAMES.get_or_init(Mutex::default).lock().unwrap_or_else(|p| p.into_inner());
    (1..=i.max).map(|k| *names.entry((std::ptr::from_ref(i) as usize, k)).or_insert_with(|| format!("{}_{k}", i.key).leak())).collect()
}

// ---------------------------------------------------------------- in the settings

/// The media page as it is used: nothing of it is saved.
#[derive(Default)]
pub struct Desk {
    /// The provider picked on each page (a catalogue's id or one of the user's own).
    picked: [String; 2],
    /// Keys read back to be looked at.
    pub shown: HashMap<String, BTreeMap<String, String>>,
    /// What is wrong with a key (by its id) or a provider (by its).
    pub errors: HashMap<String, String>,
    /// Accounts being signed in to.
    pub signing: HashSet<String>,
    /// Providers whose media models are being asked for.
    pub listing: HashSet<String>,
    /// The media models a provider answered it has, of ours: to keep some of.
    pub found: HashMap<String, Vec<OwnModel>>,
    /// Media models a provider lists that are none of ours by their names.
    pub unknown: HashMap<String, Vec<reach::Listed>>,
    /// The one of them a model is being picked for.
    pub naming: Option<reach::Listed>,
    /// What a provider calls a media model being set in its dialog.
    pub model: Option<ModelEdit>,
    /// The key being set in its dialog, kept as typed until it is saved.
    pub editing: Option<KeyEdit>,
    /// One of the user's own being made or set in its dialog.
    pub draft: Option<OwnDraft>,
}

impl Desk {
    /// The provider picked on a page ("": none yet).
    pub fn picked(&self, side: Side) -> &str {
        &self.picked[side as usize]
    }

    pub fn pick(&mut self, side: Side, provider: &str) {
        self.picked[side as usize] = provider.to_owned();
    }
}

/// The name a provider has for a media model it has, being set ("": the one the catalogue asks it by).
#[derive(Clone, Debug, Default)]
pub struct ModelEdit {
    pub provider: String,
    /// The model's key in the catalogue.
    pub key: String,
    pub id: String,
}

/// A key being set: its name, its region and its parts as they are typed. Saved, it is kept; a new one with nothing
/// secret typed in it is not.
#[derive(Clone, Debug, Default)]
pub struct KeyEdit {
    pub id: String,
    pub provider: String,
    /// Not kept yet.
    pub new: bool,
    pub name: String,
    pub region: String,
    /// Its parts in plain sight, those of every format its provider spoke (each stays under its name).
    pub plain: BTreeMap<String, String>,
    /// The secret parts typed; one not typed stays as it is.
    pub typed: BTreeMap<String, String>,
}

/// One of the user's own being made (`id` none) or set, in its dialog: its name, its address, the format it speaks.
/// Kept as typed until it is saved.
#[derive(Default)]
pub struct OwnDraft {
    pub id: Option<String>,
    pub name: String,
    pub base: String,
    pub protocol: String,
    /// Its address is being asked what it is.
    pub asking: bool,
    pub error: Option<String>,
    /// The leader built in whose address it is.
    pub builtin: Option<&'static Provider>,
    /// What its address listed when it was asked, at which address: what of it is ours is its once it is saved.
    pub found: Option<(String, reach::Answer)>,
    /// Its delete is being asked about.
    pub deleting: bool,
}

fn new_id() -> String {
    format!("{:016x}", fastrand::u64(..))
}

impl App {
    pub fn own_media(&self, id: &str) -> Option<&Own> {
        self.saved.media.own.iter().find(|o| o.id == id)
    }

    pub fn change_own(&mut self, id: &str, f: impl FnOnce(&mut Own)) {
        if let Some(o) = self.saved.media.own.iter_mut().find(|o| o.id == id) {
            f(o);
            self.media_changed();
        }
    }

    /// Changes the media models a provider has (built in or the user's own), and saves them.
    pub fn change_models(&mut self, id: &str, f: impl FnOnce(&mut Vec<OwnModel>)) {
        if let Some(o) = self.saved.media.own.iter_mut().find(|o| o.id == id) {
            f(&mut o.models);
        } else if catalog::provider(id).is_some_and(|p| p.builtin) {
            let all = &mut self.saved.media.has;
            f(all.entry(id.to_owned()).or_default());
            if all.get(id).is_some_and(Vec::is_empty) {
                all.remove(id);
            }
        } else {
            return;
        }
        self.media_changed();
    }

    pub fn change_media_key(&mut self, id: &str, f: impl FnOnce(&mut Key)) {
        if let Some(k) = self.saved.media.keys.iter_mut().find(|k| k.id == id) {
            f(k);
            self.media_changed();
        }
    }

    /// Sets an option of a provider's (back to the catalogue's: nothing is kept of it).
    pub fn set_media_option(&mut self, at: &str, o: &catalog::Opt, v: serde_json::Value) {
        let all = &mut self.saved.media.options;
        let of = all.entry(at.to_owned()).or_default();
        if v == o.def {
            drop(of.remove(&o.key))
        } else {
            drop(of.insert(o.key.clone(), v))
        }
        if of.is_empty() {
            all.remove(at);
        }
        self.media_changed();
    }

    /// Keys or providers changed: saved, and the nodes look again at who runs them.
    fn media_changed(&mut self) {
        self.save();
        crate::graph::refresh_families(self);
        repaint();
    }
}

/// A new key of a provider (empty yet, with a number for a name). Answers its id.
pub fn add_key(app: &mut App, provider: &str) -> String {
    let id = new_id();
    let taken: Vec<&str> = app.saved.media.keys.iter().filter(|k| k.provider == provider).map(|k| k.name.as_str()).collect();
    let name = (1..).map(|n| n.to_string()).find(|n| !taken.contains(&n.as_str())).unwrap_or_default();
    app.saved.media.keys.push(Key { id: id.clone(), provider: provider.to_owned(), name, ..Key::default() });
    app.media_changed();
    id
}

pub fn remove_key(app: &mut App, id: &str) {
    let Some(at) = app.saved.media.keys.iter().position(|k| k.id == id) else { return };
    let gone = app.saved.media.keys.remove(at);
    app.media_desk.shown.remove(id);
    app.media_desk.errors.remove(id);
    app.media_changed();
    forget(app, gone);
}

/// Takes a key out of the credential store.
fn forget(app: &App, k: Key) {
    if app.demo {
        return;
    }
    app.spawn(move |_| {
        if k.provider == "chatgpt" {
            chatgpt::cancel(&k.id);
            chatgpt::sign_out(&k.id);
        } else if k.has_key {
            let _ = keys::set(&store_id(&k.id), "");
        }
    });
}

/// Parts of a key set (`None`: taken out): the others stay as they are stored, those of another format its provider
/// spoke too. It counts as filled in once every part it needs is.
pub fn set_key_parts(app: &mut App, id: &str, changes: Vec<(String, Option<String>)>) {
    let Some(k) = app.saved.media.keys.iter().find(|k| k.id == id).cloned() else { return };
    let cred = cred_of(&app.saved, &k.provider);
    app.media_desk.errors.remove(id);
    app.media_desk.shown.remove(id);
    let said: Vec<String> = changes.iter().filter_map(|(_, v)| v.clone()).collect();
    app.spawn(move |task| {
        let r = (|| -> Result<bool, String> {
            let first = cred.first().map_or("key", |c| c.key.as_str());
            let mut all = keys::get(&store_id(&k.id))?.map(|s| parts_of(&s, first)).unwrap_or_default();
            for (part, v) in changes {
                match v {
                    Some(v) => all.insert(part, v),
                    None => all.remove(&part),
                };
            }
            all.retain(|k, v| !cred.iter().any(|c| c.key == *k && c.plain) && !v.is_empty());
            keys::set(&store_id(&k.id), &stored_form(&all, first))?;
            Ok(complete(&cred, &all))
        })();
        task.post(move |app| {
            match r {
                Ok(full) => app.change_media_key(&k.id, |k| k.has_key = full),
                Err(e) => {
                    let e = said.iter().fold(e, |e, v| e.replace(v.as_str(), "***"));
                    app.change_media_key(&k.id, |now| now.has_key = k.has_key);
                    app.media_desk.errors.insert(k.id, e);
                }
            }
            repaint();
        });
    });
}

/// Whether a key's parts make a key of a format: every part it needs, and something secret at all where it has secret
/// parts.
fn complete(cred: &[&catalog::Cred], parts: &BTreeMap<String, String>) -> bool {
    let secret: Vec<&&catalog::Cred> = cred.iter().filter(|c| !c.plain).collect();
    secret.iter().all(|c| c.optional || parts.contains_key(&c.key)) && (secret.is_empty() || secret.iter().any(|c| parts.contains_key(&c.key)))
}

/// A key's parts as they are stored: a key of only its format's first part is that part, any other the parts by name.
fn stored_form(parts: &BTreeMap<String, String>, first: &str) -> String {
    match (parts.len(), parts.get(first)) {
        (0, _) => String::new(),
        (1, Some(v)) => v.clone(),
        _ => serde_json::json!(parts).to_string(),
    }
}

/// The name of the first part of a key of these parts.
fn first_part(cred: &[&catalog::Cred]) -> String {
    cred.first().map_or_else(|| "key".to_owned(), |c| c.key.clone())
}

/// The name a new key of a provider gets: the first number none of its others has.
pub fn next_key_name(s: &Saved, provider: &str, but: &str) -> String {
    let taken: Vec<&str> = s.media.keys.iter().filter(|k| k.provider == provider && k.id != but).map(|k| k.name.as_str()).collect();
    (1..).map(|n| n.to_string()).find(|n| !taken.contains(&n.as_str())).unwrap_or_default()
}

/// Sets a key, in its dialog.
pub fn edit_key(app: &mut App, id: &str) {
    let Some(k) = app.saved.media.keys.iter().find(|k| k.id == id) else { return };
    app.media_desk.editing = Some(KeyEdit { id: k.id.clone(), provider: k.provider.clone(), name: k.name.clone(), region: k.region.clone(), plain: k.plain.clone(), ..KeyEdit::default() });
    app.dialog = Some(Dialog::MediaKey);
    repaint();
}

/// A new key of a provider, in its dialog: kept once it is saved with something secret typed in it.
pub fn new_key(app: &mut App, provider: &str) -> String {
    let id = new_id();
    app.media_desk.editing = Some(KeyEdit { id: id.clone(), provider: provider.to_owned(), new: true, ..KeyEdit::default() });
    app.dialog = Some(Dialog::MediaKey);
    repaint();
    id
}

/// Closes the key's dialog: what was typed in it goes.
pub fn close_key(app: &mut App) {
    if let Some(e) = app.media_desk.editing.take() {
        app.media_desk.shown.remove(&e.id);
    }
    if app.dialog == Some(Dialog::MediaKey) {
        app.dialog = None;
    }
    repaint();
}

/// Saves the key being set, as it was typed (its dialog closes); a new one with nothing secret typed in it is not kept.
/// A provider's first key filled in turns it on.
pub fn save_key(app: &mut App) {
    let Some(e) = app.media_desk.editing.clone() else { return };
    close_key(app);
    let typed: Vec<(String, Option<String>)> = e.typed.iter().map(|(p, v)| (p, v.trim())).filter(|(_, v)| !v.is_empty()).map(|(p, v)| (p.clone(), Some(v.to_owned()))).collect();
    let cred = cred_of(&app.saved, &e.provider);
    let fresh = !app.saved.media.keys.iter().any(|k| k.id == e.id);
    if fresh {
        if typed.is_empty() {
            return;
        }
        app.saved.media.keys.push(Key { id: e.id.clone(), provider: e.provider.clone(), ..Key::default() });
    }
    let name = match e.name.trim() {
        "" => next_key_name(&app.saved, &e.provider, &e.id),
        n => n.to_owned(),
    };
    // (the parts in plain sight of another format it spoke stay under their names)
    let plain = e.plain.iter().map(|(p, v)| (p.clone(), v.trim().to_owned())).filter(|(_, v)| !v.is_empty()).collect();
    app.change_media_key(&e.id, |k| {
        k.name = name;
        k.region = e.region;
        k.plain = plain;
    });
    if !typed.is_empty() {
        let full = fresh && complete(&cred, &typed.iter().map(|(p, v)| (p.clone(), v.clone().unwrap_or_default())).collect());
        let first = !keys_of(&app.saved, &e.provider).any(|k| k.id != e.id);
        set_key_parts(app, &e.id, typed);
        // (a new one is as filled in as what was typed, until the store says otherwise)
        if full {
            app.change_media_key(&e.id, |k| k.has_key = true);
            if first {
                first_key(&mut app.saved, &e.provider);
                app.media_changed();
            }
        }
    }
}

/// Turns a provider on or off on a page.
pub fn turn(app: &mut App, side: Side, provider: &str, on: bool) {
    app.saved.media.set_on(side, provider, on);
    app.media_changed();
}

/// Reads a key back to show it (or puts it away again).
pub fn show_key(app: &mut App, id: &str) {
    if app.media_desk.shown.remove(id).is_some() {
        repaint();
        return;
    }
    let Some(k) = app.saved.media.keys.iter().find(|k| k.id == id).cloned() else { return };
    let first = first_part(&cred_of(&app.saved, &k.provider));
    app.spawn(move |task| {
        let r = keys::get(&store_id(&k.id)).and_then(|s| s.ok_or_else(|| "密钥不在钥匙串里了".to_owned())).map(|s| parts_of(&s, &first));
        task.post(move |app| {
            match r {
                Ok(v) => drop(app.media_desk.shown.insert(k.id, v)),
                Err(e) => drop(app.media_desk.errors.insert(k.id, e)),
            }
            repaint();
        });
    });
}

/// Signs in to an account: a key of its own, named after it.
pub fn sign_in(app: &mut App, id: &str) {
    if app.demo || !app.media_desk.signing.insert(id.to_owned()) {
        return;
    }
    app.media_desk.errors.remove(id);
    repaint();
    let id = id.to_owned();
    app.spawn(move |task| {
        let r = chatgpt::sign_in(&id);
        task.post(move |app| {
            app.media_desk.signing.remove(&id);
            match r {
                Ok(email) => {
                    let provider = app.saved.media.keys.iter().find(|k| k.id == id).map(|k| k.provider.clone()).unwrap_or_default();
                    if !keys_of(&app.saved, &provider).any(|k| k.id != id) {
                        first_key(&mut app.saved, &provider);
                    }
                    app.change_media_key(&id, |k| {
                        k.name = email;
                        k.has_key = true;
                    })
                }
                Err(e) => drop(app.media_desk.errors.insert(id, e)),
            }
            repaint();
        });
    });
}

/// A new provider of the user's own, in its dialog: its name, its address, its format.
pub fn new_own(app: &mut App) {
    app.media_desk.draft = Some(OwnDraft { protocol: COMMON.to_owned(), ..OwnDraft::default() });
    app.dialog = Some(Dialog::MediaOwn);
    repaint();
}

/// One of the user's own set in its dialog.
pub fn set_own(app: &mut App, id: &str) {
    let Some(o) = app.own_media(id) else { return };
    app.media_desk.draft = Some(OwnDraft { id: Some(o.id.clone()), name: o.name.clone(), base: o.base.clone(), protocol: o.format().to_owned(), ..OwnDraft::default() });
    app.dialog = Some(Dialog::MediaOwn);
    repaint();
}

/// Closes its dialog: what was typed in it goes.
pub fn close_own(app: &mut App) {
    app.media_desk.draft = None;
    if app.dialog == Some(Dialog::MediaOwn) {
        app.dialog = None;
    }
    repaint();
}

/// What a dialog of the settings' had typed in it goes (the window closes, or another page is shown).
pub fn drop_drafts(app: &mut App) {
    close_key(app);
    close_own(app);
    close_model(app);
    app.api.editing = None;
}

/// Sets what a provider calls a media model, in its dialog.
pub fn edit_model(app: &mut App, provider: &str, key: &str) {
    let Some(id) = shelf(&app.saved, provider).and_then(|o| o.models.into_iter().find(|m| m.key == key)).map(|m| m.id) else { return };
    app.media_desk.model = Some(ModelEdit { provider: provider.to_owned(), key: key.to_owned(), id });
    app.dialog = Some(Dialog::MediaModel);
    repaint();
}

pub fn close_model(app: &mut App) {
    app.media_desk.model = None;
    if app.dialog == Some(Dialog::MediaModel) {
        app.dialog = None;
    }
    repaint();
}

pub fn save_model(app: &mut App) {
    let Some(e) = app.media_desk.model.take() else { return };
    close_model(app);
    app.change_models(&e.provider, |models| {
        if let Some(m) = models.iter_mut().find(|m| m.key == e.key) {
            m.id = e.id.trim().to_owned();
        }
    });
}

/// The format of one being set in its dialog: an address that was the old format's own becomes the new one's (left
/// empty, it is that).
pub fn draft_format(app: &mut App, protocol: &str) {
    let Some(d) = app.media_desk.draft.as_mut() else { return };
    let was = catalog::provider(&d.protocol).map(|p| p.base.clone()).unwrap_or_default();
    if !d.base.trim().is_empty() && d.base.trim() == was {
        d.base.clear();
    }
    d.protocol = protocol.to_owned();
    d.builtin = None;
    repaint();
}

/// The address it was given, made whole: empty, the address of its format.
fn draft_base(d: &OwnDraft) -> Result<String, String> {
    match d.base.trim() {
        "" => catalog::provider(&d.protocol).map(|p| p.base.clone()).filter(|b| !b.is_empty()).ok_or_else(|| "还没填地址".to_owned()),
        typed => crate::api::clean_base(typed),
    }
}

/// The name one being set gets where none was typed: its address's, its format's, else "API" (with a number where
/// another has it).
pub fn draft_name(s: &Saved, d: &OwnDraft) -> String {
    let base = draft_base(d).unwrap_or_default();
    let format = catalog::provider(&d.protocol).filter(|p| p.id != COMMON).map(|p| crate::i18n::tr(&p.name).to_string());
    let name = reach::name_of(&base).or(format).unwrap_or_else(|| "API".to_owned());
    let taken = |n: &str| s.media.own.iter().any(|o| o.name == n && Some(&o.id) != d.id.as_ref());
    std::iter::once(name.clone()).chain((2..).map(|k| format!("{name} {k}"))).find(|n| !taken(n)).unwrap_or(name)
}

/// The button beside the format in the dialog: what is at the address typed. A maker's own service is known by its
/// domain and gets the maker's format and name (a leader's built in is said to be); any other address is asked for its
/// list (with the key of the one being set, where it has one): it gets the format it answers in, and what it lists of
/// our models is its once it is saved. Nothing of this happens by itself.
pub fn identify(app: &mut App) {
    let Some(d) = app.media_desk.draft.as_mut() else { return };
    (d.error, d.builtin, d.found) = (None, None, None);
    repaint();
    if d.base.trim().is_empty() {
        toast_error("还没填地址");
        return;
    }
    let base = match crate::api::clean_base(&d.base) {
        Ok(b) => b,
        Err(e) => return toast_error(e),
    };
    let named = |d: &OwnDraft| d.name.trim().is_empty() || unnamed(&d.name);
    if let Some((p, at)) = reach::official(&base) {
        (d.protocol, d.base) = (p.id.clone(), at);
        if named(d) {
            d.name = p.name.clone();
        }
        d.builtin = p.builtin.then_some(p);
        return;
    }
    d.base = base.clone();
    if app.demo {
        return;
    }
    d.asking = true;
    let o = Own { id: d.id.clone().unwrap_or_default(), name: d.name.clone(), protocol: d.protocol.clone(), base: base.clone(), models: Vec::new() };
    let key = d.id.as_deref().and_then(|id| keys_of(&app.saved, id).next()).map(|k| k.id.clone());
    let first = d.id.as_deref().map_or_else(|| "key".to_owned(), |id| first_part(&cred_of(&app.saved, id)));
    app.spawn(move |task| {
        let key = key.map_or(Ok(None), |k| keys::get(&store_id(&k))).map(|s| s.and_then(|s| parts_of(&s, &first).remove(&first)).unwrap_or_default());
        let r = key.and_then(|k| reach::identify(&o, &k));
        task.post(move |app| {
            // (closed or pointed elsewhere meanwhile: the answer is not its)
            let Some(d) = app.media_desk.draft.as_mut().filter(|d| d.asking && d.base == base) else { return };
            d.asking = false;
            match r {
                Ok((format, a)) => {
                    d.protocol = format;
                    if named(d) {
                        d.name = reach::name_of(&base).unwrap_or_default();
                    }
                    d.found = Some((base, a));
                }
                Err(e) => d.error = Some(format!("认不出这个地址：{e}")),
            }
            repaint();
        });
    });
}

/// Keeps one being set as its dialog has it (and closes the dialog): a new one is turned on and shown. What its address
/// listed when it was asked there is put in.
pub fn save_own(app: &mut App) {
    let Some(d) = app.media_desk.draft.as_mut() else { return };
    let base = match draft_base(d) {
        Ok(b) => b,
        Err(e) => {
            return toast_error(e);
        }
    };
    let Some(d) = app.media_desk.draft.take() else { return };
    close_own(app);
    let name = match d.name.trim() {
        "" => draft_name(&app.saved, &d),
        n => n.to_owned(),
    };
    let id = match &d.id {
        Some(id) => {
            let Some(was) = app.own_media(id).cloned() else { return };
            app.change_own(id, |o| (o.name, o.base) = (name, base.clone()));
            if was.base != base {
                app.media_desk.unknown.remove(id);
                app.media_desk.found.remove(id);
                app.media_desk.errors.remove(id);
            }
            if was.format() != d.protocol {
                set_format(app, id, &d.protocol, None);
            }
            id.clone()
        }
        None => {
            let id = format!("own-{}", new_id());
            app.saved.media.own.push(Own { id: id.clone(), name, protocol: d.protocol.clone(), base: base.clone(), models: Vec::new() });
            app.saved.media.set_both(&id, true);
            app.media_changed();
            id
        }
    };
    if let Some((_, a)) = d.found.as_ref().filter(|(at, _)| *at == base) {
        listed(app, &id, a, false);
    }
    // (its format may be one of the other page's)
    show(app, &id);
}

pub fn remove_own(app: &mut App, id: &str) {
    app.saved.media.own.retain(|o| o.id != id);
    app.saved.media.options.retain(|at, _| at.split('/').next() != Some(id));
    app.saved.media.llm.remove(id);
    app.saved.media.set_both(id, false);
    app.saved.media.order.retain(|x| x != id);
    app.media_desk.unknown.remove(id);
    app.media_desk.found.remove(id);
    llm::forget(app, id);
    let (gone, left): (Vec<Key>, Vec<Key>) = std::mem::take(&mut app.saved.media.keys).into_iter().partition(|k| k.provider == id);
    app.saved.media.keys = left;
    for picked in app.media_desk.picked.iter_mut().filter(|p| *p == id) {
        picked.clear();
    }
    app.media_changed();
    for k in gone {
        forget(app, k);
    }
}

/// The format the address of a provider of the user's speaks. Its keys stay: each part under its name (a key stored as
/// its old format's first part is stored by that name), so a part the new format has by that name is there, and going
/// back finds the others; a key is filled in when it has every part the new format needs.
pub fn set_format(app: &mut App, id: &str, protocol: &str, base: Option<String>) {
    let before = cred_of(&app.saved, id);
    app.change_own(id, |o| {
        o.protocol = protocol.to_owned();
        if let Some(b) = base {
            o.base = b;
        }
    });
    let after = cred_of(&app.saved, id);
    if before.iter().map(|c| &c.key).eq(after.iter().map(|c| &c.key)) || app.demo {
        return;
    }
    let (was, now) = (first_part(&before), first_part(&after));
    let keys: Vec<String> = app.saved.media.keys.iter().filter(|k| k.provider == id).map(|k| k.id.clone()).collect();
    app.spawn(move |task| {
        let mut full = Vec::new();
        for k in keys {
            // (one the store cannot read stays as it was said to be)
            let Ok(stored) = keys::get(&store_id(&k)) else { continue };
            let parts = stored.as_deref().map(|s| parts_of(s, &was)).unwrap_or_default();
            if stored.as_deref().is_some_and(|s| serde_json::from_str::<BTreeMap<String, String>>(s).is_err()) && was != now {
                let _ = keys::set(&store_id(&k), &stored_form(&parts, &now));
            }
            full.push((k, complete(&after, &parts)));
        }
        task.post(move |app| {
            for (k, f) in full {
                app.change_media_key(&k, |k| k.has_key = f);
            }
        });
    });
}

/// Whether a provider of the user's has a name it was given when it was added (or none).
fn unnamed(name: &str) -> bool {
    name.trim().strip_prefix("API").is_some_and(|n| n.trim().is_empty() || n.trim().parse::<u32>().is_ok())
}

/// Where a provider of the user's is one of the catalogue's after all: that one gets its key, and is shown instead.
/// Answers whether it was.
fn is_known(app: &mut App, o: &Own) -> bool {
    let Some((p, region)) = reach::known(&o.base).filter(|_| o.models.is_empty()) else { return false };
    let mine = |k: &Key| k.provider == o.id;
    if p.cred.len() > 1 && app.saved.media.keys.iter().any(|k| mine(k) && k.has_key) {
        // (its key has parts: what was typed is not one)
        app.media_desk.errors.insert(o.id.clone(), format!("{} 已经内置，密钥填在那边", p.name));
        repaint();
        return true;
    }
    let mut taken: HashSet<String> = app.saved.media.keys.iter().filter(|k| k.provider == p.id).map(|k| k.name.clone()).collect();
    for k in app.saved.media.keys.iter_mut().filter(|k| mine(k)) {
        k.provider = p.id.clone();
        k.region = region.clone();
        if taken.contains(&k.name) {
            k.name = (1..).map(|n| n.to_string()).find(|n| !taken.contains(n)).unwrap_or_default();
        }
        taken.insert(k.name.clone());
    }
    for side in Side::ALL.into_iter().filter(|side| side.on(&app.saved, &o.id)).collect::<Vec<_>>() {
        app.saved.media.set_on(side, &p.id, true);
    }
    app.saved.media.own.retain(|x| x.id != o.id);
    app.saved.media.set_both(&o.id, false);
    if let Some(kept) = app.saved.media.llm.remove(&o.id) {
        let to = app.saved.media.llm.entry(p.id.clone()).or_default();
        to.extend(kept.into_iter().filter(|m| to.iter().all(|k| k.id != m.id)).collect::<Vec<_>>());
    }
    llm::forget(app, &o.id);
    show(app, &p.id);
    app.media_changed();
    true
}

/// Whether a provider's list can be asked for its media models: a leader's where it lists its models (a ChatGPT
/// account lists only Codex's), one of the user's own unless it is at a maker's own address (which has them all).
pub fn lists(s: &Saved, provider: &str) -> bool {
    match s.media.own.iter().find(|o| o.id == provider) {
        Some(o) => at_home(o).is_none(),
        None => catalog::provider(provider).is_some_and(|p| p.builtin && !matches!(p.auth, Auth::Chatgpt {}) && p.llm.as_ref().is_some_and(|l| l.list)),
    }
}

/// Whether a provider can be asked for anything: it has a key, or is one of the user's own (which may need none).
pub fn asks(s: &Saved, provider: &str) -> bool {
    keys_of(s, provider).next().is_some() || s.media.own.iter().any(|o| o.id == provider)
}

/// Asks a provider for its list. The media models of ours in it wait in `Desk::found` for some to be kept, those that
/// are none of ours in `Desk::unknown` to be said which they are; what is known of the ones kept is put right. Only when
/// the button is pressed.
pub fn list_models(app: &mut App, id: &str) {
    if app.own_media(id).is_some() {
        return list_own(app, id);
    }
    let Some(at) = llm::at(&app.saved, id).filter(|_| lists(&app.saved, id)) else { return };
    app.media_desk.errors.remove(id);
    if app.demo || !app.media_desk.listing.insert(id.to_owned()) {
        return;
    }
    repaint();
    let id = id.to_owned();
    app.spawn(move |task| {
        let r = llm::listed(&at).map(|all| all.into_iter().map(|m| reach::Listed::named(m.id, m.name)).collect::<Vec<_>>());
        task.post(move |app| {
            app.media_desk.listing.remove(&id);
            // (its key or region changed meanwhile: that answer is not its)
            if llm::at(&app.saved, &id).as_ref() == Some(&at) {
                match r {
                    Ok(list) => listed(app, &id, &reach::Answer { list, ..reach::Answer::default() }, true),
                    Err(e) => drop(app.media_desk.errors.insert(id, e)),
                }
            }
            repaint();
        });
    });
}

/// Looks at a provider of the user's: what it has of our models, and how each is asked for there.
fn list_own(app: &mut App, id: &str) {
    let Some(o) = app.own_media(id).cloned() else { return };
    app.media_desk.errors.remove(id);
    if is_known(app, &o) {
        return;
    }
    let key = keys_of(&app.saved, &o.id).next().map(|k| k.id.clone());
    let first = first_part(&cred_of(&app.saved, &o.id));
    if app.demo || !app.media_desk.listing.insert(o.id.clone()) {
        return;
    }
    repaint();
    app.spawn(move |task| {
        let key = key.map_or(Ok(None), |k| keys::get(&store_id(&k))).map(|s| s.and_then(|s| parts_of(&s, &first).remove(&first)).unwrap_or_default());
        let r = key.and_then(|k| reach::ask(&o, &k));
        task.post(move |app| {
            app.media_desk.listing.remove(&o.id);
            // (pointed elsewhere meanwhile: that answer is not its)
            if app.own_media(&o.id).is_some_and(|now| now.base == o.base) {
                match r {
                    Ok(a) => listed(app, &o.id, &a, true),
                    Err(e) => drop(app.media_desk.errors.insert(o.id.clone(), e)),
                }
            }
            repaint();
        });
    });
}

/// Puts what a provider lists where it belongs: what was set by hand stays. `media`: its media models were asked for, to
/// keep some of (having none is said); else they are its at once, as when the address of one of the user's own was told.
fn listed(app: &mut App, id: &str, a: &reach::Answer, media: bool) {
    let own = app.own_media(id).is_some();
    if let Some((typed, right)) = a.moved.as_ref().filter(|_| own) {
        app.change_own(id, |o| {
            if o.base == *typed {
                o.base = right.clone();
            }
        });
    }
    let Some(now) = shelf(&app.saved, id) else { return };
    let mut found = reach::recognise(&now, &a.list, &a.paths);
    if !own {
        // (a leader's own name for a model is what the catalogue asks it by, where its list has that one)
        for f in &mut found.models {
            let route = catalog::provider(id).and_then(|p| p.route(catalog::model(&f.key)?, false));
            if route.is_some_and(|r| r.id == f.id || a.list.iter().any(|l| l.id == r.id)) {
                f.id.clear();
            }
        }
    }
    if media && found.models.is_empty() && found.unknown.is_empty() {
        app.media_desk.errors.insert(id.to_owned(), "它的列表里没有图像、视频或声音模型".into());
    }
    let set: HashSet<&str> = now.models.iter().map(|m| m.id.as_str()).collect();
    let unknown: Vec<reach::Listed> = found.unknown.into_iter().filter(|l| !set.contains(l.id.as_str())).collect();
    app.media_desk.unknown.insert(id.to_owned(), unknown);
    if own {
        let taken = |n: &str| app.saved.media.own.iter().any(|o| o.name == n);
        // (one nobody named yet goes by its address)
        if let Some(n) = reach::name_of(&now.base).filter(|n| unnamed(&now.name) && !taken(n)) {
            app.change_own(id, |o| o.name = n);
        }
    }
    let all = found.models.clone();
    app.change_models(id, |models| {
        for f in found.models {
            match models.iter_mut().find(|m| m.key == f.key) {
                Some(m) if m.id.trim().is_empty() || m.id == f.id => *m = f,
                Some(_) => {}
                None if media => {}
                None => models.push(f),
            }
        }
    });
    app.media_desk.found.insert(id.to_owned(), all);
}

/// Keeps media models of a provider's list, or lets them go.
pub fn keep(app: &mut App, provider: &str, list: &[OwnModel], on: bool) {
    app.change_models(provider, |kept| {
        for m in list {
            match (on, kept.iter().position(|k| k.key == m.key)) {
                (true, None) => kept.push(m.clone()),
                (false, Some(i)) => drop(kept.remove(i)),
                _ => {}
            }
        }
    });
}

/// One of the models nobody here knew is this one of ours.
pub fn is_this(app: &mut App, id: &str, l: &reach::Listed, m: &'static Model) {
    let Some(o) = shelf(&app.saved, id) else { return };
    let it = reach::as_this(&o, l, m);
    if let Some(v) = app.media_desk.unknown.get_mut(id) {
        v.retain(|x| x.id != l.id);
    }
    app.change_models(id, |models| match models.iter_mut().find(|x| x.key == m.key) {
        Some(x) => *x = it,
        None => models.push(it),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(key: &str) -> &'static Model {
        catalog::model(key).unwrap()
    }

    #[test]
    fn who_runs_a_model_and_with_which_key() {
        let mut s = Saved::default();
        let m = model("gpt-image-2");
        let has = |keys: &[&str]| keys.iter().map(|k| OwnModel { key: (*k).into(), ..OwnModel::default() }).collect::<Vec<_>>();
        // (a provider built in has only what its list had or what was picked: none yet)
        assert!(vias(&s, m).is_empty());
        assert!(chosen(&s, m, "").unwrap_err().contains("还没有提供商有"));
        s.media.has.insert("chatgpt".into(), has(&["gpt-image-2"]));
        s.media.has.insert("openai".into(), has(&["gpt-image-2", "gpt-audio-1-5"]));
        assert_eq!(vias(&s, m).iter().map(|v| v.provider.as_str()).collect::<Vec<_>>(), ["openai", "chatgpt"], "the maker comes first");
        assert_eq!(via(&s, m, "openai").unwrap().model, "gpt-image-2");
        assert!(vias(&s, model("flux-2-pro")).is_empty(), "a maker not built in is a format");
        assert_eq!(first_choice(&s, m), None);
        assert!(chosen(&s, m, "").unwrap_err().contains("没有密钥"));
        // (every key of every provider that has it, the maker's first)
        let key = |id: &str, provider: &str| Key { id: id.into(), provider: provider.into(), name: id.into(), has_key: true, ..Key::default() };
        s.media.keys = vec![key("c", "chatgpt"), key("a", "openai"), key("b", "openai"), Key { has_key: false, ..key("d", "openai") }, key("e", "xai")];
        assert_eq!(choices(&s, m), ["a", "b", "c"]);
        assert_eq!(first_choice(&s, m).as_deref(), Some("a"));
        let (v, k) = chosen(&s, m, "c").unwrap();
        assert_eq!((v.provider.as_str(), k.unwrap().id.as_str()), ("chatgpt", "c"));
        // (a key that was removed is not quietly another one; one whose provider has not the model says so)
        assert!(chosen(&s, m, "gone").unwrap_err().contains("不在了"));
        assert!(chosen(&s, m, "d").unwrap_err().contains("没填"));
        assert!(chosen(&s, m, "e").unwrap_err().contains("没有"));
        assert!(via(&s, m, "own-elsewhere").is_err());
        // (one of the user's own on this computer is chosen by its own id, and takes no key)
        s.media.own = vec![Own { id: "own-1".into(), name: "Here".into(), protocol: COMMON.into(), base: "http://localhost:9/v1".into(), models: has(&["gpt-image-2"]) }];
        assert_eq!(choices(&s, m), ["a", "b", "c", "own-1"]);
        assert!(matches!(chosen(&s, m, "own-1"), Ok((v, None)) if v.own));
        s.media.own[0].base = "https://relay.example/v1".into();
        assert!(chosen(&s, m, "own-1").unwrap_err().contains("没有密钥"));
    }

    #[test]
    fn the_providers_are_in_the_order_they_were_put() {
        let mut app = App::new(std::env::temp_dir().join(format!("korat-order-{}", std::process::id())), std::sync::Arc::new(|| {}));
        let own = |id: &str| Own { id: id.into(), name: id.into(), ..Own::default() };
        app.saved.media.own = vec![own("own-1"), own("own-2")];
        let usual = order(&app.saved);
        assert_eq!(usual[..2], ["own-1", "own-2"]);
        assert!(usual.iter().any(|x| x == CLAUDE) && app.saved.media.order.is_empty());
        put(&mut app, "openai", "own-1", true);
        assert_eq!(order(&app.saved)[..3], ["own-1", "openai", "own-2"]);
        put(&mut app, "own-2", "own-1", false);
        assert_eq!(order(&app.saved)[..3], ["own-2", "own-1", "openai"]);
        // (one added since comes after the one it follows by itself; one that is gone leaves)
        app.saved.media.own.push(own("own-3"));
        assert_eq!(order(&app.saved)[..4], ["own-2", "own-3", "own-1", "openai"]);
        remove_own(&mut app, "own-1");
        assert_eq!(order(&app.saved)[..3], ["own-2", "own-3", "openai"]);
        let all = order(&app.saved);
        nudge(&mut app, "openai", false, &all);
        nudge(&mut app, "own-2", false, &all);
        assert_eq!(order(&app.saved)[..3], ["own-2", "openai", "own-3"], "the first goes no further");
        // (past those that are not on its page)
        nudge(&mut app, "own-3", false, &["own-2".into(), "own-3".into()]);
        assert_eq!(order(&app.saved)[..3], ["own-3", "own-2", "openai"]);
        assert_eq!(order(&app.saved).len(), usual.len());
    }

    #[test]
    fn a_leaders_list_gives_it_its_models() {
        crate::api::keys::keep_in_memory();
        let mut app = App::new(std::env::temp_dir().join(format!("korat-leader-list-{}", std::process::id())), std::sync::Arc::new(|| {}));
        app.saved.media.keys = vec![Key { id: "k".into(), provider: "openai".into(), has_key: true, ..Key::default() }];
        app.saved.media.set_both("openai", true);
        let list = serde_json::json!({"data": [{"id": "gpt-image-2-2026-04-21"}, {"id": "gpt-image-2"}, {"id": "gpt-audio-1.5-2026-01-01"}, {"id": "gpt-5.4"}, {"id": "sora-9"}, {"id": "gemini-3-pro-image"}]});
        listed(&mut app, "openai", &reach::Answer { list: reach::read(&list), ..reach::Answer::default() }, true);
        // (what it has waits to be kept)
        assert!(!app.saved.media.has.contains_key("openai"));
        let found = app.media_desk.found["openai"].clone();
        keep(&mut app, "openai", &found, true);
        let got: Vec<(&str, &str)> = app.saved.media.has["openai"].iter().map(|m| (m.key.as_str(), m.id.as_str())).collect();
        // (asked by the catalogue's name where the list has it, else by the one the list has)
        assert_eq!(got, [("gpt-image-2", ""), ("gpt-audio-1-5", "gpt-audio-1.5-2026-01-01")]);
        let unknown: Vec<&str> = app.media_desk.unknown["openai"].iter().map(|l| l.id.as_str()).collect();
        assert_eq!(unknown, ["sora-9", "gemini-3-pro-image"], "what it cannot run, or nobody knows, is only shown");
        assert_eq!(choices(&app.saved, model("gpt-image-2")), ["k"]);
        // (said to be one of ours)
        let l = app.media_desk.unknown["openai"][0].clone();
        is_this(&mut app, "openai", &l, model("gpt-image-2-5-flare"));
        assert_eq!(via(&app.saved, model("gpt-image-2-5-flare"), "openai").unwrap().model, "sora-9");
        // (taken off, it is not offered)
        app.change_models("openai", |m| m.retain(|x| x.key != "gpt-image-2"));
        assert!(choices(&app.saved, model("gpt-image-2")).is_empty());
        assert!(lists(&app.saved, "openai") && !lists(&app.saved, "chatgpt") && !lists(&app.saved, "vertex"));
    }

    #[test]
    fn a_key_being_set_is_kept_once_its_secret_is_typed() {
        crate::api::keys::keep_in_memory();
        let mut app = App::new(std::env::temp_dir().join(format!("korat-key-edit-{}", std::process::id())), std::sync::Arc::new(|| {}));
        let settle = |app: &mut App, id: &str| {
            for _ in 0..500 {
                app.tick();
                if keys::get(&store_id(id)).ok().flatten().is_some() {
                    app.tick();
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        // (saved with nothing typed: gone)
        new_key(&mut app, "dashscope");
        assert!(app.media_desk.editing.as_ref().is_some_and(|e| e.new && e.name.is_empty()) && app.dialog == Some(Dialog::MediaKey));
        save_key(&mut app);
        assert!(app.media_desk.editing.is_none() && app.dialog.is_none() && app.saved.media.keys.is_empty());
        // (typed: kept, its region and its part in plain sight in the settings, the secret in the store)
        let intl = catalog::provider("dashscope").unwrap().regions[1].base.clone();
        let id = new_key(&mut app, "dashscope");
        let e = app.media_desk.editing.as_mut().unwrap();
        (e.name, e.region) = (" ".into(), intl.clone());
        e.typed.insert("key".into(), " sk-1 ".into());
        e.plain.insert("workspace".into(), " ws1 ".into());
        save_key(&mut app);
        settle(&mut app, &id);
        let k = app.saved.media.keys[0].clone();
        assert_eq!((k.name.as_str(), k.region.as_str(), k.has_key), ("1", intl.as_str(), true));
        assert_eq!(k.plain, BTreeMap::from([("workspace".to_owned(), "ws1".to_owned())]));
        assert_eq!(keys::get(&store_id(&id)).unwrap().as_deref(), Some("sk-1"));
        assert_eq!(llm::at(&app.saved, "dashscope").unwrap().base, format!("{intl}/compatible-mode/v1"));
        // (set again with nothing typed: its secret stays)
        edit_key(&mut app, &id);
        app.media_desk.editing.as_mut().unwrap().name = "工作".into();
        save_key(&mut app);
        assert!(matches!(&app.saved.media.keys[..], [k] if k.name == "工作" && k.has_key && k.region == intl));
        assert_eq!(keys::get(&store_id(&id)).unwrap().as_deref(), Some("sk-1"));
        remove_key(&mut app, &id);
    }

    #[test]
    fn a_format_changed_keeps_each_part_of_a_key_under_its_name() {
        crate::api::keys::keep_in_memory();
        let mut app = App::new(std::env::temp_dir().join(format!("korat-format-keys-{}", std::process::id())), std::sync::Arc::new(|| {}));
        app.saved.media.own = vec![Own { id: "own-f".into(), name: "Relay".into(), protocol: COMMON.into(), base: "https://relay.example/v1".into(), models: Vec::new() }];
        let id = new_key(&mut app, "own-f");
        app.media_desk.editing.as_mut().unwrap().typed.insert("key".into(), "sk-1".into());
        app.media_desk.editing.as_mut().unwrap().plain.insert("workspace".into(), "ws1".into());
        save_key(&mut app);
        let wait = |app: &mut App, f: &dyn Fn(&App) -> bool| {
            for _ in 0..500 {
                app.tick();
                if f(app) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            panic!("never");
        };
        wait(&mut app, &|_| keys::get(&store_id(&id)).ok().flatten().as_deref() == Some("sk-1"));
        assert!(app.saved.media.keys[0].has_key && Side::ALL.iter().all(|side| side.on(&app.saved, "own-f")), "the first key turns it on");
        // (another format with other parts: the key stays, by its name, and is not one of those)
        set_format(&mut app, "own-f", "adobe", None);
        wait(&mut app, &|app| !app.saved.media.keys[0].has_key);
        assert_eq!(keys::get(&store_id(&id)).unwrap().map(|s| parts_of(&s, "id")), Some(BTreeMap::from([("key".to_owned(), "sk-1".to_owned())])));
        assert_eq!(app.saved.media.keys[0].plain.get("workspace").map(String::as_str), Some("ws1"), "a part in plain sight stays too");
        // (its own parts typed beside it; back to the first format, the key is there again, and the others stay)
        edit_key(&mut app, &id);
        let e = app.media_desk.editing.as_mut().unwrap();
        e.typed.insert("id".into(), "cid".into());
        e.typed.insert("secret".into(), "cs".into());
        save_key(&mut app);
        wait(&mut app, &|app| app.saved.media.keys[0].has_key);
        set_format(&mut app, "own-f", COMMON, None);
        wait(&mut app, &|_| true);
        assert!(app.saved.media.keys[0].has_key);
        let parts = keys::get(&store_id(&id)).unwrap().map(|s| parts_of(&s, "key")).unwrap();
        assert_eq!((parts["key"].as_str(), parts["id"].as_str(), parts["secret"].as_str()), ("sk-1", "cid", "cs"));
        assert_eq!(secret(&id, catalog::provider(COMMON).unwrap(), true).unwrap()["key"], "sk-1");
        remove_own(&mut app, "own-f");
    }

    #[test]
    fn only_a_provider_turned_on_runs_anything() {
        let mut s = Saved::default();
        let m = model("gpt-image-2");
        let has = |keys: &[&str]| keys.iter().map(|k| OwnModel { key: (*k).into(), ..OwnModel::default() }).collect::<Vec<_>>();
        s.media.has.insert("openai".into(), has(&["gpt-image-2"]));
        s.media.has.insert("chatgpt".into(), has(&["gpt-image-2"]));
        s.media.own = vec![Own { id: "own-1".into(), name: "Here".into(), protocol: COMMON.into(), base: "http://localhost:9/v1".into(), models: has(&["gpt-image-2"]) }];
        let key = |id: &str, provider: &str, has_key| Key { id: id.into(), provider: provider.into(), name: id.into(), has_key, ..Key::default() };
        s.media.keys = vec![key("a", "openai", true), key("c", "chatgpt", false)];
        // (settings of before the switch: those that could be asked are on)
        let on = |s: &Saved, provider: &str| Side::ALL.map(|side| side.on(s, provider));
        assert_eq!(on(&s, "chatgpt"), [true, true]);
        s.media.settle();
        assert_eq!(["openai", "own-1", "chatgpt", "xai"].map(|p| on(&s, p)), [[true, true], [true, true], [false, false], [false, false]]);
        assert_eq!(choices(&s, m), ["a", "own-1"]);
        s.media.set_on(Side::Media, "openai", false);
        assert_eq!(choices(&s, m), ["own-1"]);
        assert!(chosen(&s, m, "a").unwrap_err().contains("没启用"));
        s.media.set_on(Side::Media, "own-1", false);
        assert!(chosen(&s, m, "own-1").is_err() && vias(&s, m).is_empty());
        // (the Agent has the language models of those on for them, whatever is on for media models)
        s.media.llm.insert("openai".into(), vec![crate::api::Model { id: "gpt-5.4".into(), ..Default::default() }]);
        assert_eq!(on(&s, "openai"), [true, false]);
        #[cfg(feature = "desktop")]
        assert_eq!(llm::for_agent(&s).len(), 1);
        s.media.set_on(Side::Media, "openai", true);
        s.media.set_on(Side::Llm, "openai", false);
        #[cfg(feature = "desktop")]
        assert!(llm::for_agent(&s).is_empty());
        assert_eq!(choices(&s, m), ["a"]);
        // (its first key turns on one that is off on both pages; one set apart stays so)
        first_key(&mut s, "openai");
        first_key(&mut s, "xai");
        assert_eq!((on(&s, "openai"), on(&s, "xai")), ([false, true], [true, true]));
        // (one with language models alone has its switch there, for the user's own requests too)
        s.media.keys.push(key("d", "deepseek", true));
        s.media.set_on(Side::Llm, "deepseek", true);
        assert!(choices(&s, run::custom::model()).contains(&"d".to_owned()));
        s.media.set_on(Side::Llm, "deepseek", false);
        s.media.set_on(Side::Media, "deepseek", true);
        assert!(!choices(&s, run::custom::model()).contains(&"d".to_owned()));
    }

    /// Settings of a version with one switch for both kinds of models: both are as it was.
    #[test]
    fn one_switch_of_before_becomes_two() {
        let mut s = Saved { media: serde_json::from_value(serde_json::json!({"on": ["openai", "anthropic"]})).unwrap(), ..Saved::default() };
        s.media.settle();
        assert!(Side::ALL.iter().all(|side| side.on(&s, "openai") && side.on(&s, "anthropic") && !side.on(&s, "xai")));
        s.media.set_on(Side::Llm, "openai", false);
        let mut back = Saved { media: serde_json::from_value(serde_json::to_value(&s.media).unwrap()).unwrap(), ..Saved::default() };
        back.media.settle();
        assert_eq!(back.media, s.media);
        assert!(!Side::Llm.on(&back, "openai") && Side::Media.on(&back, "openai"));
    }

    #[test]
    fn one_of_no_format_of_ours_is_its_address_and_headers() {
        let mut app = App::new(std::env::temp_dir().join(format!("korat-media-custom-{}", std::process::id())), Arc::new(|| {}));
        new_own(&mut app);
        draft_format(&mut app, CUSTOM);
        save_own(&mut app);
        assert_eq!(fluent::el::toast_words(), [crate::i18n::tr("还没填地址").to_string()]);
        app.media_desk.draft.as_mut().unwrap().base = "api.maker.example/v2/".into();
        save_own(&mut app);
        let o = app.saved.media.own[0].clone();
        assert_eq!((o.name.as_str(), o.base.as_str(), o.format()), ("maker", "https://api.maker.example/v2", CUSTOM));
        assert!(!llm::has(&app.saved, &o.id) && catalog().models.iter().all(|m| via(&app.saved, m, &o.id).is_err()), "it has no models of ours");
        // (asked by the user's own requests alone, with its key once it has one)
        let m = run::custom::model();
        assert_eq!(choices(&app.saved, m), [o.id.clone()]);
        app.saved.media.keys.push(Key { id: "k-1".into(), provider: o.id.clone(), name: "1".into(), has_key: true, ..Key::default() });
        let (v, k) = chosen(&app.saved, m, "k-1").unwrap();
        assert_eq!((v.base.as_str(), k.unwrap().id.as_str()), ("https://api.maker.example/v2", "k-1"));
        assert_eq!(options(&app.saved, &v)["headers"], "Authorization: Bearer {key}");
        app.saved.media.set_on(Side::Media, &o.id, false);
        assert!(chosen(&app.saved, m, "k-1").unwrap_err().contains("没启用"));
    }

    #[test]
    fn one_of_the_users_own_speaks_anothers_protocol() {
        let mut s = Saved::default();
        let m = model("flux-2-pro");
        let has = |protocol: &str, base: &str| OwnModel { key: "flux-2-pro".into(), id: "black-forest-labs/flux-2-pro".into(), protocol: protocol.into(), base: base.into(), ..OwnModel::default() };
        let own = |protocol: &str, base: &str, has: OwnModel| Own { id: "own-1".into(), name: "Relay".into(), protocol: protocol.into(), base: base.into(), models: vec![has] };
        // (in the common format where its list says nothing else, at the version the common clients add)
        s.media.own = vec![own(COMMON, "https://relay.example", has("", ""))];
        let v = via(&s, m, "own-1").unwrap();
        assert_eq!((v.proto.id.as_str(), v.base.as_str(), v.model.as_str(), v.own), (COMMON, "https://relay.example/v1", "black-forest-labs/flux-2-pro", true));
        assert!(chosen(&s, m, "own-1").is_err());
        // (where its list says whose requests the model takes there, in those)
        s.media.own = vec![own(COMMON, "https://relay.example/v1", has("bfl", "https://relay.example/bfl"))];
        let v = via(&s, m, "own-1").unwrap();
        assert_eq!((v.proto.id.as_str(), v.base.as_str()), ("bfl", "https://relay.example/bfl"));
        s.media.own = vec![own(COMMON, "https://relay.example/v1", has("bfl", ""))];
        assert_eq!(via(&s, m, "own-1").unwrap().base, "https://relay.example");
        s.media.own = vec![own("bfl", "http://localhost:9", has("", ""))];
        assert!(chosen(&s, m, "own-1").unwrap().1.is_none(), "one on this computer needs no key");
        assert!(via(&s, model("flux-2-max"), "own-1").is_err(), "a relay has only the models it was given");
        // (at the maker's own address, every model of the maker's)
        s.media.own = vec![Own { id: "own-2".into(), protocol: "bfl".into(), base: "https://api.eu.bfl.ai".into(), ..Own::default() }];
        let v = via(&s, model("flux-2-max"), "own-2").unwrap();
        assert_eq!((v.proto.id.as_str(), v.base.as_str()), ("bfl", "https://api.eu.bfl.ai"));
    }

    #[test]
    fn a_key_has_the_parts_of_the_format_its_provider_speaks() {
        let mut s = Saved::default();
        s.media.own = vec![Own { id: "own-1".into(), ..Own::default() }];
        let parts = |s: &Saved| cred_of(s, "own-1").iter().map(|c| c.key.clone()).collect::<Vec<_>>();
        assert_eq!(parts(&s), ["key"]);
        assert!(cred_of(&s, "own-1")[0].optional, "a server of one's own may take none");
        s.media.own[0].protocol = "bfl".into();
        assert!(!cred_of(&s, "own-1")[0].optional, "a key the maker's format needs is needed");
        let adobe = catalog::provider("adobe").unwrap();
        assert!(adobe.cred.len() > 1);
        s.media.own[0].protocol = "adobe".into();
        assert_eq!(parts(&s), adobe.cred.iter().map(|c| c.key.clone()).collect::<Vec<_>>());
        assert_eq!(parts_of("sk-1", "key"), BTreeMap::from([("key".to_owned(), "sk-1".to_owned())]));
        assert_eq!(parts_of(r#"{"a":"1","b":"2"}"#, "key").len(), 2);
    }

    #[test]
    fn a_provider_of_several_addresses_is_read_as_one() {
        let read = |v: serde_json::Value| serde_json::from_value::<Own>(v).unwrap();
        // (its first address is its address; one left to tell its own format speaks the common one)
        let o = read(serde_json::json!({"id": "own-1", "name": "Relay", "doors": [{"protocol": "", "base": "https://relay.example/v1"}, {"protocol": "bfl", "base": "https://relay.example/bfl"}],
            "models": [{"key": "flux-2-pro", "id": "flux-2-pro"}, {"key": "gpt-image-2"}, {"key": "gemini-3-pro-image", "protocol": "gemini-compatible"}]}));
        assert_eq!((o.protocol.as_str(), o.base.as_str()), (COMMON, "https://relay.example/v1"));
        // (a model that was asked at the other address still is; the others as they were)
        let at = |k: &str| own_via(&o, model(k)).map(|v| (v.proto.id.as_str(), v.base)).unwrap();
        assert_eq!(at("flux-2-pro"), ("bfl", "https://relay.example/bfl".to_owned()));
        assert_eq!(at("gpt-image-2"), (COMMON, "https://relay.example/v1".to_owned()));
        assert_eq!(at("gemini-3-pro-image"), ("gemini-compatible", "https://relay.example".to_owned()));
        // (written back as one address, and read the same again)
        let v = serde_json::to_value(&o).unwrap();
        assert!(v.get("doors").is_none());
        assert_eq!(read(v), o);
        // (a first address with a format of its own had every model asked in it)
        let o = read(serde_json::json!({"id": "own-2", "doors": [{"protocol": "kling", "base": "https://api-beijing.klingai.com"}], "models": [{"key": "kling-3-0", "protocol": "gemini-compatible"}]}));
        assert_eq!((o.protocol.as_str(), o.base.as_str(), o.models[0].protocol.as_str()), ("kling", "https://api-beijing.klingai.com", ""));
    }
}
