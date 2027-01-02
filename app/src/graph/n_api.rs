//! The API nodes: one per model of the media catalogue (`crate::media`). The key it is asked with is a widget of the
//! node, picked among the keys of every provider that has the model; what that key's provider has nothing for is not on
//! it. A run asks the provider from a thread here: it needs no backend and does not wait for the machine's GPU.

use std::collections::HashSet;
use std::path::PathBuf;

use fluent::el::repaint;
use serde_json::{Value, json};

use super::local::{LocalOut, Nums};
use super::run::{Step, fail, local_done};
use super::*;
use crate::media::run::custom;
use crate::media::{self, File, Kind, Model, Via, catalog, typed};

/// The widget every API node starts with: the key it is asked with (or a provider of the user's on this network that
/// takes none).
pub const KEY: &str = "api_key";
/// What a node of an earlier version named beside its key: whose key, where the key was left to be the first.
const PROVIDER: &str = "provider";

/// The model of an API node.
pub fn model_of(op: Op) -> Option<&'static Model> {
    match def(op).does() {
        Does::Api(k) => catalog::catalog().models.get(k as usize),
        Does::Custom => Some(custom::model()),
        _ => None,
    }
}

/// Who made an API node's model (the library lists them by it).
pub fn maker(op: Op) -> Option<&'static str> {
    model_of(op).map(|m| m.maker.as_str()).filter(|m| !m.is_empty())
}

/// The icon of a kind of thing.
pub fn kind_icon(k: Kind) -> &'static str {
    match k {
        Kind::Image | Kind::Mask => "Image",
        Kind::Video => "Play",
        Kind::Audio | Kind::Midi => "Volume2",
        Kind::Text | Kind::File => "FileText",
        Kind::Mesh | Kind::Splat | Kind::Motion => "Box",
    }
}

/// The icon of what a wire carries, where that is files.
pub fn ty_icon(t: Ty) -> &'static str {
    match t {
        Ty::Mesh | Ty::Rig | Ty::Splat | Ty::Motion => "Box",
        Ty::Midi | Ty::Audio => "Volume2",
        _ => "FileText",
    }
}

fn ty_of(k: Kind) -> Ty {
    match k {
        Kind::Image => Ty::Image,
        Kind::Mask => Ty::Mask,
        Kind::Video => Ty::Video,
        Kind::Audio => Ty::Audio,
        Kind::Text => Ty::Text,
        Kind::Mesh => Ty::Mesh,
        Kind::Splat => Ty::Splat,
        Kind::Motion => Ty::Motion,
        Kind::Midi => Ty::Midi,
        Kind::File => Ty::File,
    }
}

/// A 3D model's other slots beside its mesh's: what a slot's key ends in, and its type.
pub(super) const BESIDE: [(&str, Ty); 3] = [("texture", Ty::Image), ("normal", Ty::Image), ("rig", Ty::Rig)];

fn beside_name(what: &str) -> &'static str {
    match what {
        "texture" => "贴图",
        "normal" => "法线贴图",
        _ => Ty::Rig.name(),
    }
}

/// The slots of the other three behind a mesh's, where they are there.
pub(super) fn beside(slots: &[SlotDef], mesh: usize) -> Option<[usize; 3]> {
    let is = |k: usize, (end, ty): (&str, Ty)| slots.get(k).is_some_and(|s| s.ty == ty && s.widget.is_none() && s.key.strip_suffix(end).is_some_and(|b| b.is_empty() || b.ends_with([':', '_'])));
    (slots.get(mesh)?.ty == Ty::Mesh && BESIDE.iter().enumerate().all(|(i, b)| is(mesh + 1 + i, *b))).then(|| std::array::from_fn(|i| mesh + 1 + i))
}

/// Whether an input is one of the three beside a mesh's.
pub(super) fn beside_a_mesh(slots: &[SlotDef], at: usize) -> bool {
    (1..=BESIDE.len().min(at)).any(|k| beside(slots, at - k).is_some())
}

/// Whether an input of the catalogue's that takes 3D files takes movements: those it can have several of beside a model.
fn moves(i: &catalog::Input) -> bool {
    i.ty == Kind::Mesh && i.max > 1
}

pub(super) fn defs(v: &mut Vec<Def>, all: &'static catalog::Catalog) {
    for (key, title, why) in &all.lost {
        let op = Op::named(&format!("api-{key}"));
        v.push(Def { title, lost: Some(format!("更新 app 后才能用（{why}）").leak()), ..Def::bare(op) });
    }
    // (a library of before has a 3D model on one wire: so have its API nodes)
    let four = v.iter().any(|d| d.key == Op::Save3d.0);
    for (k, m) in all.models.iter().enumerate() {
        let mut inputs = Vec::new();
        for i in &m.inputs {
            let names = media::slots(i);
            let many = names.len() > 1;
            let label = i.label().0;
            for (n, key) in names.into_iter().enumerate() {
                let name: &'static str = if many { format!("{label}{}", n + 1).leak() } else { label };
                let slot = SlotDef { optional: !i.required || n > 0, grow: n > 0, key, ..slot_of(name, ty_of(i.ty)) };
                if four && moves(i) {
                    inputs.push(SlotDef { ty: Ty::Rig, also: &[Ty::Mesh], ..slot });
                } else if four && i.ty == Kind::Mesh {
                    inputs.push(SlotDef { name: Ty::Mesh.name(), ..slot });
                    inputs.extend(BESIDE.map(|(end, ty)| SlotDef { optional: true, key: library::word(&format!("{key}_{end}")), ..slot_of(beside_name(end), ty) }));
                } else {
                    inputs.push(slot);
                }
            }
        }
        let mut widgets = vec![W::Combo { key: KEY, label: "密钥", src: Src::Keys, def: "" }];
        for w in &m.widgets {
            let (key, label) = (w.key.as_str(), w.label().0);
            let def = w.def.as_f64().unwrap_or(0.0);
            let step = if w.step > 0.0 { w.step } else { 1.0 };
            widgets.push(match w.kind {
                catalog::Wk::Text => W::Text { key, label, multiline: w.lines, def: w.def.as_str().unwrap_or("") },
                catalog::Wk::Choice => {
                    let of: Vec<&'static str> = w.of.iter().map(|v| &*media::choice_text(v).leak()).collect();
                    W::Combo { key, label, src: Src::Fixed(of.leak()), def: media::choice_text(&w.def).leak() }
                }
                catalog::Wk::Int => W::Int { key, label, min: w.min, max: w.max, step, def },
                catalog::Wk::Float => W::Float { key, label, min: w.min, max: w.max, step, def },
                catalog::Wk::Toggle => W::Toggle { key, label, def: w.def.as_bool().unwrap_or(false) },
                catalog::Wk::Seed => W::Int { key, label, min: 0.0, max: if w.max > 0.0 { w.max.min(SEED_MAX) } else { 2_147_483_647.0 }, step: 1.0, def: 0.0 },
            });
        }
        let cat = match m.out {
            Kind::Image | Kind::Mask => "API 图像",
            Kind::Video => "API 视频",
            Kind::Audio => "API 音频",
            Kind::Mesh | Kind::Splat | Kind::Motion => "API 3D",
            Kind::Text => "API 文本",
            Kind::Midi | Kind::File => "API 其他",
        };
        let first = ty_of(m.out);
        // (a model is its four kinds of data; further ones beside it are how it moves)
        let model = four && m.out == Kind::Mesh;
        let head = SlotDef { key: if m.out == Kind::Mesh { library::word(&format!("{OUT}mesh")) } else { "" }, ..slot_of(first.name(), first) };
        let rest = BESIDE.iter().filter(|_| model).map(|(end, ty)| SlotDef { key: library::word(&format!("{OUT}{end}")), ..slot_of(beside_name(end), *ty) });
        let more = m.more.iter().map(|o| slot_of(&o.name, if model && o.ty == Kind::Mesh { Ty::Rig } else { ty_of(o.ty) }));
        let outputs = std::iter::once(head).chain(rest).chain(more).collect();
        // (what nothing can run stays known, for the nodes of it in workflows and for telling it in a service's list)
        let cat = if m.gone || !media::runnable(all, m) { "" } else { cat };
        let key = library::word(&format!("api-{}", m.key));
        let mut d = Def { title: &m.title, cat, blurb: &m.zh, icon: kind_icon(m.out), inputs, outputs, widgets, width: 300.0, output_node: true, ..Def::bare(Op(key)) };
        d.steps.push(super::defs::Step { does: Does::Api(k as u16), ins: &[], with: &[], outs: &[] });
        sockets(&mut d, &|_| false);
        v.push(d);
    }
}

// ---------------------------------------------------------------- who runs it

fn via_of(app: &App, n: &Node) -> Option<Via> {
    chosen(&app.saved, model_of(n.op)?, &n.params).ok().map(|(v, _)| v)
}

/// Who a node's key asks (one of an earlier version that named only its provider: that provider, still without a key).
fn chosen<'a>(s: &'a crate::app::Saved, m: &'static Model, p: &Params) -> Result<(Via, Option<&'a media::Key>), String> {
    let text = |k: &str| p.get(k).map(crate::form::num_text).unwrap_or_default();
    let (key, named) = (text(KEY), text(PROVIDER));
    if key.is_empty() && !named.is_empty() {
        let v = media::via(s, m, &named)?;
        return Err(format!("{} 没有密钥", v.name));
    }
    media::chosen(s, m, &key)
}

/// What the choice of key settles on each API node: a new one starts with the first there is, one of an earlier version
/// that named only its provider has that provider's first key, and what the provider has nothing for is taken off.
pub fn refresh(app: &mut App) {
    if !app.graph.nodes.iter().any(|n| matches!(def(n.op).does(), Does::Api(_) | Does::Custom)) {
        return;
    }
    let saved = &app.saved;
    for n in app.graph.nodes.iter_mut() {
        let Some(m) = model_of(n.op) else { continue };
        let was = n.text(PROVIDER);
        if n.text(KEY).is_empty() {
            let first = if was.is_empty() { media::first_choice(saved, m) } else { media::choices(saved, m).into_iter().find(|c| *c == was || saved.media.keys.iter().any(|k| k.id == *c && k.provider == was)) };
            if let Some(c) = first {
                n.params.insert(KEY.into(), json!(c));
            }
        }
        // (what it named is kept until a key of it is there)
        if !was.is_empty() && !n.text(KEY).is_empty() {
            n.params.remove(PROVIDER);
        }
        let lacks = chosen(saved, m, &n.params).map(|(v, _)| media::lacks(&v, m)).unwrap_or_default();
        if *n.lacks != *lacks {
            n.lacks = lacks;
        }
    }
}

/// Whether a widget's own condition holds (`show` in the catalogue).
pub(super) fn shows(n: &Node, key: &str) -> bool {
    let Some(m) = model_of(n.op) else { return true };
    let Some(w) = m.widgets.iter().find(|w| w.key == key).filter(|w| !w.show.is_empty()) else { return true };
    let mut names = media::Names::default();
    for w in &m.widgets {
        if let Some(v) = typed(w, n.params.get(&w.key).filter(|_| !n.lacks.contains(w.key.as_str()))) {
            names.plain.insert(w.key.clone(), media::choice_text(&v));
            names.set(&w.key, v);
        }
    }
    let d = def(n.op);
    for i in &m.inputs {
        let wired = media::slots(i).iter().filter(|s| d.inputs.iter().position(|x| x.key == **s).is_some_and(|k| n.wired(k))).count();
        if wired > 0 {
            names.set(&i.key, json!(vec![true; wired]));
        }
    }
    names.all_hold(&w.show)
}

/// The keys a node's model can be asked with: of every provider that has it, its maker's first (and what it has now,
/// where that is none of them).
pub(super) fn keys(app: &App, n: &Node) -> Vec<String> {
    let Some(m) = model_of(n.op) else { return Vec::new() };
    let mut all = media::choices(&app.saved, m);
    let now = n.text(KEY);
    if !now.is_empty() && !all.contains(&now) {
        all.push(now);
    }
    all
}

/// A widget's value as the node shows it: what is sent, so what a provider has in place of a default it does not take;
/// a number that stands for "as the API likes" says so.
pub(super) fn shown(app: &App, n: &Node, w: &W) -> Option<String> {
    let own = model_of(n.op)?.widgets.iter().find(|x| x.key == w.key())?;
    let v = typed(own, n.params.get(w.key()));
    if let Some(s) = unknown(own, n.params.get(w.key())) {
        return Some(s);
    }
    match own.kind {
        catalog::Wk::Choice => Some(media::choice_text(&media::fits(via_of(app, n)?.route, own, v).unwrap_or_default())),
        catalog::Wk::Int | catalog::Wk::Float if v.is_none() => Some(crate::i18n::tr(catalog::OWN_DEFAULT).to_string()),
        catalog::Wk::Int | catalog::Wk::Float => Some(crate::form::num_text(&media::fits(via_of(app, n)?.route, own, v)?)),
        _ => None,
    }
}

/// A choice that is none of the model's (from a file, or from a wire), as it is written.
fn unknown(w: &catalog::Widget, v: Option<&Value>) -> Option<String> {
    let s = v.map(crate::form::num_text).filter(|s| !s.is_empty())?;
    (w.kind == catalog::Wk::Choice && w.of.iter().all(|o| media::choice_text(o) != s)).then_some(s)
}

/// What the key's combo shows on the node: the key chosen, or what is missing.
pub(super) fn combo_shown(app: &App, n: &Node) -> String {
    let choice = n.text(KEY);
    if !choice.is_empty() {
        return choice_name(app, n, &choice);
    }
    match model_of(n.op).map(|m| media::vias(&app.saved, m).is_empty()) {
        Some(true) => crate::i18n::tr("没有提供商").to_string(),
        _ => crate::i18n::tr("没有密钥").to_string(),
    }
}

/// A key as the node names it: its provider's name, with the key's where the provider has more than one.
pub fn choice_name(app: &App, _n: &Node, choice: &str) -> String {
    let s = &app.saved;
    let Some(k) = s.media.keys.iter().find(|k| k.id == choice) else {
        return s.media.own.iter().any(|o| o.id == choice).then(|| provider_label(app, choice)).unwrap_or_else(|| crate::i18n::tr("不在了").to_string());
    };
    let provider = provider_label(app, &k.provider);
    if media::keys_of(s, &k.provider).nth(1).is_none() && k.has_key { provider } else { format!("{provider} · {}", k.name) }
}

/// A provider's name as it is shown: one built in in the interface's language, one of the user's as it was named.
fn provider_label(app: &App, provider: &str) -> String {
    match catalog::provider(provider).filter(|p| p.builtin && app.own_media(provider).is_none()) {
        Some(p) => crate::i18n::tr(&p.name).to_string(),
        None => media::provider_name(&app.saved, provider).unwrap_or_default(),
    }
}

/// The keys a node's model can be asked with, by provider (in [`keys`]' order): each provider's name, and its keys'
/// choices with their names (one of the user's on this network that takes none: by its own id). The choice the node has
/// that is none of them is last, under no name.
pub fn key_groups(app: &App, n: &Node) -> Vec<(String, Vec<(String, String)>)> {
    let s = &app.saved;
    let Some(m) = model_of(n.op) else { return Vec::new() };
    let mut out: Vec<(String, String, Vec<(String, String)>)> = Vec::new();
    let mut put = |provider: String, c: String, label: String| match out.last_mut().filter(|(p, ..)| *p == provider) {
        Some((.., v)) => v.push((c, label)),
        None => out.push((provider.clone(), if provider.is_empty() { String::new() } else { provider_label(app, &provider) }, vec![(c, label)])),
    };
    for c in media::choices(s, m) {
        match s.media.keys.iter().find(|k| k.id == c) {
            Some(k) => put(k.provider.clone(), c, k.name.clone()),
            None => put(c.clone(), c, crate::i18n::tr("不用密钥").to_string()),
        }
    }
    let now = n.text(KEY);
    if !now.is_empty() && !media::choices(s, m).contains(&now) {
        let label = choice_name(app, n, &now);
        put(String::new(), now, label);
    }
    out.into_iter().map(|(_, name, v)| (name, v)).collect()
}

/// The provider a node asks (none chosen: the first that has its model, else the first built in that runs it), for
/// its keys' settings.
pub fn provider_of(app: &App, n: &Node) -> String {
    let Some(m) = model_of(n.op) else { return String::new() };
    let named = app.saved.media.keys.iter().find(|k| k.id == n.text(KEY)).map(|k| k.provider.clone());
    let runs = || catalog::catalog().providers.iter().find(|p| p.builtin && p.route(m, false).is_some()).map(|p| p.id.clone());
    named.or_else(|| via_of(app, n).map(|v| v.provider)).or_else(|| media::vias(&app.saved, m).into_iter().next().map(|v| v.provider)).or_else(runs).unwrap_or_default()
}

/// Why a node cannot ask now: nobody has its model, its provider has no key, or the key chosen is gone.
pub fn trouble(app: &App, n: &Node) -> Option<String> {
    chosen(&app.saved, model_of(n.op)?, &n.params).err()
}

/// A widget's choices that the provider chosen has.
pub(super) fn offered(app: &App, n: &Node, all: &'static [&'static str]) -> Vec<String> {
    let every = || all.iter().map(|s| (*s).to_owned()).collect();
    let (Some(m), Some(v)) = (model_of(n.op), via_of(app, n)) else { return every() };
    // (the widget by its list: every one has a list of its own)
    let key = def(n.op).widgets.iter().find_map(|w| matches!(w, W::Combo { src: Src::Fixed(l), .. } if std::ptr::eq(*l, all)).then(|| w.key()));
    let has = key.filter(|k| m.widgets.iter().any(|w| w.key == *k)).and_then(|k| v.route.of.get(k));
    match has {
        // (a route for any model may know words this one does not)
        Some(of) => of.iter().map(media::choice_text).filter(|c| all.contains(&c.as_str())).collect(),
        None => every(),
    }
}

// ---------------------------------------------------------------- a run

/// Who a node's result is made by: the provider its key is of, and what of that provider's options it depends on (not
/// which of its keys pays for it).
pub fn marks(app: &App, n: &Node) -> String {
    let Some(v) = via_of(app, n) else { return String::new() };
    let of = media::marks(&v, &media::options(&app.saved, &v));
    if of.is_empty() { v.provider } else { format!("{} {}", v.provider, json!(of)) }
}

/// The requests of a node: one per item of what is wired in (the shorter lists cycle).
fn prepare(app: &App, n: &Node, m: &'static Model, p: &Params, ins: &[Option<Data>], force: bool) -> Result<media::Go, String> {
    let (mut via, key) = chosen(&app.saved, m, p)?;
    let key = if app.demo { None } else { key.cloned() };
    // (at its key's region)
    if let Some(k) = key.as_ref().filter(|k| !via.own && !k.region.is_empty()) {
        via.base = k.region.clone();
    }
    if custom::is(m) {
        let items = n_custom::items(n, p, ins)?;
        if let Some(e) = n_custom::wanting(&items) {
            return Err(e);
        }
        let opts = media::options(&app.saved, &via);
        return Ok(go_of(app, m, via, key, items, opts, force));
    }
    let lacks = media::lacks(&via, m);
    let d = def(n.op);
    let nums = Nums::of(d, p, ins)?;
    let mut lists: Vec<(&'static str, Vec<File>)> = Vec::new();
    for i in &m.inputs {
        for s in media::slots(i) {
            let Some(at) = d.inputs.iter().position(|x| x.key == s) else { continue };
            let files: Vec<File> = match ins.get(at) {
                Some(Some(Data::Image(v))) => v.iter().cloned().map(File::Image).collect(),
                Some(Some(Data::Mask(v))) => v.iter().cloned().map(File::Mask).collect(),
                // (a movement is asked for as the file it came in)
                Some(Some(Data::Files(Ty::Rig, v))) if !v.is_empty() => v.iter().map(super::n_mesh::moves_file).map(|(p, h)| File::Path(p, h)).collect(),
                Some(Some(Data::Video(v) | Data::Audio(v) | Data::Files(_, v))) if !v.is_empty() => v.iter().cloned().map(|(p, h)| File::Path(p, h)).collect(),
                _ => continue,
            };
            if lacks.contains(s) {
                return Err(format!("{} 不收「{}」", via.name, d.inputs[at].name));
            }
            lists.push((&i.key, files));
        }
    }
    let many = lists.iter().map(|(_, v)| v.len()).chain([nums.len(), 1]).max().unwrap_or(1);
    let mut items = Vec::new();
    for k in 0..many {
        let p = nums.params(k);
        let mut item = media::Item::default();
        for (key, v) in &lists {
            item.files.entry((*key).to_owned()).or_default().push(v[k % v.len()].clone());
        }
        let mut names = media::Names::default();
        for w in &m.widgets {
            // (what the node does not have with this provider is as it starts, whatever was typed into it before)
            if let Some(v) = typed(w, p.get(&w.key).filter(|_| !lacks.contains(w.key.as_str()))) {
                names.plain.insert(w.key.clone(), media::choice_text(&v));
                names.set(&w.key, v);
            }
        }
        for (key, v) in &item.files {
            names.set(key, json!(vec![true; v.len()]));
        }
        for w in m.widgets.iter().filter(|w| !lacks.contains(w.key.as_str()) && names.all_hold(&w.show)) {
            let label = w.label().0;
            if let Some(s) = unknown(w, p.get(&w.key)) {
                return Err(format!("{} 的「{label}」没有「{s}」", m.title));
            }
            let Some(v) = media::fits(via.route, w, names.vals.get(&w.key).cloned()) else {
                if w.required {
                    return Err(format!("「{label}」是空的"));
                }
                continue;
            };
            if let Some((a, b)) = via.route.range.get(&w.key)
                && let Some(x) = v.as_f64()
                && !(*a..=*b).contains(&x)
            {
                return Err(format!("「{label}」在 {} 只能是 {}–{}", via.name, number_text(*a), number_text(*b)));
            }
            if let Some(of) = via.route.of.get(&w.key)
                && !media::among(of, &v)
            {
                return Err(format!("{} 的「{label}」没有「{}」", via.name, media::choice_text(&v)));
            }
            item.values.insert(w.key.clone(), v);
        }
        if let Some(e) = media::broken(&via, m, &item) {
            return Err(e);
        }
        items.push(item);
    }
    let opts = media::options(&app.saved, &via);
    Ok(go_of(app, m, via, key, items, opts, force))
}

fn go_of(app: &App, m: &'static Model, via: Via, key: Option<media::Key>, items: Vec<media::Item>, opts: serde_json::Map<String, Value>, force: bool) -> media::Go {
    media::Go { opts, model: m, via, key: key.map(|k| media::run::Key { id: k.id, cred: k.plain }), items, store: media::store(&app.data_dir), force, said: Default::default() }
}

/// The 3D models among what came in, each put together into its mesh's place, and the slots beside that empty.
fn put_together(op: Op, ins: &mut [Option<Data>], dirs: &super::local::Dirs) -> Result<(), String> {
    let d = def(op);
    for at in 0..d.inputs.len() {
        let Some(others) = beside(&d.inputs, at) else { continue };
        if ins[at..=others[2]].iter().any(|x| x.as_ref().is_some_and(|x| x.len() > 0)) {
            ins[at] = Some(Data::Files(Ty::Mesh, super::n_mesh::whole(&ins[at..=others[2]], dirs)?));
            others.into_iter().for_each(|o| ins[o] = None);
        }
    }
    Ok(())
}

pub(super) fn step(app: &mut App, id: u64, op: Op, p: &Params, mut ins: Vec<Option<Data>>, key: u64, force: bool) -> Step {
    let (Some(m), Some(n)) = (model_of(op), app.graph.node(id)) else { return Step::Next };
    let dirs = super::local::Dirs { outputs: app.outputs_dir(), temp: app.temp_dir(), inputs: app.inputs_dir(), origin: None };
    let d = def(op);
    let four = beside(&d.outputs, 0).is_some();
    let several = |at: usize| beside(&d.inputs, at).is_some_and(|o| o.iter().any(|o| ins[*o].is_some()));
    if (0..ins.len().min(d.inputs.len())).any(several) {
        // (files are written: not here. Then again, with what they are)
        let (p, tab) = (p.clone(), app.graph.tab);
        if let Some(n) = app.graph.node_mut(id) {
            n.state = State::Running;
        }
        app.spawn(move |task| {
            let made = put_together(op, &mut ins, &dirs).map(|()| ins);
            task.post(move |app| {
                app.in_tab(tab, move |app| {
                    if app.graph.run.as_ref().is_none_or(|r| r.order.get(r.at) != Some(&id)) {
                        return;
                    }
                    match made.map_or_else(Step::Stop, |ins| step(app, id, op, &p, ins, key, force)) {
                        Step::Next | Step::Again => super::run::next(app),
                        Step::Wait(_) => {}
                        Step::Stop(e) => fail(app, id, e),
                    }
                });
            });
        });
        return Step::Wait(Wait::Work);
    }
    let mut go = match prepare(app, n, m, p, &ins, force) {
        Ok(g) => g,
        Err(e) => return Step::Stop(e),
    };
    let job = app.next_key();
    let cancel = {
        let j = crate::app::Job { state: "running".into(), stage: "sending".into(), ..crate::app::Job::default() };
        let c = j.cancel.clone();
        app.jobs.insert(job, j);
        c
    };
    if let Some(n) = app.graph.node_mut(id) {
        n.job = Some(job);
        n.pending = vec![job];
        n.progress = (0, 1);
        n.state = State::Running;
    }
    let (tab, demo) = (app.graph.tab, app.demo);
    app.spawn(move |task| {
        let t0 = std::time::Instant::now();
        let made = if demo {
            std::thread::sleep(std::time::Duration::from_millis(60));
            Ok(if custom::is(m) { n_custom::made_up(op, go.items.len(), key) } else { made_up(m, go.items.len(), key, four) })
        } else {
            let tell = |stage: &'static str, far: f32| {
                task.post(move |app| {
                    if let Some(j) = app.jobs.get_mut(&job) {
                        j.stage = stage.into();
                        (j.step, j.total) = if far < 0.0 { (0, 0) } else { ((far * 100.0) as u64, 100) };
                    }
                    repaint();
                });
            };
            let secret = match &mut go.key {
                Some(k) => media::secret(&k.id, go.via.proto, go.via.own).map(|c| k.cred.extend(c)),
                None => Ok(()),
            };
            secret.and_then(|()| media::run::go(&go, &cancel, &tell)).and_then(|v| if custom::is(m) { n_custom::outs_of(op, v) } else { outs_of(m, v, four, &dirs) })
        };
        let ms = t0.elapsed().as_millis() as u64;
        let said = go.said.into_inner().ok().filter(|v| !v.is_null()).map(Arc::new);
        task.post(move |app| {
            app.in_tab(tab, move |app| {
                if let (Some(n), true) = (app.graph.node_mut(id), said.is_some()) {
                    n.said = said;
                }
                done(app, id, job, made, key, ms);
            });
        });
    });
    Step::Wait(Wait::Work)
}

/// What came back as the node hands it on, each of its outputs.
fn outs_of(m: &Model, made: Vec<media::run::Got>, four: bool, dirs: &super::local::Dirs) -> Result<LocalOut, String> {
    let kinds: Vec<Kind> = std::iter::once(m.out).chain(m.more.iter().map(|o| o.ty)).collect();
    let mut outs: Vec<Option<Data>> = vec![None; kinds.len()];
    for g in made {
        let Some(kind) = kinds.get(g.out).copied() else { continue };
        let one = match kind {
            Kind::Image | Kind::Mask => {
                let img = crate::decode::open(&g.bytes)?;
                if kind == Kind::Mask { Data::Mask(vec![Px::gray(image::DynamicImage::ImageRgba8(img.look()).to_luma8())]) } else { Data::Image(vec![Px::of_img(img)]) }
            }
            Kind::Text => {
                Data::Text(vec![String::from_utf8_lossy(&g.bytes).trim_start_matches('\u{feff}').to_owned()])
            }
            _ => {
                let file = vec![(g.file.clone(), crate::imgops::hash64(&g.bytes))];
                let ty = ty_of(kind);
                match kind {
                    Kind::Video => Data::Video(file),
                    Kind::Audio => Data::Audio(file),
                    _ => Data::Files(ty, file),
                }
            }
        };
        let slot = &mut outs[g.out];
        *slot = Some(match slot.take() {
            Some(all) => Data::concat(vec![all, one])?,
            None => one,
        });
    }
    if four {
        let model = match outs.remove(0) {
            Some(Data::Files(_, v)) => super::n_mesh::apart(&v, dirs)?,
            _ => vec![None; super::n_mesh::SLOTS],
        };
        outs = model.into_iter().chain(outs.into_iter().map(as_moves)).collect();
    }
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

/// A further model beside one, whole: how that moves.
fn as_moves(d: Option<Data>) -> Option<Data> {
    Some(match d? {
        Data::Files(Ty::Mesh, v) => Data::Files(Ty::Rig, v),
        d => d,
    })
}

/// Demo scenes and tests ask no one.
fn made_up(m: &Model, count: usize, key: u64, four: bool) -> LocalOut {
    let each = |i: usize| key.wrapping_add(i as u64);
    let files = |name: &str| -> Vec<(PathBuf, u64)> { (0..count).map(|i| (PathBuf::from(name), each(i))).collect() };
    let of = |kind: Kind| -> Data {
        match kind {
            Kind::Image | Kind::Mask => {
                let pictures = (0..count).filter_map(|i| image::load_from_memory(&crate::demo::synthetic(512, 512, (each(i) % 628) as f32 / 100.0)).ok());
                if kind == Kind::Mask { Data::Mask(pictures.map(|i| Px::gray(i.to_luma8())).collect()) } else { Data::Image(pictures.map(|i| Px::rgba(i.to_rgba8())).collect()) }
            }
            Kind::Video => Data::Video(files("demo.mp4")),
            Kind::Audio => Data::Audio(files("demo.mp3")),
            Kind::Text => Data::Text(vec!["…".into(); count]),
            Kind::Mesh => Data::Files(Ty::Mesh, files("demo.glb")),
            Kind::Splat => Data::Files(Ty::Splat, files("demo.ply")),
            Kind::Motion => Data::Files(Ty::Motion, files("demo.bvh")),
            Kind::Midi => Data::Files(Ty::Midi, files("demo.mid")),
            Kind::File => Data::Files(Ty::File, files("demo.pdf")),
        }
    };
    let mut outs: Vec<Option<Data>> = std::iter::once(m.out).chain(m.more.iter().map(|o| o.ty)).map(of).map(Some).collect();
    if four {
        outs = outs.into_iter().enumerate().map(|(k, d)| if k == 0 { d } else { as_moves(d) }).collect();
        outs.splice(1..1, [Some(of(Kind::Image)), Some(Data::Image(vec![])), Some(Data::Files(Ty::Rig, vec![]))]);
    }
    LocalOut { outs, shown: Vec::new(), texts: Vec::new() }
}

pub(super) fn done(app: &mut App, id: u64, job: u64, made: Result<LocalOut, String>, key: u64, ms: u64) {
    app.jobs.remove(&job);
    let current = app.graph.node(id).is_some_and(|n| n.pending == [job]);
    if !current {
        // (the node went away or was interrupted: what was made is kept in the store, for the next run)
        return;
    }
    if let Some(n) = app.graph.node_mut(id) {
        n.pending.clear();
        n.job = None;
        n.progress = (1, 1);
    }
    match made {
        Ok(o) => local_done(app, id, o, key, ms),
        Err(e) => {
            let here = app.graph.run.as_ref().is_some_and(|r| r.order.get(r.at) == Some(&id));
            if here {
                fail(app, id, e);
            } else if let Some(n) = app.graph.node_mut(id) {
                n.state = State::Failed(e);
            }
            repaint();
        }
    }
}

/// How many API nodes of a list are of a maker, in the catalogue's order: the library's second level.
pub fn makers(cat: &str) -> Vec<&'static str> {
    let mut seen = HashSet::new();
    super::defs().iter().filter(|d| d.cat == cat).filter_map(|d| maker(d.op)).filter(|m| seen.insert(*m)).collect()
}
