//! What a node goes by, and what of it shows: the library's rules (`docs/node-protocol.md`) worked out from the wires, the values and the
//! backend's lists of models. Asked with every frame the canvas is drawn in, and worked out again only when one of these changed.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::{Value, json};

use super::library::{self, active};
use super::rules::{Env, Expr, Val};
use super::*;
use crate::conn;

/// The model a node goes by: its entry's list and name in the backend's lists, and the node that loads it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Model {
    pub list: &'static str,
    pub name: String,
    pub loader: u64,
}

/// What a node's rules say of it as it is now, besides what does not show.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Told {
    /// What a slot or an option is called instead of its name.
    pub names: HashMap<&'static str, &'static str>,
    /// What choices of an option are called.
    pub called: HashMap<&'static str, &'static [(&'static str, &'static str)]>,
    /// The options that are now as this model has them ([`own`]).
    pub own: HashSet<&'static str>,
    /// What numbers start at as the node is wired.
    pub starts: HashMap<&'static str, f64>,
    /// The files taken where none is chosen, as the library says (`"auto"`).
    pub auto: Vec<(&'static str, String)>,
    /// Where links lead: the option, what is said, the address.
    pub links: Vec<(&'static str, String, String)>,
}

/// What is known of a node while it is looked for.
#[derive(Clone, Default)]
struct Found<'a> {
    entry: Option<&'a Value>,
    model: Model,
    family: String,
}

impl PartialEq for Found<'_> {
    fn eq(&self, o: &Self) -> bool {
        self.family == o.family && self.model == o.model
    }
}

type All<'a> = HashMap<u64, Found<'a>>;

/// What the graph is looked at with.
struct Look<'a> {
    app: &'a App,
    g: &'a Graph,
    /// Those a run goes by: past what is bypassed.
    wires: std::borrow::Cow<'a, [Wire]>,
    lib: &'static library::Library,
    models: &'a Value,
    /// How many nodes up the one is that is asked what it says (wires that run in a ring end too).
    up: std::cell::Cell<usize>,
}

const NONE: Value = Value::Null;

impl<'a> Look<'a> {
    fn of(app: &'a App) -> Look<'a> {
        Look::at(app, &app.graph)
    }

    fn at(app: &'a App, g: &'a Graph) -> Look<'a> {
        Look { app, g, wires: g.run_wires(), lib: active(), models: &app.conn.models, up: Default::default() }
    }

    /// What feeds an input, past what is bypassed: [`Graph::fed_by`], the wires worked out once.
    fn fed(&self, id: u64, port: usize) -> Option<(u64, usize)> {
        self.wires.iter().find(|w| (w.to, w.port) == (id, port)).map(|w| (w.from, w.out)).or_else(|| self.g.is_bypassed(id).then(|| self.g.fed_by(id, port))?)
    }

    /// The kind of what is wired to an input, by its name in a library.
    fn kind(&self, n: &Node, port: usize) -> Option<&'static str> {
        let g = self.g;
        let (from, out) = self.fed(n.id, port)?;
        // (a loader of any file: by the file)
        let file = g.node(from).filter(|f| does(f.op, Do::LoadFile) && !f.input_file().is_empty()).and_then(|f| crate::outputs::kind_of_file(&input_path(self.app, &f.input_file())));
        Some(file.or_else(|| g.out_ty((from, out))).map_or("any", Ty::key))
    }

    fn entry(&self, lists: &[&'static str], name: &str) -> Option<(&'static str, &'a Value)> {
        lists.iter().find_map(|l| Some((*l, conn::model_entry(self.models, l, name)?)))
    }

    /// Works something out with what is known of a node. `kinds`: what came in, where it is known better than by the wires.
    fn with<R>(&self, n: &Node, all: &All, kinds: Option<&dyn Fn(usize) -> Option<&'static str>>, f: impl FnOnce(&Env) -> R) -> R {
        self.with_but(n, all, kinds, &|_| false, f)
    }

    /// ... without those of its values that are not to be seen.
    fn with_but<R>(&self, n: &Node, all: &All, kinds: Option<&dyn Fn(usize) -> Option<&'static str>>, hides: &dyn Fn(&str) -> bool, f: impl FnOnce(&Env) -> R) -> R {
        let own = Found::default();
        let found = all.get(&n.id).unwrap_or(&own);
        let d = def(n.op);
        let to = if d.reads_to { self.goes_to(n, all) } else { NONE };
        let loader = self.g.node(found.model.loader);
        let family = self.lib.families.get(&found.family);
        let ins = |k: &str| d.inputs.iter().position(|s| s.key == k).filter(|p| self.fed(n.id, *p).is_some()).and_then(|p| kinds.and_then(|f| f(p)).or_else(|| self.kind(n, p)));
        let outs = |k: &str| d.outputs.iter().position(|s| s.key.strip_prefix(OUT) == Some(k)).is_some_and(|o| self.g.wires.iter().any(|w| (w.from, w.out) == (n.id, o)));
        let described = self.app.family_desc(&found.family);
        f(&Env {
            v: &|k| n.params.get(k).filter(|_| !hides(k)),
            ins: &ins,
            outs: &outs,
            m: found.entry,
            f: family,
            d: Some(described).filter(|d| d.is_object()),
            from: &|k| loader.and_then(|l| l.params.get(k)),
            by: &|k| {
                let from = d.inputs.iter().position(|s| s.key == k).and_then(|p| self.led_from(n.id, p));
                from.map_or(NONE, |from| json!({"node": def(from.op).key, "v": from.params}))
            },
            said: &|k| d.inputs.iter().position(|s| s.key == k).and_then(|p| self.led_from(n.id, p)).map_or(NONE, |from| self.says(from, all)),
            start: &|k| self.starts(n, k, all),
            to: &to,
            models: self.models,
            families: &self.lib.families,
            sets: &self.lib.sets,
            it: None,
        })
    }

    /// What a node says to those behind it, by its options as they go: one that does not show, or that a wire sets, is not known here.
    fn says(&self, n: &Node, all: &All) -> Value {
        let d = def(n.op);
        if d.says.is_empty() || self.up.get() > self.g.nodes.len() {
            return NONE;
        }
        self.up.set(self.up.get() + 1);
        let lacks = self.lacks(n, all, None);
        let hides = |k: &str| lacks.contains(k) || n.widget_wired(k);
        let v = self.with_but(n, all, None, &hides, |env| d.says.iter().map(|(k, e)| ((*k).to_owned(), e.work_out(env).value())).collect());
        self.up.set(self.up.get() - 1);
        v
    }

    /// What a number of a node starts at, as the node is wired.
    fn starts(&self, n: &Node, key: &str, all: &All) -> Value {
        let d = def(n.op);
        let (Some(w), Some(m)) = (d.widget(key), d.more(key)) else { return NONE };
        self.with(n, all, None, |env| {
            let env = Env { start: &|_| NONE, it: None, ..*env };
            let by = m.start_by.map(|e| e.work_out(&env).value()).filter(Value::is_number);
            by.unwrap_or_else(|| m.own.filter(|o| o.0.holds(&env)).map_or(w, |o| &o.1).default_value())
        })
    }

    /// Where the wires of a node lead, past what only hands on (a switch): (node, input).
    fn led_to(&self, id: u64) -> Vec<(&'a Node, usize)> {
        let g = self.g;
        let (mut from, mut seen, mut out) = (vec![(id, None)], HashSet::from([id]), Vec::new());
        while let Some((f, only)) = from.pop() {
            // (what a bypassed node leads to is asked for it alone: it shows as it would be)
            let wires = if f == id && g.is_bypassed(id) { &g.wires[..] } else { &self.wires[..] };
            for w in wires.iter().filter(|w| w.from == f && only.as_ref().is_none_or(|o: &Vec<usize>| o.contains(&w.out))) {
                let Some(t) = g.node(w.to) else { continue };
                let on: Vec<usize> = def(t.op).outputs.iter().enumerate().filter(|(_, s)| s.follows.contains(&w.port)).map(|x| x.0).collect();
                if def(t.op).goes_by.is_empty() && !on.is_empty() {
                    if seen.insert(t.id) {
                        from.push((t.id, Some(on)));
                    }
                } else {
                    out.push((t, w.port));
                }
            }
        }
        out
    }

    /// The node an input's wire comes from, past what only hands on.
    fn led_from(&self, id: u64, port: usize) -> Option<&'a Node> {
        let g = self.g;
        let mut at = self.fed(id, port)?;
        for _ in 0..64 {
            let n = g.node(at.0)?;
            let d = def(n.op);
            match d.outputs.get(at.1).filter(|s| d.goes_by.is_empty() && !s.follows.is_empty()) {
                Some(s) => at = s.follows.iter().find_map(|p| self.fed(n.id, *p))?,
                None => return Some(n),
            }
        }
        None
    }

    fn goes_to(&self, n: &Node, all: &All) -> Value {
        let one = |(t, port): (&Node, usize)| {
            let found = all.get(&t.id);
            let d = def(t.op);
            json!({"node": d.key, "input": d.inputs.get(port).map(|s| s.key), "f": found.and_then(|f| self.lib.families.get(&f.family)), "m": found.and_then(|f| f.entry)})
        };
        self.led_to(n.id).into_iter().map(one).collect()
    }

    /// Whether a file can go into an input.
    fn takes(&self, t: &Node, port: usize, it: &'a Value, all: &All) -> bool {
        let Some(e) = def(t.op).inputs.get(port).and_then(|s| s.takes_file) else { return true };
        let it = it.clone();
        self.with(t, all, None, |env| e.holds(&Env { it: Some(Val::Own(it)), ..*env }))
    }

    /// The files of the lists an option offers, in its order.
    fn files(&self, n: &Node, w: &W, all: &All) -> Vec<(&'static str, &'a Value)> {
        let (W::Combo { src: Src::Said(e), .. } | W::Loras { src: Src::Said(e), .. }) = w else { return Vec::new() };
        let lists = def(n.op).more(w.key()).map_or(&[][..], |m| m.lists);
        let names: Vec<String> = self.with(n, all, None, |env| e.work_out(env).items().iter().filter_map(|v| v.value()["name"].as_str().map(str::to_owned)).collect());
        names.iter().filter_map(|name| self.entry(lists, name)).collect()
    }

    /// Those that every node the loader goes to can use.
    fn fitting(&self, n: &Node, w: &W, all: &All) -> Vec<(&'static str, &'a Value)> {
        let to = self.led_to(n.id);
        let mut v = self.files(n, w, all);
        v.retain(|(_, m)| to.iter().all(|(t, port)| self.takes(t, *port, m, all)));
        v
    }

    fn found(&self, n: &Node, list: &'static str, entry: &'a Value) -> Found<'a> {
        Found { entry: Some(entry), family: entry["family"].as_str().unwrap_or("").to_owned(), model: Model { list, name: entry["name"].as_str().unwrap_or("").to_owned(), loader: n.id } }
    }

    /// What a node goes by. `any`: a model wired to it that it has no use for too.
    fn goes(&self, n: &Node, rules: &[Goes], all: &All<'a>, any: bool) -> Option<Found<'a>> {
        let d = def(n.op);
        let known = |f: &Found| f.entry.is_some() || !f.family.is_empty();
        rules.iter().find_map(|r| match r {
            Goes::Named(k) => {
                let name = n.text(k);
                let (list, entry) = self.entry(d.more(k)?.lists, &name).filter(|_| !name.is_empty())?;
                Some(self.found(n, list, entry))
            }
            Goes::First => {
                let (w, m) = d.widgets.iter().filter_map(|w| Some((w, d.more(w.key())?))).find(|(_, m)| !m.lists.is_empty())?;
                if !n.text(m.key).is_empty() {
                    return None;
                }
                let (list, entry) = self.fitting(n, w, all).into_iter().find(|(_, m)| m["error"].is_null())?;
                Some(self.found(n, list, entry))
            }
            Goes::In(port) => {
                let from = self.led_from(n.id, *port)?;
                let gives = &def(from.op).gives;
                let f = if gives.is_empty() { all.get(&from.id).cloned()? } else { self.goes(from, gives, all, any)? };
                Some(f).filter(|f| known(f) && (any || f.entry.is_none_or(|e| self.takes(n, *port, e, all))))
            }
            Goes::Out => self.led_to(n.id).into_iter().find_map(|(t, _)| all.get(&t.id).filter(|f| known(f)).cloned()),
            Goes::Kept => Some(Found { family: n.family(), ..Found::default() }).filter(|f| !f.family.is_empty()),
            Goes::Family(f) => Some(Found { family: (*f).to_owned(), ..Found::default() }),
        })
    }

    /// What every node goes by.
    fn all(&self) -> All<'a> {
        let mut all = All::new();
        let nodes: Vec<&Node> = self.g.nodes.iter().filter(|n| !def(n.op).goes_by.is_empty()).collect();
        // (what one node goes by another tells: round after round, until nothing is new; a ring of them ends too)
        for _ in 0..12 {
            let mut news = false;
            for n in &nodes {
                let f = self.goes(n, &def(n.op).goes_by, &all, false).unwrap_or_default();
                if all.get(&n.id) != Some(&f) {
                    all.insert(n.id, f);
                    news = true;
                }
            }
            if !news {
                break;
            }
        }
        all
    }

    /// The file an empty loader starts with once it goes somewhere, as ComfyUI's loaders start on their list's first: one of the family the
    /// nodes there work with, else of a near one.
    fn filled(&self, all: &All) -> Vec<(u64, &'static str, String)> {
        let mut out = Vec::new();
        for n in &self.g.nodes {
            let d = def(n.op);
            for (w, m) in d.widgets.iter().filter_map(|w| Some((w, d.more(w.key())?))).filter(|(_, m)| m.fill && n.text(m.key).is_empty()) {
                let to = self.led_to(n.id);
                if to.is_empty() {
                    continue;
                }
                let files = self.fitting(n, w, all);
                let of = |m: &Value| m["family"].as_str().unwrap_or("").to_owned();
                let group = |f: &str| self.lib.families[f]["group"].clone();
                let want = to.iter().find_map(|(t, _)| all.get(&t.id).map(|f| f.family.as_str()).filter(|f| !f.is_empty()));
                // (a node for several families, which it starts out as one of: any that goes into it)
                let any = to.iter().any(|(t, _)| def(t.op).goes_by.iter().any(|g| matches!(g, Goes::Family(_))));
                let pick = match want {
                    // (what is of no family goes with any)
                    Some(f) => files.iter().find(|(_, m)| of(m) == f || of(m).is_empty()).or_else(|| files.iter().find(|(_, m)| any || !group(f).is_null() && group(&of(m)) == group(f))),
                    None => files.first(),
                };
                if let Some(name) = pick.and_then(|(_, m)| m["name"].as_str()) {
                    out.push((n.id, m.key, name.to_owned()));
                }
            }
        }
        out
    }

    /// The files named as before (relative to a ComfyUI folder) as the model directories list them.
    fn renamed(&self) -> Vec<(u64, &'static str, Value)> {
        let mut out = Vec::new();
        for n in &self.g.nodes {
            let d = def(n.op);
            for m in d.more.iter().filter(|m| !m.lists.is_empty()) {
                let now = |name: &str| if self.entry(m.lists, name).is_some() { None } else { m.lists.iter().find_map(|l| conn::listed_name(self.models, l, name)) };
                match d.widget(m.key) {
                    Some(W::Loras { .. }) => {
                        let mut rows = n.params.get(m.key).cloned().unwrap_or(Value::Null);
                        let mut any = false;
                        for r in rows.as_array_mut().into_iter().flatten() {
                            if let Some(name) = r[0].as_str().and_then(now) {
                                r[0] = json!(name);
                                any = true;
                            }
                        }
                        if any {
                            out.push((n.id, m.key, rows));
                        }
                    }
                    _ => out.extend(now(&n.text(m.key)).map(|l| (n.id, m.key, json!(l)))),
                }
            }
        }
        out
    }

    /// The choices of an option.
    fn choices(&self, n: &Node, w: &W, all: &All) -> Vec<String> {
        let m = def(n.op).more(w.key());
        let (W::Combo { src, .. } | W::Loras { src, .. }) = w else { return Vec::new() };
        let mut v: Vec<String> = if m.is_some_and(|m| m.auto) { vec![String::new()] } else { vec![] };
        match src {
            Src::Said(_) if m.is_some_and(|m| m.fits) => v.extend(self.fitting(n, w, all).into_iter().filter_map(|(_, m)| m["name"].as_str().map(str::to_owned))),
            Src::Said(e) => v.extend(self.with(n, all, None, |env| {
                let of = |v: &Val| match v.value() {
                    Value::Object(o) => o.get("name").and_then(Value::as_str).unwrap_or("").to_owned(),
                    v => form::num_text(&v),
                };
                e.work_out(env).items().iter().map(of).collect::<Vec<_>>()
            })),
            Src::Fixed(list) => v.extend(list.iter().map(|s| (*s).to_owned())),
            _ => {}
        }
        v
    }

    /// The options whose value has to be one of their choices, where it is not: the first of them.
    fn put_right(&self, all: &All) -> Vec<(u64, &'static str, Value)> {
        let mut out = Vec::new();
        for n in &self.g.nodes {
            let d = def(n.op);
            for m in d.more.iter().filter(|m| !n.widget_wired(m.key)) {
                let (Some(strict), Some(w)) = (m.strict, d.widget(m.key)) else { continue };
                if !self.with(n, all, None, |env| strict.holds(env) && m.show.is_none_or(|e| e.holds(env))) {
                    continue;
                }
                let of = self.choices(n, w, all);
                if let Some(first) = of.first().filter(|_| !of.contains(&n.text(m.key))) {
                    out.push((n.id, m.key, json!(first)));
                }
            }
        }
        out
    }

    /// What of a node does not show, as it is wired (or as `kinds` came in).
    fn lacks(&self, n: &Node, all: &All, kinds: Option<&dyn Fn(usize) -> Option<&'static str>>) -> HashSet<&'static str> {
        let d = def(n.op);
        // (one that lacks something: its wires are all there is to see of it)
        if d.lost.is_some() {
            return d.inputs.iter().chain(&d.outputs).map(|s| s.key).chain(d.widgets.iter().map(W::key)).collect();
        }
        // (the button that shows the advanced options: where there is one to show)
        let rest = |l: &HashSet<&'static str>| d.opens(Opens::Rest).is_some() && d.more.iter().filter(|m| m.advanced).all(|m| l.contains(m.key));
        let rules: Vec<(&'static str, &'static Expr)> = d.inputs.iter().chain(&d.outputs).filter_map(|s| Some((s.key, s.show?))).chain(d.more.iter().filter_map(|m| Some((m.key, m.show?))))
            .chain(d.more.iter().flat_map(|m| m.row).filter_map(|(_, m)| Some((of_row(m.key), m.show?)))).collect();
        if rules.is_empty() && d.opens(Opens::Loras).is_none() {
            return HashSet::new();
        }
        let mut lacks: HashSet<&'static str> = self.with(n, all, kinds, |env| rules.into_iter().filter(|(_, e)| !e.holds(env)).map(|x| x.0).collect());
        if rest(&lacks) {
            lacks.insert(REST);
        }
        // (and what a LoRA has: where there is one, and something)
        if d.opens(Opens::Loras).is_some() && (n.loras().is_empty() || d.more.iter().flat_map(|m| m.row).all(|(_, m)| lacks.contains(of_row(m.key)))) {
            lacks.insert(EACH);
        }
        lacks
    }

    fn told(&self, n: &Node, all: &All) -> Told {
        let d = def(n.op);
        let names: Vec<(&'static str, &[(Expr, &'static str)])> = d.inputs.iter().chain(&d.outputs).map(|s| (s.key, s.names)).chain(d.more.iter().map(|m| (m.key, m.names))).filter(|x| !x.1.is_empty()).collect();
        if names.is_empty() && d.more.iter().all(|m| m.called.is_none() && m.own.is_none() && m.start_by.is_none() && m.auto_is.is_none() && m.link.is_none() && m.url.is_none()) {
            return Told::default();
        }
        self.with(n, all, None, |env| Told {
            names: names.into_iter().filter_map(|(k, of)| Some((k, of.iter().find(|(e, _)| e.holds(env))?.1))).collect(),
            called: d.more.iter().filter_map(|m| m.called.filter(|c| c.0.holds(env)).map(|c| (m.key, &c.1[..]))).collect(),
            auto: d.more.iter().filter_map(|m| Some((m.key, { let v = m.auto_is?.work_out(env).value(); v["name"].as_str().or(v.as_str())?.to_owned() }))).collect(),
            links: d.more.iter().filter_map(|m| {
                // (one written out: where it leads is said by the app, before whatever it calls itself, which may be too long for the button)
                if let Some((url, host)) = m.url.and_then(|u| Some((u, korat_plugin_host::address(u)?))) {
                    return Some((m.key, format!("{host} · {}", crate::i18n::tr(d.widget(m.key)?.label())), url.to_owned()));
                }
                let v = m.link?.work_out(env).value();
                Some((m.key, v["text"].as_str()?.to_owned(), v["url"].as_str().filter(|u| u.starts_with("https://"))?.to_owned()))
            }).collect(),
            own: d.more.iter().filter(|m| m.own.is_some_and(|o| o.0.holds(env))).map(|m| m.key).collect(),
            starts: d.more.iter().filter_map(|m| Some((m.key, m.start_by?.work_out(env).value().as_f64()?))).collect(),
        })
    }
}

// ---------------------------------------------------------------- the graph kept up

/// Works out what each node goes by (its family is kept in `_fam`, with the file) and what of it shows. Whether something changed.
///
/// Asked with every frame the canvas is drawn in: nothing is worked out again while the nodes' values, the wires and the lists of models are
/// what they were when it last changed nothing.
pub fn refresh_families(app: &mut App) -> bool {
    // (what an API node can be asked with goes by the settings too)
    n_api::refresh(app);
    let now = basis(app);
    if app.graph.refreshed == Some(now) {
        return false;
    }
    let changed = refresh(app);
    app.graph.refreshed = Some(now).filter(|b| *b == basis(app));
    changed
}

/// What [`refresh_families`] goes by, as a number.
fn basis(app: &App) -> u64 {
    use std::hash::{BuildHasher, Hash, Hasher};
    let g = &app.graph;
    let nodes = g.nodes.iter().map(|n| (n.id, n.op, n.params.state, n.wired_in, n.wired_out, Arc::as_ptr(&n.lacks) as usize, n.bypassed));
    let mut h = fluent::text::FxBuild::default().build_hasher();
    (app.conn.models.state, g.nodes.len(), std::ptr::from_ref(active()) as usize).hash(&mut h);
    nodes.for_each(|n| n.hash(&mut h));
    g.wires.iter().for_each(|w| (w.from, w.out, w.to, w.port).hash(&mut h));
    g.packs.iter().filter(|p| p.bypassed).for_each(|p| p.id.hash(&mut h));
    g.typing.map(|t| t.0).hash(&mut h);
    h.finish()
}

fn put(app: &mut App, values: Vec<(u64, &'static str, Value)>) -> bool {
    let any = !values.is_empty();
    for (id, key, v) in values {
        if let Some(n) = app.graph.node_mut(id) {
            n.params.insert(key.into(), v);
        }
    }
    any
}

pub(super) fn refresh(app: &mut App) -> bool {
    let was: Vec<(u64, String, Model)> = app.graph.nodes.iter().map(|n| (n.id, n.family(), n.model.clone())).collect();
    app.graph.sync_wired();
    // (while the backend has not said which models it has, a node goes by what it last went by)
    let known = app.conn.models.is_object();
    if known {
        let renamed = Look::of(app).renamed();
        put(app, renamed);
        let look = Look::of(app);
        let filled = look.filled(&look.all()).into_iter().map(|(id, k, v)| (id, k, json!(v))).collect();
        put(app, filled);
        // (one put right can put another out: a model's part follows the model)
        for _ in 0..3 {
            let look = Look::of(app);
            let right = look.put_right(&look.all());
            if !put(app, right) {
                break;
            }
        }
    }
    told_all(app, known);
    // (what an option starts at now can be what another shows by)
    if known && own::refresh(app) {
        told_all(app, known);
    }
    app.graph.nodes.iter().map(|n| (n.id, n.family(), n.model.clone())).ne(was)
}

/// Tells every node what it goes by, and what of it shows.
fn told_all(app: &mut App, known: bool) {
    let look = Look::of(app);
    let all = if known { look.all() } else { kept(app) };
    let typing = app.graph.typing.map(|t| t.0);
    let mut now = Vec::new();
    for n in app.graph.nodes.iter().filter(|n| !matches!(def(n.op).does(), Does::Api(_) | Does::Custom)) {
        let mut lacks = look.lacks(n, &all, None);
        // (nothing goes away under what is being typed)
        if typing == Some(n.id) {
            lacks.retain(|k| n.lacks.contains(k));
        }
        let found = all.get(&n.id).filter(|_| known);
        now.push((n.id, lacks, look.told(n, &all), found.map(|f| f.family.clone()), found.map(|f| f.model.clone()).unwrap_or_default()));
    }
    for (id, lacks, told, family, model) in now {
        let Some(n) = app.graph.node_mut(id) else { continue };
        if *n.lacks != lacks {
            n.lacks = Arc::new(lacks);
        }
        if *n.told != told {
            n.told = Arc::new(told);
        }
        if known {
            n.model = model;
        }
        if let Some(f) = family.filter(|f| n.family() != *f) {
            n.params.insert(FAM_KEY.into(), json!(f));
        }
    }
}

/// Works out what shows of the nodes of a graph that is not the one in use (as far as is known here of its models).
pub(super) fn look_at(app: &App, g: &mut Graph) {
    g.sync_wired();
    let look = Look::at(app, g);
    let all = if app.conn.models.is_object() { look.all() } else { g.nodes.iter().map(|n| (n.id, Found { family: n.family(), ..Found::default() })).collect() };
    let lacks: Vec<HashSet<&'static str>> = g.nodes.iter().map(|n| if matches!(def(n.op).does(), Does::Api(_) | Does::Custom) { HashSet::new() } else { look.lacks(n, &all, None) }).collect();
    for (n, l) in g.nodes.iter_mut().zip(lacks) {
        n.lacks = Arc::new(l);
    }
}

// ---------------------------------------------------------------- asked of one node

/// What all go by, from what the last refresh kept.
fn kept(app: &App) -> All<'_> {
    app.graph.nodes.iter().map(|n| (n.id, Found { entry: model_of(app, n), model: n.model.clone(), family: n.family() })).collect()
}

/// The entry of the model a node goes by.
pub fn model_of<'a>(app: &'a App, n: &Node) -> Option<&'a Value> {
    if n.model.name.is_empty() { None } else { conn::model_entry(&app.conn.models, n.model.list, &n.model.name) }
}

/// The choices of an option that the library gives.
pub(super) fn said(app: &App, n: &Node, key: &str) -> Vec<String> {
    let Some(w) = def(n.op).widget(key) else { return Vec::new() };
    Look::of(app).choices(n, w, &kept(app))
}

/// The entry of a file an option offers or names, and its list.
pub fn file_of<'a>(app: &'a App, n: &Node, key: &str, name: &str) -> Option<(&'static str, &'a Value)> {
    Look::of(app).entry(def(n.op).more(key)?.lists, name)
}

/// The option of a loader that takes a file: the one that offers it, else the first that can name one of its list.
pub fn option_for(app: &App, id: u64, list: &str, file: &str) -> Option<&'static str> {
    let n = app.graph.node(id)?;
    let d = def(n.op);
    let of: Vec<&More> = d.more.iter().filter(|m| m.lists.contains(&list)).collect();
    of.iter().find(|m| said(app, n, m.key).iter().any(|f| f == file)).or(of.first()).map(|m| m.key)
}

/// What a node does not show, going by what came into it in a run.
pub(super) fn lacks_with(app: &App, n: &Node, ins: &[Option<Data>]) -> HashSet<&'static str> {
    let kinds = |p: usize| ins.get(p)?.as_ref().map(|d| d.ty().key());
    Look::of(app).lacks(n, &kept(app), Some(&kinds))
}

/// Why a node cannot run as it is, by the library's rules.
pub fn refused(app: &App, n: &Node, ins: &[Option<Data>]) -> Option<String> {
    let d = def(n.op);
    if let Some(why) = d.lost {
        return Some(why.into());
    }
    if let Some(why) = crate::plugins::off(app, d.key) {
        return Some(why);
    }
    let (look, mut all) = (Look::of(app), kept(app));
    let kinds = |p: usize| ins.get(p)?.as_ref().map(|d| d.ty().key());
    let lacks = look.lacks(n, &all, Some(&kinds));
    // (a model it has no use for: the rules say so)
    if let Some(f) = look.goes(n, &d.goes_by, &all, true).filter(|f| f.entry.is_some()) {
        all.insert(n.id, f);
    }
    look.with(n, &all, Some(&kinds), |env| {
        if let Some((_, say)) = d.refuse.iter().find(|(e, _)| e.holds(env)) {
            return Some(filled_in(say, env));
        }
        let unread = d.inputs.iter().enumerate().find(|(p, s)| s.insist && lacks.contains(s.key) && matches!(ins.get(*p), Some(Some(_))))?;
        let of = env.f.and_then(|f| f["name"].as_str()).or_else(|| env.m.and_then(|m| m["name"].as_str())).unwrap_or("这个模型");
        Some(format!("{} 没有「{}」这个输入：断开它，或者换一个有的模型", crate::i18n::tr(of), name_of(n, unread.1)))
    })
}

/// A text with the values of the expressions in it (`{m.name}`).
fn filled_in(s: &str, env: &Env) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some((before, (inside, after))) = rest.split_once('{').and_then(|(b, r)| Some((b, r.split_once('}')?))) {
        out.push_str(before);
        out.push_str(&Expr::read(inside).map(|e| form::num_text(&e.work_out(env).value())).unwrap_or_default());
        rest = after;
    }
    out + rest
}

/// What a slot of a node is called now.
pub fn name_of(n: &Node, s: &SlotDef) -> &'static str {
    n.told.names.get(s.key).copied().unwrap_or(s.name)
}

/// What an option of a node is called now.
pub fn label_of(n: &Node, w: &W) -> &'static str {
    n.told.names.get(w.key()).copied().unwrap_or(w.label())
}
