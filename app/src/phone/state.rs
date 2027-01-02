//! What the interface is told of the app: pieces with a name each, told again when they are not what they were. A piece is small, and what is large and
//! seldom looked at (lists of files, choices, the media models) is asked for (`acts`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::app::{App, Instance, Job};
use crate::conn::{Link, Mode};
use crate::graph::{self, Finished, Graph, Node, State, Ty, def};
use crate::phone::tr;
use crate::ui::flow::touch;

/// A second of the clock, for something that began so long ago: worked out once, as it would come out a little different every time.
fn since(what: (u64, u64), ago: std::time::Duration) -> f64 {
    thread_local!(static BEGAN: RefCell<HashMap<(u64, u64), f64>> = RefCell::default());
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    BEGAN.with(|b| {
        let mut b = b.borrow_mut();
        if b.len() > 200 {
            b.clear();
        }
        *b.entry(what).or_insert(now - ago.as_secs_f64())
    })
}

pub fn pieces(app: &App) -> Vec<(String, Value)> {
    let mut all = vec![("app".to_owned(), of_app(app)), ("link".to_owned(), link(app)), ("instances".to_owned(), app.saved.instances.iter().map(|i| instance(app, i)).collect()), ("queue".to_owned(), queue(app))];
    // (what is being set, while it is)
    if app.draft.is_some() {
        all.push(("setup".to_owned(), super::acts::setup(app)));
    }
    all.push(("plugins".into(), super::plugins::state(app)));
    all.extend(super::keys::watched(app));
    if app.open.is_some() {
        all.push(("tabs".to_owned(), tabs(app)));
        all.push(("canvas".to_owned(), canvas(app)));
        // (one thing chosen: all of it, for its panel)
        all.push(("node".to_owned(), match app.graph.sel.as_slice() {
            [id] => touch::told_of(app, *id),
            _ => Value::Null,
        }));
    }
    all
}

fn of_app(app: &App) -> Value {
    json!({
        "open": app.open, "theme": app.saved.theme, "lang": app.saved.lang, "speaks": crate::i18n::lang().code(), "version": env!("CARGO_PKG_VERSION"),
        "snap": app.saved.grid_snap, "library": graph::library::active().id, "workflows": crate::library::state(), "files": crate::outputs::generation(), "colours": app.saved.colours,
    })
}

fn link(app: &App) -> Value {
    let c = &app.conn;
    let (how, words) = match &c.link {
        Link::Idle => ("idle", ""),
        Link::Connecting => ("connecting", ""),
        Link::Online => ("online", ""),
        Link::NeedsSetup(e) => ("setup", e.as_str()),
        Link::Down(e) => ("down", e.as_str()),
    };
    json!({"how": how, "words": tr(words), "version": c.backend_version, "log": c.log, "models": c.models.state, "reading": c.models_busy})
}

fn instance(app: &App, i: &Instance) -> Value {
    let c = &i.conn;
    json!({
        "id": i.id, "name": i.name, "mode": match c.mode { Mode::Ssh => "ssh", Mode::Local => "local", Mode::NoEngine => "none" }, "machine": tr(&c.machine()), "host": c.host, "own": c.name,
        "home": c.home, "args": c.args, "options": crate::options::each(&c.args), "dirs": i.model_dirs, "open": app.open == Some(i.id),
        "tabs": i.tabs.iter().map(|t| json!({"id": t.id, "title": t.title, "saved": t.saved})).collect::<Vec<_>>(), "tab": i.active_tab, "closed": i.closed.len(),
    })
}

fn graph_of(app: &App, tab: u64) -> Option<&Graph> {
    if app.graph.tab == tab { Some(&app.graph) } else { app.parked.get(&tab) }
}

fn tabs(app: &App) -> Value {
    let all: Vec<Value> = crate::instances::tabs(app).into_iter().map(|(t, runs, waits)| json!({"id": t.id, "title": t.title, "saved": t.saved, "changed": crate::library::changed(app, &t), "runs": runs, "waits": waits})).collect();
    json!({"all": all, "on": app.graph.tab})
}

fn canvas(app: &App) -> Value {
    let g = &app.graph;
    let trail: Vec<Value> = g.trail().into_iter().map(|id| json!({"id": id, "name": g.pack(id).map(|p| p.name()).unwrap_or_default()})).collect();
    let waits = touch::waits(app).then(|| match g.drag {
        graph::Drag::Wire { from: Some(s), .. } => slot(g, s, true),
        graph::Drag::Wire { to: Some(s), .. } => slot(g, s, false),
        _ => Value::Null,
    });
    json!({
        "tab": g.tab, "empty": g.nodes.is_empty() && g.packs.is_empty(), "fresh": g.fresh, "undo": g.history.can_undo(), "redo": g.history.can_redo(), "trail": trail, "waits": waits,
        "chosen": touch::chosen(app), "batch": g.batch, "ends": g.nodes.iter().any(|n| def(n.op).output_node && !g.is_bypassed(n.id)),
    })
}

fn slot(g: &Graph, (id, k): (u64, usize), out: bool) -> Value {
    let Some(n) = g.node(id) else { return Value::Null };
    let color = if out { g.out_ty((id, k)) } else { g.in_ty((id, k)) }.map(|t| crate::phone::color(crate::ui::flow::ty_color(t)));
    json!({"node": id, "k": k, "out": out, "title": tr(&n.name()), "slot": touch::slot_name(g, n, k, out), "color": color})
}

/// What a file is, in the interface's kinds.
pub fn kind_of(path: &Path) -> &'static str {
    match crate::outputs::played(path).or_else(|| if crate::app::is_image(path) { Some(Ty::Image) } else { crate::outputs::kind_of_file(path) }) {
        Some(t) => t.key(),
        None if path.extension().and_then(|e| e.to_str()).is_some_and(|e| crate::outputs::is_picture(&e.to_ascii_lowercase())) => "image",
        None => "file",
    }
}

fn job(id: u64, j: &Job) -> Value {
    let kind = match (&j.kind, j.video, &j.file) {
        (Some(t), ..) => t.key(),
        (None, true, _) => "video",
        (None, false, Some(f)) => kind_of(f),
        _ => "image",
    };
    json!({"job": id, "file": j.file, "kind": kind, "size": j.natural, "pic": j.preview.or(j.image).map(|p| p.id.0)})
}

/// Something a node shows.
pub fn made(app: &App, id: u64) -> Option<Value> {
    app.jobs.get(&id).map(|j| job(id, j))
}

fn finished(f: &Finished) -> Value {
    let files: Vec<Value> = f.made.iter().map(|p| json!({"file": p, "kind": kind_of(p)})).collect();
    json!({"words": tr(&f.words), "ok": f.ok, "stopped": f.stopped, "made": files, "wrong": f.wrong.as_ref().map(|w| json!({"node": w.node, "name": tr(&w.name), "why": tr(&w.why)})), "ended": f.ended})
}

/// The runs of all of the open instance's workflows: what runs, what waits, what ended (the last first).
fn queue(app: &App) -> Value {
    let (mut runs, mut waits, mut over) = (Vec::new(), Vec::new(), Vec::new());
    for t in app.current().into_iter().flat_map(|i| &i.tabs) {
        let Some(g) = graph_of(app, t.id) else { continue };
        let label = |l: &str| if l == "全部" { None } else { Some(tr(l).to_string()) };
        if let Some(r) = &g.run {
            // (the one that works: a decoder's turn has come while its sampler still makes what it decodes)
            let n = g.nodes.iter().find(|n| n.state == State::Running).or_else(|| g.node(*r.order.get(r.at)?));
            let j = n.and_then(|n| n.job).and_then(|j| Some((j, app.jobs.get(&j)?)));
            runs.push(json!({
                "tab": t.id, "title": t.title, "no": r.no, "label": label(&r.label), "node": n.map(|n| tr(&n.name()).to_string()), "id": n.map(|n| n.id), "at": r.at, "of": r.order.len(),
                "step": j.filter(|(_, j)| j.total > 0).map(|(_, j)| (j.step, j.total)), "since": since((t.id, r.no), r.started.elapsed()),
                // (a step's picture, while there is one: else the last there was of this run)
                "pic": j.filter(|(_, j)| j.preview.is_some()).map(|(id, j)| job(id, j)), "part": part(g, r, app),
            }));
        }
        waits.extend(g.queue.iter().map(|q| json!({"tab": t.id, "title": t.title, "no": q.no, "label": label(&q.label)})));
        over.extend(g.done.iter().map(|d| {
            let mut v = finished(d);
            (v["tab"], v["title"], v["no"], v["label"]) = (json!(t.id), json!(t.title), json!(d.no), json!(label(&d.label)));
            v
        }));
    }
    over.sort_by_key(|d| std::cmp::Reverse(d["ended"].as_u64()));
    super::AT_WORK.store(!runs.is_empty() || !waits.is_empty(), std::sync::atomic::Ordering::Relaxed);
    json!({"runs": runs, "waits": waits, "over": over})
}

/// How much of a run is done, 0 to 1. What works by steps, or waits for a provider, is most of it; the one at work counts by its steps.
fn part(g: &Graph, r: &graph::Run, app: &App) -> f64 {
    let weight = |n: &Node| {
        let d = def(n.op);
        if matches!(d.does(), graph::Does::Api(_)) || d.widgets.iter().any(|w| w.key() == "steps") { 16.0 } else { 1.0 }
    };
    let steps = |n: &Node| {
        let j = app.jobs.get(&n.job?).filter(|j| j.total > 0)?;
        let (done, all) = (n.progress.0 as f64, n.progress.1.max(1) as f64);
        Some((done + j.step as f64 / j.total as f64) / all)
    };
    let (mut done, mut all) = (0.0, 0.0);
    for n in r.order.iter().filter_map(|id| g.node(*id)) {
        let w = weight(n);
        all += w;
        done += w * match n.state {
            State::Done | State::Cached => 1.0,
            State::Running => steps(n).unwrap_or(0.0).clamp(0.0, 1.0),
            _ => 0.0,
        };
    }
    if all > 0.0 { done / all } else { 0.0 }
}
