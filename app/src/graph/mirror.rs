//! A workflow in two places (`korat-web`): the page has it on its canvas, the server runs it. The server's `App` takes the workflow as the
//! page writes it ([`adopt`]), and tells how its runs go ([`state`]): what each node is doing, what it made, what is queued. The page puts that on
//! its own nodes ([`take`]) and never runs anything itself.

use base64_simd::STANDARD;

use super::*;
use crate::app::Job;

/// A file of a node's, for the page: where it is and what it is shown as.
fn file_of_job(j: &Job) -> Option<Value> {
    let file = j.file.as_ref()?;
    Some(json!({"file": file, "video": j.video, "kind": j.kind.map(|t| t.key())}))
}

fn outs_told(n: &Node) -> Value {
    let one = |d: &Option<Data>| match d {
        None => Value::Null,
        Some(d) => {
            let ty = d.ty().key();
            match d {
                Data::Number(v) => json!({"ty": ty, "numbers": v}),
                Data::Bool(v) => json!({"ty": ty, "bools": v}),
                // (their first lines are shown where a wire brings them in)
                Data::Text(v) => json!({"ty": ty, "texts": v.iter().map(|t| t.lines().next().unwrap_or("").chars().take(200).collect::<String>()).collect::<Vec<_>>()}),
                Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => json!({"ty": ty, "files": v.iter().map(|(p, h)| json!([p, h.to_string()])).collect::<Vec<_>>()}),
                Data::Image(v) | Data::Mask(v) => json!({"ty": ty, "sizes": v.iter().map(|p| [p.w, p.h]).collect::<Vec<_>>()}),
                Data::Held(..) => json!({"ty": ty}),
            }
        }
    };
    Value::Array(n.outs.iter().map(one).collect())
}

/// How the tab in view (of this `App`) stands, in pieces by their names: `n:<node>`, `j:<job under way>`, `run`, `queue`, `done`.
pub fn state(app: &App) -> BTreeMap<String, Value> {
    let g = &app.graph;
    let mut all = BTreeMap::new();
    for n in &g.nodes {
        let state = match &n.state {
            State::Idle => "idle",
            State::Waiting => "waiting",
            State::Running => "running",
            State::Done => "done",
            State::Cached => "cached",
            State::Failed(_) => "failed",
        };
        let shown: Vec<Value> = n.shown.iter().filter_map(|j| file_of_job(app.jobs.get(j)?)).collect();
        // (a node nothing ever happened to is not spoken of)
        if n.state == State::Idle && n.outs.is_empty() && shown.is_empty() && n.texts.is_empty() && n.job.is_none() {
            continue;
        }
        let mut v = json!({"state": state, "ms": n.ms, "progress": [n.progress.0, n.progress.1], "outs": outs_told(n), "shown": shown, "texts": n.texts, "pending": n.pending.len()});
        if let State::Failed(why) = &n.state {
            v["why"] = json!(why);
        }
        if let Some(j) = n.job {
            v["job"] = json!(j);
        }
        if let Some(s) = &n.said {
            v["said"] = (**s).clone();
        }
        all.insert(format!("n:{}", n.id), v);
        if let Some((id, j)) = n.job.and_then(|id| Some((id, app.jobs.get(&id)?))) {
            all.insert(format!("j:{id}"), json!({"state": j.state, "stage": j.stage, "step": j.step, "total": j.total, "ms": j.ms, "seen": j.seen.as_ref().map(|b| b.0)}));
        }
    }
    if let Some(r) = &g.run {
        all.insert("run".into(), json!({"no": r.no, "label": r.label, "order": r.order, "at": r.at, "made": r.made}));
    }
    if !g.queue.is_empty() {
        all.insert("queue".into(), g.queue.iter().map(|q| json!({"no": q.no, "label": q.label, "count": q.order.len()})).collect());
    }
    if !g.done.is_empty() {
        all.insert("done".into(), g.done.iter().map(|d| json!({"no": d.no, "label": d.label, "words": d.words, "ok": d.ok, "stopped": d.stopped, "made": d.made, "ended": d.ended, "wrong": d.wrong.as_ref().map(|w| json!({"node": w.node, "name": w.name, "why": w.why}))})).collect());
    }
    all
}

/// The picture a step of job `id` left, for the page: which it is (`seen` of the job), and the picture.
pub fn seen(app: &App, id: u64) -> Option<(u64, String)> {
    let (no, bytes) = app.jobs.get(&id)?.seen.as_ref()?;
    Some((*no, STANDARD.encode_to_string(&**bytes)))
}

// ---------------------------------------------------------------- the server's side

/// Takes the workflow of tab `tab` as the page has it now. A node that is still there keeps what it made, and what runs goes on.
pub fn adopt(app: &mut App, tab: u64, bytes: &[u8]) -> Result<(), String> {
    let Some(instance) = app.open else { return Err("no instance is open".into()) };
    let new = file::nodes_of(bytes, instance, tab)?;
    if app.graph.tab != tab && !app.parked.contains_key(&tab) {
        app.parked.insert(tab, Graph::new(tab, instance));
    }
    app.in_tab(tab, |app| {
        let (now, loads) = new;
        let keep: HashMap<u64, Op> = now.nodes.iter().map(|n| (n.id, n.op)).collect();
        let gone: Vec<u64> = app.graph.nodes.iter().filter(|n| keep.get(&n.id).is_none_or(|op| *op != n.op && !shapes::alike(n.op, *op))).map(|n| n.id).collect();
        for id in gone {
            drop_node(app, id);
        }
        let mut order = Vec::with_capacity(now.nodes.len());
        for n in now.nodes {
            order.push(n.id);
            match app.graph.node_mut(n.id) {
                Some(old) => {
                    n_custom::turn(old, n.op);
                    if old.params != n.params {
                        old.params = n.params;
                    }
                    (old.x, old.y, old.w, old.h, old.title, old.layout, old.pack, old.collapsed, old.bypassed) = (n.x, n.y, n.w, n.h, n.title, n.layout, n.pack, n.collapsed, n.bypassed);
                }
                None => app.graph.nodes.push(n),
            }
        }
        let place: HashMap<u64, usize> = order.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        app.graph.nodes.sort_by_key(|n| place.get(&n.id).copied().unwrap_or(usize::MAX));
        let g = &mut app.graph;
        (g.packs, g.groups) = (now.packs, now.groups);
        g.next = g.next.max(now.next);
        g.connect_all(now.wires);
        g.refreshed = None;
        g.loaded = true;
        for (id, file, mask) in loads {
            read_picture(app, id, file, mask);
        }
        refresh_families(app);
    });
    Ok(())
}

/// Reads the picture of a Load Image and the mask painted on it, when they are others than it has.
fn read_picture(app: &mut App, id: u64, file: String, mask: Option<String>) {
    let mark = format!("{file}|{}", mask.as_deref().unwrap_or(""));
    let Some(n) = app.graph.node_mut(id) else { return };
    if n.read_as == mark {
        return;
    }
    n.read_as.clone_from(&mark);
    if file.is_empty() {
        n.images.clear();
        n.reading = false;
        return;
    }
    n.reading = true;
    let (path, inputs, tab) = (input_path(app, &file), app.inputs_dir(), app.graph.tab);
    app.spawn(move |task| {
        let read = std::fs::read(&path).ok().and_then(|bytes| Some((pics::texture(&bytes, pics::FULL).ok()?, bytes)));
        let mask = mask.map(|m| inputs.join(crate::app::safe_name(&m))).and_then(|p| std::fs::read(p).ok()).and_then(|b| image::load_from_memory(&b).ok()).map(|i| i.to_luma8());
        task.post(move |app| {
            app.in_tab(tab, move |app| {
                let Some(n) = app.graph.node_mut(id).filter(|n| n.read_as == mark) else {
                    if let Some(((pic, _), _)) = read {
                        pic.release();
                    }
                    return;
                };
                let old = std::mem::take(&mut n.images);
                if let Some(((pic, natural), bytes)) = read {
                    let mask = mask.map(|m| {
                        let (w, h) = m.dimensions();
                        Paint::new(w, h, m.into_raw(), Some(pic))
                    });
                    n.images = vec![Loaded { input: InImage::new(file.clone(), Arc::new(bytes), natural, Some(pic)), file, mask }];
                }
                for l in old {
                    l.input.release();
                    if let Some(m) = l.mask {
                        m.release();
                    }
                }
                run::read_in(app, id);
            });
        });
    });
}

/// Queues a run of the tab in view, as the page asked for it.
pub fn run_as_asked(app: &mut App, targets: &[u64], force: Option<u64>) {
    run::enqueue_to(app, targets, force, 1);
}

// ---------------------------------------------------------------- the page's side

/// The page's number for a job of the server's: not one of its own.
fn number(theirs: u64) -> u64 {
    theirs | 1 << 60
}

/// Puts pieces of the server's state of a tab ([`state`]; null: gone) on the tab in view.
pub fn take(app: &mut App, pieces: &serde_json::Map<String, Value>) {
    let mut changed = false;
    for (k, v) in pieces {
        match k.split_once(':') {
            Some(("j", id)) => job(app, id.parse().unwrap_or(0), v),
            Some(("n", id)) => changed |= node(app, id.parse().unwrap_or(0), v),
            _ => whole(app, k, v),
        }
    }
    // (what it shows is in the workflow's file, for the next time it is opened)
    if changed {
        save_auto(app);
    }
    repaint();
}

/// The picture a step left.
pub fn take_seen(app: &mut App, theirs: u64, pic: Pic) {
    match app.jobs.get_mut(&number(theirs)) {
        Some(j) => {
            if let Some(old) = j.preview.replace(pic) {
                old.release();
            }
        }
        None => pic.release(),
    }
    repaint();
}

/// The size a job's last picture is drawn at, for the next one.
pub fn seen_size(app: &App, theirs: u64) -> Option<(u32, u32)> {
    app.jobs.get(&number(theirs))?.preview.and_then(|p| pics::shown_size(p, pics::Spot::Node))
}

fn whole(app: &mut App, what: &str, v: &Value) {
    let word = |v: &Value, k: &str| v[k].as_str().unwrap_or("").to_owned();
    let no = |v: &Value| v["no"].as_u64().unwrap_or(0);
    let g = &mut app.graph;
    let list = v.as_array().map(Vec::as_slice).unwrap_or_default();
    match what {
        "run" if v.is_null() => g.run = None,
        "run" => {
            let started = g.run.as_ref().filter(|r| r.no == no(v)).map_or_else(Instant::now, |r| r.started);
            let order = v["order"].as_array().into_iter().flatten().filter_map(Value::as_u64).collect();
            let at = v["at"].as_u64().unwrap_or(0) as usize;
            g.run = Some(Run { no: no(v), label: word(v, "label"), order, snap: HashMap::new(), force: HashSet::new(), at, wait: Wait::Work, switches: 0, started, made: v["made"].as_u64().unwrap_or(0) as usize, deferred: HashSet::new(), tool: None, origin: None });
        }
        "queue" => {
            g.queue = list.iter().map(|q| Queued { no: no(q), label: word(q, "label"), order: vec![0; q["count"].as_u64().unwrap_or(0) as usize], snap: HashMap::new(), force: HashSet::new(), tool: None, origin: None }).collect();
        }
        "done" => {
            let wrong = |w: &Value| w.is_object().then(|| Wrong { node: w["node"].as_u64().unwrap_or(0), name: word(w, "name"), why: word(w, "why") });
            let made = |d: &Value| d["made"].as_array().into_iter().flatten().filter_map(|f| f.as_str().map(PathBuf::from)).collect();
            g.done = list.iter().map(|d| Finished { no: no(d), label: word(d, "label"), words: word(d, "words"), ok: d["ok"] == true, stopped: d["stopped"] == true, made: made(d), wrong: wrong(&d["wrong"]), ended: d["ended"].as_u64().unwrap_or(0) }).collect();
        }
        _ => {}
    }
}

fn job(app: &mut App, theirs: u64, v: &Value) {
    let id = number(theirs);
    if v.is_null() {
        release_shown(app, Some(id));
        return;
    }
    let j = app.jobs.entry(id).or_default();
    let word = |k: &str| v[k].as_str().unwrap_or("").to_owned();
    (j.state, j.stage) = (word("state"), word("stage"));
    (j.step, j.total, j.ms) = (v["step"].as_u64().unwrap_or(0), v["total"].as_u64().unwrap_or(0), v["ms"].as_f64().unwrap_or(0.0));
}

fn outs_taken(v: &Value) -> Vec<Option<Data>> {
    let one = |v: &Value| -> Option<Data> {
        let ty = Ty::of_key(v["ty"].as_str()?)?;
        let list = |k: &str| v[k].as_array().map(Vec::as_slice).unwrap_or_default();
        // (its pixels stay on the server)
        let sizes = || list("sizes").iter().map(|s| Px { w: s[0].as_u64().unwrap_or(0) as u32, h: s[1].as_u64().unwrap_or(0) as u32, px: Arc::default(), hash: 0, light: None }).collect();
        let files = || list("files").iter().filter_map(|f| Some((PathBuf::from(f[0].as_str()?), f[1].as_str()?.parse().ok()?))).collect();
        Some(match ty {
            Ty::Number => Data::Number(list("numbers").iter().filter_map(Value::as_f64).collect()),
            Ty::Bool => Data::Bool(list("bools").iter().filter_map(Value::as_bool).collect()),
            Ty::Text => Data::Text(list("texts").iter().filter_map(|t| t.as_str().map(str::to_owned)).collect()),
            Ty::Video => Data::Video(files()),
            Ty::Audio => Data::Audio(files()),
            Ty::Image => Data::Image(sizes()),
            Ty::Mask => Data::Mask(sizes()),
            t if t.is_files() => Data::Files(t, files()),
            _ => return None,
        })
    };
    v.as_array().into_iter().flatten().map(one).collect()
}

/// Whether the node shows something else now, or is about to.
fn node(app: &mut App, id: u64, v: &Value) -> bool {
    let job = v["job"].as_u64().map(number);
    let Some(n) = app.graph.node_mut(id) else { return false };
    n.state = match v["state"].as_str().unwrap_or("idle") {
        "waiting" => State::Waiting,
        "running" => State::Running,
        "done" => State::Done,
        "cached" => State::Cached,
        "failed" => State::Failed(v["why"].as_str().unwrap_or("").to_owned()),
        _ => State::Idle,
    };
    n.ms = v["ms"].as_u64();
    n.progress = (v["progress"][0].as_u64().unwrap_or(0) as usize, v["progress"][1].as_u64().unwrap_or(0) as usize);
    n.outs = outs_taken(&v["outs"]);
    n.made_from = u64::from(!n.outs.is_empty());
    n.job = job;
    n.pending = job.into_iter().take(v["pending"].as_u64().unwrap_or(0) as usize).collect();
    n.said = (!v["said"].is_null()).then(|| Arc::new(v["said"].clone()));
    let texts: Vec<String> = v["texts"].as_array().into_iter().flatten().filter_map(|t| t.as_str().map(str::to_owned)).collect();
    let words = n.texts != texts;
    n.texts = texts;
    show(app, id, &v["shown"]) || words
}

/// Shows the files the server says a node shows: once they are here, all together. The ones it shows already stay.
fn show(app: &mut App, id: u64, files: &Value) -> bool {
    let want: Vec<(PathBuf, bool, Option<Ty>)> = files.as_array().into_iter().flatten().filter_map(|f| Some((PathBuf::from(f["file"].as_str()?), f["video"] == true, f["kind"].as_str().and_then(Ty::of_key)))).collect();
    let paths: Vec<PathBuf> = want.iter().map(|w| w.0.clone()).collect();
    let Some(n) = app.graph.node_mut(id) else { return false };
    let has: Vec<PathBuf> = n.shown.iter().filter_map(|j| app.jobs.get(j)?.file.clone()).collect();
    n.coming.clone_from(&paths);
    if has == paths {
        return false;
    }
    let tab = app.graph.tab;
    app.spawn(move |task| {
        let made: Vec<Job> = want
            .into_iter()
            .filter_map(|(path, video, kind)| {
                let file = Some(path.clone());
                if video || kind.is_some() {
                    return Some(Job { state: "done".into(), video, kind, file, ..Job::default() });
                }
                let bytes = std::fs::read(&path).ok()?;
                let (pic, natural) = pics::texture(&bytes, pics::FULL).ok()?;
                Some(Job { state: "done".into(), image: Some(pic), natural: Some(natural), bytes: Some(Arc::new(bytes)), file, ..Job::default() })
            })
            .collect();
        task.post(move |app| {
            app.in_tab(tab, move |app| {
                // (something else by now)
                if !app.graph.node(id).is_some_and(|n| n.coming == paths) {
                    made.into_iter().for_each(release_job);
                    return;
                }
                let new: Vec<u64> = made
                    .into_iter()
                    .map(|j| {
                        let k = app.next_key();
                        app.jobs.insert(k, j);
                        k
                    })
                    .collect();
                let old = app.graph.node_mut(id).map(|n| std::mem::replace(&mut n.shown, new)).unwrap_or_default();
                for j in old {
                    release_shown(app, Some(j));
                }
                save_auto(app);
                repaint();
            });
        });
    });
    true
}

/// A run asked for on the page: the workflow as it is goes to the server with it, then each seed whose dice is on is drawn anew.
#[cfg(target_family = "wasm")]
pub fn ask_for(app: &mut App, targets: &[u64], force: Option<u64>, count: u32) {
    if let Some(e) = &app.graph.editor {
        let id = e.node;
        close_editor(app);
        app.graph.select(id);
    }
    refresh_families(app);
    for _ in 0..count.max(1) {
        let order = app.graph.order_to(targets);
        if order.is_empty() {
            app.graph.note = Some("没有输出节点：加一个「预览」或「保存」".into());
            repaint();
            return;
        }
        let Some((bytes, masks)) = file::file_bytes(app, true) else { return };
        crate::web::ask_run(app, bytes, masks, targets, force);
        for id in &order {
            if let Some(n) = app.graph.node_mut(*id)
                && n.num("seed").is_some()
                && n.seed_random()
            {
                n.params.insert("seed".into(), json!(new_seed(n.op)));
            }
        }
    }
    app.graph.note = None;
    save_auto(app);
    repaint();
}
