//! Queueing and running: a run makes its nodes one after another; local nodes on a thread here; the generation nodes
//! at once (they hand on pieces of the backend's graph, see `remote`); a node that makes pictures or a video (VAE Decode,
//! Kandinsky Upscale, the video nodes) as one backend request: its piece, run node by node there. Every callback goes to
//! its own tab ([`App::in_tab`]), wherever the user is looking meanwhile.

use std::sync::atomic::Ordering;

use serde_json::Map;

use super::local::{Dirs, LocalOut, Own, Shown, run_local};
use super::*;
use crate::conn::Link;

enum Step {
    Next,
    /// The order changed under the node at hand (a switch's branch put in before it): go on from where it is.
    Again,
    Wait(Wait),
    Stop(String),
}

/// Queues runs of what `target` needs (everything leading to an output node for `None`), `count` of them; the
/// widgets are taken as they are now, then each seed whose dice is on is drawn anew.
pub fn enqueue(app: &mut App, target: Option<u64>, force: Option<u64>, count: u32) {
    if let Some(e) = &app.graph.editor {
        let id = e.node;
        close_editor(app);
        app.graph.select(id);
    }
    refresh_families(app);
    for _ in 0..count.max(1) {
        let order = app.graph.order(target);
        if order.is_empty() {
            app.graph.note = Some("没有输出节点：加一个解码器或「输出」".into());
            repaint();
            return;
        }
        let snap: HashMap<u64, Snap> = order.iter().filter_map(|id| app.graph.node(*id)).map(|n| (n.id, Snap { params: n.params.clone(), layout: n.layout.clone() })).collect();
        app.graph.next_run += 1;
        let label = target.and_then(|t| app.graph.node(t)).map(|n| format!("到「{}」", n.name())).unwrap_or_else(|| "全部".into());
        app.graph.queue.push_back(Queued { no: app.graph.next_run, label, order: order.clone(), snap, force: force.into_iter().collect() });
        for id in &order {
            if let Some(n) = app.graph.node_mut(*id)
                && n.num("seed").is_some()
                && n.seed_random()
            {
                n.params.insert("seed".into(), json!(fastrand::u64(0..1u64 << 48) as f64));
            }
        }
    }
    app.graph.note = None;
    save_auto(app);
    start_next(app);
    if app.graph.run.is_none() && !app.graph.queue.is_empty() {
        app.graph.note = Some("排上了：这个实例的另一个标签页正在运行，它做完就轮到这里".into());
    }
    repaint();
}

/// The tab of the instance whose run is under way.
pub fn running_tab(app: &App) -> Option<u64> {
    if app.graph.run.is_some() {
        return Some(app.graph.tab);
    }
    app.parked.iter().find(|(_, g)| g.run.is_some()).map(|(t, _)| *t)
}

fn start_next(app: &mut App) {
    if app.graph.run.is_some() || running_tab(app).is_some() {
        return;
    }
    let Some(q) = app.graph.queue.pop_front() else {
        return;
    };
    for id in &q.order {
        if let Some(n) = app.graph.node_mut(*id) {
            n.state = State::Waiting;
        }
    }
    // (as ComfyUI checks a prompt before it runs any of it: a required input with no wire stops the run at once)
    let missing = q.order.iter().find_map(|id| app.graph.node(*id).and_then(|n| missing_input(&app.graph, n).map(|e| (*id, e))));
    let deferred = deferred_of(&app.graph, &q.order);
    app.graph.run = Some(Run { no: q.no, label: q.label, order: q.order, snap: q.snap, force: q.force, at: 0, wait: Wait::None, switches: 0, started: Instant::now(), made: 0, deferred });
    if let Some((id, e)) = missing {
        fail(app, id, e);
        return;
    }
    advance(app);
}

/// The nodes of an order that only switches' branches need: what the order's ends need through inputs that are not a
/// switch's lazy ones is made in any case, the rest only once a switch picks it.
fn deferred_of(g: &Graph, order: &[u64]) -> HashSet<u64> {
    let set: HashSet<u64> = order.iter().copied().collect();
    let mut eager = HashSet::new();
    let mut stack: Vec<u64> = order.iter().copied().filter(|id| !g.wires.iter().any(|w| w.from == *id && set.contains(&w.to))).collect();
    while let Some(x) = stack.pop() {
        if !eager.insert(x) {
            continue;
        }
        let Some(n) = g.node(x) else { continue };
        let lazy = lazy_ports(n.op);
        stack.extend(g.wires.iter().filter(|w| w.to == x && !lazy.contains(&w.port) && set.contains(&w.from)).map(|w| w.from));
    }
    set.difference(&eager).copied().collect()
}

/// A switch picks lazy input `port`: what feeds it (the deferred nodes it needs) goes into the order before the switch.
/// Whether anything was put in.
fn bring_in(app: &mut App, id: u64, port: usize) -> bool {
    let Some(r) = app.graph.run.as_ref() else { return false };
    let Some((src, _)) = app.graph.input_of(id, port) else { return false };
    let mut need = HashSet::new();
    let mut stack = vec![src];
    while let Some(x) = stack.pop() {
        if !r.deferred.contains(&x) || !need.insert(x) {
            continue;
        }
        let lazy = app.graph.node(x).map(|n| lazy_ports(n.op)).unwrap_or_default();
        stack.extend(app.graph.wires.iter().filter(|w| w.to == x && !lazy.contains(&w.port)).map(|w| w.from));
    }
    if need.is_empty() {
        return false;
    }
    let Some(r) = app.graph.run.as_mut() else { return false };
    let before = r.order[..r.at].iter().filter(|x| need.contains(x)).count();
    let moved: Vec<u64> = r.order.iter().copied().filter(|x| need.contains(x)).collect();
    let mut order: Vec<u64> = r.order[..r.at].iter().copied().filter(|x| !need.contains(x)).collect();
    order.extend(moved);
    order.extend(r.order[r.at..].iter().copied().filter(|x| !need.contains(x)));
    r.order = order;
    r.at -= before;
    r.deferred.retain(|x| !need.contains(x));
    true
}

/// The first required input of a node that nothing is wired to.
pub fn missing_input(g: &Graph, n: &Node) -> Option<String> {
    def(n.op).inputs.iter().enumerate().find(|(i, s)| !s.optional && g.input_of(n.id, *i).is_none()).map(|(_, s)| format!("输入「{}」没接", s.name))
}

/// After a run ends: the next queued run of the instance (this tab's first, then the other tabs').
fn kick(app: &mut App) {
    start_next(app);
    if running_tab(app).is_some() {
        return;
    }
    let waiting: Vec<u64> = app.parked.iter().filter(|(_, g)| !g.queue.is_empty()).map(|(t, _)| *t).collect();
    for t in waiting {
        app.in_tab(t, start_next);
        if running_tab(app).is_some() {
            return;
        }
    }
}

/// Goes on with the run: node after node until one has work under way.
fn advance(app: &mut App) {
    loop {
        let Some(r) = app.graph.run.as_ref() else {
            return;
        };
        if r.wait != Wait::None {
            return;
        }
        let Some(&id) = r.order.get(r.at) else {
            finish(app);
            return;
        };
        match step(app, id) {
            Step::Next => {
                if let Some(r) = app.graph.run.as_mut() {
                    r.at += 1;
                    r.switches = 0;
                }
            }
            Step::Again => {}
            Step::Wait(w) => {
                if let Some(r) = app.graph.run.as_mut() {
                    r.wait = w;
                }
                return;
            }
            Step::Stop(e) => {
                fail(app, id, e);
                return;
            }
        }
    }
}

fn record(app: &mut App, r: &Run, words: String, ok: bool) {
    app.graph.done.insert(0, Finished { no: r.no, label: r.label.clone(), words, ok });
    app.graph.done.truncate(30);
}

fn finish(app: &mut App) {
    if let Some(r) = app.graph.run.take() {
        let secs = r.started.elapsed().as_secs_f32();
        let kept = r.order.len().saturating_sub(r.made);
        let words = if r.made == 0 {
            format!("都没变，{kept} 个节点用了上次的结果")
        } else if kept > 0 {
            format!("做了 {} 个节点，{kept} 个没变，{secs:.1} 秒", r.made)
        } else {
            format!("{} 个节点，{secs:.1} 秒", r.made)
        };
        record(app, &r, words.clone(), true);
        app.graph.note = Some(format!("#{} 完成：{words}", r.no));
    }
    save_auto(app);
    kick(app);
    repaint();
}

fn settle_waiting(app: &mut App, order: &[u64]) {
    for o in order {
        if let Some(n) = app.graph.node_mut(*o)
            && matches!(n.state, State::Waiting | State::Running)
        {
            n.state = if n.outs.iter().any(Option::is_some) || !n.shown.is_empty() { State::Done } else { State::Idle };
        }
    }
}

fn fail(app: &mut App, id: u64, why: String) {
    let Some(r) = app.graph.run.take() else {
        return;
    };
    settle_waiting(app, &r.order);
    let name = app.graph.node(id).map(Node::name).unwrap_or_default();
    if let Some(n) = app.graph.node_mut(id) {
        n.state = State::Failed(why.clone());
        n.job = None;
    }
    let words = format!("停在「{name}」：{why}");
    record(app, &r, words.clone(), false);
    app.graph.note = Some(format!("#{} {words}", r.no));
    save_auto(app);
    kick(app);
    repaint();
}

/// Interrupts the run under way (its jobs are cancelled); what is queued goes on.
pub fn stop(app: &mut App) {
    let Some(r) = app.graph.run.take() else {
        return;
    };
    let endpoint = app.conn.endpoint.clone();
    let mut remote = Vec::new();
    for id in &r.order {
        let Some(n) = app.graph.nodes.iter_mut().find(|n| n.id == *id) else {
            continue;
        };
        for j in n.pending.drain(..) {
            if let Some(j) = app.jobs.get(&j).filter(|j| !j.finished()) {
                j.cancel.store(true, Ordering::SeqCst);
                remote.extend(j.remote.clone());
            }
        }
        n.job = None;
    }
    settle_waiting(app, &r.order);
    if let Some(ep) = endpoint {
        std::thread::spawn(move || {
            for r in remote {
                conn::cancel_remote(&ep, &r);
            }
        });
    }
    record(app, &r, "已中断".into(), false);
    app.graph.note = Some(format!("#{} 已中断", r.no));
    kick(app);
    repaint();
}

pub fn clear_queue(app: &mut App) {
    app.graph.queue.clear();
    repaint();
}

/// What feeds a node's inputs in a run: wired outputs (made earlier in it, or kept), type-checked; a switch's lazy
/// inputs only the one it picks (`take`).
fn gather(app: &App, n: &Node, take: &dyn Fn(usize) -> bool) -> Result<Vec<Option<Data>>, String> {
    let d = def(n.op);
    let mut out = Vec::new();
    for (p, s) in d.inputs.iter().enumerate() {
        if !take(p) {
            out.push(None);
            continue;
        }
        match app.graph.input_of(n.id, p) {
            Some((from, o)) => {
                let src = app.graph.node(from).ok_or("上游节点不在了")?;
                match src.outs.get(o).cloned().flatten() {
                    Some(x) if x.ty().fits(s.ty) && x.len() == 0 => {
                        return Err(format!("「{}」接进来的{}是空的", s.name, x.ty().name()));
                    }
                    // (numbers into a text: written out, …)
                    Some(x) => {
                        let ty = x.ty();
                        match x.convert(s.ty) {
                            Some(x) => out.push(Some(x)),
                            None => return Err(format!("「{}」要{}，接进来的是{}", s.name, s.ty.name(), ty.name())),
                        }
                    }
                    None if src.made_from != 0 && asks_backend(src.op) => return Err(format!("「{}」这次没出{}", src.name(), s.ty.name())),
                    None => return Err(format!("「{}」还没有结果", src.name())),
                }
            }
            None if s.optional => out.push(None),
            None => return Err(format!("输入「{}」没接", s.name)),
        }
    }
    Ok(out)
}

/// What a node's result depends on: its kind, its widgets as queued, its inputs, its own pictures and (generating)
/// the model. The same key: the same result.
pub fn node_key(op: Op, params: &Params, layout: &[LayoutBox], ins: &[Option<Data>], own: u64, model: &str) -> u64 {
    let mut p = params.clone();
    // (whether the seed is drawn anew, or each step is shown, is not part of the result)
    p.remove(SEED_CONTROL);
    p.remove(STEP_PREVIEW);
    let inputs: Vec<Option<u64>> = ins.iter().map(|d| d.as_ref().map(Data::hash)).collect();
    let v = json!({"op": def(op).key, "params": p, "layout": layout, "inputs": inputs, "own": own, "model": model});
    imgops::fnv64(v.to_string().as_bytes())
}

/// A loader's file, as a run takes it: the picture (and the mask painted on it, open in the editor included), or the
/// video / audio file (and a hash of where it is, its size and when it changed).
fn own_of(app: &App, n: &Node) -> Own {
    let image = n.images.first().map(|l| {
        let mask = mask_of(app, n, 0).filter(|m| m.px.iter().any(|v| *v > 0)).map(|m| (m.w, m.h, Arc::new(m.px.clone())));
        (l.input.bytes.clone(), mask)
    });
    let file = n.input_file();
    let media = (matches!(n.op, Op::LoadVideo | Op::LoadAudio) && !file.is_empty()).then(|| {
        let path = input_path(app, &file);
        let meta = std::fs::metadata(&path).ok();
        let stamp = meta.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or(0);
        let hash = imgops::fnv64(format!("{}|{}|{stamp}", path.display(), meta.map(|m| m.len()).unwrap_or(0)).as_bytes());
        (path, hash)
    });
    Own { image, media, file: (n.op == Op::LoadImage).then_some(file) }
}

fn own_hash(own: &Own) -> u64 {
    let mut h = 0u64;
    if let Some((bytes, mask)) = &own.image {
        h ^= imgops::fnv64(bytes);
        if let Some((_, _, px)) = mask {
            h ^= imgops::fnv64(px).rotate_left(17);
        }
    }
    if let Some((_, v)) = &own.media {
        h ^= v.rotate_left(31);
    }
    h
}

fn step(app: &mut App, id: u64) -> Step {
    let Some(r) = app.graph.run.as_ref() else {
        return Step::Next;
    };
    let force = r.force.contains(&id);
    let Some(snap) = r.snap.get(&id).cloned() else {
        return Step::Next;
    };
    let Some(n) = app.graph.node(id) else {
        return Step::Next;
    };
    let op = n.op;
    // (a node only a switch's branch needs, not picked (yet): passed over)
    if r.deferred.contains(&id) {
        if let Some(n) = app.graph.node_mut(id) {
            n.state = if n.outs.iter().any(Option::is_some) { State::Done } else { State::Idle };
        }
        return Step::Next;
    }
    let lazy = lazy_ports(op);
    let ins = if lazy.is_empty() {
        gather(app, n, &|_| true)
    } else {
        // (a switch: what decides first, then the branch it picks, made now if it was passed over)
        let pick = gather(app, n, &|p| !lazy.contains(&p)).and_then(|eager| picked_ports(op, &snap.params, &eager, &|p| app.graph.input_of(id, p).is_some()));
        match pick {
            Ok(ports) => {
                if ports.iter().fold(false, |any, p| bring_in(app, id, *p) || any) {
                    return Step::Again;
                }
                let Some(n) = app.graph.node(id) else { return Step::Next };
                gather(app, n, &|p| !lazy.contains(&p) || ports.contains(&p))
            }
            Err(e) => Err(e),
        }
    };
    let ins = match ins {
        Ok(i) => i,
        Err(e) => return Step::Stop(e),
    };
    let Some(n) = app.graph.node(id) else {
        return Step::Next;
    };
    let own = own_of(app, n);
    let layout = if op == Op::EncodeMoss { layout_of(app, n) } else { snap.layout.clone() };
    let key = node_key(op, &snap.params, &layout, &ins, own_hash(&own), "");
    let d = def(op);
    let filled = n.outs.iter().all(Option::is_some);
    let complete = n.outs.len() == d.outputs.len() && filled && (!d.output_node || !d.outputs.is_empty() || !n.shown.is_empty() || !n.texts.is_empty());
    if !force && n.made_from == key && complete {
        if let Some(n) = app.graph.node_mut(id) {
            n.state = State::Cached;
        }
        return Step::Next;
    }
    match op {
        Op::OldEncode | Op::OldDecode => Step::Stop("旧版节点：重新打开这个工作流".into()),
        _ if asks_backend(op) => step_backend(app, id, op, &snap.params, &layout, ins, key),
        _ if remote_op(op) => {
            let made = remote::build(op, &snap.params, &layout, &ins).map(|(nid, nodes)| remote::outputs(op, &nid, &nodes));
            match made {
                Ok(outs) => {
                    if let Some(n) = app.graph.node_mut(id) {
                        n.outs = outs;
                        n.made_from = key;
                        n.ms = None;
                        n.state = State::Done;
                    }
                    if let Some(r) = app.graph.run.as_mut() {
                        r.made += 1;
                    }
                    Step::Next
                }
                Err(e) => Step::Stop(e),
            }
        }
        _ => {
            if let Some(n) = app.graph.node_mut(id) {
                n.state = State::Running;
            }
            let dirs = Dirs { outputs: app.outputs_dir(), temp: app.temp_dir(), inputs: app.inputs_dir() };
            let params = snap.params;
            let tab = app.graph.tab;
            app.spawn(move |task| {
                let t0 = Instant::now();
                let made = run_local(op, &params, &ins, own, &dirs);
                let ms = t0.elapsed().as_millis() as u64;
                task.post(move |app| {
                    app.in_tab(tab, move |app| match made {
                        Ok(o) => local_done(app, id, o, key, ms),
                        Err(e) => fail(app, id, e),
                    });
                });
            });
            Step::Wait(Wait::Work)
        }
    }
}

fn local_done(app: &mut App, id: u64, o: LocalOut, key: u64, ms: u64) {
    let shows = def(app.graph.node(id).map(|n| n.op).unwrap_or(Op::Preview)).output_node;
    let shown: Vec<u64> = o
        .shown
        .into_iter()
        .map(|s| match s {
            Shown::Picture(pic, natural, png, file) => show_job(app, pic, natural, png, file, ms),
            Shown::Video(path) => {
                let job = app.next_key();
                app.jobs.insert(job, crate::app::Job { state: "done".into(), video: true, file: Some(path), total_ms: Some(ms), ..crate::app::Job::default() });
                job
            }
        })
        .collect();
    let old = match app.graph.node_mut(id) {
        Some(n) => {
            n.outs = o.outs;
            n.made_from = key;
            n.ms = Some(ms);
            n.state = State::Done;
            if shows {
                n.texts = o.texts;
                std::mem::replace(&mut n.shown, shown)
            } else {
                shown
            }
        }
        None => shown,
    };
    for j in old {
        release_shown(app, Some(j));
    }
    if app.graph.run.as_ref().is_some_and(|r| r.order.get(r.at) == Some(&id)) {
        if let Some(r) = app.graph.run.as_mut() {
            r.at += 1;
            r.made += 1;
            r.switches = 0;
            r.wait = Wait::None;
        }
        advance(app);
    }
    save_auto(app);
    repaint();
}

fn str_of(p: &Params, key: &str) -> String {
    p.get(key).map(form::num_text).unwrap_or_default()
}

/// The model, LoRAs and acceleration a Load Model's widgets name.
pub fn node_spec(p: &Params) -> ModelSpec {
    let loras = lora_list(p).into_iter().filter(|(f, _)| !f.is_empty()).collect();
    let label = str_of(p, "accel");
    let key = crate::accel::preset_key(&label);
    let mut accel = if key.is_empty() { Value::Null } else { json!({"preset": key}) };
    for part in ["cache", "cfg"] {
        let mut fields = Map::new();
        for k in ACCEL_GROUPED_KEYS.iter().chain(ACCEL_FINE_KEYS).filter(|k| k.starts_with(part) && k.as_bytes().get(part.len()) == Some(&b'.')) {
            let field = &k[part.len() + 1..];
            let Some(v) = p.get(*k) else { continue };
            let v = match (field, v) {
                ("blocks", Value::Array(a)) if !a.is_empty() => v.clone(),
                ("steps", Value::String(s)) if !s.is_empty() => v.clone(),
                // (whole numbers as integers: the backend's counts are integers)
                ("front" | "back" | "max_run" | "every", Value::Number(n)) => {
                    json!(n.as_f64().unwrap_or(0.0).round() as i64)
                }
                (_, Value::Number(_)) if !["blocks", "steps"].contains(&field) => v.clone(),
                _ => continue,
            };
            fields.insert(field.to_owned(), v);
        }
        accel = crate::accel::overlay(&accel, part, fields);
    }
    ModelSpec { dit: str_of(p, "dit"), loras, accel, ..ModelSpec::default() }
}

/// What a node that asks the backend asks for: every output (VAE Decode gives pictures or, for H3 audio-video, a video).
pub fn asked_outputs(op: Op, nid: &str) -> Vec<(String, usize)> {
    (0..def(op).outputs.len()).map(|k| (nid.to_owned(), k)).collect()
}

/// Whether a node that asks the backend shows the picture of each step while it runs: VAE Decode as its preview each step says
/// (off: the sampler makes none, and only the end is decoded), the others always.
pub fn step_preview(op: Op, p: &Params) -> bool {
    op != Op::VaeDecode || p.get(STEP_PREVIEW).and_then(Value::as_bool).unwrap_or(true)
}

/// A node that makes pictures or a video: its piece of the backend's graph sent, its progress followed, what it made
/// fetched (and saved) for what follows.
fn step_backend(app: &mut App, id: u64, op: Op, p: &Params, layout: &[LayoutBox], ins: Vec<Option<Data>>, key: u64) -> Step {
    if !app.demo && app.conn.link != Link::Online {
        return Step::Stop("还没连上后端".into());
    }
    let (nid, nodes) = match remote::build(op, p, layout, &ins) {
        Ok(x) => x,
        Err(e) => return Step::Stop(e),
    };
    if app.demo {
        if op == Op::TextGen {
            demo_text(app, id, &nodes, key);
        } else {
            demo_jobs(app, id, op, &nodes, key);
        }
        return Step::Wait(Wait::Work);
    }
    let Some(endpoint) = app.conn.endpoint.clone() else {
        return Step::Stop("还没连上后端".into());
    };
    let job = app.next_key();
    app.jobs.insert(job, crate::app::Job { state: "sending".into(), ..crate::app::Job::default() });
    if let Some(n) = app.graph.node_mut(id) {
        n.job = Some(job);
        n.pending = vec![job];
        n.progress = (0, 1);
        n.state = State::Running;
    }
    let out_dir = app.temp_dir();
    let place = format!("{} · {}", app.instance_name(), app.conn_settings().map(|s| format!("{} · {}", s.machine(), s.name)).unwrap_or_default());
    let tab = app.graph.tab;
    let preview = step_preview(op, p);
    // (a text generation: what its outputs feed shows the text as it comes, from the start)
    for t in text_shows(app, id, None) {
        if let Some(n) = app.graph.node_mut(t) {
            n.texts.clear();
        }
    }
    app.spawn(move |task| {
        let on_text = |task: &crate::app::Task, k: usize, i: usize, d: String| {
            task.post(move |app| {
                app.in_tab(tab, move |app| stream_text(app, id, job, k, i, d));
            });
        };
        let made = jobs::run_graph(&task, &endpoint, job, &nodes, &asked_outputs(op, &nid), preview, place, out_dir, &on_text);
        task.post(move |app| {
            app.in_tab(tab, move |app| graph_done(app, id, job, made, key));
        });
    });
    Step::Wait(Wait::Work)
}

/// The nodes that show what output `out` of node `id` (every output: None) hands on as it is made: Preview and Save
/// wired straight to it.
fn text_shows(app: &App, id: u64, out: Option<usize>) -> Vec<u64> {
    let mut v: Vec<u64> = app
        .graph
        .wires
        .iter()
        .filter(|w| w.from == id && out.is_none_or(|k| w.out == k))
        .map(|w| w.to)
        .filter(|t| app.graph.node(*t).is_some_and(|n| matches!(n.op, Op::Preview | Op::Save)))
        .collect();
    v.dedup();
    v
}

/// A new part of a text the backend is generating (output `k`, item `i`), while node `id`'s request `job` is the one
/// under way: onto what shows that output.
fn stream_text(app: &mut App, id: u64, job: u64, k: usize, i: usize, delta: String) {
    if !app.graph.node(id).is_some_and(|n| n.pending == [job]) {
        return;
    }
    for t in text_shows(app, id, Some(k)) {
        if let Some(n) = app.graph.node_mut(t) {
            if n.texts.len() <= i {
                n.texts.resize(i + 1, String::new());
            }
            n.texts[i].push_str(&delta);
        }
    }
    repaint();
}

/// A request came back: each picture (or video) it made becomes a job the node shows, or the request's failure is its
/// job's. A text generation's texts are its outputs.
fn graph_done(app: &mut App, id: u64, job: u64, made: Result<jobs::Ran, String>, key: u64) {
    let made = match made {
        Ok(r) if app.graph.node(id).is_some_and(|n| n.op == Op::TextGen) && !r.texts.is_empty() => return texts_done(app, id, job, r, key),
        Ok(r) if r.made.is_empty() => Err("后端这次没出结果".to_owned()),
        Ok(r) => Ok(r.made),
        Err(e) => Err(e),
    };
    let list = match made {
        Ok(list) => list,
        Err(e) => {
            if let Some(j) = app.jobs.get_mut(&job) {
                if e == "cancelled" {
                    j.state = "cancelled".into();
                } else {
                    j.state = "error".into();
                    j.error = Some(e);
                }
                if let Some(p) = j.preview.take() {
                    p.release();
                }
            }
            gen_done(app, id, vec![job], key);
            return;
        }
    };
    let pictures: Vec<u64> = list
        .into_iter()
        .map(|m| {
            let k = app.next_key();
            let (image, natural) = match m.shown {
                Some((pic, natural)) => (Some(pic), Some(natural)),
                None => (None, None),
            };
            app.jobs.insert(k, crate::app::Job { state: "done".into(), video: m.video, params: m.params, total_ms: Some(m.ms), file: Some(m.file), bytes: Some(m.bytes), image, natural, error: m.error, ..crate::app::Job::default() });
            k
        })
        .collect();
    if let Some(j) = app.jobs.remove(&job) {
        release_job(j);
    }
    if let Some(n) = app.graph.node_mut(id)
        && n.pending == [job]
    {
        n.pending = pictures.clone();
    }
    gen_done(app, id, pictures, key);
}

/// A decoder's jobs came back: their pictures are decoded for what follows (off the UI thread), or the run
/// stops.
fn gen_done(app: &mut App, id: u64, jobs: Vec<u64>, key: u64) {
    let current = app.graph.node(id).is_some_and(|n| !n.pending.is_empty() && n.pending == jobs);
    if !current {
        // (the node went away, was interrupted, or ran again meanwhile: these results are no one's)
        for j in jobs {
            release_shown(app, Some(j));
        }
        return;
    }
    if let Some(n) = app.graph.node_mut(id) {
        n.pending.clear();
        n.job = None;
    }
    let mut failure = None;
    let mut made = Vec::new();
    for j in &jobs {
        match app.jobs.get(j) {
            Some(job) if job.state == "done" && job.bytes.is_some() => made.push((job.bytes.clone().unwrap_or_default(), job.video, job.file.clone(), job.total_ms.unwrap_or(0))),
            Some(job) if job.state == "cancelled" => failure = failure.or(Some("已中断".to_owned())),
            Some(job) => failure = failure.or(Some(job.error.clone().unwrap_or_else(|| "出错了".into()))),
            None => failure = failure.or(Some("结果不见了".to_owned())),
        }
    }
    if let Some(e) = failure {
        for j in jobs {
            release_shown(app, Some(j));
        }
        if app.graph.run.as_ref().is_some_and(|r| r.order.get(r.at) == Some(&id)) {
            fail(app, id, e);
        } else if let Some(n) = app.graph.node_mut(id) {
            n.state = State::Failed(e);
        }
        return;
    }
    let ms: u64 = made.iter().map(|m| m.3).sum();
    let tab = app.graph.tab;
    let outputs = app.graph.node(id).map(|n| def(n.op).outputs.clone()).unwrap_or_default();
    app.spawn(move |task| {
        let video = made.first().is_some_and(|m| m.1);
        // (the output of its kind: a decoder's pictures or video)
        let at = outputs.iter().position(|s| (s.ty == Ty::Video) == video).unwrap_or(0);
        let data = if video {
            Ok(Data::Video(made.iter().map(|(b, _, f, _)| (f.clone().unwrap_or_default(), imgops::fnv64(b))).collect()))
        } else {
            made.iter().map(|(b, ..)| image::load_from_memory(b).map(|i| Px::rgba(i.to_rgba8())).map_err(|e| format!("结果读不了：{e}"))).collect::<Result<Vec<_>, _>>().map(Data::Image)
        };
        task.post(move |app| {
            app.in_tab(tab, move |app| match data {
                Ok(d) => {
                    let old = app.graph.node_mut(id).map(|n| {
                        // (the other output of a decoder: an empty list of its kind)
                        let mut d = Some(d);
                        n.outs = outputs
                            .iter()
                            .enumerate()
                            .map(|(i, s)| match (i == at, s.ty) {
                                (true, _) => d.take(),
                                (false, Ty::Video) => Some(Data::Video(Vec::new())),
                                (false, _) => Some(Data::Image(Vec::new())),
                            })
                            .collect();
                        n.made_from = key;
                        n.ms = Some(ms);
                        n.state = State::Done;
                        n.progress = (jobs.len(), jobs.len());
                        std::mem::replace(&mut n.shown, jobs)
                    });
                    for j in old.unwrap_or_default() {
                        release_shown(app, Some(j));
                    }
                    if app.graph.run.as_ref().is_some_and(|r| r.order.get(r.at) == Some(&id)) {
                        if let Some(r) = app.graph.run.as_mut() {
                            r.at += 1;
                            r.made += 1;
                            r.switches = 0;
                            r.wait = Wait::None;
                        }
                        advance(app);
                    }
                    save_auto(app);
                    repaint();
                }
                Err(e) => fail(app, id, e),
            });
        });
    });
}

/// A text generation's answer came back: its thinking and its reply, one per item, are its outputs; the run goes on.
fn texts_done(app: &mut App, id: u64, job: u64, r: jobs::Ran, key: u64) {
    if let Some(j) = app.jobs.remove(&job) {
        release_job(j);
    }
    let current = app.graph.node(id).is_some_and(|n| n.pending == [job]);
    if !current {
        return;
    }
    let n_out = def(Op::TextGen).outputs.len();
    if let Some(n) = app.graph.node_mut(id) {
        n.pending.clear();
        n.job = None;
        n.outs = (0..n_out).map(|k| Some(Data::Text(r.texts.get(&k).cloned().unwrap_or_default()))).collect();
        n.made_from = key;
        n.ms = Some(r.ms);
        n.state = State::Done;
        n.progress = (1, 1);
    }
    if app.graph.run.as_ref().is_some_and(|r| r.order.get(r.at) == Some(&id)) {
        if let Some(r) = app.graph.run.as_mut() {
            r.at += 1;
            r.made += 1;
            r.switches = 0;
            r.wait = Wait::None;
        }
        advance(app);
    }
    save_auto(app);
    repaint();
}

/// Without a backend (demo scenes, tests): a made-up answer, streamed a few characters at a time.
fn demo_text(app: &mut App, id: u64, nodes: &std::collections::BTreeMap<String, Arc<remote::RNode>>, key: u64) {
    let prompt = nodes
        .values()
        .find_map(|n| match &**n {
            remote::RNode::Node(v) if v["type"] == "text-gen" => v["inputs"]["prompt"].as_str().map(str::to_owned),
            _ => None,
        })
        .unwrap_or_default();
    let job = app.next_key();
    app.jobs.insert(job, crate::app::Job { state: "running".into(), stage: "pe_generate".into(), ..crate::app::Job::default() });
    if let Some(n) = app.graph.node_mut(id) {
        n.job = Some(job);
        n.pending = vec![job];
        n.progress = (0, 1);
        n.state = State::Running;
    }
    for t in text_shows(app, id, None) {
        if let Some(n) = app.graph.node_mut(t) {
            n.texts.clear();
        }
    }
    let tab = app.graph.tab;
    app.spawn(move |task| {
        let t0 = Instant::now();
        let answer = [format!("Thinking about \"{prompt}\"."), format!("{} characters.", prompt.chars().count())];
        for (k, t) in answer.iter().enumerate() {
            for piece in t.chars().collect::<Vec<_>>().chunks(4) {
                std::thread::sleep(std::time::Duration::from_millis(10));
                let d: String = piece.iter().collect();
                task.post(move |app| {
                    app.in_tab(tab, move |app| stream_text(app, id, job, k, 0, d));
                });
            }
        }
        let texts = answer.into_iter().enumerate().map(|(k, t)| (k, vec![t])).collect();
        let r = jobs::Ran { made: Vec::new(), texts, ms: t0.elapsed().as_millis() as u64 };
        task.post(move |app| {
            app.in_tab(tab, move |app| texts_done(app, id, job, r, key));
        });
    });
}

/// Without a backend (demo scenes, tests): made-up pictures that take a moment, so a run can be watched and tested:
/// as many as the request's empty latents' batch, from the first picture it hands in.
fn demo_jobs(app: &mut App, id: u64, op: Op, nodes: &std::collections::BTreeMap<String, Arc<remote::RNode>>, key: u64) {
    let mut first: Option<Px> = None;
    let mut count = 1usize;
    for n in nodes.values() {
        match &**n {
            remote::RNode::Pictures(v, false) if first.is_none() => first = v.first().cloned(),
            remote::RNode::Node(v) if v["type"] == "empty-latent" => count = count.max(v["inputs"]["batch_size"].as_f64().unwrap_or(1.0) as usize),
            _ => {}
        }
    }
    let video = op == Op::VideoVidu || (op == Op::VaeDecode && app.graph.node(id).is_some_and(|n| n.family() == "h3v"));
    let upscale = op == Op::Upscale;
    let inputs: Vec<Option<Px>> = vec![first; if video || upscale { 1 } else { count }];
    let jobs: Vec<u64> = inputs.iter().map(|_| app.next_key()).collect();
    for j in &jobs {
        app.jobs.insert(*j, crate::app::Job { state: "running".into(), stage: "sampling".into(), total: 6, ..crate::app::Job::default() });
    }
    if let Some(n) = app.graph.node_mut(id) {
        n.job = jobs.first().copied();
        n.pending = jobs.clone();
        n.progress = (0, jobs.len());
        n.state = State::Running;
    }
    let tab = app.graph.tab;
    app.spawn(move |task| {
        for (i, (job, input)) in jobs.iter().copied().zip(inputs).enumerate() {
            task.post(move |app| {
                app.in_tab(tab, move |app| {
                    if let Some(n) = app.graph.node_mut(id)
                        && n.pending.contains(&job)
                    {
                        n.job = Some(job);
                        n.progress.0 = i;
                    }
                });
            });
            for step in 1..=6u64 {
                std::thread::sleep(std::time::Duration::from_millis(25));
                task.post(move |app| {
                    if let Some(j) = app.jobs.get_mut(&job) {
                        j.step = step;
                    }
                    repaint();
                });
            }
            let bytes = demo_picture(upscale, input.as_ref(), key.wrapping_add(i as u64));
            let shown = if video { None } else { pics::texture(&bytes, pics::FULL).ok() };
            let bytes = Arc::new(bytes);
            task.post(move |app| {
                if let Some(j) = app.jobs.get_mut(&job) {
                    j.state = "done".into();
                    j.bytes = Some(bytes);
                    j.total_ms = Some(150);
                    j.video = video;
                    if j.video {
                        j.file = Some(PathBuf::from(format!("demo_{job}.mp4")));
                    }
                    if let Some((pic, natural)) = shown {
                        j.image = Some(pic);
                        j.natural = Some(natural);
                    }
                }
            });
        }
        let all = jobs.clone();
        task.post(move |app| {
            app.in_tab(tab, move |app| gen_done(app, id, all, key));
        });
    });
}

fn demo_picture(upscale: bool, input: Option<&Px>, key: u64) -> Vec<u8> {
    let hue = (key % 628) as f32 / 100.0;
    let Some(mut rgba) = input.map(Px::to_rgba) else {
        return crate::demo::synthetic(768, 1024, hue);
    };
    if upscale {
        let (w, h) = rgba.dimensions();
        let k = (2048.0 / w.max(h) as f32).min(2.0);
        rgba = image::imageops::resize(&rgba, (w as f32 * k) as u32, (h as f32 * k) as u32, image::imageops::FilterType::Triangle);
    } else {
        // (tinted by the request, so another request makes another picture)
        let warm = 16 + (key % 24) as u8;
        for p in rgba.pixels_mut() {
            p[0] = p[0].saturating_add(warm);
            p[2] = p[2].saturating_sub(18);
        }
    }
    let (w, h) = rgba.dimensions();
    imgops::png_rgba(w, h, rgba.as_raw())
}
