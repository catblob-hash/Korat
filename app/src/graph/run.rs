//! Queueing and running: a run makes its nodes one after another; local nodes on a thread here; the generation nodes
//! at once (they hand on pieces of the backend's graph, see `remote`); a node that makes pictures or a video (VAE Decode,
//! Kandinsky Upscale, the video nodes) as one backend request: its piece, run node by node there. Every callback goes to
//! its own tab ([`App::in_tab`]), wherever the user is looking meanwhile.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;


use super::follow::{lacks_with, refused};
use super::local::{Dirs, LocalOut, Own, Shown, Table, handed_on, lazy_ports, picked_ports, run_steps};
use super::*;
use crate::conn::Link;
use crate::jobs::NodeEvent;

pub(super) enum Step {
    Next,
    /// The order changed under the node at hand (a switch's branch put in before it): go on from where it is.
    Again,
    Wait(Wait),
    Stop(String),
}

/// Queues runs of what `target` needs (everything leading to an output node for `None`), `count` of them.
pub fn enqueue(app: &mut App, target: Option<u64>, force: Option<u64>, count: u32) {
    enqueue_to(app, target.as_slice(), force, count);
}

/// Queues runs of what all of `targets` need (everything leading to an output node with none), `count` of them; the
/// widgets are taken as they are now, then each seed whose dice is on is drawn anew.
pub fn enqueue_to(app: &mut App, targets: &[u64], force: Option<u64>, count: u32) {
    #[cfg(target_family = "wasm")]
    if !app.demo {
        return mirror::ask_for(app, targets, force, count);
    }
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
        let snap: HashMap<u64, Snap> = order.iter().filter_map(|id| app.graph.node(*id)).map(|n| (n.id, Snap { params: n.params.clone(), layout: n.layout.clone() })).collect();
        let origin = origin_of(app);
        app.graph.next_run += 1;
        let label = targets.iter().filter_map(|t| app.graph.node(*t)).map(Node::name).reduce(|a, b| format!("{a}」「{b}")).map_or_else(|| "全部".into(), |names| format!("到「{names}」"));
        app.graph.queue.push_back(Queued { no: app.graph.next_run, label, order: order.clone(), snap, force: force.into_iter().collect(), tool: None, origin });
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
    start_next(app);
    repaint();
}

/// Queues a call of the tool node `node` of the tab in view: what makes its results, its parameters as given; seeds
/// whose dice is on drawn anew, as for any run. Answers the run's number, to [`withdraw`] it by.
pub fn enqueue_tool(app: &mut App, node: u64, values: Vec<Option<Data>>, reply: ToolReply) -> u64 {
    let mut call = ToolCall { node, values, reply: Some(reply) };
    if app.graph.node(node).is_none_or(|n| !is_service(n.op, Service::Tool)) {
        call.answer(Err(crate::tool_words::Words::builtin().text(crate::tool_words::ERROR_GONE, "")));
        return 0;
    }
    refresh_families(app);
    let order = app.graph.order(Some(node));
    let snap: HashMap<u64, Snap> = order.iter().filter_map(|id| app.graph.node(*id)).map(|n| (n.id, Snap { params: n.params.clone(), layout: n.layout.clone() })).collect();
    let origin = origin_of(app);
    app.graph.next_run += 1;
    let no = app.graph.next_run;
    let label = app.graph.node(node).map(|n| format!("工具「{}」", n.name())).unwrap_or_default();
    for id in &order {
        if let Some(n) = app.graph.node_mut(*id)
            && n.num("seed").is_some()
            && n.seed_random()
        {
            n.params.insert("seed".into(), json!(new_seed(n.op)));
        }
    }
    app.graph.queue.push_back(Queued { no, label, order, snap, force: HashSet::new(), tool: Some(call), origin });
    start_next(app);
    repaint();
    no
}

/// Takes a run of the tab in view back, that nobody wants any more: out of the queue, or stopped where it is under way.
pub fn withdraw(app: &mut App, no: u64) {
    #[cfg(target_family = "wasm")]
    if !app.demo {
        return crate::web::ask_withdraw(app, no);
    }
    if app.graph.run.as_ref().is_some_and(|r| r.no == no) {
        return stop(app);
    }
    app.graph.queue.retain(|q| q.no != no);
    repaint();
}

/// The results of a tool node: what is wired into its result inputs, in order (nothing wired: none).
fn tool_results(app: &App, id: u64) -> Result<Vec<Data>, String> {
    let n = app.graph.node(id).ok_or("the tool is gone")?;
    let ins = gather(app, n, &|p| p > 0)?;
    Ok(ins.into_iter().flatten().collect())
}

/// Whether runs wait in some tab.
pub fn queued(app: &App) -> bool {
    !app.graph.queue.is_empty() || app.parked.values().any(|g| !g.queue.is_empty())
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
    let Some(q) = app.graph.queue.front() else { return };
    // (the machine's GPU is waited for only by what asks the backend: local and API nodes need none)
    let backend = q.order.iter().any(|id| app.graph.node(*id).is_some_and(|n| remote_op(n.op)));
    if backend && !crate::services::my_turn(app) {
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
    let deferred = deferred_of(&app.graph, &q.order, q.tool.as_ref().map(|t| t.node));
    app.graph.run = Some(Run { no: q.no, label: q.label, order: q.order, snap: q.snap, force: q.force, at: 0, wait: Wait::None, switches: 0, started: Instant::now(), made: 0, deferred, tool: q.tool, origin: q.origin });
    if let Some((id, e)) = missing {
        fail(app, id, e);
        return;
    }
    advance(app);
}

/// The nodes of an order that only switches' branches need: what the order's ends need through inputs that are not a
/// switch's lazy ones is made in any case, the rest only once a switch picks it.
fn deferred_of(g: &Graph, order: &[u64], tool: Option<u64>) -> HashSet<u64> {
    let set: HashSet<u64> = order.iter().copied().collect();
    let wires = g.run_wires();
    let mut eager = HashSet::new();
    // (the ends: what feeds nothing of the run, and a tool called, whose results are what it is for; a wire into a
    // tool otherwise is not one a run follows)
    let follows = |w: &Wire| g.binds(w) || Some(w.to) == tool;
    let mut stack: Vec<u64> = order.iter().copied().filter(|id| Some(*id) == tool || !wires.iter().any(|w| w.from == *id && set.contains(&w.to) && g.binds(w))).collect();
    while let Some(x) = stack.pop() {
        if !eager.insert(x) {
            continue;
        }
        let Some(n) = g.node(x) else { continue };
        let lazy = lazy_ports(def(n.op));
        stack.extend(wires.iter().filter(|w| w.to == x && !lazy.contains(&w.port) && set.contains(&w.from) && follows(w)).map(|w| w.from));
    }
    set.difference(&eager).copied().collect()
}

/// A switch picks lazy input `port`: what feeds it (the deferred nodes it needs) goes into the order before the switch.
/// Whether anything was put in.
fn bring_in(app: &mut App, id: u64, port: usize) -> bool {
    let Some(r) = app.graph.run.as_ref() else { return false };
    let Some((src, _)) = app.graph.fed_by(id, port) else { return false };
    let wires = app.graph.run_wires();
    let mut need = HashSet::new();
    let mut stack = vec![src];
    while let Some(x) = stack.pop() {
        if !r.deferred.contains(&x) || !need.insert(x) {
            continue;
        }
        let lazy = app.graph.node(x).map(|n| lazy_ports(def(n.op))).unwrap_or_default();
        stack.extend(wires.iter().filter(|w| w.to == x && !lazy.contains(&w.port)).map(|w| w.from));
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

/// What to say of an input that has to have something and has nothing: no wire, or one from a bypassed node that lets nothing through.
fn unfed(g: &Graph, n: &Node, port: usize, s: &SlotDef) -> String {
    match g.input_of(n.id, port).and_then(|(from, _)| g.node(from)) {
        Some(from) => format!("输入「{}」没有东西：「{}」被忽略了", name_of(n, s), from.name()),
        None => format!("输入「{}」没接", name_of(n, s)),
    }
}

/// The first required input of a node that nothing feeds.
pub fn missing_input(g: &Graph, n: &Node) -> Option<String> {
    def(n.op).inputs.iter().enumerate().find(|(i, s)| n.needs(s) && g.fed_by(n.id, *i).is_none()).map(|(i, s)| unfed(g, n, i, s))
}

/// The open instance has its turn on its machine: what is queued runs.
pub fn go_on(app: &mut App) {
    if running_tab(app).is_none() {
        kick(app);
    }
    repaint();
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

/// How a run ended.
enum End {
    Made,
    Stopped,
    Failed(Wrong),
}

fn record(app: &mut App, r: &Run, words: String, end: End) {
    static ENDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let made = if matches!(end, End::Made) { made_by(app, &r.order) } else { Vec::new() };
    let (ok, stopped) = (matches!(end, End::Made), matches!(end, End::Stopped));
    let wrong = if let End::Failed(w) = end { Some(w) } else { None };
    app.graph.done.insert(0, Finished { no: r.no, label: r.label.clone(), words, ok, stopped, made, wrong, ended: ENDED.fetch_add(1, Ordering::Relaxed) });
    app.graph.done.truncate(30);
}

/// The files of what a run showed and saved: its output nodes', else (a run to a node that shows nothing) those its last node hands on.
fn made_by(app: &App, order: &[u64]) -> Vec<PathBuf> {
    let nodes = || order.iter().filter_map(|id| app.graph.node(*id));
    let mut files: Vec<PathBuf> = nodes().filter(|n| def(n.op).output_node).flat_map(|n| &n.shown).filter_map(|j| app.jobs.get(j)?.file.clone()).collect();
    if files.is_empty() {
        let of = |d: &Data| match d {
            Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => v.iter().map(|f| f.0.clone()).collect(),
            _ => Vec::new(),
        };
        files = nodes().last().into_iter().flat_map(|n| n.outs.iter().flatten().flat_map(of)).collect();
    }
    let mut had = HashSet::new();
    files.retain(|f| had.insert(f.clone()));
    files
}

fn finish(app: &mut App) {
    if let Some(mut r) = app.graph.run.take() {
        if let Some(t) = r.tool.as_mut() {
            let got = tool_results(app, t.node);
            t.answer(got);
        }
        let secs = r.started.elapsed().as_secs_f32();
        let kept = r.order.len().saturating_sub(r.made);
        let words = if r.made == 0 {
            format!("{kept} 个节点，全部使用缓存")
        } else if kept > 0 {
            format!("运行了 {} 个节点，{kept} 个使用缓存，{secs:.1} 秒", r.made)
        } else {
            format!("{} 个节点，{secs:.1} 秒", r.made)
        };
        record(app, &r, words, End::Made);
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
            n.job = None;
        }
    }
}

pub(super) fn fail(app: &mut App, id: u64, why: String) {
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
    let mut r = r;
    if let Some(t) = r.tool.as_mut() {
        t.answer(Err(format!("{name}: {}", crate::i18n::english(&why))));
    }
    record(app, &r, words, End::Failed(Wrong { node: id, name, why }));
    // (said in the queue where that is open)
    if !app.queue_open {
        app.graph.note = app.graph.done.first().map(Finished::told);
    }
    save_auto(app);
    kick(app);
    repaint();
}

/// Interrupts the run under way (its jobs are cancelled); what is queued goes on.
pub fn stop(app: &mut App) {
    #[cfg(target_family = "wasm")]
    if !app.demo {
        return crate::web::ask_stop(app);
    }
    let Some(r) = app.graph.run.take() else {
        return;
    };
    crate::plugins::stop_runs(app);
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
    record(app, &r, "已中断".into(), End::Stopped);
    kick(app);
    repaint();
}

pub fn clear_queue(app: &mut App) {
    #[cfg(target_family = "wasm")]
    if !app.demo {
        return crate::web::ask_clear(app);
    }
    app.graph.queue.clear();
    repaint();
}

/// Forgets the runs of the tab in view that ended. (What they made stays where it is.)
pub fn clear_done(app: &mut App) {
    #[cfg(target_family = "wasm")]
    if !app.demo {
        return crate::web::ask_forget(app);
    }
    app.graph.done.clear();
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
        match app.graph.fed_by(n.id, p) {
            // (a tool's parameter not given, or a run of the canvas: as if nothing were wired, the widget's own value)
            Some((from, o)) if app.graph.node(from).is_some_and(|f| is_service(f.op, Service::Tool) && f.outs.get(o).cloned().flatten().is_none()) => {
                if s.optional {
                    out.push(None);
                } else {
                    return Err(format!("「{}」只有工具被调用时才有", s.name));
                }
            }
            // (a gateway is on by itself: what is shown of it is where it answers)
            Some((from, _)) if s.every && app.graph.node(from).is_some_and(|f| is_service(f.op, Service::Gateway)) => {
                let words = app.graph.node(from).map(|f| [String::new(), format!("http://{}/v1", service_address(f)), format!("http://{}/mcp", service_address(f))].join("\n"));
                out.push(words.map(|w| Data::Text(vec![format!("{}{w}", crate::i18n::tr(Ty::Gateway.name()))])));
            }
            Some((from, o)) => {
                let src = app.graph.node(from).ok_or("上游节点不在了")?;
                match src.outs.get(o).cloned().flatten() {
                    // (a model without normal maps, or one that nothing moves: a wire is there for what it has)
                    Some(x) if x.len() == 0 && n_api::beside_a_mesh(&d.inputs, p) => out.push(None),
                    Some(x) if s.takes(x.ty()) && x.len() == 0 => {
                        return Err(format!("「{}」接进来的{}是空的", s.name, x.ty().name()));
                    }
                    // (numbers into a text: written out, …)
                    Some(x) => {
                        let ty = x.ty();
                        match x.convert(s.as_which(ty)) {
                            Some(x) => out.push(Some(x)),
                            None if !s.also.is_empty() => return Err(format!("「{}」不接{}", s.name, ty.name())),
                            None => return Err(format!("「{}」要{}，接进来的是{}", s.name, s.ty.name(), ty.name())),
                        }
                    }
                    None if src.made_from != 0 && does(src.op, Do::VideoSplit) => return Err(format!("「{}」：视频里没有声音", src.name())),
                    None if src.made_from != 0 && asks_backend(src.op) => return Err(format!("「{}」这次没出{}", src.name(), s.ty.name())),
                    None if src.made_from != 0 && def(src.op).does() == Does::Custom => return Err(format!("「{}」这次没出{}", src.name(), def(src.op).outputs.get(o).map_or("", |s| s.name))),
                    None => return Err(format!("「{}」还没有结果", src.name())),
                }
            }
            None if !n.needs(s) => out.push(None),
            None => return Err(unfed(&app.graph, n, p, s)),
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
    if let Some(k) = def(op).step_preview {
        p.remove(k);
    }
    // (nor which options are open)
    p.remove(REST);
    // (nor whose key pays for it)
    p.remove(n_api::KEY);
    let inputs: Vec<Option<u64>> = ins.iter().map(|d| d.as_ref().map(Data::hash)).collect();
    let v = json!({"op": def(op).key, "params": p, "layout": layout, "inputs": inputs, "own": own, "model": model});
    imgops::fnv64(v.to_string().as_bytes())
}

/// A loader's file, as a run takes it: the picture (and the mask painted on it, open in the editor included), or the
/// video / audio file (and a hash of where it is, its size and when it changed).
fn own_of(app: &App, n: &Node) -> Own {
    let image = n.images.first().map(|l| {
        let mask = painted_on(app, n, 0).map(|m| (m.w, m.h, Arc::new(m.px.clone())));
        (l.input.bytes.clone(), mask)
    });
    let file = n.input_file();
    let media = (loads_file(n.op) && !file.is_empty()).then(|| {
        let path = input_path(app, &file);
        let meta = std::fs::metadata(&path).ok();
        let stamp = meta.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or(0);
        let hash = imgops::fnv64(format!("{}|{}|{stamp}", path.display(), meta.map(|m| m.len()).unwrap_or(0)).as_bytes());
        (path, hash)
    });
    let plugin = def(n.op).functions().next().is_some().then(|| crate::plugins::of_canvas(app, def(n.op).key));
    Own { plugin, image, media, file: does(n.op, Do::LoadImage).then_some(file), wired: does(n.op, Do::VideoSplit).then_some(n.wired_out as u64) }
}

/// What of a loader's own goes into its key: hashes worked out once (a picture's when read, a mask's once per state),
/// so a run that finds the node made hashes and copies nothing.
fn own_hash(app: &App, n: &Node) -> u64 {
    let mut h = 0u64;
    if let Some(l) = n.images.first() {
        h ^= l.input.hash;
        if let Some(m) = painted_on(app, n, 0) {
            h ^= m.hash().rotate_left(17);
        }
    }
    // (a plugin's picked files: as they are now)
    for p in def(n.op).more.iter().filter(|m| m.opens == Some(Opens::Pick)).filter_map(|m| app.saved.picked.get(n.text(m.key).split('/').next()?)) {
        let meta = std::fs::metadata(&p.path).ok();
        h ^= imgops::fnv64(format!("{}|{:?}|{:?}", p.path.display(), meta.as_ref().map(|m| m.len()), meta.and_then(|m| m.modified().ok())).as_bytes()).rotate_left(7);
    }
    h ^= crate::plugins::read_now(app, def(n.op));
    let file = n.input_file();
    if loads_file(n.op) && !file.is_empty() {
        let path = input_path(app, &file);
        let meta = std::fs::metadata(&path).ok();
        let stamp = meta.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or(0);
        h ^= imgops::fnv64(format!("{}|{}|{stamp}", path.display(), meta.map(|m| m.len()).unwrap_or(0)).as_bytes()).rotate_left(31);
    }
    h
}

fn step(app: &mut App, id: u64) -> Step {
    let Some(r) = app.graph.run.as_ref() else {
        return Step::Next;
    };
    let force = r.force.contains(&id);
    let Some(mut snap) = r.snap.get(&id).cloned() else {
        return Step::Next;
    };
    let Some(n) = app.graph.node(id) else {
        return Step::Next;
    };
    let op = n.op;
    // (the names in its text are its inputs, and the wires are those of now: with other names since, so is the text)
    if !shapes::holds(op, &snap.params) {
        snap.params = n.params.clone();
    }
    // (bypassed since the run was queued)
    if app.graph.is_bypassed(id) {
        if let Some(n) = app.graph.node_mut(id) {
            n.state = State::Idle;
        }
        return Step::Next;
    }
    // (a node only a switch's branch needs, not picked (yet): passed over)
    if r.deferred.contains(&id) {
        if let Some(n) = app.graph.node_mut(id) {
            n.state = if n.outs.iter().any(Option::is_some) { State::Done } else { State::Idle };
        }
        return Step::Next;
    }
    if n.reading {
        return Step::Wait(Wait::Picture);
    }
    let d = def(op);
    match d.does() {
        // (not steps of a run: they are on by themselves, see `services`)
        Does::Service(Service::Llm | Service::Gateway) => return Step::Next,
        // (a tool's parameters are what it is called with, none in a run of the canvas; what comes in is its results,
        // for the call's end)
        Does::Service(Service::Tool) => {
            let given = r.tool.as_ref().filter(|t| t.node == id).map(|t| t.values.clone());
            if let Some(n) = app.graph.node_mut(id) {
                n.outs = given.unwrap_or_default();
                n.outs.resize(d.outputs.len(), None);
                n.state = State::Done;
            }
            return Step::Next;
        }
        _ => {}
    }
    let lazy = lazy_ports(d);
    let ins = if lazy.is_empty() {
        gather(app, n, &|_| true)
    } else {
        // (a switch: what decides first, then the branch it picks, made now if it was passed over)
        let pick = gather(app, n, &|p| !lazy.contains(&p)).and_then(|eager| picked_ports(d, &snap.params, &eager, &|p| app.graph.fed_by(id, p).is_some()));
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
    if let Some(why) = refused(app, n, &ins) {
        return Step::Stop(why);
    }
    let layout = if d.boxes().is_some() { layout_of(app, n) } else { snap.layout.clone() };
    // (what goes to the backend goes by what the node shows, which the model lists can change)
    let lacks = if remote_op(op) { lacks_with(app, n, &ins) } else { HashSet::new() };
    let mut hidden: Vec<&str> = lacks.iter().copied().collect();
    hidden.sort_unstable();
    hidden.extend(n.told.auto.iter().map(|x| x.1.as_str()));
    let key = node_key(op, &snap.params, &layout, &ins, own_hash(app, n), &(n_api::marks(app, n) + &hidden.join(" ")));
    // (one that may answer otherwise each time is asked at every run)
    let key = if d.anew { imgops::fnv64(format!("{key} {}", app.graph.run.as_ref().map_or(0, |r| r.no)).as_bytes()) } else { key };
    let taken = |k: usize| n.wired_out >> k.min(127) & 1 == 1;
    let filled = match d.does() {
        // (a plugin's functions give what they give: all of it is asked for)
        _ if d.functions().next().is_some() => n.outs.iter().any(Option::is_some),
        // (it made what somebody took then: more is made when somebody takes more)
        Does::Backend(_) => n.outs.iter().any(Option::is_some) && n.outs.iter().enumerate().all(|(k, o)| o.is_some() || !taken(k) || lacks.contains(d.outputs[k].key)),
        _ if d.ability() == Some(Do::VideoSplit) => n.outs.iter().enumerate().all(|(k, o)| o.is_some() || !taken(k)),
        Does::Api(_) | Does::Custom => n.outs.iter().all(Option::is_some),
        // (what a node of this machine left out it leaves out again: no numbers in a table's column of words)
        _ => n.outs.is_empty() || n.outs.iter().any(Option::is_some),
    };
    let complete = n.outs.len() == d.outputs.len() && filled && (!d.output_node || !d.outputs.is_empty() || !n.shown.is_empty() || !n.texts.is_empty());
    if !force && n.made_from == key && complete {
        if let Some(n) = app.graph.node_mut(id) {
            n.state = State::Cached;
        }
        return Step::Next;
    }
    match d.does() {
        Does::Nothing | Does::Service(_) => Step::Stop(d.lost.unwrap_or("a node without a step").into()),
        Does::Api(_) | Does::Custom => n_api::step(app, id, op, &snap.params, ins, key, force),
        Does::Backend(_) if d.steps.len() == 1 => ask(app, id, &snap.params, &layout, ins, &lacks, key, None),
        does => {
            if let Some(n) = app.graph.node_mut(id) {
                n.state = State::Running;
            }
            let origin = app.graph.run.as_ref().and_then(|r| r.origin.clone());
            let dirs = Dirs { outputs: app.outputs_dir(), temp: app.temp_dir(), inputs: app.inputs_dir(), origin };
            let Some(own) = app.graph.node(id).map(|n| own_of(app, n)) else { return Step::Next };
            let params = snap.params;
            let tab = app.graph.tab;
            app.spawn(move |task| {
                let t0 = Instant::now();
                let place = own.plugin.clone();
                let made = run_steps(d, &params, &ins, own, &dirs);
                let ms = t0.elapsed().as_millis() as u64;
                task.post(move |app| {
                    app.in_tab(tab, move |app| match made {
                        // (what it does here was for what the backend does with it)
                        Ok((_, steps, table)) if matches!(does, Does::Backend(_)) => {
                            let Some(at) = d.steps.iter().position(|s| matches!(s.does, Does::Backend(_))) else { return };
                            let (ins, after) = match table.zip(place) {
                                Some((table, place)) => (table.for_backend(d), Some(After { from: at + 1, params: params.clone(), ins, table, place, dirs })),
                                None => (handed_on(&d.steps[at], &ins, &steps), None),
                            };
                            if app.graph.run.as_ref().is_none_or(|r| r.order.get(r.at) != Some(&id)) {
                                return;
                            }
                            match ask(app, id, &params, &layout, ins, &lacks, key, after) {
                                Step::Next | Step::Again => next(app),
                                Step::Wait(_) => {}
                                Step::Stop(e) => fail(app, id, e),
                            }
                        }
                        Ok((o, ..)) => local_done(app, id, o, key, ms),
                        Err(e) => fail(app, id, e),
                    });
                });
            });
            Step::Wait(Wait::Work)
        }
    }
}

/// A loader's picture has been read (or cannot be): a run that waits for it goes on.
pub(super) fn read_in(app: &mut App, id: u64) {
    if let Some(n) = app.graph.node_mut(id) {
        n.reading = false;
    }
    if let Some(r) = app.graph.run.as_mut().filter(|r| r.wait == Wait::Picture && r.order.get(r.at) == Some(&id)) {
        r.wait = Wait::None;
        advance(app);
    }
}

/// The node at hand is done: the run goes on with the one after it.
pub(super) fn next(app: &mut App) {
    if let Some(r) = app.graph.run.as_mut() {
        r.at += 1;
        r.switches = 0;
        r.wait = Wait::None;
    }
    advance(app);
}

/// A node's values with what its model makes of them: which of its family's it is, the options as it has them, the files that are its own.
pub(super) fn with_its_model(app: &App, n: &Node, p: &Params) -> Params {
    let mut p = p.clone();
    if let Some(k) = follow::model_of(app, n).map(|m| m["kind"].clone()).filter(Value::is_string) {
        p.insert(remote::KIND_KEY.into(), k);
    }
    if !n.told.own.is_empty() {
        p.insert(own::NOW.into(), n.told.own.iter().copied().collect());
    }
    for (k, file) in &n.told.auto {
        if p.get(*k).and_then(Value::as_str).is_none_or(str::is_empty) {
            p.insert((*k).into(), json!(file));
        }
    }
    p
}

/// What a plugin's node does here once its function on the backend is done: the functions behind that one, on what there is by then.
struct After {
    from: usize,
    params: Params,
    ins: Vec<Option<Data>>,
    table: Table,
    place: crate::plugins::Place,
    dirs: Dirs,
}

impl After {
    /// Off the UI thread.
    fn done(mut self, d: &Def, made: LocalOut) -> Result<LocalOut, String> {
        self.table.back(d, made.outs);
        #[cfg(not(target_family = "wasm"))]
        let table = super::local::functions(d, self.from, &self.params, &self.ins, self.table, &self.place, &self.dirs)?;
        #[cfg(target_family = "wasm")]
        let table = self.table;
        Ok(LocalOut { outs: table.outs(d), shown: Vec::new(), texts: Vec::new() })
    }
}

/// The backend's part of a node: one that hands on what the backend is to do hands on its piece of the graph, one that makes something for this
/// machine asks for it.
#[allow(clippy::too_many_arguments)]
fn ask(app: &mut App, id: u64, p: &Params, layout: &[LayoutBox], ins: Vec<Option<Data>>, lacks: &HashSet<&'static str>, key: u64, after: Option<After>) -> Step {
    let Some(op) = app.graph.node(id).map(|n| n.op) else { return Step::Next };
    let Does::Backend(kind) = def(op).does() else { return Step::Next };
    let p = app.graph.node(id).map_or_else(|| p.clone(), |n| with_its_model(app, n, p));
    let p = &p;
    let (nid, nodes) = match remote::build(op, kind, p, layout, &ins, lacks) {
        Ok(x) => x,
        Err(e) => return Step::Stop(e),
    };
    if asks_backend(op) {
        return step_backend(app, id, op, p, &ins, nid, nodes, lacks, key, after);
    }
    if let Some(n) = app.graph.node_mut(id) {
        n.outs = remote::outputs(op, &nid, &nodes);
        n.made_from = key;
        n.ms = None;
        n.state = State::Done;
    }
    if let Some(r) = app.graph.run.as_mut() {
        r.made += 1;
    }
    Step::Next
}

/// A job that shows a file.
pub(super) fn file_job(app: &mut App, ty: Ty, path: std::path::PathBuf) -> u64 {
    let job = app.next_key();
    app.jobs.insert(job, crate::app::Job { state: "done".into(), kind: Some(ty), file: Some(path), ..crate::app::Job::default() });
    job
}

pub(super) fn local_done(app: &mut App, id: u64, o: LocalOut, key: u64, ms: u64) {
    let shows = app.graph.node(id).is_none_or(|n| def(n.op).preview);
    let shown: Vec<u64> = o
        .shown
        .into_iter()
        .map(|s| match s {
            Shown::Picture(pic, natural, png, file) => show_job(app, pic, natural, png, file),
            // (a sound comes the same way)
            Shown::Video(path) => match crate::outputs::played(&path) {
                Some(Ty::Audio) => file_job(app, Ty::Audio, path),
                _ => {
                    let job = app.next_key();
                    app.jobs.insert(job, crate::app::Job { state: "done".into(), video: true, file: Some(path), ..crate::app::Job::default() });
                    job
                }
            },
            Shown::File(ty, path) => file_job(app, ty, path),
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

/// The outputs a request asks for: those somebody takes, else the first there is.
pub(super) fn asked_outputs(n: &Node, lacks: &HashSet<&'static str>) -> Vec<usize> {
    let d = def(n.op);
    let there: Vec<usize> = (0..d.outputs.len()).filter(|k| !lacks.contains(d.outputs[*k].key)).collect();
    let taken: Vec<usize> = there.iter().copied().filter(|k| n.wired_out >> k.min(&127) & 1 == 1).collect();
    if taken.is_empty() { there.into_iter().take(1).collect() } else { taken }
}

/// Whether each step's picture is asked for: it shows in the Preview the node's output is wired to (without one none is made), where the node
/// has no switch for it that is off.
pub(super) fn step_preview(g: &Graph, id: u64, p: &Params) -> bool {
    let seen = g.run_wires().iter().any(|w| w.from == id && g.node(w.to).is_some_and(|n| def(n.op).preview));
    seen && g.node(id).and_then(|n| def(n.op).step_preview).is_none_or(|k| p.get(k).and_then(Value::as_bool).unwrap_or(true))
}

/// A node that makes something for this machine: its piece of the backend's graph sent, its progress followed, what it made
/// fetched (and saved) for what follows.
#[allow(clippy::too_many_arguments)]
fn step_backend(app: &mut App, id: u64, op: Op, p: &Params, ins: &[Option<Data>], nid: String, nodes: BTreeMap<String, Arc<remote::RNode>>, lacks: &HashSet<&'static str>, key: u64, after: Option<After>) -> Step {
    if !app.demo && app.conn.link != Link::Online {
        return Step::Stop("还没连上服务端".into());
    }
    let Some(n) = app.graph.node(id) else { return Step::Next };
    let slots = match &after {
        None => asked_outputs(n, lacks),
        // (all it can give: a function here may need it)
        Some(_) => def(op).outputs.iter().chain(&def(op).between).enumerate().filter(|(_, s)| matches!(s.ty, Ty::Image | Ty::Mask | Ty::Text)).map(|x| x.0).collect(),
    };
    let asked: Vec<(String, usize)> = slots.iter().map(|k| (nid.clone(), *k)).collect();
    let endpoint = app.conn.endpoint.clone();
    if endpoint.is_none() && !app.demo {
        return Step::Stop("还没连上服务端".into());
    }
    let job = app.next_key();
    app.jobs.insert(job, crate::app::Job { state: "sending".into(), ..crate::app::Job::default() });
    if let Some(n) = app.graph.node_mut(id) {
        n.job = Some(job);
        n.pending = vec![job];
        n.progress = (0, 1);
        n.state = State::Running;
    }
    let ids = ran_by(&app.graph, id, &nid, &nodes);
    wait_for_backend(app, id, &ids);
    let out_dir = app.temp_dir();
    let tab = app.graph.tab;
    let preview = step_preview(&app.graph, id, p);
    // (a text: what its outputs feed shows it as it comes, from the start)
    for t in text_shows(app, id, None) {
        if let Some(n) = app.graph.node_mut(t) {
            n.texts.clear();
        }
    }
    let demo = app.demo.then(|| demo_order(app, id, &ids));
    let ins = if app.demo { ins.to_vec() } else { Vec::new() };
    // (as it is now: the library in use can be another by the time the answer is there)
    let d = def(op);
    app.spawn(move |task| {
        let on_text = |task: &crate::app::Task, k: usize, i: usize, t: String| {
            task.post(move |app| {
                app.in_tab(tab, move |app| stream_text(app, id, job, k, i, t));
            });
        };
        let on_node = |task: &crate::app::Task, node: String, e: NodeEvent| {
            let Some(at) = ids.get(&node).cloned() else { return };
            task.post(move |app| {
                app.in_tab(tab, move |app| node_event(app, id, job, &at, e));
            });
        };
        let made = match (demo, endpoint) {
            (Some(order), _) => {
                demo_events(&task, tab, id, job, &order);
                crate::demo::made(d, &nodes, &nid, &ins, &slots, key, &out_dir, &|k, i, t| on_text(&task, k, i, t))
            }
            (None, Some(endpoint)) => jobs::run_graph(&task, &endpoint, job, &nodes, &asked, preview, out_dir, &on_text, &on_node),
            (None, None) => Err("还没连上服务端".into()),
        };
        let ms = made.as_ref().map_or(0, |r| r.took.get(&nid).copied().unwrap_or(r.ms));
        let made = made.and_then(|r| taken(d, &slots, r)).and_then(|o| if let Some(a) = after { a.done(d, o) } else { Ok(o) });
        task.post(move |app| {
            // (what it kept on the backend's machine can be chosen from now on)
            if d.renews && made.is_ok() {
                crate::conn::load_models(app);
            }
            app.in_tab(tab, move |app| n_api::done(app, id, job, made, key, ms));
        });
    });
    Step::Wait(Wait::Work)
}

/// An empty list of a kind.
fn nothing(ty: Ty) -> Data {
    match ty {
        Ty::Image => Data::Image(Vec::new()),
        Ty::Mask => Data::Mask(Vec::new()),
        Ty::Video => Data::Video(Vec::new()),
        Ty::Audio => Data::Audio(Vec::new()),
        Ty::Number => Data::Number(Vec::new()),
        Ty::Bool => Data::Bool(Vec::new()),
        Ty::Text => Data::Text(Vec::new()),
        t => Data::Files(t, Vec::new()),
    }
}

/// What a request made as the node's outputs (`slots`: the output each thing asked for is). One that was not asked for is not there, one that
/// nothing came for is empty. Off the UI thread: it decodes the pictures.
pub(super) fn taken(d: &Def, slots: &[usize], r: jobs::Ran) -> Result<LocalOut, String> {
    let mut outs: Vec<Option<Data>> = d.outputs.iter().chain(&d.between).enumerate().map(|(k, s)| slots.contains(&k).then(|| nothing(s.ty))).collect();
    let mut failure = None;
    for m in r.made {
        failure = failure.or(m.error);
        let k = slots.get(m.at).copied().unwrap_or(0);
        let shown = m.shown;
        // (a video, where the output is of the kind of what came in)
        if m.video && d.outputs.get(k).is_some_and(|s| !s.follows.is_empty()) && !matches!(outs[k], Some(Data::Video(_))) {
            outs[k] = Some(Data::Video(Vec::new()));
        }
        match outs.get_mut(k).and_then(Option::as_mut) {
            Some(Data::Image(v)) => {
                // (the pixels decoded when it came, where they are the whole picture: not decoded again)
                let held = shown.filter(|_| !crate::light::is(&m.bytes)).and_then(|(pic, (w, h))| pics::pixels(pic, (w, h)).map(|px| Px::shared(w, h, px)));
                match held.map(Ok).unwrap_or_else(|| crate::decode::open(&m.bytes).map(Px::of_img)) {
                    Ok(px) => v.push(px),
                    Err(e) => failure = failure.or(Some(format!("结果读不了：{e}"))),
                }
            }
            Some(Data::Mask(v)) => match image::load_from_memory(&m.bytes) {
                Ok(i) => v.push(Px::gray(i.to_luma8())),
                Err(e) => failure = failure.or(Some(format!("结果读不了：{e}"))),
            },
            Some(Data::Video(v) | Data::Audio(v) | Data::Files(_, v)) => v.push((m.file, imgops::hash64(&m.bytes))),
            _ => {}
        }
        if let Some((pic, _)) = shown {
            pic.release();
        }
    }
    for (k, v) in r.texts {
        if let Some(d) = outs.get_mut(k).filter(|d| d.is_some()) {
            *d = Some(match d {
                Some(Data::Number(_)) => Data::Number(v.iter().filter_map(|t| t.trim().parse().ok()).collect()),
                Some(Data::Bool(_)) => Data::Bool(v.iter().map(|t| t.trim() == "true").collect()),
                _ => Data::Text(v),
            });
        }
    }
    if outs.iter().flatten().all(|d| d.len() == 0) {
        failure = failure.or(Some("服务端这次没出结果".into()));
    }
    failure.map_or(Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() }), Err)
}

/// The nodes here that a request of node `id` (the backend's `nid`) runs, by the backend's ids: itself and the ones
/// before it. (Loaders only name files: what they name is loaded by the nodes that use it.)
fn ran_by(g: &Graph, id: u64, nid: &str, nodes: &BTreeMap<String, Arc<remote::RNode>>) -> HashMap<String, Vec<u64>> {
    let mut ids = HashMap::from([(nid.to_owned(), vec![id])]);
    let (mut from, mut seen) = (vec![id], HashSet::from([id]));
    let wires = g.run_wires();
    while let Some(to) = from.pop() {
        for w in wires.iter().filter(|w| w.to == to) {
            let Some(n) = g.node(w.from).filter(|n| seen.insert(n.id)) else { continue };
            from.push(n.id);
            let own = n.outs.iter().flatten().find_map(Data::remote).map(|r| &r.out.0).filter(|k| nodes.contains_key(*k));
            if let Some(k) = own
                && remote_op(n.op)
                && !def(n.op).inputs.iter().all(|s| s.widget.is_some())
            {
                ids.entry(k.clone()).or_default().push(n.id);
            }
        }
    }
    ids
}

/// A request of node `id` is on its way: it and the nodes before it (that did not run in this run yet) wait for the
/// backend to get to them.
fn wait_for_backend(app: &mut App, id: u64, ids: &HashMap<String, Vec<u64>>) {
    for at in ids.values().flatten() {
        if let Some(n) = app.graph.node_mut(*at)
            && (n.id == id || (n.state == State::Done && n.ms.is_none()))
        {
            n.state = State::Waiting;
        }
    }
}

/// The backend got to nodes `at` in node `id`'s request `job`: its progress shows on them, and their time is theirs.
fn node_event(app: &mut App, id: u64, job: u64, at: &[u64], e: NodeEvent) {
    if !app.graph.node(id).is_some_and(|n| n.pending.contains(&job)) {
        return;
    }
    if e == NodeEvent::Starts
        && let Some(j) = app.jobs.get_mut(&job)
    {
        (j.step, j.total) = (0, 0);
        j.stage = "running".into();
    }
    for x in at {
        let Some(n) = app.graph.node_mut(*x) else { continue };
        match e {
            NodeEvent::Starts => {
                n.state = State::Running;
                n.job = Some(job);
                n.progress = (0, 1);
                n.ms = None;
            }
            // (one that ran for an earlier request of this run keeps its time)
            NodeEvent::Kept if n.state == State::Waiting => n.state = State::Cached,
            NodeEvent::Kept => {}
            // (the node that asked is done once what it made is here)
            NodeEvent::Done(_) if *x == id => {}
            NodeEvent::Done(ms) => {
                n.state = State::Done;
                n.job = None;
                n.ms = Some(ms);
            }
        }
    }
    repaint();
}

/// The nodes that show what output `out` of node `id` (every output: None) hands on as it is made: Preview and Save
/// wired straight to it (not a caption, which is saved beside what shows).
fn text_shows(app: &App, id: u64, out: Option<usize>) -> Vec<u64> {
    let mut v: Vec<u64> = app.graph.run_wires().iter().filter(|w| w.from == id && w.port == 0 && out.is_none_or(|k| w.out == k)).map(|w| w.to).filter(|t| app.graph.node(*t).is_some_and(|n| def(n.op).preview)).collect();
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

/// Without a backend (demo scenes, tests): the nodes a request runs, in order, and whether each counts steps.
fn demo_order(app: &App, id: u64, ids: &HashMap<String, Vec<u64>>) -> Vec<(u64, bool)> {
    let run: Vec<u64> = app.graph.run.as_ref().map(|r| r.order.clone()).unwrap_or_default();
    let ran = run.into_iter().filter(|x| ids.values().flatten().any(|y| x == y)).filter_map(|x| app.graph.node(x));
    ran.filter(|n| n.id == id || n.state == State::Waiting).map(|n| (n.id, n.shows_widget("steps") && def(n.op).widget("steps").is_some())).collect()
}

/// Their progress, which takes a moment, so a run can be watched and tested.
fn demo_events(task: &crate::app::Task, tab: u64, id: u64, job: u64, order: &[(u64, bool)]) {
    for &(x, samples) in order {
        let event = |e: NodeEvent| {
            task.post(move |app| {
                app.in_tab(tab, move |app| node_event(app, id, job, &[x], e));
            });
        };
        event(NodeEvent::Starts);
        for step in 1..=if samples { 6u64 } else { 0 } {
            std::thread::sleep(std::time::Duration::from_millis(25));
            task.post(move |app| {
                if let Some(j) = app.jobs.get_mut(&job) {
                    j.stage = "sampling".into();
                    (j.step, j.total) = (step, 6);
                }
                repaint();
            });
        }
        event(NodeEvent::Done(if samples { 150 } else { 5 }));
    }
}
