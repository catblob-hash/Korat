//! The MCP tool nodes of every instance's workflows, as tools of Korat's own Agent (`agent_client::workflow_tools`):
//! what they are, told to its host whenever that changes, and the calls it makes, run here. No gateway is between; the
//! gateways are for other programs (`services`).
//!
//! A workflow registers its tools while it is open: a tab of the instance that is open. The tools of those that are not
//! are known all the same (the other instances' tabs, the tabs closed, the saved workflows): they can be picked, and a
//! call of one says that its workflow has to be opened. A call works in the workspace of its conversation it names,
//! whichever machine that is on, with that workspace's files; what it makes is kept in Korat's outputs
//! (`outputs/mcp/<n>.<ext>`, shown under 资产) and put into the workspace's `.korat/output`, or the folder it names.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use agent_client::workflow_tools::{self as host, Call, Made, NodeTool, Offered, Runner, Standing, ToolSpec, Workflow, WorkflowTool};
use serde_json::Value;

use crate::app::{App, Task};
use crate::graph::tool::{self, Caller, Piece};
use crate::graph::{self, Graph};
use crate::tool_words::{self as words, Words};

/// What the window knows of the workflows' tools.
#[derive(Default)]
pub struct Shelf {
    /// by instance and tab: the tools as they were last seen, in the window or in the tab's file
    known: HashMap<(u64, u64), Vec<NodeTool>>,
    /// the saved workflows' tools, and which state of the library they are of
    library: Vec<(String, Vec<NodeTool>)>,
    library_at: Option<u64>,
    /// files are being read
    reading: bool,
    /// what the host was told last
    told: Option<Offered>,
}

/// The tools of a workflow, in the order of their nodes.
fn tools_of(g: &Graph) -> Vec<NodeTool> {
    g.nodes.iter().filter(|n| graph::is_service(n.op, graph::Service::Tool)).map(|n| NodeTool { node: n.id, spec: tool::spec(g, n), on: n.flag("enabled") }).collect()
}

/// Tells the host what the workflows register, when that changed. Nothing is said while a workflow is still to be read:
/// a tool not found is one that was deleted.
pub fn look(app: &mut App) {
    let shelf = &mut app.tools;
    for g in std::iter::once(&app.graph).chain(app.parked.values()).filter(|g| g.loaded && !g.fresh) {
        let now = tools_of(g);
        if shelf.known.get(&(g.instance, g.tab)) != Some(&now) {
            shelf.known.insert((g.instance, g.tab), now);
        }
    }
    let mut unread: Vec<(u64, u64, PathBuf)> = Vec::new();
    for i in &app.saved.instances {
        for (t, closed) in i.tabs.iter().map(|t| (t, false)).chain(i.closed.iter().map(|t| (t, true))) {
            if !shelf.known.contains_key(&(i.id, t.id)) {
                let path = if closed { graph::closed_path(&app.data_dir, i.id, t.id) } else { graph::tab_path(&app.data_dir, i.id, t.id) };
                unread.push((i.id, t.id, path));
            }
        }
    }
    let library = crate::library::state();
    let stale = shelf.library_at != Some(library);
    if (stale || !unread.is_empty()) && !shelf.reading {
        shelf.reading = true;
        read(app, unread, stale.then_some(library));
        return;
    }
    if stale || !unread.is_empty() {
        return;
    }
    let mut workflows = Vec::new();
    for i in &app.saved.instances {
        let open = app.open == Some(i.id);
        let mut names: Vec<&str> = Vec::new();
        for (t, closed) in i.tabs.iter().map(|t| (t, false)).chain(i.closed.iter().rev().map(|t| (t, true))) {
            // (closed, and there again under another number: opened anew from the library)
            if closed && !t.saved.is_empty() && names.contains(&t.saved.as_str()) {
                continue;
            }
            names.push(&t.saved);
            let tools = shelf.known.get(&(i.id, t.id)).cloned().unwrap_or_default();
            workflows.push(Workflow { instance: i.id, instance_name: i.name.clone(), id: t.id, saved: t.saved.clone(), name: t.title.clone(), open: open && !closed, tools });
        }
    }
    let now = Offered { workflows, library: shelf.library.clone() };
    if shelf.told.as_ref() != Some(&now) {
        host::offer(now.clone());
        shelf.told = Some(now);
        fluent::el::repaint();
    }
}

/// Reads the tools in the files of tabs never seen, and the library's (`library`: the state it is in now).
fn read(app: &App, tabs: Vec<(u64, u64, PathBuf)>, library: Option<u64>) {
    let dir = app.data_dir.clone();
    let libraries: std::collections::HashMap<u64, String> = app.saved.instances.iter().map(|i| (i.id, i.nodes.clone())).collect();
    app.spawn(move |task| {
        // (a tab closed a moment ago: on its way to the disk)
        crate::app::flush_writes();
        let of = |path: &Path, instance: u64, tab: u64| {
            let read = || graph::tools_graph_in(path, instance, tab).map(|g| tools_of(&g)).unwrap_or_default();
            // (what a parameter is goes by what it is wired to, a node its own instance may have alone)
            let own = || libraries.get(&instance).filter(|id| **id != graph::library::active().id).and_then(|id| crate::nodes::kept(&dir, id));
            match read() {
                tools if tools.is_empty() => tools,
                tools => own().map_or(tools, |l| graph::library::with(l, read)),
            }
        };
        let found: Vec<((u64, u64), Vec<NodeTool>)> = tabs.iter().map(|(i, t, path)| ((*i, *t), of(path, *i, *t))).collect();
        let saved = library.map(|state| {
            let all = crate::library::list(&dir).into_iter().map(|name| (of(&crate::library::path_of(&dir, &name), 0, 0), name));
            (state, all.filter(|(tools, _)| !tools.is_empty()).map(|(tools, name)| (name, tools)).collect())
        });
        task.post(move |app| {
            let shelf = &mut app.tools;
            shelf.reading = false;
            for (at, tools) in found {
                // (opened meanwhile: as the window has it)
                shelf.known.entry(at).or_insert(tools);
            }
            if let Some((state, tools)) = saved {
                (shelf.library_at, shelf.library) = (Some(state), tools);
            }
            fluent::el::repaint();
        });
    });
}

// ---------------------------------------------------------------- a call

/// Runs the Agent's calls, on the threads its host makes them from.
pub struct Desk(pub Task);

impl Runner for Desk {
    fn declare(&self, spec: &ToolSpec, profile: &str) -> (String, Value) {
        let w = Words::of(Some(profile));
        (tool::about(spec, &w), tool::schema(&spec.params, Caller::Agent, &w))
    }

    fn ready(&self, tool: &WorkflowTool, profile: &str) -> Result<(), String> {
        tab_of(host::offered().as_deref(), tool, &Words::of(Some(profile))).map(drop)
    }

    fn call(&self, call: Call<'_>) -> Result<Made, String> {
        run(&self.0, host::offered().as_deref(), call)
    }
}

/// The open tab a tool runs in now; what keeps it from running is said in `w`'s words.
fn tab_of(offered: Option<&Offered>, tool: &WorkflowTool, w: &Words) -> Result<u64, String> {
    let closed = |workflow: &str, instance: &str| Err(w.say(words::ERROR_NOT_OPEN, &[("workflow", workflow), ("instance", instance)]));
    let Some(offered) = offered else { return closed(&tool.workflow, &tool.instance) };
    match (offered.standing(tool), offered.at(&tool.place)) {
        (Standing::Open, Some((_, Some(tab)))) => Ok(tab.id),
        (Standing::Closed, Some((_, Some(tab)))) if tab.open => Err(w.say(words::ERROR_OFF, &[("workflow", &tab.name)])),
        (Standing::Closed, Some((_, Some(tab)))) => closed(&tab.name, &tab.instance_name),
        (Standing::Closed, _) => closed(&tool.workflow, &tool.instance),
        _ => Err(w.text(words::ERROR_GONE, "")),
    }
}

/// Has the window do `f`, and waits for its answer: `None` when the call is stopped, or the window leaves.
fn ask<T: Send + 'static>(task: &Task, cancelled: &dyn Fn() -> bool, f: impl FnOnce(&mut App) -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = channel();
    task.post(move |app| drop(tx.send(f(app))));
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(v) => return Some(v),
            Err(RecvTimeoutError::Timeout) if !cancelled() => {}
            Err(_) => return None,
        }
    }
}

fn run(task: &Task, offered: Option<&Offered>, call: Call<'_>) -> Result<Made, String> {
    let w = Words::of(Some(call.profile));
    let tab = tab_of(offered, call.tool, &w)?;
    let node = call.tool.place.node;
    let stopped = || w.text(words::ERROR_STOPPED, "");
    if (call.cancelled)() {
        return Err(stopped());
    }
    let gone = || w.text(words::ERROR_GONE, "");
    // (what it takes, from the graph as it is now)
    let now = ask(task, call.cancelled, move |app| {
        let (temp, kept) = (app.data_dir.join("tool-inputs"), app.outputs_dir().join("mcp"));
        app.in_tab(tab, |app| {
            let g = &app.graph;
            g.node(node).filter(|n| graph::is_service(n.op, graph::Service::Tool)).map(|n| (tool::params(g, node), tool::spec(g, n)))
        })
        .flatten()
        .map(|(params, spec)| (params, spec, temp, kept))
    });
    let (params, spec, temp, kept) = now.ok_or_else(stopped)?.ok_or_else(gone)?;
    if !call.tool.spec.same_call(&spec) {
        return Err(gone());
    }
    let values = tool::values(&params, &Value::Object(call.input.clone()), &temp, &|path| call.files.open(path), &w)?;
    let (reply, results) = channel();
    let queued = ask(task, call.cancelled, move |app| app.in_tab(tab, |app| (graph::origin_of(app), graph::enqueue_tool(app, node, values, reply)))).flatten();
    let (origin, no) = queued.map_or((None, None), |(origin, no)| (origin, Some(no)));
    let data = loop {
        match results.recv_timeout(Duration::from_millis(50)) {
            Ok(r) => break r?,
            Err(RecvTimeoutError::Disconnected) => return Err(stopped()),
            Err(RecvTimeoutError::Timeout) if (call.cancelled)() => {
                task.post(move |app| {
                    app.in_tab(tab, |app| graph::withdraw(app, no.unwrap_or_default()));
                });
                return Err(stopped());
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    };
    let folder = call.input.get(tool::OUTPUT_DIR).and_then(Value::as_str);
    let mut made = Made::default();
    let mut said: Vec<String> = Vec::new();
    for piece in tool::results(&data, &kept, &mut |file, ext| {
        if let Some(text) = &origin {
            crate::origin::mark(file, text);
        }
        Some(call.files.save(folder, file, ext))
    }, &w) {
        match piece {
            Piece::Text(t) | Piece::File { said: t, .. } => said.push(t),
            Piece::Picture(png) => made.pictures.push(png),
        }
    }
    made.text = said.join("\n");
    Ok(made)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use agent_client::workflow_tools::{Files, Given};
    use serde_json::json;

    use super::*;
    use crate::graph::Op;
    use crate::instances;

    fn temp_dir(what: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!("korat-native-{what}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::SeqCst)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The tools as the host was told of them last, once nothing is being read any more.
    fn told(app: &mut App) -> Offered {
        for _ in 0..500 {
            app.tick();
            look(app);
            if !app.tools.reading {
                return app.tools.told.clone().expect("told");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the workflows are never read");
    }

    /// A tab with one tool that needs no backend: a picture in, scaled to 4 × 3, back out.
    fn shrink(app: &mut App) -> u64 {
        let g = &mut app.graph;
        g.nodes.clear();
        g.wires.clear();
        let (tool, scale) = (g.add(Op::McpTool, 0.0, 0.0), g.add(Op::Resize, 400.0, 0.0));
        g.connect(tool, 0, scale, 0).unwrap();
        g.connect(scale, 0, tool, 1).unwrap();
        for (node, key, v) in [(tool, "name", json!("shrink")), (tool, "about", json!("Makes it small.")), (scale, "width", json!(4.0)), (scale, "height", json!(3.0))] {
            g.node_mut(node).unwrap().params.insert(key.into(), v);
        }
        g.loaded = true;
        tool
    }

    fn picked(offered: &Offered, workflow: usize, node: u64) -> WorkflowTool {
        host::declared(&offered.pick(&[], &offered.workflows[workflow], node), Some(offered)).remove(0)
    }

    /// The folder of a conversation, as the host has its files.
    struct Folder(PathBuf);

    impl Files for Folder {
        fn open(&self, path: &str) -> Result<Given, String> {
            let path = self.0.join(path);
            if path.is_file() { Ok(Given::Here(path)) } else { Err("not a file".into()) }
        }

        fn save(&self, folder: Option<&str>, file: &Path, ext: &str) -> Result<String, String> {
            let dir = self.0.join(folder.unwrap_or(".korat/output"));
            host::place_numbered(&dir, ext, |to| std::fs::copy(file, to).map(|_| ())).map(|p| p.display().to_string()).map_err(|e| e.to_string())
        }
    }

    /// A call, as the host makes it from a thread of its own while the window goes on.
    fn call(app: &mut App, tool: &WorkflowTool, input: Value, folder: &Path, stop: Option<&AtomicBool>) -> Result<Made, String> {
        let (task, offered, files) = (app.task(), app.tools.told.clone(), Folder(folder.into()));
        let input = input.as_object().unwrap().clone();
        std::thread::scope(|s| {
            let made = s.spawn(move || run(&task, offered.as_ref(), Call { tool, input: &input, profile: "", files: &files, cancelled: &|| stop.is_some_and(|x| x.load(Ordering::SeqCst)) }));
            for _ in 0..2000 {
                app.tick();
                if made.is_finished() {
                    return made.join().unwrap();
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("the call never ends");
        })
    }

    /// A run of the tab that never ends.
    fn endless() -> graph::Run {
        graph::Run { no: 0, label: String::new(), order: Vec::new(), snap: HashMap::new(), force: Default::default(), at: 0, wait: graph::Wait::None, switches: 0, started: std::time::Instant::now(), made: 0, deferred: Default::default(), tool: None, origin: None }
    }

    /// What every instance's workflows register: open while its instance and its tab are, there all the same when they
    /// are closed, and still where the workflow is saved.
    #[test]
    fn the_host_is_told_what_the_workflows_register() {
        let dir = temp_dir("told");
        let mut app = App::new(dir.clone(), Arc::new(|| {}));
        let conn = crate::conn::ConnSettings { host: "nowhere.invalid".into(), ..Default::default() };
        let (one, two) = (instances::add(&mut app, "画图机".into(), conn.clone()), instances::add(&mut app, "空机".into(), conn));
        app.load_instance(one);
        let tool = shrink(&mut app);
        let first = app.graph.tab;
        let at = |o: &Offered, tab: u64| o.workflows.iter().find(|w| w.id == tab).map(|w| (w.instance, w.open, w.tools.iter().map(|t| (t.node, t.spec.id.clone(), t.on)).collect::<Vec<_>>()));
        assert_eq!(at(&told(&mut app), first), Some((one, true, vec![(tool, "shrink".into(), true)])));
        let mine = picked(app.tools.told.as_ref().unwrap(), 0, tool);
        assert_eq!((mine.name.as_str(), mine.instance.as_str()), ("shrink", "画图机"));
        // edited: told again; its node switched off: closed
        app.graph.node_mut(tool).unwrap().params.insert("about".into(), json!("Makes it tiny."));
        assert_eq!(told(&mut app).workflows[0].tools[0].spec.about, "Makes it tiny.");
        app.graph.node_mut(tool).unwrap().params.insert("enabled".into(), json!(false));
        assert_eq!(told(&mut app).standing(&mine), Standing::Closed);
        app.graph.node_mut(tool).unwrap().params.insert("enabled".into(), json!(true));
        // another tab before it: it is open all the same
        instances::new_tab(&mut app);
        assert_eq!(told(&mut app).standing(&mine), Standing::Open);
        // closed, then opened again
        instances::close_tab(&mut app, first);
        assert_eq!(told(&mut app).standing(&mine), Standing::Closed);
        instances::reopen_tab(&mut app);
        assert_eq!(told(&mut app).standing(&mine), Standing::Open);
        // the other instance opened: this one's are closed
        app.close_instance(false);
        app.load_instance(two);
        assert_eq!(told(&mut app).standing(&mine), Standing::Closed);
        // another window of the same data, which never had its tab: read from its file
        app.close_instance(false);
        crate::app::flush_writes();
        let mut again = App::new(dir, Arc::new(|| {}));
        let offered = told(&mut again);
        assert_eq!((offered.standing(&mine), at(&offered, first).unwrap().2.len()), (Standing::Closed, 1));
        // its node deleted: gone
        again.load_instance(one);
        instances::switch_tab(&mut again, first);
        again.graph.nodes.retain(|n| n.op != Op::McpTool);
        assert_eq!(told(&mut again).standing(&mine), Standing::Gone);
        crate::app::flush_writes();
    }

    /// A call runs in the workflow, with the files of its conversation, and puts what it made into its folder; what
    /// cannot run says why, and nothing of what it was.
    #[test]
    fn a_call_works_in_its_conversations_folder() {
        let (dir, ws) = (temp_dir("call"), temp_dir("ws"));
        let mut app = App::new(dir.clone(), Arc::new(|| {}));
        let inst = instances::add(&mut app, "画图机".into(), crate::conn::ConnSettings { host: "nowhere.invalid".into(), ..Default::default() });
        app.load_instance(inst);
        let node = shrink(&mut app);
        let tab = app.graph.tab;
        let tool = picked(&told(&mut app), 0, node);
        std::fs::write(ws.join("in.png"), crate::imgops::png_rgba(8, 6, &[200; 8 * 6 * 4])).unwrap();
        let param = tool.spec.params[0].name.clone();
        let made = call(&mut app, &tool, json!({ &param: "in.png" }), &ws, None).unwrap();
        let placed = ws.join(".korat/output/1.png");
        assert_eq!(made.text, placed.display().to_string());
        assert_eq!(image::open(&placed).unwrap().to_rgba8().dimensions(), (4, 3));
        // (the files remember the workflow; the picture itself goes to the model)
        assert_eq!(made.pictures, [crate::origin::without(&placed).unwrap()]);
        assert_eq!(std::fs::read(app.outputs_dir().join("mcp/1.png")).unwrap(), std::fs::read(&placed).unwrap());
        // a folder named; what it does not take
        let made = call(&mut app, &tool, json!({ &param: "in.png", "output_dir": "art" }), &ws, None).unwrap();
        assert_eq!(made.text, ws.join("art/1.png").display().to_string());
        assert!(call(&mut app, &tool, json!({}), &ws, None).unwrap_err().ends_with(" is required"));
        assert!(call(&mut app, &tool, json!({ &param: "no.png" }), &ws, None).unwrap_err().contains("not a file"));
        // stopped before it began
        assert_eq!(call(&mut app, &tool, json!({ &param: "in.png" }), &ws, Some(&AtomicBool::new(true))).unwrap_err(), "Stopped by the user.");
        assert!(app.graph.queue.is_empty());
        // stopped by who called, and stopped here, while it runs (behind another run of its tab)
        app.graph.run = Some(endless());
        let stop = AtomicBool::new(false);
        let said = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(150));
                stop.store(true, Ordering::SeqCst);
            });
            call(&mut app, &tool, json!({ &param: "in.png" }), &ws, Some(&stop)).unwrap_err()
        });
        app.tick();
        assert_eq!((said.as_str(), app.graph.queue.len()), ("Stopped by the user.", 0));
        let task = app.task();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            task.post(|app| app.graph.queue.clear());
        });
        assert_eq!(call(&mut app, &tool, json!({ &param: "in.png" }), &ws, None).unwrap_err(), "Stopped by the user.");
        app.graph.run = None;
        // its node switched off; its parameters another node's; deleted
        app.graph.node_mut(node).unwrap().params.insert("enabled".into(), json!(false));
        told(&mut app);
        assert!(call(&mut app, &tool, json!({ &param: "in.png" }), &ws, None).unwrap_err().contains("switched off"));
        app.graph.node_mut(node).unwrap().params.insert("enabled".into(), json!(true));
        let before = told(&mut app);
        let text = app.graph.add(Op::TextBox, 0.0, 500.0);
        let port = graph::widget_input(Op::TextBox, "text").unwrap();
        app.graph.connect(node, 1, text, port).unwrap();
        // (changed since the host was told: the call finds it out)
        assert_eq!(before.standing(&tool), Standing::Open);
        assert_eq!(call(&mut app, &tool, json!({ &param: "in.png" }), &ws, None).unwrap_err(), "This tool is no longer available.");
        assert_eq!(told(&mut app).standing(&tool), Standing::Gone);
        app.graph.nodes.retain(|n| n.id != node);
        told(&mut app);
        assert_eq!(call(&mut app, &tool, json!({ &param: "in.png" }), &ws, None).unwrap_err(), "This tool is no longer available.");
        // its tab closed: what to open is said
        let node = shrink(&mut app);
        let tool = picked(&told(&mut app), 0, node);
        instances::new_tab(&mut app);
        instances::close_tab(&mut app, tab);
        told(&mut app);
        let said = call(&mut app, &tool, json!({ &param: "in.png" }), &ws, None).unwrap_err();
        assert!(said.contains(&tool.workflow) && said.contains("画图机") && said.contains("opened in Korat"), "{said}");
        crate::app::flush_writes();
    }
}
