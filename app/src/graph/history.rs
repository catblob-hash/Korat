//! Undo and redo, per tab, ComfyUI's way (its change tracker): the workflow as it stands (nodes with their widgets,
//! places and sizes, wires, packs, groups; not the view, the selection or what was made) is taken after each change,
//! and undo puts the one before back.
//!
//! A change is what a save says ([`super::save`]); the canvas takes the state once the change is over ([`settle`]),
//! so a drag or a typed word is one step. What the app changes by itself ([`super::save_auto`]: a chain's family and
//! the values that follow it, seeds drawn anew by a run, a picture read in) goes into the step it follows, not a step
//! of its own. A Load Image brought back keeps the mask painted on it: the masks of the nodes taken away are kept a while.

use std::cell::Cell;

use super::*;

/// How many steps back undo goes.
const STEPS: usize = 100;
/// How many masks of Load Image nodes taken away are kept for an undo that brings them back.
const LOST_MASKS: usize = 16;

const USER: u8 = 1;
const AUTO: u8 = 2;

#[derive(Default)]
pub struct History {
    past: Vec<String>,
    future: Vec<String>,
    /// The state the last step left (None: not taken yet).
    now: Option<String>,
    /// What changed since: the user (a step), the app (into the step under way).
    dirty: Cell<u8>,
    /// Masks of Load Image nodes taken away: (node, its file, the mask).
    lost: Vec<(u64, String, GrayImage)>,
}

impl History {
    pub fn can_undo(&self) -> bool {
        !self.past.is_empty() || self.dirty.get() & USER != 0
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub(super) fn changed(&self, by_user: bool) {
        self.dirty.set(self.dirty.get() | if by_user { USER } else { AUTO });
    }

    /// A mark of the state the last step left (0: none yet); a tab of a saved workflow keeps the one it was saved
    /// at, and differs from it when changed since.
    pub fn mark(&self) -> u64 {
        self.now.as_deref().map(fnv).unwrap_or(0)
    }
}

/// The mark of the workflow as it is now (see [`History::mark`]).
pub fn mark_of(g: &Graph) -> u64 {
    fnv(&doc(g))
}

fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h.max(1)
}

#[derive(Serialize, Deserialize)]
struct DocNode {
    id: u64,
    op: String,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    title: String,
    params: Params,
    layout: Vec<LayoutBox>,
    pack: u64,
    #[serde(default)]
    collapsed: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    bypassed: bool,
    /// [`needs::From`]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    from: Option<(Option<(String, String)>, Vec<Value>)>,
}

#[derive(Serialize, Deserialize)]
struct Doc {
    nodes: Vec<DocNode>,
    wires: Vec<Wire>,
    packs: Vec<Pack>,
    groups: Vec<Group>,
}

/// The workflow as a step keeps it (in an order of its own: raising a node is no change).
fn doc(g: &Graph) -> String {
    let mut nodes: Vec<DocNode> =
        g.nodes.iter().map(|n| DocNode { id: n.id, op: if library::is_missing(n.op) { n.op.0 } else { def(n.op).key }.to_owned(), x: n.x, y: n.y, w: n.w, h: n.h, title: n.title.clone(), params: n.params.clone(), layout: n.layout.clone(), pack: n.pack, collapsed: n.collapsed, bypassed: n.bypassed, from: (*n.from != needs::From::default()).then(|| (n.from.plugin.clone(), n.from.models.iter().map(korat_plugin_host::source::Model::says).collect())) }).collect();
    nodes.sort_by_key(|n| n.id);
    let mut wires = g.wires.clone();
    wires.sort_by_key(|w| (w.to, w.port, w.from, w.out));
    let mut packs = g.packs.clone();
    packs.sort_by_key(|p| p.id);
    let mut groups = g.groups.clone();
    groups.sort_by_key(|q| q.id);
    serde_json::to_string(&Doc { nodes, wires, packs, groups }).unwrap_or_default()
}

/// Where a tab's history starts: the workflow as it was read.
pub fn start(g: &mut Graph) {
    g.history = History { now: Some(doc(g)), ..History::default() };
}

#[cfg(test)]
impl History {
    pub fn steps_for_tests(&self) -> usize {
        self.past.len()
    }
}

#[cfg(test)]
pub fn history_start_for_tests(g: &mut Graph) {
    start(g);
}

/// Takes the state after what changed: a step of its own for a change of the user's, else into the step under way.
/// Not while something is dragged or typed: its end is the change. (Nor while a layout is edited: its boxes are in the editor.)
pub fn settle(g: &mut Graph) {
    if g.editor.as_ref().is_some_and(|e| e.kind == EditorKind::Layout) {
        return;
    }
    g.held &= g.editor.is_some() || g.combo.is_some() || g.tidied.is_some();
    if g.history.dirty.get() == 0 || g.drag != Drag::None || g.typing.is_some() || g.held {
        return;
    }
    let by_user = g.history.dirty.take() & USER != 0;
    let now = doc(g);
    let h = &mut g.history;
    match h.now.replace(now.clone()) {
        Some(was) if was != now && by_user => {
            h.past.push(was);
            if h.past.len() > STEPS {
                h.past.remove(0);
            }
            h.future.clear();
            if let Some(e) = &mut g.editor {
                e.steps = ((e.steps.0 + 1).min(STEPS), 0);
            }
        }
        _ => {}
    }
}

/// A Load Image taken away: its mask is kept a while, for an undo bringing it back.
pub(super) fn keep_mask(g: &mut Graph, n: &Node) {
    let Some(l) = n.images.first() else { return };
    let Some(m) = l.mask.as_ref().filter(|m| m.px.iter().any(|v| *v > 0)) else { return };
    let Some(img) = GrayImage::from_raw(m.w, m.h, m.px.clone()) else { return };
    let lost = &mut g.history.lost;
    lost.retain(|(id, ..)| *id != n.id);
    lost.push((n.id, l.file.clone(), img));
    if lost.len() > LOST_MASKS {
        lost.remove(0);
    }
}

/// One step back (⌘Z).
pub fn undo(app: &mut App) {
    step(app, true);
}

/// One step forward again (⌘X).
pub fn redo(app: &mut App) {
    step(app, false);
}

fn step(app: &mut App, back: bool) {
    super::close_editor(app);
    {
        let g = &mut app.graph;
        // (a colour's picker stays, and shows the colour gone back to)
        let colour = |c: &ComboOpen| g.node(c.id).is_some_and(|n| def(n.op).widgets.iter().any(|w| w.key() == c.key && matches!(w, W::Color { .. })));
        let picker = g.combo.filter(colour);
        (g.menu, g.search, g.combo, g.typing) = (None, None, picker, None);
        g.drag = Drag::None;
        g.held = false;
        g.moving.clear();
        super::shapes::typed_out(g);
    }
    settle(&mut app.graph);
    go(app, back);
}

/// Whether there is a step back, or forward again, in the editor of a node's own values.
pub fn can_in_editor(app: &App, back: bool) -> bool {
    let changed = app.graph.history.dirty.get() & USER != 0;
    app.graph.editor.as_ref().is_some_and(|e| if back { e.steps.0 > 0 || changed } else { e.steps.1 > 0 && !changed })
}

/// One step back, or forward again, in the editor of a node's own values, which stays open: as far back as it was opened.
pub fn go_in_editor(app: &mut App, back: bool) {
    app.graph.held = false;
    settle(&mut app.graph);
    let Some(e) = app.graph.editor.as_mut() else { return };
    let (done, undone) = e.steps;
    e.steps = match back {
        true if done > 0 => (done - 1, undone + 1),
        false if undone > 0 => (done + 1, undone - 1),
        _ => return,
    };
    go(app, back);
}

fn go(app: &mut App, back: bool) {
    let h = &mut app.graph.history;
    let Some(to) = (if back { h.past.pop() } else { h.future.pop() }) else {
        return;
    };
    if let Some(was) = h.now.replace(to.clone()) {
        if back { h.future.push(was) } else { h.past.push(was) }
    }
    restore(app, &to);
    // (written as it is now, not a step)
    super::save_auto(app);
    app.graph.history.dirty.set(0);
    repaint();
}

/// Puts a step's workflow back: nodes still there keep what they made and their pictures; the ones brought back read
/// their files again.
fn restore(app: &mut App, text: &str) {
    let Ok(d) = serde_json::from_str::<Doc>(text) else { return };
    let keep: HashSet<u64> = d.nodes.iter().map(|n| n.id).collect();
    let gone: Vec<u64> = app.graph.nodes.iter().filter(|n| !keep.contains(&n.id)).map(|n| n.id).collect();
    for id in gone {
        drop_node(app, id);
    }
    for mut f in d.nodes {
        // (one no library has: as it was, with the slots its file told)
        let op = super::shapes::op_for(&f.op, &mut f.params).unwrap_or_else(|| Op::named(&f.op));
        if let Some(n) = app.graph.node_mut(f.id).filter(|n| super::shapes::alike(n.op, op)) {
            super::n_custom::turn(n, op);
        }
        if app.graph.node(f.id).is_some_and(|n| n.op != op) {
            drop_node(app, f.id);
        }
        let fresh = app.graph.node(f.id).is_none();
        if fresh {
            let from = f.from.take().map(|(plugin, models)| needs::From { plugin, models: models.iter().filter_map(korat_plugin_host::source::Model::of).collect() });
            app.graph.nodes.push(Node { from: from.unwrap_or_default().into(), ..Node::new(f.id, op, f.x, f.y) });
        }
        app.graph.next = app.graph.next.max(f.id);
        let Some(n) = app.graph.node_mut(f.id) else { continue };
        let had = n.images.first().map(|l| l.file.clone());
        (n.x, n.y, n.w, n.h, n.title, n.params, n.layout, n.pack, n.collapsed, n.bypassed) = (f.x, f.y, f.w, f.h, f.title, f.params, f.layout, f.pack, f.collapsed, f.bypassed);
        // (a picture to read: the node is back, or it reads another file)
        let file = n.input_file();
        if op == Op::LoadImage && !file.is_empty() && had.as_deref() != Some(file.as_str()) {
            let lost = &mut app.graph.history.lost;
            let mask = lost.iter().position(|(id, fl, _)| *id == f.id && *fl == file).map(|k| lost.remove(k).2);
            load_image(app, f.id, file, mask);
        }
    }
    let g = &mut app.graph;
    g.wires = d.wires.into_iter().filter(|w| keep.contains(&w.from) && keep.contains(&w.to)).collect();
    g.packs = d.packs;
    g.groups = d.groups;
    g.sync_wired();
    g.prune();
    // (the pack open, or one on the way in, is gone: out to the workflow)
    if (g.view != 0 && g.pack(g.view).is_none()) || g.views.iter().any(|v| v.0 != 0 && g.pack(v.0).is_none()) {
        leave_to(app, 0);
    }
}
