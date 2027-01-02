//! What the canvas holds besides nodes, as ComfyUI has it: packs (its subgraphs: nodes packed into one, opened to
//! edit what is inside) and groups (its frames: a titled box that carries the nodes in it). And the selection.
//!
//! A pack is the canvas's alone: the nodes in it stay nodes of the workflow with their wires, run as before, and are
//! drawn only while the pack is open (`Graph::view`). Outside, the pack shows the slots it lets out (`ins`, `outs`:
//! inputs and outputs of the nodes in it, at any depth); a wire into one of them is a wire into that node's slot.

use super::*;
use std::rc::Rc;

/// Edges of a rectangle, as bits (see [`edges`]).
pub const L: u8 = 1;
pub const T: u8 = 2;
pub const R: u8 = 4;
pub const B: u8 = 8;

/// The open pack's input panel (what comes in) and output panel, as items of its canvas.
pub const IO_IN: u64 = u64::MAX - 1;
pub const IO_OUT: u64 = u64::MAX - 2;
pub const IO_W: f32 = 170.0;
pub const PACK_W: f32 = 240.0;
/// The line under a pack's slots (how many nodes it has).
pub const PACK_FOOT: f32 = 26.0;
pub const GROUP_TITLE_H: f32 = 32.0;
/// ComfyUI's group colours (its `groupcolor`s), the first the default.
pub const GROUP_COLORS: &[(&str, u32)] = &[("淡蓝", 0x3F789E), ("红", 0xAA8888), ("棕", 0xB06634), ("绿", 0x88AA88), ("蓝", 0x8888AA), ("青", 0x88AAAA), ("紫", 0xA1309B), ("黄", 0xB58B2A), ("黑", 0x444444)];

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pack {
    pub id: u64,
    /// The pack it is in (0: the workflow).
    pub parent: u64,
    pub x: f32,
    pub y: f32,
    /// 0: [`PACK_W`].
    pub w: f32,
    pub title: String,
    /// The slots it lets out: (node, input) and (node, output), nodes at any depth inside it.
    pub ins: Vec<(u64, usize)>,
    pub outs: Vec<(u64, usize)>,
    /// Where its input and output panels are, inside it.
    pub io_in: (f32, f32),
    pub io_out: (f32, f32),
    /// A run goes past all that is in it (see `bypass`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub bypassed: bool,
}

impl Pack {
    pub fn name(&self) -> String {
        if self.title.trim().is_empty() { "子图".into() } else { self.title.trim().to_owned() }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Group {
    pub id: u64,
    /// The pack it is in (0: the workflow).
    pub parent: u64,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub title: String,
    /// Which of [`GROUP_COLORS`].
    pub color: usize,
}

impl Group {
    pub fn name(&self) -> String {
        if self.title.trim().is_empty() { "分组".into() } else { self.title.trim().to_owned() }
    }

    pub fn rect(&self) -> Rect {
        rect(self.x, self.y, self.w, self.h)
    }
}

/// Which edges of `r` a point is on, as [`L`] | [`T`] | [`R`] | [`B`]: within `band` outside an edge, half of it
/// inside (a title bar is pressed to drag); near a corner (more room there, inside) both of its edges. 0: none.
pub fn edges(r: Rect, gx: f32, gy: f32, band: f32) -> u8 {
    if gx < r.x - band || gx > r.right() + band || gy < r.y - band || gy > r.bottom() + band {
        return 0;
    }
    let cb = band * 2.4;
    let (lc, rc, tc, bc) = (gx <= r.x + cb, gx >= r.right() - cb, gy <= r.y + cb, gy >= r.bottom() - cb);
    match (lc, rc, tc, bc) {
        (true, _, true, _) => return L | T,
        (_, true, true, _) => return R | T,
        (true, _, _, true) => return L | B,
        (_, true, _, true) => return R | B,
        _ => {}
    }
    let inner = band * 0.5;
    let mut e = 0;
    if gx <= r.x + inner {
        e |= L;
    }
    if gx >= r.right() - inner {
        e |= R;
    }
    if gy <= r.y + inner {
        e |= T;
    }
    if gy >= r.bottom() - inner {
        e |= B;
    }
    e
}

/// [`edges`] of a node or a pack: within `band` outside an edge; inside, within its [`PAD`] of the sides and the bottom
/// (all the room there is for) and half of `band` of the top (a title bar is pressed to drag). Near a corner, along an
/// edge, both edges: a corner reaches no further in than the edges do.
pub fn node_edges(r: Rect, gx: f32, gy: f32, band: f32) -> u8 {
    if gx < r.x - band || gx > r.right() + band || gy < r.y - band || gy > r.bottom() + band {
        return 0;
    }
    let (l, rt, t, b) = (gx <= r.x + PAD, gx >= r.right() - PAD, gy <= r.y + band * 0.5, gy >= r.bottom() - PAD);
    let cb = band * 2.4;
    let (lc, rc, tc, bc) = (gx <= r.x + cb, gx >= r.right() - cb, gy <= r.y + cb, gy >= r.bottom() - cb);
    let mut e = 0;
    if l || (lc && (t || b)) {
        e |= L;
    }
    if rt || (rc && (t || b)) {
        e |= R;
    }
    if t || (tc && (l || rt)) {
        e |= T;
    }
    if b || (bc && (l || rt)) {
        e |= B;
    }
    e
}

/// A pack drawn as a node: its title, its slots (ins left, outs right), a line under them.
pub fn pack_geom(p: &Pack) -> Rc<Geom> {
    let w = if p.w > 0.0 { p.w.max(MIN_W) } else { PACK_W };
    let top = p.y + TITLE_H + 4.0;
    let at = |k: usize| top + SLOT_H * (k as f32 + 0.5);
    let inputs = (0..p.ins.len()).map(|k| (p.x, at(k))).collect();
    let outputs = (0..p.outs.len()).map(|k| (p.x + w, at(k))).collect();
    let rows = p.ins.len().max(p.outs.len());
    let h = TITLE_H + 4.0 + rows as f32 * SLOT_H + 4.0 + PACK_FOOT;
    Rc::new(Geom { x: p.x, y: p.y, w, h, inputs, outputs, widgets: Vec::new(), preview: None })
}

/// The open pack's input panel (`out` false: its dots, on the right, feed the nodes inside) or output panel (its dots
/// on the left).
pub fn io_geom(p: &Pack, out: bool) -> Geom {
    let (x, y) = if out { p.io_out } else { p.io_in };
    let n = if out { p.outs.len() } else { p.ins.len() };
    let top = y + TITLE_H + 4.0;
    let dots: Vec<(f32, f32)> = (0..n).map(|k| (if out { x } else { x + IO_W }, top + SLOT_H * (k as f32 + 0.5))).collect();
    let h = TITLE_H + 4.0 + n.max(1) as f32 * SLOT_H + 8.0;
    let (inputs, outputs) = if out { (dots, Vec::new()) } else { (Vec::new(), dots) };
    Geom { x, y, w: IO_W, h, inputs, outputs, widgets: Vec::new(), preview: None }
}

fn bounds(rects: impl IntoIterator<Item = Rect>) -> Option<Rect> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for r in rects {
        x0 = x0.min(r.x);
        y0 = y0.min(r.y);
        x1 = x1.max(r.right());
        y1 = y1.max(r.bottom());
    }
    (x0 <= x1).then(|| rect(x0, y0, x1 - x0, y1 - y0))
}

fn holds(outer: Rect, inner: Rect) -> bool {
    inner.x >= outer.x && inner.y >= outer.y && inner.right() <= outer.right() && inner.bottom() <= outer.bottom()
}

impl Graph {
    /// What the workflow looks like from afar: its nodes and packs (not what is inside them) as rectangles, by id.
    pub fn outline(&self) -> Vec<(u64, Rect)> {
        let of = |g: &Geom| rect(g.x, g.y, g.w, g.h);
        let nodes = self.nodes.iter().filter(|n| n.pack == 0).map(|n| (n.id, of(&super::geom(n))));
        nodes.chain(self.packs.iter().filter(|p| p.parent == 0).map(|p| (p.id, of(&pack_geom(p))))).collect()
    }

    pub fn pack(&self, id: u64) -> Option<&Pack> {
        if id == 0 {
            return None;
        }
        self.packs.iter().find(|p| p.id == id)
    }

    pub fn pack_mut(&mut self, id: u64) -> Option<&mut Pack> {
        self.packs.iter_mut().find(|p| p.id == id)
    }

    pub fn group(&self, id: u64) -> Option<&Group> {
        self.groups.iter().find(|g| g.id == id)
    }

    pub fn group_mut(&mut self, id: u64) -> Option<&mut Group> {
        self.groups.iter_mut().find(|g| g.id == id)
    }

    /// An id no node, pack or group has.
    pub fn fresh_id(&mut self) -> u64 {
        let most = self.nodes.iter().map(|n| n.id).chain(self.packs.iter().map(|p| p.id)).chain(self.groups.iter().map(|g| g.id)).max().unwrap_or(0);
        self.next = self.next.max(most) + 1;
        self.next
    }

    // ---------------------------------------------------------------- the selection

    /// The one pressed last of what is selected.
    pub fn selected(&self) -> Option<u64> {
        self.sel.last().copied()
    }

    pub fn is_sel(&self, id: u64) -> bool {
        self.sel.contains(&id)
    }

    /// Selects `id` alone.
    pub fn select(&mut self, id: u64) {
        self.sel.clear();
        self.sel.push(id);
    }

    /// Adds `id` to the selection, or takes it out.
    pub fn toggle(&mut self, id: u64) {
        match self.sel.iter().position(|s| *s == id) {
            Some(i) => {
                self.sel.remove(i);
            }
            None => self.sel.push(id),
        }
    }

    /// The nodes, packs and groups on the canvas of the pack open (not its panels).
    pub fn visible(&self) -> Vec<u64> {
        let v = self.view;
        self.groups.iter().filter(|g| g.parent == v).map(|g| g.id).chain(self.nodes.iter().filter(|n| n.pack == v).map(|n| n.id)).chain(self.packs.iter().filter(|p| p.parent == v).map(|p| p.id)).collect()
    }

    /// Selects what a box (canvas) touches: nodes and packs it overlaps, groups it holds whole; onto the selection
    /// with `add`.
    pub fn box_select(&mut self, r: Rect, add: bool) {
        let hits: Vec<u64> = self
            .visible()
            .into_iter()
            .filter(|id| match self.item_rect(*id) {
                Some(ir) if self.group(*id).is_some() => holds(r, ir),
                Some(ir) => r.intersects(&ir),
                None => false,
            })
            .collect();
        if !add {
            self.sel.clear();
        }
        for h in hits {
            if !self.sel.contains(&h) {
                self.sel.push(h);
            }
        }
    }

    /// The box around what is selected.
    pub fn sel_rect(&self) -> Option<Rect> {
        bounds(self.sel.iter().filter_map(|id| self.item_rect(*id)))
    }

    // ---------------------------------------------------------------- items

    /// Where a node, pack, group or the open pack's panel is and how big.
    pub fn item_rect(&self, id: u64) -> Option<Rect> {
        let r = |g: &Geom| rect(g.x, g.y, g.w, g.h);
        if id == IO_IN || id == IO_OUT {
            return self.pack(self.view).map(|p| r(&io_geom(p, id == IO_OUT)));
        }
        if let Some(n) = self.node(id) {
            return Some(r(&geom(n)));
        }
        if let Some(p) = self.pack(id) {
            return Some(r(&pack_geom(p)));
        }
        self.group(id).map(Group::rect)
    }

    pub fn item_pos(&self, id: u64) -> Option<(f32, f32)> {
        if id == IO_IN || id == IO_OUT {
            return self.pack(self.view).map(|p| if id == IO_IN { p.io_in } else { p.io_out });
        }
        if let Some(n) = self.node(id) {
            return Some((n.x, n.y));
        }
        if let Some(p) = self.pack(id) {
            return Some((p.x, p.y));
        }
        self.group(id).map(|g| (g.x, g.y))
    }

    pub fn set_item_pos(&mut self, id: u64, x: f32, y: f32) {
        if id == IO_IN || id == IO_OUT {
            let view = self.view;
            if let Some(p) = self.pack_mut(view) {
                *(if id == IO_IN { &mut p.io_in } else { &mut p.io_out }) = (x, y);
            }
        } else if let Some(n) = self.node_mut(id) {
            (n.x, n.y) = (x, y);
        } else if let Some(p) = self.pack_mut(id) {
            (p.x, p.y) = (x, y);
        } else if let Some(g) = self.group_mut(id) {
            (g.x, g.y) = (x, y);
        }
    }

    /// The name shown on an item's title (a node's, a pack's, a group's).
    pub fn title_of(&self, id: u64) -> Option<String> {
        if let Some(n) = self.node(id) {
            return Some(n.name());
        }
        if let Some(p) = self.pack(id) {
            return Some(p.name());
        }
        self.group(id).map(Group::name)
    }

    /// What is in a group: the items of its canvas whose middle is in it.
    pub fn group_members(&self, gid: u64) -> Vec<u64> {
        let Some(gr) = self.group(gid) else { return Vec::new() };
        let r = gr.rect();
        self.visible().into_iter().filter(|id| *id != gid).filter(|id| self.item_rect(*id).is_some_and(|ir| if self.group(*id).is_some() { holds(r, ir) } else { r.contains(ir.x + ir.w * 0.5, ir.y + ir.h * 0.5) })).collect()
    }

    /// Gets ready to drag `grabbed`: what is selected with it (if it is), and what is in the groups among them, keep
    /// where they are from.
    pub fn start_move(&mut self, grabbed: u64) {
        let mut ids: Vec<u64> = if self.is_sel(grabbed) { self.sel.clone() } else { vec![grabbed] };
        let mut k = 0;
        while k < ids.len() {
            if self.group(ids[k]).is_some() {
                for m in self.group_members(ids[k]) {
                    if !ids.contains(&m) {
                        ids.push(m);
                    }
                }
            }
            k += 1;
        }
        self.moving = ids.into_iter().filter(|id| *id != grabbed).filter_map(|id| self.item_pos(id).map(|(x, y)| (id, x, y))).collect();
    }

    // ---------------------------------------------------------------- packs

    /// Whether container `c` (a pack, or 0) is `pid` or inside it.
    fn within(&self, mut c: u64, pid: u64) -> bool {
        for _ in 0..64 {
            if c == pid {
                return true;
            }
            if c == 0 {
                return false;
            }
            c = self.pack(c).map_or(0, |p| p.parent);
        }
        false
    }

    /// The nodes in a pack, at any depth.
    pub fn under(&self, pid: u64) -> Vec<u64> {
        self.nodes.iter().filter(|n| n.pack != 0 && self.within(n.pack, pid)).map(|n| n.id).collect()
    }

    /// A pack and the packs in it, at any depth.
    pub fn packs_in(&self, pid: u64) -> Vec<u64> {
        self.packs.iter().filter(|p| p.id == pid || self.within(p.parent, pid)).map(|p| p.id).collect()
    }

    /// What a node is drawn as on the canvas in view: itself, the pack it is in that shows there, or nothing (it is
    /// outside the pack open).
    pub fn repr(&self, node: u64) -> Option<u64> {
        let mut c = self.node(node)?.pack;
        let mut item = node;
        for _ in 0..64 {
            if c == self.view {
                return Some(item);
            }
            let p = self.pack(c)?;
            item = c;
            c = p.parent;
        }
        None
    }

    /// Where a node's input shows on the canvas in view: (node or pack, slot).
    pub fn slot_of_in(&self, (n, p): (u64, usize)) -> Option<(u64, usize)> {
        let item = self.repr(n)?;
        if item == n {
            return Some((n, p));
        }
        self.pack(item)?.ins.iter().position(|s| *s == (n, p)).map(|k| (item, k))
    }

    pub fn slot_of_out(&self, (n, o): (u64, usize)) -> Option<(u64, usize)> {
        let item = self.repr(n)?;
        if item == n {
            return Some((n, o));
        }
        self.pack(item)?.outs.iter().position(|s| *s == (n, o)).map(|k| (item, k))
    }

    /// A shown slot's place on the canvas (`None`: hidden, or not on this canvas).
    pub fn in_at(&self, slot: (u64, usize)) -> Option<(f32, f32)> {
        let (item, k) = self.slot_of_in(slot)?;
        let q = match self.node(item) {
            Some(n) => geom(n).inputs.get(k).copied()?,
            None => pack_geom(self.pack(item)?).inputs.get(k).copied()?,
        };
        (!q.0.is_nan()).then_some(q)
    }

    pub fn out_at(&self, slot: (u64, usize)) -> Option<(f32, f32)> {
        let (item, k) = self.slot_of_out(slot)?;
        let q = match self.node(item) {
            Some(n) => geom(n).outputs.get(k).copied()?,
            None => pack_geom(self.pack(item)?).outputs.get(k).copied()?,
        };
        (!q.0.is_nan()).then_some(q)
    }

    /// The node input a slot of a node or a pack is.
    pub fn real_in(&self, item: u64, k: usize) -> Option<(u64, usize)> {
        match self.pack(item) {
            Some(p) => p.ins.get(k).copied(),
            None => self.node(item).map(|_| (item, k)),
        }
    }

    pub fn real_out(&self, item: u64, k: usize) -> Option<(u64, usize)> {
        match self.pack(item) {
            Some(p) => p.outs.get(k).copied(),
            None => self.node(item).map(|_| (item, k)),
        }
    }

    /// The type of a node's input or output.
    pub fn in_ty(&self, (n, p): (u64, usize)) -> Option<Ty> {
        self.node(n).and_then(|n| def(n.op).inputs.get(p)).map(|s| s.ty)
    }

    /// A node's input.
    pub fn in_slot(&self, (n, p): (u64, usize)) -> Option<&'static SlotDef> {
        self.node(n).and_then(|n| def(n.op).inputs.get(p))
    }

    /// The type an input shows: of what is wired to it, where it takes several kinds.
    pub fn shown_in(&self, slot: (u64, usize)) -> Ty {
        let Some(s) = self.in_slot(slot) else { return Ty::Any };
        let from = if s.also.is_empty() { None } else { self.input_of(slot.0, slot.1) };
        // (one for nearly everything is of no kind before it is known what comes)
        let own = if s.also.len() > 3 { Ty::Any } else { s.ty };
        from.and_then(|f| self.out_ty(f)).filter(|t| *t != Ty::Any).map_or(own, |t| s.as_which(t))
    }

    /// What an output carries: its own type, or (a switch's, a crop's) that of what comes in. An input of several kinds that gets its own (a picture)
    /// leaves the output its own (a mask of it); one of its other kinds (a video) is the output's too. Nothing in yet: the first kind that
    /// goes into all it is wired to.
    pub fn out_ty(&self, slot: (u64, usize)) -> Option<Ty> {
        Some(self.out_kinds(slot)?.first())
    }

    /// Every kind an output may still carry, the likeliest first: one, unless it goes by an input that nothing is wired to.
    pub fn out_kinds(&self, slot: (u64, usize)) -> Option<Kinds> {
        // (a wire never leads back to where it comes from; the count is for a file that says one does)
        let all = self.kinds_in(slot, 64)?;
        if all.one() {
            return Some(all);
        }
        let fit = all.only(|t| self.wires.iter().filter(|w| (w.from, w.out) == slot).all(|w| self.goes_on(w, t, 64)));
        Some(fit.unwrap_or(all))
    }

    /// Those by what comes in, whatever they go into.
    fn kinds_in(&self, (n, o): (u64, usize), left: u32) -> Option<Kinds> {
        let d = def(self.node(n)?.op);
        let s = d.outputs.get(o)?;
        let from = s.follows.iter().find_map(|p| Some((d.inputs.get(*p)?, self.input_of(n, *p)?))).filter(|_| left > 0);
        Some(match from {
            Some((input, from)) => self.kinds_in(from, left - 1).map_or(Kinds::of(s.ty), |k| k.map(|t| s.kind_by(input, t))),
            None => d.may_give(s),
        })
    }

    /// Whether a thing of this kind goes where a wire leads, and what the node there makes of it goes where that does.
    fn goes_on(&self, w: &Wire, t: Ty, left: u32) -> bool {
        let Some(input) = self.in_slot((w.to, w.port)) else { return true };
        let after = |(o, s): (usize, &SlotDef)| {
            let by = s.follows.iter().find(|p| self.input_of(w.to, **p).is_some());
            by != Some(&w.port) || self.wires.iter().filter(|x| (x.from, x.out) == (w.to, o)).all(|x| self.goes_on(x, s.kind_by(input, t), left - 1))
        };
        input.takes(t) && (left == 0 || self.node(w.to).is_none_or(|n| def(n.op).outputs.iter().enumerate().all(after)))
    }

    /// Lets go of the wires past a node that what now comes in does not go into: a video where a picture went on.
    pub(super) fn drop_misfits(&mut self, id: u64) {
        let (mut look, mut seen) = (vec![id], HashSet::new());
        while let Some(n) = look.pop().filter(|n| seen.insert(*n)) {
            let Some(d) = self.node(n).map(|n| def(n.op)) else { continue };
            for (o, _) in d.outputs.iter().enumerate().filter(|(_, s)| !s.follows.is_empty()) {
                let Some(kinds) = self.out_kinds((n, o)) else { continue };
                let (go, on): (Vec<Wire>, Vec<Wire>) = self.wires.iter().filter(|w| (w.from, w.out) == (n, o)).partition(|w| self.in_slot((w.to, w.port)).is_some_and(|s| !kinds.go_into(s)));
                self.wires.retain(|w| !go.contains(w));
                look.extend(on.iter().map(|w| w.to));
            }
        }
    }

    /// Whether a slot of a node inside `pid` is let out by every pack between it and `pid`.
    fn let_out(&self, (n, s): (u64, usize), pid: u64, out: bool) -> bool {
        let Some(mut c) = self.node(n).map(|n| n.pack) else { return false };
        for _ in 0..64 {
            if c == pid {
                return true;
            }
            let Some(q) = self.pack(c) else { return false };
            if !(if out { &q.outs } else { &q.ins }).contains(&(n, s)) {
                return false;
            }
            c = q.parent;
        }
        false
    }

    /// Drops the slots of packs whose nodes are gone (or no longer let out from inside).
    pub fn prune(&mut self) {
        loop {
            let mut changed = false;
            for i in 0..self.packs.len() {
                let pid = self.packs[i].id;
                let ins: Vec<(u64, usize)> = self.packs[i].ins.iter().copied().filter(|s| self.let_out(*s, pid, false)).collect();
                let outs: Vec<(u64, usize)> = self.packs[i].outs.iter().copied().filter(|s| self.let_out(*s, pid, true)).collect();
                let p = &mut self.packs[i];
                if ins.len() != p.ins.len() || outs.len() != p.outs.len() {
                    (p.ins, p.outs) = (ins, outs);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let sel: Vec<u64> = self.sel.iter().copied().filter(|id| *id == IO_IN || *id == IO_OUT || self.node(*id).is_some() || self.pack(*id).is_some() || self.group(*id).is_some()).collect();
        self.sel = sel;
    }

    /// A pack's state, from its nodes': running, failed (the first failure), waiting.
    pub fn pack_state(&self, pid: u64) -> State {
        let inside = self.under(pid);
        let states = || inside.iter().filter_map(|id| self.node(*id)).map(|n| &n.state);
        if states().any(|s| *s == State::Running) {
            return State::Running;
        }
        if let Some(State::Failed(e)) = states().find(|s| matches!(s, State::Failed(_))) {
            return State::Failed(e.clone());
        }
        if states().any(|s| *s == State::Waiting) {
            return State::Waiting;
        }
        State::Idle
    }

    /// The packs open, outermost first, after the workflow.
    pub fn trail(&self) -> Vec<u64> {
        self.views.iter().skip(1).map(|v| v.0).chain((self.view != 0).then_some(self.view)).collect()
    }
}

// ---------------------------------------------------------------- editing

/// Packs what is selected (its nodes and packs) into one, as ComfyUI's Convert to Subgraph: it lets out the inputs fed from
/// outside (and the ones a node needs that nothing feeds) and the outputs used outside or not used at all. More are
/// let out from inside: a wire dropped on the pack's input or output panel.
pub fn pack_sel(app: &mut App) {
    let g = &mut app.graph;
    let view = g.view;
    let items: Vec<u64> = g.sel.iter().copied().filter(|id| g.node(*id).is_some_and(|n| n.pack == view) || g.pack(*id).is_some_and(|p| p.parent == view)).collect();
    let Some(r) = bounds(items.iter().filter_map(|id| g.item_rect(*id))) else {
        g.note = Some("先选中节点".into());
        repaint();
        return;
    };
    let id = g.fresh_id();
    for it in &items {
        if let Some(n) = g.node_mut(*it) {
            n.pack = id;
        } else if let Some(p) = g.pack_mut(*it) {
            p.parent = id;
        }
    }
    g.packs.push(Pack { id, parent: view, x: r.x, y: r.y, io_in: (r.x - IO_W - 80.0, r.y), io_out: (r.right() + 80.0, r.y), ..Pack::default() });
    let inside: HashSet<u64> = g.under(id).into_iter().collect();
    let mut order = items;
    let key = |g: &Graph, id: u64| g.item_rect(id).map(|r| (r.y, r.x)).unwrap_or_default();
    order.sort_by(|a, b| key(g, *a).partial_cmp(&key(g, *b)).unwrap_or(std::cmp::Ordering::Equal));
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for it in order {
        // (inputs with whether one not fed would be let out: a node's that it needs, a pack's, outputs)
        type Cands = (Vec<(u64, usize, bool)>, Vec<(u64, usize)>);
        let (cand_in, cand_out): Cands = if let Some(n) = g.node(it) {
            let d = def(n.op);
            ((0..d.inputs.len()).filter(|i| n.shows_input(*i)).map(|i| (it, i, n.needs(&d.inputs[i]) && d.inputs[i].widget.is_none())).collect(), (0..d.outputs.len()).filter(|o| n.shows_output(*o)).map(|o| (it, o)).collect())
        } else if let Some(p) = g.pack(it) {
            (p.ins.iter().map(|&(n, s)| (n, s, true)).collect(), p.outs.clone())
        } else {
            continue;
        };
        for (n, i, needed) in cand_in {
            match g.input_of(n, i) {
                Some((f, _)) if inside.contains(&f) => {}
                Some(_) => ins.push((n, i)),
                None if needed => ins.push((n, i)),
                None => {}
            }
        }
        for (n, o) in cand_out {
            let mut users = g.wires.iter().filter(|w| w.from == n && w.out == o).map(|w| w.to).peekable();
            if users.peek().is_none() || users.any(|u| !inside.contains(&u)) {
                outs.push((n, o));
            }
        }
    }
    if let Some(p) = g.pack_mut(id) {
        (p.ins, p.outs) = (ins, outs);
    }
    g.select(id);
    save(app);
    repaint();
}

/// Takes what is in a pack out of it, where the pack is.
pub fn unpack(app: &mut App, pid: u64) {
    let g = &mut app.graph;
    let Some(p) = g.pack(pid).cloned() else { return };
    let members: Vec<u64> = g.nodes.iter().filter(|n| n.pack == pid).map(|n| n.id).chain(g.packs.iter().filter(|q| q.parent == pid).map(|q| q.id)).chain(g.groups.iter().filter(|q| q.parent == pid).map(|q| q.id)).collect();
    let (dx, dy) = bounds(members.iter().filter_map(|id| g.item_rect(*id))).map_or((0.0, 0.0), |r| (p.x - r.x, p.y - r.y));
    for id in &members {
        if let Some((x, y)) = g.item_pos(*id) {
            g.set_item_pos(*id, x + dx, y + dy);
        }
        if let Some(n) = g.node_mut(*id) {
            n.pack = p.parent;
        } else if let Some(q) = g.pack_mut(*id) {
            q.parent = p.parent;
        } else if let Some(q) = g.group_mut(*id) {
            q.parent = p.parent;
        }
    }
    g.packs.retain(|q| q.id != pid);
    g.prune();
    g.sel = members;
    save(app);
    repaint();
}

/// Opens a pack on the canvas (ComfyUI's subgraph view), showing all of it.
pub fn open_pack(app: &mut App, pid: u64) {
    let g = &mut app.graph;
    if g.pack(pid).is_none_or(|p| p.parent != g.view) {
        return;
    }
    g.views.push((g.view, g.pan, g.zoom));
    g.view = pid;
    g.sel.clear();
    (g.menu, g.search, g.combo, g.typing) = (None, None, None, None);
    let (w, h) = view_rect().map(|r| (r.w, r.h)).unwrap_or((1200.0, 800.0));
    g.fit(w, h);
    repaint();
}

/// Back out to the pack `level` (0: the workflow), with the view it had.
pub fn leave_to(app: &mut App, level: u64) {
    let g = &mut app.graph;
    if g.view == level {
        return;
    }
    let came = g.view;
    while let Some((v, pan, zoom)) = g.views.pop() {
        (g.view, g.pan, g.zoom) = (v, pan, zoom);
        if v == level {
            break;
        }
    }
    // (the pack just left, selected: it is where things were)
    let shown = g.packs_in(came).into_iter().find(|id| g.pack(*id).is_some_and(|p| p.parent == g.view));
    g.sel = shown.into_iter().collect();
    (g.menu, g.search, g.combo, g.typing) = (None, None, None, None);
    repaint();
}

/// Lets a slot of a node in the open pack out (an input onto the input panel, an output onto the output panel).
pub fn expose(app: &mut App, out: bool, slot: (u64, usize)) {
    let view = app.graph.view;
    if !app.graph.let_out(slot, view, out) {
        app.graph.note = Some("先在内层子图中添加这个接口".into());
        repaint();
        return;
    }
    let Some(p) = app.graph.pack_mut(view) else { return };
    let list = if out { &mut p.outs } else { &mut p.ins };
    if !list.contains(&slot) {
        list.push(slot);
    }
    save(app);
    repaint();
}

/// Takes a slot off the open pack's panel; wires from outside to it go.
pub fn unexpose(app: &mut App, out: bool, k: usize) {
    let view = app.graph.view;
    let g = &mut app.graph;
    let Some(p) = g.pack_mut(view) else { return };
    let list = if out { &mut p.outs } else { &mut p.ins };
    if k >= list.len() {
        return;
    }
    let (n, s) = list.remove(k);
    let inside: HashSet<u64> = g.under(view).into_iter().collect();
    g.wires.retain(|w| if out { !(w.from == n && w.out == s && !inside.contains(&w.to)) } else { !(w.to == n && w.port == s && !inside.contains(&w.from)) });
    g.sync_wired();
    g.prune();
    save(app);
    repaint();
}

/// Takes items away: nodes with their wires, packs with everything in them, groups (only the frame).
pub fn remove_items(app: &mut App, ids: &[u64]) {
    for &id in ids {
        if app.graph.node(id).is_some() {
            drop_node(app, id);
        } else if app.graph.pack(id).is_some() {
            let packs = app.graph.packs_in(id);
            for n in app.graph.under(id) {
                drop_node(app, n);
            }
            let g = &mut app.graph;
            g.packs.retain(|p| !packs.contains(&p.id));
            g.groups.retain(|q| !packs.contains(&q.parent));
        } else {
            app.graph.groups.retain(|q| q.id != id);
        }
    }
    app.graph.prune();
    save(app);
    repaint();
}

/// A group around what is selected (ComfyUI's ⌘G), selected.
pub fn group_sel(app: &mut App) {
    let g = &mut app.graph;
    let Some(r) = g.sel_rect() else { return };
    let pad = 10.0;
    let id = g.fresh_id();
    let view = g.view;
    g.groups.push(Group { id, parent: view, x: r.x - pad, y: r.y - GROUP_TITLE_H - pad, w: r.w + pad * 2.0, h: r.h + GROUP_TITLE_H + pad * 2.0, ..Group::default() });
    g.select(id);
    save(app);
    repaint();
}

/// An empty group at a point of the canvas.
pub fn add_group(app: &mut App, (x, y): (f32, f32)) {
    let g = &mut app.graph;
    let id = g.fresh_id();
    let view = g.view;
    g.groups.push(Group { id, parent: view, x, y, w: 400.0, h: 260.0, ..Group::default() });
    g.select(id);
    save(app);
    repaint();
}

/// A group made to fit what is in it.
pub fn fit_group(app: &mut App, gid: u64) {
    let g = &mut app.graph;
    let Some(r) = bounds(g.group_members(gid).into_iter().filter_map(|id| g.item_rect(id))) else { return };
    let pad = 10.0;
    if let Some(gr) = g.group_mut(gid) {
        (gr.x, gr.y, gr.w, gr.h) = (r.x - pad, r.y - GROUP_TITLE_H - pad, r.w + pad * 2.0, r.h + GROUP_TITLE_H + pad * 2.0);
    }
    save(app);
    repaint();
}

pub fn select_all(app: &mut App) {
    app.graph.sel = app.graph.visible();
    repaint();
}

/// Collapses nodes to their title bars (`on`), or opens them.
pub fn set_collapsed(app: &mut App, ids: &[u64], on: bool) {
    let mut changed = false;
    for id in ids {
        if let Some(n) = app.graph.node_mut(*id)
            && n.collapsed != on
        {
            n.collapsed = on;
            changed = true;
        }
    }
    if changed {
        save(app);
        repaint();
    }
}

/// Whether every node selected is collapsed (and one is).
pub fn sel_all_collapsed(app: &App) -> bool {
    let mut nodes = app.graph.sel.iter().filter_map(|id| app.graph.node(*id)).peekable();
    nodes.peek().is_some() && nodes.all(|n| n.collapsed)
}

/// ⌥C: the selected nodes collapsed, or opened when all of them are.
pub fn toggle_collapsed_sel(app: &mut App) {
    let on = !sel_all_collapsed(app);
    let ids = app.graph.sel.clone();
    set_collapsed(app, &ids, on);
}
