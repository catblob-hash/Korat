//! Bypassed nodes, as ComfyUI has them (⌘B): a run goes past them. What feeds a bypassed node comes out of it as it is, where an
//! output carries the kind of thing an input does; an output that no input matches gives nothing. A pack is bypassed as one node:
//! the slots it lets out are its slots.
//!
//! The wires of the canvas stay as they are. What a run goes by are [`Graph::run_wires`]: from what really makes a thing to what
//! really takes it.

use std::borrow::Cow;

use super::*;

impl Graph {
    /// Whether some node or pack is bypassed.
    fn some_bypassed(&self) -> bool {
        self.nodes.iter().any(|n| n.bypassed) || self.packs.iter().any(|p| p.bypassed)
    }

    /// What a run goes past instead of making node `id`: the node, or the outermost bypassed pack it is in. (Not a service: it is
    /// no step of a run, but on by itself.)
    fn bypassed_as(&self, id: u64) -> Option<u64> {
        let n = self.node(id)?;
        if !can_bypass(n.op) {
            return None;
        }
        let mut found = n.bypassed.then_some(id);
        let mut at = n.pack;
        for _ in 0..64 {
            let Some(p) = self.pack(at) else { break };
            if p.bypassed {
                found = Some(p.id);
            }
            at = p.parent;
        }
        found
    }

    /// Whether a run goes past a node: it is bypassed, or a pack it is in is.
    pub fn is_bypassed(&self, id: u64) -> bool {
        self.bypassed_as(id).is_some()
    }

    /// The same for a pack: it is bypassed, or one it is in is.
    pub fn pack_bypassed(&self, id: u64) -> bool {
        let mut at = id;
        (0..64).map_while(|_| self.pack(at).inspect(|p| at = p.parent)).any(|p| p.bypassed)
    }

    /// The wires a run goes by: those of the canvas, past what is bypassed.
    pub fn run_wires(&self) -> Cow<'_, [Wire]> {
        if !self.some_bypassed() {
            return Cow::Borrowed(&self.wires);
        }
        let (as_is, past): (Vec<&Wire>, Vec<&Wire>) = self.wires.iter().filter(|w| !self.is_bypassed(w.to)).partition(|w| !self.is_bypassed(w.from));
        let mut out: Vec<Wire> = as_is.into_iter().copied().collect();
        for w in past {
            let Some((from, o)) = self.past((w.from, w.out), (w.to, w.port)) else { continue };
            // (through a pack a wire may lead back to where it comes from: what comes in there need not make what goes out)
            if !leads(&out, w.to, from) {
                out.push(Wire { from, out: o, ..*w });
            }
        }
        Cow::Owned(out)
    }

    /// What feeds `to`'s input `port` in a run: [`Graph::input_of`], past what is bypassed.
    pub fn fed_by(&self, to: u64, port: usize) -> Option<(u64, usize)> {
        let at = self.input_of(to, port)?;
        if !self.some_bypassed() {
            return Some(at);
        }
        if self.is_bypassed(to) {
            return self.past(at, (to, port));
        }
        self.run_wires().iter().find(|w| (w.to, w.port) == (to, port)).map(|w| (w.from, w.out))
    }

    /// Where what comes out of `at` is really made, for the input `to`: `at` itself unless it is bypassed.
    fn past(&self, mut at: (u64, usize), to: (u64, usize)) -> Option<(u64, usize)> {
        let to = self.in_slot(to)?;
        // (each step goes one node or pack up; the count is for packs whose wires go in a ring)
        for _ in 0..=self.nodes.len() {
            let Some(item) = self.bypassed_as(at.0) else { return Some(at) };
            at = self.let_through(item, at, to)?;
        }
        None
    }

    /// What feeds the input of the bypassed `item` that stands for its output `out`, for the input `to`: the one in the same place if
    /// it is of the output's kind, else the first of that kind, else the first that `to` takes. (Only what is wired: ComfyUI also stops
    /// at an input with nothing in it.)
    fn let_through(&self, item: u64, out: (u64, usize), to: &SlotDef) -> Option<(u64, usize)> {
        let kind = self.out_ty(out)?;
        let (ins, same): (Vec<(u64, usize)>, Option<usize>) = match self.pack(item) {
            Some(p) => (p.ins.clone(), p.outs.iter().position(|o| *o == out)),
            None => ((0..def(self.node(item)?.op).inputs.len()).map(|i| (item, i)).collect(), Some(out.1)),
        };
        let fed: Vec<(usize, (u64, usize), (u64, usize))> =
            ins.into_iter().enumerate().filter_map(|(k, slot)| Some((k, slot, self.input_of(slot.0, slot.1)?))).filter(|(.., from)| self.bypassed_as(from.0) != Some(item)).collect();
        let alike = |from: &(u64, usize)| self.out_ty(*from) == Some(kind);
        let taken = |slot: &(u64, usize), from: &(u64, usize)| {
            let into = kind == Ty::Any || self.in_slot(*slot).is_some_and(|s| s.takes(kind));
            into && self.out_kinds(*from).is_some_and(|k| k.go_into(to))
        };
        let found = fed.iter().find(|(k, _, from)| Some(*k) == same && alike(from)).or_else(|| fed.iter().find(|(.., from)| alike(from))).or_else(|| fed.iter().find(|(_, slot, from)| taken(slot, from)));
        found.map(|(.., from)| *from)
    }

    /// The nodes and packs of `ids` that can be bypassed, and those in the groups among them.
    fn bypassable(&self, ids: &[u64]) -> Vec<u64> {
        let mut all: Vec<u64> = Vec::new();
        for id in ids {
            let these = if self.group(*id).is_some() { self.group_members(*id) } else { vec![*id] };
            for it in these {
                if !all.contains(&it) && (self.pack(it).is_some() || self.node(it).is_some_and(|n| can_bypass(n.op))) {
                    all.push(it);
                }
            }
        }
        all
    }

    /// Whether everything of `ids` that can be bypassed is (`None`: nothing of them can).
    pub fn all_bypassed(&self, ids: &[u64]) -> Option<bool> {
        let these = self.bypassable(ids);
        let on = |id: &u64| self.node(*id).map(|n| n.bypassed).or(self.pack(*id).map(|p| p.bypassed)).unwrap_or(false);
        (!these.is_empty()).then(|| these.iter().all(on))
    }
}

/// Whether `to` is `from`, or behind it, by these wires.
fn leads(wires: &[Wire], from: u64, to: u64) -> bool {
    let (mut seen, mut stack) = (HashSet::new(), vec![from]);
    while let Some(x) = stack.pop() {
        if x == to {
            return true;
        }
        if seen.insert(x) {
            stack.extend(wires.iter().filter(|w| w.from == x).map(|w| w.to));
        }
    }
    false
}

/// Whether a node of this kind is something a run could go past: all but the services, which are on by themselves.
fn can_bypass(op: Op) -> bool {
    !matches!(def(op).does(), Does::Service(_))
}

/// ⌘B: `ids` bypassed, or all of them in use again if every one is, as ComfyUI's.
pub fn toggle_bypass(app: &mut App, ids: &[u64]) {
    let g = &mut app.graph;
    let Some(all) = g.all_bypassed(ids) else { return };
    for id in g.bypassable(ids) {
        if let Some(n) = g.node_mut(id) {
            n.bypassed = !all;
            // (what went wrong with it is no matter now)
            if matches!(n.state, State::Failed(_)) {
                n.state = State::Idle;
            }
        } else if let Some(p) = g.pack_mut(id) {
            p.bypassed = !all;
        }
    }
    save(app);
    repaint();
}

/// The same with what is selected.
pub fn toggle_bypass_sel(app: &mut App) {
    let ids = app.graph.sel.clone();
    toggle_bypass(app, &ids);
}

#[cfg(test)]
mod tests {
    use super::super::tests::{demo_app, picture, settle, stops};
    use super::*;

    fn bypass(app: &mut App, id: u64) {
        app.graph.select(id);
        toggle_bypass_sel(app);
    }

    fn shown(app: &App, id: u64) -> usize {
        app.graph.node(id).unwrap().shown.len()
    }

    #[test]
    fn a_run_goes_past_a_bypassed_node() {
        let mut app = demo_app();
        let g = &mut app.graph;
        let (load, adj, size, out) = (g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::AdjustColor, 300.0, 0.0), g.add(Op::Resize, 600.0, 0.0), g.add(Op::Preview, 900.0, 0.0));
        for (a, b) in [(load, adj), (adj, size), (size, out)] {
            g.connect(a, 0, b, 0).unwrap();
        }
        picture(&mut app, load, 64, 48, 0.3);
        bypass(&mut app, adj);
        assert_eq!((app.graph.order(None), app.graph.fed_by(size, 0), app.graph.input_of(size, 0)), (vec![load, size, out], Some((load, 0)), Some((adj, 0))));
        // two in a row, and every wire of the canvas where it was
        bypass(&mut app, size);
        assert_eq!((app.graph.order(None), app.graph.fed_by(out, 0), app.graph.wires.len()), (vec![load, out], Some((load, 0)), 3));
        assert_eq!(stops(&mut app, out), None);
        assert_eq!((shown(&app, out), app.graph.node(adj).unwrap().made_from), (1, 0), "{:?}", app.graph.note);
        // one asked for by itself is not made; an output node neither
        assert!(app.graph.order(Some(adj)).is_empty());
        bypass(&mut app, out);
        assert!(app.graph.order(None).is_empty());
        // back in use, all of it as before
        for id in [adj, size, out] {
            bypass(&mut app, id);
        }
        assert_eq!(app.graph.order(None), vec![load, adj, size, out]);
        assert!(matches!(app.graph.run_wires(), Cow::Borrowed(_)));
    }

    #[test]
    fn what_no_input_matches_gives_nothing() {
        let mut app = demo_app();
        let c = add_chain(&mut app.graph, 0.0, 0.0, "qwen");
        let load = app.graph.add(Op::LoadImage, 0.0, 600.0);
        picture(&mut app, load, 64, 64, 0.3);
        let enc = app.graph.add(Op::VaeEncode, 300.0, 600.0);
        app.graph.connect(load, 0, enc, port(Op::VaeEncode, "image").unwrap()).unwrap();
        app.graph.connect(c.vae, 0, enc, port(Op::VaeEncode, "vae").unwrap()).unwrap();
        let latent = port(Op::Sample, "latent").unwrap();
        app.graph.connect(enc, 0, c.smp, latent).unwrap();
        refresh_families(&mut app);
        // (neither a picture nor a VAE is a latent; the sampler needs none: it runs as with nothing wired there)
        bypass(&mut app, enc);
        assert_eq!((app.graph.fed_by(c.smp, latent), app.graph.order(None).contains(&load)), (None, false));
        assert_eq!(stops(&mut app, c.smp), None);
        // it does need a condition: said, with who does not give it
        bypass(&mut app, c.enc);
        let why = stops(&mut app, c.smp).expect("no condition");
        assert!(why.contains("被忽略了"), "{why}");
        assert!(crate::i18n::english(&why).ends_with("is bypassed"), "{}", crate::i18n::english(&why));
    }

    /// A net between the encoder and the sampler: the condition goes past it, and the sampler still goes by its model.
    #[test]
    fn a_condition_goes_past_a_bypassed_net() {
        let mut app = demo_app();
        let c = add_chain(&mut app.graph, 0.0, 0.0, "qwen");
        let net = app.graph.add(Op::named("control-net"), 500.0, 0.0);
        let pos = port(Op::Sample, "positive").unwrap();
        let from = app.graph.input_of(c.smp, pos).unwrap();
        app.graph.connect(from.0, from.1, net, 0).unwrap();
        app.graph.connect(net, 0, c.smp, pos).unwrap();
        refresh_families(&mut app);
        let family = app.graph.node(c.smp).unwrap().family();
        let own = (app.graph.node(net).unwrap().family(), app.graph.node(net).unwrap().params.len());
        bypass(&mut app, net);
        refresh_families(&mut app);
        assert_eq!((app.graph.fed_by(c.smp, pos), app.graph.order(None).contains(&net)), (Some(from), false));
        assert_eq!((app.graph.node(c.smp).unwrap().family(), family.as_str()), (family.clone(), "qwen"));
        let n = app.graph.node(net).unwrap();
        assert_eq!((n.family(), n.params.len()), own, "it keeps what it has, for when it is used again");
        enqueue(&mut app, None, None, 1);
        settle(&mut app);
        assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    }

    #[test]
    fn a_pack_is_bypassed_as_one_node() {
        let mut app = demo_app();
        let g = &mut app.graph;
        let (load, a, b, out) = (g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::AdjustColor, 300.0, 0.0), g.add(Op::Resize, 600.0, 0.0), g.add(Op::Preview, 900.0, 0.0));
        for (x, y) in [(load, a), (a, b), (b, out)] {
            g.connect(x, 0, y, 0).unwrap();
        }
        picture(&mut app, load, 64, 48, 0.3);
        app.graph.sel = vec![a, b];
        pack_sel(&mut app);
        let pack = app.graph.packs[0].id;
        assert_eq!(app.graph.sel, vec![pack]);
        toggle_bypass_sel(&mut app);
        assert!(app.graph.pack_bypassed(pack) && app.graph.is_bypassed(a) && !app.graph.node(a).unwrap().bypassed);
        assert_eq!((app.graph.order(None), stops(&mut app, out)), (vec![load, out], None));
        // each output takes the input in its place
        let (other, end) = (app.graph.add(Op::LoadImage, 0.0, 600.0), app.graph.add(Op::Preview, 900.0, 600.0));
        let c = app.graph.add(Op::AdjustColor, 300.0, 600.0);
        app.graph.connect(other, 0, c, 0).unwrap();
        app.graph.connect(c, 0, end, 0).unwrap();
        app.graph.node_mut(c).unwrap().pack = pack;
        let p = app.graph.pack_mut(pack).unwrap();
        p.ins.push((c, 0));
        p.outs.push((c, 0));
        assert_eq!((app.graph.fed_by(out, 0), app.graph.fed_by(end, 0)), (Some((load, 0)), Some((other, 0))));
        // in a pack of its own, the outer one is what counts
        app.graph.select(pack);
        pack_sel(&mut app);
        toggle_bypass_sel(&mut app);
        assert_eq!((app.graph.packs.iter().filter(|p| p.bypassed).count(), app.graph.fed_by(out, 0)), (2, Some((load, 0))));
        toggle_bypass_sel(&mut app);
        assert_eq!(app.graph.fed_by(out, 0), Some((load, 0)), "the inner one still is");
    }

    /// Two chains through one pack, one feeding the other: past the pack, the second would feed itself.
    #[test]
    fn past_a_pack_no_wire_leads_in_a_ring() {
        let mut app = demo_app();
        let g = &mut app.graph;
        let (a, mid, b) = (g.add(Op::AdjustColor, 0.0, 0.0), g.add(Op::AdjustColor, 300.0, 0.0), g.add(Op::AdjustColor, 0.0, 300.0));
        let out = g.add(Op::Preview, 600.0, 0.0);
        for (x, y) in [(a, mid), (mid, b), (b, out)] {
            g.connect(x, 0, y, 0).unwrap();
        }
        app.graph.sel = vec![a, b];
        pack_sel(&mut app);
        toggle_bypass_sel(&mut app);
        assert_eq!(app.graph.fed_by(out, 0), Some((mid, 0)));
        assert_eq!(app.graph.fed_by(mid, 0), None, "it would be fed by itself");
        assert_eq!(app.graph.order(None), vec![mid, out]);
    }

    #[test]
    fn it_is_toggled_undone_copied_and_kept_in_the_file() {
        let mut app = demo_app();
        let (a, b) = (app.graph.add(Op::AdjustColor, 0.0, 0.0), app.graph.add(Op::Resize, 0.0, 300.0));
        let group = app.graph.fresh_id();
        app.graph.groups.push(Group { id: group, x: -20.0, y: -60.0, w: 500.0, h: 900.0, ..Group::default() });
        app.graph.note = None;
        history::start(&mut app.graph);
        let on = |app: &App| [a, b].map(|id| app.graph.node(id).unwrap().bypassed);
        bypass(&mut app, a);
        history::settle(&mut app.graph);
        assert_eq!((on(&app), app.graph.all_bypassed(&[a, b])), ([true, false], Some(false)));
        // (one of them not bypassed: all of them are, then none; a group stands for the nodes in it)
        bypass(&mut app, group);
        history::settle(&mut app.graph);
        assert_eq!((on(&app), app.graph.all_bypassed(&[group])), ([true, true], Some(true)));
        undo(&mut app);
        assert_eq!(on(&app), [true, false]);
        undo(&mut app);
        assert_eq!(on(&app), [false, false]);
        redo(&mut app);
        assert_eq!(on(&app), [true, false]);
        app.graph.sel = vec![a];
        duplicate(&mut app);
        assert_eq!(app.graph.nodes.iter().filter(|n| n.bypassed).count(), 2);
        // the file has it where it is so, and is as before where it is not
        let (bytes, _) = file::file_bytes(&app, false).unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let of = |id: u64| v["nodes"].as_array().unwrap().iter().find(|n| n["id"] == json!(id)).unwrap()["bypassed"].clone();
        assert_eq!((of(a), of(b)), (json!(true), Value::Null));
        // (a service is on by itself: there is nothing to go past)
        let gate = app.graph.add(Op::Gateway, 0.0, 900.0);
        assert_eq!(app.graph.all_bypassed(&[gate]), None);
    }
}
