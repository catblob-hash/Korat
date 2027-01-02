//! A name written in the text of a node is an input of it: `{name}` in a Text, a name in a Math Expression. (The Custom API node has it
//! from its request, see `n_custom`.)
//!
//! What a node is made of is its kind's ([`Def`]), so every set of names is a kind of its own, made when it is first met and kept: its name
//! has them in it (the library's own is what a new node has). The files have only the text; a node read from one is of
//! the shape that is read of it ([`op_for`]). So whatever changes the text changes the node with it: [`write`].

use std::collections::HashMap;
use std::sync::{LazyLock, RwLock};

use super::library::word;
use super::n_text::{self, Piece};
use super::*;

/// How many names of a text are inputs (a wired input is a bit of 64, with the options' own); those after them are words.
const MOST: usize = 48;
/// Between a kind's name and the names written in it.
const NAMES: char = '\u{1}';

/// The names in a text, each time one is there, and where (in bytes).
fn places(w: &Written, text: &str) -> Vec<(String, usize)> {
    if w.formula {
        expr::names(text).into_iter().map(|(n, at)| (n.to_owned(), at)).collect()
    } else {
        n_text::parse(text, &|_| true).into_iter().filter_map(|p| if let Piece::Mark(m) = p { Some((m.name, m.at)) } else { None }).collect()
    }
}

/// Its inputs: each name once, in the order they are first written.
fn names(w: &Written, text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (n, _) in places(w, text) {
        if out.len() < MOST && !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// The inputs that names are.
fn named(w: &Written, names: impl Iterator<Item = String>) -> Vec<SlotDef> {
    names.map(|n| word(&n)).map(|n| SlotDef { optional: w.optional, key: n, ..slot_of(n, w.ty) }).collect()
}

/// The names in what a kind starts with.
fn first(d: &Def) -> Vec<String> {
    let text = |w: &Written| d.widget(w.key).map(|w| form::num_text(&w.default_value())).unwrap_or_default();
    d.written.as_ref().map(|w| names(w, &text(w))).unwrap_or_default()
}

/// Those a new node of a kind has.
pub(super) fn first_inputs(d: &Def) -> Vec<SlotDef> {
    d.written.as_ref().map(|w| named(w, first(d).into_iter())).unwrap_or_default()
}

/// How many of a node's inputs are names written in it (its first ones).
fn how_many(op: Op) -> usize {
    match op.0.split_once(NAMES) {
        Some((_, names)) => names.split(NAMES).filter(|n| !n.is_empty()).count(),
        None => first(def(op)).len(),
    }
}

/// What of a kind is written by its user (`None`: nothing).
fn written(op: Op) -> Option<Written> {
    def(op).written
}

// ---------------------------------------------------------------- the shapes

/// The shapes met, by the library's kind they are of.
static SHAPES: LazyLock<RwLock<HashMap<(usize, Op), &'static Def>>> = LazyLock::new(Default::default);

pub(super) fn def_of(op: Op) -> Option<&'static Def> {
    let (key, names) = op.0.split_once(NAMES)?;
    let plain = def(Op(word(key)));
    let w = plain.written?;
    let at = (std::ptr::from_ref(plain) as usize, op);
    if let Some(d) = SHAPES.read().ok()?.get(&at) {
        return Some(d);
    }
    let mut d = Def { op, inputs: named(&w, names.split(NAMES).filter(|n| !n.is_empty()).map(str::to_owned)), ..plain.clone() };
    d.inputs.extend(plain.inputs.iter().skip(how_many(plain.op)).copied());
    let d: &'static Def = Box::leak(Box::new(d));
    SHAPES.write().ok()?.insert(at, d);
    Some(d)
}

/// The kind of node one of `op`'s sort is with this written in it.
pub(super) fn of(op: Op, text: &str) -> Op {
    let Some(w) = written(op) else { return op };
    let key = op.key();
    let names = names(&w, text);
    if names == first(def(Op(key))) { Op(key) } else { Op(word(&format!("{key}{NAMES}{}", names.join("\u{1}")))) }
}

/// The kind of node that a file calls `key`, with these values.
pub(super) fn op_for(key: &str, p: &mut Params) -> Option<Op> {
    let op = n_custom::op_for(key, p)?;
    Some(match written(op) {
        Some(w) => of(op, &p.get(w.key).map_or_else(|| def(op).widget(w.key).map(|w| form::num_text(&w.default_value())).unwrap_or_default(), form::num_text)),
        None => op,
    })
}

/// Whether a node of this kind is what these values make of it.
pub(super) fn holds(op: Op, p: &Params) -> bool {
    written(op).is_none_or(|w| of(op, &p.get(w.key).map(form::num_text).unwrap_or_default()) == op)
}

/// Whether two kinds of node are one, of other names.
pub(super) fn alike(a: Op, b: Op) -> bool {
    a.key() == b.key() && (written(a).is_some() || def(a).does() == Does::Custom)
}

/// Whether a slot is named by the user: shown as it is written, in every language.
pub fn as_written(op: Op, s: &SlotDef) -> bool {
    n_custom::as_written(op, s) || (written(op).is_some() && s.widget.is_none() && def(op).inputs[..how_many(op)].iter().any(|x| x.key == s.key))
}

/// What an input that the user named is as a tool's parameter: that name, if it has a letter MCP takes ("" else; `None`: an input of
/// another sort).
pub fn slot_name(op: Op, port: usize) -> Option<String> {
    let s = def(op).inputs.get(port).filter(|s| as_written(op, s))?;
    Some(n_custom::mcp_name(s.key).unwrap_or_default())
}

/// Whether a call of a tool has to say what goes into an input: nothing stands in for a name.
pub(super) fn asked_for(op: Op, port: usize) -> bool {
    written(op).is_some() && def(op).inputs.get(port).is_some_and(|s| as_written(op, s))
}

// ---------------------------------------------------------------- writing

/// The wires of names taken out of the text being typed in: a name typed in the place of one, or that name again, has its wire back.
#[derive(Default)]
pub struct LetGo {
    node: u64,
    names: Vec<Gone>,
}

struct Gone {
    name: String,
    /// Where it stood, in the text as it is now (in bytes).
    at: usize,
    from: Option<(u64, usize)>,
    /// The packs that let it out, and as which of their inputs.
    packs: Vec<(u64, usize)>,
}

/// What of a text was changed: `old` of it for `new`.
struct Edit {
    at: usize,
    old: usize,
    new: usize,
}

impl Edit {
    fn between(a: &str, b: &str) -> Edit {
        let at = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
        let same = a.bytes().rev().zip(b.bytes().rev()).take(a.len().min(b.len()) - at).take_while(|(x, y)| x == y).count();
        Edit { at, old: a.len() - same - at, new: b.len() - same - at }
    }

    /// Where a place is after it.
    fn moves(&self, at: usize) -> usize {
        if at <= self.at {
            at
        } else if at >= self.at + self.old {
            at - self.old + self.new
        } else {
            self.at
        }
    }

    /// Whether it is in a word (or at its ends).
    fn within(&self, at: usize, len: usize) -> bool {
        self.at >= at && self.at + self.old <= at + len
    }
}

/// Whether an option of a node is a text whose names are its inputs.
pub(super) fn writes(op: Op, key: &str) -> bool {
    written(op).is_some_and(|w| w.key == key)
}

/// Writes a node's text, and makes the node what it now is. A wire stays with its name, and with a name that is typed over, whatever it
/// is called then.
pub fn write(g: &mut Graph, id: u64, text: &str) {
    let Some((kind, from, was)) = g.node(id).and_then(|n| written(n.op).map(|w| (w, n.op, n.text(w.key)))) else { return };
    let to = of(from, text);
    let (before, now) = (places(&kind, &was), places(&kind, text));
    let edit = Edit::between(&was, text);
    let mut left = std::mem::take(&mut g.let_go);
    if left.node != id {
        left = LetGo { node: id, names: Vec::new() };
    }
    let (old, new) = (&def(from).inputs, &def(to).inputs);
    let port = |name: &str| new.iter().position(|s| s.widget.is_none() && s.key == name);
    // where each input is now: a name's where that name is, an option's where the option is
    let mut ports: Vec<Option<usize>> = old.iter().map(|s| new.iter().position(|x| (x.widget, x.key) == (s.widget, s.key))).collect();
    let mine = |g: &Graph, p: usize| (g.input_of(id, p), g.packs.iter().filter_map(|k| Some((k.id, k.ins.iter().position(|x| *x == (id, p))?))).collect::<Vec<_>>());
    let had: Vec<_> = (0..old.len()).map(|p| mine(g, p)).collect();
    let mut taken: Vec<bool> = (0..new.len()).map(|p| ports.iter().zip(&had).any(|(to, h)| *to == Some(p) && (h.0.is_some() || !h.1.is_empty()))).collect();
    let fresh: Vec<usize> = (0..new.len()).filter(|p| !ports.contains(&Some(*p))).collect();
    let gone: Vec<usize> = (0..old.len()).filter(|p| ports[*p].is_none()).collect();
    let mut lost = Vec::new();
    for &p in &gone {
        let name = old[p].key;
        // (typed over: another name stands in its place; else the one that is new, for the one that is gone)
        let here = before.iter().find(|(n, at)| n == name && edit.within(*at, n.len()));
        let over = here.and_then(|(_, at)| now.iter().find(|(_, x)| x == at)).and_then(|(n, _)| port(n));
        let to = over.or(if let ([k], [_]) = (&fresh[..], &gone[..]) { Some(*k) } else { None }).filter(|k| !taken[*k]);
        let (wire, packs) = &had[p];
        match to {
            Some(k) => {
                ports[p] = Some(k);
                taken[k] = true;
            }
            None if wire.is_some() || !packs.is_empty() => {
                let at = here.or(before.iter().find(|(n, _)| n == name)).map_or(0, |x| edit.moves(x.1));
                lost.push(Gone { name: name.to_owned(), at, from: *wire, packs: packs.clone() });
            }
            None => {}
        }
    }
    let mut back = Vec::new();
    left.names.retain_mut(|x| {
        let typed = edit.old == 0 && edit.at == x.at;
        let again = now.iter().find(|(n, at)| *n == x.name || (typed && *at == x.at)).and_then(|(n, _)| port(n)).filter(|p| !taken[*p]);
        x.at = edit.moves(x.at);
        if let Some(p) = again {
            taken[p] = true;
            back.push((p, x.from, std::mem::take(&mut x.packs)));
        }
        again.is_none()
    });
    left.names.extend(lost);
    g.let_go = left;
    let Some(n) = g.node_mut(id) else { return };
    n.params.insert(kind.key.into(), json!(text));
    n.op = to;
    if from != to {
        g.wires.retain_mut(|w| {
            let now = if w.to == id { ports.get(w.port).copied().flatten() } else { Some(w.port) };
            w.port = now.unwrap_or(w.port);
            now.is_some()
        });
        for k in &mut g.packs {
            k.ins = k.ins.iter().filter_map(|(n, p)| if *n == id { Some((*n, ports.get(*p).copied().flatten()?)) } else { Some((*n, *p)) }).collect();
        }
    }
    for (p, from, packs) in back {
        if let Some((f, o)) = from {
            let _ = g.connect(f, o, id, p);
        }
        for (k, i) in packs {
            if let Some(k) = g.pack_mut(k) {
                k.ins.insert(i.min(k.ins.len()), (id, p));
            }
        }
    }
    g.sync_wired();
}

/// The text is not typed in any more: what it let go of is gone.
pub fn typed_out(g: &mut Graph) {
    g.let_go = LetGo::default();
}

/// A wire into a Text with nothing written in it (into its text: `port`; or into the node, wherever it goes) has a name there, called
/// what the wire is, for words to be written around (`None`: another node, which takes a wire as it does).
pub fn take(g: &mut Graph, id: u64, port: Option<usize>, (from, out): (u64, usize)) -> Option<Result<(), String>> {
    let op = g.node(id)?.op;
    let w = written(op).filter(|w| !w.formula)?;
    g.node(id).filter(|n| n.text(w.key).trim().is_empty() && !g.rings(from, id))?;
    port.is_none_or(|p| widget_input(op, w.key) == Some(p)).then_some(())?;
    let src = g.node(from)?;
    let name = match def(src.op).outputs.get(out)? {
        _ if is_service(src.op, Service::Tool) => "text".into(),
        s if as_written(src.op, s) => s.name.to_owned(),
        s => crate::i18n::slot(s.name),
    };
    let name = name.chars().map(|c| if n_text::name_char(c) { c } else { '_' }).collect::<String>();
    let name = Some(name.trim_matches('_')).filter(|n| !n.is_empty()).unwrap_or("text");
    write(g, id, &format!("{{{name}}}"));
    Some(g.connect(from, out, id, 0))
}

#[cfg(test)]
mod tests {
    use super::super::tests::demo_app;
    use super::*;

    fn text_of(app: &App, id: u64) -> String {
        let n = app.graph.node(id).unwrap();
        n.text(written(n.op).unwrap().key)
    }

    /// What is wired into each of a node's names.
    fn wired(app: &App, id: u64) -> Vec<(&'static str, Option<u64>)> {
        let op = app.graph.node(id).unwrap().op;
        def(op).inputs.iter().enumerate().filter(|(_, s)| s.widget.is_none()).map(|(p, s)| (s.key, app.graph.input_of(id, p).map(|f| f.0))).collect()
    }

    /// Types and rubs out in a node's text, a character at a time, as its field tells of it.
    fn type_at(app: &mut App, id: u64, at: usize, rub: usize, text: &str) {
        let key = written(app.graph.node(id).unwrap().op).unwrap().key;
        let mut s: Vec<char> = text_of(app, id).chars().collect();
        for k in 0..rub {
            s.remove(at + rub - 1 - k);
            set_param(app, id, key, json!(s.iter().collect::<String>()));
        }
        for (k, c) in text.chars().enumerate() {
            s.insert(at + k, c);
            set_param(app, id, key, json!(s.iter().collect::<String>()));
        }
    }

    fn three(app: &mut App, op: Op, text: &str) -> (u64, [u64; 3]) {
        let id = app.graph.add(op, 400.0, 0.0);
        set_param(app, id, written(op).unwrap().key, json!(text));
        let from = [0; 3].map(|_| app.graph.add(Op::Number, 0.0, 0.0));
        (id, from)
    }

    #[test]
    fn a_name_that_is_typed_is_an_input() {
        let mut app = demo_app();
        let id = app.graph.add(Op::TextBox, 0.0, 0.0);
        assert_eq!(wired(&app, id), []);
        type_at(&mut app, id, 0, 0, "一只{主体}, {style}");
        assert_eq!(wired(&app, id), [("主体", None), ("style", None)]);
        assert!(def(app.graph.node(id).unwrap().op).inputs.iter().all(|s| s.optional) && app.graph.node(id).unwrap().shows_input(1));
        // (the same names are the same kind of node, whatever is around them; its options and output are those of every Text)
        let other = app.graph.add(Op::TextBox, 0.0, 0.0);
        write(&mut app.graph, other, "{主体} {style} {主体}");
        assert_eq!(app.graph.node(other).unwrap().op, app.graph.node(id).unwrap().op);
        assert!(def(app.graph.node(id).unwrap().op).inputs[2..].iter().map(|s| s.widget).eq(def(Op::TextBox).inputs.iter().map(|s| s.widget)));
        // an expression's, a new one with those of what stands in it
        let f = app.graph.add(Op::Formula, 0.0, 0.0);
        assert_eq!(wired(&app, f), [("a", None), ("b", None)]);
        set_param(&mut app, f, "expression", json!("max(宽度, a) * 2"));
        assert_eq!(wired(&app, f), [("宽度", None), ("a", None)]);
        assert!(def(app.graph.node(f).unwrap().op).inputs[..2].iter().all(|s| !s.optional && s.ty == Ty::Number));
        // (as many as there is room for)
        write(&mut app.graph, id, &(0..100).map(|k| format!("{{n{k}}}")).collect::<String>());
        assert_eq!(wired(&app, id).len(), MOST);
        assert!(def(app.graph.node(id).unwrap().op).inputs.len() <= 64);
    }

    #[test]
    fn a_wire_stays_with_its_name_whatever_it_is_called() {
        let mut app = demo_app();
        let (id, [x, y, _]) = three(&mut app, Op::TextBox, "a {cat} and {hat}.");
        app.graph.connect(x, 0, id, 0).unwrap();
        app.graph.connect(y, 0, id, 1).unwrap();
        // a new one before them
        type_at(&mut app, id, 0, 0, "{big} ");
        assert_eq!(wired(&app, id), [("big", None), ("cat", Some(x)), ("hat", Some(y))]);
        // rubbed out letter by letter, and another in its place
        type_at(&mut app, id, 9, 3, "dog");
        assert_eq!(text_of(&app, id), "{big} a {dog} and {hat}.");
        assert_eq!(wired(&app, id), [("big", None), ("dog", Some(x)), ("hat", Some(y))]);
        // all of it at once, as a selection typed over
        set_param(&mut app, id, "text", json!("{big} a {dog} and {s}."));
        assert_eq!(wired(&app, id)[2], ("s", Some(y)));
        // moved about: by its name
        set_param(&mut app, id, "text", json!("{s} {dog}"));
        assert_eq!(wired(&app, id), [("s", Some(y)), ("dog", Some(x))]);
        // taken out and put back (⌘Z in the field)
        set_param(&mut app, id, "text", json!("{s} "));
        assert_eq!((wired(&app, id), app.graph.wires.len()), (vec![("s", Some(y))], 1));
        set_param(&mut app, id, "text", json!("{s} {dog}"));
        assert_eq!(wired(&app, id), [("s", Some(y)), ("dog", Some(x))]);
        // a name typed elsewhere is a new one
        set_param(&mut app, id, "text", json!("{s} "));
        type_at(&mut app, id, 0, 0, "{new}");
        assert_eq!(wired(&app, id), [("new", None), ("s", Some(y))]);
        // and once the field is left, what it let go of is gone
        typed_out(&mut app.graph);
        type_at(&mut app, id, 9, 0, "{dog}");
        assert_eq!(wired(&app, id), [("new", None), ("s", Some(y)), ("dog", None)]);
    }

    #[test]
    fn two_places_of_a_name_and_an_expression() {
        let mut app = demo_app();
        let (id, [x, y, z]) = three(&mut app, Op::TextBox, "{cat}, {cat}");
        app.graph.connect(x, 0, id, 0).unwrap();
        // the first is renamed: the wire is the other's still; the second too: it goes with it
        type_at(&mut app, id, 1, 3, "dog");
        assert_eq!(wired(&app, id), [("dog", None), ("cat", Some(x))]);
        type_at(&mut app, id, 8, 3, "dog");
        assert_eq!(wired(&app, id), [("dog", Some(x))]);
        let f = app.graph.add(Op::Formula, 0.0, 0.0);
        for (from, port) in [(y, 0), (z, 1)] {
            app.graph.connect(from, 0, f, port).unwrap();
        }
        type_at(&mut app, f, 4, 1, "width");
        assert_eq!((text_of(&app, f).as_str(), wired(&app, f)), ("a + width", vec![("a", Some(y)), ("width", Some(z))]));
        // (what is left of one is not another)
        set_param(&mut app, f, "expression", json!("width"));
        assert_eq!(wired(&app, f), [("width", Some(z))]);
        // a wire let go over the canvas, a Text chosen for it
        let t = app.graph.add(Op::TextBox, 0.0, 0.0);
        let size = app.graph.add(Op::ColorPick, 0.0, 0.0);
        take(&mut app.graph, t, None, (size, 0)).unwrap().unwrap();
        assert_eq!((text_of(&app, t).as_str(), wired(&app, t)), ("{RGB_整数}", vec![("RGB_整数", Some(size))]));
        assert!(take(&mut app.graph, t, None, (size, 0)).is_none() && take(&mut app.graph, f, None, (size, 0)).is_none(), "one that has its text, another node");
        let (empty, split) = (app.graph.add(Op::TextBox, 0.0, 0.0), widget_input(Op::TextBox, "split"));
        assert!(take(&mut app.graph, empty, split, (size, 0)).is_none(), "another option of it");
    }

    /// A pack that lets a name out goes on doing so under what it is called.
    #[test]
    fn a_pack_lets_it_out_still() {
        let mut app = demo_app();
        let (id, [x, ..]) = three(&mut app, Op::TextBox, "{a} {b}");
        app.graph.connect(x, 0, id, 1).unwrap();
        app.graph.packs.push(Pack { id: 900, ins: vec![(id, 1), (id, 0)], outs: vec![(id, 0)], ..Pack::default() });
        app.graph.node_mut(id).unwrap().pack = 900;
        let ins = |app: &App| app.graph.packs[0].ins.iter().map(|(_, p)| def(app.graph.node(id).unwrap().op).inputs[*p].key).collect::<Vec<_>>();
        type_at(&mut app, id, 5, 1, "long");
        assert_eq!((ins(&app), wired(&app, id)), (vec!["long", "a"], vec![("a", None), ("long", Some(x))]));
        type_at(&mut app, id, 0, 0, "{new} ");
        assert_eq!((ins(&app), app.graph.packs[0].outs.len()), (vec!["long", "a"], 1));
    }

    #[test]
    fn undo_a_file_and_the_clipboard_bring_its_names_back() {
        let mut app = demo_app();
        app.demo = false;
        app.graph.loaded = true;
        let (id, [x, y, _]) = three(&mut app, Op::TextBox, "{a} {b}");
        app.graph.connect(x, 0, id, 0).unwrap();
        app.graph.connect(y, 0, id, 1).unwrap();
        history_start_for_tests(&mut app.graph);
        set_param(&mut app, id, "text", json!("{c} only"));
        typed_out(&mut app.graph);
        save(&app);
        history::settle(&mut app.graph);
        let after = wired(&app, id);
        undo(&mut app);
        assert_eq!((text_of(&app, id).as_str(), wired(&app, id)), ("{a} {b}", vec![("a", Some(x)), ("b", Some(y))]));
        redo(&mut app);
        assert_eq!((text_of(&app, id).as_str(), wired(&app, id)), ("{c} only", after));
        undo(&mut app);
        // a file: only the text is in it
        let f = app.graph.add(Op::Formula, 0.0, 500.0);
        write(&mut app.graph, f, "height / 2");
        app.graph.connect(y, 0, f, 0).unwrap();
        save(&app);
        crate::app::flush_writes();
        let (instance, tab) = (app.graph.instance, app.graph.tab);
        app.graph = load_tab(&mut app, instance, tab);
        assert_eq!((wired(&app, id), wired(&app, f)), (vec![("a", Some(x)), ("b", Some(y))], vec![("height", Some(y))]));
        // copied with what is wired to it
        let clip = copy_items(&app, &[id, f]).unwrap();
        assert!(paste_items(&mut app, &clip, None, true));
        let copies: Vec<u64> = app.graph.sel.clone();
        assert_eq!((wired(&app, copies[0]), wired(&app, copies[1])), (wired(&app, id), wired(&app, f)));
        crate::app::flush_writes();
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }

    #[test]
    fn what_comes_in_is_written_where_its_name_is() {
        let run = |text: &str, split: bool, ins: &[Option<Data>]| {
            let op = of(Op::TextBox, text);
            let mut all = ins.to_vec();
            all.resize(def(op).inputs.len(), None);
            let p: Params = [("text".to_owned(), json!(text)), ("split".to_owned(), json!(split))].into_iter().collect();
            let dirs = local::Dirs { outputs: std::env::temp_dir(), temp: std::env::temp_dir(), inputs: std::env::temp_dir(), origin: None };
            local::run_node(def(op), &p, &all, Default::default(), &dirs).map(|o| o.outs[0].as_ref().unwrap().words())
        };
        let texts = |v: &[&str]| Some(Data::Text(v.iter().map(|s| (*s).to_owned()).collect()));
        let n = |v: &[f64]| Some(Data::Number(v.to_vec()));
        assert_eq!(run(" {a}: {b:.1f} {c}\n", false, &[texts(&["x", "y"]), n(&[0.25])]).unwrap(), [" x: 0.2 {c}\n", " y: 0.2 {c}\n"], "as it is written, blanks and all");
        assert_eq!(run("{w} × {h}, {on}", false, &[n(&[1024.0]), n(&[0.1 + 0.2]), Some(Data::Bool(vec![true]))]).unwrap(), ["1024 × 0.3, true"]);
        // lines: each an item, what came in with lines of its own too
        assert_eq!(run("a {x}\n\n b \nc {x}", true, &[texts(&["1", "2"])]).unwrap(), ["a 1", "b", "c 1"]);
        assert_eq!(run("{reply}", true, &[texts(&["one\ntwo\n", "three"])]).unwrap(), ["one", "two", "three"]);
        assert_eq!(run("", true, &[]).unwrap(), [""]);
        // anything: what a Preview would say of it
        let px = Px::gray(GrayImage::new(3, 2));
        assert_eq!(run("{m}", false, &[Some(Data::Mask(vec![px]))]).unwrap(), ["遮罩 3×2"]);
        assert_eq!(run("{a:.2f}", false, &[texts(&["x"])]).unwrap_err(), "「{a:.2f}」：文本用不了格式 f");
        // the text itself over a wire: `{a}` in it is the node's, other braces are words
        let over = widget_input(of(Op::TextBox, "{a}"), "text").unwrap();
        let mut ins = vec![None; over + 1];
        (ins[0], ins[over]) = (n(&[7.0]), texts(&["<{a} {b} {{a}} {{b}}>", "{a}"]));
        assert_eq!(run("{a}", false, &ins).unwrap(), ["<7 {b} {a} {{b}}>", "7"]);
    }

    /// Queued, then its names changed: the wires are those of now, and so is what is run.
    #[test]
    fn a_queued_text_goes_by_its_names_of_now() {
        let mut app = demo_app();
        let (id, [x, ..]) = three(&mut app, Op::TextBox, "a {cat}");
        let out = app.graph.add(Op::Preview, 800.0, 0.0);
        app.graph.connect(x, 0, id, 0).unwrap();
        app.graph.connect(id, 0, out, 0).unwrap();
        enqueue(&mut app, None, None, 2);
        set_param(&mut app, id, "text", json!("the {dog}"));
        super::super::tests::settle(&mut app);
        assert!(app.graph.done.iter().all(|d| d.ok), "{:?}", app.graph.note);
        assert_eq!(app.graph.node(out).unwrap().texts, ["the 0"]);
    }

    /// A tool's parameters are the names, and have to be given.
    #[test]
    fn a_name_is_a_tools_parameter() {
        let mut app = demo_app();
        let (id, _) = three(&mut app, Op::TextBox, "{subject} in {主体}, {text}");
        let (tool, f) = (app.graph.add(Op::McpTool, 0.0, 0.0), app.graph.add(Op::Formula, 0.0, 0.0));
        for (k, (to, port)) in [(id, 0), (id, 1), (id, 2), (f, 0), (id, widget_input(app.graph.node(id).unwrap().op, "split").unwrap())].into_iter().enumerate() {
            app.graph.connect(tool, k, to, port).unwrap();
        }
        let ps = tool::params(&app.graph, tool);
        let is: Vec<_> = ps.iter().map(|p| (p.is.name.as_str(), p.ty, p.is.required)).collect();
        assert_eq!(is, [("subject", Ty::Text, true), ("param_2", Ty::Text, true), ("text", Ty::Text, true), ("a", Ty::Number, true), ("split", Ty::Bool, false)]);
        assert_eq!(ps[0].is.schema, json!({"type": "string"}));
        assert_eq!((slot_name(Op::TextBox, 0), slot_name(app.graph.node(id).unwrap().op, 0)), (None, Some("subject".into())));
    }
}
