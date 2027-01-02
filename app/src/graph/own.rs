//! An option several models share, where one of them has its own for it: another least, another value to start at (`own` in docs/node-protocol.md).
//! (What did not show in a file of before is nobody's either: a sampler of MiniMax H3's pictures had 20 steps written in it.)

use serde_json::{Value, json};

use super::{Node, Op, Params, W, before, def};
use crate::app::App;

/// Beside a node's options: what it was given of these by itself ({option: value}). A value that is another is somebody's, and so is any of a file that
/// does not have this.
pub const KEY: &str = "_own";

/// An option as it is on a node.
pub fn on(n: &Node, w: &W) -> W {
    let own = n.told.own.contains(w.key()).then(|| def(n.op).more(w.key()).and_then(|m| m.own)).flatten();
    let w = own.map_or(*w, |o| o.1);
    match (w, n.told.starts.get(w.key())) {
        (W::Int { key, label, min, max, step, .. }, Some(def)) => W::Int { key, label, min, max, step, def: *def },
        (W::Float { key, label, min, max, step, .. }, Some(def)) => W::Float { key, label, min, max, step, def: *def },
        _ => w,
    }
}

/// The options that are as the node's model has them, beside its values while it is asked for.
pub const NOW: &str = "_own_now";

/// ... and one of them, going by that.
pub(super) fn by(op: Op, p: &Params, w: &W) -> W {
    let now = p.get(NOW).and_then(Value::as_array).is_some_and(|l| l.iter().any(|k| k == w.key()));
    now.then(|| def(op).more(w.key()).and_then(|m| m.own)).flatten().map_or(*w, |o| o.1)
}

/// The option of a node by its key, as it is on it.
pub fn widget_of(n: &Node, key: &str) -> Option<W> {
    def(n.op).widgets.iter().find(|w| w.key() == key).map(|w| on(n, w))
}

fn options(op: Op) -> impl Iterator<Item = &'static str> {
    def(op).more.iter().filter(|m| m.own.is_some() || m.start_by.is_some()).map(|m| m.key)
}

/// Whether a kind of node has such options.
pub(super) fn has(op: Op) -> bool {
    options(op).next().is_some()
}

/// What a new node says of itself: what it starts at.
pub(super) fn started(op: Op) -> Option<Value> {
    has(op).then(|| def(op).widgets.iter().filter(|w| options(op).any(|k| k == w.key())).map(|w| (w.key().to_owned(), w.default_value())).collect())
}

/// The options that start as their node is wired: in a file that does not have one, nobody has set it.
pub(super) fn unset(op: Op, has: impl Fn(&str) -> bool) -> Vec<&'static str> {
    def(op).more.iter().filter(|m| m.start_by.is_some() && !has(m.key)).map(|m| m.key).collect()
}

/// A node out of a file: what the file has of such options is somebody's, unless it says otherwise (`says`); `unset`: what it does not have ([`unset`]).
pub(super) fn of_a_file(n: &mut Node, says: bool, unset: &[&'static str]) {
    let mut own = n.params.get(KEY).and_then(Value::as_object).filter(|_| says).cloned().unwrap_or_default();
    own.extend(unset.iter().filter_map(|k| Some(((*k).to_owned(), n.params.get(*k)?.clone()))));
    if says || !own.is_empty() {
        n.params.insert(KEY.to_owned(), json!(own));
    } else {
        n.params.remove(KEY);
    }
}

pub(super) fn same(a: &Value, b: &Value) -> bool {
    a == b || a.as_f64().is_some_and(|a| b.as_f64() == Some(a))
}

/// An option nobody set starts anew with another model. A number stays, but for one that is less than the model at hand has. Whether any did.
pub(super) fn refresh(app: &mut App) -> bool {
    let mut any = false;
    for n in app.graph.nodes.iter_mut().filter(|n| has(n.op) && !n.fam().is_empty()) {
        for key in options(n.op) {
            let Some(w) = widget_of(n, key) else { continue };
            let start = w.default_value();
            let now = n.params.get(key).unwrap_or(&Value::Null);
            let had = n.params.get(KEY).and_then(|o| o.get(key));
            let nobodys = had.is_some_and(|h| same(h, now)) || had.is_none() && before::did_not_show(n.op, key, n.fam());
            let none = matches!(w, W::Int { min, .. } if now.as_f64().is_some_and(|v| v < min));
            if !(nobodys || none) || had.is_some_and(|h| same(h, &start)) && same(now, &start) {
                continue;
            }
            let mut own = n.params.get(KEY).and_then(Value::as_object).cloned().unwrap_or_default();
            own.insert(key.to_owned(), start.clone());
            n.params.insert(key.to_owned(), start);
            n.params.insert(KEY.to_owned(), json!(own));
            any = true;
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::tests::demo_app;
    use super::super::*;

    fn file(app: &mut App, body: Value) -> Graph {
        let inst = crate::instances::add(app, "box".into(), crate::conn::ConnSettings::default());
        let path = file::tab_path(&app.data_dir, inst, 5);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body.to_string()).unwrap();
        file::load_tab(app, inst, 5)
    }

    /// Two of the speech models start otherwise with what others have too.
    #[test]
    fn a_value_nobody_set_is_the_models_own() {
        let mut app = demo_app();
        let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::Speak, 0.0, 0.0));
        app.graph.connect(load, 0, say, 0).unwrap();
        let run = |app: &mut App, model: &str| {
            set_param(app, load, "model", json!(format!("{model}/model.safetensors")));
            refresh_families(app);
            app.graph.node(say).unwrap().flag("text_first")
        };
        let (base, named) = ("Qwen3-TTS-1.7B-Base", "Qwen3-TTS-1.7B-CustomVoice");
        assert_eq!([run(&mut app, named), run(&mut app, base), run(&mut app, named)], [true, false, true]);
        // somebody's stays, from model to model
        set_param(&mut app, say, "text_first", json!(false));
        assert_eq!([run(&mut app, base), run(&mut app, named)], [false, false]);
        // (looked at again, nothing changes: a frame costs nothing)
        let state = app.graph.node(say).unwrap().params.state;
        app.graph.refreshed = None;
        refresh_families(&mut app);
        assert_eq!(app.graph.node(say).unwrap().params.state, state);
    }

    /// A file of before: the number a video was made with stays, that of a picture (it did not show, and was not asked for) does not. One saved
    /// since says whose it is.
    #[test]
    fn a_file_keeps_its_steps() {
        for (dit, saved, own, wants) in [
            ("minimax_h3_fl2va_int8_convrot.safetensors", 20.0, None, 20.0),
            ("minimax_h3_image_pruned_int8_convrot.safetensors", 20.0, None, 0.0),
            ("minimax_h3_image_pruned_int8_convrot.safetensors", 20.0, Some(json!({"steps": 0})), 20.0),
            ("minimax_h3_fl2va_int8_convrot.safetensors", 0.0, Some(json!({"steps": 0})), 0.0),
            ("Ray Qwen2.1编辑强化 turbo v1 int8convrot.safetensors", 20.0, None, 20.0),
        ] {
            let mut app = demo_app();
            let mut p = json!({"steps": saved});
            if let Some(o) = own {
                p[own::KEY] = o;
            }
            let g = file(&mut app, json!({"version": 12, "nodes": [{"id": 1, "op": "load-model", "x": 0, "y": 0, "params": {"dit": dit}}, {"id": 2, "op": "sample", "x": 400, "y": 0, "params": p}], "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}]}));
            app.graph = g;
            refresh_families(&mut app);
            assert_eq!(app.graph.node(2).unwrap().num("steps"), Some(wants), "{dit} {saved}");
            // (and so do its copies)
            app.graph.sel = vec![1, 2];
            duplicate(&mut app);
            refresh_families(&mut app);
            let all: Vec<Option<f64>> = app.graph.nodes.iter().filter(|n| n.op == Op::Sample).map(|n| n.num("steps")).collect();
            assert_eq!(all, [Some(wants); 2], "{dit} {saved}: copied");
        }
    }
}
