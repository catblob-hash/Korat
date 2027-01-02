//! 3D models of before: one wire, whole.

use serde_json::json;

use super::*;
use crate::graph::library_tests::{app_with, opened, written_and_read};

/// A workflow of version 13 with a model on one wire: what it goes to has all four kinds of its data, and Preview and Save are those of 3D models. One
/// written since is left as it is.
#[test]
fn a_model_on_one_wire_is_on_four() {
    let mut app = app_with(&[]);
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let api = crate::graph::defs().iter().find(|d| d.key == "api-meshy-rigging").unwrap();
    let file = json!({"version": 13, "nodes": [
        {"id": 1, "op": "load-mesh", "params": {"mesh": "hero.glb"}, "outs": ["mesh"]},
        {"id": 2, "op": "mesh-transform", "params": {"x": 2.0}, "ins": ["mesh"], "outs": ["mesh"]},
        {"id": 3, "op": "render-3d", "params": {"yaw": 12.0}, "ins": ["model"]},
        {"id": 4, "op": "save-any", "params": {"prefix": "a/b", "mesh_format": "obj", "exists": "覆盖"}, "ins": ["input"]},
        {"id": 5, "op": "preview", "ins": ["input"]},
        {"id": 6, "op": "api-meshy-rigging", "ins": ["mesh"], "outs": ["3D 模型", "行走动画"]},
        {"id": 7, "op": "preview", "ins": ["input"]},
        {"id": 8, "op": "mesh-simplify", "params": {"faces": 500}, "ins": ["mesh"], "outs": ["mesh"]},
        {"id": 9, "op": "preview", "ins": ["input"]},
        {"id": 10, "op": "load-image", "outs": ["image"]},
        {"id": 11, "op": "save-any", "ins": ["input"]},
    ], "wires": [
        {"from": 1, "out": 0, "to": 2, "port": 0}, {"from": 2, "out": 0, "to": 3, "port": 0}, {"from": 2, "out": 0, "to": 4, "port": 0}, {"from": 1, "out": 0, "to": 5, "port": 0},
        {"from": 1, "out": 0, "to": 6, "port": 0}, {"from": 6, "out": 0, "to": 7, "port": 0}, {"from": 1, "out": 0, "to": 8, "port": 0}, {"from": 8, "out": 0, "to": 9, "port": 0},
        {"from": 10, "out": 0, "to": 11, "port": 0},
    ]});
    let g = opened(&mut app, inst, &file);
    let ends = |g: &Graph, from: u64, to: u64| {
        let (a, b) = (def(g.node(from).unwrap().op), def(g.node(to).unwrap().op));
        g.wires.iter().filter(|w| (w.from, w.to) == (from, to)).map(|w| (library::out_key(a.outputs[w.out].key), b.inputs[w.port].key)).collect::<Vec<_>>()
    };
    let all = |first: &'static str| vec![("mesh", first), ("texture", "texture"), ("normal", "normal"), ("rig", "rig")];
    assert_eq!((ends(&g, 1, 2), ends(&g, 2, 3), ends(&g, 2, 4), ends(&g, 1, 5), ends(&g, 6, 7)), (all("mesh"), all("model"), all("mesh"), all("mesh"), all("mesh")));
    assert_eq!(ends(&g, 1, 6), [("mesh", "mesh"), ("texture", "mesh_texture"), ("normal", "mesh_normal"), ("rig", "mesh_rig")]);
    let is = |id: u64| g.node(id).unwrap().op;
    assert_eq!((is(4), is(5), is(7), is(11)), (Op::Save3d, Op::Preview3d, Op::Preview3d, Op::SaveAny));
    let saved = g.node(4).unwrap();
    assert_eq!((saved.text("prefix"), saved.text("mesh_format"), saved.text("exists")), ("a/b".to_owned(), "obj".to_owned(), "覆盖".to_owned()));
    // (what is not there any more stays, with its wires)
    assert_eq!((library::is_missing(is(8)), is(9)), (true, Op::Preview3d));
    assert_eq!((g.input_of(8, 0), g.input_of(9, 0)), (Some((1, 0)), Some((8, 0))));
    assert_eq!(library::out_key(api.outputs[4].name), "行走动画");
    // one of now, a wire taken off by its user: it stays off
    let mut g = g;
    let rig = def(Op::Render3d).inputs.iter().position(|s| s.key == "rig").unwrap();
    g.disconnect(3, rig);
    let wires = g.wires.len();
    let g = written_and_read(&mut app, inst, g);
    assert_eq!((g.wires.len(), g.input_of(3, rig)), (wires, None));
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// An API node's further results are behind the four of its model: a file that tells them by numbers alone.
#[test]
fn numbers_of_before_go_past_the_new_ones() {
    let op = crate::graph::defs().iter().find(|d| d.key == "api-meshy-rigging").unwrap().op;
    assert_eq!(outputs_then(op), Some(vec![Some(0), Some(4), Some(5), Some(6)]));
    assert_eq!(outputs_then(Op::LoadMesh), Some(vec![Some(0)]));
    assert_eq!(outputs_then(Op::LoadImage), None);
}

/// The app is updated before a backend is: with that one's library a model is on one wire, an API's too, and every node of its is understood. Once the
/// backend has the four, so has the workflow, also one that was written by this app in between.
#[test]
fn a_backend_of_before_has_a_model_on_one_wire() {
    let now = library::active();
    let mut all = crate::demo::library(false);
    let then: Vec<Value> = serde_json::from_str(include_str!("../testdata/solid-1.3.2.json")).unwrap();
    let nodes = all["nodes"].as_array_mut().unwrap();
    nodes.retain(|n| !["preview-3d", "save-3d", "send-to-blender"].contains(&n["key"].as_str().unwrap()) && then.iter().all(|t| t["key"] != n["key"]));
    nodes.extend(then.clone());
    all["id"] = json!("0000000000000132");
    let old = library::read(&all).unwrap();
    for t in &then {
        let d = old.defs.iter().find(|d| t["key"] == d.key).unwrap();
        assert_eq!(d.lost, None, "{}", d.key);
    }
    library::activate(old);
    let mut app = app_with(&[]);
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let file = json!({"version": 13, "nodes": [
        {"id": 1, "op": "load-mesh", "outs": ["mesh"]}, {"id": 2, "op": "api-meshy-rigging", "ins": ["mesh"], "outs": ["3D 模型", "行走动画"]}, {"id": 3, "op": "save-any", "params": {"mesh_format": "obj"}, "ins": ["input"]}, {"id": 4, "op": "render-3d", "ins": ["model"]},
    ], "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}, {"from": 2, "out": 0, "to": 3, "port": 0}, {"from": 2, "out": 1, "to": 4, "port": 0}]});
    let g = opened(&mut app, inst, &file);
    assert_eq!((g.wires.len(), g.node(3).unwrap().op, g.node(3).unwrap().text("mesh_format")), (3, Op::SaveAny, "obj".to_owned()));
    let api = def(g.node(2).unwrap().op);
    assert_eq!((api.outputs.len(), api.outputs[1].ty, there()), (4, Ty::Mesh, false));
    // (written by this app, with that backend)
    app.graph = written_and_read(&mut app, inst, g);
    assert_eq!(app.graph.wires.len(), 3);
    file::renewed(&mut app, now);
    let g = &app.graph;
    assert_eq!((g.node(3).unwrap().op, g.node(3).unwrap().text("mesh_format")), (Op::Save3d, "obj".to_owned()));
    // (the walk is a rig now, which a mesh's input does not take: that wire goes)
    let count = |a: u64, b: u64| g.wires.iter().filter(|w| (w.from, w.to) == (a, b)).count();
    assert_eq!((count(1, 2), count(2, 3), count(2, 4)), (4, 4, 0));
    let _ = std::fs::remove_dir_all(&app.data_dir);
}
