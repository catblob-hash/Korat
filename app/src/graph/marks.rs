//! What is set on a picture or drawn on the ground in an editor of the app's, and kept in a node's option: marks (points and boxes), a path.

use serde_json::{Value, json};

use super::{Node, Params};
use crate::app::App;

/// The marked objects' colours, the backend's (its `vision/segment.rs`).
pub const COLOURS: [u32; 10] = [0x409CFF, 0xFF9500, 0x30D158, 0xFF4564, 0xBF5AF2, 0xFFD60A, 0x64D2FF, 0xFF783C, 0x78DC82, 0xE678C8];

/// Where a mark is, in 0–1 of the picture: a point, or a box's corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum At {
    Point(f32, f32),
    Box([f32; 4]),
}

/// A mark on Segment's picture: an object is what its points and its box point at (`keep` false: what it is not).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    /// from 1
    pub object: u32,
    /// of a video, from 0
    pub frame: u32,
    pub keep: bool,
    pub at: At,
}

/// The marks an option keeps.
pub fn marks_of(p: &Params, key: &str) -> Vec<Mark> {
    let read = |m: &Value| {
        let f = |v: &Value| v.as_f64().map(|v| (v as f32).clamp(0.0, 1.0));
        let at = match m["box"].as_array() {
            Some(b) => At::Box([f(b.first()?)?, f(b.get(1)?)?, f(b.get(2)?)?, f(b.get(3)?)?]),
            None => At::Point(f(&m["x"])?, f(&m["y"])?),
        };
        Some(Mark { object: m["object"].as_u64().unwrap_or(1).clamp(1, 999) as u32, frame: m["frame"].as_u64().unwrap_or(0) as u32, keep: m["keep"].as_bool().unwrap_or(true), at })
    };
    p.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(read).collect()
}

/// As the backend takes them (what goes without saying left out).
pub fn marks_value(l: &[Mark]) -> Value {
    let r = |v: f32| json!((f64::from(v) * 1e4).round() / 1e4);
    l.iter()
        .map(|m| {
            let mut o = json!({"object": m.object});
            match m.at {
                At::Point(x, y) => (o["x"], o["y"]) = (r(x), r(y)),
                At::Box(b) => o["box"] = json!(b.map(r)),
            }
            if m.frame > 0 {
                o["frame"] = json!(m.frame);
            }
            if !m.keep {
                o["keep"] = json!(false);
            }
            o
        })
        .collect()
}

pub fn set_marks(app: &mut App, id: u64, key: &str, l: &[Mark]) {
    let v = if l.is_empty() { Value::Null } else { marks_value(l) };
    super::set_param(app, id, key, v);
    super::refresh_families(app);
}

/// A node's path: points in metres from the start.
pub fn path_of(n: &Node, key: &str) -> Vec<[f32; 2]> {
    let point = |p: &Value| Some([p[0].as_f64()? as f32, p[1].as_f64()? as f32]);
    n.params.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(point).collect()
}

pub fn set_path(app: &mut App, id: u64, key: &str, l: &[[f32; 2]]) {
    let r = |v: f32| json!((f64::from(v) * 100.0).round() / 100.0);
    let v = if l.is_empty() { Value::Null } else { l.iter().map(|p| json!([r(p[0]), r(p[1])])).collect() };
    super::set_param(app, id, key, v);
}
