//! A 3D model was one wire, whole: now its mesh, its textures, its normal maps and what moves it have a wire each, wherever one is taken or given. In a file
//! of then a wire for the mesh alone is there: those for the other three are put beside it. Preview and Save took a model with everything else; it has a
//! node of its own for each. (Nothing changes where the library in use has none of this, which the file says.)

use super::*;
use crate::graph::n_api::beside;

/// Whether the library in use has a model as four kinds of data.
pub fn there() -> bool {
    op_of(Op::Save3d.0).is_some() && op_of(Op::Preview3d.0).is_some()
}

/// What Save had for a 3D model: its own node's now.
pub fn gone(op: Op) -> &'static [&'static str] {
    if op == Op::SaveAny { &["mesh_format"] } else { &[] }
}

/// An output of an API node's that a file tells by its type's name of then.
pub fn output_now(op: Op, said: &str) -> Option<usize> {
    (said == "3D 模型" && def(op).outputs.first().is_some_and(|s| s.ty == Ty::Mesh)).then_some(0)
}

/// Where the outputs of a node are that a file tells by numbers alone, which has only a model's own slot in front.
pub fn outputs_then(op: Op) -> Option<Vec<Option<usize>>> {
    let outs = &def(op).outputs;
    beside(outs, 0)?;
    Some((0..=outs.len() - 4).map(|k| Some(if k == 0 { 0 } else { k + 3 })).collect())
}

pub fn renew(g: &mut Graph) {
    if !there() {
        return;
    }
    let given = |g: &Graph, w: &Wire| g.node(w.from).is_some_and(|n| def(n.op).outputs.get(w.out).is_some_and(|s| s.ty == Ty::Mesh));
    for (then, now) in [(Op::Preview, Op::Preview3d), (Op::SaveAny, Op::Save3d)] {
        for id in of(g, then) {
            if g.wires.iter().any(|w| w.to == id && w.port == 0 && given(g, w)) {
                turn(g, id, now, &[("input", "mesh")], &[], |_, _| {});
            }
        }
    }
    let mut more = Vec::new();
    for w in g.wires.iter().filter(|w| given(g, w)) {
        let (Some(from), Some(to)) = (g.node(w.from).map(|n| def(n.op)), g.node(w.to).map(|n| def(n.op))) else { continue };
        if let (Some(outs), Some(ins)) = (beside(&from.outputs, w.out), beside_of(to, w.port)) {
            more.extend(outs.into_iter().zip(ins).map(|(o, i)| (w.from, o, w.to, i)));
        }
    }
    for (from, out, to, port) in more {
        if g.input_of(to, port).is_none() {
            let _ = g.connect(from, out, to, port);
        }
    }
}

/// The other three behind an input for a mesh.
fn beside_of(d: &Def, port: usize) -> Option<[usize; 3]> {
    beside(&d.inputs, port)
}

#[cfg(test)]
#[path = "solid_tests.rs"]
mod tests;
