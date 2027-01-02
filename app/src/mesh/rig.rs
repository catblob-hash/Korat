//! A model as its file has it: nodes hanging from each other, meshes on them, bones that pull at a mesh, and where every
//! node is in each moment. A [`Scene`] is how it all stands in one of them.

use std::sync::Arc;

use super::math::*;
use super::motion::{Joint, Motion};
use super::{Material, Part, Scene, Tex};

/// Moments a second its movements are read at, and how many at most (what is longer is cut).
pub const RATE: f64 = 30.0;
const MOST: usize = 30 * 60 * 5;
/// How far up from a node what moves it is looked for.
const DEEP: usize = 1000;

#[derive(Default)]
pub struct Node {
    pub name: String,
    pub up: Option<usize>,
    /// Its place in the one it hangs from, as it stands and in each moment (empty: it stands still).
    pub rest: M4,
    pub frames: Vec<M4>,
    /// Whether it is there at all (a file may hold more than its scene).
    pub there: bool,
}

/// What pulls at a mesh: the nodes, and what brings a vertex into each one's own space.
#[derive(Default)]
pub struct Skin {
    pub joints: Vec<(usize, M4)>,
}

/// A mesh on a node, in the node's space.
pub struct Held {
    pub part: Part,
    pub node: usize,
    pub skin: Option<usize>,
    /// Which joints pull at each vertex and how much: those of vertex `i` are `pulls[from[i]..from[i + 1]]`.
    pub from: Vec<u32>,
    pub pulls: Vec<(u32, f32)>,
}

#[derive(Default)]
pub struct Rig {
    pub nodes: Vec<Node>,
    pub skins: Vec<Skin>,
    pub held: Vec<Held>,
    pub materials: Vec<Material>,
    pub images: Vec<Arc<Tex>>,
    /// How many movements it has (the first is the one read).
    pub moves: usize,
}

/// How many moments a movement of `seconds` has that so many nodes make (what is kept of all of them has an end).
pub fn moments(seconds: f64, nodes: usize) -> usize {
    if seconds.is_finite() && seconds > 0.0 { ((seconds * RATE).round() as usize + 1).min(MOST).min(8_000_000 / nodes.max(1)) } else { 0 }
}

impl Rig {
    /// How many moments there are (0: nothing moves).
    pub fn len(&self) -> usize {
        self.nodes.iter().map(|n| n.frames.len()).max().unwrap_or(0)
    }

    /// Where every node is in a moment (none: as it stands).
    fn places(&self, at: Option<usize>) -> Vec<M4> {
        let mut out: Vec<Option<M4>> = vec![None; self.nodes.len()];
        let mut way = Vec::new();
        for i in 0..self.nodes.len() {
            // (up to one that is known; a ring of nodes ends too)
            let mut now = Some(i);
            while let Some(k) = now.filter(|k| out[*k].is_none() && way.len() <= self.nodes.len()) {
                way.push(k);
                now = self.nodes[k].up;
            }
            let mut m = now.and_then(|k| out[k]).unwrap_or(ONE);
            while let Some(k) = way.pop() {
                let n = &self.nodes[k];
                let own = at.and_then(|t| n.frames.get(t.min(n.frames.len().saturating_sub(1)))).unwrap_or(&n.rest);
                m = times(&m, own);
                out[k] = Some(m);
            }
        }
        out.into_iter().map(|m| m.unwrap_or(ONE)).collect()
    }

    /// All of it as it is in a moment (none: as it stands).
    pub fn scene(&self, at: Option<usize>) -> Scene {
        let places = self.places(at);
        let bones: Vec<Vec<M4>> = self.skins.iter().map(|s| s.joints.iter().map(|(n, back)| times(places.get(*n).unwrap_or(&ONE), back)).collect()).collect();
        let parts = self.held.iter().map(|h| h.stands(&places, &bones)).collect();
        Scene { parts, materials: self.materials.clone(), images: self.images.clone(), bones: self.skins.iter().map(|s| s.joints.len()).sum(), moves: self.moves }
    }

    /// Its bones alone, moving: those that pull at a mesh, else all that moves and what hangs from that.
    pub fn motion(&self) -> Option<Motion> {
        let len = self.len();
        if len == 0 {
            return None;
        }
        let mut of = vec![false; self.nodes.len()];
        self.skins.iter().flat_map(|s| &s.joints).filter(|(n, _)| *n < self.nodes.len()).for_each(|(n, _)| of[*n] = true);
        if !of.contains(&true) {
            for (i, there) in of.iter_mut().enumerate() {
                let mut now = Some(i);
                for _ in 0..self.nodes.len().min(DEEP) {
                    let Some(k) = now else { break };
                    *there |= self.nodes[k].there && self.nodes[k].frames.len() > 1;
                    now = self.nodes[k].up;
                }
            }
        }
        let kept: Vec<usize> = (0..of.len()).filter(|i| of[*i]).collect();
        let mut m = Motion { step: 1.0 / RATE, floor: true, ..Motion::default() };
        let mut ups = Vec::new();
        for (k, i) in kept.iter().enumerate() {
            m.joints.push(Joint::named(&self.nodes[*i].name));
            let mut now = self.nodes[*i].up;
            for _ in 0..self.nodes.len().min(DEEP) {
                let Some(u) = now else { break };
                if let Ok(u) = kept.binary_search(&u) {
                    m.bones.push([u, k]);
                    ups.push([u, k]);
                    break;
                }
                now = self.nodes[u].up;
            }
        }
        if m.bones.is_empty() {
            return None;
        }
        m.sided(&ups);
        m.frames = (0..len)
            .map(|t| {
                let p = self.places(Some(t));
                kept.iter().map(|i| [p[*i][3][0], p[*i][3][1], p[*i][3][2]]).collect()
            })
            .collect();
        Some(m)
    }
}

impl Held {
    fn stands(&self, places: &[M4], bones: &[Vec<M4>]) -> Part {
        let mut part = self.part.clone();
        let Some(bones) = self.skin.and_then(|s| bones.get(s)).filter(|_| self.from.len() == part.pos.len() + 1) else {
            super::ops::place(&mut part, places.get(self.node).unwrap_or(&ONE));
            return part;
        };
        super::bones::pulled(&mut part, &self.from, &self.pulls, bones, places.get(self.node).unwrap_or(&ONE));
        part
    }
}
