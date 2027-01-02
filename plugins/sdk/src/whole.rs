//! Networks that see a whole sequence at once, pass after pass: text and sound of a masked-diffusion model, a DiT's blocks. All rows go through a layer together; which of them see which is said
//! by runs. The ops are `engine/src/pipeline/row_ops_whole.cpp`'s.

use crate::model::{At, Maker, Ops, Plan};
use crate::json;
use serde::{Deserialize, Serialize};

/// Which matrix of such a network it is: its kernels want each laid out in its own way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// q, k and v of a block, one behind the other
    Qkv,
    /// another one of a block
    Block,
    /// a gate with its up matrix
    Glu,
    /// one outside of the blocks
    Alone,
}
pub trait Matrices {
    /// Matrices of a file, one behind the other (their names without `.weight`), for [`Whole`]'s ops, in the precision of [`Maker::precision`].
    fn whole(&mut self, name: &str, file: &str, of: &[&str], part: Part);
}
impl Matrices for Maker {
    fn whole(&mut self, name: &str, file: &str, of: &[&str], part: Part) {
        let whole = match part { Part::Qkv => "qkv", Part::Block | Part::Glu => "block", Part::Alone => "alone" };
        self.put_in("matrices", name, json!({"file": file, "of": of, "glu": part == Part::Glu, "whole": whole}));
    }
}

/// Queries that see the same keys: rows of both, each run's from a multiple of 16 on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub first: usize,
    pub rows: usize,
    pub keys_first: usize,
    pub keys: usize,
}
impl Run {
    /// Rows that see each other.
    pub fn own(first: usize, rows: usize) -> Run {
        Run { first, rows, keys_first: first, keys: rows }
    }
}
/// Heads of q, of k and v, and how wide one is.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub heads: usize,
    pub kv: usize,
    pub d: usize,
}
/// Columns v is given room for: whole blocks of 64 keys, from wherever a run's begin.
pub fn room(rows: usize) -> usize {
    (rows + 63).next_multiple_of(64)
}
/// Where the rows of [`Whole::whole_linear`] go: 16-bit ones, fp32, added to fp32 ones.
#[derive(Clone, Copy, Debug)]
pub enum Goes {
    Half = 0,
    Full = 1,
    Onto = 2,
}

pub trait Whole: Ops {
    /// The RMSNorm (its weight, its eps) of fp32 rows through the matrix `[q | k | v]`, a head's norm on q and k (their weights) and its halves turned by cs `[rows][d / 2]` (cos, sin).
    #[allow(clippy::too_many_arguments)]
    fn whole_qkv(&mut self, x: impl Into<At>, norm: (At, f32), w: &str, [qn, kn]: [At; 2], cs: impl Into<At>, [q, k, v]: [&At; 3], rows: usize, s: Shape) {
        self.op("whole_qkv", &[
            ("x", x.into().into()), ("norm", norm.0.into()), ("w", w.into()), ("q_norm", qn.into()), ("k_norm", kn.into()), ("cs", cs.into().into()), ("q", q.into()), ("k", k.into()), ("v", v.into()),
            ("rows", rows.into()), ("heads", s.heads.into()), ("kv_heads", s.kv.into()), ("d", s.d.into()), ("most", room(rows).into()), ("eps", norm.1.into()),
        ]);
    }
    /// o `[rows][heads d]` of q over k and v (of `keys` rows); rows of no run are zeros.
    #[allow(clippy::too_many_arguments)]
    fn whole_attention(&mut self, [q, k, v]: [&At; 3], runs: (&At, usize), o: impl Into<At>, rows: usize, keys: usize, s: Shape) {
        self.op("whole_attention", &[
            ("q", q.into()), ("k", k.into()), ("v", v.into()), ("runs", runs.0.into()), ("o", o.into().into()), ("n", runs.1.into()), ("rows", rows.into()), ("keys", keys.into()), ("heads", s.heads.into()),
            ("kv_heads", s.kv.into()), ("d", s.d.into()), ("most", room(keys).into()),
        ]);
    }
    /// `[rows][in]` through a matrix; with a norm x are fp32 rows, else 16-bit ones.
    fn whole_linear(&mut self, x: impl Into<At>, norm: Option<(At, f32)>, w: &str, y: impl Into<At>, rows: usize, to: Goes) {
        let (norm, eps) = norm.map_or((None, 0.0), |n| (Some(n.0), n.1));
        self.op("whole_linear", &[("x", x.into().into()), ("norm", norm.into()), ("w", w.into()), ("y", y.into().into()), ("rows", rows.into()), ("eps", eps.into()), ("mode", (to as usize).into())]);
    }
    /// `y += down (silu(gate x') up x')`, x' the RMSNorm of fp32 rows; y may be x.
    fn whole_mlp(&mut self, x: impl Into<At>, norm: (At, f32), [up, down]: [&str; 2], y: impl Into<At>, rows: usize) {
        self.op("whole_mlp", &[("x", x.into().into()), ("norm", norm.0.into()), ("up", up.into()), ("down", down.into()), ("y", y.into().into()), ("rows", rows.into()), ("eps", norm.1.into())]);
    }
}
impl<T: Ops> Whole for T {}

/// A transformer over whole sequences: RMS norms, one of a head on q and k, rotate-half turns, SwiGLU. Its parts in the model are called `<name>.<layer>.<part>`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Stack {
    pub name: String,
    pub h: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv: usize,
    pub d: usize,
    pub eps: f32,
}
impl Stack {
    /// Its matrices and norms out of a file: `<prefix>layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm, post_attention_layernorm, mlp.{gate,up,down}_proj}`, `<prefix>norm`.
    pub fn load(&self, m: &mut Maker, file: &str, prefix: &str) {
        for l in 0..self.layers {
            let (at, n) = (|x: &str| format!("{prefix}layers.{l}.{x}"), |x: &str| format!("{}.{l}.{x}", self.name));
            for (x, of) in [("n1", "input_layernorm"), ("n2", "post_attention_layernorm"), ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")] { m.vector(&n(x), file, &at(&format!("{of}.weight")), 0); }
            m.whole(&n("qkv"), file, &[&at("self_attn.q_proj"), &at("self_attn.k_proj"), &at("self_attn.v_proj")], Part::Qkv);
            m.whole(&n("o"), file, &[&at("self_attn.o_proj")], Part::Block);
            m.whole(&n("up"), file, &[&at("mlp.gate_proj"), &at("mlp.up_proj")], Part::Glu);
            m.whole(&n("down"), file, &[&at("mlp.down_proj")], Part::Block);
        }
        m.vector(&format!("{}.norm", self.name), file, &format!("{prefix}norm.weight"), 0);
    }
    /// The last norm, for a matrix that reads the rows behind the layers.
    pub fn norm(&self) -> Option<(At, f32)> {
        Some((At::from(format!("{}.norm", self.name).as_str()), self.eps))
    }
    /// Every layer added to the fp32 rows x `[rows][h]`; cs `[rows][d / 2]` (cos, sin). Rows of no run are zeros, and stay so.
    pub fn run(&self, p: &mut Plan, x: &At, cs: &At, runs: &[Run], rows: usize) {
        let s = Shape { heads: self.heads, kv: self.kv, d: self.d };
        let of = p.input(&runs.iter().flat_map(|r| [r.first as i32, r.rows as i32, r.keys_first as i32, r.keys as i32]).collect::<Vec<_>>());
        for l in 0..self.layers {
            let n = |x: &str| format!("{}.{l}.{x}", self.name);
            let at = |x: &str| At::from(n(x).as_str());
            p.fuse(|g| {
                let (q, k, v, o) = (g.value(), g.value(), g.value(), g.value());
                g.whole_qkv(x, (at("n1"), self.eps), &n("qkv"), [at("qn"), at("kn")], cs, [&q, &k, &v], rows, s);
                g.whole_attention([&q, &k, &v], (&of, runs.len()), &o, rows, rows, s);
                g.whole_linear(&o, None, &n("o"), x, rows, Goes::Onto);
            });
            p.whole_mlp(x, (at("n2"), self.eps), [&n("up"), &n("down")], x, rows);
        }
    }
}
