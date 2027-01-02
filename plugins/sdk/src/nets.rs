//! Networks as plans: the layers of an ordinary transformer (RMSNorm, attention with paged K and V, SwiGLU; or GPT-2's) whose passes are steps, a row of every sequence, and prompts, many rows of
//! them. It is what the engine does with `models/plain_net.h`, op by op, so that it launches the same.

use crate::model::{Act, At, Codes, Heads, Keep, Lies, Made, Maker, Ops, PAGE, Paged, Plan, Qkv, Rows, Sum, To};
use serde::{Deserialize, Serialize};

/// A transformer. Its parts in the model are called `<name>.<layer>.<part>`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Net {
    pub name: String,
    pub h: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv: usize,
    pub d: usize,
    pub ffn: usize,
    pub eps: f32,
    pub qk_norm: bool,
    /// a row sees itself and so many - 1 before it; 0: all
    pub window: usize,
    /// the turns of a position, `[d / 2]`
    pub freq: Vec<f32>,
    /// GPT-2: LayerNorms with their shifts, a feed-forward without a gate (the tanh GELU), biases everywhere, nothing is turned: its positions are in the rows
    #[serde(default)]
    pub gpt2: bool,
}

/// `1 / theta^(2 i / d)`
pub fn turns(theta: f64, d: usize) -> Vec<f32> {
    (0..d / 2).map(|i| 1.0f32 / (f64::from(theta as f32).powf(f64::from((2 * i) as f32 / d as f32)) as f32)).collect()
}

impl Net {
    /// Its matrices and norms out of a file: `<prefix>layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm, post_attention_layernorm, mlp.{gate,up,down}_proj}`, `<prefix>norm`.
    /// GPT-2's: `<prefix>h.N.{ln_1, attn.c_attn, attn.c_proj, ln_2, mlp.c_fc, mlp.c_proj}`, `<prefix>ln_f`, the matrices stored `[inputs][outputs]`.
    pub fn load(&self, m: &mut Maker, file: &str, prefix: &str) {
        if self.gpt2 {
            for l in 0..self.layers {
                for (n, of) in [("ln1", "ln_1"), ("ln2", "ln_2")] {
                    m.vector(&format!("{}.{l}.{n}", self.name), file, &format!("{prefix}h.{l}.{of}.weight"), 0);
                    m.vector(&format!("{}.{l}.{n}.b", self.name), file, &format!("{prefix}h.{l}.{of}.bias"), 0);
                }
                for (n, of) in [("qkv", "attn.c_attn"), ("o", "attn.c_proj"), ("up", "mlp.c_fc"), ("down", "mlp.c_proj")] {
                    m.matrix(&format!("{}.{l}.{n}", self.name), file, &[&format!("{prefix}h.{l}.{of}")], Lies { turned: true, ..Lies::default() });
                    m.vector(&format!("{}.{l}.{n}.b", self.name), file, &format!("{prefix}h.{l}.{of}.bias"), 0);
                }
            }
            m.vector(&format!("{}.norm", self.name), file, &format!("{prefix}ln_f.weight"), 0);
            m.vector(&format!("{}.norm.b", self.name), file, &format!("{prefix}ln_f.bias"), 0);
            return;
        }
        for l in 0..self.layers {
            let (p, n) = (format!("{prefix}layers.{l}."), |x: &str| format!("{}.{l}.{x}", self.name));
            let of = |x: &str| format!("{p}{x}");
            m.vector(&n("ln1"), file, &of("input_layernorm.weight"), 0);
            m.vector(&n("ln2"), file, &of("post_attention_layernorm.weight"), 0);
            if self.qk_norm {
                m.vector(&n("qn"), file, &of("self_attn.q_norm.weight"), 0);
                m.vector(&n("kn"), file, &of("self_attn.k_norm.weight"), 0);
            }
            m.matrix(&n("qkv"), file, &[&of("self_attn.q_proj"), &of("self_attn.k_proj"), &of("self_attn.v_proj")], Lies::default());
            m.matrix(&n("o"), file, &[&of("self_attn.o_proj")], Lies::default());
            m.matrix(&n("up"), file, &[&of("mlp.gate_proj"), &of("mlp.up_proj")], Lies { glu: true, ..Lies::default() });
            m.matrix(&n("down"), file, &[&of("mlp.down_proj")], Lies::default());
        }
        m.vector(&format!("{}.norm", self.name), file, &format!("{prefix}norm.weight"), 0);
    }
    pub fn heads(&self) -> Heads {
        Heads { heads: self.heads, kv: self.kv, d: self.d, window: self.window }
    }
    /// What position `pos` turns a head by: (cos, sin) times d / 2, onto `to`.
    pub fn rope(&self, pos: usize, to: &mut Vec<f32>) {
        for f in &self.freq {
            let a = f64::from(pos as f32 * f);
            to.extend([a.cos() as f32, a.sin() as f32]);
        }
    }
    /// The last norm, for a matrix that reads the rows behind the layers.
    pub fn norm(&self) -> Option<(At, f32)> {
        Some((At::from(format!("{}.norm", self.name).as_str()), self.eps))
    }
    /// The rows x behind the last norm, through a matrix. (GPT-2's x gets what the last layer still owes it: once.)
    pub fn project(&self, p: &mut Plan, x: &At, w: &str, y: &At, rows: usize, to: To) {
        if !self.gpt2 {
            return p.linear(x, self.norm(), w, y, rows, to);
        }
        let b = p.buffer(rows * self.h / 2);
        let n = |x: String| Some(At::from(x.as_str()));
        p.ln_rows(x, n(format!("{}.{}.down.b", self.name, self.layers - 1)), [n(format!("{}.norm", self.name)), n(format!("{}.norm.b", self.name))], &b, [rows, self.h], self.eps);
        p.linear(&b, None, w, y, rows, to);
    }
    /// GPT-2's layers. The biases of what a layer adds to a row go onto it with the norm that reads it next; the last one's is [`Net::project`]'s.
    fn run_gpt2(&self, p: &mut Plan, x: &At, r: &Rows, kv: &Pages, table: &At) {
        let (m, h, w) = (r.rows, self.h, self.heads * self.d);
        for l in 0..self.layers {
            let n = |x: &str| format!("{}.{l}.{x}", self.name);
            let at = |x: &str| Some(At::from(n(x).as_str()));
            let (a, qkv, q, o) = (p.buffer(m * h / 2), p.buffer(m * 3 * w), p.buffer(m * w / 2), p.buffer(m * w / 2));
            let pages = kv.layer(l, table);
            p.ln_rows(x, (l > 0).then(|| At::from(format!("{}.{}.down.b", self.name, l.max(1) - 1).as_str())), [at("ln1"), at("ln1.b")], &a, [m, h], self.eps);
            p.linear(&a, None, &n("qkv"), &qkv, m, To::Full(0));
            p.keep_rows(Keep { x: Qkv::Full(qkv, n("qkv.b").as_str().into()), norms: None }, &q, r, self.heads(), &pages);
            p.attend(&q, &o, r, self.heads(), &pages);
            p.linear(&o, None, &n("o"), x, m, To::Onto(0));
            let (b, f, g) = (p.buffer(m * h / 2), p.buffer(m * self.ffn), p.buffer(m * self.ffn / 2));
            p.ln_rows(x, at("o.b"), [at("ln2"), at("ln2.b")], &b, [m, h], self.eps);
            p.linear(&b, None, &n("up"), &f, m, To::Full(0));
            p.op("act_rows", &[("x", (&f).into()), ("b", at("up.b").into()), ("y", (&g).into()), ("rows", m.into()), ("n", self.ffn.into()), ("fn", (Act::GeluTanh as usize).into())]);
            p.linear(&g, None, &n("down"), x, m, To::Onto(0));
        }
    }
    /// Every layer added to the fp32 rows x `[rows][h]`.
    pub fn run(&self, p: &mut Plan, x: &At, r: &Rows, kv: &Pages, table: &At) {
        if self.gpt2 {
            return self.run_gpt2(p, x, r, kv, table);
        }
        let (m, d, nq) = (r.rows, self.d, self.heads * self.d);
        let ld = nq + 2 * self.kv * d;
        for l in 0..self.layers {
            let n = |x: &str| format!("{}.{l}.{x}", self.name);
            let norm = |x: &str| Some((At::from(n(x).as_str()), self.eps));
            let (qkv, q, o) = (p.buffer(m * ld / 2), p.buffer(m * nq / 2), p.buffer(m * nq / 2));
            let pages = kv.layer(l, table);
            p.linear(x, norm("ln1"), &n("qkv"), &qkv, m, To::Half(0));
            let norms = self.qk_norm.then(|| (At::from(n("qn").as_str()), At::from(n("kn").as_str()), self.eps));
            p.keep_rows(Keep { x: Qkv::Half(qkv), norms }, &q, r, self.heads(), &pages);
            p.attend(&q, &o, r, self.heads(), &pages);
            p.linear(&o, None, &n("o"), x, m, To::Onto(0));
            p.mlp(x, norm("ln2"), [&n("up"), &n("down")], x, m);
        }
    }
}

/// The pages the K and V of a network's sequences lie in: which sequence has which, and the memory of them, that grows with them.
pub struct Pages {
    name: String,
    layers: usize,
    /// heads of k and v times their width
    wide: usize,
    slots: usize,
    most: usize,
    /// how many there are, how many the memory that is there has, and how often it was made
    pages: usize,
    there: usize,
    times: usize,
    table: Vec<i32>,
    held: Vec<usize>,
    free: Vec<i32>,
}
impl Pages {
    /// For `slots` sequences of up to `cap` rows, with `pages` of them at first.
    pub fn new(name: &str, net: &Net, slots: usize, cap: usize, pages: usize) -> Pages {
        let most = cap.div_ceil(PAGE).max(1);
        let pages = pages.max(1);
        Pages { name: name.into(), layers: net.layers, wide: net.kv * net.d, slots, most, pages, there: 0, times: 0, table: vec![0; slots * most], held: vec![0; slots], free: (0..pages as i32).rev().collect() }
    }
    /// `[slots][most]`, an input of every plan that has rows of them.
    pub fn table(&self) -> &[i32] {
        &self.table
    }
    /// A sequence has pages for `len` rows.
    pub fn take(&mut self, slot: usize, len: usize) {
        let need = len.div_ceil(PAGE);
        assert!(need <= self.most, "a sequence of {len} rows, room for {}", self.most * PAGE);
        while self.held[slot] < need {
            if self.free.is_empty() {
                let more = self.pages + 16.max(self.pages / 2);
                self.free = (self.pages as i32..more as i32).rev().collect();
                self.pages = more;
            }
            self.table[slot * self.most + self.held[slot]] = self.free.pop().expect("there are more now");
            self.held[slot] += 1;
        }
    }
    pub fn drop(&mut self, slot: usize) {
        for i in (0..self.held[slot]).rev() {
            self.free.push(self.table[slot * self.most + i]);
        }
        self.held[slot] = 0;
    }
    /// A layer's keys and values, for the ops that read pages.
    pub fn paged(&self, l: usize, table: &At) -> Paged {
        self.layer(l, table)
    }
    fn size(&self, pages: usize) -> usize {
        pages * self.wide * PAGE / 2
    }
    fn of(&self, what: char, times: usize) -> String {
        format!("{}.{what}{times}", self.name)
    }
    /// The memory has too few pages for what was taken: [`Pages::ready`] has to come before the next pass.
    pub fn grown(&self) -> bool {
        self.there < self.pages
    }
    /// Makes the memory as large as it has to be, what lies there kept. In a plan of its own, or at the head of one: plans for a loop that were made before are to be made anew.
    pub fn ready(&mut self, p: &mut Plan) {
        if !self.grown() {
            return;
        }
        for what in ['k', 'v'] {
            let to = p.kept(&self.of(what, self.times + 1), self.layers * self.size(self.pages));
            if self.there > 0 {
                let from = self.of(what, self.times);
                for l in 0..self.layers {
                    p.copy(At::from(from.as_str()).at(l * self.size(self.there)), to.at(l * self.size(self.pages)), self.size(self.there));
                }
                p.let_go(&from);
            }
        }
        (self.times, self.there) = (self.times + 1, self.pages);
    }
    /// [`Pages::ready`], and zeros in all that is new. Else what nobody wrote yet becomes zeros when it is first read, which cuts the step it is read in. (The op `zeros`.)
    pub fn ready_blank(&mut self, p: &mut Plan) {
        let was = if self.there > 0 { self.size(self.there) } else { 0 };
        if !self.grown() {
            return;
        }
        self.ready(p);
        for what in ['k', 'v'] {
            let (at, all) = (At::from(self.of(what, self.times).as_str()), self.size(self.there));
            let mut blank = |from: usize, n: usize| p.op("zeros", &[("y", at.at(from).into()), ("n", n.into())]);
            if was == 0 { blank(0, self.layers * all); } else { (0..self.layers).for_each(|l| blank(l * all + was, all - was)); }
        }
    }
    /// What the memory is kept under, for [`Plan::let_go`].
    pub fn names(&self) -> Vec<String> {
        if self.there == 0 { return Vec::new(); }
        ['k', 'v'].iter().map(|what| self.of(*what, self.times)).collect()
    }
    /// Gives the memory up.
    pub fn gone(&mut self, p: &mut Plan) {
        if self.there > 0 {
            for what in ['k', 'v'] { p.let_go(&self.of(what, self.times)); }
        }
        self.there = 0;
    }
    /// Layer l's K and V.
    pub fn layer(&self, l: usize, table: &At) -> Paged {
        let at = |what| At::from(self.of(what, self.times).as_str()).at(l * self.size(self.there));
        Paged { k: at('k'), v: at('v'), table: table.clone(), pages: self.there, slots: self.slots, most: self.most }
    }
}

/// The small inputs of a step: a row of every sequence. In a loop's plan they are set anew each time ([`Step::set`]).
pub struct Step {
    pub rows: Rows,
    pub table: At,
}
impl Step {
    /// at: of each row, its sequence and its position, the rows it sees being all up to it
    pub fn new(p: &mut Plan, net: &Net, pages: &Pages, at: &[(usize, usize)]) -> Step {
        let [slot, pos, len] = Step::three(at);
        let cs = Step::turned(net, at);
        let rows = Rows { rows: at.len(), steps: at.len(), slot: p.input(&slot), pos: p.input(&pos), len: Some(p.input(&len)), cs: p.input(&cs), runs: None };
        Step { rows, table: p.input(pages.table()) }
    }
    fn three(at: &[(usize, usize)]) -> [Vec<i32>; 3] {
        [at.iter().map(|a| a.0 as i32).collect(), at.iter().map(|a| a.1 as i32).collect(), at.iter().map(|a| a.1 as i32 + 1).collect()]
    }
    fn turned(net: &Net, at: &[(usize, usize)]) -> Vec<f32> {
        let mut cs = Vec::with_capacity(at.len() * net.d);
        at.iter().for_each(|a| net.rope(a.1, &mut cs));
        cs
    }
    pub fn set(&self, m: &mut Made, net: &Net, pages: &Pages, at: &[(usize, usize)]) {
        let [slot, pos, len] = Step::three(at);
        m.set(&self.rows.slot, &slot);
        m.set(&self.rows.pos, &pos);
        m.set(self.rows.len.as_ref().expect("a step's"), &len);
        m.set(&self.rows.cs, &Step::turned(net, at));
        m.set(&self.table, pages.table());
    }
}

/// Rows of prompts: runs of (sequence, position of the first, how many), one behind the other.
pub fn runs(p: &mut Plan, net: &Net, pages: &Pages, of: &[(usize, usize, usize)]) -> (Rows, At) {
    let (mut slot, mut pos, mut cs, mut runs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (s, from, n) in of {
        runs.extend([*s as i32, slot.len() as i32, *n as i32, *from as i32]);
        for i in *from..from + n {
            slot.push(*s as i32);
            pos.push(i as i32);
            net.rope(i, &mut cs);
        }
    }
    let r = Rows { rows: slot.len(), steps: 0, slot: p.input(&slot), pos: p.input(&pos), len: None, cs: p.input(&cs), runs: Some((p.input(&runs), of.len())) };
    (r, p.input(pages.table()))
}

/// The loop inside an audio frame: a small transformer that writes the frame's codes one after the other, its cache begun anew every frame, with another table and another head each time
/// (`models/depth_loop.h`). All of it - layers, heads, the draws, the next rows - stands in the step it is written into, for any number of sequences side by side.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Loop {
    pub net: Net,
    /// codes of a frame that are there before the loop, 1 or 0; and those it writes
    pub given: usize,
    pub codes: usize,
    /// tokens of a head that may be drawn, and a head's outputs
    pub v: usize,
    pub wide: usize,
    /// one head for all codes, or each its own; the same of the tables of the next rows
    pub heads: usize,
    pub tables: Vec<usize>,
    /// rows of the big network go through a matrix with a bias (`<name>.proj`, `<name>.proj.b`), else through its last norm alone
    pub proj: bool,
}
/// What a frame of so many sequences has besides: made with its plan, and the same every time.
pub struct Frame {
    passes: Vec<Rows>,
    table: At,
}
impl Loop {
    /// Most sequences side by side.
    pub const MOST: usize = 32;

    fn part(&self, n: &str) -> String {
        format!("{}.{n}", self.net.name)
    }
    /// Its cache: a page a sequence.
    pub fn pages(&self) -> Pages {
        let len = self.codes + self.given;
        let mut p = Pages::new(&self.part("kv"), &self.net, Loop::MOST, len, Loop::MOST * len.div_ceil(PAGE));
        (0..Loop::MOST).for_each(|s| p.take(s, len));
        p
    }
    /// The rows of its passes for n sequences: the first pass's, then a row a sequence at position k.
    pub fn frame(&self, p: &mut Plan, pages: &Pages, n: usize) -> Frame {
        let mut passes = Vec::new();
        for k in 0..self.codes {
            let at: Vec<(usize, usize)> = (if k > 0 { k + self.given } else { 0 }..=k + self.given).flat_map(|r| (0..n).map(move |m| (m, r))).collect();
            passes.push(Step::new(p, &self.net, pages, &at).rows);
        }
        Frame { passes, table: p.input(pages.table()) }
    }
    /// One frame of n sequences: `state [n][big.h]`, the big network's last rows before its last norm; codes `[n][apart]` with the given ones in front; how each is drawn, and `u [n][u_apart]` a number
    /// for every code of a frame.
    #[allow(clippy::too_many_arguments)]
    pub fn write(&self, p: &mut Plan, big: &Net, state: &At, f: &Frame, pages: &Pages, codes: (&At, usize), how: &At, u: (&At, usize), n: usize) {
        let (h, g) = (self.net.h, self.given);
        let x = p.buffer(n * (1 + g) * h);
        let rows_of = |p: &mut Plan, col: usize, to: At| {
            let off = p.input(&[if self.tables.len() > 1 { self.off(col) as i32 } else { 0 }]);
            let c = Codes { tables: At::from(self.part("tables").as_str()), tall: self.tables.iter().sum(), off, codes: codes.0.at(col), books: 1, apart: codes.1 };
            p.sum_rows(Sum { codes: Some(c), add: None }, to, [n, h]);
        };
        if self.proj {
            // (the bias first, the product added to it)
            p.sum_rows(Sum { codes: None, add: Some((At::from(self.part("proj.b").as_str()), 1, None)) }, &x, [n, h]);
            p.linear(state, big.norm(), &self.part("proj"), &x, n, To::Onto(0));
        } else {
            let b = p.buffer(n * h / 2);
            p.norm_rows(state, format!("{}.norm", big.name).as_str(), &b, [n, h], big.eps);
            p.wide_rows(&b, &x, [n, h]);
        }
        if g > 0 {
            rows_of(p, 0, x.at(n * h));
        }
        for (k, pass) in f.passes.iter().enumerate() {
            self.net.run(p, &x, pass, pages, &f.table);
            let logits = p.buffer(n * self.wide);
            let head = if self.heads > 1 { format!("head{k}") } else { "head".into() };
            p.linear(x.at(if k > 0 { 0 } else { g * n * h }), self.net.norm(), &self.part(&head), &logits, n, To::Full(0));
            p.draw_rows(&logits, self.wide, self.v, how, (u.0.at(g + k), u.1), None, (codes.0.at(g + k), codes.1), n);
            if k + 1 < self.codes {
                rows_of(p, g + k, x.clone());
            }
        }
    }
    fn off(&self, col: usize) -> usize {
        self.tables[..col].iter().sum()
    }
}
