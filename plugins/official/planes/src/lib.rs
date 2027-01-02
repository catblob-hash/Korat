//! What the sound sides of speech and music models are made of, on planes `[channels][times]` in fp32: convolutions with their paddings, a causal transformer, ConvNeXt blocks, the decoder of DAC with
//! its Snakes. Each is a description that lies with the model (serde) and writes its ops into a plan. The engine has the same as `models/codec1d.cpp`.

use korat_plugin::model::{At, Conv, Convolved, Field, Maker, Ops, Plan, Tensors};
use korat_plugin::{Result, bail};
use serde::{Deserialize, Serialize};

pub mod hear;
pub mod pieces;
pub mod latent;
pub mod noise;
pub mod random;
pub mod signal;

pub fn eights(c: usize) -> usize { c.next_multiple_of(8) }

/// The name a weight's norm has in a file, and the weight's shape `[out][in][taps]` (a transposed one's: `[in][out][taps]`).
pub fn shape(st: &Tensors, name: &str) -> Result<[usize; 3]> {
    let s = [".weight", ".weight_v", ".parametrizations.weight.original1"].iter().find_map(|e| st.shape(&format!("{name}{e}")).ok());
    match s {
        Some([a, b, c]) => Ok([*a, *b, *c]),
        Some([a, b]) if st.gguf => Ok([1, *a, *b]),
        Some([a, b]) => Ok([*a, *b, 1]),
        _ => bail!("no convolution {name}"),
    }
}
/// ... of a matrix, or a convolution of one tap: `[out][in][1]`.
pub fn matrix(st: &Tensors, name: &str) -> Result<[usize; 3]> {
    match [".weight", ".weight_v", ".parametrizations.weight.original1"].iter().find_map(|e| st.shape(&format!("{name}{e}")).ok()) {
        Some([a, b] | [a, b, 1]) => Ok([*a, *b, 1]),
        Some([b]) => Ok([1, *b, 1]),
        _ => bail!("no matrix {name}"),
    }
}
pub fn has(st: &Tensors, name: &str) -> bool { shape(st, name).is_ok() }
fn biased(st: &Tensors, name: &str) -> bool { st.has(&format!("{name}.bias")) }

/// What stands behind a convolution in the same kernel.
#[derive(Clone, Copy)]
pub enum After<'a> {
    None,
    Elu,
    Gelu,
    Tanh,
    /// max(0, .), or with a slope below it
    Leaky(f32),
    Snake(&'a str),
}

/// A convolution, or a transposed one, and how x is drawn out for it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Layer {
    pub name: String,
    pub bias: bool,
    /// channels of x, whole eights; of y
    pub cin: usize,
    pub cout: usize,
    pub taps: usize,
    pub dilation: usize,
    pub stride: usize,
    /// zeros in front of x and behind it
    pub before: usize,
    pub after: usize,
    /// transposed: torch's padding, and values cut off y in all
    pub up: usize,
    pub padding: usize,
    pub lost: usize,
}
impl Layer {
    fn new(m: &mut Maker, st: &Tensors, name: &str, file: &str, of: &[&str], c: Convolved) -> Result<Layer> {
        let shape = if c.linear { matrix } else { shape };
        let s = shape(st, of[0])?;
        let mut out = 0;
        for o in of { out += shape(st, o)?[c.transposed as usize]; }
        m.conv_of(name, file, of, c);
        Ok(Layer { name: name.into(), bias: biased(st, of[0]), cin: eights(s[!c.transposed as usize]), cout: if c.transposed { s[1] } else { out }, taps: s[2], dilation: 1, stride: c.stride.max(1), ..Layer::default() })
    }
    /// y as long as x: zeros on both sides, or all of them in front.
    pub fn conv(m: &mut Maker, st: &Tensors, name: &str, file: &str, of: &str, dilation: usize, causal: bool) -> Result<Layer> {
        let mut l = Layer::new(m, st, name, file, &[of], Convolved::default())?;
        let all = dilation * (l.taps - 1);
        if !causal && all % 2 == 1 { bail!("{of}: as many zeros on both sides of an even kernel"); }
        (l.dilation, l.before) = (dilation, if causal { all } else { all / 2 });
        l.after = all - l.before;
        Ok(l)
    }
    /// torch's Conv1d(stride) with so many zeros in front and behind.
    pub fn strided(m: &mut Maker, st: &Tensors, name: &str, file: &str, of: &str, stride: usize, [before, after]: [usize; 2], dilation: usize) -> Result<Layer> {
        let l = Layer::new(m, st, name, file, &[of], Convolved { stride, ..Convolved::default() })?;
        Ok(Layer { before, after, dilation, ..l })
    }
    /// torch's ConvTranspose1d. causal: no padding, the last taps - stride values cut off.
    pub fn transposed(m: &mut Maker, st: &Tensors, name: &str, file: &str, of: &str, stride: usize, padding: usize, out_padding: usize, causal: bool) -> Result<Layer> {
        let l = Layer::new(m, st, name, file, &[of], Convolved { transposed: true, stride, ..Convolved::default() })?;
        let (padding, lost) = if causal { (0, l.taps - stride) } else { (padding, 2 * padding - out_padding) };
        Ok(Layer { stride: 1, up: stride, padding, lost, ..l })
    }
    /// Linears of the same inputs as one, over planes.
    pub fn linear(m: &mut Maker, st: &Tensors, name: &str, file: &str, of: &[&str]) -> Result<Layer> { Layer::new(m, st, name, file, of, Convolved { linear: true, ..Convolved::default() }) }

    /// Times of y for t of x.
    pub fn len(&self, t: usize) -> usize {
        if self.up > 0 { return (t - 1) * self.up + self.taps - self.lost; }
        (t + self.before + self.after - self.dilation * (self.taps - 1) - 1) / self.stride + 1
    }
    fn b(&self) -> Option<At> { self.bias.then(|| At::from(format!("{}.b", self.name).as_str())) }
    fn op(&self, p: &mut impl Ops, x: &At, y: &At, t: usize) {
        if self.up > 0 {
            // (values cut off besides twice the padding: the plan says how many more there are)
            p.op("conv_transpose1d", &[("x", x.into()), ("w", self.name.as_str().into()), ("b", self.b().into()), ("y", y.into()), ("l", t.into()), ("padding", self.padding.into()), ("cut", Field::Int(self.lost as i64 - 2 * self.padding as i64))]);
        } else if self.stride > 1 || self.before != self.after || self.dilation > 1 || self.taps > 1 {
            p.conv1d(x, &self.name, self.b(), y, Conv { l: t, dilation: self.dilation, before: self.before, after: self.after, rows: false });
        } else {
            p.conv1d(x, &self.name, self.b(), y, Conv::of(t));
        }
    }
    /// y = the layer of x `[cin][t]`.
    pub fn run(&self, p: &mut Plan, x: &At, y: &At, t: usize) { self.op(p, x, y, t); }
    /// ... and what stands behind it; `plain`: where the values in front of that go, if somebody wants them; `on`: planes it is added to, times gamma where one is given.
    pub fn then(&self, p: &mut Plan, x: &At, on: Option<(&At, Option<&str>)>, after: After, plain: Option<&At>, y: &At, t: usize) {
        let n = self.len(t);
        p.fuse(|g| {
            let last = matches!(after, After::None);
            let mut v = if on.is_none() { if last { y.clone() } else { plain.cloned().unwrap_or_else(|| g.value()) } } else { g.value() };
            self.op(g, x, &v, t);
            if let Some((r, gamma)) = on {
                let to = if last { y.clone() } else { plain.cloned().unwrap_or_else(|| g.value()) };
                match gamma { Some(s) => g.scale_add1d(&v, s, r, &to, [self.cout, n]), None => g.add(r, &v, &to, self.cout * n) }
                v = to;
            }
            let all = self.cout * n;
            match after {
                After::None => {}
                After::Elu => g.elu(&v, y, all),
                After::Gelu => g.gelu(&v, y, all),
                After::Tanh => g.tanh(&v, y, all),
                After::Leaky(s) => g.leaky_relu(&v, y, all, s),
                After::Snake(ab) => g.snake(&v, ab, y, [self.cout, n]),
            }
        });
    }
}

/// Transformer layers over planes `[d][t]`: every time sees itself and the `window` - 1 before it. Rotate-half RoPE, layer scales on both branches; RMS norms with a SwiGLU, or LayerNorms with a GELU.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Seq {
    pub name: String,
    pub d: usize,
    pub heads: usize,
    pub wide: usize,
    pub window: usize,
    pub eps: f32,
    pub theta: f32,
    pub rms: bool,
    #[doc(hidden)]
    pub layers: Vec<[Layer; 4]>,
}
impl Seq {
    /// Names: `<prefix>layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn_layer_scale.scale, post_attention_layernorm, mlp.{gate_proj, up_proj, down_proj | fc1, fc2}, mlp_layer_scale.scale}`.
    pub fn load(m: &mut Maker, st: &Tensors, file: &str, prefix: &str, name: &str, of: Seq) -> Result<Seq> {
        let mut s = Seq { name: name.into(), ..of };
        while st.has(&format!("{prefix}layers.{}.self_attn.q_proj.weight", s.layers.len())) {
            let i = s.layers.len();
            let (q, n) = (format!("{prefix}layers.{i}."), |x: &str| format!("{name}.{i}.{x}"));
            let at = |x: &str| format!("{q}{x}");
            let qkv = Layer::linear(m, st, &n("qkv"), file, &[&at("self_attn.q_proj"), &at("self_attn.k_proj"), &at("self_attn.v_proj")])?;
            let o = Layer::linear(m, st, &n("o"), file, &[&at("self_attn.o_proj")])?;
            let (f1, f2) = if s.rms { (vec![at("mlp.gate_proj"), at("mlp.up_proj")], at("mlp.down_proj")) } else { (vec![at("mlp.fc1")], at("mlp.fc2")) };
            let f1 = Layer::linear(m, st, &n("f1"), file, &f1.iter().map(String::as_str).collect::<Vec<_>>())?;
            let f2 = Layer::linear(m, st, &n("f2"), file, &[&f2])?;
            for (x, of) in [("n1", "input_layernorm"), ("n2", "post_attention_layernorm")] {
                m.planes(&n(x), file, &at(&format!("{of}.weight")));
                if !s.rms { m.planes(&n(&format!("{x}.b")), file, &at(&format!("{of}.bias"))); }
            }
            m.planes(&n("s1"), file, &at("self_attn_layer_scale.scale"));
            m.planes(&n("s2"), file, &at("mlp_layer_scale.scale"));
            if qkv.cin != s.d || qkv.cout != 3 * s.heads * s.wide { bail!("{q}: attention of {} x {} expected", s.heads, s.wide); }
            s.layers.push([qkv, o, f1, f2]);
        }
        if s.layers.is_empty() { bail!("no transformer at {prefix}"); }
        Ok(s)
    }
    /// The turns of times pos0 .. pos0 + t: planes `[wide / 2][t]` of cosines, then of sines.
    pub fn turns(&self, t: usize, pos0: usize) -> Vec<f32> {
        let h = self.wide / 2;
        let mut cs = vec![0f32; self.wide * t];
        for i in 0..h {
            // (fp32 throughout, as there)
            let f = 1.0f32 / (f64::from(self.theta).powf(f64::from((2 * i) as f32 / self.wide as f32)) as f32);
            for k in 0..t {
                let a = f64::from(f * (pos0 + k) as f32);
                cs[i * t + k] = a.cos() as f32;
                cs[(h + i) * t + k] = a.sin() as f32;
            }
        }
        cs
    }
    /// x `[d][t]` through every layer, in place.
    pub fn run(&self, p: &mut Plan, x: &At, t: usize, pos0: usize) {
        let (d, w) = (self.d, self.heads * self.wide);
        let turns = p.input(&self.turns(t, pos0));
        for (i, [qkv, o, f1, f2]) in self.layers.iter().enumerate() {
            let n = |x: &str| format!("{}.{i}.{x}", self.name);
            let norm = |p: &mut Plan, x: &At, w: &str, y: &At| if self.rms { p.rms_norm1d(x, n(w).as_str(), y, [d, t], self.eps) } else { p.layer_norm1d(x, n(w).as_str(), n(&format!("{w}.b")).as_str(), y, [d, t], self.eps) };
            let (a, q, v, y) = (p.buffer(d * t), p.buffer(3 * w * t), p.buffer(w * t), p.buffer(d * t));
            norm(p, x, "n1", &a);
            qkv.run(p, &a, &q, t);
            p.rope1d(&q, &turns, 2 * self.heads, self.wide, t);
            p.attention1d_near([q.clone(), q.at(w * t), q.at(2 * w * t)], &v, t, self.heads, self.wide, 1.0 / (self.wide as f32).sqrt(), self.window - 1, 0);
            o.then(p, &v, Some((x, Some(&n("s1")))), After::None, None, &y, t);
            let b = p.buffer(d * t);
            norm(p, &y, "n2", &b);
            let f = f1.cout;
            let mut h = p.buffer(f * t);
            if self.rms {
                f1.run(p, &b, &h, t);
                let g = p.buffer(f / 2 * t);
                p.swiglu1d(&h, &g, [f / 2, t]);
                h = g;
            } else {
                f1.then(p, &b, None, After::Gelu, None, &h, t);
            }
            f2.then(p, &h, Some((&y, Some(&n("s2")))), After::None, None, x, t);
        }
    }
}

/// `x + gamma (W2 gelu(W1 norm(dwconv(x))))`
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Next {
    pub name: String,
    pub c: usize,
    pub taps: usize,
    pub causal: bool,
    pub eps: f32,
    l1: Layer,
    l2: Layer,
}
impl Next {
    /// parts: the names behind the prefix of the depthwise convolution, the norm, both linears, the scale.
    pub fn load(m: &mut Maker, st: &Tensors, file: &str, prefix: &str, name: &str, [dw, norm, l1, l2, gamma]: [&str; 5], causal: bool, eps: f32) -> Result<Next> {
        let (at, n) = (|x: &str| format!("{prefix}{x}"), |x: &str| format!("{name}.{x}"));
        let s = shape(st, &at(dw))?;
        m.depthwise(&n("dw"), file, &at(dw));
        m.planes(&n("n"), file, &at(&format!("{norm}.weight")));
        m.planes(&n("n.b"), file, &at(&format!("{norm}.bias")));
        m.planes(&n("g"), file, &at(gamma));
        Ok(Next { name: name.into(), c: s[0], taps: s[2], causal, eps, l1: Layer::linear(m, st, &n("l1"), file, &[&at(l1)])?, l2: Layer::linear(m, st, &n("l2"), file, &[&at(l2)])? })
    }
    pub fn run(&self, p: &mut Plan, x: &At, y: &At, t: usize) {
        let (n, c) = (|x: &str| At::from(format!("{}.{x}", self.name).as_str()), self.c);
        let all = self.taps - 1;
        p.fuse(|g| {
            let (a, b, h, i, o) = (g.value(), g.value(), g.value(), g.value(), g.value());
            g.depthwise1d(x, n("dw"), Some(n("dw.b")), &a, [c, t], self.taps, 1, if self.causal { all } else { all / 2 });
            g.layer_norm1d(&a, n("n"), n("n.b"), &b, [c, t], self.eps);
            self.l1.op(g, &b, &h, t);
            g.gelu(&h, &i, self.l1.cout * t);
            self.l2.op(g, &i, &o, t);
            g.scale_add1d(&o, n("g"), x, y, [c, t]);
        });
    }
}

/// The transposed convolutions and Snake units of DAC.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Dac {
    pub name: String,
    first: Layer,
    last: Layer,
    blocks: Vec<DacBlock>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DacBlock { up: Layer, units: Vec<[Layer; 2]> }
/// A checkpoint's names: transformers' or the original DAC's.
struct Names { first: String, act: String, last: String, block: fn(usize) -> String, block_act: &'static str, up: &'static str, unit: fn(usize) -> String, parts: [&'static str; 4] }
impl Dac {
    fn names(st: &Tensors, p: &str) -> Option<Names> {
        let count = |of: &dyn Fn(usize) -> String| (1..).take_while(|k| st.has(&of(*k))).count() + 1;
        if has(st, &format!("{p}conv1")) && st.has(&format!("{p}snake1.alpha")) {
            return Some(Names { first: format!("{p}conv1"), act: format!("{p}snake1.alpha"), last: format!("{p}conv2"), block: |i| format!("block.{i}."), block_act: "snake1.alpha", up: "conv_t1", unit: |u| format!("res_unit{}.", u + 1), parts: ["snake1.alpha", "conv1", "snake2.alpha", "conv2"] });
        }
        if has(st, &format!("{p}model.0.conv")) && st.has(&format!("{p}model.1.block.0.alpha")) {
            let k = count(&|k| format!("{p}model.{k}.block.0.alpha"));
            return Some(Names { first: format!("{p}model.0.conv"), act: format!("{p}model.{k}.alpha"), last: format!("{p}model.{}.conv", k + 1), block: |i| format!("model.{}.", i + 1), block_act: "block.0.alpha", up: "block.1.conv", unit: |u| format!("block.{}.block.", u + 2), parts: ["0.alpha", "1.conv", "2.alpha", "3.conv"] });
        }
        if has(st, &format!("{p}model.0")) && st.has(&format!("{p}model.1.block.0.alpha")) {
            let k = count(&|k| format!("{p}model.{k}.block.0.alpha"));
            return Some(Names { first: format!("{p}model.0"), act: format!("{p}model.{k}.alpha"), last: format!("{p}model.{}", k + 1), block: |i| format!("model.{}.", i + 1), block_act: "block.0.alpha", up: "block.1", unit: |u| format!("block.{}.block.", u + 2), parts: ["0.alpha", "1", "2.alpha", "3"] });
        }
        if has(st, &format!("{p}0.conv")) && st.has(&format!("{p}1.block.0.alpha")) {
            let k = count(&|k| format!("{p}{k}.block.0.alpha"));
            return Some(Names { first: format!("{p}0.conv"), act: format!("{p}{k}.alpha"), last: format!("{p}{}.conv", k + 1), block: |i| format!("{}.", i + 1), block_act: "block.0.alpha", up: "block.1.conv", unit: |u| format!("block.{}.", u + 2), parts: ["act1.alpha", "conv1.conv", "act2.alpha", "conv2.conv"] });
        }
        None
    }
    /// Strides are read off the kernels (2 x stride) unless they are given. out_padding: a block of odd stride makes as many values of one.
    pub fn load(m: &mut Maker, st: &Tensors, file: &str, prefix: &str, name: &str, causal: bool, out_padding: bool, strides: &[usize]) -> Result<Dac> {
        let Some(n) = Dac::names(st, prefix) else { bail!("no DAC decoder at {prefix}") };
        let mut d = Dac { name: name.into(), first: Layer::conv(m, st, &format!("{name}.first"), file, &n.first, 1, causal)?, ..Dac::default() };
        while st.has(&format!("{prefix}{}{}", (n.block)(d.blocks.len()), n.block_act)) {
            let i = d.blocks.len();
            let (b, q) = (format!("{prefix}{}", (n.block)(i)), format!("{name}.{i}"));
            let s = match strides.get(i) { Some(s) => *s, None => shape(st, &format!("{b}{}", n.up))?[2] / 2 };
            m.snake(&format!("{q}.act"), file, &format!("{b}{}", n.block_act));
            let up = Layer::transposed(m, st, &format!("{q}.up"), file, &format!("{b}{}", n.up), s, s.div_ceil(2), if out_padding { s % 2 } else { 0 }, causal)?;
            let mut units = Vec::new();
            for u in 0..3 {
                let (at, k) = (|x: &str| format!("{b}{}{x}", (n.unit)(u)), format!("{q}.{u}"));
                m.snake(&format!("{k}.act1"), file, &at(n.parts[0]));
                m.snake(&format!("{k}.act2"), file, &at(n.parts[2]));
                units.push([Layer::conv(m, st, &format!("{k}.c7"), file, &at(n.parts[1]), [1, 3, 9][u], causal)?, Layer::conv(m, st, &format!("{k}.c1"), file, &at(n.parts[3]), 1, false)?]);
            }
            d.blocks.push(DacBlock { up, units });
        }
        if d.blocks.is_empty() { bail!("a DAC decoder without blocks"); }
        m.snake(&format!("{name}.act"), file, &n.act);
        d.last = Layer::conv(m, st, &format!("{name}.last"), file, &n.last, 1, causal)?;
        Ok(d)
    }
    pub fn channels(&self) -> usize { self.first.cin }
    pub fn len(&self, t: usize) -> usize { self.blocks.iter().fold(t, |t, b| b.up.len(t)) }
    pub fn hop(&self) -> usize { self.blocks.iter().map(|b| b.up.up).product() }
    /// Samples y `[out][len(t)]` of x `[channels][t]`; tanh: the last activation of the original DAC.
    pub fn run(&self, p: &mut Plan, x: &At, y: &At, t: usize, tanh: bool) {
        let act = |i: usize| if i < self.blocks.len() { format!("{}.{i}.act", self.name) } else { format!("{}.act", self.name) };
        // the Snake in front of every convolution goes out with the one before it
        let mut t = t;
        let mut s = p.buffer(self.first.cout * t);
        self.first.then(p, x, None, After::Snake(&act(0)), None, &s, t);
        for (i, b) in self.blocks.iter().enumerate() {
            let (c, n) = (b.up.cout, b.up.len(t));
            let q = |u: usize, x: &str| format!("{}.{i}.{u}.{x}", self.name);
            let (mut v, mut sv) = (p.buffer(c * n), p.buffer(c * n));
            b.up.then(p, &s, None, After::Snake(&q(0, "act1")), Some(&v), &sv, t);
            for (u, [c7, c1]) in b.units.iter().enumerate() {
                let last = u + 1 == b.units.len();
                let (y, sy) = (p.buffer(c * n), p.buffer(c * n));
                let next = if last { act(i + 1) } else { q(u + 1, "act1") };
                p.fuse(|g| {
                    let (a, h, o) = (g.value(), g.value(), g.value());
                    c7.op(g, &sv, &a, n);
                    g.snake(&a, q(u, "act2").as_str(), &h, [c, n]);
                    c1.op(g, &h, &o, n);
                    let sum = if last { g.value() } else { y.clone() };
                    g.add(&v, &o, &sum, c * n);
                    g.snake(&sum, next.as_str(), &sy, [c, n]);
                });
                (v, sv) = (y, sy);
            }
            (s, t) = (sv, n);
        }
        self.last.then(p, &s, None, if tanh { After::Tanh } else { After::None }, None, y, t);
    }
}
