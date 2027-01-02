//! What hears: the encoder of DAC, and HuBERT. The engine has the same as `models/codec1d_enc.cpp`.

use korat_plugin::model::{At, Engine, Maker, Ops, Plan, Tensors};
use korat_plugin::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::{After, Layer, eights, shape};

/// The strided convolutions and Snake units of DAC, by transformers' names, up to what its quantiser reads.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DacIn { name: String, first: Layer, last: Layer, blocks: Vec<Block> }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Block { units: Vec<[Layer; 2]>, down: Layer }
impl DacIn {
    pub fn is_one(st: &Tensors, prefix: &str) -> bool { st.has(&format!("{prefix}snake1.alpha")) && st.has(&format!("{prefix}block.0.res_unit1.snake1.alpha")) }
    /// Strides are read off the kernels (2 x stride).
    pub fn load(m: &mut Maker, st: &Tensors, file: &str, prefix: &str, name: &str) -> Result<DacIn> {
        if !DacIn::is_one(st, prefix) { bail!("no DAC encoder at {prefix}"); }
        let mut d = DacIn { name: name.into(), first: Layer::conv(m, st, &format!("{name}.first"), file, &format!("{prefix}conv1"), 1, false)?, ..DacIn::default() };
        while st.has(&format!("{prefix}block.{}.snake1.alpha", d.blocks.len())) {
            let (b, q) = (format!("{prefix}block.{}.", d.blocks.len()), format!("{name}.{}", d.blocks.len()));
            let mut units = Vec::new();
            for u in 0..3 {
                let (at, k) = (|x: &str| format!("{b}res_unit{}.{x}", u + 1), format!("{q}.{u}"));
                m.snake(&format!("{k}.act1"), file, &at("snake1.alpha"));
                m.snake(&format!("{k}.act2"), file, &at("snake2.alpha"));
                units.push([Layer::conv(m, st, &format!("{k}.c7"), file, &at("conv1"), [1, 3, 9][u], false)?, Layer::conv(m, st, &format!("{k}.c1"), file, &at("conv2"), 1, false)?]);
            }
            m.snake(&format!("{q}.act"), file, &format!("{b}snake1.alpha"));
            let s = shape(st, &format!("{b}conv1"))?[2] / 2;
            d.blocks.push(Block { units, down: Layer::strided(m, st, &format!("{q}.down"), file, &format!("{b}conv1"), s, [s.div_ceil(2); 2], 1)? });
        }
        m.snake(&format!("{name}.act"), file, &format!("{prefix}snake1.alpha"));
        d.last = Layer::conv(m, st, &format!("{name}.last"), file, &format!("{prefix}conv2"), 1, false)?;
        Ok(d)
    }
    pub fn channels(&self) -> usize { self.last.cout }
    pub fn len(&self, t: usize) -> usize { self.blocks.iter().fold(t, |t, b| b.down.len(t)) }
    /// y `[channels][len(t)]` of the t samples x.
    pub fn run(&self, p: &mut Plan, x: &At, y: &At, t: usize) {
        // (its first convolution reads whole eights of channels: zeros in those the sound has not)
        let (mut t, wide) = (t, p.buffer(self.first.cin * t));
        p.copy(x, &wide, t);
        let act = |i: usize, u: usize| if i < self.blocks.len() { format!("{}.{i}.{u}.act1", self.name) } else { format!("{}.act", self.name) };
        let (mut v, mut sv) = (p.buffer(self.first.cout * t), p.buffer(self.first.cout * t));
        self.first.then(p, &wide, None, After::Snake(&act(0, 0)), Some(&v), &sv, t);
        for (i, b) in self.blocks.iter().enumerate() {
            let c = b.down.cin;
            for (u, [c7, c1]) in b.units.iter().enumerate() {
                let last = u + 1 == b.units.len();
                let (y, sy) = (p.buffer(c * t), p.buffer(c * t));
                let (inner, next) = (format!("{}.{i}.{u}.act2", self.name), if last { format!("{}.{i}.act", self.name) } else { act(i, u + 1) });
                p.fuse(|g| {
                    let (a, h, o) = (g.value(), g.value(), g.value());
                    c7.op(g, &sv, &a, t);
                    g.snake(&a, inner.as_str(), &h, [c, t]);
                    c1.op(g, &h, &o, t);
                    let sum = if last { g.value() } else { y.clone() };
                    g.add(&v, &o, &sum, c * t);
                    g.snake(&sum, next.as_str(), &sy, [c, t]);
                });
                (v, sv) = (y, sy);
            }
            let n = b.down.len(t);
            let (y, sy) = (p.buffer(b.down.cout * n), p.buffer(b.down.cout * n));
            b.down.then(p, &sv, None, After::Snake(&act(i + 1, 0)), Some(&y), &sy, t);
            (v, sv, t) = (y, sy, n);
        }
        self.last.run(p, &sv, y, t);
    }
}

/// HuBERT / wav2vec 2.0 of the kind with one group norm in front and its norms behind the layers: samples at 16 kHz -> 50 rows a second.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Hubert { name: String, pub d: usize, convs: Vec<Layer>, places: Vec<Layer>, proj: Layer, layers: Vec<[Layer; 4]> }
impl Hubert {
    pub fn load(m: &mut Maker, engine: &Engine, st: &Tensors, file: &str, prefix: &str, name: &str) -> Result<Hubert> {
        const STRIDES: [usize; 7] = [5, 2, 2, 2, 2, 2, 2];
        let (front, e) = (format!("{prefix}feature_extractor.conv_layers."), format!("{prefix}encoder."));
        let n = |x: &str| format!("{name}.{x}");
        let mut h = Hubert { name: name.into(), ..Hubert::default() };
        for (i, s) in STRIDES.iter().enumerate() { h.convs.push(Layer::strided(m, st, &n(&format!("conv{i}")), file, &format!("{front}{i}.conv"), *s, [0, 0], 1)?); }
        if !st.has(&format!("{front}0.layer_norm.weight")) || st.has(&format!("{front}1.layer_norm.weight")) { bail!("not a HuBERT with one norm in front"); }
        let norm = |m: &mut Maker, x: &str, of: &str| for (e, w) in [("", "weight"), (".b", "bias")] { m.planes(&n(&format!("{x}{e}")), file, &format!("{of}.{w}")); };
        norm(m, "front", &format!("{front}0.layer_norm"));
        norm(m, "ahead", &format!("{prefix}feature_projection.layer_norm"));
        norm(m, "norm", &format!("{e}layer_norm"));
        h.proj = Layer::linear(m, st, &n("proj"), file, &[&format!("{prefix}feature_projection.projection")])?;
        h.d = h.proj.cout;
        h.positions(m, engine, st, &format!("{e}pos_conv_embed.conv."))?;
        while st.has(&format!("{e}layers.{}.attention.q_proj.weight", h.layers.len())) {
            let i = h.layers.len();
            let (at, k) = (|x: &str| format!("{e}layers.{i}.{x}"), |x: &str| format!("{i}.{x}"));
            norm(m, &k("n1"), &at("layer_norm"));
            norm(m, &k("n2"), &at("final_layer_norm"));
            h.layers.push([
                Layer::linear(m, st, &n(&k("qkv")), file, &[&at("attention.q_proj"), &at("attention.k_proj"), &at("attention.v_proj")])?, Layer::linear(m, st, &n(&k("o")), file, &[&at("attention.out_proj")])?,
                Layer::linear(m, st, &n(&k("f1")), file, &[&at("feed_forward.intermediate_dense")])?, Layer::linear(m, st, &n(&k("f2")), file, &[&at("feed_forward.output_dense")])?,
            ]);
        }
        if h.layers.is_empty() || h.d % 64 != 0 { bail!("no HuBERT at {prefix}"); }
        Ok(h)
    }
    /// The positions: a convolution of an even number of taps in groups, normed over its taps (weight_norm with dim 2), so its weights are worked out here; a convolution a group.
    fn positions(&mut self, m: &mut Maker, engine: &Engine, st: &Tensors, c: &str) -> Result {
        let names = [("parametrizations.weight.original1", "parametrizations.weight.original0"), ("weight_v", "weight_g"), ("weight", "")];
        let Some((v, g)) = names.iter().find(|n| st.has(&format!("{c}{}", n.0))) else { bail!("no positions at {c}") };
        let s = st.shape(&format!("{c}{v}"))?;
        let (d, each, taps) = (s[0], s[1], s[2]);
        if d != self.d || each % 8 != 0 { bail!("position groups of {each} channels"); }
        let mut names = vec![format!("{c}{v}"), format!("{c}bias")];
        if !g.is_empty() { names.push(format!("{c}{g}")); }
        let mut got = engine.values(st, &names.iter().map(String::as_str).collect::<Vec<_>>())?;
        if let Some(g) = got.get(2).cloned() {
            let mut sum = vec![0f64; taps];
            for (i, v) in got[0].iter().enumerate() { sum[i % taps] += f64::from(*v) * f64::from(*v); }
            for (i, v) in got[0].iter_mut().enumerate() { *v = (f64::from(*v) * (f64::from(g[i % taps]) / sum[i % taps].sqrt())) as f32; }
        }
        for (k, (w, b)) in got[0].chunks_exact(each * each * taps).zip(got[1].chunks_exact(each)).enumerate() {
            let name = format!("{}.place{k}", self.name);
            m.conv1d(&name, w, [each, each, taps], 1);
            m.padded(&format!("{name}.b"), b);
            // (an even kernel's last output is dropped: as long as x)
            self.places.push(Layer { name, bias: true, cin: eights(each), cout: each, taps, dilation: 1, stride: 1, before: taps / 2, after: taps - 1 - taps / 2, ..Layer::default() });
        }
        Ok(())
    }
    pub fn len(&self, n: usize) -> usize { self.convs.iter().fold(n, |n, c| if n < c.taps { 0 } else { c.len(n) }) }
    /// The mean of its hidden states (the first layer's input and every layer's output) as planes `[d][len(n)]`, of the n samples x.
    pub fn mean(&self, p: &mut Plan, x: &At, y: &At, n: usize) {
        let at = |x: &str| At::from(format!("{}.{x}", self.name).as_str());
        let norm = |p: &mut Plan, x: &At, w: &str, y: &At, c: [usize; 2]| p.layer_norm1d(x, at(w), at(&format!("{w}.b")), y, c, 1e-5);
        let mut n = n;
        let mut v = p.buffer(self.convs[0].cin * n);
        p.copy(x, &v, n);
        for (i, c) in self.convs.iter().enumerate() {
            let to = p.buffer(c.cout * c.len(n));
            if i == 0 {
                c.run(p, &v, &to, n);
                p.channel_norm1d(&to, [at("front"), at("front.b")], &to, [c.cout, c.len(n)], 1e-5, true);
            } else {
                c.then(p, &v, None, After::Gelu, None, &to, n);
            }
            (v, n) = (to, c.len(n));
        }
        let (d, t, all) = (self.d, n, self.d * n);
        let (a, mut h, b) = (p.buffer(self.proj.cin * t), p.buffer(all), p.buffer(all));
        norm(p, &v, "ahead", &a, [self.proj.cin, t]);
        self.proj.run(p, &a, &h, t);
        for (g, c) in self.places.iter().enumerate() { c.then(p, &h.at(g * c.cout * t), None, After::Gelu, None, &b.at(g * c.cout * t), t); }
        p.add(&b, &h, &h, all);
        let first = p.buffer(all);
        norm(p, &h, "norm", &first, [d, t]);
        h = first;
        let part = 1.0 / (self.layers.len() + 1) as f32;
        let sum = |p: &mut Plan, h: &At| p.op("add_scaled", &[("x", h.into()), ("y", y.into()), ("n", all.into()), ("s", part.into())]);
        sum(p, &h);
        for (i, [qkv, o, f1, f2]) in self.layers.iter().enumerate() {
            let (q, v, a, b, f, c, e) = (p.buffer(3 * all), p.buffer(all), p.buffer(all), p.buffer(all), p.buffer(f1.cout * t), p.buffer(all), p.buffer(all));
            qkv.run(p, &h, &q, t);
            p.attention1d([q.clone(), q.at(all), q.at(2 * all)], &v, t, d / 64, 64, 0.125);
            o.then(p, &v, Some((&h, None)), After::None, None, &a, t);
            norm(p, &a, &format!("{i}.n1"), &b, [d, t]);
            f1.then(p, &b, None, After::Gelu, None, &f, t);
            f2.then(p, &f, Some((&b, None)), After::None, None, &c, t);
            norm(p, &c, &format!("{i}.n2"), &e, [d, t]);
            h = e;
            sum(p, &h);
        }
    }
}
