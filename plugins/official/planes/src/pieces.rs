//! Long sounds in pieces: values [a, b) of a plane, made alone, are the whole's to the last bit. From the end of a decoder to its beginning every layer says what it reads for what is wanted of it
//! ([`Layer::reads`]), and makes just that ([`Layer::piece`]). The engine has the same (`models/codec1d.h`: `reads`, `piece`).

use korat_plugin::model::{At, Field, Ops, Plan};

use crate::{After, Layer};

/// Values [a, b) of a plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span { pub a: usize, pub b: usize }
impl Span {
    pub fn n(&self) -> usize { self.b - self.a }
    /// ... and so many before it, as far as there are.
    pub fn since(self, before: usize) -> Span { Span { a: self.a.saturating_sub(before), b: self.b } }
}

/// What stands around a piece of a layer.
#[derive(Clone, Copy)]
pub struct Around<'a> {
    /// planes it is added to
    pub on: Option<&'a At>,
    pub after: After<'a>,
    /// where the values in front of `after` go, if somebody wants them
    pub plain: Option<&'a At>,
    /// y as rows, a time after the other (nothing else around it)
    pub rows: bool,
}
impl Default for Around<'_> {
    fn default() -> Self { Around { on: None, after: After::None, plain: None, rows: false } }
}

impl Layer {
    /// What the values `out` read of its input, which has `len`.
    pub fn reads(&self, out: Span, len: usize) -> Span {
        if self.up > 0 {
            let taps = self.taps.div_ceil(self.up);
            return Span { a: ((out.a + self.padding) / self.up).saturating_sub(taps - 1), b: ((out.b - 1 + self.padding) / self.up + 1).min(len) };
        }
        Span { a: (out.a * self.stride).saturating_sub(self.before), b: ((out.b - 1) * self.stride + self.dilation * (self.taps - 1) + 1).saturating_sub(self.before).min(len) }
    }
    /// Its values `out` into y `[cout][out.n()]`, from x, the values `from` of its input.
    pub fn piece(&self, p: &mut Plan, x: &At, from: Span, y: &At, out: Span, around: Around) {
        let (l, n) = (from.n() as i64, out.n() as i64);
        let own = |g: &mut dyn FnMut(&str, &[(&str, Field)]), v: &At| {
            let b = self.bias.then(|| At::from(format!("{}.b", self.name).as_str()));
            if self.up > 0 {
                let (up, k) = (self.up as i64, self.taps as i64);
                let pad = out.a as i64 + self.padding as i64 - from.a as i64 * up;
                g("conv_transpose1d", &[("x", x.into()), ("w", self.name.as_str().into()), ("b", b.into()), ("y", v.into()), ("l", Field::Int(l)), ("padding", Field::Int(pad)), ("cut", Field::Int((l - 1) * up + k - 2 * pad - n))]);
            } else {
                // (below 0: x has more in front than is read)
                let before = from.a as i64 - (out.a * self.stride) as i64 + self.before as i64;
                let after = (n - 1) * self.stride as i64 + (self.dilation * (self.taps - 1)) as i64 + 1 - l - before;
                let rows = if around.rows { Field::Int(1) } else { Field::None };
                g("conv1d", &[("x", x.into()), ("w", self.name.as_str().into()), ("b", b.into()), ("y", v.into()), ("l", Field::Int(l)), ("dilation", self.dilation.into()), ("before", Field::Int(before)), ("after", Field::Int(after.max(0))), ("rows", rows)]);
            }
        };
        p.fuse(|g| {
            let last = matches!(around.after, After::None);
            let mut v = if around.on.is_some() { g.value() } else if last { y.clone() } else { around.plain.cloned().unwrap_or_else(|| g.value()) };
            own(&mut |name, f| g.op(name, f), &v);
            let all = self.cout * out.n();
            if let Some(r) = around.on {
                let to = if last { y.clone() } else { around.plain.cloned().unwrap_or_else(|| g.value()) };
                g.add(r, &v, &to, all);
                v = to;
            }
            match around.after {
                After::None => {}
                After::Elu => g.elu(&v, y, all),
                After::Gelu => g.gelu(&v, y, all),
                After::Tanh => g.tanh(&v, y, all),
                After::Leaky(s) => g.leaky_relu(&v, y, all, s),
                After::Snake(ab) => g.snake(&v, ab, y, [self.cout, out.n()]),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_says_what_it_reads() {
        let c = Layer { taps: 7, dilation: 3, stride: 1, before: 18, ..Layer::default() };
        assert_eq!((c.reads(Span { a: 0, b: 5 }, 100), c.reads(Span { a: 20, b: 30 }, 100)), (Span { a: 0, b: 5 }, Span { a: 2, b: 30 }));
        let d = Layer { taps: 16, dilation: 1, stride: 8, before: 8, ..Layer::default() };
        assert_eq!(d.reads(Span { a: 10, b: 20 }, 160), Span { a: 72, b: 160 });
        let u = Layer { taps: 16, up: 8, stride: 1, dilation: 1, ..Layer::default() };
        assert_eq!((u.reads(Span { a: 0, b: 8 }, 9), u.reads(Span { a: 33, b: 41 }, 9)), (Span { a: 0, b: 1 }, Span { a: 3, b: 6 }));
    }
}
