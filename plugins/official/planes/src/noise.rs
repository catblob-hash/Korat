//! `torch.randn` of a generator on the CPU, bit for bit as x86-64 builds of torch draw it (engine/src/pipeline/torch_rng.h says how): what makers draw a sound's noise with.

/// std::mt19937, torch's generator.
struct Mt { s: [u32; 624], at: usize }
impl Mt {
    fn new(seed: u32) -> Mt {
        let mut s = [seed; 624];
        for i in 1..624 { s[i] = (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1_812_433_253).wrapping_add(i as u32); }
        Mt { s, at: 624 }
    }
    fn next(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let x = (self.s[i] & 0x8000_0000) | (self.s[(i + 1) % 624] & 0x7fff_ffff);
                self.s[i] = self.s[(i + 397) % 624] ^ (x >> 1) ^ if x & 1 > 0 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.s[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
}

/// a b + c, rounded once. (In fp64 the product is exact; the sum is off only where it falls on the middle between two fp32 values, which its lowest bits tell.)
fn fma(a: f32, b: f32, c: f32) -> f32 {
    let (p, c) = (f64::from(a) * f64::from(b), f64::from(c));
    let s = p + c;
    let bits = s.to_bits();
    if bits & 0x1fff_ffff != 0x1000_0000 { return s as f32; }
    // what the sum lost, by Knuth
    let t = s - p;
    let lost = (p - (s - t)) + (c - t);
    if lost == 0.0 { return s as f32; }
    f64::from_bits(if (lost > 0.0) == (s > 0.0) { bits + 1 } else { bits - 1 }) as f32
}
fn ln(x: f32) -> f32 {
    let x = x.max(f32::MIN_POSITIVE);
    let b = x.to_bits();
    let (mut x, mut e) = (f32::from_bits((b & !0x7f80_0000) | 0.5f32.to_bits()), ((b >> 23) as i32 - 0x7f) as f32 + 1.0);
    let less = x < std::f32::consts::FRAC_1_SQRT_2;
    let more = if less { x } else { 0.0 };
    x -= 1.0;
    if less { e -= 1.0; }
    x += more;
    let z = x * x;
    let mut y = 7.0376836292e-2f32;
    for c in [-1.1514610310e-1f32, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1] { y = fma(y, x, c); }
    y *= x;
    y = fma(y, z, e * -2.12194440e-4);
    y = fma(-z, 0.5, y);
    fma(e, 0.693_359_375, x + y)
}
/// (sin, cos), x from 0 on
fn sincos(x: f32) -> (f32, f32) {
    let j = ((x * 1.27323954473516) as i32 + 1) & !1;
    let y = j as f32;
    let (swap, negative) = (((j & 4) as u32) << 29, (!(j - 2) as u32 & 4) << 29);
    let x = fma(y, -3.77489497744594108e-8, fma(y, -2.4187564849853515625e-4, fma(y, -0.78515625, x)));
    let z = x * x;
    let mut c = fma(fma(2.443315711809948e-5, z, -1.388731625493765e-3), z, 4.166664568298827e-2) * z;
    c = fma(c, z, -(z * 0.5)) + 1.0;
    let mut s = fma(fma(-1.9515295891e-4, z, 8.3321608736e-3), z, -1.6666654611e-1) * z;
    s = fma(s, x, x);
    let (a, b) = if j & 2 == 0 { (s, c) } else { (c, s) };
    (f32::from_bits(a.to_bits() ^ swap), f32::from_bits(b.to_bits() ^ negative))
}

/// `torch.randn(n, generator=torch.Generator().manual_seed(seed))`, n from 16 on.
pub fn randn(seed: u64, n: usize) -> Vec<f32> {
    assert!(n >= 16, "fewer than 16 values are drawn another way");
    let mut g = Mt::new(seed as u32);
    let mut uniform = || (f64::from(g.next() & 0xff_ffff) / 16_777_216.0) as f32;
    let fill = |d: &mut [f32]| for j in 0..8 {
        let r = (-2.0 * ln(1.0 - d[j])).sqrt();
        let (s, c) = sincos(std::f32::consts::TAU * d[j + 8]);
        (d[j], d[j + 8]) = (r * c, r * s);
    };
    let mut d: Vec<f32> = (0..n).map(|_| uniform()).collect();
    d.chunks_exact_mut(16).for_each(fill);
    if n % 16 > 0 {
        let t = &mut d[n - 16..];
        t.iter_mut().for_each(|v| *v = uniform());
        fill(t);
    }
    d
}

#[cfg(test)]
mod tests {
    #[test]
    fn it_draws_as_torch_does() {
        let x = super::randn(7, 1 << 16);
        let (m, v) = (x.iter().map(|v| f64::from(*v)).sum::<f64>() / x.len() as f64, x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64);
        assert!(m.abs() < 0.02 && (v - 1.0).abs() < 0.02, "{m} {v}");
        // a product and a sum as the processor's own instruction has them
        let mut g = super::Mt::new(3);
        for _ in 0..200_000 {
            let mut f = || f32::from_bits((g.next() & 0x807f_ffff) | (100 + g.next() % 60) << 23);
            let (a, b, c) = (f(), f(), f());
            assert_eq!(super::fma(a, b, c).to_bits(), a.mul_add(b, c).to_bits(), "{a:e} {b:e} {c:e}");
        }
    }
}
