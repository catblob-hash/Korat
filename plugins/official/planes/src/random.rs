//! Random numbers as others draw them: the C++ standard's mt19937_64, which the engine draws tokens with, and torch's CPU generator, which the makers draw their noise with.

/// std::mt19937_64.
pub struct Mt { s: [u64; 312], at: usize }
impl Mt {
    pub fn new(seed: u64) -> Mt {
        let mut s = [seed; 312];
        for i in 1..312 { s[i] = (s[i - 1] ^ (s[i - 1] >> 62)).wrapping_mul(6364136223846793005).wrapping_add(i as u64); }
        Mt { s, at: 312 }
    }
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        if self.at == 312 {
            for i in 0..312 {
                let x = (self.s[i] & 0xffff_ffff_8000_0000) | (self.s[(i + 1) % 312] & 0x7fff_ffff);
                self.s[i] = self.s[(i + 156) % 312] ^ (x >> 1) ^ if x & 1 > 0 { 0xb502_6f5a_a966_19e9 } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.s[self.at];
        self.at += 1;
        y ^= (y >> 29) & 0x5555_5555_5555_5555;
        y ^= (y << 17) & 0x71d6_7fff_eda6_0000;
        y ^= (y << 37) & 0xfff7_eee0_0000_0000;
        y ^ (y >> 43)
    }
    /// In [0, 1), 24 bits.
    pub fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 * f32::from_bits(0x3380_0000) }
}

/// std::mt19937.
struct Mt32 { s: [u32; 624], at: usize }
impl Mt32 {
    fn new(seed: u32) -> Mt32 {
        let mut s = [seed; 624];
        for i in 1..624 { s[i] = (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1812433253).wrapping_add(i as u32); }
        Mt32 { s, at: 624 }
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

/// x y + z, rounded once. (`f32::mul_add` is a slow call where a processor has no such instruction, and a plugin's has none.)
#[inline(always)]
fn fma(x: f32, y: f32, z: f32) -> f32 {
    let p = f64::from(x) * f64::from(y); // (exact)
    let z = f64::from(z);
    let s = p + z;
    // rounding twice is wrong only where the first rounding made a tie of it: then the sum is taken to an odd last bit
    if s.to_bits() & 0x1fff_ffff != 0x1000_0000 { return s as f32; }
    let b = s - p;
    let lost = (p - (s - b)) + (z - b);
    if lost == 0.0 { return s as f32; }
    f64::from_bits(if (lost > 0.0) == (s > 0.0) { s.to_bits() + 1 } else { s.to_bits() - 1 }) as f32
}

/// `torch.Generator(device="cpu").manual_seed(seed)` and `torch.randn(n, generator=g)` of 16 values or more, as x86-64 builds of torch draw it (normal_fill_AVX2: Box-Muller over blocks of 16, its
/// functions Cephes' polynomials). The engine has the same as `pipeline/torch_rng.h`.
pub struct Torch(Mt32);
impl Torch {
    pub fn new(seed: u64) -> Torch { Torch(Mt32::new(seed as u32)) }
    fn unit(&mut self) -> f32 { (f64::from(self.0.next() & 0xff_ffff) * (1.0 / 16777216.0)) as f32 }
    pub fn randn(&mut self, n: usize) -> Vec<f32> {
        assert!(n >= 16, "torch draws fewer than 16 values another way");
        let mut d: Vec<f32> = (0..n).map(|_| self.unit()).collect();
        d.chunks_exact_mut(16).for_each(fill);
        if n % 16 > 0 {
            let t = &mut d[n - 16..];
            t.iter_mut().for_each(|t| *t = self.unit());
            fill(t);
        }
        d
    }
}
/// (as they are written there: a digit fewer is now and then another number)
#[allow(clippy::excessive_precision)]
fn log(x: f32) -> f32 {
    let x = x.max(f32::from_bits(0x0080_0000));
    let e0 = (x.to_bits() >> 23) as i32;
    let mut x = f32::from_bits(x.to_bits() & !0x7f80_0000 | 0.5f32.to_bits());
    let mut e = (e0 - 0x7f) as f32 + 1.0;
    let low = x < std::f32::consts::FRAC_1_SQRT_2;
    let more = if low { x } else { 0.0 };
    x -= 1.0;
    e -= if low { 1.0 } else { 0.0 };
    x += more;
    let z = x * x;
    let mut y = 7.0376836292e-2f32;
    for c in [-1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1f32] { y = fma(y, x, c); }
    y *= x;
    y = fma(y, z, e * -2.12194440e-4);
    y = fma(-z, 0.5, y);
    x += y;
    fma(e, 0.693359375, x)
}
/// (sine, cosine) of x >= 0
#[allow(clippy::excessive_precision)]
fn turned(x: f32) -> (f32, f32) {
    let j = ((x * 1.27323954473516f32) as i32 + 1) & !1;
    let y = j as f32;
    let (swap, cos) = (((j & 4) as u32) << 29, ((!(j - 2) & 4) as u32) << 29);
    let poly = j & 2 == 0;
    let mut x = x;
    for c in [-0.78515625f32, -2.4187564849853515625e-4, -3.77489497744594108e-8] { x = fma(y, c, x); }
    let z = x * x;
    let mut c = 2.443315711809948e-5f32;
    c = fma(c, z, -1.388731625493765e-3);
    c = fma(c, z, 4.166664568298827e-2);
    c *= z;
    c = fma(c, z, -(z * 0.5));
    c += 1.0;
    let mut s = -1.9515295891e-4f32;
    s = fma(s, z, 8.3321608736e-3);
    s = fma(s, z, -1.6666654611e-1);
    s *= z;
    s = fma(s, x, x);
    let (a, b) = if poly { (s, c) } else { (c, s) };
    (f32::from_bits(a.to_bits() ^ swap), f32::from_bits(b.to_bits() ^ cos))
}
fn fill(d: &mut [f32]) {
    for j in 0..8 {
        let r = (-2.0 * log(1.0 - d[j])).sqrt();
        let (s, c) = turned(std::f32::consts::TAU * d[j + 8]);
        (d[j], d[j + 8]) = (r * c, r * s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard's own checks: the 10000th number of the default seed.
    #[test]
    fn they_are_the_standard_s() {
        let (mut a, mut b) = (Mt::new(5489), Mt32::new(5489));
        assert_eq!((0..10000).map(|_| (a.next(), b.next())).last(), Some((9981545732273789042, 4123659995)));
    }
    #[test]
    fn a_sum_is_rounded_once() {
        let mut r = Mt::new(1);
        for _ in 0..2_000_000 {
            // (few bits each, so that ties happen)
            let mut v = |m: u64| f32::from_bits((((r.next() % 40) as u32 + 107) << 23) | (r.next() as u32 & m as u32 & 0x7f_ffff) | ((r.next() as u32 & 1) << 31));
            let (x, y, z) = (v(0x7f_f000), v(0x7f_ff00), v(0x7f_ffff));
            assert_eq!(fma(x, y, z).to_bits(), x.mul_add(y, z).to_bits(), "{x:e} {y:e} {z:e}");
        }
    }
}
