//! Sounds before a model has them: other rates, spectra, bands. On this side of the card, in fp64 as the engine's own (`models/codec1d_enc.cpp`, `qwen_tts_codec.cpp`).

use std::f64::consts::PI;

/// periodic, as torch.hann_window
pub fn hann(n: usize) -> Vec<f32> { (0..n).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()) as f32).collect() }

/// A transform of a power of two, in place: (re, im).
pub struct Fft { n: usize, turns: Vec<(f64, f64)>, order: Vec<u32> }
impl Fft {
    pub fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two() && n > 1);
        let bits = n.trailing_zeros();
        Fft { n, turns: (0..n / 2).map(|i| { let a = -2.0 * PI * i as f64 / n as f64; (a.cos(), a.sin()) }).collect(), order: (0..n as u32).map(|i| i.reverse_bits() >> (32 - bits)).collect() }
    }
    /// Of real values, by `at(i)`: the bins 0 ..= n / 2 stand in front of a.
    pub fn real(&self, at: impl Fn(usize) -> f64, a: &mut Vec<(f64, f64)>) {
        a.resize(self.n, (0.0, 0.0));
        for (i, r) in self.order.iter().enumerate() { a[*r as usize] = (at(i), 0.0); }
        let mut n = 2;
        while n <= self.n {
            for i in (0..self.n).step_by(n) {
                for k in 0..n / 2 {
                    let (w, u, x) = (self.turns[k * (self.n / n)], a[i + k], a[i + k + n / 2]);
                    let v = (x.0 * w.0 - x.1 * w.1, x.0 * w.1 + x.1 * w.0);
                    a[i + k] = (u.0 + v.0, u.1 + v.1);
                    a[i + k + n / 2] = (u.0 - v.0, u.1 - v.1);
                }
            }
            n *= 2;
        }
    }
}

/// `librosa.filters.mel` on Slaney's scale, each triangle of area 2 / width: `[bands][n_fft / 2 + 1]`.
pub fn mel_slaney(rate: f64, n_fft: usize, bands: usize, low: f64, high: f64) -> Vec<f32> {
    let hz = |m: f64| if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() };
    let mel = |f: f64| if f < 1000.0 { f * 3.0 / 200.0 } else { 15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln() };
    let (a, b) = (mel(low), mel(high));
    let f: Vec<f64> = (0..bands + 2).map(|i| hz(a + (b - a) * i as f64 / (bands + 1) as f64)).collect();
    let mut w = Vec::with_capacity(bands * (n_fft / 2 + 1));
    for m in 0..bands {
        for k in 0..=n_fft / 2 {
            let x = rate * k as f64 / n_fft as f64;
            let v = ((x - f[m]) / (f[m + 1] - f[m])).min((f[m + 2] - x) / (f[m + 2] - f[m + 1]));
            w.push((f64::from(v.max(0.0) as f32) * (2.0 / (f[m + 2] - f[m]))) as f32);
        }
    }
    w
}
