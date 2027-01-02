//! What ACE-Music's own program does to a finished song before it saves or plays it (acemusic/audio_output.py of github.com/ACE-Music/ACE-Music-V1-Flash, Apache-2.0): one gain to
//! -16 LUFS (BS.1770, gated) and a knee that keeps peaks below full scale, worked out at four times the rate. 48 kHz stereo, samples one beside the other.
use anyhow::{bail, Result};

const HOP: usize = 4800;
const TARGET: f64 = -16.0;
/// The two sections of the K-weighting at 48 kHz: b0 b1 b2, a1 a2.
const K_WEIGHT: [[f64; 5]; 2] = [[1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585], [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621]];
/// Louder than this no decoder's sound is: such samples (and those that are no numbers) are bridged, up to a tenth of a second in a row.
const MOST: f32 = 32.0;
const HALF: usize = 135;

/// Runs of broken samples of a channel, made straight between their neighbours.
fn mend(x: &mut [f32]) -> Result<()> {
    let n = x.len() / 2;
    for c in 0..2 {
        let mut i = 0;
        while i < n {
            if x[2 * i + c].abs() <= MOST {
                i += 1;
                continue;
            }
            let from = i;
            while i < n && !(x[2 * i + c].abs() <= MOST) {
                i += 1;
            }
            if i - from > HOP || i - from == n {
                bail!("the decoder's sound is broken from {:.3} to {:.3} s", from as f64 / 48e3, i as f64 / 48e3);
            }
            let (a, b) = (if from > 0 { f64::from(x[2 * (from - 1) + c]) } else { 0.0 }, if i < n { f64::from(x[2 * i + c]) } else { 0.0 });
            for k in from..i {
                x[2 * k + c] = (a + (b - a) * (k + 1 - from) as f64 / (i + 1 - from) as f64) as f32;
            }
        }
    }
    Ok(())
}

/// The gain that brings a song to -16 LUFS; 1 for silence.
pub fn track_gain(x: &[f32]) -> f64 {
    if x.len() < 2 {
        return 1.0;
    }
    let mut state = [[[0f64; 2]; 2]; 2];
    let (mut energies, mut sum, mut k) = (vec![], 0f64, 0);
    let n = (x.len() / 2).max(4 * HOP);
    for i in 0..n / HOP * HOP {
        let mut p = 0f64;
        if 2 * i + 1 < x.len() {
            for c in 0..2 {
                let mut v = f64::from(x[2 * i + c]);
                for (s, z) in K_WEIGHT.iter().zip(state.iter_mut()) {
                    let y = s[0] * v + z[c][0];
                    z[c] = [s[1] * v - s[3] * y + z[c][1], s[2] * v - s[4] * y];
                    v = y;
                }
                p += v * v;
            }
        }
        sum += p;
        k += 1;
        if k == HOP {
            energies.push(sum / HOP as f64);
            (sum, k) = (0.0, 0);
        }
    }
    let audible: Vec<f64> = energies.windows(4).map(|w| w.iter().sum::<f64>() * 0.25).filter(|b| *b > 10f64.powf((-70.0 + 0.691) / 10.0)).collect();
    if audible.is_empty() {
        return 1.0;
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let least = mean(&audible) * 0.1;
    let gated: Vec<f64> = audible.into_iter().filter(|b| *b >= least).collect();
    10f64.powf((TARGET - (-0.691 + 10.0 * mean(&gated).log10())) / 20.0)
}

/// Four times the rate: a sinc of 32 zero crossings under a cosine's square.
fn taps() -> Vec<f32> {
    (0..=2 * HALF)
        .map(|i| {
            let p = (i as f64 - HALF as f64) * (0.95 / 4.0);
            let sinc = if p == 0.0 { 1.0 } else { (std::f64::consts::PI * p).sin() / (std::f64::consts::PI * p) };
            (sinc * (p.clamp(-32.0, 32.0) * std::f64::consts::PI / 64.0).cos().powi(2) * (0.95 / 4.0)) as f32
        })
        .collect()
}

/// Channel `c` of samples `from..to` behind the gain and the knee.
fn knee(x: &[f32], c: usize, gain: f32, h: &[f32], from: usize, to: usize) -> Vec<f32> {
    let n = x.len() / 2;
    let (top, low) = (10f64.powf(-0.01 / 20.0), 10f64.powf(-2.0 / 20.0));
    let room = top - low;
    // samples j of the higher rate, from 4 from - 135 to 4 (to - 1) + 135
    let (a, b) = ((4 * from).saturating_sub(HALF), (4 * (to - 1) + HALF + 1).min(4 * n));
    let up: Vec<f32> = (a..b)
        .map(|j| {
            let mut s = 0f64;
            for i in (j.saturating_sub(HALF)).div_ceil(4)..((j + HALF) / 4 + 1).min(n) {
                s += f64::from(4.0 * h[HALF + j - 4 * i]) * f64::from(x[2 * i + c] * gain);
            }
            let m = (s as f32).abs() as f64;
            if m > low { (top - room * (-(m - low) / room).exp()).copysign(s) as f32 } else { s as f32 }
        })
        .collect();
    (from..to)
        .map(|i| {
            let mut s = 0f64;
            for j in (4 * i).saturating_sub(HALF).max(a)..(4 * i + HALF + 1).min(b) {
                s += f64::from(h[HALF + 4 * i - j]) * f64::from(up[j - a]);
            }
            (s as f32).clamp(-1.0, 1.0)
        })
        .collect()
}

/// The song as it is saved, and the gain it got.
pub fn master(mut x: Vec<f32>) -> Result<(Vec<f32>, f32)> {
    mend(&mut x)?;
    let (gain, h, n) = (track_gain(&x) as f32, taps(), x.len() / 2);
    if n == 0 {
        return Ok((x, gain));
    }
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).min(8);
    let piece = n.div_ceil(threads).max(4096);
    let mut out = vec![0f32; 2 * n];
    std::thread::scope(|s| {
        for (k, o) in out.chunks_mut(2 * piece).enumerate() {
            let (x, h) = (&x, &h);
            s.spawn(move || {
                let (from, to) = (k * piece, k * piece + o.len() / 2);
                for c in 0..2 {
                    for (i, v) in knee(x, c, gain, h, from, to).into_iter().enumerate() {
                        o[2 * i + c] = v;
                    }
                }
            });
        }
    });
    Ok((out, gain))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test's sound, as tools/ref/loudness_ref.py makes it: noise under a slow swell, some of it far above full scale.
    fn sound(n: usize, amp: f32) -> Vec<f32> {
        let (mut s, mut x) = (12345u32, Vec::with_capacity(2 * n));
        for i in 0..2 * n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let swell = ((i / 2) % 48_000) as f32 / 48_000.0;
            x.push(((s >> 16) as f32 / 32768.0 - 1.0) * amp * swell);
        }
        x
    }

    #[test]
    fn as_the_makers_program() {
        let r: serde_json::Value = serde_json::from_str(include_str!("../testdata/loudness.json")).unwrap();
        for c in r.as_array().unwrap() {
            let x = sound(c["samples"].as_u64().unwrap() as usize, c["amp"].as_f64().unwrap() as f32);
            let g = track_gain(&x);
            assert!((g / c["gain"].as_f64().unwrap() - 1.0).abs() < 1e-12, "{g} for {}", c["gain"]);
            let (y, _) = master(x).unwrap();
            let want: Vec<u32> = c["bits"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u32).collect();
            let step = c["step"].as_u64().unwrap() as usize;
            let mut off = 0;
            for (k, w) in want.iter().enumerate() {
                let d = i64::from(y[k * step].to_bits()) - i64::from(*w);
                assert!(d.abs() <= 1, "sample {}: {} for {}", k * step, y[k * step], f32::from_bits(*w));
                off += (d != 0) as usize;
            }
            assert!(off * 100 <= want.len(), "{off} of {} samples differ in their last place", want.len());
        }
    }

    #[test]
    fn broken_samples_are_bridged() {
        let mut x = vec![0.5f32; 2000];
        (x[200], x[202], x[1]) = (f32::NAN, 1e9, -40.0);
        mend(&mut x).unwrap();
        assert!(x[200] == 0.5 && x[202] == 0.5 && x[1] == 0.25);
        assert!(mend(&mut vec![f32::INFINITY; 20]).is_err());
        assert_eq!(track_gain(&vec![0.0; 96_000]), 1.0);
    }
}
