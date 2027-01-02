//! Work on samples: resampling, stretching in time, loudness (ITU-R BS.1770-4), a limiter, noise and silence, spectra.

use std::f64::consts::PI;

use super::Pcm;

/// The means of all channels.
pub fn mono(p: &Pcm) -> Vec<f32> {
    match p.ch.as_slice() {
        [] => Vec::new(),
        [one] => one.clone(),
        all => (0..p.len()).map(|i| all.iter().map(|c| c[i]).sum::<f32>() / all.len() as f32).collect(),
    }
}

/// `f` of every channel, each on its own thread.
fn each(ch: &[Vec<f32>], f: impl Fn(&[f32]) -> Vec<f32> + Sync) -> Vec<Vec<f32>> {
    if ch.len() < 2 {
        return ch.iter().map(|c| f(c)).collect();
    }
    std::thread::scope(|s| {
        let f = &f;
        let all: Vec<_> = ch.iter().map(|c| s.spawn(move || f(c))).collect();
        all.into_iter().map(|t| t.join().unwrap_or_default()).collect()
    })
}

// ---------------------------------------------------------------- rate and speed

/// A windowed sinc from its middle outwards, finely: between two entries it is a line.
struct Sinc(Vec<f32>);

const CROSS: usize = 32;
const FINE: usize = 512;

impl Sinc {
    fn new() -> Sinc {
        // (Kaiser's window, beta 9: about 90 dB down)
        let bessel = |x: f64| {
            let (mut sum, mut term) = (1.0, 1.0);
            for k in 1..30 {
                term *= (x / 2.0 / f64::from(k)).powi(2);
                sum += term;
            }
            sum
        };
        let one = |i: usize| {
            let t = i as f64 / FINE as f64;
            let sinc = if i == 0 { 1.0 } else { (PI * t).sin() / (PI * t) };
            (sinc * bessel(9.0 * (1.0 - (t / CROSS as f64).powi(2)).max(0.0).sqrt()) / bessel(9.0)) as f32
        };
        Sinc((0..=CROSS * FINE + 1).map(one).collect())
    }

    /// The samples at a place between them, with what is over `cut` of half their rate taken out.
    fn at(&self, x: &[f32], at: f64, cut: f64) -> f32 {
        let reach = CROSS as f64 / cut;
        let (lo, hi) = ((at - reach).ceil().max(0.0) as usize, ((at + reach).floor() as usize + 1).min(x.len()));
        let k = (cut * FINE as f64) as f32;
        let mut sum = 0f32;
        for (j, v) in x.iter().enumerate().take(hi).skip(lo) {
            let t = (j as f64 - at).abs() as f32 * k;
            let n = (t as usize).min(CROSS * FINE);
            sum += v * (self.0[n] + (self.0[n + 1] - self.0[n]) * (t - n as f32));
        }
        sum * cut as f32
    }
}

/// Samples as many times as fast (`step` of them for each new one), without what the new rate cannot hold.
fn stepped(x: &[f32], step: f64, len: usize) -> Vec<f32> {
    let (sinc, cut) = (Sinc::new(), 0.94 / step.max(1.0));
    // (a long sound in stretches side by side)
    const RUN: usize = 1 << 16;
    crate::mesh::raster::each(len.div_ceil(RUN), |r| (r * RUN..((r + 1) * RUN).min(len)).map(|i| sinc.at(x, i as f64 * step, cut)).collect::<Vec<f32>>()).concat()
}

pub fn resample(p: &Pcm, rate: u32) -> Pcm {
    if rate == p.rate || p.len() == 0 {
        return Pcm { rate, ch: p.ch.clone() };
    }
    let step = f64::from(p.rate) / f64::from(rate);
    let len = (p.len() as f64 / step).round().max(1.0) as usize;
    Pcm { rate, ch: each(&p.ch, |c| stepped(c, step, len)) }
}

/// Played this many times as fast, its pitch going along.
pub fn faster(p: &Pcm, speed: f64) -> Pcm {
    let len = (p.len() as f64 / speed).round().max(1.0) as usize;
    if p.len() == 0 || speed == 1.0 { p.clone() } else { Pcm { rate: p.rate, ch: each(&p.ch, |c| stepped(c, speed, len)) } }
}

/// This many times as fast at the same pitch: short pieces laid over each other, each taken where it goes on best from
/// the one before (WSOLA).
pub fn stretch(p: &Pcm, speed: f64) -> Pcm {
    let hop = (f64::from(p.rate) * 0.02) as usize;
    let (win, reach) = (hop * 2, (f64::from(p.rate) * 0.012) as i64);
    if speed == 1.0 || p.len() < win * 2 || hop == 0 {
        return p.clone();
    }
    let guide = mono(p);
    let len = (p.len() as f64 / speed).round() as usize;
    let last = (p.len() - win) as i64;
    let step = (p.rate / 11025).max(1) as usize;
    let at = |i: i64| guide.get(i as usize).copied().unwrap_or(0.0);
    // (how alike two stretches are, by every `step`-th sample)
    let alike = |a: i64, b: i64, step: usize| -> f32 {
        let (mut xy, mut yy) = (0f32, 1e-9f32);
        for i in (0..win as i64).step_by(step) {
            let (x, y) = (at(a + i), at(b + i));
            xy += x * y;
            yy += y * y;
        }
        xy / yy.sqrt()
    };
    let mut from: Vec<i64> = vec![0];
    for k in 1..=len / hop {
        let (next, want) = (from[k - 1] + hop as i64, (k as f64 * hop as f64 * speed).round() as i64);
        let best = |mid: i64, reach: i64, by: usize, step: usize| {
            let mut best = (f32::NEG_INFINITY, mid);
            for b in ((mid - reach).max(0)..=(mid + reach).min(last)).step_by(by) {
                let v = alike(next.min(last), b, step);
                if v > best.0 {
                    best = (v, b);
                }
            }
            best.1
        };
        let want = want.clamp(0, last);
        let near = best(want, reach, step, step * 2);
        from.push(best(near, step as i64, 1, step));
    }
    let shape: Vec<f32> = (0..win).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / win as f64).cos()) as f32).collect();
    let ch = each(&p.ch, |c| {
        let mut out = vec![0f32; (from.len() + 1) * hop + win];
        for (k, f) in from.iter().enumerate() {
            for i in 0..win {
                // (the first piece from its start at full strength)
                let w = if k == 0 && i < hop { 1.0 } else { shape[i] };
                out[k * hop + i] += c.get(*f as usize + i).copied().unwrap_or(0.0) * w;
            }
        }
        out.truncate(len);
        out
    });
    Pcm { rate: p.rate, ch }
}

/// Half tones up or down, as long as before.
pub fn pitch(p: &Pcm, half_tones: f64) -> Pcm {
    let f = 2f64.powf(half_tones / 12.0);
    if f == 1.0 {
        return p.clone();
    }
    let mut out = faster(&stretch(p, 1.0 / f), f);
    out.ch.iter_mut().for_each(|c| c.resize(p.len(), 0.0));
    out
}

// ---------------------------------------------------------------- loudness

/// A second-order filter over samples, in double precision (BS.1770's poles lie close to 1).
fn filter(x: &mut [f64], b: [f64; 3], a: [f64; 2]) {
    let (mut s1, mut s2) = (0.0, 0.0);
    for v in x {
        let y = b[0] * *v + s1;
        s1 = b[1] * *v - a[0] * y + s2;
        s2 = b[2] * *v - a[1] * y;
        *v = y;
    }
}

/// Integrated loudness in LUFS (none: too short, or silence).
pub fn loudness(p: &Pcm) -> Option<f64> {
    let rate = f64::from(p.rate);
    let shelf = {
        let k = (PI * 1_681.974_450_955_533 / rate).tan();
        let (q, vh) = (0.707_175_236_955_419_6, 10f64.powf(3.999_843_853_973_347 / 20.0));
        let vb = vh.powf(0.499_666_774_154_541_6);
        let n = 1.0 + k / q + k * k;
        ([(vh + vb * k / q + k * k) / n, 2.0 * (k * k - vh) / n, (vh - vb * k / q + k * k) / n], [2.0 * (k * k - 1.0) / n, (1.0 - k / q + k * k) / n])
    };
    let pass = {
        let k = (PI * 38.135_470_876_024_44 / rate).tan();
        let q = 0.500_327_037_323_877_3;
        let n = 1.0 + k / q + k * k;
        ([1.0, -2.0, 1.0], [2.0 * (k * k - 1.0) / n, (1.0 - k / q + k * k) / n])
    };
    let hop = (rate * 0.1).round() as usize;
    if hop == 0 || p.len() < hop * 4 {
        return None;
    }
    // (5.1: the low channel does not count, those behind count more)
    let weight = |c: usize| match (p.ch.len(), c) {
        (6, 3) => 0.0,
        (6, 4 | 5) => 1.41,
        _ => 1.0,
    };
    let mut steps = vec![0f64; p.len() / hop];
    for (c, x) in p.ch.iter().enumerate() {
        let mut y: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
        filter(&mut y, shelf.0, shelf.1);
        filter(&mut y, pass.0, pass.1);
        steps.iter_mut().zip(y.chunks_exact(hop)).for_each(|(s, y)| *s += weight(c) * y.iter().map(|v| v * v).sum::<f64>());
    }
    let blocks: Vec<f64> = steps.windows(4).map(|w| w.iter().sum::<f64>() / (hop * 4) as f64).collect();
    let lufs = |z: f64| -0.691 + 10.0 * z.log10();
    let mean = |least: f64| {
        let v: Vec<f64> = blocks.iter().copied().filter(|z| lufs(*z) > least).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    Some(lufs(mean((lufs(mean(-70.0)?) - 10.0).max(-70.0))?))
}

pub fn peak(p: &Pcm) -> f32 {
    p.ch.iter().flatten().fold(0f32, |m, v| m.max(v.abs()))
}

/// The highest point between the samples too (four times as fine, where they are high).
pub fn true_peak(p: &Pcm) -> f32 {
    let (high, sinc) = (peak(p), Sinc::new());
    each(&p.ch, |c| {
        let near = c.windows(2).enumerate().filter(|(_, w)| w[0].abs().max(w[1].abs()) > high * 0.7);
        vec![near.flat_map(|(i, _)| [0.25, 0.5, 0.75].map(|t| i as f64 + t)).map(|t| sinc.at(c, t, 1.0).abs()).fold(high, f32::max)]
    })
    .iter()
    .flatten()
    .fold(high, |m, v| m.max(*v))
}

pub fn gain(p: &mut Pcm, db: f64) {
    let k = 10f64.powf(db / 20.0) as f32;
    p.ch.iter_mut().flatten().for_each(|v| *v *= k);
}

/// Holds the highest points under `ceiling`: turned down just before they come, back up after.
pub fn limit(p: &mut Pcm, ceiling: f32) {
    let n = p.len();
    if peak(p) <= ceiling || n == 0 {
        return;
    }
    let need: Vec<f32> = (0..n).map(|i| p.ch.iter().fold(0f32, |m, c| m.max(c[i].abs()))).map(|v| if v > ceiling { ceiling / v } else { 1.0 }).collect();
    let ahead = ((p.rate as usize) / 200).max(1);
    // (the least of what comes in the next 5 ms; back up within about 100 ms)
    let mut least = vec![1f32; n];
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for i in (0..n).rev() {
        while queue.back().is_some_and(|b| need[*b] >= need[i]) {
            queue.pop_back();
        }
        queue.push_back(i);
        while queue.front().is_some_and(|f| *f > i + ahead) {
            queue.pop_front();
        }
        least[i] = queue.front().map_or(1.0, |f| need[*f]);
    }
    let back = 1.0 - (-1.0 / (0.1 * p.rate as f32)).exp();
    let mut now = 1f32;
    for v in &mut least {
        now = v.min(now + (1.0 - now) * back);
        *v = now;
    }
    // (the mean of the last 5 ms: a slope instead of a step, and never above what is needed)
    let mut sum = ahead as f64 + 1.0;
    for i in 0..n {
        sum += f64::from(least[i]) - if i > ahead { f64::from(least[i - ahead - 1]) } else { 1.0 };
        let k = (sum / (ahead as f64 + 1.0)) as f32;
        p.ch.iter_mut().for_each(|c| c[i] = (c[i] * k).clamp(-ceiling, ceiling));
    }
}

/// Brings it to a loudness; what then goes over `ceiling` dB (between the samples too) is held under it.
pub fn normalize(p: &mut Pcm, lufs: f64, ceiling: f64) -> bool {
    let Some(now) = loudness(p) else { return false };
    gain(p, lufs - now);
    let ceiling = 10f64.powf(ceiling / 20.0) as f32;
    let high = true_peak(p);
    if high > ceiling {
        // (the limiter sees the samples, and points between them lie a little higher: aimed lower by that, once it is known)
        let (loud, mut to) = (p.clone(), ceiling);
        for _ in 0..4 {
            p.clone_from(&loud);
            limit(p, to);
            let high = true_peak(p);
            if high <= ceiling * 1.001 {
                break;
            }
            to *= ceiling / high;
        }
    }
    true
}

// ---------------------------------------------------------------- silence

/// The stretches (in samples) that are louder than this many dB, 10 ms at a time.
pub fn loud(p: &Pcm, db: f64) -> Vec<(usize, usize)> {
    let hop = (p.rate as usize / 100).max(1);
    let least = 10f32.powf(db as f32 / 20.0);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for k in 0..p.len().div_ceil(hop) {
        let (a, b) = (k * hop, ((k + 1) * hop).min(p.len()));
        let high = p.ch.iter().map(|c| (c[a..b].iter().map(|v| v * v).sum::<f32>() / (b - a) as f32).sqrt()).fold(0f32, f32::max);
        if high > least {
            match out.last_mut().filter(|l| l.1 == a) {
                Some(l) => l.1 = b,
                None => out.push((a, b)),
            }
        }
    }
    out
}

/// Some stretches of it, one after another, a few milliseconds faded where they are joined.
pub fn joined(p: &Pcm, parts: &[(usize, usize)]) -> Pcm {
    let fade = p.rate as usize / 500;
    let ch =
        p.ch.iter()
            .map(|c| {
                let mut out: Vec<f32> = Vec::new();
                for (k, (a, b)) in parts.iter().enumerate() {
                    let from = out.len();
                    out.extend(&c[*a..*b]);
                    let n = fade.min((b - a) / 2);
                    for i in 0..n {
                        let v = i as f32 / n as f32;
                        if k > 0 {
                            out[from + i] *= v;
                        }
                        if k + 1 < parts.len() {
                            let end = out.len() - 1 - i;
                            out[end] *= v;
                        }
                    }
                }
                out
            })
            .collect();
    Pcm { rate: p.rate, ch }
}

/// Without the silence at its ends (`keep` seconds of it stay), and with pauses inside no longer than `longest`.
pub fn trimmed(p: &Pcm, db: f64, keep: f64, longest: Option<f64>) -> Pcm {
    let at = |s: f64| (s * f64::from(p.rate)).round() as usize;
    let v = loud(p, db);
    let (Some(first), Some(last)) = (v.first(), v.last()) else { return Pcm { rate: p.rate, ch: vec![Vec::new(); p.ch.len()] } };
    let mut parts = vec![(first.0.saturating_sub(at(keep)), first.1)];
    for w in &v[1..] {
        let l = parts.last_mut().unwrap();
        match longest.map(at).filter(|m| w.0 - l.1 > *m) {
            Some(m) => {
                l.1 += m / 2;
                parts.push((w.0 - (m - m / 2), w.1));
            }
            None => l.1 = w.1,
        }
    }
    parts.last_mut().unwrap().1 = (last.1 + at(keep)).min(p.len());
    joined(p, &parts)
}

/// Cut in the middle of the pauses of `pause` seconds and more; no piece shorter than `least`.
pub fn split(p: &Pcm, db: f64, pause: f64, least: f64) -> Vec<Pcm> {
    let at = |s: f64| (s * f64::from(p.rate)).round() as usize;
    let v = loud(p, db);
    // (a fifth of a second of quiet stays round each piece)
    let edge = at(0.1);
    let mut parts: Vec<(usize, usize)> = Vec::new();
    for (a, b) in v {
        match parts.last_mut() {
            Some(l) if a - l.1 < at(pause).max(1) || l.1 - l.0 < at(least) => l.1 = b,
            _ => parts.push((a, b)),
        }
    }
    if let [.., _, l] = parts.as_slice()
        && l.1 - l.0 < at(least)
    {
        let l = parts.pop().unwrap();
        parts.last_mut().unwrap().1 = l.1;
    }
    let ends: Vec<(usize, usize)> = (0..parts.len())
        .map(|i| {
            let from = if i == 0 { 0 } else { (parts[i - 1].1 + parts[i].0) / 2 };
            let to = parts.get(i + 1).map_or(p.len(), |n| (parts[i].1 + n.0) / 2);
            (parts[i].0.saturating_sub(edge).max(from), (parts[i].1 + edge).min(to))
        })
        .collect();
    ends.into_iter().map(|(a, b)| Pcm { rate: p.rate, ch: p.ch.iter().map(|c| c[a..b].to_vec()).collect() }).collect()
}

// ---------------------------------------------------------------- spectra

/// Fourier's transform in place, of a power of two of numbers (`back`: the way back, not divided).
pub fn fft(re: &mut [f32], im: &mut [f32], back: bool) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits).min(usize::BITS - 1);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let a = if back { 2.0 } else { -2.0 } * PI / len as f64;
        let turn: Vec<(f32, f32)> = (0..len / 2).map(|k| ((a * k as f64).cos() as f32, (a * k as f64).sin() as f32)).collect();
        for start in (0..n).step_by(len) {
            for (k, (c, s)) in turn.iter().enumerate() {
                let (i, j) = (start + k, start + k + len / 2);
                let (x, y) = (re[j] * c - im[j] * s, re[j] * s + im[j] * c);
                (re[j], im[j]) = (re[i] - x, im[i] - y);
                (re[i], im[i]) = (re[i] + x, im[i] + y);
            }
        }
        len *= 2;
    }
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()) as f32).collect()
}

/// How loud each frequency is at `count` moments spread over it: `size` / 2 + 1 of them a moment (0–1: a full sine is 1).
pub fn spectra(x: &[f32], size: usize, count: usize) -> Vec<Vec<f32>> {
    let w = hann(size);
    crate::mesh::raster::each(count, |k| {
        let mid = ((k as f64 + 0.5) / count as f64 * x.len() as f64) as i64;
        let mut re: Vec<f32> = (0..size as i64).map(|i| usize::try_from(mid - size as i64 / 2 + i).ok().and_then(|i| x.get(i)).copied().unwrap_or(0.0)).zip(&w).map(|(v, w)| v * w).collect();
        let mut im = vec![0f32; size];
        fft(&mut re, &mut im, false);
        (0..=size / 2).map(|i| re[i].hypot(im[i]) * 4.0 / size as f32).collect()
    })
}

/// Steady noise taken down by up to `db`: what each frequency is at its quietest is the noise.
pub fn denoise(p: &Pcm, db: f64) -> Pcm {
    const SIZE: usize = 2048;
    const HOP: usize = SIZE / 4;
    let least = 10f32.powf(-db.abs() as f32 / 20.0);
    let w = hann(SIZE);
    let n = p.len();
    if n == 0 || db == 0.0 {
        return p.clone();
    }
    const BINS: usize = SIZE / 2 + 1;
    let ch = each(&p.ch, |c| {
        let count = n.div_ceil(HOP) + 3;
        let frame = |k: usize| {
            let from = k as i64 * HOP as i64 - (SIZE - HOP) as i64;
            let mut re: Vec<f32> = (0..SIZE as i64).map(|i| usize::try_from(from + i).ok().and_then(|i| c.get(i)).copied().unwrap_or(0.0)).zip(&w).map(|(v, w)| v * w).collect();
            let mut im = vec![0f32; SIZE];
            fft(&mut re, &mut im, false);
            re.truncate(BINS);
            im.truncate(BINS);
            // (its power, evened over three neighbours)
            let own: Vec<f32> = re.iter().zip(&im).map(|(a, b)| a * a + b * b).collect();
            let power: Vec<f32> = (0..BINS).map(|b| (own[b.saturating_sub(1)] + own[b] + own[(b + 1).min(BINS - 1)]) / 3.0).collect();
            (re, im, power)
        };
        // (the ends have silence of the frame's own in them; some hundreds of moments tell enough)
        let inner = if count > 16 { 4..count - 4 } else { 0..count };
        let some: Vec<Vec<f32>> = inner.clone().step_by((inner.len() / 800).max(1)).map(|k| frame(k).2).collect();
        let quiet: Vec<f32> = (0..BINS)
            .map(|b| {
                let mut v: Vec<f32> = some.iter().map(|p| p[b]).filter(|v| *v > 0.0).collect();
                v.sort_by(f32::total_cmp);
                // (noise swings: its mean power, evened so, is about four times its quietest tenth)
                v.get(v.len() / 10).copied().unwrap_or(0.0) * 4.0
            })
            .collect();
        let noise: Vec<f32> = (0..BINS).map(|b| (quiet[b.saturating_sub(1)] + 2.0 * quiet[b] + quiet[(b + 1).min(BINS - 1)]) / 4.0).collect();
        let mut out = vec![0f32; count * HOP + SIZE];
        let mut held = vec![least; BINS];
        let mut before = vec![0f32; BINS];
        let mut now = frame(0);
        for k in 0..count {
            let next = if k + 1 < count { frame(k + 1) } else { (Vec::new(), Vec::new(), vec![0.0; BINS]) };
            for b in 0..BINS {
                let power = (before[b] + 2.0 * now.2[b] + next.2[b]) / 4.0;
                let to = if power <= 0.0 { least } else { (1.0 - 2.4 * noise[b] / power).max(0.0).sqrt().max(least) };
                // (up at once, down over a few frames: no chirps)
                held[b] = if to > held[b] { to } else { held[b] * 0.5 + to * 0.5 };
            }
            let mut x: Vec<f32> = (0..SIZE).map(|i| i.min(SIZE - i)).map(|b| now.0[b] * held[b]).collect();
            let mut y: Vec<f32> = (0..SIZE).map(|i| if i > SIZE / 2 { -now.1[SIZE - i] * held[SIZE - i] } else { now.1[i] * held[i] }).collect();
            fft(&mut x, &mut y, true);
            for i in 0..SIZE {
                out[k * HOP + i] += x[i] * w[i] / (SIZE as f32 * 1.5);
            }
            before = std::mem::replace(&mut now, next).2;
        }
        out.drain(..SIZE - HOP);
        out.truncate(n);
        out
    });
    Pcm { rate: p.rate, ch }
}

/// Its beats a minute, by how its onsets repeat (none: too short, or nothing repeats).
pub fn tempo(p: &Pcm) -> Option<f64> {
    let x = mono(p);
    let hop = p.rate as usize / 100;
    let count = x.len().checked_div(hop)?.min(18_000);
    if count < 400 {
        return None;
    }
    let s = spectra(&x[..count * hop], 1024, count);
    let mut rise: Vec<f32> = vec![0.0; count];
    for k in 1..count {
        rise[k] = s[k].iter().zip(&s[k - 1]).map(|(a, b)| ((1.0 + 1000.0 * a).ln() - (1.0 + 1000.0 * b).ln()).max(0.0)).sum();
    }
    // (less what it is on the whole round there)
    let flat: Vec<f32> = (0..count)
        .map(|k| {
            let r = &rise[k.saturating_sub(50)..(k + 50).min(count)];
            rise[k] - r.iter().sum::<f32>() / r.len() as f32
        })
        .map(|v| v.max(0.0))
        .collect();
    let like = |lag: f64| -> f64 {
        let (n, t) = (lag as usize, (lag - lag.floor()) as f32);
        (0..count - n - 1).map(|k| f64::from(flat[k] * (flat[k + n] * (1.0 - t) + flat[k + n + 1] * t))).sum::<f64>() / (count - n - 1) as f64
    };
    let all = flat.iter().map(|v| f64::from(v * v)).sum::<f64>() / count as f64;
    let mut best = (0.0, 0.0);
    let mut bpm = 50.0;
    while bpm <= 210.0 {
        let lag = 6000.0 / bpm;
        // (where every second and fourth beat agrees too; people beat time near 120)
        let score = (like(lag) + 0.5 * like(lag * 2.0) + if lag * 4.0 < count as f64 / 2.0 { 0.25 * like(lag * 4.0) } else { 0.0 }) * (-0.5 * ((bpm / 120.0f64).log2() / 0.9).powi(2)).exp();
        if score > best.0 {
            best = (score, bpm);
        }
        bpm += 0.25;
    }
    (all > 0.0 && best.0 > 0.15 * all).then_some(best.1)
}

/// A Butterworth filter of `order` 2, 4 or 8 as its sections: what is above (or under) `freq` goes.
pub fn sections(order: usize) -> Vec<f64> {
    (0..order / 2).map(|k| 1.0 / (2.0 * (PI * (2 * k + 1) as f64 / (2 * order) as f64).cos())).collect()
}

/// The parts of a sound a filter lets through.
#[derive(Clone, Copy, PartialEq)]
pub enum Pass {
    Low,
    High,
    Band,
    /// All but round the frequency.
    Notch,
}

pub fn pass(p: &mut Pcm, kind: Pass, freq: f64, qs: &[f64]) {
    let w = 2.0 * PI * freq.clamp(1.0, f64::from(p.rate) * 0.499) / f64::from(p.rate);
    let (sn, c) = w.sin_cos();
    for ch in &mut p.ch {
        let mut x: Vec<f64> = ch.iter().map(|v| f64::from(*v)).collect();
        for q in qs {
            let al = sn / (2.0 * q.max(0.01));
            let b = match kind {
                Pass::Low => [(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0],
                Pass::High => [(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0],
                Pass::Band => [al, 0.0, -al],
                Pass::Notch => [1.0, -2.0 * c, 1.0],
            };
            let n = 1.0 + al;
            filter(&mut x, b.map(|v| v / n), [-2.0 * c / n, (1.0 - al) / n]);
        }
        ch.iter_mut().zip(x).for_each(|(v, x)| *v = x as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, hz: f64, seconds: f64, loud: f64) -> Pcm {
        Pcm { rate, ch: vec![(0..(seconds * f64::from(rate)) as usize).map(|i| (loud * (2.0 * PI * hz * i as f64 / f64::from(rate)).sin()) as f32).collect()] }
    }
    /// The loudest frequency.
    fn tone(p: &Pcm) -> f64 {
        let s = &spectra(&p.ch[0], 16384, 3)[1];
        let k = (1..s.len()).max_by(|a, b| s[*a].total_cmp(&s[*b])).unwrap();
        k as f64 * f64::from(p.rate) / 16384.0
    }

    #[test]
    fn loudness_is_bs_1770s() {
        // (a full sine of 997 Hz in one channel is −3.01 LKFS)
        for rate in [48000, 44100] {
            let l = loudness(&sine(rate, 997.0, 5.0, 1.0)).unwrap();
            assert!((l + 3.01).abs() < 0.03, "{rate}: {l}");
        }
        let one = sine(48000, 997.0, 5.0, 0.1);
        let both = Pcm { rate: 48000, ch: vec![one.ch[0].clone(), one.ch[0].clone()] };
        assert!((loudness(&both).unwrap() + 20.0).abs() < 0.05);
        // (silence round it does not count)
        let mut gap = both.clone();
        gap.ch.iter_mut().for_each(|c| c.resize(48000 * 20, 0.0));
        assert!((loudness(&gap).unwrap() - loudness(&both).unwrap()).abs() < 0.2);
        assert!(loudness(&Pcm { rate: 48000, ch: vec![vec![0.0; 96000]] }).is_none());
        let mut p = both.clone();
        assert!(normalize(&mut p, -14.0, -1.0));
        assert!((loudness(&p).unwrap() + 14.0).abs() < 0.05 && true_peak(&p) < 0.9);
        // (louder than it can be: held under the ceiling)
        let mut p = both;
        normalize(&mut p, -1.0, -1.0);
        assert!(true_peak(&p) <= 10f32.powf(-1.0 / 20.0) + 0.01, "{}", true_peak(&p));
    }

    #[test]
    fn rate_speed_and_pitch() {
        let p = sine(44100, 440.0, 2.0, 0.5);
        let r = resample(&p, 48000);
        assert_eq!((r.rate, r.len()), (48000, 96000));
        let want = sine(48000, 440.0, 2.0, 0.5);
        let off = (1000..95000).map(|i| (r.ch[0][i] - want.ch[0][i]).abs()).fold(0f32, f32::max);
        assert!(off < 1e-3, "{off}");
        // (what the new rate cannot hold is gone)
        let low = resample(&sine(48000, 8600.0, 1.0, 1.0), 16000);
        assert!(low.ch[0][1000..15000].iter().all(|v| v.abs() < 1e-3));
        for speed in [0.5, 1.5] {
            let s = stretch(&p, speed);
            assert!((s.len() as f64 - 88200.0 / speed).abs() < 2.0 && (tone(&s) - 440.0).abs() < 4.0, "{speed}: {}", tone(&s));
            let level = s.ch[0][20000..40000].iter().map(|v| v * v).sum::<f32>() / 20000.0;
            assert!((level - 0.125).abs() < 0.01, "{level}");
        }
        assert!((tone(&faster(&p, 2.0)) - 880.0).abs() < 4.0);
        let up = pitch(&p, 7.0);
        assert!(up.len() == p.len() && (tone(&up) - 659.25).abs() < 4.0, "{}", tone(&up));
    }

    #[test]
    fn silence_goes() {
        let mut c = vec![0f32; 8000];
        for (a, b) in [(8000, 16000), (24000, 28000), (28400, 32000)] {
            c.resize(a, 0.0);
            c.extend((a..b).map(|i| (i as f32 * 0.3).sin() * 0.5));
        }
        c.resize(48000, 0.0);
        let p = Pcm { rate: 16000, ch: vec![c] };
        assert_eq!(loud(&p, -40.0).len(), 3);
        assert_eq!(trimmed(&p, -40.0, 0.0, None).len(), 24000);
        assert_eq!(trimmed(&p, -40.0, 0.1, Some(0.2)).len(), 24000 + 3200 - 8000 + 3200);
        assert_eq!(split(&p, -40.0, 0.2, 0.1).iter().map(Pcm::len).collect::<Vec<_>>(), [11200, 11200]);
        assert_eq!(split(&p, -40.0, 0.01, 0.1).len(), 3);
        assert!(split(&Pcm { rate: 16000, ch: vec![vec![0.0; 100]] }, -40.0, 0.2, 0.1).is_empty());
    }

    #[test]
    fn noise_filters_and_beats() {
        let mut seed = 7u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 32768.0 - 1.0
        };
        // (a tone that comes and goes over hiss)
        let p = Pcm { rate: 16000, ch: vec![(0..64000).map(|i| noise() * 0.02 + if i / 16000 % 2 == 1 { (i as f32 * 0.2).sin() * 0.3 } else { 0.0 }).collect()] };
        let d = denoise(&p, 24.0);
        let level = |p: &Pcm, a: usize, b: usize| (p.ch[0][a..b].iter().map(|v| v * v).sum::<f32>() / (b - a) as f32).sqrt();
        assert_eq!(d.len(), p.len());
        assert!(level(&d, 36000, 44000) < level(&p, 36000, 44000) * 0.2, "{} {}", level(&d, 36000, 44000), level(&p, 36000, 44000));
        assert!((level(&d, 20000, 28000) / level(&p, 20000, 28000) - 1.0).abs() < 0.05);
        let rms = |kind: Pass, hz: f64, order: usize| {
            let mut s = sine(48000, hz, 1.0, 1.0);
            pass(&mut s, kind, 1000.0, &sections(order));
            level(&s, 24000, 48000) / 0.7071
        };
        assert!((rms(Pass::Low, 1000.0, 4) - 0.7071).abs() < 0.01 && rms(Pass::Low, 4000.0, 4) < 0.005 && rms(Pass::Low, 100.0, 4) > 0.99);
        assert!(rms(Pass::High, 250.0, 2) < 0.07 && rms(Pass::High, 8000.0, 2) > 0.98);
        let click = Pcm {
            rate: 22050,
            ch: vec![
                (0..22050 * 12)
                    .map(|i| {
                        let t = i % (22050 * 60 / 128);
                        if t < 600 { noise() * (1.0 - t as f32 / 600.0) } else { 0.0 }
                    })
                    .collect(),
            ],
        };
        assert!(tempo(&click).is_some_and(|b| (b - 128.0).abs() < 1.5), "{:?}", tempo(&click));
        let mut p = sine(8000, 100.0, 1.0, 2.0);
        limit(&mut p, 0.5);
        assert!(peak(&p) <= 0.5 && level(&p, 2000, 6000) > 0.3);
    }
}
