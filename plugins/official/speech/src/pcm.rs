//! Sound as mono fp32 samples: other rates (torchaudio's resampler), silence found and cut out (pydub's rules, on 16-bit samples
//! and whole milliseconds, which OmniVoice's own code uses), fades, WAV.

/// Raw fp32 samples.
pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// torchaudio.functional.resample (Hann-windowed sinc, 6 zero crossings, roll-off 0.99), in fp32 as there.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    resampled(x, from, to, false)
}

/// torchaudio.transforms.Resample: the same filter, worked out in fp64.
pub fn resample_kept(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    resampled(x, from, to, true)
}

fn resampled(x: &[f32], from: u32, to: u32, fine: bool) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let gcd = |mut a: u32, mut b: u32| {
        while b > 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let g = gcd(from, to);
    let (o, n) = ((from / g) as usize, (to / g) as usize);
    // (rates with next to nothing in common: a table of every old sample for every new one would take gigabytes, 12 of them for 191999 Hz)
    if n * o > 1 << 22 {
        return narrow(x, o, n, fine);
    }
    const LOBES: f64 = 6.0;
    let base = o.min(n) as f64 * 0.99;
    let width = (LOBES * o as f64 / base).ceil() as usize;
    let taps = 2 * width + o;
    let mut kernel = vec![0f32; n * taps];
    const PI: f32 = std::f32::consts::PI;
    // (in fp64 and rounded once: the fp32 functions of C libraries differ, and a plugin has another)
    let one = |t: f32| {
        let w = f64::from(t * PI / LOBES as f32 / 2.0).cos() as f32;
        let t = t * PI;
        let k = if t == 0.0 { 1.0 } else { f64::from(t).sin() as f32 / t };
        k * (w * w * (base / o as f64) as f32)
    };
    // (most places lie outside of the window)
    let ends = [one(-LOBES as f32), one(LOBES as f32)];
    for p in 0..n {
        for i in 0..taps {
            if fine {
                // (the place among the new samples is fp32 there too)
                let t = (-(p as f32) / n as f32) as f64 + (i as f64 - width as f64) / o as f64;
                let t = (t * base).clamp(-LOBES, LOBES);
                let w = (t * std::f64::consts::PI / LOBES / 2.0).cos();
                let t = t * std::f64::consts::PI;
                kernel[p * taps + i] = (if t == 0.0 { 1.0 } else { t.sin() / t } * (w * w * (base / o as f64))) as f32;
                continue;
            }
            let t = (-(p as f32) / n as f32 + (i as f32 - width as f32) / o as f32) * base as f32;
            kernel[p * taps + i] = if t <= -LOBES as f32 { ends[0] } else if t >= LOBES as f32 { ends[1] } else { one(t) };
        }
    }
    let len = (n * x.len()).div_ceil(o);
    (0..len)
        .map(|j| {
            let (at, k) = ((j / n * o) as isize - width as isize, &kernel[j % n * taps..][..taps]);
            let (a, b) = ((-at).clamp(0, taps as isize) as usize, (x.len() as isize - at).clamp(0, taps as isize) as usize);
            (a..b).map(|i| k[i] as f64 * x[(at + i as isize) as usize] as f64).sum::<f64>() as f32
        })
        .collect()
}

/// Samples of one rate as they come -> those at another, the same as of the whole sound at once.
pub struct Stream {
    from: u32,
    to: u32,
    /// what is still needed, from sample `at` on (a whole number of the resampler's groups)
    held: Vec<f32>,
    at: usize,
    /// samples given
    out: usize,
}

impl Stream {
    pub fn new(from: u32, to: u32) -> Self {
        Stream { from, to, held: Vec::new(), at: 0, out: 0 }
    }

    pub fn push(&mut self, x: &[f32], end: bool) -> Vec<f32> {
        if self.from == self.to {
            return x.to_vec();
        }
        self.held.extend_from_slice(x);
        let g = (1..=self.from.min(self.to)).rev().find(|g| self.from % g == 0 && self.to % g == 0).unwrap_or(1);
        let (o, n) = ((self.from / g) as usize, (self.to / g) as usize);
        // (what one sample of the new sound reads on either side: `resample`'s 6 zero crossings at 0.99 of the lower rate)
        let width = (6.0 * o as f64 / (o.min(n) as f64 * 0.99)).ceil() as usize;
        let have = self.at + self.held.len();
        let upto = if end { (n * have).div_ceil(o) } else { have.saturating_sub(width) / o * n };
        if upto <= self.out {
            return Vec::new();
        }
        let first = self.at / o * n;
        let y = resample(&self.held, self.from, self.to);
        let new = y[self.out - first..(upto - first).min(y.len())].to_vec();
        self.out = upto;
        // (whole groups go that nothing to come reads)
        let gone = ((upto / n * o).saturating_sub(width) / o * o).saturating_sub(self.at);
        self.held.drain(..gone);
        self.at += gone;
        new
    }
}

/// The rates a sound may have: what is outside is a broken file, and one second of it a very long sound.
pub const RATES: std::ops::RangeInclusive<u32> = 1000..=768_000;

/// [`resampled`] by `o` to `n` with only the part of the filter that is not nothing (as good as: below 1e-20).
fn narrow(x: &[f32], o: usize, n: usize, fine: bool) -> Vec<f32> {
    use std::f64::consts::PI;
    const LOBES: f64 = 6.0;
    let base = o.min(n) as f64 * 0.99;
    let reach = LOBES * o as f64 / base;
    let len = (n * x.len()).div_ceil(o);
    // (what a phase begins at, its values)
    let mut table: Vec<Option<(isize, Vec<f32>)>> = vec![None; n.min(len)];
    (0..len)
        .map(|j| {
            let (from, k) = table[j % n].get_or_insert_with(|| {
                let p = j % n;
                let at = p as f64 * o as f64 / n as f64;
                let (a, b) = ((at - reach).ceil() as isize, (at + reach).floor() as isize);
                let one = |i: isize| -> f32 {
                    let t = if fine { (-(p as f32) / n as f32) as f64 + i as f64 / o as f64 } else { (-(p as f32) / n as f32 + i as f32 / o as f32) as f64 };
                    let t = (t * base).clamp(-LOBES, LOBES);
                    let w = (t * PI / LOBES / 2.0).cos();
                    ((if t == 0.0 { 1.0 } else { (t * PI).sin() / (t * PI) }) * w * w * (base / o as f64)) as f32
                };
                (a, (a..=b).map(one).collect())
            });
            let at = (j / n * o) as isize + *from;
            k.iter().enumerate().filter_map(|(i, k)| Some(f64::from(*k) * f64::from(*x.get(usize::try_from(at + i as isize).ok()?)?))).sum::<f64>() as f32
        })
        .collect()
}

/// numpy's sum of fp32 values: eight running sums over blocks of up to 128, the blocks added in halves.
fn pairwise(x: &[f32]) -> f32 {
    if x.len() > 128 {
        let half = x.len() / 2 / 8 * 8;
        return pairwise(&x[..half]) + pairwise(&x[half..]);
    }
    let mut r = [0f32; 8];
    let (whole, rest) = x.split_at(if x.len() < 8 { 0 } else { x.len() / 8 * 8 });
    for c in whole.chunks_exact(8) {
        r.iter_mut().zip(c).for_each(|(r, v)| *r += v);
    }
    rest.iter().fold(((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])), |s, v| s + v)
}

/// The root of the mean square, rounded as numpy does it in fp32: a gain made from it decides about samples' last bits.
pub fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (pairwise(&x.iter().map(|v| v * v).collect::<Vec<_>>()) / x.len() as f32).sqrt()
}

/// Speech faster or slower at its own pitch (WSOLA: pieces of 30 ms laid over each other by halves, each taken where it goes on best from the one before), as it comes: the
/// same samples however it is cut.
pub struct Stretch {
    speed: f64,
    /// half a piece; how far a better place is looked for on either side
    half: usize,
    reach: usize,
    /// what may still be read, from sample `at` on
    held: Vec<f32>,
    at: usize,
    /// where the last piece began; pieces laid; samples given
    last: usize,
    laid: usize,
    given: usize,
}

impl Stretch {
    /// `speed`: 2 is twice as fast.
    pub fn new(rate: u32, speed: f64) -> Self {
        Stretch { speed, half: rate as usize * 15 / 1000, reach: rate as usize / 100, held: Vec::new(), at: 0, last: 0, laid: 0, given: 0 }
    }

    pub fn push(&mut self, x: &[f32], end: bool) -> Vec<f32> {
        if self.speed == 1.0 {
            return x.to_vec();
        }
        self.held.extend_from_slice(x);
        let (h, r) = (self.half, self.reach);
        let have = self.at + self.held.len();
        let mut out = Vec::new();
        let whole = if end { (have as f64 / self.speed).round() as usize } else { usize::MAX };
        while self.given < whole {
            let want = (self.laid as f64 * h as f64 * self.speed) as usize;
            // (everything it may read has to be there: how the sound was cut must not be heard)
            if !end && have < (want + r).max(self.last) + 2 * h {
                break;
            }
            let get = |i: usize| self.held.get(i - self.at).copied().unwrap_or(0.0);
            let mut to = want;
            if self.laid > 0 {
                // what would come next if nothing were left out
                let next: Vec<f32> = (0..h).map(|i| get(self.last + h + i)).collect();
                let mut best = f32::MIN;
                for p in want.saturating_sub(r).max(self.at)..=want + r {
                    let (mut dot, mut own) = (0f32, 1e-6f32);
                    for (i, n) in next.iter().enumerate() {
                        let v = get(p + i);
                        dot += v * n;
                        own += v * v;
                    }
                    let like = dot / own.sqrt();
                    if like > best {
                        (best, to) = (like, p);
                    }
                }
                let n = h.min(whole - self.given);
                out.extend(next.iter().take(n).enumerate().map(|(i, v)| {
                    let k = 0.5 - 0.5 * f64::from(std::f32::consts::PI * (i as f32 + 0.5) / h as f32).cos() as f32;
                    v * (1.0 - k) + get(to + i) * k
                }));
                self.given += n;
            } else {
                let n = h.min(whole - self.given);
                out.extend((0..n).map(get));
                self.given += n;
            }
            self.last = to;
            self.laid += 1;
            let next = (self.laid as f64 * h as f64 * self.speed) as usize;
            let gone = (self.last + h).min(next.saturating_sub(r)).saturating_sub(self.at).min(self.held.len());
            self.held.drain(..gone);
            self.at += gone;
        }
        out
    }
}

/// What pydub does with 16-bit mono sound: positions in milliseconds, loudness of a stretch of it.
struct Cut {
    v: Vec<i16>,
    /// samples of a millisecond
    ms: usize,
}

/// Quieter than -50 dB of full scale is silence.
const SILENT: f64 = 103.6215;

impl Cut {
    fn of(x: &[f32], rate: u32) -> Self {
        Cut { v: x.iter().map(|s| (s * 32768.0).clamp(-32768.0, 32767.0) as i16).collect(), ms: rate as usize / 1000 }
    }

    /// Milliseconds, to the nearest (a half to the even one).
    fn len(&self) -> usize {
        (1000.0 * (self.v.len() as f64 / (self.ms * 1000) as f64)).round_ties_even() as usize
    }

    /// From .. to milliseconds. (Rounded up, a sound's end lies up to half a millisecond behind its last sample: silence there.)
    fn slice(&self, from: usize, to: usize) -> Vec<i16> {
        let (a, b) = (from.min(self.len()) * self.ms, to.min(self.len()) * self.ms);
        let mut v = self.v[a.min(self.v.len())..b.min(self.v.len())].to_vec();
        if !v.is_empty() {
            v.resize(b - a, 0);
        }
        v
    }

    /// Running sums of the squares: `quiet` takes the difference of two.
    fn squares(&self) -> Vec<u64> {
        let mut s = Vec::with_capacity(self.v.len() + 1);
        let mut t = 0u64;
        s.push(0);
        for v in &self.v {
            t += (*v as i64 * *v as i64) as u64;
            s.push(t);
        }
        s
    }

    fn quiet(&self, sq: &[u64], from: usize, to: usize) -> bool {
        let end = to.min(self.len()) * self.ms;
        let (a, b) = ((from.min(self.len()) * self.ms).min(self.v.len()), end.min(self.v.len()));
        // (the silence behind the last sample counts as length)
        let n = if b > a { end - a } else { 0 };
        n == 0 || (((sq[b] - sq[a]) as f64 / n as f64).sqrt() as u32) as f64 <= SILENT
    }

    /// The stretches between silences of `least` ms and more.
    fn sounding(&self, least: usize) -> Vec<(usize, usize)> {
        const STEP: usize = 10;
        let (len, sq) = (self.len(), self.squares());
        if len < least {
            return vec![(0, len)];
        }
        let last = len - least;
        let mut starts: Vec<usize> = (0..=last).step_by(STEP).collect();
        if last % STEP > 0 {
            starts.push(last);
        }
        let mut quiet = starts.into_iter().filter(|i| self.quiet(&sq, *i, i + least));
        let Some(mut prev) = quiet.next() else { return vec![(0, len)] };
        let mut silences = Vec::new();
        let mut from = prev;
        for i in quiet {
            if i != prev + STEP && i > prev + least {
                silences.push((from, prev + least));
                from = i;
            }
            prev = i;
        }
        silences.push((from, prev + least));
        if silences[0] == (0, len) {
            return vec![];
        }
        let mut out = Vec::new();
        let mut end = 0;
        for (a, b) in silences {
            out.push((end, a));
            end = b;
        }
        if end != len {
            out.push((end, len));
        }
        if out[0] == (0, 0) {
            out.remove(0);
        }
        out
    }

    /// Milliseconds of silence in front.
    fn lead(&self) -> usize {
        // (a second of it at a time: a sound rarely begins with more silence than that)
        let len = self.len();
        let mut t = 0;
        while t < len {
            let from = (t * self.ms).min(self.v.len());
            let part = Cut { v: self.v[from..(from + 1000 * self.ms).min(self.v.len())].to_vec(), ms: self.ms };
            if part.v.is_empty() {
                return len;
            }
            let sq = part.squares();
            for i in (0..1000).step_by(10) {
                if t + i >= len {
                    return len;
                }
                // (what lies behind the last sample counts as length: as `quiet` has it of the whole)
                let end = (t + i + 10).min(len) * self.ms - from;
                let (a, b) = ((i * self.ms).min(part.v.len()), end.min(part.v.len()));
                let n = if b > a { end - a } else { 0 };
                if n > 0 && (((sq[b] - sq[a]) as f64 / n as f64).sqrt() as u32) as f64 > SILENT {
                    return t + i;
                }
            }
            t += 1000;
        }
        len
    }
}

/// Silences inside longer than `mid` ms cut down to that, and those at the ends to `lead` and `trail` ms.
pub fn cut_silence(x: &[f32], rate: u32, mid: usize, lead: usize, trail: usize) -> Vec<f32> {
    let mut c = Cut::of(x, rate);
    let len = c.len() as i64;
    let mut parts: Vec<(i64, i64)> = c.sounding(mid).into_iter().map(|(a, b)| (a as i64 - mid as i64, b as i64 + mid as i64)).collect();
    for i in 1..parts.len() {
        if parts[i].0 < parts[i - 1].1 {
            let half = (parts[i].0 + parts[i - 1].1).div_euclid(2);
            (parts[i - 1].1, parts[i].0) = (half, half);
        }
    }
    c.v = parts.into_iter().flat_map(|(a, b)| c.slice(a.max(0) as usize, b.clamp(0, len) as usize)).collect();
    for keep in [lead, trail] {
        let at = c.lead().saturating_sub(keep);
        c.v = c.slice(at, usize::MAX);
        c.v.reverse();
    }
    c.v.into_iter().map(|v| v as f32 / 32768.0).collect()
}

/// numpy.linspace(0, 1, n) in fp32.
fn ramp(n: usize) -> impl Iterator<Item = f32> {
    let step = if n > 1 { 1.0 / (n - 1) as f64 } else { 0.0 };
    (0..n).map(move |i| if n > 1 && i + 1 == n { 1.0 } else { (i as f64 * step) as f32 })
}

/// numpy.linspace(1, 0, n) in fp32.
fn slope(n: usize) -> impl Iterator<Item = f32> {
    let step = if n > 1 { -1.0 / (n - 1) as f64 } else { 0.0 };
    (0..n).map(move |i| if n > 1 && i + 1 == n { 0.0 } else { (i as f64 * step + 1.0) as f32 })
}

/// Pieces of speech one after the other, 0.3 s from each to the next: a third of it fading out, a third silent, a third fading in.
pub fn join(parts: Vec<Vec<f32>>, rate: u32) -> Vec<f32> {
    let n = (0.3 * rate as f64) as usize / 3;
    let mut parts = parts.into_iter();
    let mut out = parts.next().unwrap_or_default();
    for mut p in parts {
        let (a, b) = (n.min(out.len()), n.min(p.len()));
        let at = out.len() - a;
        out[at..].iter_mut().zip(slope(a)).for_each(|(v, k)| *v *= k);
        p[..b].iter_mut().zip(ramp(b)).for_each(|(v, k)| *v *= k);
        out.resize(out.len() + n, 0.0);
        out.append(&mut p);
    }
    out
}

/// Both ends faded over `fade` seconds, with `pad` seconds of silence around them.
pub fn fade_and_pad(mut x: Vec<f32>, rate: u32, fade: f64, pad: f64) -> Vec<f32> {
    if x.is_empty() {
        return x;
    }
    let (len, pad) = (x.len(), (pad * rate as f64) as usize);
    let k = ((fade * rate as f64) as usize).min(len / 2);
    x[..k].iter_mut().zip(ramp(k)).for_each(|(v, f)| *v *= f);
    x[len - k..].iter_mut().zip(slope(k)).for_each(|(v, f)| *v *= f);
    let mut out = vec![0.0; pad];
    out.append(&mut x);
    out.resize(out.len() + pad, 0.0);
    out
}

/// How loud a sound is (ITU-R BS.1770-4, LUFS), as torchaudio.functional.loudness has it for one channel. None: too short, or silence.
pub fn loudness(x: &[f32], rate: u32) -> Option<f64> {
    // (two filters: what a head does to a sound, and nothing below 38 Hz; what they give is cut at full scale there)
    let pass = |x: Vec<f32>, b: [f64; 3], a: [f64; 3]| -> Vec<f32> {
        let (mut x1, mut x2, mut y1, mut y2) = (0f32, 0f32, 0f32, 0f32);
        let [b0, b1, b2, a1, a2] = [b[0] / a[0], b[1] / a[0], b[2] / a[0], a[1] / a[0], a[2] / a[0]].map(|v| v as f32);
        x.into_iter()
            .map(|v| {
                let y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                (x2, x1, y2, y1) = (x1, v, y1, y);
                y.clamp(-1.0, 1.0)
            })
            .collect()
    };
    let turn = |f: f64, q: f64| {
        let w = std::f64::consts::TAU * f / f64::from(rate);
        (w.cos(), w.sin() / 2.0 / q)
    };
    let (c, al) = turn(1500.0, std::f64::consts::FRAC_1_SQRT_2);
    let g = 10f64.powf(4.0 / 40.0);
    let (t1, t2, t3) = (2.0 * g.sqrt() * al, (g - 1.0) * c, (g + 1.0) * c);
    let y = pass(x.to_vec(), [g * (g + 1.0 + t2 + t1), -2.0 * g * (g - 1.0 + t3), g * (g + 1.0 + t2 - t1)], [g + 1.0 - t2 + t1, 2.0 * (g - 1.0 - t3), g + 1.0 - t2 - t1]);
    let (c, al) = turn(38.0, 0.5);
    let y = pass(y, [(1.0 + c) / 2.0, -1.0 - c, (1.0 + c) / 2.0], [1.0 + al, -2.0 * c, 1.0 - al]);
    // blocks of 0.4 s, a quarter from one to the next: the mean of those that are not silence, then of those not 10 dB below that
    let (n, step) = ((0.4 * f64::from(rate)).round() as usize, (0.1 * f64::from(rate)).round() as usize);
    let blocks: Vec<f64> = (0..).map(|k| k * step).take_while(|i| i + n <= y.len()).map(|i| y[i..i + n].iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / n as f64).collect();
    let level = |e: f64| -0.691 + 10.0 * e.log10();
    let over = |least: f64| {
        let (s, n) = blocks.iter().filter(|e| level(**e) > least).fold((0.0, 0usize), |a, e| (a.0 + e, a.1 + 1));
        (n > 0).then(|| level(s / n as f64))
    };
    over((over(-70.0)? - 10.0).max(-70.0))
}

/// One of the pieces of `fade_and_pad(join(..))` by itself, as it comes: `first`, `last` of them.
pub fn joined(mut x: Vec<f32>, rate: u32, first: bool, last: bool, fade: f64, pad: f64) -> Vec<f32> {
    let n = (0.3 * rate as f64) as usize / 3;
    let ends = ((fade * rate as f64) as usize).min(x.len() / 2);
    let around = (pad * rate as f64) as usize;
    let (a, b) = (if first { ends } else { n.min(x.len()) }, if last { ends } else { n.min(x.len()) });
    x[..a].iter_mut().zip(ramp(a)).for_each(|(v, k)| *v *= k);
    let at = x.len() - b;
    x[at..].iter_mut().zip(slope(b)).for_each(|(v, k)| *v *= k);
    let mut out = vec![0.0; if first { around } else { n }];
    out.append(&mut x);
    if last {
        out.resize(out.len() + around, 0.0);
    }
    out
}

/// 16-bit samples, little-endian.
pub fn s16(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| ((v * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()).collect()
}

/// A mono 16-bit WAV file.
pub fn wav(x: &[f32], rate: u32) -> Vec<u8> {
    wav_of(x, rate, 1)
}

/// ... of so many channels, a value of each in turn.
pub fn wav_of(x: &[f32], rate: u32, channels: u16) -> Vec<u8> {
    let data = s16(x);
    let mut o = Vec::with_capacity(44 + data.len());
    o.extend(b"RIFF");
    o.extend((36 + data.len() as u32).to_le_bytes());
    o.extend(b"WAVEfmt ");
    o.extend(16u32.to_le_bytes());
    for v in [1, channels] {
        o.extend(v.to_le_bytes());
    }
    o.extend(rate.to_le_bytes());
    o.extend((rate * 2 * u32::from(channels)).to_le_bytes());
    for v in [2 * channels, 16] {
        o.extend(v.to_le_bytes());
    }
    o.extend(b"data");
    o.extend((data.len() as u32).to_le_bytes());
    o.extend(data);
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The silence in front as `quiet` has it of the whole sound, for sounds that begin anywhere, end anywhere, or are none.
    #[test]
    fn the_lead_is_looked_for_a_second_at_a_time() {
        for ms in [1usize, 24, 48] {
            for (silent, sounding) in [(0, 5), (3, 1), (990, 20), (1000, 3), (1004, 2), (2503, 700), (1500, 0), (0, 0), (9, 0), (2000, 0)] {
                for more in [0, 1, ms / 2] {
                    let mut v = vec![40i16; silent * ms + more];
                    v.extend(vec![9000i16; sounding * ms]);
                    let c = Cut { v, ms };
                    let (len, sq) = (c.len(), c.squares());
                    let want = (0..len).step_by(10).find(|t| !c.quiet(&sq, *t, t + 10)).unwrap_or(len);
                    assert_eq!(c.lead(), want, "{ms} {silent} {sounding} {more}");
                }
            }
        }
    }

    #[test]
    fn a_wave_file() {
        let w = wav_of(&[0.5, -0.5], 8000, 2);
        assert_eq!((w.len(), u16::from_le_bytes([w[22], w[23]])), (48, 2));
    }

    /// Two rates with nothing in common (a WAV may say 44101 Hz, another 191999): the table of the plain way is 2.8 and 12 GB.
    #[test]
    fn odd_rates_take_no_gigabytes() {
        let x: Vec<f32> = (0..4410).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        for fine in [false, true] {
            let (a, b) = (resampled(&x, 44_100, 16_000, fine), narrow(&x, 441, 160, fine));
            let far = a.iter().zip(&b).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(a.len() == b.len() && far < 1e-6, "{far}");
        }
        for rate in [44_101u32, 191_999, 767_999, 1_001] {
            let hz = 440f32.min(rate as f32 / 10.0);
            let x: Vec<f32> = (0..rate as usize / 10).map(|i| (i as f32 / rate as f32 * hz * std::f32::consts::TAU).sin() * 0.5).collect();
            let y = resample(&x, rate, 16_000);
            assert_eq!(y.len(), (x.len() * 16_000).div_ceil(rate as usize));
            // (the tone it stays, away from its ends)
            let off = y.iter().enumerate().skip(200).take(1000).fold(0f32, |m, (i, v)| m.max((v - (i as f32 / 16_000.0 * hz * std::f32::consts::TAU).sin() * 0.5).abs()));
            assert!(off < 0.01, "{rate}: {off}");
        }
    }

    #[test]
    fn a_sound_is_stretched_at_its_pitch() {
        let rate = 24_000;
        let x: Vec<f32> = (0..rate * 2).map(|i| 0.5 * (i as f32 * 220.0 * std::f32::consts::TAU / rate as f32).sin()).collect();
        let turns = |x: &[f32]| x.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count() as f64 / (x.len() as f64 / rate as f64);
        for speed in [0.5, 0.8, 1.25, 2.0, 3.3] {
            let y = Stretch::new(rate as u32, speed).push(&x, true);
            assert_eq!(y.len(), (x.len() as f64 / speed).round() as usize);
            // (the same tone, without a gap or a jump)
            assert!((turns(&y) - 220.0).abs() < 4.0, "{speed}: {}", turns(&y));
            assert!(y.windows(2).all(|w| (w[1] - w[0]).abs() < 0.06), "{speed}");
            assert!((rms(&y) - rms(&x)).abs() < 0.02, "{speed}: {}", rms(&y));
            // cut in any way: the same samples
            for by in [1usize, 997, 6000] {
                if by == 1 && speed != 2.0 {
                    continue;
                }
                let part = if by == 1 { &x[..9000] } else { &x[..] };
                let whole = Stretch::new(rate as u32, speed).push(part, true);
                let mut s = Stretch::new(rate as u32, speed);
                let mut z = Vec::new();
                for c in part.chunks(by) {
                    z.extend(s.push(c, false));
                }
                z.extend(s.push(&[], true));
                assert!(z == whole, "{speed} by {by}: {} of {}", z.len(), whole.len());
            }
        }
        assert_eq!(Stretch::new(24_000, 1.0).push(&x[..10], false), x[..10]);
        assert!(Stretch::new(24_000, 1.5).push(&[], true).is_empty());
    }

    #[test]
    fn pieces_joined_one_by_one_are_the_same() {
        let tone = |n: usize| (0..n).map(|i| 0.5 * (i as f32 * 0.05).sin()).collect::<Vec<f32>>();
        for parts in [vec![tone(30_000)], vec![tone(9_000), tone(24_000), tone(5_000)]] {
            let last = parts.len() - 1;
            let one: Vec<f32> = parts.iter().enumerate().flat_map(|(k, p)| joined(p.clone(), 24_000, k == 0, k == last, 0.1, 0.1)).collect();
            assert!(one == fade_and_pad(join(parts, 24_000), 24_000, 0.1, 0.1));
        }
    }

    /// Against torchaudio.functional.loudness (2.11) on these very samples.
    #[test]
    fn loudness_of_a_sound() {
        let x = |rate: usize, n: usize| (0..n).map(|i| ((i * 7919 % 1009) as f32 / 1009.0 - 0.5) * 0.4 * if i / rate % 2 == 0 { 1.0 } else { 0.02 } + 0.2 * (i as f32 * 0.07).sin()).collect::<Vec<f32>>();
        for (rate, n, want) in LOUD {
            let got = loudness(&x(*rate, *n), *rate as u32).unwrap();
            assert!((got - want).abs() < 0.002, "{rate}: {got} {want}");
        }
        assert!(loudness(&[0.0; 16_000], 16_000).is_none() && loudness(&[0.5; 100], 16_000).is_none());
    }
    const LOUD: &[(usize, usize, f64)] = &[(16_000, 52_000, -14.929_178), (48_000, 100_000, -15.036_423)];
}
