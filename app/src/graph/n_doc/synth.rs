//! A plain synthesizer for MIDI: a voice for each of General MIDI's sixteen families (sums of overtones that die away at
//! their own pace, bells and electric pianos by frequency modulation), drums of tuned knocks and noise, and a small room.

use std::f32::consts::TAU;

use super::super::n_media::Pcm;
use crate::mesh::midi::{DRUMS, Midi, Note};
use crate::mesh::raster;

struct Voice {
    /// How strong each overtone is, from the first.
    tones: &'static [f32],
    /// Seconds: to full strength, to a third of it (0: it holds), after the key is let go.
    rise: f32,
    fall: f32,
    end: f32,
    /// How much faster the higher overtones die.
    dull: f32,
    /// How far a second oscillator at `ratio` times the pitch bends the first, and dies with it.
    bend: f32,
    ratio: f32,
    /// Slow swinging of the pitch, in half tones.
    sway: f32,
    /// Two of it, this many half tones apart.
    wide: f32,
    breath: f32,
}

const fn voice(tones: &'static [f32], rise: f32, fall: f32, end: f32) -> Voice {
    Voice { tones, rise, fall, end, dull: 0.35, bend: 0.0, ratio: 1.0, sway: 0.0, wide: 0.0, breath: 0.0 }
}

const PLUCKED: &[f32] = &[1.0, 0.55, 0.38, 0.22, 0.14, 0.1, 0.06, 0.04];
const BOWED: &[f32] = &[1.0, 0.6, 0.45, 0.35, 0.22, 0.18, 0.12, 0.1, 0.07, 0.05];
const HORN: &[f32] = &[0.8, 1.0, 0.85, 0.6, 0.45, 0.3, 0.2, 0.12, 0.08];
const REED: &[f32] = &[1.0, 0.15, 0.7, 0.12, 0.45, 0.1, 0.25, 0.06, 0.12];
const SAW: &[f32] = &[1.0, 0.5, 0.33, 0.25, 0.2, 0.166, 0.142, 0.125, 0.11, 0.1, 0.09, 0.083];

/// By family (General MIDI's programs, eight each).
const VOICES: [Voice; 16] = [
    Voice { dull: 0.55, wide: 0.03, ..voice(PLUCKED, 0.003, 1.6, 0.18) },
    Voice { bend: 1.6, ratio: 3.5, ..voice(&[1.0], 0.001, 0.7, 0.5) },
    Voice { sway: 0.05, ..voice(&[1.0, 0.8, 0.5, 0.35, 0.05, 0.25, 0.0, 0.2], 0.01, 0.0, 0.06) },
    Voice { dull: 0.7, ..voice(PLUCKED, 0.002, 0.7, 0.12) },
    Voice { dull: 0.9, ..voice(&[1.0, 0.7, 0.3, 0.15, 0.06], 0.004, 1.0, 0.08) },
    Voice { dull: 0.0, sway: 0.12, ..voice(BOWED, 0.07, 0.0, 0.15) },
    Voice { dull: 0.0, sway: 0.08, wide: 0.12, ..voice(BOWED, 0.12, 0.0, 0.3) },
    Voice { dull: 0.0, sway: 0.05, ..voice(HORN, 0.035, 0.0, 0.1) },
    Voice { dull: 0.0, sway: 0.08, breath: 0.01, ..voice(REED, 0.03, 0.0, 0.08) },
    Voice { dull: 0.0, sway: 0.15, breath: 0.03, ..voice(&[1.0, 0.2, 0.08, 0.02], 0.045, 0.0, 0.1) },
    Voice { dull: 0.0, wide: 0.08, ..voice(SAW, 0.005, 0.0, 0.08) },
    Voice { dull: 0.0, wide: 0.15, sway: 0.05, ..voice(&[1.0, 0.45, 0.25, 0.12, 0.06], 0.3, 0.0, 0.8) },
    Voice { bend: 0.8, ratio: 1.41, wide: 0.1, ..voice(&[1.0, 0.4, 0.2], 0.1, 2.0, 0.8) },
    Voice { dull: 0.8, ..voice(PLUCKED, 0.002, 0.45, 0.15) },
    Voice { bend: 2.4, ratio: 1.41, ..voice(&[1.0], 0.001, 0.35, 0.3) },
    Voice { bend: 3.0, ratio: 0.51, breath: 0.2, ..voice(&[1.0], 0.02, 0.6, 0.4) },
];

fn wave(t: &[f32], turns: f32) -> f32 {
    let x = (turns - turns.floor()) * (t.len() - 1) as f32;
    let i = x as usize;
    t[i] + (t[(i + 1).min(t.len() - 1)] - t[i]) * (x - i as f32)
}

/// Noise that is the same every time.
struct Hiss(u32);
impl Hiss {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// The tune as sound, in stereo. `room`: how much of a room there is round it, 0–1.
pub fn play(m: &Midi, rate: u32, room: f32) -> Pcm {
    let r = rate as f32;
    let len = ((m.notes.iter().map(|n| n.end + 1.2).fold(m.length, f64::max) + f64::from(room) * 1.5) * f64::from(rate)) as usize;
    let table: Vec<f32> = (0..=4096).map(|i| (i as f32 / 4096.0 * TAU).sin()).collect();
    // (some notes a turn, and each turn its own stretch of time: what they reach is short, as notes are by their start)
    const RUN: usize = 64;
    let parts = raster::each(m.notes.len().div_ceil(RUN), |k| {
        let notes = &m.notes[k * RUN..((k + 1) * RUN).min(m.notes.len())];
        let from = (notes[0].start * f64::from(rate)) as usize;
        let to = notes.iter().map(|n| ((n.end + 1.2) * f64::from(rate)) as usize).max().unwrap_or(from).min(len).max(from);
        let mut out = [vec![0f32; to - from], vec![0f32; to - from]];
        for (i, n) in notes.iter().enumerate() {
            let at = (n.start * f64::from(rate)) as usize - from;
            let one = if n.channel == DRUMS { drum(n, r, &table, (k * RUN + i) as u32) } else { tone(m, n, r, &table, (k * RUN + i) as u32) };
            // (pan of equal power)
            let a = (n.pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
            for (o, k) in out.iter_mut().zip([a.cos(), a.sin()]) {
                o[at.min(to - from)..].iter_mut().zip(&one).for_each(|(o, v)| *o += v * k);
            }
        }
        (from, out)
    });
    let mut ch = vec![vec![0f32; len]; 2];
    for (from, part) in parts {
        for (c, p) in ch.iter_mut().zip(part) {
            c[from..].iter_mut().zip(p).for_each(|(a, b)| *a += b);
        }
    }
    if room > 0.0 {
        reverb(&mut ch, r, room);
    }
    // (as loud as it can be without being louder than a few notes make it)
    let high = ch.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    let k = if high > 0.0 { (0.85 / high).min(0.5) } else { 1.0 };
    ch.iter_mut().flatten().for_each(|v| *v *= k);
    Pcm { rate, ch }
}

fn tone(m: &Midi, n: &Note, rate: f32, table: &[f32], seed: u32) -> Vec<f32> {
    let v = &VOICES[n.program as usize / 8 % 16];
    let hold = (n.end - n.start) as f32;
    let len = ((hold + v.end * 3.0) * rate) as usize;
    let hz = 440.0 * 2f32.powf((f32::from(n.key) - 69.0) / 12.0);
    let bends: Vec<(f32, f32)> = {
        let mine = m.bends.iter().filter(|b| b.1 == n.channel);
        let before = mine.clone().filter(|b| b.0 <= n.start).last().map(|b| (0.0, b.2));
        before.into_iter().chain(mine.filter(|b| b.0 > n.start && b.0 < n.end).map(|b| ((b.0 - n.start) as f32, b.2))).collect()
    };
    // (high notes die sooner, and have fewer overtones under half the rate)
    let short = 2f32.powf((60.0 - f32::from(n.key)) / 24.0).clamp(0.35, 2.5);
    let count = v.tones.iter().enumerate().take_while(|(i, _)| hz * (*i as f32 + 1.0) < rate * 0.45).count();
    let mut level: Vec<f32> = v.tones[..count].to_vec();
    let all: f32 = v.tones.iter().sum::<f32>().sqrt().max(1.0);
    // (soft strokes are duller)
    level.iter_mut().enumerate().for_each(|(i, l)| *l *= n.hard.clamp(0.05, 1.0).powf(0.25 * i as f32) / all);
    // (what each loses a sample)
    let less: Vec<f32> = (0..count).map(|i| if v.fall > 0.0 { (-(1.0 + v.dull * i as f32) / (v.fall * short * rate)).exp() } else { 1.0 }).collect();
    let mut bent = v.bend * n.hard.clamp(0.2, 1.0);
    let bent_less = if v.fall > 0.0 { (-2.0 / (v.fall * short * rate)).exp() } else { 1.0 };
    let gone = (-1.0 / (v.end * rate)).exp();
    let (mut phase, mut second, mut side) = (0f32, 0.37f32, 0f32);
    let (mut out, mut after, mut next, mut now) = (Vec::with_capacity(len), 1f32, 0, 0f32);
    let mut hiss = Hiss(seed.wrapping_mul(2_654_435_769) | 1);
    let mut step = hz / rate;
    for i in 0..len {
        let t = i as f32 / rate;
        // (the pitch: 32 samples at a time)
        if i % 32 == 0 {
            while next < bends.len() && bends[next].0 <= t {
                now = bends[next].1;
                next += 1;
            }
            let sway = v.sway * wave(table, 5.3 * t) * ((t - 0.25) * 3.0).clamp(0.0, 1.0);
            step = hz * 2f32.powf((now + sway) / 12.0) / rate;
        }
        side = (side + step * v.ratio).fract();
        let at = phase + if bent > 0.0 { bent * wave(table, side) / TAU } else { 0.0 };
        let mut s = 0.0;
        for (k, (l, d)) in level.iter_mut().zip(&less).enumerate() {
            let f = k as f32 + 1.0;
            s += *l * wave(table, at * f);
            if v.wide > 0.0 {
                s += *l * 0.7 * wave(table, second * f);
            }
            *l *= d;
        }
        if v.breath > 0.0 {
            s += hiss.next() * v.breath;
        }
        bent *= bent_less;
        phase = (phase + step).fract();
        second = (second + step * (1.0 + v.wide * 0.0578)).fract();
        if t > hold {
            after *= gone;
        }
        out.push(s * after * (t / v.rise).min(1.0) * n.hard.powf(1.3));
    }
    // (to nothing over its last samples)
    let end = 64.min(out.len());
    let from = out.len() - end;
    (0..end).for_each(|k| out[from + k] *= 1.0 - k as f32 / end as f32);
    out
}

fn drum(n: &Note, rate: f32, table: &[f32], seed: u32) -> Vec<f32> {
    // (seconds to a third; from which pitch to which; how much of it is noise; how bright the noise is, 0–1)
    let (fall, from, to, noise, bright) = match n.key {
        35 | 36 => (0.16, 160.0, 48.0, 0.04, 0.2),
        37 | 39 => (0.05, 900.0, 800.0, 0.8, 0.5),
        38 | 40 => (0.12, 240.0, 180.0, 0.65, 0.6),
        41 | 43 | 45 | 47 | 48 | 50 => (0.22, 90.0 + (f32::from(n.key) - 41.0) * 17.0, 70.0 + (f32::from(n.key) - 41.0) * 15.0, 0.08, 0.3),
        42 | 44 => (0.035, 0.0, 0.0, 1.0, 1.0),
        46 => (0.22, 0.0, 0.0, 1.0, 1.0),
        49 | 55 | 57 => (0.7, 0.0, 0.0, 1.0, 0.9),
        51 | 53 | 59 => (0.45, 3200.0, 3200.0, 0.5, 1.0),
        54 | 69 | 70 | 82 => (0.06, 0.0, 0.0, 1.0, 0.95),
        56 => (0.12, 800.0, 800.0, 0.02, 0.5),
        k => (0.09, 200.0 + f32::from(k % 24) * 30.0, 180.0 + f32::from(k % 24) * 30.0, 0.15, 0.6),
    };
    let len = (fall * 6.0 * rate) as usize;
    let less = (-1.0 / (fall * rate)).exp();
    let mut hiss = Hiss(seed.wrapping_mul(2_654_435_769) | 1);
    let (mut level, mut phase, mut low, mut high) = (n.hard.powf(1.3), 0f32, 0f32, 0f32);
    (0..len)
        .map(|i| {
            let t = i as f32 / rate;
            phase = (phase + (to + (from - to) * (-t * 35.0).exp()) / rate).fract();
            let x = hiss.next();
            // (dull noise: what is left of it slowly; bright: what is quick in it)
            low += (x - low) * (0.05 + bright * 0.5);
            high = low - high * (1.0 - bright) * 0.5;
            let s = wave(table, phase) * (1.0 - noise) * f32::from(u8::from(from > 0.0)) + (x * bright + high * (1.0 - bright)) * noise * 0.6;
            let v = s * level * (t * 2000.0).min(1.0);
            level *= less;
            v
        })
        .collect()
}

/// A room: eight echoes fed into each other, each a little duller every time round.
fn reverb(ch: &mut [Vec<f32>], rate: f32, much: f32) {
    const TIMES: [f32; 8] = [0.0297, 0.0371, 0.0411, 0.0437, 0.0503, 0.0571, 0.0613, 0.0677];
    let mut lines: Vec<Vec<f32>> = TIMES.iter().map(|t| vec![0.0; (t * rate) as usize + 1]).collect();
    let mut at = [0usize; 8];
    let mut soft = [0f32; 8];
    let seconds = 0.6 + 1.6 * much;
    let keep: Vec<f32> = TIMES.iter().map(|t| 10f32.powf(-3.0 * t / seconds)).collect();
    for i in 0..ch[0].len() {
        let (l, r) = (ch[0][i], ch[1][i]);
        let out: [f32; 8] = std::array::from_fn(|k| lines[k][at[k]]);
        (0..8).for_each(|k| soft[k] += (out[k] - soft[k]) * 0.6);
        let sum = soft.iter().sum::<f32>() / 4.0;
        for k in 0..8 {
            // (mirrored about their mean: nothing is lost and nothing gained, all is spread)
            lines[k][at[k]] = (soft[k] - sum) * keep[k] + if k % 2 == 0 { l } else { r } * 0.35;
            at[k] = (at[k] + 1) % lines[k].len();
        }
        ch[0][i] = l + much * (out[0] - out[2] + out[4] - out[6]) * 0.6;
        ch[1][i] = r + much * (out[1] - out[3] + out[5] - out[7]) * 0.6;
    }
}
