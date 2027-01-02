//! What was said, line by line, as one sound: the silences between the lines, the pace, the rate, and when each line begins and ends. The same samples whether the
//! lines come whole or bit by bit while they are spoken (speech.rs).

use crate::pcm::{self, Stretch};

pub struct Join {
    /// the model's rate
    rate: u32,
    to: u32,
    speed: f64,
    /// seconds of silence in front of each line; behind the last
    gaps: Vec<f64>,
    tail: f64,
    stretch: Stretch,
    flow: pcm::Stream,
    /// the line whose turn it is, and whether anything of it came
    line: usize,
    begun: bool,
    /// samples that went in, silences too
    read: usize,
    /// when each line begins and ends, seconds
    pub times: Vec<(f64, f64)>,
    pub out: Vec<f32>,
}

impl Join {
    pub fn new(rate: u32, to: Option<u32>, speed: f64, gaps: Vec<f64>, tail: f64) -> Self {
        let to = to.unwrap_or(rate);
        Join { rate, to, speed, gaps, tail, stretch: Stretch::new(rate, speed), flow: pcm::Stream::new(rate, to), line: 0, begun: false, read: 0, times: Vec::new(), out: Vec::new() }
    }

    /// The rate of what comes out.
    pub fn rate(&self) -> u32 {
        self.to
    }

    fn put(&mut self, x: &[f32], end: bool) {
        self.read += x.len();
        let y = self.stretch.push(x, end);
        self.out.extend(self.flow.push(&y, end));
    }

    /// (a silence lasts as long as was asked for, whatever the pace)
    fn rest(&mut self, seconds: f64) {
        let n = (seconds * self.speed * f64::from(self.rate)).round() as usize;
        if n > 0 {
            self.put(&vec![0.0; n], false);
        }
    }

    fn now(&self) -> f64 {
        self.read as f64 / f64::from(self.rate) / self.speed
    }

    /// More of line `k` (they come in their order), `end`: that was all of it. -> what is new of the whole sound.
    pub fn push(&mut self, x: &[f32], k: usize, end: bool) -> &[f32] {
        let from = self.out.len();
        debug_assert_eq!(k, self.line);
        if !std::mem::replace(&mut self.begun, true) {
            self.rest(self.gaps.get(k).copied().unwrap_or(0.0));
            let now = self.now();
            self.times.push((now, now));
        }
        self.put(x, false);
        if end {
            let now = self.now();
            if let Some(t) = self.times.last_mut() {
                t.1 = now;
            }
            self.line += 1;
            self.begun = false;
            if self.line == self.gaps.len() {
                self.rest(self.tail);
                self.put(&[], true);
            }
        }
        &self.out[from..]
    }

    /// Whether every line is there.
    pub fn whole(&self) -> bool {
        self.line == self.gaps.len()
    }
}

/// Lines with their times as subtitles (SubRip).
pub fn srt(lines: &[(f64, f64, String)]) -> String {
    let at = |t: f64| {
        let ms = (t.max(0.0) * 1000.0).round() as u64;
        format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
    };
    lines.iter().filter(|l| !l.2.trim().is_empty()).enumerate().map(|(i, (a, b, t))| format!("{}\n{} --> {}\n{}\n\n", i + 1, at(*a), at(*b), t.trim().replace("\n\n", "\n"))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_one_sound_however_they_come() {
        let tone = |n: usize, f: f32| (0..n).map(|i| 0.5 * (i as f32 * f).sin()).collect::<Vec<f32>>();
        let lines = [tone(24_000, 0.05), tone(9_600, 0.02), tone(31_000, 0.04)];
        // (one line, nothing asked for: the samples as they are)
        let mut j = Join::new(24_000, None, 1.0, vec![0.0], 0.0);
        assert_eq!(j.push(&lines[0], 0, true), &lines[0][..]);
        assert!(j.whole() && j.times == [(0.0, 1.0)]);
        // silences between, before and behind
        let gaps = vec![0.5, 0.25, 1.0];
        let whole = |speed: f64, to: Option<u32>| {
            let mut j = Join::new(24_000, to, speed, gaps.clone(), 0.75);
            for (k, x) in lines.iter().enumerate() {
                j.push(x, k, true);
            }
            j
        };
        let j = whole(1.0, None);
        assert_eq!(j.out.len(), 24_000 + 9_600 + 31_000 + 60_000);
        assert!(j.out[..12_000].iter().all(|v| *v == 0.0) && j.out[12_000..36_000] == lines[0][..] && j.out[j.out.len() - 18_000..].iter().all(|v| *v == 0.0));
        assert_eq!(j.times[..2], [(0.5, 1.5), (1.75, 2.15)]);
        // faster: the lines, not the silences
        let f = whole(2.0, Some(48_000));
        assert!((f.out.len() as f64 / 48_000.0 - (64_600.0 / 48_000.0 + 2.5)).abs() < 1e-3 && f.rate() == 48_000);
        assert!((f.times[1].0 - 1.25).abs() < 1e-6 && (f.times[1].1 - 1.45).abs() < 1e-6);
        for (speed, to) in [(1.0, None), (1.3, None), (0.7, Some(16_000)), (1.0, Some(44_100))] {
            let w = whole(speed, to);
            for by in [960usize, 7_777] {
                let mut j = Join::new(24_000, to, speed, gaps.clone(), 0.75);
                let mut heard = Vec::new();
                for (k, x) in lines.iter().enumerate() {
                    for c in x.chunks(by) {
                        heard.extend_from_slice(j.push(c, k, false));
                    }
                    heard.extend_from_slice(j.push(&[], k, true));
                }
                assert!(heard == w.out && j.out == w.out && j.times == w.times, "{speed} {to:?} by {by}");
            }
        }
    }

    #[test]
    fn times_are_subtitles() {
        assert_eq!(srt(&[(0.0, 1.5, "Hello.".into()), (2.0, 3.0, " ".into()), (3661.0425, 3662.0, " a\n\nb ".into())]), "1\n00:00:00,000 --> 00:00:01,500\nHello.\n\n2\n01:01:01,043 --> 01:01:02,000\na\nb\n\n");
    }
}
