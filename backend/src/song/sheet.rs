//! From what a transcriber (SheetSage2) says to a score. It hears a recording in windows and says, as token numbers, what happens in it; here the windows are planned,
//! tokens become events (a moment and all that is said of it) and back, the events of all windows get their place in the recording, and one [`Score`] is made of them.

use super::abc::{above, sharps, spelled, Bar, Note, Score, CHORDS, TONIC_MAJOR, TONIC_MINOR, WHOLE};
use anyhow::{bail, ensure, Result};
use std::{cmp::Reverse, collections::BTreeMap, ops::Range};

/// What every window's tokens begin with: the start, six tasks, "out".
pub const TASKS: [u32; 8] = [1, 4, 5, 6, 7, 9, 11, 3];
pub const WINDOW: f64 = 300.0; // seconds
pub const CONTEXT: usize = 5120; // tokens
pub const SECTIONS: [&str; 23] = [
    "silence", "intro", "outro", "verse", "chorus", "bridge", "pre-chorus", "post-chorus", "interlude", "fade-out", "loop", "rap", "preshot", "irregular", "instrumental",
    "intro and verse", "pre-chorus and chorus", "verse and pre-chorus", "solo", "theme", "development", "variation", "pre-outro",
];

// The vocabulary: the first number of each kind. Kinds end where the next one begins, only behind the keys some numbers say nothing.
const END: u32 = 2;
const OUT: u32 = 3;
const GO_ON: u32 = 260;
const STAMP: u32 = 517;
const METER: u32 = 30517;
const PLACE: u32 = 30709;
const SECTION: u32 = 30965;
const KEY: u32 = 30988;
const KEYS_END: u32 = KEY + 24;
const CHORD: u32 = 31037;
const NOTE: u32 = 31398;
const LENGTH: u32 = 31654;
const LENGTHS_END: u32 = LENGTH + LENGTHS.len() as u32;

/// Lengths of notes in steps (a step is a quarter of a beat).
const LENGTHS: [i64; 24] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096];
/// The kinds of chords in the order of their numbers, and the basses each is said with, letters and semitones up from the root: a root's chords over
/// those come first, the plain one behind them.
const KINDS: [(&str, &[(usize, i32)]); 15] = [
    ("", &[(1, 2), (2, 4), (4, 7)]), ("m", &[(1, 2), (2, 3), (4, 7)]), ("dim", &[]), ("aug", &[]),
    ("maj7", &[(2, 4), (4, 7), (6, 11)]), ("m7", &[(2, 3), (4, 7), (6, 10)]), ("7", &[(2, 4), (4, 7), (6, 10)]), ("m7b5", &[]), ("dim7", &[]), ("m(maj7)", &[]),
    ("sus2", &[]), ("sus4", &[]), ("7sus4", &[]), ("6", &[]), ("m6", &[]),
];

/// A window begins this many seconds behind the one before, and its last this many seconds are left to the next.
const HOP: f64 = 100.0;
/// Seconds a step where no time stamps tell: a beat of half a second.
const PACE: f64 = 0.125;
const SHORTEST: f64 = 0.04; // seconds of a note
/// Windows meet this much earlier than planned: an event stamped right at the seam belongs to the later one, however its time was rounded.
const SEAM: f64 = 1e-4;
/// Times this near to each other are the same: far less than a stamp can tell, far more than what adding up seconds loses.
const SAME: f64 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heard {
    pub pitch: i32,
    pub voice: usize,
    pub len: usize, // index into the lengths
    pub said: bool, // a length was said
    pub end: f64, // seconds, 0 until in place
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Event {
    pub step: i64,
    pub time: f64, // seconds, 0 until in place
    pub stamp: Option<u32>,
    pub meter: Option<u32>,
    pub eighth: Option<u32>, // place in the bar
    pub section: Option<u32>,
    pub key: Option<u32>,
    pub chord: Option<u32>,
    pub notes: Vec<Heard>,
}
/// It hears the recording from `start` on, for `stop` seconds of which it writes; its events count between `from` and `to`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub start: f64,
    pub from: f64,
    pub to: f64,
    pub stop: f64,
}

// ---------------------------------------------------------------- tokens and events
pub fn read(tokens: &[u32]) -> Vec<Event> {
    let begin = tokens.iter().position(|t| *t == OUT).map_or(0, |i| i + 1);
    let (mut events, mut step): (Vec<Event>, i64) = (vec![], 0);
    for &t in tokens[begin..].iter().take_while(|t| **t != END) {
        if let GO_ON..STAMP = t {
            step += i64::from(t - GO_ON);
            events.push(Event { step, ..Event::default() });
        }
        let Some(e) = events.last_mut() else { continue };
        match t {
            STAMP..METER => _ = e.stamp.get_or_insert(t - STAMP),
            METER..PLACE => e.meter = Some(t - METER),
            PLACE..SECTION => e.eighth = Some(t - PLACE),
            SECTION..KEY => _ = e.section.get_or_insert(t - SECTION),
            KEY..KEYS_END => _ = e.key.get_or_insert(t - KEY),
            CHORD..NOTE => _ = e.chord.get_or_insert(t - CHORD),
            NOTE..LENGTH => e.notes.push(Heard { pitch: ((t - NOTE) % 128) as i32, voice: ((t - NOTE) / 128) as usize, len: 0, said: false, end: 0.0 }),
            LENGTH..LENGTHS_END => {
                if let Some(n) = e.notes.last_mut().filter(|n| !n.said) {
                    (n.len, n.said) = ((t - LENGTH) as usize, true);
                }
            }
            _ => {}
        }
    }
    events.retain(|e| *e != Event { step: e.step, ..Event::default() });
    events
}

pub fn tokens(events: &[Event]) -> Vec<u32> {
    let (mut out, mut before) = (TASKS.to_vec(), 0);
    for e in events {
        let mut left = e.step.saturating_sub(before).max(0);
        while left > 256 {
            out.push(GO_ON + 256);
            left -= 256;
        }
        out.push(GO_ON + left as u32);
        before = e.step;
        let said = [(STAMP, e.stamp), (METER, e.meter), (PLACE, e.eighth), (SECTION, e.section), (KEY, e.key), (CHORD, e.chord)];
        out.extend(said.iter().filter_map(|(first, value)| Some(first.saturating_add((*value)?))));
        for n in &e.notes {
            out.push(NOTE.wrapping_add((n.voice as u32).wrapping_mul(128)).wrapping_add_signed(n.pitch));
            if n.said {
                out.push(LENGTH.saturating_add(n.len as u32));
            }
        }
    }
    out
}

// ---------------------------------------------------------------- windows
pub fn plan(duration: f64) -> Vec<Window> {
    let latest = (duration - WINDOW).max(0.0);
    let (mut windows, mut start, mut from) = (vec![], 0.0, 0.0);
    while start + WINDOW < duration - SAME {
        let to = start + WINDOW - HOP;
        windows.push(Window { start, from, to, stop: WINDOW - HOP });
        (start, from) = ((start + HOP).min(latest), to);
    }
    windows.push(Window { start, from, to: duration, stop: (duration - start).min(WINDOW) });
    windows
}

/// The tokens a window is given (what earlier windows said of the time it hears again) and the step they count from.
pub fn beginning(done: &[Event], w: &Window) -> Option<(Vec<u32>, i64)> {
    let mut again: Vec<Event> = done.iter().filter(|e| e.time >= w.start - SEAM && e.time < w.from - SEAM).cloned().collect();
    again.sort_by(|a, b| a.step.cmp(&b.step).then(a.time.total_cmp(&b.time)));
    let first = again.iter().position(|e| e.stamp.is_some() || e.meter.is_some() || e.eighth.is_some())?;
    again.drain(..first);
    let (base, time) = (again[0].step, again[0].time);
    for e in &mut again {
        e.step = e.step.saturating_sub(base);
        e.stamp = e.stamp.map(|_| ((e.time - w.start) * 100.0).round_ties_even().clamp(0.0, f64::from(METER - STAMP - 1)) as u32);
    }
    let in_force = |what: fn(&Event) -> Option<u32>| done.iter().rev().filter(|e| e.time <= time + SAME).find_map(what);
    let e = &mut again[0];
    e.section = e.section.or_else(|| in_force(|e| e.section));
    e.key = e.key.or_else(|| in_force(|e| e.key));
    e.chord = e.chord.or_else(|| in_force(|e| e.chord));
    if e.eighth.is_some() {
        e.meter = e.meter.or_else(|| in_force(|e| e.meter));
    }
    Some((tokens(&again), base))
}

/// Puts the events of a window's tokens, whose steps count from `base`, in place behind those `done`.
pub fn stitch(done: &mut Vec<Event>, tokens: &[u32], w: &Window, base: i64, duration: f64) {
    let events = read(tokens);
    let stamped: BTreeMap<i64, f64> = events.iter().filter_map(|e| Some((e.step, f64::from(e.stamp?) / 100.0))).collect();
    let stamps: Vec<(i64, f64)> = stamped.into_iter().collect();
    let paces = stamps.windows(2).map(|p| (p[1].1 - p[0].1) / (p[1].0 - p[0].0) as f64).collect();
    let pace = median(paces).filter(|p| *p > 0.0).unwrap_or(PACE);
    // when a step is, in the recording
    let when = |step: i64| {
        let next = stamps.partition_point(|s| s.0 <= step);
        let t = match (stamps[..next].last(), stamps.get(next)) {
            (Some(a), Some(b)) => a.1 + (b.1 - a.1) * (step - a.0) as f64 / (b.0 - a.0) as f64,
            (Some(a), None) | (None, Some(a)) => a.1 + (step - a.0) as f64 * pace,
            (None, None) => step as f64 * pace,
        };
        w.start + t.clamp(0.0, WINDOW)
    };
    for mut e in events {
        let t = when(e.step);
        if t >= w.from - SEAM && t < w.to - SEAM && t < duration - SEAM {
            e.time = t.max(0.0).min(duration);
            for n in &mut e.notes {
                n.end = when(e.step + LENGTHS[n.len]).max(e.time + SHORTEST).min(duration);
            }
            e.step = e.step.saturating_add(base);
            done.push(e);
        }
    }
}

/// The middle one, or the mean of the middle two.
fn median(mut of: Vec<f64>) -> Option<f64> {
    of.sort_by(f64::total_cmp);
    Some((of.get(of.len().checked_sub(1)? / 2)? + of[of.len() / 2]) / 2.0)
}

// ---------------------------------------------------------------- names
fn key_name(key: u32) -> String {
    let tonic = key as usize % 12;
    if key < 12 { TONIC_MAJOR[tonic].to_owned() } else { format!("{}m", TONIC_MINOR[tonic]) }
}

/// A chord as it is written in a key.
fn chord_name(chord: u32, key: u32) -> String {
    let Some(mut i) = (chord as usize).checked_sub(1) else { return String::new() };
    for (kind, basses) in KINDS {
        let forms = 1 + basses.len();
        if i >= 12 * forms {
            i -= 12 * forms;
            continue;
        }
        // (a minor key has the sharps of the major one three semitones up)
        let major = if key < 12 { key } else { key % 12 + 3 } as usize % 12;
        let like = CHORDS.iter().position(|c| *c == kind).unwrap_or(0);
        let root = spelled((i / forms) as i32, like, sharps(TONIC_MAJOR[major]).unwrap_or(0));
        return match basses.get(i % forms) {
            Some(&(letters, semitones)) => format!("{root}{kind}/{}", above(&root, letters, semitones)),
            None => format!("{root}{kind}"),
        };
    }
    String::new()
}

/// The smallest chord number that is written so in any key.
#[cfg(test)]
pub fn chord_id(name: &str) -> Option<u32> {
    (0..NOTE - CHORD).find(|c| (0..KEYS_END - KEY).any(|k| chord_name(*c, k) == name))
}

// ---------------------------------------------------------------- the score
pub fn score(events: &[Event], duration: f64, chords: bool) -> Result<Score> {
    let mut events: Vec<&Event> = events.iter().collect();
    events.sort_by(|a, b| a.time.total_cmp(&b.time).then(a.step.cmp(&b.step)));
    let beats = beats(&events, duration)?;
    let (mut bars, unit, grid) = bars(&beats)?;

    // (what is outside its table counts as not said)
    let keys = held(&events, duration, |e| e.key.filter(|k| *k < KEYS_END - KEY));
    let harmony = held(&events, duration, |e| e.chord.filter(|_| chords)).into_iter().map(|c| {
        let middle = (c.from + c.to) / 2.0;
        let key = keys.iter().find(|k| k.to >= middle).or(keys.last()).map_or(0, |k| k.what);
        Span { from: c.from, to: c.to, what: chord_name(c.what, key) }
    });
    let mut chords = grid.changes(&grid.cut(harmony), "");
    if chords.first().is_some_and(|c| c.1.is_empty()) {
        chords.remove(0);
    }
    let named = keys.iter().map(|k| Span { from: k.from, to: k.to, what: key_name(k.what) });
    let keys = grid.cut(named);
    let Some((_, first)) = keys.first() else { bail!("no key was heard in this recording") };
    let mut keys = grid.changes(&keys, first);
    keys[0].0 = 0; // (a score begins with its key, also where the first beats stand later in their bar)

    let mut last = "";
    for (points, section) in grid.cut(held(&events, duration, |e| e.section.filter(|s| (*s as usize) < SECTIONS.len()))) {
        let (at, name) = (grid.0[points.start].at, SECTIONS[section as usize]);
        if let Some(bar) = bars.iter_mut().find(|b| b.at <= at && at < b.at + b.len).filter(|_| name != last) {
            bar.labels.push(name.to_owned());
            last = name;
        }
    }

    // All beats lie in one piece from the first point to the last, wherever the bars have more room than beats.
    let (from, to) = (grid.0[0], grid.0[grid.0.len() - 1]);
    let quarters = (to.at - from.at) as f64 * 4.0 / WHOLE as f64;
    let bpm = (quarters / (to.time - from.time) * 60.0).round_ties_even();
    ensure!((1.0..=1000.0).contains(&bpm), "no regular beat was heard in this recording");
    Ok(Score { bpm: bpm as u32, unit, bars, keys, chords, voices: [0, 1].map(|v| melody(&events, v, duration, &grid)) })
}

struct Beat {
    time: f64,
    number: u32, // in its bar, from 0
    meter: (u32, u32),
}

/// The beats heard, and those that follow in the same way up to the end of the recording.
fn beats(events: &[&Event], duration: f64) -> Result<Vec<Beat>> {
    let (mut beats, mut meter): (Vec<Beat>, _) = (vec![], None);
    for e in events {
        meter = e.meter.map(|v| (v / 6 + 1, 1 << (v % 6))).or(meter);
        let (Some(p), Some((n, d))) = (e.eighth, meter) else { continue };
        let eighths = u64::from(p) * u64::from(d);
        ensure!(eighths % 8 == 0 && eighths / 8 < u64::from(n), "no regular beat was heard: position {p} in a bar of {n}/{d}");
        beats.push(Beat { time: e.time, number: (eighths / 8) as u32, meter: (n, d) });
    }
    let gaps: Vec<f64> = beats.windows(2).map(|b| b[1].time - b[0].time).collect();
    let irregular = "no regular beat was heard in this recording";
    ensure!(gaps.iter().all(|g| *g > 0.0 && g.is_finite()), irregular);
    let (Some(gap), Some(mut last)) = (median(gaps[gaps.len().saturating_sub(8)..].to_vec()), beats.last()) else { bail!(irregular) };
    // (a million beats more: too fast for any tempo in a recording of less than two hours, and with a gap near 0 there would be no end)
    ensure!((duration - last.time) / gap < 1e6, irregular);
    while last.time < duration - SAME {
        beats.push(Beat { time: last.time + gap, number: (last.number + 1) % last.meter.0, meter: last.meter });
        last = &beats[beats.len() - 1];
    }
    Ok(beats)
}

/// The bars, the unit of the score, and the grid. The last beat is the end of what was heard, all others lie in bars.
fn bars(beats: &[Beat]) -> Result<(Vec<Bar>, i64, Grid)> {
    ensure!(beats.iter().any(|b| b.number == 0), "no first beat of a bar was heard in this recording");
    let (end, inside) = (&beats[beats.len() - 1], &beats[..beats.len() - 1]);
    let groups: Vec<&[Beat]> = inside.chunk_by(|_, next| next.number > 0).collect();
    // so many beats of 1/d, d being what most of them say (of equals the one said first)
    let found: Vec<(u32, u32)> = groups.iter().map(|g| {
        let votes = |d: u32| (g.iter().filter(|b| b.meter.1 == d).count(), Reverse(g.iter().position(|b| b.meter.1 == d)));
        (g.len() as u32, (0..6).map(|i| 1 << i).max_by_key(|d| votes(*d)).unwrap_or(4))
    }).collect();
    let mut meters = found.clone();
    if let (true, Some(open), Some(m)) = (end.number > 0, groups.last(), meters.last_mut()) {
        let said = open[0].meter;
        if said.0 >= m.0 && open.iter().all(|b| b.meter == said) {
            *m = said;
        }
    }
    let length = |(n, d): (u32, u32)| WHOLE * i64::from(n) / i64::from(d);
    let mut pickup = 0;
    if meters.len() > 1 && length(found[0]) < length(meters[1]) {
        meters[0] = meters[1];
        pickup = length(meters[0]) - length(found[0]);
    }
    let unit = 4 * i64::from(found.iter().map(|m| m.1).max().unwrap_or(4));
    ensure!(unit <= WHOLE, "beats of 1/{} are too short for a score", unit / 4);

    let (mut bars, mut points, mut at) = (vec![], vec![], 0);
    let mut pairs = beats.windows(2);
    let mut place = pickup;
    for (&(n, d), &meter) in found.iter().zip(&meters) {
        let part = WHOLE / i64::from(d) / 4;
        for pair in pairs.by_ref().take(n as usize) {
            let quarter = (pair[1].time - pair[0].time) / 4.0;
            points.extend((0..4).map(|i| Point { time: pair[0].time + quarter * i as f64, at: place + part * i }));
            place += 4 * part;
        }
        bars.push(Bar { at, len: length(meter), meter, labels: vec![] });
        at += length(meter);
    }
    points.push(Point { time: end.time, at: place });
    Ok((bars, unit, Grid(points)))
}

/// A moment of the recording and its place in the score.
#[derive(Clone, Copy)]
struct Point {
    time: f64,
    at: i64,
}
/// The points a score can have something at, four a beat, and the last beat: five or more.
struct Grid(Vec<Point>);
/// What holds for some time.
struct Span<T> {
    from: f64,
    to: f64,
    what: T,
}

impl Grid {
    fn nearest(&self, t: f64) -> usize {
        self.0.windows(2).collect::<Vec<_>>().partition_point(|p| (p[0].time + p[1].time) / 2.0 < t)
    }

    /// What is left of the spans between the first and the last beat, as the points from the one nearest to the beginning up to the one nearest to the end.
    fn cut<T>(&self, spans: impl IntoIterator<Item = Span<T>>) -> Vec<(Range<usize>, T)> {
        let (first, last) = (self.0[0].time, self.0[self.0.len() - 1].time);
        let left = spans.into_iter().map(|s| Span { from: s.from.max(first), to: s.to.min(last), what: s.what }).filter(|s| s.from < s.to);
        left.map(|s| (self.nearest(s.from)..self.nearest(s.to), s.what)).collect()
    }

    /// Where the name changes from point to point, those under no span being called `other`; the first point has one in any case, the last only ends.
    fn changes(&self, spans: &[(Range<usize>, String)], other: &str) -> Vec<(i64, String)> {
        let mut names = vec![other; self.0.len() - 1];
        for (points, name) in spans {
            names[points.clone()].fill(name);
        }
        let new = (0..names.len()).filter(|i| *i == 0 || names[*i] != names[i - 1]);
        new.map(|i| (self.0[i].at, names[i].to_owned())).collect()
    }
}

/// How long what the events say of one sort holds: until something else is said, or the recording ends.
fn held(events: &[&Event], duration: f64, what: impl Fn(&Event) -> Option<u32>) -> Vec<Span<u32>> {
    let said: Vec<(f64, u32)> = events.iter().filter_map(|e| Some((e.time, what(e)?))).collect();
    let ends = said.iter().skip(1).map(|s| s.0).chain([duration]);
    said.iter().zip(ends).map(|(s, to)| Span { from: s.0, to, what: s.1 }).filter(|s| s.from < s.to).collect()
}

/// The notes of a voice, one at a time: each ends where the next begins.
fn melody(events: &[&Event], voice: usize, duration: f64, grid: &Grid) -> Vec<Note> {
    let sung = events.iter().flat_map(|e| e.notes.iter().filter(|n| n.voice == voice).map(|n| (e.time, n.pitch, n.end.min(duration))));
    let mut notes: Vec<(f64, i32, f64)> = sung.filter(|n| n.0 < n.2).collect();
    notes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
    for i in 1..notes.len() {
        let next = notes[i].0;
        if notes[i - 1].2 > next + SAME {
            notes[i - 1].2 = next;
        }
    }
    let placed = notes.iter().filter(|n| n.2 - n.0 > SAME).map(|n| (grid.0[grid.nearest(n.0)].at, grid.0[grid.nearest(n.2)].at, n.1));
    placed.filter(|(at, end, _)| at < end).map(|(at, end, pitch)| Note { at, len: end - at, pitch }).collect()
}
