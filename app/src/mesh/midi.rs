//! MIDI files: their notes in seconds, a copy moved in pitch or time, and a picture of them (a piano roll).

use std::path::Path;

use image::{Rgba, RgbaImage};

#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    /// Seconds.
    pub start: f64,
    pub end: f64,
    pub key: u8,
    /// How hard: 0–1, its channel's volume counted in.
    pub hard: f32,
    pub channel: u8,
    /// General MIDI's instrument, 0–127.
    pub program: u8,
    pub track: usize,
    /// Left −1 to right 1.
    pub pan: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Midi {
    /// By their start.
    pub notes: Vec<Note>,
    /// From when (seconds), beats a minute.
    pub tempos: Vec<(f64, f64)>,
    /// Beats a bar, and what note a beat is.
    pub time: (u8, u8),
    /// The key it says it is in: sharps (below 0: flats), minor.
    pub scale: Option<(i8, bool)>,
    pub tracks: Vec<String>,
    /// By channel: from when, how many half tones its notes are bent.
    pub bends: Vec<(f64, u8, f32)>,
    pub length: f64,
}

/// The drums' channel.
pub const DRUMS: u8 = 9;

pub fn load(path: &Path) -> Result<Midi, String> {
    let b = std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    parse(&b).map_err(|e| format!("{}：{e}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()))
}

#[derive(Debug)]
enum Event {
    /// Its first byte, and where in the file its data starts.
    Channel(u8, usize),
    /// Its type, and where its data is.
    Meta(u8, std::ops::Range<usize>),
}

struct File {
    /// Ticks a beat; or (SMPTE) seconds a tick.
    beat: Result<f64, f64>,
    /// The events of each track, by their tick.
    tracks: Vec<Vec<(u64, Event)>>,
}

fn walk(b: &[u8]) -> Result<File, String> {
    const BAD: &str = "MIDI 读不懂";
    // (some come in a RIFF box)
    let from = b.windows(4).take(64).position(|w| w == b"MThd").ok_or(BAD)?;
    let n16 = |at: usize| b.get(at..at + 2).map(|v| u16::from_be_bytes([v[0], v[1]])).ok_or(BAD);
    let n32 = |at: usize| b.get(at..at + 4).map(|v| u32::from_be_bytes([v[0], v[1], v[2], v[3]]) as usize).ok_or(BAD);
    let division = n16(from + 12)?;
    let beat = if division & 0x8000 == 0 { Ok(f64::from(division.max(1))) } else { Err(1.0 / (f64::from(((division >> 8) as u8 as i8).unsigned_abs()) * f64::from((division & 255).max(1)))) };
    let mut at = from + 8 + n32(from + 4)?;
    let mut tracks = Vec::new();
    while at + 8 <= b.len() {
        let (name, len) = (&b[at..at + 4], n32(at + 4)?);
        let (mut i, end) = (at + 8, (at + 8).saturating_add(len).min(b.len()));
        at = end;
        if name != b"MTrk" {
            continue;
        }
        let mut out = Vec::new();
        let (mut tick, mut last) = (0u64, 0u8);
        let long = |i: &mut usize| -> Option<u64> {
            let mut v = 0u64;
            for _ in 0..4 {
                let x = *b.get(*i).filter(|_| *i < end)?;
                *i += 1;
                v = v << 7 | u64::from(x & 127);
                if x < 128 {
                    return Some(v);
                }
            }
            None
        };
        // (a track cut short: what is there of it)
        while let Some(d) = long(&mut i) {
            tick += d;
            let Some(&x) = b.get(i).filter(|_| i < end) else { break };
            if x >= 0xF0 {
                i += 1;
                let kind = if x == 0xFF {
                    i += 1;
                    b.get(i - 1).copied()
                } else {
                    None
                };
                let Some(n) = long(&mut i) else { break };
                let data = i..i.saturating_add(n as usize).min(end);
                i = data.end;
                if let Some(k) = kind {
                    out.push((tick, Event::Meta(k, data)));
                    if k == 0x2F {
                        break;
                    }
                }
                last = 0;
                continue;
            }
            if x >= 0x80 {
                last = x;
                i += 1;
            }
            if last == 0 {
                return Err(BAD.into());
            }
            let n = if matches!(last >> 4, 0xC | 0xD) { 1 } else { 2 };
            if i + n > end {
                break;
            }
            out.push((tick, Event::Channel(last, i)));
            i += n;
        }
        tracks.push(out);
    }
    if tracks.is_empty() { Err("MIDI 里没有音轨".into()) } else { Ok(File { beat, tracks }) }
}

pub fn parse(b: &[u8]) -> Result<Midi, String> {
    let f = walk(b)?;
    // (the tempo map is the whole file's, whichever track it stands in)
    let mut beats: Vec<(u64, f64)> = Vec::new();
    let mut m = Midi { time: (4, 4), ..Midi::default() };
    for (tick, e) in f.tracks.iter().flatten() {
        if let Event::Meta(k, r) = e {
            match (k, &b[r.clone()]) {
                (0x51, [x, y, z, ..]) => beats.push((*tick, (f64::from(*x) * 65536.0 + f64::from(*y) * 256.0 + f64::from(*z)).max(1.0) / 1e6)),
                (0x58, [n, d, ..]) if *tick == 0 => m.time = (*n, 1 << (*d).min(6)),
                (0x59, [s, minor, ..]) if m.scale.is_none() => m.scale = Some((*s as i8, *minor == 1)),
                _ => {}
            }
        }
    }
    beats.sort_by_key(|x| x.0);
    // (tick, seconds then, seconds a tick from then)
    let mut map: Vec<(u64, f64, f64)> = vec![(0, 0.0, f.beat.map_or_else(|s| s, |t| 0.5 / t))];
    if let Ok(per) = f.beat {
        for (tick, s) in &beats {
            let l = *map.last().unwrap();
            let at = l.1 + (tick - l.0) as f64 * l.2;
            if *tick == l.0 {
                map.pop();
            }
            map.push((*tick, at, s / per));
        }
        m.tempos = map.iter().map(|(_, at, s)| (*at, 60.0 / (s * per))).collect();
    }
    let when = |tick: u64| {
        let l = map[map.partition_point(|x| x.0 <= tick).max(1) - 1];
        l.1 + tick.saturating_sub(l.0) as f64 * l.2
    };
    // (a channel's settings hold for all tracks: in order of time)
    let mut all: Vec<(u64, usize, &Event)> = f.tracks.iter().enumerate().flat_map(|(t, v)| v.iter().map(move |(tick, e)| (*tick, t, e))).collect();
    all.sort_by_key(|x| x.0);
    m.tracks = vec![String::new(); f.tracks.len()];
    #[derive(Clone, Copy)]
    struct Set {
        program: u8,
        loud: f32,
        press: f32,
        pan: f32,
        pedal: bool,
        range: f32,
        asked: (u8, u8),
    }
    let mut set = [Set { program: 0, loud: 100.0 / 127.0, press: 1.0, pan: 0.0, pedal: false, range: 2.0, asked: (127, 127) }; 16];
    let mut on: Vec<Vec<usize>> = vec![Vec::new(); 16];
    let mut held: Vec<Vec<usize>> = vec![Vec::new(); 16];
    for (tick, track, e) in all {
        let now = when(tick);
        m.length = m.length.max(now);
        let (x, at) = match e {
            Event::Channel(x, at) => (*x, *at),
            Event::Meta(3, r) if m.tracks[track].is_empty() => {
                m.tracks[track] = String::from_utf8_lossy(&b[r.clone()]).trim_matches(['\0', ' ']).to_owned();
                continue;
            }
            Event::Meta(..) => continue,
        };
        let (c, d) = ((x & 15) as usize, b[at] & 127);
        let d2 = b.get(at + 1).map_or(0, |v| v & 127);
        match x >> 4 {
            9 if d2 > 0 => {
                let s = set[c];
                let loud = f32::from(d2) / 127.0 * (s.loud * s.press).powi(2) / (100.0f32 / 127.0).powi(2);
                on[c].push(m.notes.len());
                m.notes.push(Note { start: now, end: f64::INFINITY, key: d, hard: loud.min(1.5), channel: c as u8, program: s.program, track, pan: s.pan });
            }
            8 | 9 => {
                if let Some(k) = on[c].iter().position(|i| m.notes[*i].key == d) {
                    let i = on[c].remove(k);
                    if set[c].pedal { held[c].push(i) } else { m.notes[i].end = now }
                }
            }
            0xB => match d {
                7 => set[c].loud = f32::from(d2) / 127.0,
                11 => set[c].press = f32::from(d2) / 127.0,
                10 => set[c].pan = (f32::from(d2) - 64.0) / 64.0,
                64 => {
                    set[c].pedal = d2 >= 64;
                    if d2 < 64 {
                        held[c].drain(..).for_each(|i| m.notes[i].end = now);
                    }
                }
                100 => set[c].asked.1 = d2,
                101 => set[c].asked.0 = d2,
                6 if set[c].asked == (0, 0) => set[c].range = f32::from(d2),
                120 | 123 => on[c].drain(..).chain(held[c].drain(..)).for_each(|i| m.notes[i].end = now),
                _ => {}
            },
            0xC => set[c].program = d,
            0xE => m.bends.push((now, c as u8, (f32::from(u16::from(d2) << 7 | u16::from(d)) - 8192.0) / 8192.0 * set[c].range)),
            _ => {}
        }
    }
    let last = m.length;
    m.notes.iter_mut().filter(|n| n.end.is_infinite()).for_each(|n| n.end = last);
    m.notes.iter_mut().for_each(|n| n.end = n.end.max(n.start + 0.01));
    m.notes.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(m)
}

/// The same file with its notes this many half tones up (not the drums) and this many times as fast; all else stays.
pub fn moved(b: &[u8], up: i32, speed: f64) -> Result<Vec<u8>, String> {
    let f = walk(b)?;
    let mut out = b.to_vec();
    let mut paced = false;
    for (_, e) in f.tracks.iter().flatten() {
        match e {
            Event::Channel(x, at) if matches!(x >> 4, 8..=10) && x & 15 != DRUMS => {
                let mut k = i32::from(b[*at] & 127) + up;
                // (past the ends of the keyboard: an octave back)
                while k > 127 {
                    k -= 12;
                }
                while k < 0 {
                    k += 12;
                }
                out[*at] = k as u8;
            }
            Event::Meta(0x51, r) if r.len() >= 3 && speed != 1.0 => {
                let v = f64::from(b[r.start]) * 65536.0 + f64::from(b[r.start + 1]) * 256.0 + f64::from(b[r.start + 2]);
                let v = (v / speed).round().clamp(1.0, 16_777_215.0) as u32;
                out[r.start..r.start + 3].copy_from_slice(&v.to_be_bytes()[1..]);
                paced = true;
            }
            _ => {}
        }
    }
    let from = b.windows(4).take(64).position(|w| w == b"MThd").unwrap_or(0);
    if speed != 1.0 && !paced {
        // (it names no tempo — 120: a finer beat is a faster one)
        let n = u16::from_be_bytes([b[from + 12], b[from + 13]]);
        if n & 0x8000 == 0 {
            let n = (f64::from(n) * speed).round().clamp(1.0, 32767.0) as u16;
            out[from + 12..from + 14].copy_from_slice(&n.to_be_bytes());
        }
    }
    Ok(out)
}

/// Notes as a file: a track for each instrument.
pub fn write(m: &Midi) -> Vec<u8> {
    const BEAT: f64 = 480.0;
    let mut tempos = m.tempos.clone();
    if tempos.first().is_none_or(|t| t.0 > 0.0) {
        tempos.insert(0, (0.0, 120.0));
    }
    let tick = |s: f64| -> u64 {
        let mut at = 0.0;
        for (i, (from, bpm)) in tempos.iter().enumerate() {
            let to = tempos.get(i + 1).map_or(f64::INFINITY, |t| t.0).min(s);
            if to > *from {
                at += (to - from) * bpm / 60.0 * BEAT;
            }
        }
        at.round() as u64
    };
    let track = |mut v: Vec<(u64, u8, Vec<u8>)>| -> Vec<u8> {
        v.sort_by_key(|x| (x.0, x.1));
        let mut b = Vec::new();
        let mut last = 0;
        for (t, _, e) in v.into_iter().chain([(0, 0, vec![0xFF, 0x2F, 0])]) {
            let mut d = t.saturating_sub(last);
            last = last.max(t);
            let mut n = vec![(d & 127) as u8];
            while d > 127 {
                d >>= 7;
                n.insert(0, (d & 127) as u8 | 128);
            }
            b.extend(n);
            b.extend(e);
        }
        let mut out = b"MTrk".to_vec();
        out.extend((b.len() as u32).to_be_bytes());
        out.extend(b);
        out
    };
    let mut head: Vec<(u64, u8, Vec<u8>)> = vec![(0, 0, vec![0xFF, 0x58, 4, m.time.0.max(1), m.time.1.max(1).ilog2() as u8, 24, 8])];
    head.extend(tempos.iter().map(|(at, bpm)| {
        let v = ((60e6 / bpm.max(1.0)).round() as u32).min(0xFF_FFFF).to_be_bytes();
        (tick(*at), 0, vec![0xFF, 0x51, 3, v[1], v[2], v[3]])
    }));
    let mut parts: Vec<(usize, u8, u8)> = Vec::new();
    for n in &m.notes {
        if !parts.contains(&(n.track, n.channel, n.program)) {
            parts.push((n.track, n.channel, n.program));
        }
    }
    let mut tracks = vec![track(head)];
    for p in parts {
        let mut v = vec![(0, 0, vec![0xC0 | p.1, p.2])];
        if let Some(name) = m.tracks.get(p.0).filter(|n| !n.is_empty() && n.len() < 128) {
            v.push((0, 0, [&[0xFF, 3, name.len() as u8], name.as_bytes()].concat()));
        }
        for n in m.notes.iter().filter(|n| (n.track, n.channel, n.program) == p) {
            let (a, b) = (tick(n.start), tick(n.end));
            v.push((a, 2, vec![0x90 | p.1, n.key, (n.hard * 127.0).round().clamp(1.0, 127.0) as u8]));
            // (what ends goes before what starts then)
            v.push((b.max(a + 1), 1, vec![0x80 | p.1, n.key, 0]));
        }
        tracks.push(track(v));
    }
    let mut out = b"MThd\0\0\0\x06\0\x01".to_vec();
    out.extend((tracks.len() as u16).to_be_bytes());
    out.extend((BEAT as u16).to_be_bytes());
    out.extend(tracks.concat());
    out
}

/// A key's name: 60 is C4.
pub fn key_name(k: u8) -> String {
    format!("{}{}", ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][k as usize % 12], i32::from(k) / 12 - 1)
}

pub const FAMILIES: [&str; 16] = ["钢琴", "键盘打击", "风琴", "吉他", "贝斯", "弦乐", "合奏", "铜管", "簧管", "笛", "合成主音", "合成铺底", "合成效果", "民族", "打击", "音效"];

/// A colour for each track in turn.
pub const INKS: [[u8; 3]; 8] = [[94, 170, 255], [255, 159, 90], [120, 214, 140], [240, 120, 160], [180, 150, 255], [250, 214, 100], [90, 214, 214], [200, 200, 210]];

/// Its notes over time: a row a key, a colour a track (or an instrument, where it has one track).
pub fn render(m: &Midi, w: u32, h: u32) -> RgbaImage {
    let (w, h) = (w.clamp(1, 16384), h.clamp(1, 8192));
    let mut out = RgbaImage::from_pixel(w, h, Rgba([22, 23, 27, 255]));
    let (lo, hi) = m.notes.iter().fold((127, 0), |(a, b), n| (a.min(n.key), b.max(n.key)));
    let (lo, hi) = if lo > hi { (48, 72) } else { (i32::from(lo) - 2, i32::from(hi) + 2) };
    // (a tune of few notes does not get rows as thick as a hand)
    let more = (24 - (hi - lo + 1)).max(0);
    let (lo, hi) = (lo - more / 2, hi + (more + 1) / 2);
    let row = h as f32 / (hi - lo + 1) as f32;
    let y = |k: i32| (hi - k) as f32 * row;
    let mut fill = |x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 3], a: f32| {
        // (edges between pixels count by how much of the pixel they cover)
        for py in y0.max(0.0).floor() as u32..(y1.ceil().max(0.0) as u32).min(h) {
            let ky = (y1.min(py as f32 + 1.0) - y0.max(py as f32)).clamp(0.0, 1.0);
            for px in x0.max(0.0).floor() as u32..(x1.ceil().max(0.0) as u32).min(w) {
                let k = a * ky * (x1.min(px as f32 + 1.0) - x0.max(px as f32)).clamp(0.0, 1.0);
                let p = out.get_pixel_mut(px, py);
                (0..3).for_each(|i| p[i] = (f32::from(p[i]) * (1.0 - k) + f32::from(c[i]) * k).round() as u8);
            }
        }
    };
    for k in lo..=hi {
        if matches!(k.rem_euclid(12), 1 | 3 | 6 | 8 | 10) {
            fill(0.0, y(k), w as f32, y(k) + row, [0; 3], 0.28);
        }
        if k.rem_euclid(12) == 0 {
            fill(0.0, y(k) + row - 0.5, w as f32, y(k) + row + 0.5, [255; 3], 0.16);
        }
    }
    let length = m.length.max(0.01);
    let x = |s: f64| (s / length) as f32 * w as f32;
    // (a line a bar, or a few bars where they would crowd)
    let bars: Vec<f64> = {
        let mut v = Vec::new();
        for (i, (from, bpm)) in m.tempos.iter().enumerate() {
            let step = 60.0 / bpm * f64::from(m.time.0.max(1)) * 4.0 / f64::from(m.time.1.max(1));
            let to = m.tempos.get(i + 1).map_or(length, |t| t.0);
            let many = ((length / step / (f64::from(w) / 40.0)).ceil().max(1.0) as u32).next_power_of_two();
            let mut at = *from;
            while at < to && v.len() < 4096 {
                v.push(at);
                at += step * f64::from(many);
            }
        }
        v
    };
    bars.iter().for_each(|b| fill(x(*b) - 0.5, 0.0, x(*b) + 0.5, h as f32, [255; 3], 0.10));
    let mut kinds: Vec<(usize, u8)> = Vec::new();
    let one = m.notes.iter().all(|n| n.track == m.notes[0].track);
    for n in &m.notes {
        let kind = if one { (0, n.channel) } else { (n.track, 0) };
        let i = kinds.iter().position(|k| *k == kind).unwrap_or_else(|| {
            kinds.push(kind);
            kinds.len() - 1
        });
        let (x0, x1) = (x(n.start), x(n.end));
        let gap = if row > 5.0 { 1.0 } else { 0.0 };
        fill(x0, y(i32::from(n.key)) + gap * 0.5, (x1 - gap).max(x0 + 1.5), y(i32::from(n.key)) + row - gap * 0.5, INKS[i % INKS.len()], 0.45 + 0.55 * n.hard.min(1.0));
    }
    out
}
