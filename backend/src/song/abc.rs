//! The scores YuE2 writes and reads: ABC in the narrow form its makers trained it on (two voices, `Vocal` and `Ins`, of one line each, chord symbols in the first; groups
//! of one to four bars; `% verse` lines; any key, meter and one tempo). [`Score::read`] takes such a text and says where another one leaves the form, [`Score::write`]
//! gives one back in it (89 of the makers' published scores: byte for byte), and between the two a score can be changed: bars cut out, a voice or the chords left out,
//! transposed, made instrumental, as the skill in YuE's repository does it (github multimodal-art-projection/YuE, Apache-2.0: skills/yue2-music, abc_tools.py, instrumentalize.py).

use anyhow::{anyhow, bail, Result};

/// Ticks of a whole note: every length there can be (L:1/1 to 1/1024) is a whole number of them.
pub const WHOLE: i64 = 1024;
pub const VOICES: [&str; 2] = ["Vocal", "Ins"];
const HEADS: [&str; 2] = ["V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"", "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\""];
/// Lengths a token may have, in units of L:.
const LENGTHS: [i64; 11] = [48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1];
/// Chord kinds, as they are written behind the root.
pub const CHORDS: [&str; 15] = ["", "m", "dim", "aug", "7", "maj7", "m7", "dim7", "m7b5", "sus4", "sus2", "6", "m6", "7sus4", "m(maj7)"];
/// ... as steps of the major scale on their root.
const STEPS: [&str; 15] = ["1 3 5", "1 b3 5", "1 b3 b5", "1 3 #5", "1 3 5 b7", "1 3 5 7", "1 b3 5 b7", "1 b3 b5 bb7", "1 b3 b5 b7", "1 4 5", "1 2 5", "1 3 5 6", "1 b3 5 6", "1 4 5 b7", "1 b3 5 7"];
const LETTERS: &str = "CDEFGAB";
const NATURAL: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
/// A name is a place on the line of fifths, .. Bb F C G D A E B F# .., with C at 0: a fifth is seven semitones and four letters up, seven fifths are the same letter with one more sharp.
/// The places of the letters, and so of the steps 1 to 7 of a major scale above its first.
const FIFTHS: [i32; 7] = [0, 2, 4, -1, 1, 3, 5];
const MAJOR: [&str; 15] = ["Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"];
const MINOR: [&str; 15] = ["Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m"];
/// The tonics the transcriber names, by pitch.
pub const TONIC_MAJOR: [&str; 12] = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
pub const TONIC_MINOR: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "Bb", "B"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Note {
    pub at: i64,
    pub len: i64,
    pub pitch: i32,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    pub at: i64,
    pub len: i64,
    pub meter: (u32, u32),
    /// what begins here ("verse", "chorus" ..)
    pub labels: Vec<String>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    pub bpm: u32,
    /// L:1/unit
    pub unit: i64,
    pub bars: Vec<Bar>,
    /// from the first bar on
    pub keys: Vec<(i64, String)>,
    /// where the harmony changes ("": none from there on)
    pub chords: Vec<(i64, String)>,
    pub voices: [Vec<Note>; 2],
}

/// Sharps (flats: below 0) of a key.
pub fn sharps(key: &str) -> Result<i32> {
    let l = if key.ends_with('m') { &MINOR } else { &MAJOR };
    l.iter().position(|k| *k == key).map(|i| i as i32 - 7).ok_or_else(|| anyhow!("no key {key:?}: a major or minor one, as C, F#, Bbm"))
}
/// ... for each letter from C on.
fn signature(key: &str) -> Result<[i32; 7]> {
    let n = sharps(key)?;
    let mut a = [0; 7];
    for c in (if n > 0 { "FCGDAEB" } else { "BEADGCF" }).chars().take(n.unsigned_abs() as usize) {
        a[LETTERS.find(c).unwrap()] = n.signum();
    }
    Ok(a)
}
/// "F#" -> its letter's number, its accidental, its pitch (0 .. 11).
fn named(name: &str) -> Option<(usize, i32, i32)> {
    let l = LETTERS.find(name.chars().next()?)?;
    let a = match &name[1..] { "" => 0, "#" => 1, "##" => 2, "b" => -1, "bb" => -2, _ => return None };
    Some((l, a, (NATURAL[l] + a).rem_euclid(12)))
}
fn accidental(a: i32) -> &'static str {
    ["bb", "b", "", "#", "##"][(a + 2) as usize]
}

/// A chord symbol's parts: root, kind as written, bass. The transcriber writes the kinds of [`CHORDS`]; people (the makers too) write others the model has
/// seen in words, as maj9 or m11.
pub fn chord_parts(c: &str) -> Option<(&str, &str, Option<&str>)> {
    let n = 1 + c.get(1..)?.bytes().take(2).take_while(|b| *b == c.as_bytes()[1] && matches!(b, b'#' | b'b')).count();
    // ("Bb" is a root with a flat; "Bdim" is none)
    let (root, rest) = c.split_at(n);
    named(root)?;
    let (kind, bass) = match rest.split_once('/') { Some((k, b)) => (k, Some(b)), None => (rest, None) };
    if let Some(b) = bass {
        named(b)?;
    }
    let known = CHORDS.contains(&kind) || (kind.len() <= 12 && kind.starts_with(['m', 'M', 'd', 'a', 's', '6', '7', '9', '1', '5', '(', '+', 'o']) && kind.chars().all(|c| "majindusg+-#bo()0123456789M,".contains(c)));
    known.then_some((root, kind, bass))
}
/// The kind of [`CHORDS`] whose third, fifth and seventh a kind has (for the spelling of its root).
fn like(kind: &str) -> usize {
    CHORDS.iter().position(|q| *q == kind).unwrap_or(if kind.starts_with('m') && !kind.starts_with("maj") { 6 } else if kind.starts_with("maj") { 5 } else if kind.contains("sus") { 13 } else { 4 })
}

/// The letter (0 .. 6 for C .. B) and the accidental (sharps, flats negative) of a place on the line of fifths.
fn name_at(place: i32) -> (usize, i32) {
    ((4 * place).rem_euclid(7) as usize, (place + 1).div_euclid(7))
}
/// How a pitch (0 .. 11) is called in a key of `sharps`: letter and accidental.
fn in_key(sharps: i32, pitch: i32) -> (usize, i32) {
    // Twelve places in a row have each pitch once. Seven fifths are one semitone up, so `7 * pitch` is a place of the pitch; the others lie twelve apart.
    let first = sharps - 2;
    name_at(first + (7 * pitch - first).rem_euclid(12))
}
fn called((letter, a): (usize, i32)) -> String {
    format!("{}{}", &LETTERS[letter..=letter], accidental(a))
}
/// How many fifths a step such as `b7` lies above the root.
fn step(name: &str) -> i32 {
    let fifths = |c| match c {
        'b' => -7,
        '#' => 7,
        digit => FIFTHS[digit as usize - '1' as usize],
    };
    name.chars().map(fifths).sum()
}

/// How the root of a chord is spelled in a key: the way that brings the chord's tones nearest to the key's own seven.
pub fn spelled(pitch: i32, kind: usize, sharps: i32) -> String {
    let outside = |place: i32| (sharps - 1 - place).max(place - (sharps + 5)).max(0);
    let far = |root: i32| outside(root) + STEPS[kind].split(' ').map(|s| outside(root + step(s))).sum::<i32>();
    let of = |natural: i32| (-2..=2).map(|accidental| natural + 7 * accidental).find(|place| (7 * place - pitch).rem_euclid(12) == 0);
    // Some letter always reaches the pitch, and of equals the first is taken.
    called(name_at(FIFTHS.iter().filter_map(|&n| of(n)).min_by_key(|&place| far(place)).unwrap_or(0)))
}

/// The pitch so many letters and semitones above another, as it is written (where that takes more than two accidentals: by its simplest name).
pub fn above(root: &str, letters: usize, semitones: i32) -> String {
    let Some((l, a, p)) = named(root) else { return String::new() };
    let (to, target) = ((l + letters) % 7, (p + semitones).rem_euclid(12));
    let d = (target - NATURAL[to] + 6).rem_euclid(12) - 6;
    if d.abs() <= 2 {
        return format!("{}{}", &LETTERS[to..=to], accidental(d));
    }
    called(in_key(if a > 0 { 1 } else { -4 }, target))
}

impl Score {
    // ---------------------------------------------------------------- reading
    /// A score as YuE2 has it. The error names the line and what is not of that form.
    pub fn read(text: &str) -> Result<Score> {
        let lines: Vec<&str> = text.trim_end().lines().map(str::trim_end).collect();
        let head = |i: usize, p: &str| lines.get(i).and_then(|l| l.strip_prefix(p)).ok_or_else(|| anyhow!("line {}: a score begins with X:1, T:, M:, L:, Q:, its two voices and K:; {p} is missing", i + 1));
        head(0, "X:")?;
        head(1, "T:")?;
        let meter = |s: &str, at: usize| -> Result<(u32, u32)> {
            let m = match s.trim() { "C" => "4/4", "C|" => "2/2", m => m };
            let (n, d) = m.split_once('/').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).ok_or_else(|| anyhow!("line {at}: the meter {s:?} is no fraction"))?;
            if n == 0 || n > 64 || !u32::is_power_of_two(d) || d > 256 {
                bail!("line {at}: the meter {s:?}");
            }
            Ok((n, d))
        };
        let first = meter(head(2, "M:")?, 3)?;
        let unit: i64 = head(3, "L:1/")?.trim().parse().ok().filter(|u: &i64| (1..=WHOLE).contains(u) && u.count_ones() == 1).ok_or_else(|| anyhow!("line 4: L:1/32 or another power of two"))?;
        let bpm: u32 = head(4, "Q:1/4=")?.trim().parse().ok().filter(|b| (1..=1000).contains(b)).ok_or_else(|| anyhow!("line 5: the tempo is a whole number of quarter notes a minute"))?;
        for (i, h) in HEADS.iter().enumerate() {
            if lines.get(5 + i) != Some(h) {
                bail!("line {}: the voices are {:?} and {:?}", 6 + i, HEADS[0], HEADS[1]);
            }
        }
        let key = head(7, "K:")?.trim().to_owned();
        sharps(&key).map_err(|e| anyhow!("line 8: {e}"))?;
        let mut s = Score { bpm, unit, bars: vec![], keys: vec![(0, key.clone())], chords: vec![], voices: [vec![], vec![]] };
        struct V { meter: (u32, u32), key: String, at: i64, bars: Vec<(i64, i64, (u32, u32))>, keys: Vec<(i64, String)>, tie: Option<(i32, i32)> }
        let new = || V { meter: first, key: key.clone(), at: 0, bars: vec![], keys: vec![(0, key.clone())], tie: None };
        let mut v = [new(), new()];
        let (mut labels, mut said): (Vec<(usize, String)>, Vec<(i64, String)>) = (vec![], vec![]);
        let mut i = 8;
        while i < lines.len() {
            while let Some(l) = lines.get(i).and_then(|l| l.strip_prefix('%')) {
                labels.push((v[0].bars.len(), l.trim().to_owned()));
                i += 1;
            }
            if i >= lines.len() {
                bail!("line {i}: nothing follows the section {:?}", labels.last().map(|l| l.1.as_str()).unwrap_or_default());
            }
            for (w, name) in VOICES.iter().enumerate() {
                if lines.get(i).and_then(|l| l.strip_prefix("V:")).map(str::trim) != Some(name) {
                    bail!("line {}: V: {name} is due here: every group of bars has both voices", i + 1);
                }
                i += 1;
                let x = &mut v[w];
                while let Some(l) = lines.get(i) {
                    if let Some(m) = l.strip_prefix("M:") {
                        x.meter = meter(m, i + 1)?;
                    } else if let Some(k) = l.strip_prefix("K:") {
                        sharps(k.trim()).map_err(|e| anyhow!("line {}: {e}", i + 1))?;
                        x.key = k.trim().to_owned();
                        x.keys.push((x.at, x.key.clone()));
                    } else {
                        break;
                    }
                    i += 1;
                }
                let line = lines.get(i).ok_or_else(|| anyhow!("line {}: the bars of {name} are missing", i + 1))?;
                let body = line.strip_suffix('|').ok_or_else(|| anyhow!("line {}: a line of music ends with a bar line", i + 1))?;
                for b in body.split('|') {
                    let b = b.trim();
                    let rests = if b == "Z" { Some(1) } else { b.strip_prefix('Z').and_then(|n| n.parse::<i64>().ok()).filter(|n| (1..=64).contains(n)) };
                    let len = WHOLE * i64::from(x.meter.0) / i64::from(x.meter.1);
                    let place = |x: &V| format!("line {}, bar {} of {name}", i + 1, x.bars.len() + 1);
                    if let Some(n) = rests {
                        if x.tie.is_some() {
                            bail!("{}: a tie into a rest", place(x));
                        }
                        for _ in 0..n {
                            x.bars.push((x.at, len, x.meter));
                            x.at += len;
                        }
                        continue;
                    }
                    if b.is_empty() {
                        bail!("{}: an empty bar (|| and |: are not known here)", place(x));
                    }
                    let at = place(x);
                    let mut t = 0;
                    let mut local: [Option<i32>; 7] = [None; 7];
                    let mut sig = signature(&x.key)?;
                    let c: Vec<char> = b.chars().collect();
                    let mut p = 0;
                    while p < c.len() {
                        if c[p].is_whitespace() {
                            p += 1;
                            continue;
                        }
                        let until = |p: usize, e: char| c[p..].iter().position(|x| *x == e).map(|n| c[p..p + n].iter().collect::<String>());
                        if t >= len {
                            bail!("{at}: more than {}/{} holds", x.meter.0, x.meter.1);
                        }
                        if c[p] == '"' {
                            let q = until(p + 1, '"').ok_or_else(|| anyhow!("{at}: a chord without its second quote"))?;
                            if chord_parts(&q).is_none() {
                                bail!("{at}: the chord {q:?} is none: a root from C to B with # or b, its kind ({} ..), a bass behind /", CHORDS[1..].join(" "));
                            }
                            if w == 1 {
                                bail!("{at}: chords stand in the voice Vocal");
                            }
                            p += q.chars().count() + 2;
                            said.push((x.at + t, q));
                            continue;
                        }
                        if c[p] == '[' && c.get(p + 1) == Some(&'K') && c.get(p + 2) == Some(&':') {
                            let k = until(p + 3, ']').ok_or_else(|| anyhow!("{at}: [K: without ]"))?;
                            sig = signature(k.trim()).map_err(|e| anyhow!("{at}: {e}"))?;
                            local = [None; 7];
                            p += k.chars().count() + 4;
                            x.key = k.trim().to_owned();
                            x.keys.push((x.at + t, x.key.clone()));
                            continue;
                        }
                        let from = p;
                        let mut acc: Option<i32> = None;
                        while let Some(a) = c.get(p).and_then(|c| match c { '^' => Some(1), '_' => Some(-1), '=' => Some(0), _ => None }) {
                            acc = Some(acc.unwrap_or(0) + a);
                            p += 1;
                        }
                        let n = *c.get(p).unwrap_or(&' ');
                        p += 1;
                        let rest = n == 'z';
                        let letter = LETTERS.find(n.to_ascii_uppercase());
                        if !(rest || letter.is_some()) || acc.is_some_and(|a| a.abs() > 2) {
                            bail!("{at}: {:?} is nothing this form of ABC has (single notes, z rests, ties, chords in quotes)", c[from..c.len().min(from + 12)].iter().collect::<String>());
                        }
                        let mut oct = 0i32;
                        while let Some(o) = c.get(p).and_then(|c| match c { '\'' => Some(1), ',' => Some(-1), _ => None }) {
                            oct += o;
                            p += 1;
                        }
                        let d: String = c[p..].iter().take_while(|c| c.is_ascii_digit()).collect();
                        p += d.len();
                        let units: i64 = if d.is_empty() { 1 } else { d.parse().unwrap_or(0) };
                        if units < 1 || matches!(c.get(p), Some('/' | '<' | '>')) {
                            bail!("{at}: lengths are whole numbers of 1/{unit} notes");
                        }
                        let dur = units * WHOLE / unit;
                        let tie = c.get(p) == Some(&'-');
                        p += usize::from(tie);
                        if t + dur > len {
                            bail!("{at}: more than {}/{} holds", x.meter.0, x.meter.1);
                        }
                        if rest {
                            if tie || acc.is_some() || oct != 0 || x.tie.is_some() {
                                bail!("{at}: a rest takes no accidental, octave or tie");
                            }
                        } else {
                            let l = letter.unwrap();
                            let written = 60 + NATURAL[l] + if n.is_lowercase() { 12 } else { 0 } + 12 * oct;
                            // (an accidental holds for its letter in every octave until the bar ends)
                            let a = acc.or(local[l]).unwrap_or(sig[l]);
                            if acc.is_some() {
                                local[l] = acc;
                            }
                            let mut pitch = written + a;
                            if let Some((old, w0)) = x.tie {
                                if acc.is_none() && w0 == written {
                                    pitch = old;
                                }
                                if pitch != old {
                                    bail!("{at}: a tie between two different notes");
                                }
                                s.voices[w].last_mut().unwrap().len += dur;
                            } else {
                                if !(0..=127).contains(&pitch) {
                                    bail!("{at}: a note out of range");
                                }
                                s.voices[w].push(Note { at: x.at + t, len: dur, pitch });
                            }
                            x.tie = tie.then_some((pitch, written));
                        }
                        t += dur;
                    }
                    if t != len {
                        bail!("{at}: {} of {}/{} is filled", in_units(t, unit), x.meter.0, x.meter.1);
                    }
                    x.bars.push((x.at, len, x.meter));
                    x.at += len;
                }
                i += 1;
            }
            if v[0].bars != v[1].bars {
                bail!("line {i}: the two voices do not have the same bars here ({} and {})", v[0].bars.len(), v[1].bars.len());
            }
        }
        if v.iter().any(|x| x.tie.is_some()) {
            bail!("the score ends in a tie");
        }
        if v[0].bars.is_empty() {
            bail!("a score without bars");
        }
        if v[0].keys != v[1].keys {
            bail!("the two voices change key at different places");
        }
        s.bars = v[0].bars.iter().enumerate().map(|(k, b)| Bar { at: b.0, len: b.1, meter: b.2, labels: labels.iter().filter(|l| l.0 == k).map(|l| l.1.clone()).collect() }).collect();
        s.keys = vec![];
        for k in &v[0].keys {
            if s.keys.last().is_some_and(|l| l.0 == k.0) {
                s.keys.pop();
            }
            if s.keys.last().is_none_or(|l| l.1 != k.1) {
                s.keys.push(k.clone());
            }
        }
        // a chord stands at the head of every bar it sounds in: a bar without one there has none
        for b in &s.bars {
            let here: Vec<_> = said.iter().filter(|c| c.0 >= b.at && c.0 < b.at + b.len).cloned().collect();
            if here.first().is_none_or(|c| c.0 > b.at) && s.chords.last().is_some_and(|c| !c.1.is_empty()) {
                s.chords.push((b.at, String::new()));
            }
            for c in here {
                if s.chords.last().is_none_or(|l| l.1 != c.1) {
                    s.chords.push(c);
                }
            }
        }
        Ok(s)
    }

    pub fn end(&self) -> i64 {
        self.bars.last().map_or(0, |b| b.at + b.len)
    }
    pub fn seconds(&self) -> f64 {
        self.end() as f64 * 4.0 / WHOLE as f64 * 60.0 / f64::from(self.bpm)
    }
    pub fn key_at(&self, t: i64) -> &str {
        self.keys.iter().rev().find(|k| k.0 <= t).or(self.keys.first()).map_or("C", |k| k.1.as_str())
    }
    pub fn chord_at(&self, t: i64) -> &str {
        self.chords.iter().rev().find(|k| k.0 <= t).map_or("", |k| k.1.as_str())
    }

    // ---------------------------------------------------------------- writing
    /// The score as the makers' writer has it.
    pub fn write(&self) -> Result<String> {
        if self.bars.is_empty() {
            bail!("a score without bars");
        }
        // the smallest unit everything is a whole number of, no larger than the one it came with
        let mut unit = self.unit;
        let all = self.voices.iter().flatten().flat_map(|n| [n.at, n.at + n.len]).chain(self.chords.iter().map(|c| c.0)).chain(self.keys.iter().map(|k| k.0)).chain(self.bars.iter().map(|b| b.at));
        for t in all {
            while t % (WHOLE / unit) != 0 {
                unit *= 2;
            }
        }
        let u = WHOLE / unit;
        let mut out = format!("X:1\nT:\nM:{}/{}\nL:1/{unit}\nQ:1/4={}\n{}\n{}\nK:{}\n", self.bars[0].meter.0, self.bars[0].meter.1, self.bpm, HEADS[0], HEADS[1], self.key_at(self.bars[0].at));
        let (mut meter, mut key) = (self.bars[0].meter, self.key_at(self.bars[0].at).to_owned());
        let mut i = 0;
        while i < self.bars.len() {
            let b = &self.bars[i];
            let here = self.key_at(b.at).to_owned();
            let (new_meter, new_key) = (b.meter != meter, here != key);
            for l in &b.labels {
                out += &format!("% {l}\n");
            }
            let mut n = 1;
            let mut last = self.key_at(b.at + b.len - 1).to_owned();
            while n < 4 && i + n < self.bars.len() {
                let c = &self.bars[i + n];
                if c.meter != b.meter || !c.labels.is_empty() || self.key_at(c.at) != last {
                    break;
                }
                last = self.key_at(c.at + c.len - 1).to_owned();
                n += 1;
            }
            for w in 0..2 {
                out += &format!("V: {}\n", VOICES[w]);
                if new_meter {
                    out += &format!("M:{}/{}\n", b.meter.0, b.meter.1);
                }
                if new_key {
                    out += &format!("K:{here}\n");
                }
                let mut rests = 0;
                let flush = |out: &mut String, rests: &mut i32| {
                    if *rests > 0 {
                        *out += &if *rests > 1 { format!("Z{rests}|") } else { "Z|".to_owned() };
                    }
                    *rests = 0;
                };
                for b in &self.bars[i..i + n] {
                    match self.bar(w, b, u)? {
                        None => rests += 1,
                        Some(t) => {
                            flush(&mut out, &mut rests);
                            out += &t;
                            out.push('|');
                        }
                    }
                }
                flush(&mut out, &mut rests);
                out.push('\n');
            }
            (meter, key) = (b.meter, last);
            i += n;
        }
        Ok(out)
    }

    /// One bar of a voice (None: a rest and nothing else).
    fn bar(&self, w: usize, b: &Bar, u: i64) -> Result<Option<String>> {
        let end = b.at + b.len;
        let inside = |t: i64| t > b.at && t < end;
        let mut cuts: Vec<i64> = vec![b.at, end];
        let notes: Vec<Note> = self.voices[w].iter().filter(|n| n.at < end && n.at + n.len > b.at).copied().collect();
        for p in notes.windows(2) {
            if p[0].at + p[0].len > p[1].at {
                bail!("two notes of {} sound at once", VOICES[w]);
            }
        }
        cuts.extend(notes.iter().flat_map(|n| [n.at, n.at + n.len]).filter(|t| inside(*t)));
        cuts.extend(self.keys.iter().map(|k| k.0).filter(|t| inside(*t)));
        if w == 0 {
            cuts.extend(self.chords.iter().map(|k| k.0).filter(|t| inside(*t)));
        }
        cuts.sort_unstable();
        cuts.dedup();
        let mut key = self.key_at(b.at).to_owned();
        let mut sig = signature(&key)?;
        let mut local: [Option<i32>; 7] = [None; 7];
        let (mut out, mut plain) = (String::new(), notes.is_empty());
        for p in cuts.windows(2) {
            let (t, e) = (p[0], p[1]);
            if self.key_at(t) != key {
                key = self.key_at(t).to_owned();
                sig = signature(&key)?;
                local = [None; 7];
                out += &format!("[K:{key}]");
                plain = false;
            }
            if w == 0 && (t == b.at || self.chords.iter().any(|c| c.0 == t)) {
                let c = self.chord_at(t);
                if !c.is_empty() {
                    out += &format!("\"{c}\"");
                    plain = false;
                }
            }
            let note = notes.iter().find(|n| n.at <= t && n.at + n.len > t);
            let text = note.map_or("z".to_owned(), |n| written(n.pitch, sharps(&key).unwrap_or(0), &sig, &mut local));
            if (e - t) % u != 0 {
                bail!("a length that is no whole number of 1/{} notes", WHOLE / u);
            }
            let mut left = (e - t) / u;
            while left > 0 {
                let k = *LENGTHS.iter().find(|l| **l <= left).unwrap();
                left -= k;
                out += &text_once(&text, out.len(), k);
                if note.is_some_and(|n| left > 0 || n.at + n.len > e) {
                    out.push('-');
                }
            }
        }
        Ok(if plain { None } else { Some(out) })
    }

    // ---------------------------------------------------------------- changing
    pub fn strip_chords(&mut self) {
        self.chords.clear();
    }
    /// One voice alone; the other rests.
    pub fn keep(&mut self, voice: usize) {
        self.voices[1 - voice].clear();
    }
    /// The sung melody played: its notes go to `Ins`, whose own ones stay where the voice rests.
    pub fn instrumental(&mut self) {
        let sung = std::mem::take(&mut self.voices[0]);
        let mut all = sung.clone();
        for n in std::mem::take(&mut self.voices[1]) {
            let mut left = vec![(n.at, n.at + n.len)];
            for s in &sung {
                left = left.into_iter().flat_map(|(a, b)| if s.at + s.len <= a || s.at >= b { vec![(a, b)] } else { [(a, s.at), (s.at + s.len, b)].into_iter().filter(|(a, b)| a < b).collect() }).collect();
            }
            all.extend(left.into_iter().map(|(a, b)| Note { at: a, len: b - a, pitch: n.pitch }));
        }
        all.sort_unstable();
        self.voices[1] = all;
    }
    /// So many semitones up (below 0: down): notes, keys and chords.
    pub fn transpose(&mut self, by: i32) -> Result<()> {
        if by == 0 {
            return Ok(());
        }
        for n in self.voices.iter_mut().flatten() {
            n.pitch += by;
            if !(0..=127).contains(&n.pitch) {
                bail!("{by} semitones take a note out of range");
            }
        }
        let old = self.keys.clone();
        for k in &mut self.keys {
            let minor = k.1.ends_with('m');
            let p = named(k.1.trim_end_matches('m')).ok_or_else(|| anyhow!("no key {:?}", k.1))?.2;
            let i = (p + by).rem_euclid(12) as usize;
            k.1 = if minor { format!("{}m", TONIC_MINOR[i]) } else { TONIC_MAJOR[i].to_owned() };
        }
        let _ = old;
        let keys = self.keys.clone();
        for c in &mut self.chords {
            if c.1.is_empty() {
                continue;
            }
            let (root, kind, bass) = chord_parts(&c.1).ok_or_else(|| anyhow!("no chord {:?}", c.1))?;
            let s = sharps(keys.iter().rev().find(|k| k.0 <= c.0).map_or("C", |k| k.1.as_str()))?;
            let up = |n: &str| (named(n).map_or(0, |n| n.2) + by).rem_euclid(12);
            let bass = bass.map(|b| format!("/{}", called(in_key(s, up(b))))).unwrap_or_default();
            c.1 = format!("{}{kind}{bass}", spelled(up(root), like(kind), s));
        }
        Ok(())
    }
    /// The bars [a, b) alone, or without them; what sounds over the cut ends there.
    pub fn cut(&mut self, a: usize, b: usize, keep: bool) -> Result<()> {
        let n = self.bars.len();
        if a >= b || b > n || (!keep && b - a == n) {
            bail!("bars {} to {b} of {n}", a + 1);
        }
        let ranges: Vec<(usize, usize)> = if keep { vec![(a, b)] } else { vec![(0, a), (b, n)] };
        let old = self.clone();
        self.bars.clear();
        self.voices = [vec![], vec![]];
        let (mut keys, mut chords): (Vec<(i64, String)>, Vec<(i64, String)>) = (vec![], vec![]);
        let mut t = 0;
        for (a, b) in ranges.into_iter().filter(|r| r.0 < r.1) {
            let (from, to) = (old.bars[a].at, old.bars[b - 1].at + old.bars[b - 1].len);
            for (i, x) in old.bars[a..b].iter().enumerate() {
                let mut x = x.clone();
                x.at += t - from;
                if i == 0 && x.labels.is_empty() {
                    x.labels.extend(old.bars[..a].iter().rev().find_map(|b| b.labels.last().cloned()));
                }
                self.bars.push(x);
            }
            for w in 0..2 {
                self.voices[w].extend(old.voices[w].iter().filter(|n| n.at < to && n.at + n.len > from).map(|n| {
                    let (x, y) = (n.at.max(from), (n.at + n.len).min(to));
                    Note { at: x + t - from, len: y - x, pitch: n.pitch }
                }));
            }
            for (l, src, now) in [(&mut keys, &old.keys, old.key_at(from)), (&mut chords, &old.chords, old.chord_at(from))] {
                if l.last().map_or(!now.is_empty(), |k| k.1 != now) {
                    l.push((t, now.to_owned()));
                }
                l.extend(src.iter().filter(|k| k.0 > from && k.0 < to).map(|k| (k.0 + t - from, k.1.clone())));
            }
            t += to - from;
        }
        (self.keys, self.chords) = (keys, chords);
        Ok(())
    }

    /// Whether the melody (and the bars) of two scores are the same, whatever the harmony; the first difference.
    #[cfg(test)]
    pub fn melody_differs(&self, o: &Score) -> Option<String> {
        if self.bars.iter().map(|b| (b.at, b.len)).ne(o.bars.iter().map(|b| (b.at, b.len))) {
            return Some(format!("{} bars and {}", self.bars.len(), o.bars.len()));
        }
        (0..2).find_map(|w| {
            let k = self.voices[w].iter().zip(&o.voices[w]).position(|(a, b)| a != b).or((self.voices[w].len() != o.voices[w].len()).then_some(self.voices[w].len().min(o.voices[w].len())))?;
            let at = self.voices[w].get(k).or(o.voices[w].get(k))?.at;
            Some(format!("{}, bar {}", VOICES[w], self.bars.iter().rposition(|b| b.at <= at).unwrap_or(0) + 1))
        })
    }
}

fn text_once(note: &str, _at: usize, k: i64) -> String {
    if k == 1 { note.to_owned() } else { format!("{note}{k}") }
}
fn in_units(t: i64, unit: i64) -> String {
    format!("{} units of 1/{unit}", t * unit / WHOLE)
}

/// A note, `pitch` as in MIDI (60 = `C`). `sig` is the key's accidental of each letter, `bar` those written in the bar so far; it is kept up.
fn written(pitch: i32, sharps: i32, sig: &[i32; 7], bar: &mut [Option<i32>; 7]) -> String {
    let (letter, a) = in_key(sharps, pitch.rem_euclid(12));
    let mut out = String::new();
    if bar[letter].unwrap_or(sig[letter]) != a {
        bar[letter] = Some(a);
        out += ["__", "_", "=", "^", "^^"][(a + 2) as usize];
    }
    let name = &LETTERS[letter..=letter];
    // The octave of the letter as written, counted from the one of middle C.
    let octave = (pitch - a).div_euclid(12) - 5;
    if octave > 0 {
        out += &name.to_lowercase();
        out += &"'".repeat(octave as usize - 1);
    } else {
        out += name;
        out += &",".repeat(-octave as usize);
    }
    out
}
