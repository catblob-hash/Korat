//! A voice as OmniVoice's own code saves it (`VoiceClonePrompt.save`): torch.save of {"format_version": 1, "ref_audio_tokens": whole numbers [books][frames], "ref_text", "ref_rms"}, a zip
//! file with a pickle in it. Read as data: a small machine that builds numbers, texts, tuples and dicts and knows the one constructor of a tensor; nothing of the file is run.

use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;

/// OmniVoice's codec has 8 books of 1024 sounds
pub const BOOKS: usize = 8;
const CODES: i64 = 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct Saved {
    /// [frames][books]
    pub codes: Vec<i32>,
    pub frames: usize,
    pub words: String,
    /// how loud the recording was
    pub loud: f32,
}

/// Whether these bytes are a file of torch.save's.
pub fn is(b: &[u8]) -> bool {
    b.starts_with(b"PK\x03\x04") && b.windows(8).take(4096).any(|w| w == b"data.pkl")
}

pub fn read(b: &[u8]) -> Result<Saved> {
    let files = stored(b).ok_or_else(|| anyhow!("the voice file is broken: no list of what is in it"))?;
    let (name, pkl) = files.iter().find(|f| f.0.ends_with("data.pkl")).ok_or_else(|| anyhow!("no voice of OmniVoice's: it has no data.pkl"))?;
    let root = name.trim_end_matches("data.pkl");
    let not = || anyhow!("no voice of OmniVoice's (VoiceClonePrompt.save): format_version, ref_audio_tokens, ref_text and ref_rms are to be in it");
    let P::Dict(d) = Machine::default().run(pkl)? else { return Err(not()) };
    let at = |k: &str| d.iter().find(|e| matches!(&e.0, P::Text(t) if t == k)).map(|e| &e.1);
    let version = match at("format_version") { Some(P::Int(v)) => *v, _ => return Err(not()) };
    if version != 1 {
        bail!("a voice of OmniVoice's in format {version}: 1 is what is known");
    }
    let (Some(P::Tensor(t)), Some(P::Text(words))) = (at("ref_audio_tokens"), at("ref_text")) else { return Err(not()) };
    let loud = match at("ref_rms") { Some(P::Real(v)) => *v as f32, Some(P::Int(v)) => *v as f32, _ => return Err(not()) };
    let (&[books, frames], &[by, on]) = (&t.shape[..], &t.stride[..]) else { return Err(not()) };
    if books != BOOKS || frames == 0 || frames > 1 << 20 || !(0.0..=16.0).contains(&loud) {
        bail!("a voice of {books} books and {frames} frames: OmniVoice's have {BOOKS} books");
    }
    let bytes = match t.kind.as_str() { "LongStorage" => 8, "IntStorage" => 4, "ShortStorage" => 2, k => bail!("codes as a {k}: whole numbers were to come") };
    let data = files.iter().find(|f| f.0 == format!("{root}data/{}", t.file)).ok_or_else(not)?.1;
    let mut codes = Vec::with_capacity(books * frames);
    for f in 0..frames {
        for k in 0..books {
            let i = k.checked_mul(by).and_then(|a| f.checked_mul(on)?.checked_add(a)?.checked_add(t.offset)?.checked_mul(bytes)).ok_or_else(not)?;
            let w = data.get(i..i.saturating_add(bytes)).ok_or_else(|| anyhow!("the voice file is broken: codes are missing"))?;
            let v = match bytes { 8 => i64::from_le_bytes(w.try_into()?), 4 => i32::from_le_bytes(w.try_into()?) as i64, _ => i16::from_le_bytes(w.try_into()?) as i64 };
            if !(0..CODES).contains(&v) {
                bail!("the voice file has a code {v}: 0 to {} are what the codec knows", CODES - 1);
            }
            codes.push(v as i32);
        }
    }
    Ok(Saved { codes, frames, words: words.clone(), loud })
}

/// The files of a zip that are stored as they are (torch.save's all are), by its list at the end.
fn stored(b: &[u8]) -> Option<Vec<(String, &[u8])>> {
    let u16_ = |i: usize| Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?) as usize);
    let u32_ = |i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?) as usize);
    let end = (0..=b.len().checked_sub(22)?).rev().take(1 << 16).find(|&i| b[i..].starts_with(b"PK\x05\x06"))?;
    let (n, mut at) = (u16_(end + 10)?, u32_(end + 16)?);
    let mut out = Vec::new();
    for _ in 0..n {
        if !b.get(at..)?.starts_with(b"PK\x01\x02") {
            return None;
        }
        let (how, size, name, extra, note, head) = (u16_(at + 10)?, u32_(at + 24)?, u16_(at + 28)?, u16_(at + 30)?, u16_(at + 32)?, u32_(at + 42)?);
        let called = String::from_utf8_lossy(b.get(at + 46..at + 46 + name)?).into_owned();
        let from = head.checked_add(30)?.checked_add(u16_(head.checked_add(26)?)?)?.checked_add(u16_(head + 28)?)?;
        if how == 0 {
            out.push((called, b.get(from..from.checked_add(size)?)?));
        }
        at += 46 + name + extra + note;
    }
    Some(out)
}

#[derive(Debug, Clone)]
struct Tensor {
    kind: String,
    file: String,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

/// What a pickle can hold here.
#[derive(Debug, Clone)]
enum P {
    Mark,
    None,
    Bool,
    Int(i64),
    Real(f64),
    Text(String),
    Tuple(Vec<P>),
    Dict(Vec<(P, P)>),
    Global(String),
    /// a storage: its type, its file
    Storage(String, String),
    Tensor(Tensor),
    Other,
}

#[derive(Default)]
struct Machine {
    stack: Vec<P>,
    memo: HashMap<u32, P>,
}

impl Machine {
    fn pop(&mut self) -> Result<P> {
        self.stack.pop().ok_or_else(|| anyhow!("the voice file is broken: its pickle takes what is not there"))
    }
    fn from_mark(&mut self) -> Result<Vec<P>> {
        let i = self.stack.iter().rposition(|p| matches!(p, P::Mark)).ok_or_else(|| anyhow!("the voice file is broken: its pickle has lost a mark"))?;
        let l = self.stack.split_off(i + 1);
        self.stack.pop();
        Ok(l)
    }
    fn keep(&mut self, k: u32) -> Result<()> {
        let v = self.stack.last().cloned().ok_or_else(|| anyhow!("the voice file is broken"))?;
        self.memo.insert(k, v);
        Ok(())
    }
    fn put(&mut self, new: Vec<P>) -> Result<()> {
        let Some(P::Dict(d)) = self.stack.last_mut() else { bail!("the voice file is broken: entries of no dict") };
        let mut l = new.into_iter();
        while let (Some(k), Some(v)) = (l.next(), l.next()) {
            d.push((k, v));
        }
        Ok(())
    }

    fn run(mut self, b: &[u8]) -> Result<P> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8]> {
            let s = at.checked_add(n).and_then(|e| b.get(at..e)).ok_or_else(|| anyhow!("the voice file is broken: its pickle ends in the middle"))?;
            at += n;
            Ok(s)
        };
        let small = |s: &[u8]| s.iter().rev().fold(0u32, |a, v| a << 8 | *v as u32);
        let text = |s: &[u8]| P::Text(String::from_utf8_lossy(s).into_owned());
        loop {
            let op = take(1)?[0];
            match op {
                0x80 => drop(take(1)?),                                       // PROTO
                0x95 => drop(take(8)?),                                       // FRAME
                b'.' => return self.pop(),
                b'(' => self.stack.push(P::Mark),
                b'}' => self.stack.push(P::Dict(Vec::new())),
                b')' => self.stack.push(P::Tuple(Vec::new())),
                b'N' => self.stack.push(P::None),
                0x88 | 0x89 => self.stack.push(P::Bool),
                b'K' => { let v = take(1)?[0]; self.stack.push(P::Int(v as i64)) }
                b'M' => { let v = small(take(2)?); self.stack.push(P::Int(v as i64)) }
                b'J' => { let v = small(take(4)?) as i32; self.stack.push(P::Int(v as i64)) }
                0x8a => {                                                     // LONG1
                    let n = take(1)?[0] as usize;
                    let s = take(n)?;
                    if n > 8 { bail!("the voice file has a number too long to be one of its") }
                    let mut w = [if s.last().is_some_and(|v| *v > 127) { 255u8 } else { 0 }; 8];
                    w[..n].copy_from_slice(s);
                    self.stack.push(P::Int(i64::from_le_bytes(w)));
                }
                b'G' => { let v = f64::from_be_bytes(take(8)?.try_into()?); self.stack.push(P::Real(v)) }
                b'X' => { let n = small(take(4)?) as usize; let s = text(take(n)?); self.stack.push(s) }
                0x8c => { let n = take(1)?[0] as usize; let s = text(take(n)?); self.stack.push(s) }
                b'q' => { let k = take(1)?[0] as u32; self.keep(k)? }
                b'r' => { let k = small(take(4)?); self.keep(k)? }
                0x94 => { let k = self.memo.len() as u32; self.keep(k)? }     // MEMOIZE
                b'h' | b'j' => {
                    let k = if op == b'h' { take(1)?[0] as u32 } else { small(take(4)?) };
                    let v = self.memo.get(&k).cloned().ok_or_else(|| anyhow!("the voice file is broken: its pickle asks for what it has not kept"))?;
                    self.stack.push(v);
                }
                b'c' => {
                    let mut name = [String::new(), String::new()];
                    for n in &mut name {
                        loop {
                            match take(1)?[0] { b'\n' => break, c => n.push(c as char) }
                            if n.len() > 200 { bail!("the voice file is broken: a name without an end") }
                        }
                    }
                    self.stack.push(P::Global(name.join(".")));
                }
                0x93 => {                                                     // STACK_GLOBAL
                    let (n, m) = (self.pop()?, self.pop()?);
                    self.stack.push(match (m, n) { (P::Text(m), P::Text(n)) => P::Global(m + "." + &n), _ => P::Other });
                }
                b't' => { let l = self.from_mark()?; self.stack.push(P::Tuple(l)) }
                0x85..=0x87 => {
                    let n = (op - 0x84) as usize;
                    if self.stack.len() < n { bail!("the voice file is broken") }
                    let l = self.stack.split_off(self.stack.len() - n);
                    self.stack.push(P::Tuple(l));
                }
                b's' => { let (v, k) = (self.pop()?, self.pop()?); self.put(vec![k, v])? }
                b'u' => { let l = self.from_mark()?; self.put(l)? }
                // ("storage", its type, the file, where it was, how many)
                b'Q' => {
                    let P::Tuple(l) = self.pop()? else { bail!("the voice file has a reference that is none") };
                    self.stack.push(match &l[..] {
                        [P::Text(s), P::Global(t), P::Text(f), ..] if s == "storage" => P::Storage(t.rsplit('.').next().unwrap_or("").to_owned(), f.clone()),
                        _ => P::Other,
                    });
                }
                b'R' => {
                    let (args, f) = (self.pop()?, self.pop()?);
                    let whole = |p: &P| match p { P::Tuple(l) => l.iter().map(|v| if let P::Int(i) = v { usize::try_from(*i).ok() } else { None }).collect::<Option<Vec<usize>>>(), _ => None };
                    self.stack.push(match (&f, &args) {
                        (P::Global(f), P::Tuple(a)) if f == "torch._utils._rebuild_tensor_v2" => match &a[..] {
                            [P::Storage(kind, file), P::Int(o), shape, stride, ..] => match (whole(shape), whole(stride), usize::try_from(*o)) {
                                (Some(shape), Some(stride), Ok(offset)) if shape.len() == stride.len() => P::Tensor(Tensor { kind: kind.clone(), file: file.clone(), offset, shape, stride }),
                                _ => P::Other,
                            },
                            _ => P::Other,
                        },
                        _ => P::Other,
                    });
                }
                op => bail!("the voice file has a pickle of another kind (instruction {op:#x})"),
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// torch.save's file of a voice: what `python -c "torch.save({..}, 'v.pt')"` writes, byte by byte the same instructions
    pub(crate) fn file(version: u8, codes: &[i64], books: usize, words: &str, loud: f64) -> Vec<u8> {
        let frames = codes.len() / books;
        let mut p = vec![0x80, 2, b'}', b'q', 0, b'('];
        let text = |p: &mut Vec<u8>, s: &str| {
            p.push(b'X');
            p.extend((s.len() as u32).to_le_bytes());
            p.extend(s.as_bytes());
        };
        let int = |p: &mut Vec<u8>, v: usize| if v < 256 { p.extend([b'K', v as u8]) } else { p.push(b'M'); p.extend((v as u16).to_le_bytes()) };
        text(&mut p, "format_version");
        p.extend([b'K', version]);
        text(&mut p, "ref_audio_tokens");
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\nq\x01((");
        text(&mut p, "storage");
        p.extend(b"ctorch\nLongStorage\nq\x02");
        text(&mut p, "0");
        text(&mut p, "cpu");
        int(&mut p, codes.len());
        p.extend(b"tQK\x00");
        int(&mut p, books);
        int(&mut p, frames);
        p.push(0x86);
        int(&mut p, frames);
        p.extend([b'K', 1, 0x86, 0x89]);
        p.extend(b"ccollections\nOrderedDict\nq\x03)RtR");
        text(&mut p, "ref_text");
        text(&mut p, words);
        text(&mut p, "ref_rms");
        p.push(b'G');
        p.extend(loud.to_be_bytes());
        p.extend(b"u.");
        let raw: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (mut out, mut list) = (Vec::new(), Vec::new());
        let files = [("voice/data.pkl", &p[..]), ("voice/byteorder", b"little"), ("voice/data/0", &raw[..]), ("voice/version", b"3\n")];
        for (name, data) in files {
            let at = out.len() as u32;
            let sizes = |v: &mut Vec<u8>| {
                v.extend([0u8; 10]);                                          // flags, stored, time, date .. (crc: nobody looks)
                v.extend([0u8; 2]);
                v.extend((data.len() as u32).to_le_bytes());
                v.extend((data.len() as u32).to_le_bytes());
                v.extend((name.len() as u16).to_le_bytes());
            };
            out.extend(b"PK\x03\x04\0\0");
            sizes(&mut out);
            out.extend(5u16.to_le_bytes());
            out.extend(name.as_bytes());
            out.extend([0u8; 5]);                                             // (torch lines its data up with fields like this)
            out.extend(data);
            list.extend(b"PK\x01\x02\0\0\0\0");
            sizes(&mut list);
            list.extend([0u8; 12]);
            list.extend(at.to_le_bytes());
            list.extend(name.as_bytes());
        }
        let (at, n) = (out.len() as u32, list.len() as u32);
        out.extend(list);
        out.extend(b"PK\x05\x06\0\0\0\0");
        out.extend(4u16.to_le_bytes());
        out.extend(4u16.to_le_bytes());
        out.extend(n.to_le_bytes());
        out.extend(at.to_le_bytes());
        out.extend([0u8; 2]);
        out
    }

    #[test]
    fn a_saved_voice_is_read() {
        let codes: Vec<i64> = (0..8 * 300).map(|i| (i * 37) % 1024).collect();
        let b = file(1, &codes, 8, "Guten Tag.", 0.0625);
        assert!(is(&b));
        let v = read(&b).unwrap();
        assert_eq!((v.frames, v.words.as_str(), v.loud, v.codes.len()), (300, "Guten Tag.", 0.0625, 2400));
        assert_eq!(v.codes[8 * 5 + 3] as i64, codes[3 * 300 + 5]);
        // what is none, or broken anywhere
        assert!(read(&file(2, &codes, 8, "x", 0.1)).unwrap_err().to_string().contains("format 2"));
        assert!(read(&file(1, &codes, 4, "x", 0.1)).is_err());
        assert!(read(&file(1, &[2000; 80], 8, "x", 0.1)).unwrap_err().to_string().contains("2000"));
        assert!(!is(b"RIFF") && read(b"PK\x03\x04").is_err());
        for cut in (0..b.len()).step_by(7) {
            let _ = read(&b[..cut]);
            let mut o = b.clone();
            o[cut] ^= 0x55;
            let _ = read(&o);
        }
    }

    /// KORAT_VOICE_PT: a file that torch.save itself wrote, with codes (7 k + 3 f) % 1024, "Hello there.", 0.05
    #[test]
    fn as_torch_saves_it() {
        let Some(p) = std::env::var_os("KORAT_VOICE_PT") else { return };
        let v = read(&std::fs::read(p).unwrap()).unwrap();
        assert_eq!((v.words.as_str(), v.loud), ("Hello there.", 0.05));
        assert!((0..v.frames * 8).all(|i| v.codes[i] as usize == (7 * (i % 8) + 3 * (i / 8)) % 1024));
    }
}
