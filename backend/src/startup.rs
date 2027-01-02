//! Startup options as a node has them: one line, written as on a command line (`--temp 0.7 --top-k 20`). Words are apart at spaces and lines, together in '..' or ".."; `--name value` and
//! `--name=value` are the same; JSON needs no quotes; from a `#` on, a line is a remark. A language model's options: llm_params.rs. Those of every other model, below: what it computes in.

use serde_json::{json, Map, Value};

pub type Out<T> = Result<T, String>;

/// A line being read.
pub struct Line<'a> {
    pub left: &'a str,
}

fn dash(c: char) -> bool {
    matches!(c, '-' | '\u{2013}' | '\u{2014}' | '\u{2212}' | '\u{ff0d}')
}

impl Line<'_> {
    /// To the next word: past spaces and remarks.
    pub fn skip(&mut self) {
        loop {
            self.left = self.left.trim_start();
            if !self.left.starts_with('#') {
                return;
            }
            self.left = self.left.find('\n').map_or("", |i| &self.left[i..]);
        }
    }

    /// An option's name (two dashes a keyboard made one long one of are two), or the word that stands where one should.
    pub fn name(&mut self) -> Out<String> {
        let end = self.left.find(|c: char| c.is_whitespace() || c == '=').unwrap_or(self.left.len());
        let (word, left) = self.left.split_at(end);
        self.left = left;
        let plain = word.trim_start_matches(dash);
        let dashes = &word[..word.len() - plain.len()];
        if dashes.is_empty() || plain.is_empty() {
            return Err(format!("「{word}」不是启动参数：参数以 -- 开头"));
        }
        Ok(if dashes == "-" { word.to_owned() } else { format!("--{plain}") })
    }

    /// Goes to where a value begins; whether there is one.
    pub fn value(&mut self) -> bool {
        if let Some(l) = self.left.strip_prefix('=') {
            self.left = l;
            return !l.is_empty() && !l.starts_with(char::is_whitespace);
        }
        self.skip();
        let mut c = self.left.chars();
        // (another option: a dash and a letter. A dash and a digit is a number)
        !self.left.is_empty() && !(c.next().is_some_and(dash) && c.next().is_some_and(|c| dash(c) || c.is_ascii_alphabetic()))
    }

    /// Whether an option that needs no value is on: `true` or `false` may stand behind it.
    pub fn on(&mut self) -> Out<bool> {
        let was = self.left;
        if self.value() {
            match self.word()?.to_lowercase().as_str() {
                "true" | "on" | "1" => return Ok(true),
                "false" | "off" | "0" => return Ok(false),
                _ => self.left = was,
            }
        }
        Ok(true)
    }

    pub fn word(&mut self) -> Out<String> {
        let mut out = String::new();
        let mut cs = self.left.char_indices().peekable();
        let mut quote: Option<char> = None;
        let mut end = self.left.len();
        while let Some((i, c)) = cs.next() {
            match quote {
                Some(q) if c == q => quote = None,
                // (a quote of its own kind inside; any other backslash is one: a path of Windows)
                _ if c == '\\' && quote != Some('\'') && cs.peek().is_some_and(|n| matches!(n.1, '"' | '\'')) => out.extend(cs.next().map(|n| n.1)),
                Some(_) => out.push(c),
                None if c.is_whitespace() => {
                    end = i;
                    break;
                }
                None => match c {
                    '"' | '\'' => quote = Some(c),
                    '\u{201c}' => quote = Some('\u{201d}'),
                    '\u{2018}' => quote = Some('\u{2019}'),
                    c => out.push(c),
                },
            }
        }
        if quote.is_some() {
            return Err("启动参数里有一个引号没有配对".into());
        }
        self.left = &self.left[end..];
        Ok(out)
    }

    /// JSON as it stands there, or in quotes.
    pub fn json(&mut self) -> Out<String> {
        if !self.left.starts_with(['{', '[']) {
            return self.word();
        }
        let mut all = serde_json::Deserializer::from_str(self.left).into_iter::<serde::de::IgnoredAny>();
        match all.next() {
            Some(Ok(_)) => {
                let (it, left) = self.left.split_at(all.byte_offset());
                self.left = left;
                Ok(it.to_owned())
            }
            Some(Err(e)) => Err(e.to_string()),
            None => Err("EOF".into()),
        }
    }
}

/// How many letters two names are apart.
fn apart(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut was = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let now = (was + usize::from(x != *y)).min(row[j] + 1).min(row[j + 1] + 1);
            was = std::mem::replace(&mut row[j + 1], now);
        }
    }
    row[b.len()]
}

/// Why an option is not taken: `all` are those there are, by their names and others' names for them.
pub fn unknown(name: &str, all: &[&[&'static str]]) -> String {
    let near = all.iter().flat_map(|o| o.iter().map(move |n| (apart(name, n), o[0]))).filter(|(d, _)| *d <= 2 && *d < name.len() - 2).min_by_key(|x| x.0);
    match near {
        Some((_, n)) => format!("没有 {name} 这个启动参数，是不是 {n}？"),
        None => format!("没有 {name} 这个启动参数"),
    }
}

/// A type by the app's name for it; korat-llm's short ones are taken too.
pub fn type_of(t: &str) -> Option<&'static str> {
    Some(match t.to_lowercase().as_str() {
        "bf16" => "bf16",
        "fp16" | "f16" => "fp16",
        "int8" | "i8" => "int8",
        "fp8" => "fp8",
        "int4" | "i4" => "int4",
        _ => return None,
    })
}

/// The options of a loader whose model is no language model: the type it computes in, for a diffusion model also block by block and that of its attention, and whether its kernels may round
/// otherwise than their baseline.
const LOADS: [&[&str]; 6] = [&["--act", "--activation"], &["--act-blocks"], &["--attn"], &[FREE], &[COMPRESS], &[REPLACE]];
pub const FREE: &str = "--free-rounding";
/// The model is compressed before it is loaded the first time (packing.rs); with the second its original file is deleted then.
pub const COMPRESS: &str = "--compress";
pub const REPLACE: &str = "--compress-replace";
const TYPES: &str = "bf16, fp16, int8, fp8, int4";

/// Takes out of what a line said whether its model is to be compressed first: Some(whether the original goes).
pub fn compress(said: &mut Map<String, Value>) -> Option<bool> {
    let (keep, replace) = (said.remove(COMPRESS).is_some(), said.remove(REPLACE).is_some());
    (keep || replace).then_some(replace)
}

/// What a loader's line says of its model's precision ("dit.a": "int8", "dit.blocks": [..], "attn": "int8", "dit.rounding": "free"), for these parts of the model.
pub fn loads(text: &str, stages: &[&str]) -> Out<Map<String, Value>> {
    let dit = stages == ["dit"];
    let all = if dit { LOADS.to_vec() } else { vec![LOADS[0], LOADS[3], LOADS[4], LOADS[5]] };
    let mut p = Map::new();
    let mut l = Line { left: text };
    loop {
        l.skip();
        if l.left.is_empty() {
            return Ok(p);
        }
        let written = l.name()?;
        let name = all.iter().find(|o| o.contains(&written.as_str())).ok_or_else(|| unknown(&written, &all))?[0];
        if name == FREE {
            let on = l.on()?;
            stages.iter().map(|s| format!("{s}.rounding")).for_each(|k| drop(if on { p.insert(k, json!("free")) } else { p.remove(&k) }));
            continue;
        }
        if name == COMPRESS || name == REPLACE {
            // (whether the original goes)
            let on = l.on()?;
            drop(if on { p.insert(name.into(), json!(true)) } else { p.remove(name) });
            continue;
        }
        if !l.value() {
            return Err(format!("{name} 后面要写值"));
        }
        let v = l.word()?;
        // (as the model does it by itself)
        let own = |v: &str| matches!(v.trim(), "" | "auto" | "默认");
        let of = |v: &str| type_of(v.trim()).ok_or_else(|| format!("{name} 只能写 {TYPES}"));
        match name {
            "--act" if own(&v) => stages.iter().for_each(|s| drop(p.remove(&format!("{s}.a")))),
            "--act" => {
                let t = of(&v)?;
                p.extend(stages.iter().map(|s| (format!("{s}.a"), json!(t))));
            }
            "--act-blocks" if own(&v) => drop(p.remove("dit.blocks")),
            "--act-blocks" => drop(p.insert("dit.blocks".into(), json!(v.split([',', '，']).map(str::trim).filter(|t| !t.is_empty()).map(of).collect::<Out<Vec<_>>>()?))),
            _ if own(&v) => drop(p.remove("attn")),
            _ => match type_of(&v) {
                Some(t @ ("bf16" | "int8")) => drop(p.insert("attn".into(), json!(t))),
                _ => return Err(format!("{name} 只能写 bf16, int8")),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_loader_is_told() {
        let of = |line: &str, stages: &[&str]| loads(line, stages).map(Value::Object);
        assert_eq!(of("", &["dit"]), Ok(json!({})));
        assert_eq!(of("--act fp8 --act-blocks bf16,INT8 --attn int8 --free-rounding", &["dit"]), Ok(json!({"dit.a": "fp8", "dit.blocks": ["bf16", "int8"], "attn": "int8", "dit.rounding": "free"})));
        assert_eq!(of("--free-rounding --act=bf16 # --act int8", &["te", "vision"]), Ok(json!({"te.a": "bf16", "vision.a": "bf16", "te.rounding": "free", "vision.rounding": "free"})));
        // (the last one holds; a value that came over a wire may say nothing)
        assert_eq!(of("--act fp8 --act 默认 --act-blocks '' --attn auto --free-rounding false", &["dit"]), Ok(json!({})));
        for (line, stages, is) in [("--compress", ["vae"], Some(false)), ("--compress-replace --act int8", ["dit"], Some(true)), ("--compress --compress-replace false", ["dit"], Some(false)), ("--compress=false", ["dit"], None), ("", ["te"], None)] {
            let mut said = loads(line, &stages).unwrap();
            assert_eq!(compress(&mut said), is, "{line}");
            assert_eq!(said.len(), usize::from(line.contains("--act")), "{line}");
        }
        assert_eq!(of("--act-blocks 'bf16, bf16, int8'", &["dit"]), Ok(json!({"dit.blocks": ["bf16", "bf16", "int8"]})));
        for (line, stages, why) in [
            ("--act int9", ["dit"], "--act 只能写 bf16, fp16, int8, fp8, int4"), ("--act-blocks bf16,x", ["dit"], "--act-blocks 只能写 bf16, fp16, int8, fp8, int4"), ("--attn fp8", ["dit"], "--attn 只能写 bf16, int8"),
            ("--act", ["dit"], "--act 后面要写值"), ("--compres", ["vae"], "没有 --compres 这个启动参数，是不是 --compress？"), ("--atn int8", ["dit"], "没有 --atn 这个启动参数，是不是 --attn？"), ("--act-blocks int8", ["vae"], "没有 --act-blocks 这个启动参数"), ("--temp 1", ["dit"], "没有 --temp 这个启动参数"),
        ] {
            assert_eq!(of(line, &stages), Err(why.to_owned()), "{line}");
        }
    }
}
