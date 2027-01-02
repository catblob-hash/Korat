//! What is written in files: subtitles, tables, pages, office documents.

use std::path::Path;

use crate::mesh::zip;

/// One subtitle, in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// A text file's text: UTF-8, UTF-16 with its mark, else GBK's bytes are not told and read as they are.
pub fn decoded(b: &[u8]) -> String {
    match b {
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0xFF, 0xFE, rest @ ..] => String::from_utf16_lossy(&rest.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>()),
        [0xFE, 0xFF, rest @ ..] => String::from_utf16_lossy(&rest.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect::<Vec<_>>()),
        _ => String::from_utf8_lossy(b).into_owned(),
    }
}

// ---------------------------------------------------------------- subtitles

/// `1:02:03,456`, `02:03.45`, `3.5` in seconds.
fn moment(s: &str) -> Option<f64> {
    let s = s.trim().replace(',', ".");
    let parts: Vec<f64> = s.split(':').map(|p| p.trim().parse().ok()).collect::<Option<_>>()?;
    (parts.len() <= 3).then(|| parts.iter().fold(0.0, |a, p| a * 60.0 + p))
}

/// Without its marks: `<i>`, `{\an8}`.
fn plain(s: &str) -> String {
    let mut out = String::new();
    let mut shut = None;
    for (i, c) in s.char_indices() {
        match shut {
            Some(end) => {
                if c == end {
                    shut = None;
                }
            }
            // (a < that no > follows is a sign)
            None if c == '<' && s[i..].contains('>') && s[i + 1..].starts_with(|c: char| c.is_ascii_alphabetic() || c == '/') => shut = Some('>'),
            None if s[i..].starts_with("{\\") && s[i..].contains('}') => shut = Some('}'),
            None => out.push(c),
        }
    }
    out
}

/// The subtitles of an SRT, VTT, ASS or LRC, told apart by what is in them.
pub fn subtitles(text: &str) -> Vec<Line> {
    let mut out = Vec::new();
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    if text.lines().any(|l| l.starts_with("Dialogue:")) {
        for l in text.lines().filter_map(|l| l.strip_prefix("Dialogue:")) {
            // (layer, start, end, style, name, three margins, effect, text)
            let p: Vec<&str> = l.splitn(10, ',').collect();
            if let (Some(a), Some(b), Some(t)) = (p.get(1).and_then(|t| moment(t)), p.get(2).and_then(|t| moment(t)), p.get(9)) {
                out.push(Line { start: a, end: b, text: plain(t).replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ").trim().to_owned() });
            }
        }
        out.sort_by(|a, b| a.start.total_cmp(&b.start));
    } else if text.contains("-->") {
        let lines: Vec<&str> = text.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            // (what follows the end is where it stands)
            let time = lines[i].split_once("-->").and_then(|(a, b)| Some((moment(a)?, moment(b.split_whitespace().next()?)?)));
            i += 1;
            let Some((start, end)) = time else { continue };
            let mut words = Vec::new();
            while i < lines.len() && !lines[i].trim().is_empty() && !lines[i].contains("-->") {
                words.push(unescaped(&plain(lines[i])).trim().to_owned());
                i += 1;
            }
            // (no empty line between two: the number of the next is not of this one)
            if i < lines.len() && lines[i].contains("-->") && words.last().is_some_and(|w| w.parse::<u32>().is_ok()) {
                words.pop();
            }
            out.push(Line { start, end, text: words.join("\n") });
        }
    } else {
        for l in text.lines() {
            let (mut rest, mut times) = (l.trim(), Vec::new());
            while let Some((t, r)) = rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
                let Some(t) = moment(t) else { break };
                times.push(t);
                rest = r;
            }
            out.extend(times.into_iter().map(|t| Line { start: t, end: t, text: rest.trim().to_owned() }));
        }
        out.sort_by(|a, b| a.start.total_cmp(&b.start));
        // (each until the next)
        for i in 0..out.len() {
            out[i].end = out.get(i + 1).map_or(out[i].start + 4.0, |n| n.start);
        }
    }
    out.retain(|l| !l.text.is_empty());
    out
}

/// How long one reads a line, in seconds: about 5 Chinese characters or 15 letters a second.
pub fn reading_time(s: &str) -> f64 {
    let long: f64 = s
        .chars()
        .map(|c| {
            if c.is_whitespace() {
                0.0
            } else if (c as u32) > 0x2E80 {
                1.0 / 5.0
            } else {
                1.0 / 15.0
            }
        })
        .sum();
    ((long + 0.4).max(1.0) * 10.0).round() / 10.0
}

fn clock(s: f64, point: &str, digits: usize) -> String {
    let unit = 10u64.pow(digits as u32);
    let t = (s.max(0.0) * unit as f64).round() as u64;
    let (sec, part) = (t / unit, t % unit);
    let hours = sec / 3600;
    // (ASS: one digit of hours)
    let hours = if digits == 2 { format!("{hours}") } else { format!("{hours:02}") };
    format!("{hours}:{:02}:{:02}{point}{part:0digits$}", sec / 60 % 60, sec % 60)
}

pub fn written(lines: &[Line], format: &str) -> String {
    match format {
        "vtt" => {
            let one = |l: &Line| format!("\n{} --> {}\n{}\n", clock(l.start, ".", 3), clock(l.end, ".", 3), l.text.replace('&', "&amp;").replace('<', "&lt;"));
            format!("WEBVTT\n{}", lines.iter().map(one).collect::<String>())
        }
        "ass" => styled(lines, &Look { size: 6.0, place: 0, ink: [255; 3], edge: 1.5, font: String::new() }),
        "lrc" => lines
            .iter()
            .map(|l| {
                let t = (l.start.max(0.0) * 100.0).round() as u64;
                format!("[{:02}:{:02}.{:02}]{}\n", t / 6000, t / 100 % 60, t % 100, l.text.replace('\n', " "))
            })
            .collect(),
        _ => lines.iter().enumerate().map(|(i, l)| format!("{}\n{} --> {}\n{}\n\n", i + 1, clock(l.start, ",", 3), clock(l.end, ",", 3), l.text)).collect(),
    }
}

/// How subtitles look in a picture: sizes in hundredths of its height.
pub struct Look {
    pub size: f64,
    /// 0 at the bottom, 1 in the middle, 2 on top.
    pub place: usize,
    pub ink: [u8; 3],
    pub edge: f64,
    pub font: String,
}

/// An ASS drawn on a height of 1000.
pub fn styled(lines: &[Line], look: &Look) -> String {
    let font = look.font.replace([',', '\n'], " ");
    let font = if font.trim().is_empty() {
        if cfg!(target_os = "macos") {
            "PingFang SC"
        } else if cfg!(windows) {
            "Microsoft YaHei"
        } else {
            "Noto Sans CJK SC"
        }
    } else {
        font.trim()
    };
    let mut out = format!(
        "[Script Info]\nScriptType: v4.00+\nPlayResY: 1000\nPlayResX: 1778\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,{font},{},&H00{:02X}{:02X}{:02X},&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,{},0,{},60,60,45,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        look.size * 10.0,
        look.ink[2],
        look.ink[1],
        look.ink[0],
        look.edge * 2.0,
        [2, 5, 8][look.place.min(2)],
    );
    for l in lines {
        // (a brace would open a command)
        let text = l.text.replace('{', "（").replace('}', "）").replace('\n', "\\N");
        out += &format!("Dialogue: 0,{},{},Default,,0,0,0,,{text}\n", clock(l.start, ".", 2), clock(l.end, ".", 2));
    }
    out
}

// ---------------------------------------------------------------- marked-up text

fn unescaped(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let (mut out, mut rest) = (String::new(), s);
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let name = rest[1..].split_once(';').map(|(n, _)| n).filter(|n| n.len() <= 8);
        let c = name.and_then(|n| match n {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ => n.strip_prefix('#').and_then(|n| n.strip_prefix(['x', 'X']).map_or_else(|| n.parse().ok(), |h| u32::from_str_radix(h, 16).ok())).and_then(char::from_u32),
        });
        match (c, name) {
            (Some(c), Some(n)) => {
                out.push(c);
                rest = &rest[n.len() + 2..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out + rest
}

/// Goes through XML: every tag's name without its namespace, whether it closes, what is in it, and the text after it.
fn tags<'a>(xml: &'a str, mut f: impl FnMut(&'a str, bool, &'a str, &'a str)) {
    for s in xml.split('<').skip(1) {
        let Some((tag, text)) = s.split_once('>') else { continue };
        let name = tag.trim_start_matches('/').split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or_default();
        f(name.rsplit(':').next().unwrap_or(name), tag.starts_with('/'), tag, text);
    }
}

/// A page's words: a line a block, scripts and styles left out.
fn page(html: &str) -> String {
    let mut out = String::from(html.split('<').next().unwrap_or_default());
    let mut skip: Option<String> = None;
    for s in html.split('<').skip(1) {
        let Some((tag, text)) = s.split_once('>') else { continue };
        let name = tag.trim_start_matches('/').split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or_default().to_ascii_lowercase();
        if let Some(until) = &skip {
            if !(tag.starts_with('/') && name == *until) {
                continue;
            }
            skip = None;
        } else if matches!(name.as_str(), "script" | "style" | "head" | "noscript" | "template") && !tag.starts_with('/') && !tag.ends_with('/') {
            skip = Some(name);
            continue;
        }
        if matches!(name.as_str(), "p" | "br" | "div" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "section" | "article" | "table" | "ul" | "ol" | "pre" | "blockquote" | "title") {
            out.push('\n');
        } else if matches!(name.as_str(), "td" | "th") {
            out.push(' ');
        }
        out.push_str(&unescaped(text));
    }
    let lines: Vec<String> = out.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|l| !l.is_empty()).collect();
    lines.join("\n")
}

/// The words of a part of a Word or PowerPoint file: a line a paragraph.
fn paragraphs(xml: &str) -> String {
    let mut out = String::new();
    tags(xml, |name, closes, _, text| match (name, closes) {
        ("t", false) => out.push_str(&unescaped(text)),
        ("tab", false) => out.push('\t'),
        ("br" | "cr", false) | ("p", true) => out.push('\n'),
        _ => {}
    });
    out.trim_end().to_owned()
}

// ---------------------------------------------------------------- tables

/// CSV's rows (quotes, commas and lines inside them); `by`: what parts the cells.
pub fn csv(text: &str, by: char) -> Vec<Vec<String>> {
    let (mut rows, mut row, mut cell, mut quoted) = (Vec::new(), Vec::new(), String::new(), false);
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if quoted && it.peek() == Some(&'"') => {
                it.next();
                cell.push('"');
            }
            '"' if quoted => quoted = false,
            '"' if cell.is_empty() => quoted = true,
            '\r' if !quoted => {}
            '\n' if !quoted => {
                row.push(std::mem::take(&mut cell));
                rows.push(std::mem::take(&mut row));
            }
            c if c == by && !quoted => row.push(std::mem::take(&mut cell)),
            c => cell.push(c),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    rows.retain(|r| r.iter().any(|c| !c.is_empty()));
    rows
}

/// The first sheet of an Excel file.
fn sheet(b: &[u8]) -> Result<Vec<Vec<String>>, String> {
    let files = zip::read(b)?;
    let get = |n: &str| files.iter().find(|f| f.0 == n).map(|f| String::from_utf8_lossy(&f.1).into_owned());
    let mut shared: Vec<String> = Vec::new();
    let strings = get("xl/sharedStrings.xml").unwrap_or_default();
    tags(&strings, |name, closes, _, text| match name {
        "si" if !closes => shared.push(String::new()),
        "t" if !closes => shared.last_mut().into_iter().for_each(|s| s.push_str(&unescaped(text))),
        _ => {}
    });
    // (sheet1 is the first made; where it is gone, the least number there)
    let first = files.iter().map(|f| f.0.as_str()).filter(|n| n.starts_with("xl/worksheets/sheet")).min_by_key(|n| (n.len(), *n)).ok_or("Excel 文件里没有表")?;
    let xml = get(first).unwrap_or_default();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let (mut at, mut kind) = (0usize, String::new());
    tags(&xml, |name, closes, tag, text| match name {
        _ if closes => {}
        "row" => {
            rows.push(Vec::new());
            at = 0;
        }
        "c" => {
            let attr = |k: &str| tag.split_once(&format!(" {k}=\"")).and_then(|(_, r)| r.split_once('"')).map(|(v, _)| v);
            // (B12 is the second column)
            let col = attr("r").map(|r| r.bytes().take_while(u8::is_ascii_uppercase).fold(0usize, |a, c| (a * 26 + usize::from(c - b'A') + 1).min(1 << 14)));
            at = col.filter(|c| *c > 0).unwrap_or(at + 1);
            kind = attr("t").unwrap_or_default().to_owned();
        }
        "v" | "t" if at > 0 => {
            if let Some(r) = rows.last_mut() {
                if r.len() < at {
                    r.resize(at, String::new());
                }
                let v = if kind == "s" && name == "v" { text.trim().parse::<usize>().ok().and_then(|i| shared.get(i).cloned()).unwrap_or_default() } else { unescaped(text) };
                r[at - 1].push_str(&v);
            }
        }
        _ => {}
    });
    Ok(rows)
}

fn ext(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase()
}

/// A table's rows.
pub fn rows(path: &Path, b: &[u8]) -> Result<Vec<Vec<String>>, String> {
    if ext(path) == "xlsx" {
        return sheet(b);
    }
    let text = decoded(b);
    let first = text.lines().next().unwrap_or_default();
    // (what parts the cells: what its first line has most of)
    let by = if ext(path) == "tsv" { '\t' } else { [',', '\t', ';'].into_iter().rev().max_by_key(|c| first.matches(*c).count()).unwrap_or(',') };
    let v = csv(&text, by);
    if v.is_empty() { Err("表格是空的".into()) } else { Ok(v) }
}

/// The column of this name (with a head), or of this number, from 1; none written: the first.
pub fn column(rows: &[Vec<String>], name: &str, head: bool) -> Result<usize, String> {
    let name = name.trim();
    let wide = rows.iter().map(Vec::len).max().unwrap_or(0);
    if name.is_empty() {
        return Ok(0);
    }
    let by_name = rows.first().filter(|_| head).and_then(|r| r.iter().position(|c| c.trim() == name).or_else(|| r.iter().position(|c| c.trim().eq_ignore_ascii_case(name))));
    by_name.or_else(|| name.parse::<usize>().ok().filter(|n| (1..=wide).contains(n)).map(|n| n - 1)).ok_or_else(|| format!("表格里没有「{name}」这一列"))
}

/// A cell as a number: `1,200`, `35%`, ` 7 `.
pub fn number(s: &str) -> Option<f64> {
    let s = s.trim();
    let (s, k) = s.strip_suffix('%').map_or((s, 1.0), |s| (s, 100.0));
    s.replace(',', "").parse::<f64>().ok().filter(|v| v.is_finite()).map(|v| v / k)
}

/// The words of a file.
pub fn text_of(path: &Path, b: &[u8]) -> Result<String, String> {
    let office = |what: &dyn Fn(&str) -> bool| -> Result<String, String> {
        let mut files: Vec<(String, Vec<u8>)> = zip::read(b)?.into_iter().filter(|f| what(&f.0)).collect();
        // (slide2 before slide10)
        files.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then(a.0.cmp(&b.0)));
        Ok(files.iter().map(|f| paragraphs(&String::from_utf8_lossy(&f.1))).filter(|t| !t.is_empty()).collect::<Vec<_>>().join("\n\n"))
    };
    let t = match ext(path).as_str() {
        "docx" => office(&|n| n == "word/document.xml")?,
        "pptx" => office(&|n| n.starts_with("ppt/slides/slide") && n.ends_with(".xml"))?,
        "xlsx" => {
            let cell = |c: &String| if c.contains([',', '"', '\n']) { format!("\"{}\"", c.replace('"', "\"\"")) } else { c.clone() };
            sheet(b)?.iter().map(|r| r.iter().map(cell).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join("\n")
        }
        "html" | "htm" => page(&decoded(b)),
        "pdf" => return Err("PDF 里的字这里读不了：用「加载图像」把它变成图，接到能看图的模型上".into()),
        _ if b.iter().take(4096).any(|c| *c == 0) && !b.starts_with(&[0xFF, 0xFE]) && !b.starts_with(&[0xFE, 0xFF]) => return Err(format!("{} 不是文本", path.file_name().unwrap_or_default().to_string_lossy())),
        _ => decoded(b),
    };
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subtitles_as_they_are_written() {
        let l = |start, end, text: &str| Line { start, end, text: text.into() };
        assert_eq!(subtitles("1\r\n00:00:01,500 --> 00:00:03,000\r\n<i>Hi</i> 1 < 2\r\nthere\r\n2\r\n00:00:04,000 --> 01:00:05,250\r\nb\r\n"), [l(1.5, 3.0, "Hi 1 < 2\nthere"), l(4.0, 3605.25, "b")]);
        assert_eq!(subtitles("WEBVTT\n\nNOTE x\n\n00:01.000 --> 00:02.000 align:start\na &amp; b\n"), [l(1.0, 2.0, "a & b")]);
        assert_eq!(subtitles("[Events]\nDialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,{\\an8}a, b\\Nc\n"), [l(1.0, 2.5, "a, b\nc")]);
        assert_eq!(subtitles("[ti:x]\n[00:01.00][00:05.00]la\n[00:03.00]\n"), [l(1.0, 3.0, "la"), l(5.0, 9.0, "la")]);
        assert_eq!(clock(3661.0455, ",", 3), "01:01:01,046");
        assert_eq!(clock(1.5, ".", 2), "0:00:01.50");
        assert_eq!((reading_time("你好世界你好世界你好"), reading_time("hi")), (2.4, 1.0));
    }

    #[test]
    fn tables() {
        assert_eq!(csv("a,\"b \"\"c\"\"\nd\"\n1,\n\n", ','), [["a", "b \"c\"\nd"], ["1", ""]]);
        let r = rows(Path::new("x.csv"), b"a;b\n1;2\n").unwrap();
        assert_eq!((column(&r, "B", true), column(&r, "2", false), column(&r, "", true)), (Ok(1), Ok(1), Ok(0)));
        assert!(column(&r, "3", true).is_err());
        assert_eq!((number(" 1,200 "), number("35%"), number("x"), number("")), (Some(1200.0), Some(0.35), None, None));
        assert_eq!(unescaped("&#x4E00;&#65;&amp;&nope; &"), "一A&&nope; &");
        assert_eq!(decoded(&[0xFF, 0xFE, 0x41, 0, 0x2A, 0x67]), "A未");
    }
}
