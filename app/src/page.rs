//! What is written in a file, as a preview has it: the first of a text's lines or of a table's rows, whatever it is
//! written in (Word, PowerPoint, Excel, JSON put in order, a ZIP's list).

use std::path::Path;

use crate::graph::words;
use crate::mesh::zip;

/// Lines, or rows of cells.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Page {
    pub rows: Vec<Vec<String>>,
    pub table: bool,
    /// Its first row says what the columns are.
    pub head: bool,
    /// Written for a program: its lines are kept as they are.
    pub code: bool,
    /// How many rows there are in all, where that is known, and how wide a table is (0: it is a list of files).
    pub all: Option<(usize, usize)>,
}

/// What a page keeps: lines, letters, columns, letters a cell.
const LINES: usize = 2000;
const LETTERS: usize = 120_000;
const WIDE: usize = 40;
const CELL: usize = 200;
/// How much of a text is read, and how large a file is taken apart.
const HEAD: u64 = 1 << 20;
const WHOLE: u64 = 64 << 20;

const PROSE: &[&str] = &["txt", "md", "markdown", "srt", "vtt", "ass", "ssa", "lrc", "log", "rtf", "docx", "pptx", "epub"];
const TABLE: &[&str] = &["csv", "tsv", "xlsx", "zip", "npy", "npz", "safetensors"];
/// Text written for a program.
const CODE: &[&str] = &[
    "json", "jsonl", "ndjson", "geojson", "ipynb", "yaml", "yml", "toml", "ini", "xml", "html", "htm", "css", "js", "ts", "tsx", "jsx", "py", "rs", "c", "h", "cpp", "hpp", "java", "go", "rb", "php", "swift", "kt", "lua", "sh", "sql", "tex", "bib",
    "musicxml", "abc", "ly", "mtl", "cube", "pdb", "cif", "mmcif", "sdf", "mol", "mol2", "xyz", "fasta", "gcode", "glsl", "wgsl", "dxf", "diff",
];

/// The endings of the files that have a page.
pub fn endings() -> impl Iterator<Item = &'static str> {
    PROSE.iter().chain(TABLE).chain(CODE).copied()
}

pub fn has(ext: &str) -> bool {
    endings().any(|e| e == ext)
}

pub fn load(path: &Path) -> Result<Page, String> {
    let wrong = |e: std::io::Error| format!("读不了 {}：{e}", path.display());
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    let size = std::fs::metadata(path).map_err(wrong)?.len();
    if ["npy", "npz", "safetensors"].contains(&ext.as_str()) {
        let rows = arrays(path, &ext, size).ok_or("文件坏了")?;
        return Ok(Page { all: Some((rows.len(), 3)), rows: rows.into_iter().take(LINES).collect(), table: true, ..Page::default() });
    }
    let packed = ["docx", "pptx", "xlsx", "zip", "epub"].contains(&ext.as_str());
    if packed && size > WHOLE && ext != "zip" {
        return Err("文件太大".into());
    }
    let b = if packed || TABLE.contains(&ext.as_str()) || (ext == "json" && size < HEAD * 8) {
        std::fs::read(path).map_err(wrong)?
    } else {
        let mut b = Vec::new();
        std::fs::File::open(path).and_then(|f| std::io::Read::read_to_end(&mut std::io::Read::take(f, HEAD), &mut b)).map_err(wrong)?;
        b
    };
    let mut p = Page { code: CODE.contains(&ext.as_str()), table: TABLE.contains(&ext.as_str()), ..Page::default() };
    if ext == "zip" {
        let list = zip::list(&b)?;
        p.all = Some((list.len(), 0));
        p.rows = list.into_iter().take(LINES).map(|e| vec![e.name, sized(e.size)]).collect();
    } else if p.table {
        let rows = words::rows(path, &b)?;
        p.all = Some((rows.len(), rows.iter().map(Vec::len).max().unwrap_or(0)));
        p.head = true;
        let mut left = LETTERS;
        for r in rows.into_iter().take(LINES) {
            if left == 0 {
                break;
            }
            let r: Vec<String> = r.into_iter().take(WIDE).map(|c| short(&c.replace(['\r', '\n'], " "), CELL)).collect();
            left = left.saturating_sub(r.iter().map(String::len).sum::<usize>() + 1);
            p.rows.push(r);
        }
    } else {
        let text = match ext.as_str() {
            "json" | "geojson" | "ipynb" => std::str::from_utf8(&b).ok().filter(|t| serde_json::from_str::<serde::de::IgnoredAny>(t).is_ok()).map(indented),
            "epub" => Some(book(&b)?),
            _ => None,
        };
        // (written source: as it is written, not what a browser makes of it)
        let as_is = if ["html", "htm"].contains(&ext.as_str()) { Path::new("a.txt") } else { path };
        let text = match text {
            Some(t) => t,
            None => words::text_of(as_is, &b)?,
        };
        p.of_text(&text, (b.len() as u64) < size);
    }
    if p.rows.is_empty() { Err("里面什么都没有".into()) } else { Ok(p) }
}

/// The arrays in a file: what each is called, what its numbers are, its shape.
fn arrays(path: &Path, ext: &str, size: u64) -> Option<Vec<Vec<String>>> {
    let shape = |s: &[u64]| s.iter().map(u64::to_string).collect::<Vec<_>>().join(" × ");
    let head = |n: u64| {
        let mut b = Vec::new();
        std::fs::File::open(path).and_then(|f| std::io::Read::read_to_end(&mut std::io::Read::take(f, n), &mut b)).ok().map(|_| b)
    };
    let one = |name: &str, b: &[u8]| {
        let a = crate::mesh::pose::array(b)?;
        Some(vec![name.to_owned(), a.kind.trim_start_matches(['<', '>', '|', '=']).to_owned(), shape(&a.shape.iter().map(|n| *n as u64).collect::<Vec<_>>())])
    };
    match ext {
        "npy" => Some(vec![one(&path.file_stem()?.to_string_lossy(), &head(HEAD)?)?]),
        "npz" if size <= WHOLE => Some(zip::list(&head(size)?).ok()?.into_iter().take(LINES).filter(|e| e.size < WHOLE * 4).filter_map(|e| one(e.name.trim_end_matches(".npy"), &e.unpack().ok()?)).collect()),
        "safetensors" => {
            let n = u64::from_le_bytes(head(8)?.try_into().ok()?);
            let v: serde_json::Value = serde_json::from_slice(head(n.checked_add(8).filter(|n| *n <= WHOLE)?)?.get(8..)?).ok()?;
            let each = v.as_object()?.iter().filter(|(k, _)| *k != "__metadata__");
            Some(each.map(|(k, t)| vec![k.clone(), t["dtype"].as_str().unwrap_or_default().to_owned(), shape(&t["shape"].as_array().into_iter().flatten().filter_map(serde_json::Value::as_u64).collect::<Vec<_>>())]).collect())
        }
        _ => None,
    }
}

/// Whether bytes are a text, and it as a page.
pub fn of_bytes(b: &[u8]) -> Option<Page> {
    let whole = b.len() as u64 <= HEAD;
    let mut head = &b[..b.len().min(HEAD as usize)];
    if !whole {
        // (not in the middle of a letter)
        while head.last().is_some_and(|c| c & 0xC0 == 0x80) {
            head = &head[..head.len() - 1];
        }
        head = &head[..head.len().saturating_sub(1)];
    }
    let t = std::str::from_utf8(head).ok().filter(|t| !t.trim().is_empty() && !t.chars().take(4096).any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t' | '\u{c}' | '\u{1b}')))?;
    let mut p = Page { code: true, ..Page::default() };
    p.of_text(t, !whole);
    (!p.rows.is_empty()).then_some(p)
}

impl Page {
    fn of_text(&mut self, text: &str, more: bool) {
        let mut left = LETTERS;
        let mut lines = text.trim_end().lines();
        for l in lines.by_ref().take(LINES) {
            let l = short(&l.replace('\t', "    "), left.min(20_000));
            left = left.saturating_sub(l.len() + 1);
            self.rows.push(vec![l]);
            if left == 0 {
                break;
            }
        }
        let rest = lines.count();
        self.all = (!more).then_some((self.rows.len() + rest, 0));
    }

    /// Whether there is more of it than this.
    pub fn cut(&self) -> bool {
        self.all.is_none_or(|(n, _)| n > self.rows.len())
    }

    /// As one text.
    pub fn text(&self) -> String {
        let mut t = self.rows.iter().map(|r| r.join("\t")).collect::<Vec<_>>().join("\n");
        if self.cut() {
            t.push_str("\n…");
        }
        t
    }

    pub fn facts(&self) -> Vec<String> {
        match self.all {
            Some((n, 0)) if self.table => vec![format!("{n} 个文件")],
            Some((n, _)) if self.table && !self.head => vec![format!("{n} 个数组")],
            Some((n, wide)) if self.table => vec![format!("{n} 行 × {wide} 列")],
            Some((n, _)) => vec![format!("{n} 行")],
            None => Vec::new(),
        }
    }
}

/// `1.2 MB`.
pub fn sized(n: u64) -> String {
    let (mut v, mut unit) = (n as f64, "B");
    for u in ["KB", "MB", "GB", "TB"] {
        if v < 1000.0 {
            break;
        }
        (v, unit) = (v / 1000.0, u);
    }
    if unit == "B" || v >= 100.0 { format!("{v:.0} {unit}") } else { format!("{v:.1} {unit}") }
}

fn short(s: &str, most: usize) -> String {
    if s.len() <= most {
        return s.to_owned();
    }
    let end = (0..=most).rev().find(|i| s.is_char_boundary(*i)).unwrap_or(0);
    format!("{}…", &s[..end])
}

/// JSON put in lines, in its own order, long runs without a space (base64) cut short.
fn indented(t: &str) -> String {
    let mut out = String::new();
    let mut deep = 0usize;
    let mut rest = t.trim_start_matches('\u{feff}');
    let line = |out: &mut String, deep: usize| {
        out.push('\n');
        (0..deep.min(40)).for_each(|_| out.push_str("  "));
    };
    while let Some(c) = rest.chars().next() {
        let mut size = c.len_utf8();
        match c {
            '"' => {
                let mut escaped = false;
                size = rest[1..]
                    .char_indices()
                    .find(|(_, c)| {
                        let ends = *c == '"' && !escaped;
                        escaped = *c == '\\' && !escaped;
                        ends
                    })
                    .map_or(rest.len(), |(i, _)| i + 2);
                let s = &rest[..size];
                if s.len() > 400 && !s.contains(' ') {
                    out.push_str(&format!("{}\" ({})", short(s, 60), sized(s.len() as u64 - 2)));
                } else {
                    out.push_str(s);
                }
            }
            '{' | '[' => {
                out.push(c);
                let inner = rest[1..].trim_start();
                if inner.starts_with(['}', ']']) {
                    size = rest.len() - inner.len();
                    out.push_str(&inner[..1]);
                    size += 1;
                } else {
                    deep += 1;
                    line(&mut out, deep);
                }
            }
            '}' | ']' => {
                deep = deep.saturating_sub(1);
                line(&mut out, deep);
                out.push(c);
            }
            ',' => {
                out.push(c);
                line(&mut out, deep);
            }
            ':' => out.push_str(": "),
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
        rest = &rest[size..];
        if out.len() > LETTERS * 2 {
            break;
        }
    }
    out
}

/// The words of an EPUB, its files in the order they are packed.
fn book(b: &[u8]) -> Result<String, String> {
    let mut out = String::new();
    for e in zip::list(b)?.iter().filter(|e| [".xhtml", ".html", ".htm"].iter().any(|x| e.name.ends_with(x))) {
        out.push_str(&words::text_of(Path::new("a.html"), &e.unpack()?)?);
        out.push_str("\n\n");
        if out.len() > LETTERS {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages() {
        let dir = std::env::temp_dir().join(format!("korat-page-{}", fastrand::u64(..)));
        std::fs::create_dir_all(&dir).unwrap();
        let of = |name: &str, b: &[u8]| {
            std::fs::write(dir.join(name), b).unwrap();
            load(&dir.join(name))
        };
        let p = of("a.csv", "名字,数\n猫,3\n\"a, b\",4\n".as_bytes()).unwrap();
        assert_eq!((p.table, p.rows[2].clone(), p.facts()), (true, vec!["a, b".to_owned(), "4".to_owned()], vec!["3 行 × 2 列".to_owned()]));
        let p = of("a.json", format!(r#"{{"a":[1,2],"b":"{}"}}"#, "Q".repeat(1000)).as_bytes()).unwrap();
        assert_eq!((p.code, p.rows.len(), p.rows[1][0].as_str()), (true, 7, "  \"a\": ["));
        assert!(p.text().contains("Q…\" (1.0 KB)") && p.text().len() < 200);
        // (as it is written)
        assert_eq!(of("a.html", b"<p>x</p>").unwrap().text(), "<p>x</p>");
        let z = zip::write(&[("a/b.txt", b"hello"), ("c.png", &[0; 2000])]);
        assert_eq!(of("a.zip", &z).unwrap().rows, [["a/b.txt", "5 B"], ["c.png", "2.0 KB"]]);
        let d = zip::write(&[("word/document.xml", "<w:p><w:t>一</w:t></w:p><w:p><w:t>二</w:t></w:p>".as_bytes())]);
        assert_eq!(of("a.docx", &d).unwrap().text().split_whitespace().collect::<Vec<_>>(), ["一", "二"]);
        // a long one is cut, and says so
        let p = of("a.txt", "一二三\n".repeat(5000).as_bytes()).unwrap();
        assert!(p.rows.len() == LINES && p.cut() && p.text().ends_with('…') && p.facts() == ["5000 行"]);
        let p = of("b.txt", &vec![b'x'; 3 << 20]).unwrap();
        assert!(p.rows.len() == 1 && p.cut() && p.facts().is_empty() && p.text().len() < 30_000);
        assert!(of("c.txt", b"").is_err() && of("c.zip", b"PK").is_err() && of("c.docx", b"x").is_err());
        assert!(of_bytes("ab\n".as_bytes()).is_some() && of_bytes(&[1, 2, 0, 9]).is_none() && of_bytes(b"").is_none());
        assert!(of_bytes("字".repeat(400_000).as_bytes()).is_some_and(|p| p.cut()));
        assert_eq!([0, 999, 1000, 1_250_000, 340_000_000].map(sized), ["0 B", "999 B", "1.0 KB", "1.2 MB", "340 MB"]);
        let _ = std::fs::remove_dir_all(dir);
    }
}
