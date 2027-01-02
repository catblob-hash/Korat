//! Texts looked up as they are shown, by what the source wrote: whole, else as a template (the parts a `format!` put in
//! looked up in turn), else piece by piece between its punctuation.
//!
//! So a text can be made, kept and passed on in Chinese, and is put into the interface's language where it is drawn: another
//! language chosen, and everything on screen is in it.

use std::collections::HashMap;

use crate::{Lang, pick_form};

/// Whether a text has anything of the source's language in it.
pub fn has_han(s: &str) -> bool {
    s.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c) || ('\u{f900}'..='\u{faff}').contains(&c) || matches!(c, '「' | '」' | '，' | '：'))
}

/// Whether a text is one of the source's, not of the backend's: in Chinese, or no more than its punctuation (`；`).
pub(crate) fn of_source(s: &str) -> bool {
    has_han(s) || s.chars().any(|c| ('\u{3000}'..='\u{303f}').contains(&c) || ('\u{ff01}'..='\u{ff5e}').contains(&c))
}

/// A template: the literal pieces between its placeholders, and how the language puts the parts back.
struct Tpl {
    pieces: Vec<&'static str>,
    out: Vec<Part>,
    /// letters of its own (more first: the most specific template wins)
    weight: usize,
}

enum Part {
    Lit(&'static str),
    Arg(usize),
    /// `{n|hour|hours}`: a word that goes by a part's number
    Forms(usize, Vec<&'static str>),
}

pub struct Table {
    lang: Lang,
    exact: HashMap<&'static str, &'static str>,
    tpls: Vec<Tpl>,
}

/// A template a text was made with, and its parts.
pub struct Fitted<'t, 'a> {
    table: &'t Table,
    tpl: &'t Tpl,
    pub args: Vec<&'a str>,
}

impl Fitted<'_, '_> {
    /// The text in the table's language, with `args` in place of its parts.
    pub fn put(&self, args: &[String]) -> String {
        self.tpl.put(self.table.lang, &self.args, args)
    }
}

impl Tpl {
    /// The text with `args` in place of its parts; `was` are the numbers its words go by.
    fn put(&self, lang: Lang, was: &[&str], args: &[String]) -> String {
        let mut s = String::new();
        for p in &self.out {
            s += match p {
                Part::Lit(l) => l,
                Part::Arg(k) => &args[*k],
                Part::Forms(k, forms) => pick_form(lang, was[*k], forms),
            };
        }
        s
    }
}

/// The placeholders of a format string: their spans.
pub(crate) fn holes(s: &str) -> Vec<(usize, usize)> {
    let b = s.as_bytes();
    let mut v = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'{' {
            if b.get(i + 1) == Some(&b'{') {
                i += 2;
                continue;
            }
            if let Some(j) = s[i + 1..].find(['}', '{']).map(|j| i + 1 + j)
                && b[j] == b'}'
                && (s[i + 1..j].contains('|') || !s[i + 1..j].contains(char::is_whitespace))
            {
                v.push((i, j + 1));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    v
}

/// A placeholder's name: `{secs:.1}` is `secs`.
fn name_of(hole: &str) -> &str {
    hole[1..hole.len() - 1].split([':', '|']).next().unwrap_or_default()
}

/// `val`'s placeholders as `key`'s (`None`: it has one that `key` has not).
fn parts(key: &'static str, val: &'static str) -> Option<Vec<Part>> {
    let names: Vec<&str> = holes(key).into_iter().map(|(a, b)| &key[a..b]).collect();
    let mut used = vec![false; names.len()];
    // (one with no name in the text goes by its place, from 1)
    let placed = |hole: &str| name_of(hole).parse::<usize>().ok()?.checked_sub(1).filter(|k| *k < names.len());
    let mut out = Vec::new();
    let mut at = 0;
    for (a, b) in holes(val) {
        out.push(Part::Lit(&val[at..a]));
        let hole = &val[a..b];
        if hole.contains('|') {
            let k = names.iter().position(|n| name_of(n) == name_of(hole)).or_else(|| placed(hole))?;
            out.push(Part::Forms(k, hole[1..hole.len() - 1].split('|').skip(1).collect()));
        } else {
            let k = (0..names.len()).find(|&k| !used[k] && names[k] == hole).or_else(|| names.iter().position(|n| *n == hole)).or_else(|| placed(hole))?;
            used[k] = true;
            out.push(Part::Arg(k));
        }
        at = b;
    }
    out.push(Part::Lit(&val[at..]));
    Some(out)
}

/// What is wrong with a translation: a placeholder its text has not, one of its left out (`scan` says so).
pub(crate) fn wrong(key: &'static str, val: &'static str) -> Option<String> {
    let Some(out) = parts(key, val) else { return Some("a placeholder that is not the text's".into()) };
    let left = (0..holes(key).len()).filter(|k| !out.iter().any(|p| matches!(p, Part::Arg(x) | Part::Forms(x, _) if x == k))).count();
    (left > 0).then(|| format!("{left} of the text's placeholders left out"))
}

fn template(key: &'static str, val: &'static str) -> Option<Tpl> {
    let kh = holes(key);
    if kh.is_empty() {
        return None;
    }
    let mut pieces = Vec::new();
    let mut at = 0;
    for &(a, b) in &kh {
        pieces.push(&key[at..a]);
        at = b;
    }
    pieces.push(&key[at..]);
    // (two placeholders side by side: where one ends is not known)
    if pieces[1..pieces.len() - 1].iter().any(|p| p.is_empty()) {
        return None;
    }
    let weight = pieces.iter().map(|p| p.chars().filter(|c| !c.is_whitespace()).count()).sum();
    Some(Tpl { out: parts(key, val)?, pieces, weight })
}

/// The parts of `s` a template's placeholders stand for, if it is one of it.
fn fit<'a>(t: &Tpl, s: &'a str) -> Option<Vec<&'a str>> {
    let n = t.pieces.len();
    let rest = s.strip_prefix(t.pieces[0])?;
    let rest = rest.strip_suffix(t.pieces[n - 1])?;
    let mut args = Vec::new();
    let mut r = rest;
    for p in &t.pieces[1..n - 1] {
        let i = r.find(p)?;
        args.push(&r[..i]);
        r = &r[i + p.len()..];
    }
    args.push(r);
    Some(args)
}

/// `said`, which `format!` made of `key`, in the words `val` has for it.
pub(crate) fn put(lang: Lang, key: &'static str, val: &'static str, said: &str) -> Option<String> {
    if holes(key).is_empty() {
        return Some(val.to_owned());
    }
    let tpl = template(key, val)?;
    let args = fit(&tpl, said)?;
    let own = args.iter().map(|a| if has_han(a) { lang.words().get(a, "").unwrap_or(a).to_owned() } else { (*a).to_owned() }).collect::<Vec<_>>();
    Some(tpl.put(lang, &args, &own))
}

/// What a text is taken apart at, when it is known only piece by piece. A language's file has each as it writes it.
pub(crate) const SEPARATORS: &[&str] = &["\n", "：", "；", "，", "。", "、", " · ", "（", "）", "「", "」"];

impl Table {
    /// The first of a text's words stands, where `pairs` has it more than once.
    pub fn new(lang: Lang, pairs: impl IntoIterator<Item = (&'static str, &'static str)>) -> Table {
        let mut exact = HashMap::new();
        let mut tpls = Vec::new();
        for (k, v) in pairs {
            if let std::collections::hash_map::Entry::Vacant(e) = exact.entry(k) {
                e.insert(v);
                tpls.extend(template(k, v));
            }
        }
        tpls.sort_by_key(|t: &Tpl| std::cmp::Reverse(t.weight));
        Table { lang, exact, tpls }
    }

    pub fn exact(&self, s: &str) -> Option<&'static str> {
        self.exact.get(s).copied()
    }

    /// The templates `s` can have been made with, the most specific one first.
    pub fn fits<'a>(&self, s: &'a str) -> impl Iterator<Item = Fitted<'_, 'a>> {
        self.tpls.iter().filter_map(move |tpl| Some(Fitted { table: self, tpl, args: fit(tpl, s)? }))
    }

    /// `s` in the table's language: a part it does not know stays as it is. `None`: nothing of it is known.
    pub fn say(&self, s: &str) -> Option<String> {
        self.look(s, 0, false)
    }

    /// The same, only where every part is known.
    pub fn whole(&self, s: &str) -> Option<String> {
        self.look(s, 0, true)
    }

    fn look(&self, s: &str, depth: u32, strict: bool) -> Option<String> {
        if let Some(v) = self.exact(s) {
            return Some(v.to_owned());
        }
        let trimmed = s.trim();
        if trimmed.len() != s.len() && !trimmed.is_empty() {
            let at = s.find(trimmed).unwrap_or(0);
            return self.look(trimmed, depth, strict).map(|v| format!("{}{v}{}", &s[..at], &s[at + trimmed.len()..]));
        }
        // (a label under way: "…" after it)
        if let Some(rest) = s.strip_suffix('…').filter(|r| !r.is_empty() && depth < 8) {
            return self.look(rest, depth + 1, strict).map(|v| format!("{v}…"));
        }
        if depth > 4 {
            return None;
        }
        // (the heaviest template whose parts all translate: a lighter one can fit too, e.g.
        // "做了 {} 个节点，{kept} 个没变，{secs:.1} 秒" also fits "{} 个节点，{secs:.1} 秒")
        let mut partial = None;
        for f in self.fits(s) {
            let done: Vec<Option<String>> = f.args.iter().map(|a| if has_han(a) { self.look(a, depth + 1, true) } else { Some((*a).to_owned()) }).collect();
            let whole = done.iter().all(Option::is_some);
            if !whole && (strict || partial.is_some()) {
                continue;
            }
            let args: Vec<String> = done.into_iter().zip(&f.args).map(|(d, a)| d.unwrap_or_else(|| (*a).to_owned())).collect();
            let out = f.put(&args);
            if whole {
                return Some(out);
            }
            partial = Some(out);
        }
        // (one of several: its name, then which)
        if let Some((name, which)) = s.rsplit_once(' ').filter(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            && let Some(name) = self.look(name, depth + 1, true)
        {
            return Some(format!("{name} {which}"));
        }
        // (which one, then what of it: `#3 停在…`)
        if let Some((which, what)) = s.split_once(' ').filter(|(n, _)| n.strip_prefix('#').is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())))
            && let Some(what) = self.look(what, depth + 1, strict)
        {
            return Some(format!("{which} {what}"));
        }
        // (piece by piece between its punctuation, when every piece is known)
        if let Some(sep) = SEPARATORS.iter().find(|sep| s.contains(**sep)) {
            let mut out = Vec::new();
            for p in s.split(sep) {
                if p.trim().is_empty() || !has_han(p) {
                    out.push(p.to_owned());
                } else {
                    match self.look(p, depth + 1, true) {
                        Some(v) => out.push(v),
                        None => return partial,
                    }
                }
            }
            return Some(out.join(self.exact(sep).unwrap_or(sep)).trim_end().to_owned());
        }
        partial
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn en(pairs: &[(&'static str, &'static str)]) -> Table {
        Table::new(Lang::EN, pairs.iter().copied().chain([("：", ": "), ("，", ", ")]))
    }

    #[test]
    fn templates_and_pieces() {
        let t = en(&[("「{}」不接数值", "\"{}\" takes no number"), ("提示词", "Prompt"), ("启动 {} 失败：{e}", "Starting {} failed: {e}"), ("{a} 和 {b}", "{b} and {a}")]);
        let fits = |s: &str| t.fits(s).next().map(|f| f.args.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>());
        assert_eq!(fits("「提示词」不接数值"), Some(vec!["提示词".to_owned()]));
        assert_eq!(fits("启动 korat 失败：no"), Some(vec!["korat".to_owned(), "no".to_owned()]));
        assert_eq!(t.say("「提示词」不接数值").as_deref(), Some("\"Prompt\" takes no number"));
        assert_eq!(t.say("A 和 B").as_deref(), Some("B and A"));
        assert_eq!(t.say("  提示词：提示词，x").as_deref(), Some("  Prompt: Prompt, x"));
        assert_eq!(t.say("提示词 3…").as_deref(), Some("Prompt 3…"));
        assert_eq!(t.say("#3 启动 x 失败：提示词").as_deref(), Some("#3 Starting x failed: Prompt"));
        assert_eq!(en(&[("{a} 在 {} 只能是 {}–{}", "{a} must be {3}–{4} on {2}")]).say("7 在 x 只能是 1–2").as_deref(), Some("7 must be 1–2 on x"));
        assert_eq!(holes("{1} {{x}} {e} {:#}"), vec![(0, 3), (10, 13), (14, 18)]);
    }

    /// A part not known stays as it is, and only where the whole need not be known.
    #[test]
    fn what_is_not_known_stays() {
        let t = en(&[("启动 {} 失败", "couldn't start {}")]);
        assert_eq!(t.say("启动 小猫 失败").as_deref(), Some("couldn't start 小猫"));
        assert_eq!(t.whole("启动 小猫 失败"), None);
        assert_eq!(t.say("没见过的话"), None);
    }

    /// A message `format!` made: taken apart by the template it was made of, whatever stands in it.
    #[test]
    fn a_made_text_is_made_again_in_other_words() {
        let made = |key, val, said: &str| put(Lang::EN, key, val, said);
        assert_eq!(made("删除 {path} 失败：{e}", "Löschen von {path}: {e}", "删除 a：b/图 失败：没有").as_deref(), Some("Löschen von a：b/图: 没有"));
        assert_eq!(made("{n} 个", "{m} Stück", "3 个"), None, "a part the text has not");
        assert_eq!(made("没有权限", "Kein Zugriff", "没有权限").as_deref(), Some("Kein Zugriff"));
        assert_eq!(made("{a}{b}", "{b}{a}", "xy"), None, "where one part ends is not known");
    }

    #[test]
    fn a_word_goes_by_its_number() {
        let t = en(&[("做了 {} 个节点，{kept} 个没变", "Ran {} {1|node|nodes}, {kept} {kept|is|are} as before")]);
        assert_eq!(t.say("做了 1 个节点，2 个没变").as_deref(), Some("Ran 1 node, 2 are as before"));
        assert_eq!(t.say("做了 3 个节点，1 个没变").as_deref(), Some("Ran 3 nodes, 1 is as before"));
        assert_eq!(wrong("做了 {n} 个", "Ran {n} {n|node|nodes}"), None);
        assert!(wrong("做了 {n} 个", "Ran {m}").is_some() && wrong("做了 {n} 个", "Ran some").is_some());
    }
}
