//! A language's file, read: a flat JSON object, a text and its translation to a line.
//!
//! - `"保存": "Save"`: the source's text, as the code writes it. The backend's messages come in English: theirs are the
//!   ones with English on the left.
//! - `"模型@@Models": "..."`: the same text where it means another thing: told apart by its English, or by a word for what
//!   it is there (`@@many`, `@@word`).
//! - `"@name"`, `"@locale"`, `"@date"`...: the language itself: what it is called, how it writes dates (`date`).
//! - a translation that starts with `=` is the English, still to be translated (`scan` writes those): as good as none.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::table::of_source;

/// What sets a text's other meaning apart from it.
pub const OTHER: &str = "@@";

#[derive(Default)]
struct Entry {
    plain: Option<&'static str>,
    /// by what tells them apart
    other: Vec<(&'static str, &'static str)>,
}

#[derive(Default)]
pub struct Words {
    about: Vec<(&'static str, &'static str)>,
    map: HashMap<&'static str, Entry>,
    /// the plain ones as the file has them
    pairs: Vec<(&'static str, &'static str)>,
}

impl Words {
    /// What the file says of the language itself.
    pub fn abouts(&self) -> &[(&'static str, &'static str)] {
        &self.about
    }

    pub fn about(&self, what: &str) -> Option<&'static str> {
        self.about.iter().find(|(k, _)| *k == what).map(|(_, v)| *v)
    }

    /// `text`'s words, for the meaning `what` tells apart where the file has it.
    pub fn get(&self, text: &str, what: &str) -> Option<&'static str> {
        let e = self.map.get(text)?;
        e.other.iter().find(|(k, _)| *k == what).map(|(_, v)| *v).or(e.plain)
    }

    /// The words of one meaning alone.
    pub fn other(&self, text: &str, what: &str) -> Option<&'static str> {
        self.map.get(text)?.other.iter().find(|(k, _)| *k == what).map(|(_, v)| *v)
    }

    /// The texts that have one meaning apart, and its words.
    pub fn others<'w>(&'w self, what: &'w str) -> impl Iterator<Item = (&'static str, &'static str)> + 'w {
        let mut v: Vec<_> = self.map.iter().flat_map(move |(k, e)| e.other.iter().filter(move |(w, _)| *w == what).map(move |(_, v)| (*k, *v))).collect();
        v.sort();
        v.into_iter()
    }

    /// The plain texts and their words: the source's (`source`), or the backend's.
    pub fn pairs(&self, source: bool) -> impl Iterator<Item = (&'static str, &'static str)> {
        self.pairs.iter().copied().filter(move |(k, _)| of_source(k) == source)
    }
}

/// Every key and value of a file, in its order: a key twice is an error, which JSON itself would let pass.
pub(crate) struct Lines(pub Vec<(String, String)>);

impl<'de> serde::Deserialize<'de> for Lines {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Lines;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an object of texts")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut m: A) -> Result<Lines, A::Error> {
                let mut v: Vec<(String, String)> = Vec::new();
                let mut seen = std::collections::HashSet::new();
                while let Some((k, w)) = m.next_entry::<Cow<'de, str>, Cow<'de, str>>()? {
                    if !seen.insert(k.clone().into_owned()) {
                        return Err(serde::de::Error::custom(format!("{k:?} is there twice")));
                    }
                    v.push((k.into_owned(), w.into_owned()));
                }
                Ok(Lines(v))
            }
        }
        d.deserialize_map(V)
    }
}

pub fn parse(text: &str) -> Result<Words, String> {
    let Lines(lines) = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let mut w = Words::default();
    for (k, v) in lines {
        let (k, v): (&'static str, &'static str) = (k.leak(), v.leak());
        if let Some(what) = k.strip_prefix('@') {
            if !v.starts_with('=') {
                w.about.push((what, v));
            }
            continue;
        }
        if v.is_empty() || v.starts_with('=') {
            continue;
        }
        match k.split_once(OTHER) {
            Some((text, what)) => w.map.entry(text).or_default().other.push((what, v)),
            None => {
                w.map.entry(k).or_default().plain = Some(v);
                w.pairs.push((k, v));
            }
        }
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_has_texts_their_other_meanings_and_what_is_still_english() {
        let w = parse(r#"{"@name": "Deutsch", "删除": "Löschen", "删除@@Remove": "Entfernen", "关闭": "=Close", "no file": "keine Datei"}"#).unwrap();
        assert_eq!(w.about("name"), Some("Deutsch"));
        assert_eq!((w.get("删除", "Delete"), w.get("删除", "Remove")), (Some("Löschen"), Some("Entfernen")));
        assert_eq!((w.get("关闭", "Close"), w.other("删除", "Delete")), (None, None));
        assert_eq!(w.pairs(true).collect::<Vec<_>>(), [("删除", "Löschen")]);
        assert_eq!(w.pairs(false).collect::<Vec<_>>(), [("no file", "keine Datei")]);
        assert!(parse(r#"{"a": "b", "a": "c"}"#).is_err_and(|e| e.contains("twice")));
    }
}
