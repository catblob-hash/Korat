//! The languages the app speaks, and the one it speaks now: one for the whole process, Korat's pages and the Agent's.
//!
//! The source is written in Chinese, and a text's Chinese is its key. A language is a file, `app/lang/<code>.json`: a file
//! more is a language more, with nothing to add in the code. Korat's own pages write the Chinese alone, and find its
//! English in `en.json` ([`Table`]); the Agent's write both where they are used ([`t`], [`tf`]). A third language has its
//! words for both in its one file, and a text it does not have shows in English. `docs/translating.md` has the file's
//! format and how to make one.

mod date;
mod plural;
pub mod scan;
mod system;
mod table;
mod words;

use std::fmt::Display;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

pub use system::{locale, system};
pub use table::{Fitted, Table, has_han};
pub use words::{OTHER, Words, parse};

/// A language of the app's: Chinese, English, or one there is a file of. The first one is the source's.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lang(u8);

static CURRENT: AtomicU8 = AtomicU8::new(0);

/// The language in use. Chinese, the source's, until one is [`set`].
pub fn current() -> Lang {
    Lang(CURRENT.load(Ordering::Relaxed))
}

pub fn set(l: Lang) {
    CURRENT.store(l.0, Ordering::Relaxed);
}

/// Every language's code and words, in the order of their numbers: Chinese and English, then the others by code.
fn languages() -> &'static [(&'static str, &'static str, OnceLock<Words>)] {
    static ALL: OnceLock<Vec<(&'static str, &'static str, OnceLock<Words>)>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut files: Vec<(&'static str, &'static str)> = include!(concat!(env!("OUT_DIR"), "/files.rs")).to_vec();
        // (a debug build takes one more from outside, to look at a translation without building)
        #[cfg(debug_assertions)]
        if let Some(path) = std::env::var_os("KORAT_LANG_FILE").map(std::path::PathBuf::from) {
            let code: &'static str = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default().leak();
            let text: &'static str = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("KORAT_LANG_FILE: {e}")).leak();
            files.retain(|(c, _)| *c != code);
            files.push((code, text));
        }
        files.sort_by_key(|(code, _)| (*code != "zh", *code != "en", *code));
        assert!(files[0].0 == "zh" && files[1].0 == "en", "app/lang has zh.json and en.json");
        files.into_iter().map(|(code, text)| (code, text, OnceLock::new())).collect()
    })
}

impl Lang {
    pub const ZH: Lang = Lang(0);
    pub const EN: Lang = Lang(1);

    pub fn all() -> impl Iterator<Item = Lang> {
        (0..languages().len()).map(|i| Lang(i as u8))
    }

    /// Its code, as the settings keep it and its file is named: `zh`, `en`, `pt-BR`.
    pub fn code(self) -> &'static str {
        languages()[self.0 as usize].0
    }

    /// Its name in itself, as a list of languages shows it whatever the interface's.
    pub fn name(self) -> &'static str {
        self.words().about("name").unwrap_or(self.code())
    }

    /// The locale a web page is told: the code, with a country where the file gives one.
    pub fn locale(self) -> &'static str {
        self.words().about("locale").unwrap_or(self.code())
    }

    /// The language there is for a locale (`zh-Hans-CN`, `en_US.UTF-8`): the one of that code, or of as much of its
    /// start as there is, else another of the same tongue.
    pub fn of(locale: &str) -> Option<Lang> {
        let wanted = system::plain(locale);
        let codes: Vec<(Lang, String)> = Lang::all().map(|l| (l, system::plain(l.code()))).collect();
        let mut at = wanted.as_str();
        loop {
            if let Some((l, _)) = codes.iter().find(|(_, c)| c == at) {
                return Some(*l);
            }
            let Some(cut) = at.rfind('-') else { break };
            at = &at[..cut];
        }
        codes.iter().find(|(_, c)| c.split('-').next() == Some(at)).map(|(l, _)| *l)
    }

    pub fn words(self) -> &'static Words {
        let (code, text, words) = &languages()[self.0 as usize];
        words.get_or_init(|| parse(text).unwrap_or_else(|e| panic!("app/lang/{code}.json: {e}")))
    }

    /// A text of the interface written in both languages where it is used.
    pub fn t<'a>(self, zh: &'a str, en: &'a str) -> &'a str {
        match self {
            Lang::ZH => zh,
            Lang::EN => en,
            l => l.words().get(zh, en).unwrap_or_else(|| {
                missed(l, zh, en);
                en
            }),
        }
    }

    /// The same with `{name}` parameters, and words that go by a parameter's number: `{count} {count|hour|hours}`.
    pub fn tf(self, zh: &str, en: &str, params: &[(&str, &dyn Display)]) -> String {
        let template = self.t(zh, en);
        // (an English text in place of a missing one counts as English does)
        let counts = if self != Lang::ZH && std::ptr::eq(template, en) { Lang::EN } else { self };
        fill(counts, template, params)
    }

    /// A text `format!` made of a template written in both languages, `said` in Chinese, as a third language has it: with
    /// what stood in the placeholders. `None`: the language has no words for it, or what stood where cannot be told.
    pub fn made(self, zh: &'static str, en: &'static str, said: &str) -> Option<String> {
        let Some(words) = self.words().get(zh, en) else {
            missed(self, zh, en);
            return None;
        };
        table::put(self, zh, words, said)
    }

    /// Which of a word's forms goes with a number, in the order the language's files write them (`plural`).
    pub fn form(self, number: &str) -> usize {
        plural::form(self.code(), number)
    }
}

impl std::fmt::Debug for Lang {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

/// Kept as its code. One there is no file of any more: English.
impl serde::Serialize for Lang {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.code())
    }
}

impl<'de> serde::Deserialize<'de> for Lang {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let code = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        Ok(Lang::of(&code).unwrap_or(Lang::EN))
    }
}

/// `KORAT_I18N_MISSES=1`: says each text a language's file does not have, once.
pub fn missed(l: Lang, zh: &str, en: &str) {
    static ASKED: OnceLock<bool> = OnceLock::new();
    static SAID: OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    if *ASKED.get_or_init(|| std::env::var_os("KORAT_I18N_MISSES").is_some()) && SAID.get_or_init(Default::default).lock().unwrap().insert(zh.to_owned()) {
        eprintln!("i18n miss: {} {zh:?} {en:?}", l.code());
    }
}

/// [`Lang::t`] in the language in use.
pub fn t(zh: &'static str, en: &'static str) -> &'static str {
    current().t(zh, en)
}

/// [`Lang::tf`] in the language in use.
pub fn tf(zh: &str, en: &str, params: &[(&str, &dyn Display)]) -> String {
    current().tf(zh, en, params)
}

/// Fills a template in one pass: a value that holds a brace stays as it is, and so does what names no parameter.
fn fill(l: Lang, template: &str, params: &[(&str, &dyn Display)]) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(at) = rest.find('{') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let put = rest.find('}').and_then(|end| {
            let mut parts = rest[1..end].split('|');
            let name = parts.next()?;
            let value = params.iter().find(|(k, _)| *k == name)?.1.to_string();
            let forms: Vec<&str> = parts.collect();
            Some((end, if forms.is_empty() { value } else { pick_form(l, &value, &forms).to_owned() }))
        });
        match put {
            Some((end, words)) => {
                out.push_str(&words);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('{');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The form of a word that goes with a number (the last one, where there are fewer than the language has).
fn pick_form<'a>(l: Lang, number: &str, forms: &[&'a str]) -> &'a str {
    forms.get(l.form(number)).or(forms.last()).copied().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_written_in_the_source_come_first() {
        let codes: Vec<&str> = Lang::all().map(Lang::code).collect();
        assert_eq!(codes[..2], ["zh", "en"]);
        assert_eq!((Lang::ZH.name(), Lang::EN.name()), ("简体中文", "English"));
        assert_eq!((Lang::ZH.locale(), Lang::EN.locale()), ("zh-CN", "en-US"));
    }

    #[test]
    fn a_locale_finds_its_language() {
        for zh in ["zh", "zh-Hans-CN", "zh_CN.UTF-8", "zh-SG", "yue", "cmn-Hans"] {
            assert_eq!(Lang::of(zh), Some(Lang::ZH), "{zh}");
        }
        for en in ["en", "en-US", "en_GB.UTF-8"] {
            assert_eq!(Lang::of(en), Some(Lang::EN), "{en}");
        }
        assert_eq!(Lang::of(""), None);
        assert_eq!(Lang::of("C"), None);
    }

    #[test]
    fn a_language_is_kept_as_its_code() {
        assert_eq!(serde_json::to_string(&Lang::EN).unwrap(), "\"en\"");
        for (kept, l) in [("\"zh-CN\"", Lang::ZH), ("\"en-US\"", Lang::EN), ("\"tlh\"", Lang::EN)] {
            assert_eq!(serde_json::from_str::<Lang>(kept).unwrap(), l);
        }
    }

    #[test]
    fn parameters_are_filled_once_and_words_go_by_their_number() {
        let hours = |n: u32| Lang::EN.tf("{count} 小时前", "{count} {count|hour|hours} ago", &[("count", &n)]);
        assert_eq!((hours(1), hours(3)), ("1 hour ago".into(), "3 hours ago".into()));
        assert_eq!(Lang::ZH.tf("{count} 小时前", "", &[("count", &1)]), "1 小时前");
        assert_eq!(Lang::EN.tf("", "{a} and {b}, {c} {", &[("a", &"{b}"), ("b", &2)]), "{b} and 2, {c} {");
    }
}
