//! The interface's texts in its language. Korat's pages are written in Chinese, and their texts looked up as they are
//! shown (`korat_lang::Table`): in the language's file (`app/lang`), then in the English one. What is not found shows as it
//! is. The catalogue of media models brings its own words, in Chinese and English (`media::catalog::words`).
//!
//! The backend speaks English: its messages are put into the interface's language where they come in ([`from_backend`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use korat_lang::Table;
pub use korat_lang::{Lang, has_han, set, system};

pub fn lang() -> Lang {
    korat_lang::current()
}

/// The language a setting names ("" = the system's, and so is one there is no file of any more).
pub fn of_setting(s: &str) -> Lang {
    Lang::of(s).unwrap_or_else(system)
}

/// A table for each language, made when it is first asked for.
fn each(tables: &'static OnceLock<Vec<OnceLock<Table>>>, l: Lang, make: impl FnOnce() -> Table) -> &'static Table {
    let at = Lang::all().position(|x| x == l).unwrap_or(0);
    tables.get_or_init(|| Lang::all().map(|_| OnceLock::new()).collect())[at].get_or_init(make)
}

/// Which node library is in use, as a number: its words are part of the interface's.
fn library() -> usize {
    std::ptr::from_ref(crate::graph::library::active()) as usize
}

/// The words of the library in use in a language.
fn of_library(l: Lang) -> impl Iterator<Item = (&'static str, &'static str)> {
    let of = crate::graph::library::active().words[l.code()].as_object();
    of.into_iter().flatten().filter_map(|(k, v)| Some((k.as_str(), v.as_str()?))).filter(|(k, _)| !k.contains(korat_lang::OTHER))
}

/// The interface's texts: the language's own and the library's in it, and the English of what they do not have. One for each library there was.
fn table(l: Lang) -> &'static Table {
    static TABLES: Mutex<Vec<(Lang, usize, &'static Table)>> = Mutex::new(Vec::new());
    let at = library();
    let mut all = TABLES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((.., t)) = all.iter().find(|x| (x.0, x.1) == (l, at)) {
        return t;
    }
    // (the catalogue's words last: one that is in the file keeps what it is there)
    let english = Lang::EN.words().pairs(true).chain(of_library(Lang::EN)).chain(crate::media::catalog::words());
    let t: &'static Table = Box::leak(Box::new(Table::new(l, l.words().pairs(true).chain(of_library(l)).chain(english))));
    all.push((l, at, t));
    t
}

/// Every text of the interface with what it is in its language: for an interface that looks them up itself.
#[cfg(feature = "phone")]
pub fn all() -> HashMap<String, String> {
    let l = lang();
    if l == Lang::ZH {
        return HashMap::new();
    }
    Lang::EN.words().pairs(true).map(|(k, _)| (k.to_owned(), tr_in(l, k))).collect()
}

/// A text of the interface in one language, whichever it is in.
pub fn tr_in(l: Lang, s: &str) -> String {
    if l == Lang::ZH || !has_han(s) {
        return s.to_owned();
    }
    table(l).say(s).unwrap_or_else(|| {
        korat_lang::missed(l, s, "");
        s.to_owned()
    })
}

/// A text of the interface in its language (Chinese: as it is).
pub fn tr(s: &str) -> Arc<str> {
    static CACHE: Mutex<Option<((Lang, usize), HashMap<String, Arc<str>>)>> = Mutex::new(None);
    let l = lang();
    if l == Lang::ZH || !has_han(s) {
        return Arc::from(s);
    }
    let now = (l, library());
    let mut held = CACHE.lock().unwrap();
    let (of, known) = held.get_or_insert_with(|| (now, HashMap::new()));
    if *of != now || known.len() > 20_000 {
        known.clear();
        *of = now;
    }
    if let Some(v) = known.get(s) {
        return v.clone();
    }
    let v: Arc<str> = tr_in(l, s).into();
    known.insert(s.to_owned(), v.clone());
    v
}

/// A text of the interface in English, whatever the interface's language (a name that must be ASCII).
pub fn english(s: &str) -> String {
    tr_in(Lang::EN, s)
}

/// A heading (a node category, an option's name): `tr`, its first letter a capital (the same word is a lowercase slot name elsewhere).
pub fn heading(s: &str) -> String {
    let t = tr(s);
    let mut c = t.chars();
    match c.next() {
        Some(f) if lang() != Lang::ZH => f.to_uppercase().chain(c).collect(),
        _ => t.to_string(),
    }
}

/// The name of a node's input or output: `tr`, its first letter a small one in English (the same word is an option's name elsewhere);
/// a name in capitals ("VAE") and a person's stay.
pub fn slot(s: &str) -> String {
    let t = tr(s);
    let mut c = t.chars();
    match (c.next(), c.clone().next()) {
        (Some(f), Some(next)) if lang() == Lang::EN && f.is_ascii_uppercase() && next.is_ascii_lowercase() && !t.starts_with("Gaussian") => f.to_lowercase().chain(c).collect(),
        _ => t.to_string(),
    }
}

/// The name of a list of them, where the file's word is for one (a slot's "model", a tab's "Workflow"): under `@@many`.
pub fn many(s: &'static str) -> Arc<str> {
    let l = lang();
    match l.words().other(s, "many").or_else(|| (l != Lang::ZH).then(|| Lang::EN.words().other(s, "many")).flatten()) {
        Some(v) => Arc::from(v),
        None => tr(s),
    }
}

/// Names one after another, as a sentence has them.
pub fn list_in(l: Lang, names: &[String]) -> String {
    names.join(if l == Lang::ZH { "、" } else { table(l).exact("、").unwrap_or(", ") })
}

/// `tr` of an owned text, given back as fluent takes it.
pub fn tr_arc(s: Arc<str>) -> Arc<str> {
    fluent::keys::written(if lang() == Lang::ZH || !has_han(&s) { s } else { tr(&s) })
}

// ---------------------------------------------------------------- the backend's messages

/// A message of the backend (English) in the interface's language.
pub fn from_backend(s: &str) -> String {
    from_backend_in(lang(), s)
}

fn from_backend_in(l: Lang, s: &str) -> String {
    if l == Lang::EN {
        return s.to_owned();
    }
    static TABLES: OnceLock<Vec<OnceLock<Table>>> = OnceLock::new();
    let t = each(&TABLES, l, || Table::new(l, l.words().pairs(false)));
    if let Some(v) = backend_words(l, t, s, 0) {
        return v;
    }
    // ("x: y" of anyhow's chain: each part)
    let parts: Vec<&str> = s.split(": ").collect();
    if parts.len() > 1 {
        let colon = if l == Lang::ZH { "：" } else { table(l).exact("：").unwrap_or(": ") };
        return parts.iter().map(|p| backend_words(l, t, p, 0).unwrap_or_else(|| (*p).to_owned())).collect::<Vec<_>>().join(colon);
    }
    s.to_owned()
}

fn backend_words(l: Lang, t: &Table, s: &str, depth: u32) -> Option<String> {
    if let Some(v) = t.exact(s) {
        return Some(v.to_owned());
    }
    if depth > 4 {
        return None;
    }
    let f = t.fits(s).next()?;
    // (what its messages put in, the kinds of what flows and the names of inputs, is under `@@word`: not looked up on its
    // own, as a user's text could be one)
    let args: Vec<String> = f.args.iter().map(|a| l.words().other(a, "word").map(str::to_owned).or_else(|| backend_words(l, t, a, depth + 1)).unwrap_or_else(|| (*a).to_owned())).collect();
    Some(f.put(&args))
}

// ---------------------------------------------------------------- the files

/// Every text of the app a language's file has, with its English, as `korat_lang::scan` finds them: this app's, its
/// catalogue's, the Agent's, the backend's messages.
#[cfg(all(debug_assertions, feature = "desktop"))]
fn every_text() -> Vec<(String, String)> {
    use korat_lang::scan;
    let own = |v: (&str, &str)| (v.0.to_owned(), v.1.to_owned());
    let agent = scan::texts(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/agent")).into_iter().filter_map(|t| Some((t.zh, t.en?)));
    // (one meaning for each on the app's own pages: the first, as `table` has it)
    let mut had = std::collections::HashSet::new();
    let shown = Lang::EN.words().pairs(true).chain(crate::media::catalog::words()).filter(|(k, _)| had.insert(*k)).map(own);
    let mut all = scan::keyed(shown.chain(agent).chain(agent_client::tool_words()));
    for (l, what) in [(Lang::EN, "many"), (Lang::ZH, "word")] {
        // (the backend's words are English already)
        all.extend(l.words().others(what).map(|(k, v)| (format!("{k}@@{what}"), if l == Lang::ZH { k } else { v }.to_owned())));
    }
    all.extend(Lang::ZH.words().pairs(false).map(|(en, _)| own((en, en))));
    all
}

/// Writes a language's file with every text there is to translate (`korat --words CODE`): a new one, or one there is with
/// what it lacks. `pseudo`: the English in brackets, to see on screen what does not go through the languages.
#[cfg(all(debug_assertions, feature = "desktop"))]
pub fn write_words(code: &str, to: Option<&std::path::Path>) -> Result<String, String> {
    use korat_lang::scan;
    let kept = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("lang/{code}.json"));
    let to = to.map_or(kept, Into::into);
    if matches!(code, "zh" | "en") {
        return Err("the Chinese is the source's, and what lacks its English the tests say".into());
    }
    let all = every_text();
    let (text, missing) = if code == "pseudo" {
        let lines: Vec<(&str, String)> = std::iter::once(("@name", "[Pseudo]".to_owned())).chain(all.iter().map(|(k, en)| (k.as_str(), format!("[{en}]")))).collect();
        (scan::written(&lines), 0)
    } else {
        let old = std::fs::read_to_string(&to).unwrap_or_else(|_| format!("{{\"@name\": {:?}}}", code));
        scan::updated(&old, &all)?
    };
    std::fs::write(&to, text).map_err(|e| format!("{}: {e}", to.display()))?;
    Ok(format!("{}: {} texts, {missing} to translate", to.display(), all.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn english_of(s: &str) -> Option<String> {
        table(Lang::EN).whole(s)
    }

    /// Every node's title, blurb, slots, widgets and fixed choices have English.
    #[test]
    fn every_node_in_english() {
        use crate::graph::{Src, W};
        let mut miss = Vec::new();
        // (one of before is never shown: its names are what its files' wires go by)
        for d in crate::graph::defs().iter().filter(|d| !crate::graph::is_before(d.op)) {
            let mut words = vec![d.title, d.blurb, d.cat];
            words.extend(d.inputs.iter().chain(&d.outputs).map(|s| s.name));
            for w in &d.widgets {
                words.push(w.label());
                // (an API model's voices are names)
                let names = w.key() == "voice" && matches!(d.does(), crate::graph::Does::Api(_));
                if let W::Combo { src: Src::Fixed(c), .. } = w
                    && !names
                {
                    words.extend(c.iter().copied());
                }
            }
            miss.extend(words.into_iter().filter(|s| has_han(s) && english_of(s).is_none()).map(|s| format!("{}: {s}", d.key)));
        }
        assert!(miss.is_empty(), "{miss:#?}");
    }

    /// Every text of this app's source has English: what is written on screen anywhere is in `lang/en.json`.
    #[test]
    fn every_text_in_english() {
        // (what is never shown in the interface's words: the made-up contents of the demo's scenes, a machine's scripts,
        // the names the Agent's first frame is told by)
        const NOT_SHOWN: [&str; 2] = ["demo.rs", "first_frame.rs"];
        // (the nodes of before, as files have them)
        const OF_BEFORE: &str = "graph/before/";
        // (looked for in what a provider answers)
        const NOT_OURS: [&str; 2] = ["余额", "欠费"];
        let miss: Vec<String> = korat_lang::scan::texts(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"))
            .into_iter()
            // (nor what options of nodes of before were called)
            .filter(|t| !NOT_SHOWN.iter().any(|f| t.file.ends_with(f)) && !t.file.replace('\\', "/").contains(OF_BEFORE) && !NOT_OURS.contains(&t.zh.as_str()) && !t.zh.contains("$HOME"))
            .filter(|t| t.en.is_none() && english_of(&t.zh).is_none() && english_of(&korat_lang::scan::sample(&t.zh)).is_none())
            .map(|t| format!("{}:{}: {}", t.file, t.line, t.zh))
            .collect();
        assert!(miss.is_empty(), "no English in lang/en.json: {miss:#?}");
    }

    /// Source strings from the mobile client that share the desktop translation table.
    fn of_the_phone() -> Vec<(String, String)> {
        let texts: Vec<String> = serde_json::from_str(include_str!("../tests/phone-strings.json")).unwrap();
        texts.into_iter().enumerate().map(|(i, text)| (format!("phone-strings.json:{}", i + 2), text)).collect()
    }

    #[test]
    fn every_text_of_the_phone_in_english() {
        let all = of_the_phone();
        let miss: Vec<_> = all.iter().filter(|(_, s)| !Lang::EN.words().pairs(true).any(|(k, _)| k == s)).collect();
        assert!(all.len() > 100 && miss.is_empty(), "no English in lang/en.json: {miss:#?}");
    }

    /// A node's texts have their English with the node, in the library's words: `lang/en.json` has only those of them that this app's source
    /// names as well.
    #[test]
    fn no_node_s_text_is_kept_twice() {
        let own: std::collections::HashSet<String> = korat_lang::scan::texts(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")).into_iter().filter(|t| !t.file.replace('\\', "/").contains("graph/before/")).map(|t| t.zh).chain(of_the_phone().into_iter().map(|t| t.1)).collect();
        let of_nodes: std::collections::HashSet<&str> = of_library(Lang::EN).map(|(k, _)| k).collect();
        let twice: Vec<&str> = Lang::EN.words().pairs(true).map(|(k, _)| k).filter(|k| of_nodes.contains(k) && !own.contains(*k)).collect();
        assert!(twice.is_empty(), "in lang/en.json and in backend/nodes/words/en.json: {twice:#?}");
    }

    /// The Agent's errors and logs are for whoever works on it, so they are in English; what a person reads has both
    /// languages beside each other. Chinese alone is only what these say.
    #[test]
    fn the_agent_s_errors_in_english() {
        // (what the model reads, and the panes no window opens)
        const FILES: [&str; 5] = ["host/src/catalog.rs", "client/src/tool_defaults.rs", "host/src/prompt_profile/template.rs", "host/local-model/src/prompts.rs", "agent/pane-kit/src/"];
        // (in a file: the words that are not an error)
        const WORDS: [(&str, &[&str]); 13] = [
            // the stored name of the temporary workspace, which the interface says in its own words
            ("client/src/workspaces.rs", &["临时工作区"]),
            ("host/src/storage.rs", &["临时工作区"]),
            ("host/src/workspace_dirs.rs", &["临时工作区"]),
            // what the model is asked, or has answered
            ("host/local-model/src/service.rs", &["这张图里是什么？", "帮我看看", "把这段日志整理成表格。"]),
            ("host/src/api.rs", &["更新", "进度", "说明当前进展、重要发现或下一步计划", "结构化结果"]),
            ("ui/chat/src/orchestration.rs", &["当前状态："]),
            ("ui/chat/src/tool_view.rs", &["… 已达到", "（目录为空）", "未找到匹配文件", "未找到匹配内容", "是", "否"]),
            // what a shell says
            ("host/src/run_environment.rs", &["不是内部或外部命令", "不是內部或外部命令", "内部コマンドまたは外部コマンド"]),
            ("host/src/conversation_store.rs", &["CREATE TABLE"]),
            // labels a test leaves out
            ("panes/tasks/src/subagents.rs", &[""]),
            ("panes/tasks/src/workflow_progress.rs", &[""]),
            // what the settings' search finds a row by
            ("ui/settings-conv/src/pane.rs", &[" "]),
            // samples of a font and of the spelling check
            ("agent/pa", &["敏捷的棕色狐狸", "永和九年", "拼写"]),
        ];
        let alone: Vec<String> = korat_lang::scan::texts(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/agent"))
            .into_iter()
            .filter(|t| t.en.is_none() && !FILES.iter().any(|f| t.file.contains(f)))
            .filter(|t| !WORDS.iter().any(|(f, words)| t.file.contains(f) && words.iter().any(|w| t.zh.contains(w))))
            .map(|t| format!("{}:{}: {}", t.file, t.line, t.zh))
            .collect();
        assert!(alone.is_empty(), "Chinese alone: an error is in English, what a person reads is `ui_text!` or `t`: {alone:#?}");
    }

    /// Every language's file reads, and its translations have the placeholders of their texts.
    #[test]
    fn every_language_s_file_is_sound() {
        let wrong: Vec<String> = Lang::all().flat_map(korat_lang::scan::faults).collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn both_ways() {
        // (the language stays Chinese: tests run side by side)
        let en = |s: &str| table(Lang::EN).say(s);
        assert_eq!(en("文本生成").as_deref(), Some("Text Generation"));
        assert_eq!(en("  思考：回复").as_deref(), Some("  thinking: reply"));
        assert_eq!(en("没见过的话"), None);
        assert_eq!(en("运行了 11 个节点，1 个使用缓存，1.2 秒").as_deref(), Some("Ran 11 nodes, 1 cached, 1.2 s"));
        assert_eq!(en("运行了 1 个节点，3 个使用缓存，1.2 秒").as_deref(), Some("Ran 1 node, 3 cached, 1.2 s"));
        assert_eq!(&*tr("文本生成"), "文本生成");
        let zh = |s: &str| from_backend_in(Lang::ZH, s);
        assert_eq!(zh("\"image\" is connected to a text"), "「图像」接的是文本");
        assert_eq!(zh("graph: the prompt is empty"), "graph：提示词是空的");
        assert_eq!(zh("something new"), "something new");
    }
}
