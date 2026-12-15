//! Chinese and English. The interface is written in Chinese (its texts are the keys of the table, i18n_table.rs); in
//! English each text is looked up as it is shown: whole, else as a template (the parts a format! put in looked up in
//! turn), else piece by piece between its punctuation. What is not found shows as it is. The backend speaks English:
//! its messages are put into Chinese where they come in (`from_backend`).
//!
//! The language: Saved.lang ("" = the system's, "zh", "en"), set at start and by the home bar's switch.

#[path = "i18n_table.rs"]
mod table;
#[path = "i18n_nodes.rs"]
mod nodes;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Zh,
    En,
}

static LANG: AtomicU8 = AtomicU8::new(0);

pub fn lang() -> Lang {
    if LANG.load(Ordering::Relaxed) == 1 { Lang::En } else { Lang::Zh }
}

pub fn en() -> bool {
    lang() == Lang::En
}

pub fn set(l: Lang) {
    LANG.store(if l == Lang::En { 1 } else { 0 }, Ordering::Relaxed);
}

/// The language a setting names ("" = the system's).
pub fn of_setting(s: &str) -> Lang {
    match s {
        "zh" => Lang::Zh,
        "en" => Lang::En,
        _ => system(),
    }
}

/// The system's language: Chinese where the system's first language is Chinese, else English.
pub fn system() -> Lang {
    static SYS: OnceLock<Lang> = OnceLock::new();
    *SYS.get_or_init(|| if system_locale().to_ascii_lowercase().starts_with("zh") { Lang::Zh } else { Lang::En })
}

#[cfg(target_os = "macos")]
fn system_locale() -> String {
    // (the first of the user's preferred languages: `defaults read -g AppleLanguages` prints ( "zh-Hans-CN", ... ))
    std::process::Command::new("defaults")
        .args(["read", "-g", "AppleLanguages"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).split('"').nth(1).map(str::to_owned))
        .or_else(|| std::env::var("LANG").ok())
        .unwrap_or_default()
}

#[cfg(windows)]
fn system_locale() -> String {
    crate::win::ui_language()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn system_locale() -> String {
    ["LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"].iter().filter_map(|k| std::env::var(k).ok()).find(|v| !v.is_empty() && v != "C" && v != "POSIX").unwrap_or_default()
}

fn has_han(s: &str) -> bool {
    s.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c) || ('\u{f900}'..='\u{faff}').contains(&c) || c == '「' || c == '」' || c == '，' || c == '：')
}

// ---------------------------------------------------------------- tables

/// A template: the literal pieces between its placeholders, and how the other language puts the parts back.
struct Tpl {
    pieces: Vec<&'static str>,
    out: Vec<Part>,
    /// letters of its own (more first: the most specific template wins)
    weight: usize,
}

enum Part {
    Lit(&'static str),
    Arg(usize),
}

struct Table {
    exact: HashMap<&'static str, &'static str>,
    tpls: Vec<Tpl>,
}

/// The placeholders of a format string: their spans.
fn holes(s: &str) -> Vec<(usize, usize)> {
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
                && !s[i + 1..j].contains(char::is_whitespace)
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
    let names: Vec<&str> = kh.iter().map(|&(a, b)| &key[a..b]).collect();
    let mut used = vec![false; names.len()];
    let mut out = Vec::new();
    let mut at = 0;
    for (a, b) in holes(val) {
        out.push(Part::Lit(&val[at..a]));
        let name = &val[a..b];
        let k = (0..names.len()).find(|&k| !used[k] && names[k] == name).or_else(|| (0..names.len()).find(|&k| names[k] == name))?;
        used[k] = true;
        out.push(Part::Arg(k));
        at = b;
    }
    out.push(Part::Lit(&val[at..]));
    let weight = pieces.iter().map(|p| p.chars().filter(|c| !c.is_whitespace()).count()).sum();
    Some(Tpl { pieces, out, weight })
}

fn table(pairs: &[(&'static str, &'static str)]) -> Table {
    let mut exact = HashMap::new();
    let mut tpls = Vec::new();
    for &(k, v) in pairs {
        exact.entry(k).or_insert(v);
        if let Some(t) = template(k, v) {
            tpls.push(t);
        }
    }
    tpls.sort_by(|a, b| b.weight.cmp(&a.weight));
    Table { exact, tpls }
}

/// The parts of `s` a template's placeholders stand for, if it is one of it.
fn fit<'a>(t: &Tpl, s: &'a str) -> Option<Vec<&'a str>> {
    let n = t.pieces.len();
    let rest = s.strip_prefix(t.pieces[0])?;
    let rest = rest.strip_suffix(t.pieces[n - 1]).or(if n == 1 { Some(rest) } else { None })?;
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

fn zh_en_table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let mut pairs: Vec<(&'static str, &'static str)> = table::ZH_EN.to_vec();
        pairs.extend_from_slice(EXTRA_ZH_EN);
        pairs.extend_from_slice(nodes::ZH_EN);
        table(&pairs)
    })
}

fn en_zh_table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| table(BACKEND_ZH))
}

/// Words the backend's messages put into their templates (not looked up on their own: a user's text could be one).
fn en_zh_word(s: &str) -> Option<&'static str> {
    BACKEND_WORDS.iter().find(|(e, _)| *e == s).map(|(_, z)| *z)
}

const SEPARATORS: &[(&str, &str)] = &[("\n", "\n"), ("：", ": "), ("；", "; "), ("，", ", "), ("。", ". "), ("、", ", "), (" · ", " · "), ("（", " ("), ("）", ")"), ("「", "\""), ("」", "\"")];

fn zh_en(s: &str, depth: u32) -> Option<String> {
    zh_en_as(s, depth, false)
}

/// `strict`: only a translation with no Chinese left of `s`'s (else, past that, the first template that fits, its
/// unknown parts as they are).
fn zh_en_as(s: &str, depth: u32, strict: bool) -> Option<String> {
    let t = zh_en_table();
    if let Some(v) = t.exact.get(s) {
        return Some((*v).to_owned());
    }
    let trimmed = s.trim();
    if trimmed.len() != s.len() && !trimmed.is_empty() {
        let at = s.find(trimmed).unwrap_or(0);
        return zh_en_as(trimmed, depth, strict).map(|v| format!("{}{v}{}", &s[..at], &s[at + trimmed.len()..]));
    }
    // (a label under way: "…" after it)
    if let Some(rest) = s.strip_suffix('…').filter(|r| !r.is_empty() && depth < 8) {
        return zh_en_as(rest, depth + 1, strict).map(|v| format!("{v}…"));
    }
    if depth > 4 {
        return None;
    }
    // (the heaviest template whose parts all translate: a lighter one can fit across two messages, e.g. "#{} 完成：{}"
    // around "做了 {} 个节点，{kept} 个没变，{secs:.1} 秒" also fits "{} 个节点，{secs:.1} 秒")
    let mut partial = None;
    for tpl in &t.tpls {
        let Some(args) = fit(tpl, s) else { continue };
        let done: Vec<Option<String>> = args.iter().map(|a| if has_han(a) { zh_en_as(a, depth + 1, true) } else { Some((*a).to_owned()) }).collect();
        let whole = done.iter().all(Option::is_some);
        if !whole && (strict || partial.is_some()) {
            continue;
        }
        let args: Vec<String> = done.into_iter().zip(&args).map(|(d, a)| d.unwrap_or_else(|| (*a).to_owned())).collect();
        let out: String = tpl.out.iter().map(|p| match p {
            Part::Lit(l) => *l,
            Part::Arg(k) => args[*k].as_str(),
        }).collect();
        if whole {
            return Some(out);
        }
        partial = Some(out);
    }
    // (piece by piece between its punctuation, when every piece is known)
    for (sep, en) in SEPARATORS {
        if s.contains(sep) {
            let parts: Vec<&str> = s.split(sep).collect();
            let mut out = Vec::new();
            for p in &parts {
                if p.trim().is_empty() || !has_han(p) {
                    out.push((*p).to_owned());
                } else {
                    match zh_en_as(p, depth + 1, true) {
                        Some(v) => out.push(v),
                        None => return partial,
                    }
                }
            }
            return Some(out.join(en).trim_end().to_owned());
        }
    }
    partial
}

fn en_zh(s: &str, depth: u32) -> Option<String> {
    let t = en_zh_table();
    if let Some(v) = t.exact.get(s) {
        return Some((*v).to_owned());
    }
    if depth > 4 {
        return None;
    }
    for tpl in &t.tpls {
        let Some(args) = fit(tpl, s) else { continue };
        let args: Vec<String> = args.iter().map(|a| en_zh_word(a).map(str::to_owned).or_else(|| en_zh(a, depth + 1)).unwrap_or_else(|| (*a).to_owned())).collect();
        return Some(tpl.out.iter().map(|p| match p {
            Part::Lit(l) => *l,
            Part::Arg(k) => args[*k].as_str(),
        }).collect());
    }
    None
}

// ---------------------------------------------------------------- lookups

fn cache() -> &'static Mutex<HashMap<String, Arc<str>>> {
    static C: OnceLock<Mutex<HashMap<String, Arc<str>>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// A text of the interface in its language (Chinese: as it is).
pub fn tr(s: &str) -> Arc<str> {
    if !en() || !has_han(s) {
        return Arc::from(s);
    }
    let mut c = cache().lock().unwrap();
    if let Some(v) = c.get(s) {
        return v.clone();
    }
    let v: Arc<str> = Arc::from(zh_en(s, 0).unwrap_or_else(|| {
        // (KORAT_I18N_MISSES=1: texts the table does not have, for whoever adds to it)
        if std::env::var_os("KORAT_I18N_MISSES").is_some() {
            eprintln!("i18n miss: {s:?}");
        }
        s.to_owned()
    }));
    if c.len() > 20_000 {
        c.clear();
    }
    c.insert(s.to_owned(), v.clone());
    v
}

/// A heading (a node category): `tr`, its first letter a capital (the same word is a lowercase slot name elsewhere).
pub fn heading(s: &str) -> String {
    let t = tr(s);
    let mut c = t.chars();
    match c.next() {
        Some(f) if en() => f.to_uppercase().chain(c).collect(),
        _ => t.to_string(),
    }
}

/// `tr` of an owned text, given back as fluent takes it.
pub fn tr_arc(s: Arc<str>) -> Arc<str> {
    if !en() || !has_han(&s) { s } else { tr(&s) }
}

/// A message of the backend (English) in the interface's language.
pub fn from_backend(s: &str) -> String {
    if en() {
        return s.to_owned();
    }
    // ("x: y" of anyhow's chain: each part)
    if let Some(v) = en_zh(s, 0) {
        return v;
    }
    let parts: Vec<&str> = s.split(": ").collect();
    if parts.len() > 1 {
        return parts.iter().map(|p| en_zh(p, 0).unwrap_or_else(|| (*p).to_owned())).collect::<Vec<_>>().join("：");
    }
    s.to_owned()
}

/// Texts of the interface the table does not have yet (added since it was written).
const EXTRA_ZH_EN: &[(&str, &str)] = &[
    ("文本生成", "Text Generation"),
    ("语言模型（带 lm_head 的 Qwen3.5 / Qwen3-VL）回答提示词，可以看图；思考和回复分两个输出", "A language model (Qwen3.5 / Qwen3-VL with its lm_head) answers the prompt, looking at the pictures; thinking and reply are two outputs"),
    ("最大长度", "Max tokens"),
    ("温度", "Temperature"),
    ("生成文本", "Generating text"),
    ("语言", "Language"),
    ("中文", "中文"),
    ("跟随系统", "System"),
];

/// The backend's messages (graph.rs) in Chinese.
const BACKEND_ZH: &[(&str, &str)] = &[
    ("\"{what}\" is not connected", "「{what}」没接"),
    ("\"{what}\" is connected to {}", "「{what}」接的是{}"),
    ("Load Model", "模型载入"),
    ("Load Text Encoder", "文本编码器载入"),
    ("Load VAE", "VAE 载入"),
    ("MOSS Encoder", "MOSS 编码器"),
    ("Empty Latent", "空 Latent"),
    ("VAE Encode", "VAE 编码"),
    ("Latent Mask", "Latent 遮罩"),
    ("Sampler", "采样器"),
    ("VAE Decode", "VAE 解码"),
    ("Kandinsky Upscale", "Kandinsky 放大"),
    ("H3 Audio-Video", "H3 音视频"),
    ("Text Generation", "文本生成"),
    ("no file", "没有文件"),
    ("no model chosen", "还没选模型"),
    ("model {name} is not in the model folders", "模型 {name} 不在模型目录里"),
    ("{name} is not a diffusion model this backend knows", "{name} 不是这个后端认识的扩散模型"),
    ("LoRA {file} is not in the model folders", "LoRA {file} 不在模型目录里"),
    ("colour / depth control is for MOSS-Image only", "颜色 / 深度控制只给 MOSS-Image 用"),
    ("{name} is not in the model folders", "{name} 不在模型目录里"),
    ("MiniMax H3's VAE only decodes", "MiniMax H3 的 VAE 只能解码"),
    ("\"Latent\" or \"mask\" is connected to the wrong type", "「Latent」或「遮罩」接错了类型"),
    ("inpainting needs the latent of a picture (from VAE Encode), not an empty latent", "局部重绘要一张图的 Latent（VAE 编码的），不是空 Latent"),
    ("this backend has no \"{t}\" node", "后端没有「{t}」节点"),
    ("\"{what}\" is a {} model; this needs {}", "「{what}」是 {} 的模型，这里要 {}"),
    ("connect audio or video, not both: audio with a portrait makes a talking video, a video gets edited", "音频和视频只接一个：音频 + 人像做说话视频，视频做视频编辑"),
    ("Vidu S3 needs speech (talking video) or a source video (video edit)", "Vidu S3 要一段语音（说话视频）或一个源视频（视频编辑）"),
    ("no Kandinsky ImageSR in the model folders", "模型目录里没有 Kandinsky ImageSR"),
    ("set width and height together", "宽度和高度一起设"),
    ("a talking video needs a portrait: connect it to image_1", "说话视频要一张人像：接到 image_1"),
    ("{} is not a VAE this backend knows", "{} 不是这个后端认识的 VAE"),
    ("{}'s VAE does not encode / decode on its own (its own node uses it)", "{} 的 VAE 不能单独编码 / 解码（它在自己的节点里用）"),
    ("Load VAE has no VAE chosen", "VAE 载入还没选 VAE"),
    ("no VAE for {} in the model folders", "模型目录里没有 {} 的 VAE"),
    ("picture too small ({}x{})", "图太小（{}x{}）"),
    ("the empty latent has not been sampled", "空 Latent 还没采样"),
    ("this latent was sampled by {} and {} cannot use it: VAE Decode it to a picture, then VAE Encode that", "这个 Latent 是 {} 采样出来的，{} 用不了：先 VAE 解码成图，再 VAE 编码"),
    ("the VAE of VAE Encode is not the one {} uses", "VAE 编码用的 VAE 不是 {} 用的"),
    ("the latent has no picture", "Latent 没有图"),
    ("the empty latent has not been sampled: put a Sampler in between", "空 Latent 还没采样：中间接一个采样器"),
    ("this latent needs the VAE of {} to decode", "这个 Latent 要 {} 的 VAE 来解"),
    ("no H3 audio VAE in the model folders", "模型目录里没有 H3 的音频 VAE"),
    ("{} is not MiniMax H3's audio VAE", "{} 不是 MiniMax H3 的音频 VAE"),
    ("text encoder {} is not the one {} uses", "文本编码器 {} 不是 {} 用的"),
    ("no text encoder for {} in the model folders", "模型目录里没有 {} 用的文本编码器"),
    ("the edit format must be moss_edit, aitk or aitk_joint", "编辑格式要是 moss_edit、aitk 或 aitk_joint"),
    ("image_{k} is connected to {}", "image_{k} 接的是{}"),
    ("reference and control pictures go through a VAE: connect \"VAE\"", "参考图和控制图要经过 VAE：接上「VAE」"),
    ("{} takes no reference pictures here", "{} 这里不接参考图"),
    ("reference pictures go through a VAE: connect \"VAE\"", "参考图要经过 VAE：接上「VAE」"),
    ("{} is not the VAE {} uses", "{} 不是 {} 用的 VAE"),
    ("the reference pictures are {ntok} tokens; Ideogram 4.6 takes at most 20480", "参考图一共 {ntok} 个 token，Ideogram 4.6 最多 20480"),
    ("the prompt is empty", "提示词是空的"),
    ("{} takes no text conditioning", "{} 不用文本条件"),
    ("the conditioning has no text", "条件没有文本"),
    ("\"Latent\" is not connected (and there is no reference picture to take the size from)", "「Latent」没接（没有参考图可以照着定尺寸）"),
    ("{} does not go through a Sampler: use its own node", "{} 不经过采样器：用它自己的节点"),
    ("\"positive\" is connected to the wrong type", "「正条件」接错了类型"),
    ("denoise must be in (0, 1]", "降噪要在 (0, 1] 里"),
    ("no sampler {sampler}", "没有采样器 {sampler}"),
    ("no scheduler {scheduler}", "没有调度器 {scheduler}"),
    ("the conditioning is from the {} encoder, the model is {}", "条件是 {} 的编码器做的，模型是 {}"),
    ("positive and negative need the same reference pictures", "正负条件的参考图要一样"),
    ("size {w}x{h} is out of range (64 to 8192)", "尺寸 {w}x{h} 不行（64 到 8192）"),
    ("colour / depth maps need MOSS's control LoRA in Load Model", "颜色 / 深度图要在模型载入里加上 MOSS 的控制 LoRA"),
    ("MiniMax H3 only draws from an empty latent", "MiniMax H3 只从空 Latent 画"),
    ("the latent is {}x{}, not a multiple of 16", "Latent 是 {}x{}，不是 16 的倍数"),
    ("a mask goes on the latent of a picture", "遮罩要加在图的 Latent 上"),
    ("{} cannot see pictures (a GGUF language model needs its mmproj GGUF in the same folder)", "{} 看不了图（GGUF 语言模型要把 mmproj GGUF 放在同一个文件夹）"),
    ("no language model in the model folders (a Qwen3.5 / Qwen3-VL with its lm_head)", "模型目录里没有语言模型（带 lm_head 的 Qwen3.5 / Qwen3-VL）"),
    ("cancelled", "已中断"),
];

/// The words the backend's messages put in: the kinds of what flows, the names of inputs.
const BACKEND_WORDS: &[(&str, &str)] = &[
    ("a model", "模型"),
    ("a text encoder", "文本编码器"),
    ("a VAE", "VAE"),
    ("a conditioning", "条件"),
    ("an image", "图像"),
    ("a text", "文本"),
    ("an audio / video file", "音视频文件"),
    ("a video", "视频"),
    ("model", "模型"),
    ("text encoder", "文本编码器"),
    ("image", "图像"),
    ("mask", "遮罩"),
    ("positive", "正条件"),
    ("negative", "负条件"),
    ("prompt", "提示词"),
    ("refiner", "精修模型"),
    ("audio VAE", "音频 VAE"),
    ("speech encoder", "语音编码器"),
    ("LightVAE decoder", "轻量解码 VAE"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_and_pieces() {
        let t = table(&[("「{}」不接数值", "\"{}\" takes no number"), ("提示词", "Prompt"), ("启动 {} 失败：{e}", "Starting {} failed: {e}"), ("{a} 和 {b}", "{b} and {a}")]);
        let fits = |s: &str| t.tpls.iter().find_map(|tpl| fit(tpl, s).map(|a| a.iter().map(|x| x.to_string()).collect::<Vec<_>>()));
        assert_eq!(fits("「提示词」不接数值"), Some(vec!["提示词".to_owned()]));
        assert_eq!(fits("启动 korat 失败：no"), Some(vec!["korat".to_owned(), "no".to_owned()]));
        let tpl = t.tpls.iter().find(|x| x.pieces == ["", " 和 ", ""]).unwrap();
        let out: String = tpl.out.iter().map(|p| match p {
            Part::Lit(l) => l.to_string(),
            Part::Arg(k) => ["A", "B"][*k].to_owned(),
        }).collect();
        assert_eq!(out, "B and A");
        assert_eq!(holes("{1} {{x}} {e} {:#}"), vec![(0, 3), (10, 13), (14, 18)]);
    }

    /// Every node's title, blurb, slots, widgets and fixed choices have English.
    #[test]
    fn every_node_in_english() {
        use crate::graph::{Src, W};
        let mut miss = Vec::new();
        for d in crate::graph::defs().iter() {
            let mut words = vec![d.title, d.blurb, d.cat];
            words.extend(d.inputs.iter().chain(&d.outputs).map(|s| s.name));
            for w in &d.widgets {
                words.push(w.label());
                if let W::Combo { src: Src::Fixed(c), .. } = w {
                    words.extend(c.iter().copied());
                }
            }
            miss.extend(words.into_iter().filter(|s| has_han(s) && zh_en(s, 0).is_none()).map(|s| format!("{}: {s}", d.key)));
        }
        assert!(miss.is_empty(), "{miss:#?}");
    }

    #[test]
    fn both_ways() {
        // (the language stays Chinese: tests run side by side)
        assert_eq!(zh_en("文本生成", 0).as_deref(), Some("Text Generation"));
        assert_eq!(zh_en("  思考：回复", 0).as_deref(), Some("  thinking: reply"));
        assert_eq!(zh_en("没见过的话", 0), None);
        assert_eq!(zh_en("#3 完成：做了 11 个节点，1 个没变，1.2 秒", 0).as_deref(), Some("#3 done: Ran 11 nodes, 1 unchanged, 1.2 s"));
        assert_eq!(&*tr("文本生成"), "文本生成");
        assert_eq!(from_backend("\"image\" is connected to a text"), "「图像」接的是文本");
        assert_eq!(from_backend("graph: the prompt is empty"), "graph：提示词是空的");
        assert_eq!(from_backend("something new"), "something new");
    }
}
