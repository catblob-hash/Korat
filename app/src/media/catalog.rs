//! The catalogue of media models and of who runs them: a part of the node library in use (`backend/nodes/api`, whose README is their
//! format). Each entry is read by itself: one this app does not understand is left out, and its nodes say so.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// What a model makes, and what an input takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Image,
    Mask,
    Video,
    Audio,
    /// Words: a transcript, a document read (only as an output).
    Text,
    /// A 3D model.
    Mesh,
    /// Gaussian splats.
    Splat,
    /// A movement of a skeleton.
    Motion,
    Midi,
    /// Any other file.
    File,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub key: String,
    pub title: String,
    pub out: Kind,
    /// What it makes besides, each an output of its own.
    #[serde(default)]
    pub more: Vec<More>,
    pub zh: String,
    pub en: String,
    #[serde(default)]
    pub inputs: Vec<Input>,
    pub widgets: Vec<Widget>,
    /// No one runs it any more: nodes of it in workflows stay, no new ones are offered.
    #[serde(default)]
    pub gone: bool,
    /// What services call it besides its key and title (to tell it in their lists).
    #[serde(default)]
    pub names: Vec<String>,
    /// Names some service has for each of its uses, a set each (the first whose condition holds is the one).
    #[serde(default)]
    pub by_use: Vec<Vec<Task>>,
    /// Who made it (from its file), and that name in English.
    #[serde(skip)]
    pub maker: String,
    #[serde(skip)]
    pub maker_en: String,
}

/// An output of a model besides its first.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct More {
    pub key: String,
    pub ty: Kind,
    pub name: String,
    pub en: String,
}

/// What a service calls a model while some things are wired or set (conditions as in a variant's `if`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Task {
    #[serde(rename = "if", skip_serializing_if = "Vec::is_empty")]
    pub when: Vec<String>,
    pub id: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub key: String,
    pub ty: Kind,
    /// How many of it (more than one: as many inputs on the node).
    #[serde(default = "one")]
    pub max: usize,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub en: String,
}

fn one() -> usize {
    1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Wk {
    Text,
    Choice,
    Int,
    Float,
    Toggle,
    Seed,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Widget {
    pub key: String,
    pub kind: Wk,
    #[serde(default)]
    pub lines: bool,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub def: Value,
    #[serde(default)]
    pub of: Vec<Value>,
    #[serde(default)]
    pub min: f64,
    #[serde(default)]
    pub max: f64,
    #[serde(default)]
    pub step: f64,
    #[serde(default)]
    pub omit: Option<f64>,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub en: String,
    #[serde(default, deserialize_with = "some_strings")]
    pub show: Vec<String>,
}

/// One string or a list of them.
fn some_strings<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Some {
        One(String),
        Many(Vec<String>),
    }
    Ok(match Option::<Some>::deserialize(d)? {
        None => Vec::new(),
        Some(Some::One(s)) => vec![s],
        Some(Some::Many(v)) => v,
    })
}

// ---------------------------------------------------------------- who runs them

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub en: String,
    #[serde(default)]
    pub keys_url: String,
    /// Listed in the settings as it is (a leader's own service). The others are formats: a provider of the user's
    /// speaks one at an address.
    #[serde(default)]
    pub builtin: bool,
    pub base: String,
    /// What its requests read as `var.<key>`, where its regions say nothing of them.
    #[serde(default)]
    pub vars: Map<String, Value>,
    /// Its language models: the format they are asked in, at its address (a region's too) with `path` after it.
    #[serde(default)]
    pub llm: Option<Llm>,
    #[serde(default)]
    pub regions: Vec<Region>,
    pub cred: Vec<Cred>,
    pub auth: Auth,
    #[serde(default)]
    pub headers: Map<String, Value>,
    #[serde(default)]
    pub upload: Option<Upload>,
    /// Where files of one input or of one kind go, when not there.
    #[serde(default)]
    pub uploads: BTreeMap<String, Upload>,
    #[serde(default)]
    pub flows: HashMap<String, Flow>,
    #[serde(default, rename = "as")]
    pub how: How,
    #[serde(default)]
    pub mime: Option<Value>,
    #[serde(default)]
    pub mask: Option<String>,
    /// What is set once for all its models, on its page in the settings.
    #[serde(default)]
    pub options: Vec<Opt>,
    #[serde(default)]
    pub routes: Vec<Route>,
}

/// How a provider's language models are asked.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Llm {
    pub format: crate::api::Format,
    #[serde(default)]
    pub path: String,
    /// It lists its models (else they are only typed in).
    #[serde(default = "yes")]
    pub list: bool,
}

fn yes() -> bool {
    true
}

/// A setting of a provider's own: `opt.<key>` in its templates.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Opt {
    pub key: String,
    /// A toggle, a choice or a text.
    pub kind: Wk,
    #[serde(default)]
    pub of: Vec<Value>,
    #[serde(default)]
    pub def: Value,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub en: String,
    #[serde(default)]
    pub tip: String,
    #[serde(default)]
    pub tip_en: String,
    /// What is made differs with it: what was made before is not it.
    #[serde(default)]
    pub changes: bool,
}

impl Opt {
    pub fn label(&'static self) -> (&'static str, &'static str) {
        called(USUAL, &self.key, &self.name, &self.en)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub name: String,
    pub en: String,
    pub base: String,
    /// What its requests read as `var.<key>` there (the region in a host of the account's own: `cn-beijing`).
    #[serde(default)]
    pub vars: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cred {
    pub key: String,
    pub label: String,
    #[serde(default)]
    pub en: String,
    #[serde(default)]
    pub optional: bool,
    /// No secret: what of the account it is for (a workspace's id), set beside the key's name and seen as it is.
    #[serde(default)]
    pub plain: bool,
    /// What it is for, where it is not plain.
    #[serde(default)]
    pub tip: String,
    #[serde(default)]
    pub tip_en: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Auth {
    /// `{cred.id}:{cred.secret}` as HTTP Basic (one that is written as base64 already is a `header`).
    Basic {
        value: String,
    },
    Header {
        name: String,
        value: String,
    },
    Query {
        name: String,
        value: String,
    },
    Jwt {
        iss: String,
        secret: String,
    },
    Tc3 {
        service: String,
        version: String,
        #[serde(default)]
        region: String,
    },
    Volc4 {
        service: String,
        region: String,
    },
    /// A token asked for with the key (OAuth's client credentials), good for as long as its answer says.
    Oauth {
        url: String,
        #[serde(default)]
        form: Map<String, Value>,
        /// `{cred.id}:{cred.secret}`, where the key goes as HTTP Basic.
        #[serde(default)]
        basic: String,
        /// Where the token is in the answer, when not at `access_token`.
        #[serde(default)]
        token: String,
        #[serde(default)]
        query: String,
    },
    Chatgpt {},
    /// As the user wrote it in one of its options (`opt.headers`): `Authorization: Bearer {key}`, `?key={key}`.
    Lines {
        of: String,
    },
}

/// How files go, for every input or by input (`*`: the others).
#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
pub enum How {
    All(String),
    By(BTreeMap<String, String>),
    #[default]
    Unsaid,
}

impl How {
    pub fn of(&self, input: &str) -> Option<&str> {
        match self {
            How::All(s) => Some(s),
            How::By(m) => m.get(input).or_else(|| m.get("*")).map(String::as_str),
            How::Unsaid => None,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upload {
    #[serde(default)]
    pub start: Option<Request>,
    pub send: Request,
    pub value: Value,
    /// The value is an address signed for the upload: without what comes after its `?`.
    #[serde(default)]
    pub bare: bool,
    /// What the request then needs on top.
    #[serde(default)]
    pub headers: Map<String, Value>,
}

/// A request of a flow (a submit, a poll, …); what it does not say is empty.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Map<String, Value>,
    pub body: Value,
    pub ok: Option<Fine>,
    /// `true`: the body as multipart/form-data, `"url"`: as the fields of a web form; an upload's `send`: the form's fields.
    pub form: Value,
    /// The body is a file itself, with its type, not something written about it.
    pub raw: bool,
    /// Where an object is whose entries all go into an upload's form.
    pub fields: String,
    pub auth: Option<bool>,
    pub action: String,
    pub stream: String,
    // (a poll's)
    pub every: f64,
    pub status: String,
    pub done: Vec<Value>,
    pub failed: Vec<Value>,
    pub done_if: String,
    /// A value here means it failed (an operation that is over says so in one field and why in another).
    pub failed_if: String,
    pub progress: String,
    // (a step's after a task that is a task of its own)
    #[serde(deserialize_with = "some_strings")]
    pub task: Vec<String>,
    pub poll: Option<Box<Request>>,
}

/// The values of an answer that say it went well.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fine {
    pub path: String,
    pub is: Vec<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flow {
    pub submit: Request,
    /// Where the task's number is in the answer (the first of these that is there).
    #[serde(default, deserialize_with = "some_strings")]
    pub task: Vec<String>,
    #[serde(default)]
    pub poll: Option<Request>,
    #[serde(default, deserialize_with = "some_requests")]
    pub fetch: Vec<Request>,
    #[serde(default)]
    pub cancel: Option<Request>,
    pub result: Vec<Take>,
    #[serde(default, deserialize_with = "some_strings")]
    pub error: Vec<String>,
}

fn some_requests<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Request>, D::Error> {
    let v = match Value::deserialize(d)? {
        Value::Null => Vec::new(),
        Value::Array(v) => v,
        v => vec![v],
    };
    v.into_iter().map(|v| serde_json::from_value(v).map_err(serde::de::Error::custom)).collect()
}

/// Where a result is in an answer, and what it is there.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Take {
    #[serde(default)]
    pub path: String,
    #[serde(rename = "as")]
    pub how: String,
    #[serde(default)]
    pub auth: bool,
    #[serde(default)]
    pub pcm: Option<u32>,
    #[serde(default)]
    pub channels: Option<u16>,
    /// Which of the model's `more` it is ("": its first output).
    #[serde(default)]
    pub to: String,
    /// What its file is called, where nothing in it says so (`srt`).
    #[serde(default)]
    pub ext: String,
    /// Asked for by itself: the path reads the answer of a GET there, not that of the last request.
    #[serde(default)]
    pub get: String,
    /// Texts that are the parts of one: put together with this between them.
    #[serde(default)]
    pub join: Option<String>,
    /// Of `srt`: what each thing found at the path says when it is heard.
    #[serde(default)]
    pub cue: Option<Cue>,
}

/// The parts of a transcript that subtitles are made of, by the names a service has for them.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cue {
    pub text: String,
    pub start: String,
    /// When it ends; or `long`: how long it is.
    #[serde(default)]
    pub end: String,
    #[serde(default)]
    pub long: String,
    /// How many of its units a second has (1: it counts seconds, 1000: milliseconds).
    #[serde(default = "single")]
    pub per: f64,
    /// They are words, not lines: lines are made of them.
    #[serde(default)]
    pub words: bool,
    /// The words have their own spaces, or are parts of words: put together as they are.
    #[serde(default)]
    pub spaced: bool,
}

fn single() -> f64 {
    1.0
}

/// How a provider runs a model (`model` is `*`: any of kind `out`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub model: String,
    #[serde(default)]
    pub out: Option<Kind>,
    /// Of any model (`*`): those that have one of these widgets or inputs.
    #[serde(default)]
    pub having: Vec<String>,
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    #[allow(dead_code)]
    pub doc: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub flow: String,
    #[serde(default)]
    pub headers: Map<String, Value>,
    #[serde(default)]
    pub body: Value,
    #[serde(default)]
    pub form: bool,
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub variants: Vec<Variant>,
    #[serde(default, rename = "as")]
    pub how: How,
    #[serde(default)]
    pub mime: Option<Value>,
    #[serde(default)]
    pub mask: Option<String>,
    #[serde(default)]
    pub lacks: Vec<String>,
    #[serde(default)]
    pub max: BTreeMap<String, usize>,
    #[serde(default)]
    pub of: BTreeMap<String, Vec<Value>>,
    #[serde(default)]
    pub range: BTreeMap<String, (f64, f64)>,
    #[serde(default)]
    pub map: BTreeMap<String, Map<String, Value>>,
    #[serde(default)]
    pub rules: Vec<Rule>,
    /// Where its results are, when not where its flow has them.
    #[serde(default)]
    pub result: Vec<Take>,
}

/// What holds for a route while something is wired or set (`if`; always where it says nothing): one of `needs` has to be
/// there, and the widgets named take only this.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rule {
    #[serde(rename = "if", deserialize_with = "some_strings")]
    pub when: Vec<String>,
    #[serde(deserialize_with = "some_strings")]
    pub needs: Vec<String>,
    pub of: BTreeMap<String, Vec<Value>>,
    pub range: BTreeMap<String, (f64, f64)>,
}

/// One of several requests of a route: what it does not say is the route's.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Variant {
    #[serde(rename = "if", deserialize_with = "some_strings")]
    pub when: Vec<String>,
    pub id: String,
    pub path: String,
    pub flow: String,
    pub headers: Map<String, Value>,
    pub body: Value,
    pub form: Option<bool>,
    pub action: String,
}

/// A request a route may make, whole.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    pub when: &'static [String],
    /// What the variant itself calls the model ("": as the route does).
    pub id: &'static str,
    pub path: &'static str,
    pub flow: &'static str,
    pub headers: [&'static Map<String, Value>; 2],
    pub body: &'static Value,
    pub form: bool,
    pub action: &'static str,
}

// ---------------------------------------------------------------- all of it

#[derive(Default)]
pub struct Catalog {
    pub models: Vec<Model>,
    pub providers: Vec<Provider>,
    /// The words of the choices, in English.
    choices: BTreeMap<String, String>,
    /// The models this app cannot read: (key, title, what is wrong).
    pub lost: Vec<(String, String, String)>,
}

/// Reads the catalogue of a library (`api`).
pub fn read(v: &Value) -> Catalog {
    let mut c = Catalog { choices: serde_json::from_value(v["words"].clone()).unwrap_or_default(), ..Catalog::default() };
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let text = |v: &Value| v.as_str().unwrap_or("").to_owned();
    for f in list(&v["models"]) {
        let maker = text(&f["maker"]);
        let en = Some(text(&f["en"])).filter(|e| !e.is_empty()).unwrap_or_else(|| maker.clone());
        for m in list(&f["models"]) {
            let (key, title) = (text(&m["key"]), text(&m["title"]));
            match serde_json::from_value::<Model>(m) {
                Ok(m) => c.models.push(Model { maker: maker.clone(), maker_en: en.clone(), ..m }),
                Err(e) => c.lost.push((key, title, e.to_string())),
            }
        }
    }
    // (by what they make, then by maker, as the library lists them; in their files' order)
    c.models.sort_by_key(|m| (m.out as u8, m.maker_en.to_lowercase()));
    for p in list(&v["providers"]) {
        match serde_json::from_value::<Provider>(p) {
            Ok(p) => c.providers.push(p),
            Err(e) => eprintln!("a provider of the library was left out: {e}"),
        }
    }
    c
}

pub fn catalog() -> &'static Catalog {
    crate::graph::library::active().api
}

/// Something worked out from the catalogue in use: once for each there is.
pub struct Once<T: 'static>(std::sync::Mutex<Vec<(usize, &'static T)>>);

impl<T: Send + Sync> Once<T> {
    pub const fn new() -> Self {
        Once(std::sync::Mutex::new(Vec::new()))
    }

    pub fn get(&self, make: impl FnOnce() -> T) -> &'static T {
        let of = std::ptr::from_ref(catalog()) as usize;
        let known = |l: &Vec<(usize, &'static T)>| l.iter().find(|x| x.0 == of).map(|x| x.1);
        if let Some(t) = known(&self.0.lock().unwrap_or_else(|p| p.into_inner())) {
            return t;
        }
        // (not held while it is worked out: that may ask for another)
        let t: &'static T = Box::leak(Box::new(make()));
        let mut l = self.0.lock().unwrap_or_else(|p| p.into_inner());
        known(&l).unwrap_or_else(|| {
            l.push((of, t));
            t
        })
    }
}

pub fn model(key: &str) -> Option<&'static Model> {
    static AT: Once<HashMap<&'static str, usize>> = Once::new();
    let at = AT.get(|| catalog().models.iter().enumerate().map(|(i, m)| (m.key.as_str(), i)).collect());
    at.get(key).map(|i| &catalog().models[*i])
}

pub fn provider(id: &str) -> Option<&'static Provider> {
    catalog().providers.iter().find(|p| p.id == id)
}

impl Provider {
    /// Its route for a model: its own, or (`any`) the one for any model of its kind.
    pub fn route(&'static self, m: &Model, any: bool) -> Option<&'static Route> {
        self.routes.iter().find(|r| r.model == m.key).or_else(|| if any { self.routes.iter().find(|r| r.model == "*" && r.out == Some(m.out)) } else { None })
    }

    /// What its requests read as `var.<key>` at an address: its region's (the first's at one that is none of them).
    pub fn vars_at(&self, base: &str) -> Map<String, Value> {
        let mut all = self.vars.clone();
        if let Some(r) = self.regions.iter().find(|r| r.base == base).or(self.regions.first()) {
            all.extend(r.vars.clone());
        }
        all
    }

    /// Whether it is a service of its own (not only a protocol others speak).
    pub fn is_service(&self) -> bool {
        self.base.starts_with("https://")
    }
}

impl Route {
    /// The requests it may make, the first whose condition holds is the one: its own, or its variants (which take from it
    /// what they do not say).
    pub fn asks(&'static self) -> Vec<Ask> {
        static NONE: OnceLock<Map<String, Value>> = OnceLock::new();
        let none = NONE.get_or_init(Map::new);
        let or = |a: &'static str, b: &'static str| if a.is_empty() { b } else { a };
        if self.variants.is_empty() {
            return vec![Ask { when: &[], id: "", path: &self.path, flow: &self.flow, headers: [&self.headers, none], body: &self.body, form: self.form, action: &self.action }];
        }
        self.variants
            .iter()
            .map(|v| Ask {
                when: &v.when,
                id: &v.id,
                path: or(&v.path, &self.path),
                flow: or(&v.flow, &self.flow),
                headers: [&self.headers, &v.headers],
                body: if v.body.is_null() { &self.body } else { &v.body },
                form: v.form.unwrap_or(self.form),
                action: or(&v.action, &self.action),
            })
            .collect()
    }
}

// ---------------------------------------------------------------- what things are called

/// The keys every maker's models share, and what they are called on the nodes.
const USUAL: &[(&str, &str, &str)] = &[
    ("prompt", "提示词", "prompt"),
    ("negative", "负面提示词", "negative prompt"),
    ("aspect", "宽高比", "aspect ratio"),
    ("size", "尺寸", "size"),
    ("resolution", "分辨率", "resolution"),
    ("width", "宽度", "width"),
    ("height", "高度", "height"),
    ("seconds", "时长（秒）", "duration (s)"),
    ("count", "数量", "count"),
    ("seed", "种子", "seed"),
    ("quality", "质量", "quality"),
    ("style", "风格", "style"),
    ("format", "格式", "format"),
    ("background", "背景", "background"),
    ("steps", "步数", "steps"),
    ("guidance", "引导强度", "guidance scale"),
    ("strength", "重绘强度", "denoising strength"),
    ("fps", "帧率", "frame rate"),
    ("sound", "生成音频", "generate audio"),
    ("enhance", "改写提示词", "rewrite prompt"),
    ("camera", "运镜", "camera motion"),
    ("motion", "运动幅度", "motion amplitude"),
    ("text", "文本", "text"),
    ("voice", "音色", "voice"),
    ("speed", "语速", "speed"),
    ("pitch", "音调", "pitch"),
    ("volume", "音量", "volume"),
    ("language", "语言", "language"),
    ("emotion", "情绪", "emotion"),
    ("stability", "稳定性", "stability"),
    ("similarity", "相似度", "similarity"),
    ("lyrics", "歌词", "lyrics"),
    ("instrumental", "纯音乐", "instrumental"),
    ("sample_rate", "采样率", "sample rate"),
    ("bitrate", "码率", "bitrate"),
    ("safety", "安全容忍度", "safety tolerance"),
    ("watermark", "水印", "watermark"),
    ("thinking", "思考", "thinking"),
    ("search", "联网搜索", "web search"),
];

const USUAL_INPUTS: &[(&str, &str, &str)] = &[
    ("image", "图像", "image"),
    ("first_frame", "首帧", "first frame"),
    ("last_frame", "尾帧", "last frame"),
    ("reference", "参考图", "reference image"),
    ("style", "风格参考图", "style reference"),
    ("mask", "遮罩", "mask"),
    ("video", "视频", "video"),
    ("audio", "音频", "audio"),
    ("face", "人像图", "portrait"),
    ("mesh", "3D 模型", "3D model"),
    ("splat", "高斯泼溅", "Gaussian splats"),
    ("motion", "动作", "motion"),
    ("midi", "MIDI", "MIDI"),
    ("file", "文件", "file"),
];

fn called(of: &[(&'static str, &'static str, &'static str)], key: &str, name: &'static str, en: &'static str) -> (&'static str, &'static str) {
    if !name.is_empty() {
        return (name, en);
    }
    of.iter().find(|(k, ..)| *k == key).map(|(_, zh, en)| (*zh, *en)).unwrap_or(("参数", "parameter"))
}

impl Widget {
    /// Its label, in Chinese and in English.
    pub fn label(&'static self) -> (&'static str, &'static str) {
        called(USUAL, &self.key, &self.name, &self.en)
    }
}

impl Input {
    pub fn label(&'static self) -> (&'static str, &'static str) {
        called(USUAL_INPUTS, &self.key, &self.name, &self.en)
    }
}

/// A choice as the node keeps and shows it (`null`: the API's own default).
pub fn choice_text(v: &Value) -> String {
    match v {
        Value::Null => OWN_DEFAULT.to_owned(),
        Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

pub const OWN_DEFAULT: &str = "默认";

/// Every Chinese text the catalogue brings onto the nodes, with its English.
pub fn words() -> Vec<(&'static str, &'static str)> {
    let c = catalog();
    let capital = |(zh, en): (&'static str, &'static str)| -> (&'static str, &'static str) {
        let mut c = en.chars();
        let first = c.next().into_iter().flat_map(char::to_uppercase);
        (zh, first.chain(c).collect::<String>().leak())
    };
    let mut v: Vec<(&'static str, &'static str)> = vec![(OWN_DEFAULT, "default")];
    v.extend(c.choices.iter().map(|(zh, en)| (zh.as_str(), en.as_str())));
    for m in &c.models {
        v.push((&m.zh, &m.en));
        v.push((&m.maker, &m.maker_en));
        // (a widget's name starts with a capital, as the other nodes' do; an input's does not)
        v.extend(m.widgets.iter().map(Widget::label).map(capital));
        v.extend(m.more.iter().map(|o| (o.name.as_str(), o.en.as_str())));
        for i in &m.inputs {
            let (zh, en) = i.label();
            v.push((zh, en));
            if i.max > 1 {
                // (图像1, image 1, …: leaked once, as the nodes' own labels are)
                v.extend((1..=i.max).map(|k| (&*format!("{zh}{k}").leak(), &*format!("{en} {k}").leak())));
            }
        }
    }
    for p in &c.providers {
        if !p.en.is_empty() {
            v.push((&p.name, &p.en));
        }
        v.extend(p.regions.iter().map(|r| (r.name.as_str(), r.en.as_str())));
        v.extend(p.cred.iter().filter(|c| !c.en.is_empty()).map(|c| (c.label.as_str(), c.en.as_str())));
        v.extend(p.cred.iter().filter(|c| !c.tip.is_empty()).map(|c| (c.tip.as_str(), c.tip_en.as_str())));
        v.extend(p.options.iter().map(Opt::label).map(capital));
        v.extend(p.options.iter().filter(|o| !o.tip.is_empty()).map(|o| (o.tip.as_str(), o.tip_en.as_str())));
    }
    let mut seen = std::collections::HashSet::new();
    v.retain(|(zh, en)| zh != en && seen.insert(*zh));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_keys_parts_and_its_regions() {
        let c = catalog();
        let there = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../backend/nodes/api/providers");
        for p in &c.providers {
            assert!(there.join(format!("{}.json", p.id)).is_file(), "{}: its file is named for another", p.id);
            // (a part in plain sight is set beside the name; the key itself is the rest)
            assert!(p.cred.is_empty() || p.cred.iter().any(|c| !c.plain), "{}: a key of nothing secret", p.id);
            // (what is in plain sight is never what makes a key filled in)
            assert!(p.cred.iter().all(|c| !c.plain || c.optional), "{}: a part in plain sight it needs", p.id);
            assert!(p.cred.iter().all(|c| c.tip.is_empty() == c.tip_en.is_empty()), "{}: a tip in one language", p.id);
            assert!(p.regions.is_empty() || p.regions[0].base == p.base, "{}: its first region is its address", p.id);
        }
        let d = provider("dashscope").unwrap();
        assert_eq!(d.vars_at("https://dashscope-intl.aliyuncs.com")["region"], "ap-southeast-1");
        assert_eq!(d.vars_at(&d.base)["region"], "cn-beijing");
        assert!(d.cred.iter().any(|c| c.key == "workspace" && c.plain && c.optional));
    }

    #[test]
    fn the_catalogue_reads() {
        let c = catalog();
        assert!(!c.models.is_empty() && !c.providers.is_empty());
        let keys: std::collections::HashSet<&str> = c.models.iter().map(|m| m.key.as_str()).collect();
        assert_eq!(keys.len(), c.models.len(), "a model twice");
        for p in &c.providers {
            let written = format!("{p:?}");
            for o in &p.options {
                assert!(matches!(o.kind, Wk::Toggle | Wk::Choice | Wk::Text), "{}: {}", p.id, o.key);
                assert!(o.kind != Wk::Choice || o.of.contains(&o.def), "{}: {}: the default is none of its choices", p.id, o.key);
                assert!(o.kind != Wk::Toggle || o.def.is_boolean(), "{}: {}", p.id, o.key);
                assert!(written.contains(&format!("opt.{}", o.key)), "{}: nothing asks for opt.{}", p.id, o.key);
            }
            for r in &p.routes {
                if let Some(m) = c.models.iter().find(|m| m.key == r.model) {
                    let known = |k: &str| m.widgets.iter().any(|w| w.key == k) || m.inputs.iter().any(|i| i.key == k);
                    for x in &r.rules {
                        let named = x.when.iter().map(|c| crate::media::template::cond_name(c)).chain(x.needs.iter().map(|c| crate::media::template::cond_name(c))).chain(x.of.keys().chain(x.range.keys()).map(String::as_str));
                        for k in named {
                            assert!(known(k), "{}: {}: a rule names {k:?}", p.id, r.model);
                        }
                        for (k, v) in &x.of {
                            let w = m.widgets.iter().find(|w| w.key == *k).unwrap();
                            assert!(w.kind != Wk::Choice || v.iter().all(|v| super::super::among(&w.of, v)), "{}: {}: a rule has a choice of {k:?} there is not", p.id, r.model);
                        }
                    }
                }
                assert!(r.model == "*" || keys.contains(r.model.as_str()), "{}: no model {}", p.id, r.model);
                for a in r.asks() {
                    assert!(p.flows.contains_key(a.flow), "{}: {}: no flow {:?}", p.id, r.model, a.flow);
                }
            }
        }
        for m in &c.models {
            assert!(!m.maker_en.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)), "{}: its maker has no English name", m.key);
            // (one nobody here runs by name may still be had at a relay, or be only known by its names)
            assert!(!m.gone || !c.providers.iter().any(|p| p.routes.iter().any(|r| r.model == m.key)), "{}: gone, yet run by someone", m.key);
        }
    }
}
