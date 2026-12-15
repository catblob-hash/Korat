//! What the editors keep per task page ([`PageText`]: the layout boxes; [`Page`]: whose mask or boxes an editor
//! shows), the model families' names, and [`Dep`], which reads what the backend says of a model family
//! (`/studio/info`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The task pages, each with its own inputs and its own feed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Page {
    #[default]
    Text,
    Img2Img,
    Inpaint,
    Edit,
    Control,
    Layout,
    Upscale,
    Video,
    /// Vidu S3 Avatar: a portrait and speech make a talking video.
    Avatar,
    /// Vidu S3 Editing: a source video (and references) make the edited video.
    VideoEdit,
}

impl Page {
    pub fn key(self) -> &'static str {
        match self {
            Page::Text => "text",
            Page::Img2Img => "img2img",
            Page::Inpaint => "inpaint",
            Page::Edit => "edit",
            Page::Control => "control",
            Page::Layout => "layout",
            Page::Upscale => "upscale",
            Page::Video => "video",
            Page::Avatar => "avatar",
            Page::VideoEdit => "video-edit",
        }
    }

    /// Pages that make a video.
    pub fn video(self) -> bool {
        matches!(self, Page::Video | Page::Avatar | Page::VideoEdit)
    }

    /// Pages with a prompt to write (the upscaler takes none).
    pub fn has_prompt(self) -> bool {
        self != Page::Upscale
    }
}

/// What a model family is called (as korat-serve's `family_name`), for families named before the backend says so.
pub fn family_display(family: &str) -> &str {
    match family {
        "qwen" => "Qwen-Image 2.1",
        "moss" => "MOSS-Image",
        "h3" => "MiniMax-H3-Image",
        "h3v" => "MiniMax H3 audio-video",
        "krea" => "Krea 2",
        "ksr" => "Kandinsky ImageSR 2.0",
        "ideogram" => "Ideogram 4.6",
        "vidu" => "Vidu S3",
        other => other,
    }
}

/// Families with no text encoder (the TE picker is hidden, a switch to them sets `te=""`).
pub fn family_without_te(family: &str) -> bool {
    family == "ksr"
}

/// The steps a family samples when a request does not say (korat-serve's `family_defaults`), for a model the backend
/// does not run yet.
pub fn family_default_steps(family: &str) -> usize {
    match family {
        "moss" => 30,
        "h3" => 6,
        "ideogram" => 12,
        "ksr" | "vidu" => 1,
        _ => 8,
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayoutBox {
    /// object | character | text
    pub label: String,
    pub caption: String,
    pub text: String,
    pub palette: String,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// What a page asks for in words and numbers (its pictures are runtime state, see `app::Media`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PageText {
    pub prompt: String,
    pub negative: String,
    /// img2img / inpaint: how much of the start image is noised away, 0..1.
    pub denoise: f32,
    /// img2img / inpaint: the output takes the start image's own size.
    pub keep_size: bool,
    /// inpaint: brush diameter as a fraction of the picture's longer side.
    pub brush: f32,
    pub seconds: String,
    pub layout: Vec<LayoutBox>,
    pub layout_meta: String,
}

impl Default for PageText {
    fn default() -> Self {
        Self { prompt: String::new(), negative: String::new(), denoise: 1.0, keep_size: true, brush: 0.06, seconds: String::new(), layout: Vec::new(), layout_meta: String::new() }
    }
}

impl PageText {
    pub fn for_page(page: Page) -> Self {
        let mut t = Self::default();
        if page == Page::Img2Img {
            t.denoise = 0.6;
        }
        t
    }
}

/// A setup as `/studio/describe` describes it (or a model family, as `/studio/info` does: no task, models or LoRAs).
#[derive(Clone, Copy)]
pub struct Dep<'a>(pub &'a Value);

impl<'a> Dep<'a> {
    pub fn family(&self) -> &'a str {
        self.0["family"].as_str().unwrap_or("")
    }
    pub fn family_name(&self) -> &'a str {
        self.0["family_name"].as_str().unwrap_or(self.family())
    }
    pub fn list(&self, key: &str) -> Vec<&'a str> {
        self.0[key].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default()
    }
    pub fn stages(&self) -> Vec<&'a str> {
        self.0["precision"]["stages"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default()
    }
    pub fn types(&self) -> Vec<&'a str> {
        self.0["precision"]["types"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default()
    }
    pub fn attention(&self) -> Vec<&'a str> {
        self.0["precision"]["attention"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default()
    }
    pub fn default_precision(&self, key: &str) -> String {
        let (stage, part) = key.split_once('.').unwrap_or((key, ""));
        let v = &self.0["defaults"]["precision"][stage];
        if part.is_empty() { num_text(v) } else { num_text(&v[part]) }
    }
    pub fn accel_doc(&self, field: &str) -> Option<&'a str> {
        self.0["accel"]["fields"][field].as_str()
    }
    /// The steps a request runs when it does not say.
    pub fn default_steps(&self) -> usize {
        self.0["defaults"]["steps"].as_u64().or_else(|| self.0["defaults"]["steps"].as_f64().map(|f| f as u64)).unwrap_or(0) as usize
    }
    /// The default preset name.
    pub fn default_accel_preset(&self) -> String {
        num_text(&self.0["defaults"]["accel"]["preset"])
    }
    /// A field's value under `preset` ("" = the default): what an empty field means.
    pub fn accel_value(&self, preset: &str, field: &str) -> String {
        let (part, key) = field.split_once('.').unwrap_or((field, ""));
        let src = if preset.is_empty() { &self.0["defaults"]["accel"] } else { &self.0["accel"]["presets"][preset] };
        num_text(&src[part][key])
    }
}

/// A JSON value as a field shows it: `3.0` as `3`, strings bare, null as nothing.
pub fn num_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() && f.fract() == 0.0 && f.abs() < 1e15 => format!("{}", f as i64),
            _ => n.to_string(),
        },
        other => other.to_string(),
    }
}

/// The fields of the acceleration group: (field, label, what the family needs: 0 cache, 1 guidance).
pub const ACCEL_FIELDS: &[(&str, &str, u8)] = &[
    ("cache.threshold", "缓存阈值", 0),
    ("cache.front", "前段块数", 0),
    ("cache.back", "后段块数", 0),
    ("cache.start", "复用起点", 0),
    ("cache.end", "复用终点", 0),
    ("cache.max_run", "最多连续复用", 0),
    ("cfg.start", "CFG 起点", 1),
    ("cfg.end", "CFG 终点", 1),
    ("cfg.every", "负向每 N 步", 1),
];

// ---------------------------------------------------------------- Vidu S3 (Avatar, Editing)

// ---------------------------------------------------------------- upscale (Kandinsky ImageSR)
