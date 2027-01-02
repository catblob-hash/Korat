//! What the editors keep per task page ([`PageText`]: the layout boxes; [`Page`]: whose mask or boxes an editor
//! shows), the model families' names, and [`Dep`], which reads what the backend says of a model family
//! (`/studio/info`).

use std::borrow::Cow;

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
        }
    }

    /// Pages that make a video.
    pub fn video(self) -> bool {
        self == Page::Video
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
        "anima" => "Anima",
        "ksr" => "Kandinsky ImageSR 2.0",
        "ideogram" => "Ideogram 4.6",
        "zimage" => "Z-Image",
        "flux1" => "FLUX.1",
        "wan" => "Wan",
        "scail2" => "SCAIL-2",
        "ltx" => "LTX",
        "ltx25" => "LTX-2.5",
        other => other,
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

/// A JSON value as a field shows it: `3.0` as `3`, strings bare, null as nothing.
pub fn num_text(v: &Value) -> String {
    num_str(v).into_owned()
}

/// The same, without a copy of what is text already.
pub fn num_str(v: &Value) -> Cow<'_, str> {
    Cow::Owned(match v {
        Value::Null => return Cow::Borrowed(""),
        Value::String(s) => return Cow::Borrowed(s),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() && f.fract() == 0.0 && f.abs() < 1e15 => format!("{}", f as i64),
            _ => n.to_string(),
        },
        other => other.to_string(),
    })
}

// ---------------------------------------------------------------- upscale (Kandinsky ImageSR)
