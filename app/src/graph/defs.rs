//! What a kind of node is made of. The kinds themselves come from the backend's node library (`library`, `docs/node-protocol.md`): a definition
//! read is a [`Def`], and stays for good, as a node may be drawn and run by it on any thread. An [`Op`] is a kind's name; what it is
//! is asked with [`def`]. What flows between nodes is a list: a node works on each item.

use std::borrow::Cow;

use serde_json::{Value, json};

use super::library;
use super::rules::Expr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Image,
    Mask,
    Text,
    Video,
    Audio,
    /// Numbers (Int, Float, a picture's size…): what a number widget's input takes.
    Number,
    /// True or false (ComfyUI's BOOLEAN): what a switch's input takes.
    Bool,
    /// Anything (Preview's input); as an output, what came in (a switch's: the type of what it picks).
    Any,
    /// A gateway (its node): what puts the LLM services and MCP tools wired to it on its address.
    Gateway,
    // ---- files of other kinds, all carried as `Data::Files`
    /// The mesh of a 3D model: its vertices, faces, UVs, and of its materials all but their textures and normal maps, which are pictures on wires of
    /// their own. (One that comes whole, from a program or a request somebody wrote, has those and its bones still.)
    Mesh,
    /// What moves a mesh: its skeleton, how its vertices hang from that, and its animations. Of that mesh, and nothing without it.
    Rig,
    /// Gaussian splats.
    Splat,
    /// A movement of a skeleton.
    Motion,
    Midi,
    /// Any file: a document, subtitles, a vector picture, a table, …
    File,
    /// What stays in the backend (a model, a latent, …), by the library's name of it: only a reference to it is carried here.
    Held(&'static str),
}

/// The library's own types that files of before and the tests name.
#[allow(non_upper_case_globals, dead_code)]
impl Ty {
    pub const Model: Ty = Ty::Held("model");
    pub const Clip: Ty = Ty::Held("text_encoder");
    pub const Vae: Ty = Ty::Held("vae");
    pub const Cond: Ty = Ty::Held("conditioning");
    pub const Latent: Ty = Ty::Held("latent");
    pub const Vision: Ty = Ty::Held("vision");
    pub const Speech: Ty = Ty::Held("speech");
    pub const Mover: Ty = Ty::Held("motion_model");
    pub const Maker: Ty = Ty::Held("generator_3d");
    pub const Music: Ty = Ty::Held("music_model");
}

/// The types that are carried here, by their names in a library.
pub const CARRIED: [(&str, Ty); 15] = [
    ("image", Ty::Image),
    ("mask", Ty::Mask),
    ("text", Ty::Text),
    ("video", Ty::Video),
    ("audio", Ty::Audio),
    ("number", Ty::Number),
    ("bool", Ty::Bool),
    ("any", Ty::Any),
    ("gateway", Ty::Gateway),
    ("mesh", Ty::Mesh),
    ("rig", Ty::Rig),
    ("splat", Ty::Splat),
    ("motion", Ty::Motion),
    ("midi", Ty::Midi),
    ("file", Ty::File),
];

impl Ty {
    pub fn name(self) -> &'static str {
        match self {
            Ty::Image => "图像",
            Ty::Mask => "遮罩",
            Ty::Text => "文本",
            Ty::Video => "视频",
            Ty::Audio => "音频",
            Ty::Number => "数值",
            Ty::Bool => "布尔",
            Ty::Any => "任意",
            Ty::Gateway => "网关",
            Ty::Mesh => "3D 网格",
            Ty::Rig => "骨骼动画",
            Ty::Splat => "高斯泼溅",
            Ty::Motion => "动作",
            Ty::Midi => "MIDI",
            Ty::File => "文件",
            Ty::Held(k) => library::active().types.get(k).map_or(k, |t| t.name),
        }
    }

    /// Its name in a library, and what a tool's parameter of it is told as.
    pub fn key(self) -> &'static str {
        match self {
            Ty::Held(k) => k,
            t => CARRIED.iter().find(|(_, x)| *x == t).map_or("any", |x| x.0),
        }
    }

    /// The kind of this name, of those that are carried.
    #[cfg(feature = "web")]
    pub fn of_key(key: &str) -> Option<Ty> {
        CARRIED.iter().find(|(k, _)| *k == key).map(|x| x.1)
    }

    /// Whether it is carried as files whatever is in them (`Data::Files`).
    pub fn is_files(self) -> bool {
        matches!(self, Ty::Mesh | Ty::Rig | Ty::Splat | Ty::Motion | Ty::Midi | Ty::File)
    }

    /// Whether what an output of type `self` carries can go into an input of type `to`: a number or a true / false into
    /// a text is written out, a true / false into a number is 1 or 0, a mask into a picture is a grey one; what is a file goes where any
    /// file does; an output of any type (a switch's) goes anywhere, what it carries is checked when it runs. (Only what can be meant in one
    /// way: a picture is no mask by itself, its lightness, a channel and its transparency are all as likely.)
    pub fn fits(self, to: Ty) -> bool {
        if self == Ty::Gateway || to == Ty::Gateway {
            return self == to;
        }
        self == to || to == Ty::Any || self == Ty::Any || (matches!(self, Ty::Number | Ty::Bool) && to == Ty::Text) || (self == Ty::Bool && to == Ty::Number) || (self == Ty::Mask && to == Ty::Image) || (to == Ty::File && (self.is_files() || matches!(self, Ty::Video | Ty::Audio)))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SlotDef {
    pub name: &'static str,
    pub ty: Ty,
    pub optional: bool,
    /// What it is called where one of these holds, instead of `name`.
    pub names: &'static [(Expr, &'static str)],
    /// Whether it is there (none said: always). One with a wire shows in any case.
    pub show: Option<&'static Expr>,
    /// The widget it feeds, drawn on that widget's row (ComfyUI's widget input): wired, the value comes from the wire.
    pub widget: Option<&'static str>,
    /// Shows only once the input before it is wired (image_2 after image_1, …).
    pub grow: bool,
    /// A number or text widget's input made for it (every Int / Float / Text widget has one, see `sockets`). Like
    /// every widget's input, its dot shows only while it is wired or a wire is let go over its widget.
    pub socket: bool,
    /// It takes what nothing else of any kind does too: a gateway's wire (a preview's says what is there).
    pub every: bool,
    /// A wire into it while it is not there stops the run (else what comes in is left out).
    pub insist: bool,
    /// Which files of the lists a model that comes in may be.
    pub takes_file: Option<&'static Expr>,
    /// The other kinds of thing it takes for the same part: a picture's place that takes a video too. What comes in says which
    /// way the node goes; there is no slot a kind.
    pub also: &'static [Ty],
    /// An output of the kind of what comes into the first of these inputs that has a wire (with none: `ty`).
    pub follows: &'static [usize],
    /// An output there only while this input has a wire: a mask that goes along with a picture.
    pub with: Option<usize>,
    /// Its name in files and requests (an output's has `out:` before it: see [`OUT`]).
    pub key: &'static str,
}

/// Before an output's key, so that no output is called what an input or an option is.
pub const OUT: &str = "out:";

const fn slot(name: &'static str, ty: Ty) -> SlotDef {
    SlotDef { name, ty, optional: false, names: &[], show: None, widget: None, grow: false, socket: false, every: false, insist: false, takes_file: None, also: &[], follows: &[], with: None, key: "" }
}

/// A required input or an output of a type.
pub const fn slot_of(name: &'static str, ty: Ty) -> SlotDef {
    slot(name, ty)
}

/// The kinds an output may carry, the likeliest first (never none; more than there is room for are left out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kinds([Option<Ty>; 4]);

impl Kinds {
    pub fn of(t: Ty) -> Kinds {
        Kinds([Some(t), None, None, None])
    }

    pub fn and(mut self, t: Ty) -> Kinds {
        if !self.0.contains(&Some(t))
            && let Some(free) = self.0.iter_mut().find(|k| k.is_none())
        {
            *free = Some(t);
        }
        self
    }

    pub fn iter(self) -> impl Iterator<Item = Ty> {
        self.0.into_iter().flatten()
    }

    pub fn first(self) -> Ty {
        self.0[0].unwrap_or(Ty::Any)
    }

    pub fn one(self) -> bool {
        self.0[1].is_none()
    }

    pub(super) fn map(self, f: impl Fn(Ty) -> Ty) -> Kinds {
        self.iter().skip(1).fold(Kinds::of(f(self.first())), |k, t| k.and(f(t)))
    }

    /// Those of them (`None`: none).
    pub(super) fn only(self, f: impl Fn(Ty) -> bool) -> Option<Kinds> {
        let mut left = self.iter().filter(|t| f(*t));
        let first = Kinds::of(left.next()?);
        Some(left.fold(first, Kinds::and))
    }

    /// Whether one of them goes into a slot.
    pub fn go_into(self, s: &SlotDef) -> bool {
        self.iter().any(|t| s.takes(t))
    }
}

impl SlotDef {
    /// Whether what an output of type `from` carries goes into it.
    pub fn takes(&self, from: Ty) -> bool {
        from.fits(self.ty) || self.also.iter().any(|t| from.fits(*t)) || (self.every && from == Ty::Gateway)
    }

    /// What this output carries when a thing of type `t` comes into `input`, which it goes by.
    pub(super) fn kind_by(&self, input: &SlotDef, t: Ty) -> Ty {
        match input.as_which(t) {
            _ if input.ty == Ty::Any || t == Ty::Any => t,
            t if t == input.ty => self.ty,
            t => t,
        }
    }

    /// What a thing of type `from` goes into it as: itself where the slot takes its kind, else what it is written out as.
    pub fn as_which(&self, from: Ty) -> Ty {
        if from == self.ty || self.also.contains(&from) {
            from
        } else if from.fits(self.ty) {
            self.ty
        } else {
            self.also.iter().copied().find(|t| from.fits(*t)).unwrap_or(self.ty)
        }
    }

    /// Whether it is a slot for things of type `from`, not one that takes them for want of a better.
    pub fn is_for(&self, from: Ty) -> bool {
        self.ty == from || self.also.contains(&from)
    }

    /// The backend's name of it.
    pub(super) const fn k(self, key: &'static str) -> SlotDef {
        SlotDef { key, ..self }
    }
}

pub(super) const fn opt(name: &'static str, ty: Ty) -> SlotDef {
    SlotDef { optional: true, ..slot(name, ty) }
}

/// The input of a widget, drawn on its row.
pub(super) const fn widget_in(name: &'static str, ty: Ty, widget: &'static str) -> SlotDef {
    SlotDef { optional: true, widget: Some(widget), ..slot(name, ty) }
}

/// The param a node keeps the model family it was last for in (worked out from the graph, see `follow`).
pub const FAM_KEY: &str = "_fam";

/// Where a combo's choices come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Src {
    Fixed(&'static [&'static str]),
    /// Files in the inputs folder: "image", "video", "audio", "mesh" or "file" (any other we know).
    Inputs(&'static str),
    /// The lines of another of the node's widgets (a text: Custom Combo's options).
    Lines(&'static str),
    /// The folders in the inputs folder.
    Folders,
    /// The key an API node's model is asked with, among those of every provider that has it.
    Keys,
    /// What the library says: names, or files of the backend's model lists.
    Said(&'static Expr),
}

/// A widget on a node. Numbers are stored as JSON numbers; every widget has a value from the start.
#[derive(Clone, Copy, Debug)]
pub enum W {
    Text {
        key: &'static str,
        label: &'static str,
        multiline: bool,
        def: &'static str,
    },
    Int {
        key: &'static str,
        label: &'static str,
        min: f64,
        max: f64,
        step: f64,
        def: f64,
    },
    Float {
        key: &'static str,
        label: &'static str,
        min: f64,
        max: f64,
        step: f64,
        def: f64,
    },
    Combo {
        key: &'static str,
        label: &'static str,
        src: Src,
        def: &'static str,
    },
    Toggle {
        key: &'static str,
        label: &'static str,
        def: bool,
    },
    /// A colour, written #RRGGBB ("" where the label says what nothing means); its swatch opens the picker.
    Color {
        key: &'static str,
        label: &'static str,
        def: &'static str,
    },
    Button {
        key: &'static str,
        label: &'static str,
    },
    /// LoRAs: a row per LoRA (file, strength, remove) and a row to add one. Stored as `[[file, strength], ...]`.
    Loras {
        key: &'static str,
        src: Src,
    },
}

impl W {
    pub fn key(&self) -> &'static str {
        match *self {
            W::Text { key, .. } | W::Int { key, .. } | W::Float { key, .. } | W::Combo { key, .. } | W::Toggle { key, .. } | W::Color { key, .. } | W::Button { key, .. } | W::Loras { key, .. } => key,
        }
    }
    pub fn label(&self) -> &'static str {
        match *self {
            W::Text { label, .. } | W::Int { label, .. } | W::Float { label, .. } | W::Combo { label, .. } | W::Toggle { label, .. } | W::Color { label, .. } | W::Button { label, .. } => label,
            W::Loras { .. } => "LoRA",
        }
    }
    /// What an empty text box of a node shows: its label (a prompt's, with a negative one beside it, positive prompt).
    pub fn placeholder(&self, with_negative: bool) -> &'static str {
        match self {
            W::Text { key: "prompt", .. } if with_negative => "正面提示词",
            w => w.label(),
        }
    }
    pub fn default_value(&self) -> Value {
        match *self {
            W::Text { def, .. } => json!(def),
            W::Int { def, .. } | W::Float { def, .. } => json!(def),
            W::Combo { def, .. } | W::Color { def, .. } => json!(def),
            W::Toggle { def, .. } => json!(def),
            W::Button { .. } => Value::Null,
            W::Loras { .. } => json!([]),
        }
    }
}

/// What a label says of 0 or of nothing stands on the node where the value would: "时长（秒，0 自动）" is "时长（秒）" and "自动", "Tracks to
/// add (empty: up to the model)" is "Tracks to add" and "up to the model". (In the interface's words; the Agent has the label whole.)
pub fn name_and_rest(label: &str) -> (Cow<'_, str>, Option<&str>) {
    const MARKS: [&str; 3] = [" = ", ": ", " "];
    let parts = |close: char, open: char, comma: char| {
        let (name, inside) = label.strip_suffix(close)?.rsplit_once(open)?;
        let (unit, last) = inside.rsplit_once(comma).unwrap_or(("", inside));
        let said = last.trim_start();
        let said = said.strip_prefix('0').or_else(|| said.strip_prefix('空')).or_else(|| said.strip_prefix("empty"))?;
        let word = said.strip_prefix('：').or_else(|| MARKS.iter().find_map(|m| said.strip_prefix(m)))?;
        let name = name.trim_end();
        Some(match unit {
            "" => (Cow::from(name), Some(word)),
            _ => (format!("{}{unit}{close}", &label[..label.len() - close.len_utf8() - inside.len()]).into(), Some(word)),
        })
    };
    parts('）', '（', '，').or_else(|| parts(')', '(', ',')).unwrap_or((label.into(), None))
}

/// Where a seed widget keeps whether it is drawn anew after each run (its dice button): randomize, else fixed.
pub const SEED_CONTROL: &str = "control";
pub const SEED_RANDOM: &str = "随机";
pub const SEED_FIXED: &str = "固定";
pub const SEED_MAX: f64 = 9_007_199_254_740_991.0;

/// Text Generation's switch: every picture of every wire in one question, not one after the other.
pub const TOGETHER: &str = "together";
/// The largest number the number nodes hold.
pub const NUM_MAX: f64 = 1e12;
/// The step of a number that has none: it moves by the last place it is written to ([`super::stepped`]).
pub const AS_WRITTEN: f64 = 0.0;

/// What a button opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opens {
    Upload,
    /// The system's file dialog: the file picked is a plugin's to read ([`crate::plugins::pick`]).
    Pick,
    Precision,
    Layout,
    /// The same boxes, each with a prompt of its own and nothing else.
    Regions,
    Marks,
    Path,
    Request,
    Address,
    McpAddress,
    /// A page somewhere ([`More::link`]).
    Link,
    /// Nothing: it says where a node that has the network sends what is typed on it.
    Site,
    /// The options that are seldom touched ([`More::advanced`]), on the node itself.
    Rest,
    /// What each LoRA of a list has besides its strength ([`More::row`]).
    Loras,
}

/// The button that shows a node's advanced options, which its reader puts behind them.
pub const REST: &str = "_advanced";
/// ... and the one for what each LoRA has, behind their list. An option of theirs is told among a node's by [`of_row`].
pub const EACH: &str = "_loras";

pub fn of_row(key: &str) -> &'static str {
    library::word(&format!("{EACH}.{key}"))
}

/// A text or a list that goes by what is known of the node: the first that holds, else the last word.
pub type Told<T> = (&'static [(Expr, T)], T);

/// What a library says of an option besides what the option is.
#[derive(Clone, Copy, Debug)]
pub struct More {
    pub key: &'static str,
    pub names: &'static [(Expr, &'static str)],
    pub show: Option<&'static Expr>,
    /// Seldom touched: on the node while its advanced options are open, and while it is not as it starts ([`super::Node::tucks`]).
    pub advanced: bool,
    /// A choice of model files: "" comes first, only files that fit where the loader goes, the first of them put in once it goes somewhere.
    pub auto: bool,
    pub fits: bool,
    pub fill: bool,
    /// A value that is not among the choices goes back to the first while this holds.
    pub strict: Option<&'static Expr>,
    /// The model lists its choices are of.
    pub lists: &'static [&'static str],
    /// What choices are called while this holds.
    pub called: Option<&'static (Expr, Vec<(&'static str, &'static str)>)>,
    /// The option as it is while this holds: another least, another value to start at ([`super::own`]).
    pub own: Option<&'static (Expr, W)>,
    /// What a number starts at as the node is wired (nothing: what it starts at by itself).
    pub start_by: Option<&'static Expr>,
    pub opens: Option<Opens>,
    /// What each row of a list of LoRAs has besides.
    pub row: &'static [(W, More)],
    /// The file that is taken while none is chosen, where the library says ("": the backend's own).
    pub auto_is: Option<&'static Expr>,
    /// The input whose picture the marks are set on, or whose model the option is about.
    pub on: &'static str,
    /// The parts of that model it says the precision of.
    pub stages: &'static [&'static str],
    /// How a text is written, shown while there is none.
    pub form: &'static str,
    /// What says where a link leads: {text, url}.
    pub link: Option<&'static Expr>,
    /// ... or where it leads for everybody, written out: a plugin's.
    pub url: Option<&'static str>,
}

impl More {
    /// Of a button the app puts on a node itself.
    pub fn button(key: &'static str, opens: Opens) -> More {
        More { key, names: &[], show: None, advanced: false, auto: false, fits: false, fill: false, strict: None, lists: &[], called: None, own: None, start_by: None, opens: Some(opens), row: &[], auto_is: None, link: None, url: None, on: "", stages: &[], form: "" }
    }
}

/// Where the model a node goes by is found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Goes {
    /// The file an option names; the first file there is, with none named.
    Named(&'static str),
    First,
    /// That of the node wired to an input; of a node it is wired to itself.
    In(usize),
    Out,
    /// The family it last had; a family by its name.
    Kept,
    Family(&'static str),
}

/// A value an ability is given that the node does not have by the same name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Given {
    Fixed(&'static Value),
    Option(&'static str),
}

/// Where an ability's input comes from: the node's own, or an output of a step before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Comes {
    In(usize),
    Step(usize, usize),
}

/// A step of what a node does.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub does: Does,
    /// For each input of the ability (or, asking the backend, of the node): what goes in.
    pub ins: &'static [Option<Comes>],
    pub with: &'static [(&'static str, Given)],
    /// Which of its outputs are handed on, in order.
    pub outs: &'static [usize],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Does {
    /// Something this app can do ([`super::ability`]).
    App(super::Do),
    /// A node of the backend's.
    Backend(&'static str),
    Service(Service),
    /// A request to a provider: the catalogue's model, by its place there.
    Api(u16),
    Custom,
    /// A function of a plugin's, run here ([`crate::plugins`]).
    Plugin(&'static crate::plugins::Function),
    /// Nothing: a node of before, or one that lacks something.
    Nothing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Service {
    Gateway,
    Llm,
    Tool,
}

/// Names written in an option are inputs: which option, how they are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Written {
    pub key: &'static str,
    pub formula: bool,
    pub ty: Ty,
    pub optional: bool,
}

#[derive(Clone)]
pub struct Def {
    pub op: Op,
    /// Stable name in the workflow files.
    pub key: &'static str,
    pub title: &'static str,
    pub cat: &'static str,
    pub blurb: &'static str,
    pub icon: &'static str,
    pub inputs: Vec<SlotDef>,
    pub outputs: Vec<SlotDef>,
    pub widgets: Vec<W>,
    pub more: Vec<More>,
    pub goes_by: Vec<Goes>,
    /// What it tells the nodes behind it (`said.<input>.<name>` there), besides its results.
    pub says: Vec<(&'static str, Expr)>,
    /// What a node it feeds goes by, where that is not what it goes by itself.
    pub gives: Vec<Goes>,
    /// What stops a run, and what is said then.
    pub refuse: Vec<(Expr, &'static str)>,
    pub written: Option<Written>,
    pub steps: Vec<Step>,
    /// What a plugin's functions on it hand to each other besides its inputs and outputs: nothing of it shows, and no wire reaches it.
    pub between: Vec<SlotDef>,
    /// The option that says whether each step's picture is asked for.
    pub step_preview: Option<&'static str>,
    pub width: f32,
    /// Shows something under its widgets: the file a loader loads, what comes into a Preview or a Save. What a node makes is its outputs, and seen where
    /// they go: nothing of it shows on the node.
    pub preview: bool,
    /// A run makes what leads to these.
    pub output_node: bool,
    /// A run of it changes what the lists of files have: they are read again.
    pub renews: bool,
    /// its results may be others at every run: whoever runs it is asked each time
    pub anew: bool,
    /// Whether an expression of it reads what it is wired to.
    pub reads_to: bool,
    /// What it lacks to work: the library does not have it, or this app cannot do what it says.
    pub lost: Option<&'static str>,
}

impl Def {
    /// A kind with nothing but a name.
    pub fn bare(op: Op) -> Def {
        Def {
            op, key: op.0, title: op.0, cat: "", blurb: "", icon: "Box", inputs: vec![], outputs: vec![], widgets: vec![], more: vec![], goes_by: vec![], gives: vec![], says: vec![], refuse: vec![], written: None, steps: vec![], between: vec![], step_preview: None, width: 280.0, preview: false,
            output_node: false, renews: false, anew: false, reads_to: false, lost: None,
        }
    }

    /// The kinds one of its outputs can be of, its own first: more than one where it goes by an input that takes several.
    pub fn may_give(&self, s: &SlotDef) -> Kinds {
        let input = s.follows.first().and_then(|p| self.inputs.get(*p));
        input.map_or(Kinds::of(s.ty), |i| i.also.iter().fold(Kinds::of(s.ty), |k, t| k.and(s.kind_by(i, *t))))
    }

    pub fn widget(&self, key: &str) -> Option<&W> {
        self.widgets.iter().find(|w| w.key() == key)
    }

    /// What the library says of an option besides.
    pub fn more(&self, key: &str) -> Option<&More> {
        self.more.iter().find(|m| m.key == key)
    }

    /// What it does last: what it is.
    ///
    /// A plugin's can have functions here around one on the backend: then it is a node of the backend's.
    pub fn does(&self) -> Does {
        self.steps.iter().find(|s| matches!(s.does, Does::Backend(_))).or(self.steps.last()).map_or(Does::Nothing, |s| s.does)
    }

    /// The functions of a plugin's that run here.
    pub fn functions(&self) -> impl Iterator<Item = &'static crate::plugins::Function> + '_ {
        self.steps.iter().filter_map(|s| if let Does::Plugin(f) = s.does { Some(f) } else { None })
    }

    /// The ability it is one of, where it is no more than that.
    pub fn ability(&self) -> Option<super::Do> {
        match self.steps[..] {
            [Step { does: Does::App(a), .. }] => Some(a),
            _ => None,
        }
    }

    /// The choice of the type its model computes in.
    pub fn activation(&self) -> Option<&More> {
        self.more.iter().find(|m| m.opens.is_none() && !m.stages.is_empty())
    }

    pub fn opens(&self, what: Opens) -> Option<&More> {
        self.more.iter().find(|m| m.opens == Some(what))
    }

    /// The button that opens the painter of boxes, and whether they are regions.
    pub fn boxes(&self) -> Option<(&More, bool)> {
        self.opens(Opens::Layout).map(|m| (m, false)).or_else(|| Some((self.opens(Opens::Regions)?, true)))
    }
}

/// The categories in a category (the API nodes' by what they make), each with its name there: "API 图像" is "图像" of "API".
pub fn categories_in(cat: &'static str) -> impl Iterator<Item = (&'static str, &'static str)> {
    library::active().categories.iter().filter_map(move |c| Some((*c, c.strip_prefix(cat)?.strip_prefix(' ')?)))
}

/// The category a category is in.
pub fn category_of(cat: &str) -> Option<&str> {
    cat.split_once(' ').map(|c| c.0)
}

/// The nodes that are not steps of a run: they offer what is wired to them (see `services`).
pub fn service_op(op: Op) -> bool {
    matches!(def(op).does(), Does::Service(_))
}

pub fn is_service(op: Op, s: Service) -> bool {
    def(op).does() == Does::Service(s)
}

pub fn does(op: Op, what: super::Do) -> bool {
    def(op).ability() == Some(what)
}

/// Whether a node runs on the backend.
pub fn remote_op(op: Op) -> bool {
    matches!(def(op).does(), Does::Backend(_))
}

/// The nodes that ask the backend: what they make comes to this machine (pictures, a video, texts). The others hand on what it is to do.
pub fn asks_backend(op: Op) -> bool {
    remote_op(op) && def(op).outputs.iter().any(|s| !matches!(s.ty, Ty::Held(_)))
}

/// The input of a node of this key.
pub fn port(op: impl Made, key: &str) -> Option<usize> {
    def(op).inputs.iter().position(|s| s.key == key)
}

/// Every number, text, switch and list-of-choices widget an input of its own (ComfyUI's widget inputs), after the
/// node's own inputs: the number sockets, then the text ones, the switches', the choices' (files keep their ports). A
/// value wired in is the widget's (a choice: a text, one of its choices). `without`: the widgets that have none.
pub(super) fn sockets(d: &mut Def, without: &dyn Fn(&str) -> bool) {
    for pass in 0..4 {
        for w in d.widgets.clone() {
            let (key, label, ty, at) = match w {
                W::Int { key, label, .. } | W::Float { key, label, .. } => (key, label, Ty::Number, 0),
                W::Text { key, label, .. } | W::Color { key, label, .. } => (key, label, Ty::Text, 1),
                W::Toggle { key, label, .. } => (key, label, Ty::Bool, 2),
                W::Combo { key, label, src: Src::Fixed(_) | Src::Said(_), .. } => (key, label, Ty::Text, 3),
                _ => continue,
            };
            if at != pass || without(key) || d.inputs.iter().any(|s| s.widget == Some(key)) {
                continue;
            }
            d.inputs.push(SlotDef { optional: true, widget: Some(key), socket: true, key, ..slot(label, ty) });
        }
    }
}

/// A number wired into widget `w`: an integer widget's rounded; outside what the widget takes it is refused.
pub fn wired_number(w: &W, v: f64) -> Result<f64, String> {
    let (min, max, int) = match *w {
        W::Int { min, max, .. } => (min, max, true),
        W::Float { min, max, .. } => (min, max, false),
        _ => return Err(format!("「{}」不接数值", w.label())),
    };
    let v = if int { v.round() } else { v };
    if !v.is_finite() || v < min || v > max {
        return Err(format!("「{}」接进来的 {} 不在 {}–{} 里", w.label(), number_text(v), number_text(min), number_text(max)));
    }
    Ok(v)
}

/// A number as it is written out (no trailing zeros; a whole number without a point).
pub fn number_text(v: f64) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    let r = (v * 1e6).round() / 1e6;
    if r == 0.0 { "0".into() } else { format!("{r}") }
}

/// The kinds there are: the library's.
pub fn defs() -> &'static [Def] {
    &library::active().defs
}

/// What a kind of node, or an ability, is made of.
pub trait Made: Copy {
    fn made(self) -> &'static Def;
}

impl Made for Op {
    fn made(self) -> &'static Def {
        library::def(self)
    }
}

impl Made for super::Do {
    fn made(self) -> &'static Def {
        &super::ability::of(self.0).expect("an ability of the list").sig
    }
}

pub fn def(of: impl Made) -> &'static Def {
    of.made()
}

/// A kind of node by its name, in files and in the library.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Op(pub(super) &'static str);

impl Op {
    /// A kind by its name, whether the library has it or not.
    pub fn named(key: &str) -> Op {
        Op(library::word(key))
    }

    /// Its name in files.
    pub fn key(self) -> &'static str {
        def(self).key
    }
}

/// The library's kind of this name.
pub fn op_of(key: &str) -> Option<Op> {
    library::active().op_of(key)
}
