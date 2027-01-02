//! Nodes for Korat, written in Rust. A plugin is one `.wasm` file: what its nodes look like (`plugin.json`, in the words of
//! `docs/node-protocol.md`) and the functions behind them. It has what comes into its node and the files of a few
//! folders ([`Call::open`]), or the network and none of that ([`Call::get`]), and nothing else: no other files, no clock. What it gives are values of a few kinds ([`Value`]). `docs/plugins.md` says how to write, build and install one.
//!
//! ```ignore
//! use korat_plugin::{Call, Result, plugin};
//!
//! plugin!("../plugin.json", { "invert" => invert });
//!
//! fn invert(call: &mut Call) -> Result {
//!     let mut image = call.image("image")?;
//!     for p in image.pixels.chunks_exact_mut(4) {
//!         p[..3].iter_mut().for_each(|c| *c = 255 - *c);
//!     }
//!     call.give("image", image);
//!     Ok(())
//! }
//! ```

use std::collections::BTreeMap;
use std::fmt;

pub use serde_json::{Value as Json, json};

#[cfg(all(feature = "line", not(target_arch = "wasm32")))]
pub mod line;
pub mod model;
pub mod nets;
pub mod solid;
pub mod whole;
pub use solid::{Animation, Bone, Material, Mesh, Part, Rig, Skin, Track, Way, Weights, What};

// (without it the work that goes over pixels takes many times as long: docs/plugins.md, "Speed")
#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
compile_error!("build with SIMD: put `rustflags = [\"-C\", \"target-feature=+simd128\"]` under `[build]` in .cargo/config.toml (docs/plugins.md)");

/// Why a node could not do its work: shown to its user. Any error becomes one with `?`; [`bail!`] makes one of words.
pub struct Error(String);

impl Error {
    pub fn new(words: impl Into<String>) -> Error {
        Error(words.into())
    }
    pub fn words(&self) -> &str {
        &self.0
    }
}
impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl<E: std::error::Error> From<E> for Error {
    fn from(e: E) -> Error {
        Error(e.to_string())
    }
}

pub type Result<T = ()> = std::result::Result<T, Error>;

/// Stops the node with words for its user: `bail!("{name} is empty")`.
#[macro_export]
macro_rules! bail {
    ($($words:tt)*) => { return Err($crate::Error::new(format!($($words)*))) };
}

/// A picture: rows from the top, four bytes a pixel (red, green, blue, opacity).
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// A mask: rows from the top, a byte a pixel (255: masked).
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// A sound: samples from -1 to 1, one of each channel in turn.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
}

/// A file of another kind (a video, a 3D model, …), by its ending without the dot. It comes into a node; a node gives none, because a file can hold
/// anything: a film leaves as its pictures and its sound, a model as its mesh, its textures and its rig.
#[derive(Clone, Debug, PartialEq)]
pub struct File {
    pub ending: String,
    pub bytes: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Image {
        Image { width, height, pixels: vec![0; width * height * 4] }
    }
    /// All one colour, as a picture has it: the texture of a material that is no more than that.
    pub fn plain(colour: [u8; 4]) -> Image {
        Image { width: 64, height: 64, pixels: colour.repeat(64 * 64) }
    }
    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        self.pixels.chunks_exact((self.width * 4).max(1))
    }
    pub fn rows_mut(&mut self) -> impl Iterator<Item = &mut [u8]> {
        self.pixels.chunks_exact_mut((self.width * 4).max(1))
    }
}
impl Mask {
    pub fn new(width: usize, height: usize) -> Mask {
        Mask { width, height, pixels: vec![0; width * height] }
    }
}

/// A file a plugin opened ([`Call::open`]), to be read and nothing else: the weights of a model, say. It
/// is read from the disk piece by piece, so it can be larger than all the memory there is. Several can read one at once.
pub struct Reader {
    file: Picked,
    size: u64,
    at: u64,
}

enum Picked {
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Given(u32),
    /// for tests
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Here(std::sync::Arc<Vec<u8>>),
}

impl Reader {
    /// How long the file is.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Fills `to` from this place on; an error where the file ends before that.
    pub fn read_at(&self, mut to: &mut [u8], mut at: u64) -> std::io::Result<()> {
        while !to.is_empty() {
            let n = self.some(to, at)?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            (to, at) = (&mut to[n..], at + n as u64);
        }
        Ok(())
    }

    fn some(&self, to: &mut [u8], at: u64) -> std::io::Result<usize> {
        match &self.file {
            #[cfg(target_arch = "wasm32")]
            Picked::Given(n) => wasm::read(*n, to, at),
            #[cfg(not(target_arch = "wasm32"))]
            Picked::Given(_) => Ok(0),
            Picked::Here(b) => {
                let from = b.get(at as usize..).unwrap_or(&[]);
                let n = from.len().min(to.len());
                to[..n].copy_from_slice(&from[..n]);
                Ok(n)
            }
        }
    }
}
impl std::io::Read for Reader {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        let n = self.some(to, self.at)?;
        self.at += n as u64;
        Ok(n)
    }
}
impl std::io::Seek for Reader {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        let at = match to {
            std::io::SeekFrom::Start(n) => Some(n),
            std::io::SeekFrom::End(n) => self.size.checked_add_signed(n),
            std::io::SeekFrom::Current(n) => self.at.checked_add_signed(n),
        };
        self.at = at.ok_or(std::io::ErrorKind::InvalidInput)?;
        Ok(self.at)
    }
}

/// A file of a folder ([`Call::list`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Listed {
    pub name: String,
    pub size: u64,
    /// When it was changed, in seconds since 1970.
    pub modified: f64,
}

/// What the network answered.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub status: u16,
    pub body: Vec<u8>,
}

impl Answer {
    /// The same if it is one that was asked for (200 to 299), else an error.
    pub fn ok(self) -> Result<Answer> {
        if (200..300).contains(&self.status) { Ok(self) } else { Err(Error::new(format!("HTTP {}", self.status))) }
    }
    pub fn json(&self) -> Result<Json> {
        Ok(serde_json::from_slice(&self.body)?)
    }
}

/// What a request takes along.
pub enum Body<'a> {
    Json(Json),
    Form(&'a [(&'a str, &'a str)]),
    Text(&'a str),
}

/// A text as it goes into an address.
pub fn encoded(text: &str) -> String {
    text.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { char::from(b).to_string() } else { format!("%{b:02X}") }).collect()
}

/// The graphics card: shaders in WGSL (<https://www.w3.org/TR/WGSL/>) over buffers of this call.
/// The same code runs on whatever card the machine has. Buffers are zeros at first and go with the call; what a shader reads or writes outside
/// one goes nowhere.
pub struct Gpu(());

/// Compute shaders, one module of them.
#[derive(Clone, Copy)]
pub struct Shader(#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))] u32);

/// Memory on the card.
pub struct Buffer {
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    number: u32,
    size: u64,
}

impl Buffer {
    /// Its size in bytes, a multiple of four.
    pub fn size(&self) -> u64 {
        self.size
    }
}

/// Numbers as they lie in a buffer.
pub trait Plain: Copy {}
impl Plain for u8 {}
impl Plain for u16 {}
impl Plain for u32 {}
impl Plain for i32 {}
impl Plain for f32 {}

#[cfg(target_arch = "wasm32")]
impl Gpu {
    /// What the card is: its `name`, whether shaders have `f16` and `subgroups`, the `largest_buffer`, how many `buffers` a shader takes, …
    pub fn about(&self) -> Json {
        serde_json::from_str(&wasm::text(|to, len| unsafe { wasm::host::gpu_about(to, len) })).unwrap_or_default()
    }

    pub fn shader(&self, wgsl: &str) -> Result<Shader> {
        wasm::did(unsafe { wasm::host::gpu_shader(wgsl.as_ptr(), wgsl.len()) }).map(Shader)
    }

    /// Memory for `size` bytes.
    pub fn buffer(&self, size: usize) -> Result<Buffer> {
        let size = (size as u64).max(4).next_multiple_of(4);
        Ok(Buffer { number: wasm::did(unsafe { wasm::host::gpu_buffer(size) })?, size })
    }

    /// A buffer that holds these numbers.
    pub fn holding<T: Plain>(&self, data: &[T]) -> Result<Buffer> {
        let b = self.buffer(size_of_val(data))?;
        self.write(&b, 0, data)?;
        Ok(b)
    }

    /// Writes numbers into a buffer from byte `at` on (a multiple of four, as their length is).
    pub fn write<T: Plain>(&self, to: &Buffer, at: u64, data: &[T]) -> Result {
        let (from, len) = (data.as_ptr().cast(), size_of_val(data));
        // (the end of an odd number of small ones: filled up)
        let whole = len & !3;
        wasm::did(unsafe { wasm::host::gpu_write(to.number, at, from, whole) })?;
        if whole < len {
            let mut end = [0u8; 4];
            end[..len - whole].copy_from_slice(unsafe { std::slice::from_raw_parts(from.add(whole), len - whole) });
            wasm::did(unsafe { wasm::host::gpu_write(to.number, at + whole as u64, end.as_ptr(), 4) })?;
        }
        Ok(())
    }

    /// Fills `len` bytes of a buffer straight from a picked file: weights larger than a call's memory go to the card this way.
    pub fn load(&self, to: &Buffer, at: u64, file: &Reader, from: u64, len: u64) -> Result {
        let Picked::Given(n) = file.file else { return Err(Error::new("no picked file")) };
        wasm::did(unsafe { wasm::host::gpu_load(to.number, at, n, from, len) }).map(|_| ())
    }

    /// Runs the shader's function `entry` in so many workgroups, over these buffers: `@group(0)`, `@binding(0)` on, in this order, each of them used
    /// by the function. It is under way when this returns; [`Gpu::read`] waits.
    pub fn run(&self, shader: Shader, entry: &str, buffers: &[&Buffer], groups: [u32; 3]) -> Result {
        self.run_at(shader, entry, &buffers.iter().enumerate().map(|(i, b)| (i as u32, *b)).collect::<Vec<_>>(), groups)
    }

    /// The same with the number of each `@binding`, for a function that uses some of the shader's buffers.
    pub fn run_at(&self, shader: Shader, entry: &str, buffers: &[(u32, &Buffer)], groups: [u32; 3]) -> Result {
        let list: Vec<u32> = buffers.iter().flat_map(|(at, b)| [*at, b.number]).collect();
        wasm::did(unsafe { wasm::host::gpu_run(shader.0, entry.as_ptr(), entry.len(), list.as_ptr(), buffers.len(), groups[0], groups[1], groups[2]) }).map(|_| ())
    }

    /// Waits for all that was run, and reads a buffer from byte `at` on.
    pub fn read<T: Plain>(&self, from: &Buffer, at: u64, to: &mut [T]) -> Result {
        let len = size_of_val(to);
        if len % 4 != 0 {
            bail!("read a multiple of 4 bytes");
        }
        wasm::did(unsafe { wasm::host::gpu_read(from.number, at, to.as_mut_ptr().cast(), len) }).map(|_| ())
    }
}

/// (outside a plugin there is no card: [`Call::gpu`] gives none)
#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_variables)]
impl Gpu {
    pub fn about(&self) -> Json { Json::Null }
    pub fn shader(&self, wgsl: &str) -> Result<Shader> { Err(Error::new("no graphics card")) }
    pub fn buffer(&self, size: usize) -> Result<Buffer> { Err(Error::new("no graphics card")) }
    pub fn holding<T: Plain>(&self, data: &[T]) -> Result<Buffer> { Err(Error::new("no graphics card")) }
    pub fn write<T: Plain>(&self, to: &Buffer, at: u64, data: &[T]) -> Result { Err(Error::new("no graphics card")) }
    pub fn load(&self, to: &Buffer, at: u64, file: &Reader, from: u64, len: u64) -> Result { Err(Error::new("no graphics card")) }
    pub fn run(&self, shader: Shader, entry: &str, buffers: &[&Buffer], groups: [u32; 3]) -> Result { Err(Error::new("no graphics card")) }
    pub fn run_at(&self, shader: Shader, entry: &str, buffers: &[(u32, &Buffer)], groups: [u32; 3]) -> Result { Err(Error::new("no graphics card")) }
    pub fn read<T: Plain>(&self, from: &Buffer, at: u64, to: &mut [T]) -> Result { Err(Error::new("no graphics card")) }
}

/// What a wire carries.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Image(Image),
    Mask(Mask),
    Audio(Audio),
    File(File),
    Mesh(Mesh),
    Rig(Rig),
    Text(String),
    Number(f64),
    Bool(bool),
}
macro_rules! into_value {
    ($($from:ty => $kind:ident),*) => { $(impl From<$from> for Value { fn from(v: $from) -> Value { Value::$kind(v) } })* };
}
into_value!(Image => Image, Mask => Mask, Audio => Audio, File => File, Mesh => Mesh, Rig => Rig, String => Text, f64 => Number, bool => Bool);
impl From<&str> for Value {
    fn from(v: &str) -> Value {
        Value::Text(v.to_owned())
    }
}

/// One call of a node: what came in, and what it gives.
#[derive(Default)]
pub struct Call {
    options: serde_json::Map<String, Json>,
    inputs: BTreeMap<String, Vec<Value>>,
    given: BTreeMap<String, Vec<Value>>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    picked: BTreeMap<String, std::sync::Arc<Vec<u8>>>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    answers: BTreeMap<String, Vec<u8>>,
    first_row: usize,
    full_height: Option<usize>,
}

macro_rules! takes {
    ($($(#[$doc:meta])* $one:ident $all:ident $kind:ident $ty:ty, $what:literal);*;) => { $(
        $(#[$doc])*
        pub fn $one(&mut self, input: &str) -> Result<$ty> {
            self.$all(input).into_iter().next().ok_or_else(|| Error::new(format!("{input}: no {}", $what)))
        }
        /// All of them, for an input the definition names in `whole`; empty where nothing came in. They are taken out: a second call has none.
        pub fn $all(&mut self, input: &str) -> Vec<$ty> {
            self.inputs.remove(input).unwrap_or_default().into_iter().filter_map(|v| if let Value::$kind(v) = v { Some(v) } else { None }).collect()
        }
    )* };
}

impl Call {
    takes! {
        /// What came into this input. It is taken out, not copied.
        image images Image Image, "picture";
        /// What came into this input. It is taken out, not copied.
        mask masks Mask Mask, "mask";
        /// What came into this input. It is taken out, not copied.
        audio audios Audio Audio, "sound";
        /// What came into this input. It is taken out, not copied.
        file files File File, "file";
        /// What came into this input, whose name the function's `data` in `plugin.json` has (else it is a file, as it came). It is taken out, not copied.
        mesh meshes Mesh Mesh, "mesh";
        /// What came into this input. It is taken out, not copied.
        rig rigs Rig Rig, "rig";
    }

    /// Whether something came into an input.
    pub fn has(&self, input: &str) -> bool {
        self.inputs.get(input).is_some_and(|l| !l.is_empty())
    }

    fn plain(&self, key: &str) -> Option<Json> {
        match self.inputs.get(key).and_then(|l| l.first()) {
            Some(Value::Text(t)) => Some(json!(t)),
            Some(Value::Number(n)) => Some(json!(n)),
            Some(Value::Bool(b)) => Some(json!(b)),
            _ => self.options.get(key).filter(|v| !v.is_null()).cloned(),
        }
    }

    /// A number: an option's, or what came into an input.
    pub fn number(&self, key: &str) -> Result<f64> {
        self.plain(key).and_then(|v| v.as_f64()).ok_or_else(|| Error::new(format!("{key}: no number")))
    }

    /// A text (a choice is one too): an option's, or what came into an input.
    pub fn text(&self, key: &str) -> Result<String> {
        match self.plain(key) {
            Some(Json::String(s)) => Ok(s),
            Some(v) => Ok(v.to_string()),
            None => Err(Error::new(format!("{key}: no text"))),
        }
    }

    /// A switch: an option's, or what came into an input. Off where there is none.
    pub fn on(&self, key: &str) -> bool {
        self.plain(key).and_then(|v| v.as_bool()).unwrap_or(false)
    }

    /// An option of kind `loras`: the files that are on, as [`Maker::file`](model::Maker::file) takes them, and what a model's name has to say of them (nothing where there are none). A LoRA may
    /// be named by its folder.
    pub fn loras(&self, key: &str) -> Result<(Vec<(String, f32)>, String)> {
        const LIST: &str = "models/loras";
        const IN: [&str; 4] = ["adapter_model.safetensors", "lora_weights.safetensors", "lora_weights.ckpt", "adapter.safetensors"];
        // (`[file, strength]`; an object, with what else its row has; a name)
        let of = |l: &Json| {
            let (file, strength) = match l {
                Json::Object(o) => (o.get("file").or(o.get("name")), o.get("strength")),
                Json::Array(l) => (l.first(), l.get(1)),
                name => (Some(name), None),
            };
            (file.and_then(Json::as_str).unwrap_or("").to_owned(), strength.and_then(Json::as_f64).unwrap_or(1.0) as f32)
        };
        let asked: Vec<(String, f32)> = self.plain(key).iter().flat_map(|v| v.as_array().into_iter().flatten()).map(of).filter(|l| !l.0.is_empty() && l.1 != 0.0).collect();
        if asked.is_empty() {
            return Ok(Default::default());
        }
        let all = self.list(LIST).unwrap_or_default();
        let (mut files, mut worn) = (Vec::new(), String::new());
        for (name, strength) in asked {
            let there = all.iter().find(|f| f.name == name).or_else(|| IN.iter().find_map(|n| all.iter().find(|f| f.name == format!("{}/{n}", name.trim_end_matches('/')))));
            let Some(f) = there else { bail!("LoRA {name} is not in the model folders") };
            files.push((format!("{LIST}/{}", f.name), strength));
            worn += &format!("|{}|{}|{}*{strength}", f.name, f.size, f.modified);
        }
        Ok((files, worn))
    }

    /// All the texts that came into an input.
    pub fn texts(&self, input: &str) -> Vec<String> {
        self.inputs.get(input).into_iter().flatten().filter_map(|v| if let Value::Text(t) = v { Some(t.clone()) } else { None }).collect()
    }

    /// All the numbers that came into an input.
    pub fn numbers(&self, input: &str) -> Vec<f64> {
        self.inputs.get(input).into_iter().flatten().filter_map(|v| if let Value::Number(n) = v { Some(*n) } else { None }).collect()
    }

    /// Opens a file to be read. There are these places and no others, each on the machine the node runs on:
    ///
    /// - `own/<name>`: the plugin's own folder, `plugins/<its name>/` in Korat's home
    /// - `models/<list>/<name>`: the model folders (`models/loras/x.safetensors`), for a function on the backend
    /// - `inputs/<name>`, `outputs/<name>`: the app's assets, for a function with the app that says it reads them (`"reads": ["inputs", "outputs"]`)
    /// - `picked/<option>`: the file its user picked in an option of kind `file`, with the system's own file dialog, for a function with the app
    pub fn open(&self, path: &str) -> Result<Reader> {
        let none = || Error::new(format!("{path}: no such file, or not one a plugin can read"));
        #[cfg(target_arch = "wasm32")]
        {
            let n = u32::try_from(unsafe { wasm::host::open(path.as_ptr(), path.len()) }).map_err(|_| none())?;
            Ok(Reader { file: Picked::Given(n), size: wasm::size(n)?, at: 0 })
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.picked.get(path).map(|b| Reader { file: Picked::Here(b.clone()), size: b.len() as u64, at: 0 }).ok_or_else(none)
    }

    /// The files of a folder and of those in it, the newest first: `own`, `inputs`, `outputs` or `models/<list>`. One is opened as
    /// `call.open(&format!("outputs/{}", file.name))`.
    pub fn list(&self, folder: &str) -> Result<Vec<Listed>> {
        let none = || Error::new(format!("{folder}: no folder this function can list"));
        #[cfg(target_arch = "wasm32")]
        {
            let n = usize::try_from(unsafe { wasm::host::list(folder.as_ptr(), folder.len()) }).map_err(|_| none())?;
            let mut b = vec![0u8; n];
            unsafe { wasm::host::take(b.as_mut_ptr(), b.len()) };
            let all: Vec<(String, u64, f64)> = serde_json::from_slice(&b)?;
            Ok(all.into_iter().map(|(name, size, modified)| Listed { name, size, modified }).collect())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let all: Vec<Listed> = self.picked.iter().filter_map(|(k, b)| Some(Listed { name: k.strip_prefix(folder)?.strip_prefix('/')?.to_owned(), size: b.len() as u64, modified: 0.0 })).collect();
            if all.is_empty() { Err(none()) } else { Ok(all) }
        }
    }

    /// Asks the network, in a function whose `run` names addresses (`"net"`): `url` lies beneath one of them. Such a function has its node's options and
    /// nothing else: no inputs, no files, no card.
    pub fn get(&self, url: &str) -> Result<Answer> {
        self.ask(url, None)
    }

    /// Sends a body there. (Korat's own list of sites takes none.)
    pub fn post(&self, url: &str, body: Body) -> Result<Answer> {
        self.ask(url, Some(body))
    }

    #[cfg(target_arch = "wasm32")]
    fn ask(&self, url: &str, body: Option<Body>) -> Result<Answer> {
        let (kind, body) = match body {
            None => (0, Vec::new()),
            Some(Body::Json(v)) => (1, v.to_string().into_bytes()),
            Some(Body::Form(l)) => (2, l.iter().map(|(k, v)| format!("{}={}", encoded(k), encoded(v))).collect::<Vec<_>>().join("&").into_bytes()),
            Some(Body::Text(t)) => (3, t.as_bytes().to_vec()),
        };
        let r = unsafe { wasm::host::net_ask(url.as_ptr(), url.len(), kind, body.as_ptr(), body.len()) };
        if r < 0 {
            return Err(Error::new(wasm::text(|to, len| unsafe { wasm::host::error(to, len) })));
        }
        let mut body = vec![0u8; (r & 0xff_ffff_ffff) as usize];
        unsafe { wasm::host::take(body.as_mut_ptr(), body.len()) };
        Ok(Answer { status: (r >> 40) as u16, body })
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn ask(&self, url: &str, _: Option<Body>) -> Result<Answer> {
        self.answers.get(url).map(|b| Answer { status: 200, body: b.clone() }).ok_or_else(|| Error::new(format!("{url}: no answer was given to the test")))
    }

    /// The graphics card; an error on a machine that has none. Calls take turns on it.
    pub fn gpu(&self) -> Result<Gpu> {
        #[cfg(target_arch = "wasm32")]
        return wasm::did(unsafe { wasm::host::gpu_open() } - 1).map(|_| Gpu(()));
        #[cfg(not(target_arch = "wasm32"))]
        Err(Error::new("no graphics card"))
    }

    /// The engine: models on the kernel library ([`model`]). Of a function on the backend; elsewhere it answers every question with an error.
    pub fn engine(&self) -> model::Engine<'static> {
        model::Engine::new(Box::new(Beside))
    }

    /// Of a node worked on in bands: which row of the whole picture the first row at hand is, else 0. What a pixel becomes must go by its place
    /// in the whole picture, never by its place in the band: how many bands there are is the machine's to say.
    pub fn first_row(&self) -> usize {
        self.first_row
    }

    /// Of a node worked on in bands: how high the whole picture is.
    pub fn full_height(&self) -> Option<usize> {
        self.full_height
    }

    /// Hands a value to an output. More than one: a list, in this order.
    pub fn give(&mut self, output: &str, value: impl Into<Value>) {
        self.given.entry(output.to_owned()).or_default().push(value.into());
    }

    // ---- for tests, which run without a sandbox

    /// A call with these options.
    pub fn with(options: Json) -> Call {
        Call { options: if let Json::Object(o) = options { o } else { Default::default() }, ..Call::default() }
    }
    /// ... and this at an input.
    pub fn and(mut self, input: &str, value: impl Into<Value>) -> Call {
        self.inputs.entry(input.to_owned()).or_default().push(value.into());
        self
    }
    /// ... and a file at a place [`Call::open`] knows.
    pub fn holding(mut self, path: &str, bytes: Vec<u8>) -> Call {
        self.picked.insert(path.to_owned(), bytes.into());
        self
    }
    /// ... and what an address answers.
    pub fn answering(mut self, url: &str, body: impl Into<Vec<u8>>) -> Call {
        self.answers.insert(url.to_owned(), body.into());
        self
    }
    /// ... as a band of a larger picture.
    pub fn band(mut self, first_row: usize, full_height: usize) -> Call {
        (self.first_row, self.full_height) = (first_row, Some(full_height));
        self
    }
    /// What a function gave.
    pub fn given(&self, output: &str) -> &[Value] {
        self.given.get(output).map_or(&[], Vec::as_slice)
    }
}

/// The engine beside a plugin at work.
struct Beside;
impl model::Carrier for Beside {
    #[cfg(target_arch = "wasm32")]
    fn send(&self, what: &Json, with: &[u8]) -> Result<u64> {
        let what = what.to_string();
        u64::try_from(unsafe { wasm::host::engine_send(what.as_ptr(), what.len(), with.as_ptr(), with.len()) }).map_err(|_| wasm::wrong())
    }
    #[cfg(target_arch = "wasm32")]
    fn wait(&self, sent: u64) -> Result<(Json, Vec<u8>)> {
        let n = unsafe { wasm::host::engine_wait(sent) };
        if n < 0 {
            return Err(wasm::wrong());
        }
        let mut answer = vec![0u8; n as usize];
        unsafe { wasm::host::take(answer.as_mut_ptr(), answer.len()) };
        let mut numbers = vec![0u8; unsafe { wasm::host::engine_take(std::ptr::null_mut(), 0) }.max(0) as usize];
        if !numbers.is_empty() {
            unsafe { wasm::host::engine_take(numbers.as_mut_ptr(), numbers.len()) };
        }
        Ok((serde_json::from_slice(&answer)?, numbers))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn send(&self, _: &Json, _: &[u8]) -> Result<u64> {
        Err(Error::new("no engine"))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn wait(&self, _: u64) -> Result<(Json, Vec<u8>)> {
        Err(Error::new("no engine"))
    }
}

/// Makes a plugin: its `plugin.json` (a path from this file) and the function of each node.
#[macro_export]
macro_rules! plugin {
    ($says:literal, { $($node:literal => $does:path),* $(,)? }) => {
        $crate::plugin!($says, { $($node => $does),* }, warm: $crate::nothing_warm);
    };
    ($says:literal, { $($node:literal => $does:path),* $(,)? }, warm: $warm:path) => {
        #[cfg(target_arch = "wasm32")]
        const _: () = {
            const SAYS: &[u8] = include_bytes!($says);
            #[used]
            #[unsafe(link_section = "korat.plugin")]
            static SECTION: [u8; SAYS.len()] = *include_bytes!($says);

            #[unsafe(no_mangle)]
            extern "C" fn korat_call(at: u32, len: u32) -> u64 {
                unsafe { $crate::wasm::call(at, len, |node, call| match node {
                    $($node => Some($does(call)),)*
                    _ => None,
                }) }
            }

            #[unsafe(no_mangle)]
            extern "C" fn korat_warm(at: u32, len: u32) -> u32 {
                unsafe { $crate::wasm::warm(at, len, $warm) }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        const _: &[(&str, fn(&mut $crate::Call) -> $crate::Result)] = &[$(($node, $does)),*];
        #[cfg(not(target_arch = "wasm32"))]
        const _: fn(&$crate::Call, &str) -> $crate::Result = $warm;
    };
}

#[doc(hidden)]
pub fn nothing_warm(_: &Call, what: &str) -> Result {
    Err(Error::new(format!("{what}: this plugin has nothing to make ready")))
}

/// The names of what this instance has ready.
static READY: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

impl Call {
    /// Has something ready that every call needs and no input changes: a dictionary, a tokenizer. A call has memory of its own and would make it anew each time. `warm` is the function
    /// [`plugin!`] was given: it makes what the name says and leaves it in a static ([`Ready`], or a `LazyLock` it touches). The first call that asks makes it itself; Korat then has an
    /// instance make it that knows nothing of any call - no inputs, no options, only the folders - and the calls that follow begin with the memory of that one. So a name says all there is
    /// to say: of a file, how large and how old it is with it.
    pub fn warm(&self, warm: fn(&Call, &str) -> Result, what: &str) -> Result {
        if READY.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|r| r == what) {
            return Ok(());
        }
        #[cfg(target_arch = "wasm32")]
        unsafe { wasm::host::warm(what.as_ptr(), what.len()) };
        warm(self, what)?;
        READY.lock().unwrap_or_else(|p| p.into_inner()).push(what.to_owned());
        Ok(())
    }

    /// Whether somebody listens to this node's sound while it is made. If nobody does, making parts of it early is work for nothing.
    pub fn is_heard(&self) -> bool {
        self.hears("", 0, 0, 1, &[])
    }

    /// The next values of a sound that the output `name` will give, for whoever listens while it is made: `from` is which value of a channel they begin with. They come without gaps, from the
    /// beginning, and the output has the same ones in the end.
    pub fn so_far(&self, name: &str, from: usize, part: &Audio) {
        self.hears(name, from as u64, part.rate, part.channels as u32, &part.samples);
    }

    #[cfg(target_arch = "wasm32")]
    fn hears(&self, name: &str, from: u64, rate: u32, channels: u32, x: &[f32]) -> bool {
        unsafe { wasm::host::so_far(name.as_ptr(), name.len(), from, rate, channels, x.as_ptr(), x.len()) == 1 }
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn hears(&self, _: &str, _: u64, _: u32, _: u32, _: &[f32]) -> bool {
        false
    }
}

/// Things made ready, by their names; they stay as long as the memory they lie in.
pub struct Ready<T: 'static>(std::sync::Mutex<Vec<(String, &'static T)>>);
impl<T> Default for Ready<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> Ready<T> {
    pub const fn new() -> Self {
        Ready(std::sync::Mutex::new(Vec::new()))
    }
    pub fn put(&self, what: &str, it: T) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).push((what.to_owned(), Box::leak(Box::new(it))));
    }
    pub fn get(&self, what: &str) -> Result<&'static T> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|x| x.0 == what).map(|x| x.1).ok_or_else(|| Error::new(format!("{what} is not ready")))
    }
}

/// The sandbox's side of a call. Memory is handed over, not copied: what comes in is written by the host into buffers made here and becomes the
/// values' own; what is given is read where it lies.
#[cfg(target_arch = "wasm32")]
#[doc(hidden)]
pub mod wasm {
    use super::*;

    pub mod host {
        #[link(wasm_import_module = "korat")]
        unsafe extern "C" {
            pub fn open(path: *const u8, len: usize) -> i32;
            pub fn size(file: u32) -> i64;
            pub fn read(file: u32, at: u64, to: *mut u8, len: usize) -> i64;
            pub fn error(to: *mut u8, len: usize) -> i32;
            pub fn net_ask(url: *const u8, url_len: usize, kind: u32, body: *const u8, body_len: usize) -> i64;
            pub fn list(folder: *const u8, len: usize) -> i64;
            pub fn take(to: *mut u8, len: usize) -> i32;
            pub fn warm(what: *const u8, len: usize);
            pub fn so_far(name: *const u8, name_len: usize, from: u64, rate: u32, channels: u32, at: *const f32, values: usize) -> i32;
            pub fn engine_send(at: *const u8, len: usize, with: *const u8, with_len: usize) -> i64;
            pub fn engine_wait(sent: u64) -> i64;
            pub fn engine_take(to: *mut u8, len: usize) -> i64;
            pub fn gpu_open() -> i32;
            pub fn gpu_about(to: *mut u8, len: usize) -> i32;
            pub fn gpu_shader(at: *const u8, len: usize) -> i32;
            pub fn gpu_buffer(len: u64) -> i32;
            pub fn gpu_write(buffer: u32, to: u64, at: *const u8, len: usize) -> i32;
            pub fn gpu_load(buffer: u32, to: u64, file: u32, from: u64, len: u64) -> i32;
            pub fn gpu_run(shader: u32, entry: *const u8, entry_len: usize, buffers: *const u32, count: usize, x: u32, y: u32, z: u32) -> i32;
            pub fn gpu_read(buffer: u32, from: u64, at: *mut u8, len: usize) -> i32;
        }
    }

    /// A text the host has: how long it is first, then all of it.
    pub fn text(get: impl Fn(*mut u8, usize) -> i32) -> String {
        let mut b = vec![0u8; get(std::ptr::null_mut(), 0).max(0) as usize];
        get(b.as_mut_ptr(), b.len());
        String::from_utf8_lossy(&b).into_owned()
    }

    /// Why the last thing asked of the host did not work.
    pub fn wrong() -> Error {
        Error::new(text(|to, len| unsafe { host::error(to, len) }))
    }

    /// What a call to the card gave, or why it did not work.
    pub fn did(n: i32) -> Result<u32> {
        u32::try_from(n).map_err(|_| wrong())
    }

    pub fn size(file: u32) -> std::io::Result<u64> {
        u64::try_from(unsafe { host::size(file) }).map_err(|_| std::io::ErrorKind::NotFound.into())
    }

    pub fn read(file: u32, to: &mut [u8], at: u64) -> std::io::Result<usize> {
        usize::try_from(unsafe { host::read(file, at, to.as_mut_ptr(), to.len()) }).map_err(|_| std::io::Error::other("the file cannot be read"))
    }

    /// The version of this contract.
    #[unsafe(no_mangle)]
    extern "C" fn korat_abi() -> u32 {
        1
    }

    /// Why the plugin gave up, for Korat to ask when a call has ended before its end.
    static WHY: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

    #[unsafe(no_mangle)]
    extern "C" fn korat_why() -> u64 {
        let why = WHY.lock().unwrap_or_else(|p| p.into_inner());
        (why.as_ptr() as usize as u64) << 32 | why.len() as u64
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn korat_alloc(len: u32, align: u32) -> u32 {
        let Ok(layout) = std::alloc::Layout::from_size_align((len as usize).max(1), align as usize) else { return 0 };
        unsafe { std::alloc::alloc(layout) as u32 }
    }

    fn bytes(at: u64, len: usize) -> Vec<u8> {
        if len == 0 { Vec::new() } else { unsafe { Vec::from_raw_parts(at as usize as *mut u8, len, len) } }
    }

    fn value(v: &Json) -> Option<Value> {
        let (at, len) = (v["ptr"].as_u64().unwrap_or(0), v["len"].as_u64().unwrap_or(0) as usize);
        let size = |v: &Json| Some((v[0].as_u64()? as usize, v[1].as_u64()? as usize));
        Some(match v {
            Json::String(s) => Value::Text(s.clone()),
            Json::Number(n) => Value::Number(n.as_f64()?),
            Json::Bool(b) => Value::Bool(*b),
            Json::Object(o) if o.contains_key("image") => size(&v["image"]).map(|(width, height)| Value::Image(Image { width, height, pixels: bytes(at, len) }))?,
            Json::Object(o) if o.contains_key("mask") => size(&v["mask"]).map(|(width, height)| Value::Mask(Mask { width, height, pixels: bytes(at, len) }))?,
            Json::Object(o) if o.contains_key("audio") => {
                let (rate, channels) = size(&v["audio"])?;
                let samples = if len == 0 { Vec::new() } else { unsafe { Vec::from_raw_parts(at as usize as *mut f32, len / 4, len / 4) } };
                Value::Audio(Audio { rate: rate as u32, channels, samples })
            }
            Json::Object(o) if o.contains_key("mesh") => Value::Mesh(solid::cross::mesh_of(&v["mesh"])),
            Json::Object(o) if o.contains_key("rig") => Value::Rig(solid::cross::rig_of(&v["rig"])),
            Json::Object(o) => Value::File(File { ending: o.get("file")?.as_str()?.to_owned(), bytes: bytes(at, len) }),
            _ => return None,
        })
    }

    fn said(v: &Value) -> Json {
        let at = |b: &[u8]| (b.as_ptr() as usize, b.len());
        match v {
            // (a long one lies where it is: written as JSON it would be copied four times)
            Value::Text(t) if t.len() > 1 << 20 => { let (p, n) = at(t.as_bytes()); json!({"text": true, "ptr": p, "len": n}) }
            Value::Text(t) => json!(t),
            Value::Number(n) => json!(n),
            Value::Bool(b) => json!(b),
            Value::Image(i) => { let (p, n) = at(&i.pixels); json!({"image": [i.width, i.height], "ptr": p, "len": n}) }
            Value::Mask(i) => { let (p, n) = at(&i.pixels); json!({"mask": [i.width, i.height], "ptr": p, "len": n}) }
            Value::Audio(a) => json!({"audio": [a.rate, a.channels], "ptr": a.samples.as_ptr() as usize, "len": a.samples.len() * 4}),
            Value::File(f) => { let (p, n) = at(&f.bytes); json!({"file": f.ending, "ptr": p, "len": n}) }
            Value::Mesh(m) => solid::cross::mesh(m),
            Value::Rig(r) => solid::cross::rig(r),
        }
    }

    /// # Safety
    /// Makes something ready, in an instance that is there for that: 1, or 0 where it cannot be made. `at` and `len` as [`call`]'s.
    pub unsafe fn warm(at: u32, len: u32, does: fn(&Call, &str) -> Result) -> u32 {
        let what = String::from_utf8_lossy(&bytes(at.into(), len as usize)).into_owned();
        u32::from(Call::default().warm(does, &what).is_ok())
    }

    /// `at` and `len` are a buffer of [`korat_alloc`]'s, written by the host; so is every buffer its words name.
    pub unsafe fn call(at: u32, len: u32, does: impl FnOnce(&str, &mut Call) -> Option<Result>) -> u64 {
        std::panic::set_hook(Box::new(|p| {
            *WHY.lock().unwrap_or_else(|p| p.into_inner()) = p.to_string();
        }));
        let head: Json = serde_json::from_slice(&bytes(at.into(), len as usize)).unwrap_or_default();
        let mut call = Call { options: head["options"].as_object().cloned().unwrap_or_default(), ..Call::default() };
        for (k, l) in head["in"].as_object().into_iter().flatten() {
            call.inputs.insert(k.clone(), l.as_array().into_iter().flatten().filter_map(value).collect());
        }
        if let (Some(y), Some(h)) = (head["band"][0].as_u64(), head["band"][1].as_u64()) {
            (call.first_row, call.full_height) = (y as usize, Some(h as usize));
        }
        let node = head["node"].as_str().unwrap_or("");
        let answer = match does(node, &mut call) {
            Some(Ok(())) => json!({"out": call.given.iter().map(|(k, l)| (k.clone(), l.iter().map(said).collect())).collect::<serde_json::Map<String, Json>>()}),
            Some(Err(e)) => json!({"error": e.words()}),
            None => json!({"error": format!("the plugin has no function for {node}")}),
        };
        // (all of it stays where it is until the host has read it: the instance goes after its call)
        std::mem::forget(call);
        let text = answer.to_string().into_bytes().leak();
        (text.as_ptr() as usize as u64) << 32 | text.len() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loras_that_are_on_by_their_files() {
        let call = |l: Json| Call::with(json!({"loras": l})).holding("models/loras/a/x.safetensors", vec![1; 3]).holding("models/loras/peft/adapter_model.safetensors", vec![1; 5]);
        let of = |l: Json| call(l).loras("loras").map(|l| l.0);
        assert_eq!(of(json!([["a/x.safetensors", 0.5], ["peft", 1.0], ["a/x.safetensors", 0.0], ["", 1.0]])).unwrap(), [("models/loras/a/x.safetensors".to_owned(), 0.5), ("models/loras/peft/adapter_model.safetensors".to_owned(), 1.0)]);
        assert_eq!(of(json!([{"file": "a/x.safetensors", "strength": -2.0, "more": 1}, {"name": "peft/"}, "peft"])).unwrap().iter().map(|l| l.1).collect::<Vec<_>>(), [-2.0, 1.0, 1.0]);
        assert!(of(json!([["b.safetensors", 1.0]])).unwrap_err().words().contains("LoRA b.safetensors is not"));
        // (a model with one is another model; none at all is the model as it is)
        let worn = |l: Json| call(l).loras("loras").unwrap().1;
        assert_eq!((worn(json!([])), worn(Json::Null), worn(json!([["peft", 0]]))), Default::default());
        assert!(worn(json!([["peft", 1.0]])) != worn(json!([["peft", 0.5]])) && worn(json!([["peft", 1.0]])).contains("|5|"));
    }
}
