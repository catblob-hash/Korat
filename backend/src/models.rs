//! Model files, found as ComfyUI finds them (folder_paths.py): each model directory an instance is given (none:
//! $KORAT_HOME/models) is a ComfyUI `models` folder with a folder per kind (diffusion_models with its legacy unet,
//! text_encoders with clip, vae, loras, upscale_models, audio_encoders, llm), and `extra_model_paths.yaml` in the home
//! adds folders in ComfyUI's format. A loader lists every model file of its kind's folders (sub-folders included), by
//! the path relative to that folder, as ComfyUI's get_filename_list does; what a file is (role, model family, block
//! count, weight format, LoRA kind) is read from its header when it is loaded (ComfyUI's model detection), so a file
//! this engine does not run is listed and fails when used. GGUF files (llama.cpp LLMs with their per-tensor mixed
//! low-bit types, their mmproj vision projectors, ComfyUI-GGUF diffusion models, VAEs, text encoders and LoRAs under
//! their state-dict names) are read from the header only and run like their safetensors forms.
//!
//! Language model folders (a Hugging Face folder or a korat-llm store whose config.json names a model_type korat-llm
//! runs) in the llm and text_encoders folders are listed as models of their own (kind "llm"): text generation runs
//! them on korat-llm. Their files stay listed as before (a Qwen3.5-9B folder's index is MOSS-Image's text encoder).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The model directories: ComfyUI `models` folders, and ComfyUI extra_model_paths.yaml files.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelDirs {
    pub roots: Vec<PathBuf>,
    #[serde(default)]
    pub yaml: Vec<PathBuf>,
}

impl Default for ModelDirs {
    /// The backend's: $KORAT_HOME/models and $KORAT_HOME/extra_model_paths.yaml.
    fn default() -> Self {
        Self::under(&crate::home::home())
    }
}

/// The model kinds (ComfyUI's folder names) this backend's nodes load from. llm: the folder of LLM custom nodes
/// (prompt enhancers).
pub const FOLDERS: &[&str] = &["diffusion_models", "text_encoders", "vae", "loras", "upscale_models", "audio_encoders", "llm"];

/// The kinds the studio's model pickers ask for (llm: the language model folders korat-llm runs).
pub const KINDS: &[&str] = &["diffusion_models", "text_encoders", "vae", "loras", "audio_encoders", "llm"];

/// The folders of a kind inside a models folder, as ComfyUI names them (its legacy names first where it has them).
fn subfolders(kind: &str) -> &'static [&'static str] {
    match kind {
        "diffusion_models" => &["unet", "diffusion_models"],
        "text_encoders" => &["text_encoders", "clip"],
        "vae" => &["vae"],
        "loras" => &["loras"],
        "upscale_models" => &["upscale_models"],
        "audio_encoders" => &["audio_encoders"],
        "llm" => &["llm", "LLM"],
        _ => &[],
    }
}

/// A kind by any of its names (ComfyUI's map_legacy: unet, clip; LLM).
pub fn folder_of(name: &str) -> Option<&'static str> {
    match name {
        "unet" => Some("diffusion_models"),
        "clip" => Some("text_encoders"),
        "LLM" => Some("llm"),
        n => FOLDERS.iter().copied().find(|f| *f == n),
    }
}

/// The picker kind of a role ("" for files this engine does not run).
pub fn kind_of(role: &str) -> &'static str {
    match role {
        "dit" | "refiner" => "diffusion_models",
        "te" => "text_encoders",
        "vae" | "audio_vae" => "vae",
        "audio_encoder" => "audio_encoders",
        "lora" => "loras",
        _ => "",
    }
}

/// The files a folder listing takes: ComfyUI's supported_pt_extensions, GGUF, and a sharded checkpoint's index.
fn is_model_file(p: &Path) -> bool {
    is_index(p) || matches!(p.extension().and_then(|x| x.to_str()), Some("safetensors" | "sft" | "gguf" | "pth" | "pt" | "pt2" | "ckpt" | "bin" | "pkl"))
}

/// The folders of a ComfyUI extra_model_paths.yaml: (kind, path, is_default), as ComfyUI's load_extra_path_config
/// reads it (sections of `base_path`, `is_default` and kind: one path or a `|` block of paths relative to base_path;
/// base_path relative to the yaml's folder). Only that simple subset of YAML; kinds this backend has no use for are
/// left out.
pub fn parse_extra_paths(text: &str, yaml_dir: &Path) -> Vec<(&'static str, PathBuf, bool)> {
    struct Sec {
        base: Option<String>,
        default: bool,
        items: Vec<(String, String)>,
    }
    let mut secs: Vec<Sec> = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let indent = |l: &str| l.len() - l.trim_start().len();
    let unquote = |v: &str| v.trim().trim_matches('"').trim_matches('\'').to_string();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let t = line.trim();
        i += 1;
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if indent(line) == 0 {
            secs.push(Sec { base: None, default: false, items: vec![] });
            continue;
        }
        let Some(sec) = secs.last_mut() else { continue };
        let Some((k, v)) = t.split_once(':') else { continue };
        let (k, v) = (k.trim().to_string(), v.trim());
        let v = v.split(" #").next().unwrap_or("").trim();
        let mut vals = Vec::new();
        if v.starts_with('|') || v.starts_with('>') || v.is_empty() {
            let own = indent(line);
            while i < lines.len() && (lines[i].trim().is_empty() || indent(lines[i]) > own) {
                let b = lines[i].trim();
                if !b.is_empty() && !b.starts_with('#') {
                    vals.push(unquote(b.trim_start_matches("- ")));
                }
                i += 1;
            }
        } else {
            vals.push(unquote(v));
        }
        match k.as_str() {
            "base_path" => sec.base = vals.into_iter().next(),
            "is_default" => sec.default = vals.first().is_some_and(|v| v.eq_ignore_ascii_case("true")),
            _ => {
                for v in vals {
                    sec.items.push((k.clone(), v));
                }
            }
        }
    }
    let mut out = Vec::new();
    for s in secs {
        let base = s.base.map(|b| expand(&b, yaml_dir)).unwrap_or_else(|| yaml_dir.to_path_buf());
        for (k, v) in s.items {
            if let Some(f) = folder_of(&k) {
                out.push((f, expand(&v, &base), s.default));
            }
        }
    }
    out
}

impl ModelDirs {
    /// `<home>/models` and `<home>/extra_model_paths.yaml` (read when it is there).
    pub fn under(home: &Path) -> Self {
        Self { roots: vec![home.join("models")], yaml: vec![home.join("extra_model_paths.yaml")] }
    }

    /// The models folders an instance names: `~` and $VARS expanded, relative ones under `base` (the backend's home);
    /// none named: `<base>/models`. The home's extra_model_paths.yaml either way.
    pub fn named(paths: &[String], base: &Path) -> Self {
        let roots: Vec<PathBuf> = paths.iter().map(|p| p.trim()).filter(|p| !p.is_empty()).map(|p| expand(p, base)).collect();
        let mut d = Self::under(base);
        if !roots.is_empty() {
            d.roots = roots;
        }
        d
    }

    /// The folders of a kind, in ComfyUI's order: the yaml files' `is_default` ones, each models folder's, the yaml
    /// files' others; each folder once.
    pub fn folders(&self, kind: &str) -> Vec<PathBuf> {
        let Some(kind) = folder_of(kind) else { return vec![] };
        let (mut first, mut out, mut last) = (Vec::new(), Vec::new(), Vec::new());
        for r in &self.roots {
            for s in subfolders(kind) {
                out.push(r.join(s));
            }
        }
        for y in &self.yaml {
            let Ok(text) = std::fs::read_to_string(y) else { continue };
            for (f, p, default) in parse_extra_paths(&text, y.parent().unwrap_or(Path::new("/"))) {
                if f == kind {
                    if default { first.push(p) } else { last.push(p) }
                }
            }
        }
        first.extend(out);
        first.extend(last);
        let mut seen = std::collections::HashSet::new();
        first.retain(|p| seen.insert(p.clone()));
        first
    }

    /// The model files of a kind's folders: (index of the folder in [`folders`], the folder, the name relative to it),
    /// each name once (the first folder's), in folder order; the shards of a sharded checkpoint left out (its index
    /// stands for them). Listed again at most every few seconds.
    pub fn entries(&self, kind: &str) -> Vec<(usize, PathBuf, String)> {
        static CACHE: OnceLock<Mutex<HashMap<(Vec<PathBuf>, String), (Instant, Vec<(usize, PathBuf, String)>)>>> = OnceLock::new();
        let folders = self.folders(kind);
        let key = (folders.clone(), kind.to_owned());
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some((at, v)) = cache.lock().unwrap().get(&key) {
            if at.elapsed() < Duration::from_secs(3) {
                return v.clone();
            }
        }
        let mut out = Vec::new();
        let mut names = std::collections::HashSet::new();
        for (i, f) in folders.iter().enumerate() {
            let mut found = Vec::new();
            walk(f, f, &mut found, &mut std::collections::HashSet::new(), 0);
            found.sort();
            for name in found {
                if names.insert(name.clone()) {
                    out.push((i, f.clone(), name));
                }
            }
        }
        cache.lock().unwrap().insert(key, (Instant::now(), out.clone()));
        out
    }

    /// The first file of a kind that `want` takes, in folder order ([`entries`]): what a part left unnamed defaults to.
    /// (Not the sorted names: a file of a later folder never takes over from the first folder's.)
    pub fn first(&self, kind: &str, want: impl Fn(&Path) -> bool) -> Option<(String, PathBuf)> {
        self.entries(kind).into_iter().map(|(_, d, n)| (d.join(&n), n)).find(|(p, _)| want(p)).map(|(p, n)| (n, p))
    }

    /// The names of a kind's model files, sorted (ComfyUI's get_filename_list).
    #[cfg(test)]
    pub fn list(&self, kind: &str) -> Vec<String> {
        let mut v: Vec<String> = self.entries(kind).into_iter().map(|e| e.2).collect();
        v.sort();
        v
    }

    /// The language model folders korat-llm runs, in the llm folders and then the text_encoders ones (sub-folders
    /// included; such a folder is not looked into): (kind, the folder it is in, the name relative to it), each name
    /// once. Listed again at most every few seconds.
    pub fn llm_folders(&self) -> Vec<(&'static str, PathBuf, String)> {
        static CACHE: OnceLock<Mutex<HashMap<Vec<PathBuf>, (Instant, Vec<(&'static str, PathBuf, String)>)>>> = OnceLock::new();
        let kinds = ["llm", "text_encoders"];
        let key: Vec<PathBuf> = kinds.iter().flat_map(|k| self.folders(k)).collect();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some((at, v)) = cache.lock().unwrap().get(&key) {
            if at.elapsed() < Duration::from_secs(3) {
                return v.clone();
            }
        }
        let mut out = Vec::new();
        let mut names = std::collections::HashSet::new();
        for k in kinds {
            for f in self.folders(k) {
                let mut found = Vec::new();
                walk_llm(&f, &f, &mut found, &mut std::collections::HashSet::new(), 0);
                found.sort();
                for name in found {
                    if names.insert(name.clone()) {
                        out.push((k, f.clone(), name));
                    }
                }
            }
        }
        cache.lock().unwrap().insert(key, (Instant::now(), out.clone()));
        out
    }

    /// A language model folder korat-llm runs, by name (relative to an llm or text_encoders folder, as listed) or
    /// absolute path.
    pub fn resolve_llm(&self, name: &str) -> Option<PathBuf> {
        if name.is_empty() {
            return None;
        }
        let ok = |p: &Path| p.is_dir() && crate::llm::model_type(p).is_some();
        let p = Path::new(name);
        if p.is_absolute() {
            return ok(p).then(|| p.to_path_buf());
        }
        if name.split(['/', '\\']).any(|c| c == "..") {
            return None;
        }
        ["llm", "text_encoders"].iter().flat_map(|k| self.folders(k)).map(|d| d.join(name)).find(|p| ok(p))
    }

    /// Every model file of every kind: (kind, folder, name).
    pub fn files(&self) -> Vec<(&'static str, PathBuf, String)> {
        FOLDERS.iter().flat_map(|k| self.entries(k).into_iter().map(move |(_, d, n)| (*k, d, n))).collect()
    }

    /// A model of a kind by name (relative to one of the kind's folders, as listed) or absolute path; the file must
    /// exist. Kind "": any kind. A diffusion model is also looked for among the upscale models (a Kandinsky ImageSR
    /// kept there), and the other way round; a text encoder among the LLMs and the other way round.
    pub fn resolve(&self, kind: &str, name: &str) -> Option<PathBuf> {
        if name.is_empty() {
            return None;
        }
        let p = Path::new(name);
        if p.is_absolute() {
            return p.is_file().then(|| p.to_path_buf());
        }
        if name.split(['/', '\\']).any(|c| c == "..") {
            return None;
        }
        let kinds: Vec<&str> = match folder_of(kind) {
            Some("diffusion_models") => vec!["diffusion_models", "upscale_models"],
            Some("upscale_models") => vec!["upscale_models", "diffusion_models"],
            Some("text_encoders") => vec!["text_encoders", "llm"],
            Some("llm") => vec!["llm", "text_encoders"],
            Some(k) => vec![k],
            None if kind.is_empty() => FOLDERS.to_vec(),
            None => vec![],
        };
        kinds.iter().flat_map(|k| self.folders(k)).map(|d| d.join(name)).find(|p| p.is_file())
    }
}

fn expand(p: &str, rel: &Path) -> PathBuf {
    let mut s = p.trim().to_string();
    if let Some(rest) = s.strip_prefix('~') {
        s = format!("{}{rest}", crate::home::user_home().display());
    }
    let p = PathBuf::from(expand_vars(&s, cfg!(windows)));
    if p.is_absolute() { p } else { rel.join(p) }
}

/// $VAR and ${VAR}, as os.path.expandvars; with `percent` (Windows, as ntpath.expandvars) also %VAR%. Unknown
/// variables stay as they are.
fn expand_vars(s: &str, percent: bool) -> String {
    let mut out = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if percent && c == '%' {
            let rest: String = it.clone().collect();
            if let Some(end) = rest.find('%') {
                let name = &rest[..end];
                match std::env::var(name) {
                    _ if name.is_empty() => out.push('%'),
                    Ok(v) => out.push_str(&v),
                    Err(_) => out.push_str(&format!("%{name}%")),
                }
                for _ in 0..name.chars().count() + 1 {
                    it.next();
                }
                continue;
            }
        }
        if c != '$' {
            out.push(c);
            continue;
        }
        let braced = it.peek() == Some(&'{');
        if braced {
            it.next();
        }
        let mut name = String::new();
        while let Some(&n) = it.peek() {
            if n.is_ascii_alphanumeric() || n == '_' {
                name.push(n);
                it.next();
            } else {
                break;
            }
        }
        if braced && it.peek() == Some(&'}') {
            it.next();
        }
        match std::env::var(&name) {
            Ok(v) if !name.is_empty() => out.push_str(&v),
            _ => out.push_str(&if braced { format!("${{{name}}}") } else { format!("${name}") }),
        }
    }
    out
}

/// A model file as the pickers see it.
#[derive(Debug, Clone, Serialize)]
pub struct Entry {
    /// relative to its kind's folder: what loaders, setups and `switch dit=` take
    pub name: String,
    /// the kind of the folder it is in (diffusion_models, text_encoders, vae, loras, upscale_models, ...)
    pub folder: &'static str,
    /// the folder it is in
    pub dir: PathBuf,
    pub bytes: u64,
    #[serde(flatten)]
    pub info: Info,
}

/// What a file is, from its header.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Info {
    /// dit | refiner | te | vae | audio_vae | audio_encoder | lora | "" (nothing this engine runs)
    pub role: &'static str,
    /// qwen | moss | h3 | h3v | h3a | krea | ksr | ideogram | "" (a text encoder that is only a prompt-enhancer LLM)
    pub family: &'static str,
    /// DiT: transformer blocks (what a per-block acceleration list must match)
    pub blocks: u32,
    /// weight format: bf16, fp16, fp32, fp8, int8, int4, w4a8 (+ " convrot")
    pub format: String,
    /// LoRA: control (MOSS-Image colour / depth control, the control task adds it); Vidu S3 backbone / refiner: avatar |
    /// editing; else ""
    pub kind: &'static str,
    /// text encoder: has an lm_head (usable as the prompt enhancer)
    pub pe: bool,
    /// role "": what it seems to be (and why the engine does not run it)
    pub what: String,
    /// GGUF LLM: its vision projector (the mmproj GGUF next to it, see [`mmproj_for`]); none = text only
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<PathBuf>,
    /// GGUF files: architecture, file type, tensors per ggml type
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gguf: Option<GgufDetail>,
}

/// What a GGUF header says beyond the role (the per-tensor types of llama.cpp's mixed low-bit files).
#[derive(Debug, Clone, Default, Serialize)]
pub struct GgufDetail {
    /// general.architecture: qwen35, qwen3vl, clip (mmproj), flux, qwen_image, wan, ...
    pub arch: String,
    /// general.type: model, mmproj, adapter ("" when not given)
    #[serde(rename = "type")]
    pub kind: String,
    /// llama.cpp file type of general.file_type: IQ3_S, Q4_K_M, BF16, ... ("" when not given)
    pub file_type: String,
    /// tensors per ggml type
    pub types: std::collections::BTreeMap<String, u32>,
    /// LLM: transformer blocks, of which the last `mtp_blocks` are multi-token-prediction layers (not loaded)
    #[serde(skip_serializing_if = "is_zero")]
    pub blocks: u32,
    #[serde(skip_serializing_if = "is_zero")]
    pub mtp_blocks: u32,
    /// LLM: hidden size; mmproj: the LLM hidden size it projects to
    #[serde(skip_serializing_if = "is_zero")]
    pub hidden: u64,
}

fn is_zero<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// Every model file of the folders this engine runs (others are left out), classified.
pub fn catalog(dirs: &ModelDirs) -> Vec<Entry> {
    dirs.files()
        .into_iter()
        .filter_map(|(kind, dir, name)| {
            let path = dir.join(&name);
            let mut info = classify(&path);
            if kind_of(info.role).is_empty() {
                return None;
            }
            if info.role == "te" && info.gguf.is_some() {
                // (not cached with the rest: it depends on the other files of the folder)
                info.mmproj = mmproj_for(&path);
            }
            Some(Entry { folder: kind, bytes: model_bytes(&path), dir, name, info })
        })
        .collect()
}

/// [`classify_now`], cached by path, size and modification time.
pub fn classify(path: &Path) -> Info {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, (u64, Option<std::time::SystemTime>, Info)>>> = OnceLock::new();
    let meta = std::fs::metadata(path).ok();
    let (len, mtime) = (meta.as_ref().map(|m| m.len()).unwrap_or(0), meta.as_ref().and_then(|m| m.modified().ok()));
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((l, t, info)) = cache.lock().unwrap().get(path) {
        if *l == len && *t == mtime {
            return info.clone();
        }
    }
    let info = classify_now(path);
    cache.lock().unwrap().insert(path.to_path_buf(), (len, mtime, info.clone()));
    info
}

/// Role, family, blocks, format of a safetensors file from its header (LoRA markers first, then the DiT, VAE and
/// text-encoder layouts this engine runs); GGUF files by [`classify_gguf`].
pub fn classify_now(path: &Path) -> Info {
    if is_gguf(path) {
        return classify_gguf(path);
    }
    if is_pth(path) {
        // a PyTorch zip checkpoint: names only (the Wan2.2 VAE ships as one)
        let Some(names) = pth_keys(path) else {
            return Info { what: "not a readable PyTorch checkpoint".into(), ..Info::default() };
        };
        let keys: Vec<&str> = names.iter().map(String::as_str).collect();
        let fam = family_of("vae", &keys);
        if fam == "wan22" {
            return Info { role: "vae", family: fam, format: "pth".into(), ..Info::default() };
        }
        return Info { what: "PyTorch checkpoint this engine does not run".into(), format: "pth".into(), ..Info::default() };
    }
    let Some((h, data_at)) = read_header(path) else {
        return Info { what: "not a readable safetensors file".into(), ..Info::default() };
    };
    let keys: Vec<&str> = h.keys().filter(|k| *k != "__metadata__").map(String::as_str).collect();
    let any = |f: &dyn Fn(&str) -> bool| keys.iter().any(|k| f(k));
    let format = weight_format(&h, data_at, path);
    if any(&|k| k.contains("lora_A") || k.contains("lora_B") || k.contains("lora_down") || k.contains("lora_up") || k.contains("lokr_") || k.contains("hada_")) {
        let family = family_of("loras", &keys);
        let kind = if family == "moss" && any(&|k| k.ends_with("video_embedder.weight")) { "control" } else { "" };
        return Info { role: "lora", family, format, kind, ..Info::default() };
    }
    let fam = family_of("diffusion_models", &keys);
    if !fam.is_empty() {
        if fam == "vidu" || fam == "vidur" {
            // Vidu S3: the Avatar checkpoints carry the audio stream
            let avatar = any(&|k| k == "vidu_blocks.0.self_attention.a_qkv.weight" || k == "a_embed.0.weight");
            let role = if fam == "vidur" { "refiner" } else { "dit" };
            let kind = if avatar { "avatar" } else { "editing" };
            return Info { role, family: "vidu", kind, blocks: block_count("vidu", &keys), format, ..Info::default() };
        }
        return Info { role: "dit", family: fam, blocks: block_count(fam, &keys), format, ..Info::default() };
    }
    let fam = qwen21_vae(family_of("vae", &keys), &h);
    if !fam.is_empty() {
        return Info { role: if fam == "h3a" || fam == "dac" { "audio_vae" } else { "vae" }, family: fam, format, ..Info::default() };
    }
    if family_of("audio_encoders", &keys) == "w2v" {
        return Info { role: "audio_encoder", family: "w2v", format, ..Info::default() };
    }
    let c = te_caps_of(&h);
    if c.t5gemma {
        return Info { role: "te", family: "vidu", format, ..Info::default() };
    }
    if c.qwen3vl || c.qwen35 {
        return Info { role: "te", family: te_family(&c), pe: c.lm_head, format, ..Info::default() };
    }
    Info { what: guess(&keys).into(), format, ..Info::default() }
}

/// What a file this engine does not run seems to be (for the pickers' "not usable" list).
fn guess(keys: &[&str]) -> &'static str {
    let any = |s: &str| keys.iter().any(|k| k.contains(s));
    if any("conditioner.embedders") {
        "SDXL checkpoint"
    } else if any("input_blocks.") && any("middle_block.") {
        "Stable Diffusion UNet / checkpoint"
    } else if any("double_blocks.") && any("single_blocks.") {
        "FLUX-style DiT"
    } else if any("patch_embedding") && any("cross_attn") {
        "Wan-style video DiT"
    } else if any("text_model.encoder.layers") {
        "CLIP text encoder"
    } else if any("vision_model.encoder") {
        "CLIP vision encoder"
    } else if any("encoder.block.0.layer") || any("shared.weight") {
        "T5 text encoder"
    } else if any("conv_first") || any("RRDB") || any("rdb1") {
        "ESRGAN-style upscaler"
    } else if any("lm_head") || any("embed_tokens") {
        "language model of another architecture"
    } else if any("decoder.") && any("encoder.") {
        "VAE of another model"
    } else if any("controlnet") || any("control_model") {
        "ControlNet"
    } else {
        "unknown model"
    }
}

/// Weight format: the comfy_quant / _quantization_metadata markers of quantised checkpoints, else the dtype of most
/// of the matrix weights.
fn weight_format(h: &serde_json::Map<String, serde_json::Value>, data_at: u64, path: &Path) -> String {
    let meta = h.get("__metadata__");
    let label = |t: &str| -> Option<String> {
        let t = t.to_lowercase();
        let conv = if t.contains("convrot") { " convrot" } else { "" };
        let base = if t.contains("w4a8") { "w4a8" } else if t.contains("w4a4") || t.contains("int4") { "int4" } else if t.contains("int8") { "int8" } else if t.contains("float8") || t.contains("fp8") { "fp8" } else { "" };
        (!base.is_empty()).then(|| format!("{base}{conv}"))
    };
    // GPTQ-style 4-bit weights with 8-bit activations (several layers may stay int8: the marker decides)
    if h.keys().any(|k| k.ends_with("weight_s_rel")) {
        return "w4a8".into();
    }
    if let Some(l) = meta.and_then(|m| m["_quantization_metadata"].as_str()).and_then(|q| label(q)) {
        return l;
    }
    // bitsandbytes 4-bit (NF4 / FP4) weights
    if let Some(k) = h.keys().find(|k| k.contains("quant_state.bitsandbytes__")) {
        return if k.ends_with("__fp4") { "fp4 (bnb)" } else { "nf4" }.into();
    }
    if let Some((_, v)) = h.iter().find(|(k, _)| k.ends_with("comfy_quant")).filter(|_| !is_index(path)) {
        let off = v["data_offsets"].as_array().map(|a| (a[0].as_u64().unwrap_or(0), a[1].as_u64().unwrap_or(0)));
        if let Some((a, b)) = off.filter(|(a, b)| b > a && b - a < 4096) {
            use std::io::{Read, Seek, SeekFrom};
            let mut buf = vec![0u8; (b - a) as usize];
            if let Ok(mut f) = std::fs::File::open(path) {
                if f.seek(SeekFrom::Start(data_at + a)).is_ok() && f.read_exact(&mut buf).is_ok() {
                    let t = String::from_utf8_lossy(&buf).replace("\"convrot\": false", "").replace("\"convrot\":false", "");
                    if let Some(l) = label(&t) {
                        return l;
                    }
                }
            }
        }
    }
    if h.keys().any(|k| k.ends_with("weight_s_rel")) {
        return "w4a8".into();
    }
    let mut by: HashMap<&str, u64> = HashMap::new();
    for (k, v) in h {
        let Some(shape) = v["shape"].as_array() else { continue };
        if shape.len() < 2 || k == "__metadata__" {
            continue;
        }
        let n: u64 = shape.iter().filter_map(|x| x.as_u64()).product();
        *by.entry(v["dtype"].as_str().unwrap_or("")).or_default() += n;
    }
    let top = by.into_iter().max_by_key(|(_, n)| *n).map(|(d, _)| d).unwrap_or("");
    match top {
        "BF16" => "bf16",
        "F16" => "fp16",
        "F32" => "fp32",
        "F8_E4M3" | "F8_E5M2" => "fp8",
        "I8" | "U8" => "int8",
        _ => "",
    }
    .into()
}

/// Transformer blocks of a DiT (the list the engine's step cache counts in), from the header's tensor names.
fn block_count(family: &str, keys: &[&str]) -> u32 {
    let lists: &[&str] = match family {
        "qwen" => &["transformer_blocks"],
        "moss" => &["layers"],
        "krea" => &["blocks", "transformer_blocks"],
        "h3" | "h3v" => &["blocks"],
        "ideogram" => &["layers"],
        "vidu" => &["vidu_blocks"],
        _ => return 0,
    };
    let mut max: Option<u32> = None;
    for k in keys {
        if k.contains("txtfusion") || k.contains("text_fusion") || k.contains("refiner") || k.contains("layerwise") {
            continue;
        }
        let parts: Vec<&str> = k.split('.').collect();
        for w in parts.windows(2) {
            if lists.contains(&w[0]) {
                if let Ok(n) = w[1].parse::<u32>() {
                    max = Some(max.map_or(n, |m| m.max(n)));
                }
            }
        }
    }
    max.map_or(0, |m| m + 1)
}

/// Blocks of a DiT file (0 when not known).
pub fn dit_blocks(path: &Path) -> u32 {
    classify(path).blocks
}

/// A sharded checkpoint's index (`*.safetensors.index.json`, the Hugging Face layout).
pub fn is_index(path: &Path) -> bool {
    path.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.ends_with(".safetensors.index.json"))
}

/// The shard files an index names (in its folder), sorted, each once.
pub fn index_shards(path: &Path) -> Option<Vec<PathBuf>> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    let dir = path.parent()?;
    let mut files: Vec<PathBuf> = v["weight_map"].as_object()?.values().filter_map(|f| f.as_str()).map(|f| dir.join(f)).collect();
    files.sort();
    files.dedup();
    Some(files)
}

/// Bytes of a model: the file, or every shard of an index.
pub fn model_bytes(path: &Path) -> u64 {
    if is_index(path) {
        return index_shards(path).unwrap_or_default().iter().map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum();
    }
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

/// Header and the offset its data starts at. An index: the shards' headers merged (data offset 0: no data reads).
fn read_header(path: &Path) -> Option<(serde_json::Map<String, serde_json::Value>, u64)> {
    use std::io::Read;
    if is_index(path) {
        let mut all = serde_json::Map::new();
        let mut found = false;
        for shard in index_shards(path)? {
            // shards that are not there are skipped (T5Gemma: the encoder-only download keeps 4 of its 9 shards);
            // the engine loads what is there and fails only on a tensor it needs
            if !shard.is_file() {
                continue;
            }
            found = true;
            let (h, _) = read_header(&shard)?;
            for (k, v) in h {
                if k != "__metadata__" || !all.contains_key(&k) {
                    all.insert(k, v);
                }
            }
        }
        return found.then_some((all, 0));
    }
    let mut f = std::fs::File::open(path).ok()?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).ok()?;
    let n = u64::from_le_bytes(n);
    if n > 64 << 20 {
        return None;
    }
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&buf).ok()?;
    Some((v.as_object()?.clone(), 8 + n))
}

/// Header of a safetensors file (or of every shard of an index): tensor name -> {dtype, shape, ...}.
pub fn header(path: &Path) -> Option<serde_json::Map<String, serde_json::Value>> {
    read_header(path).map(|(h, _)| h)
}

/// Tensor names of a safetensors file or sharded checkpoint (header only).
pub fn header_keys(path: &Path) -> Option<Vec<String>> {
    if is_pth(path) {
        return pth_keys(path);
    }
    Some(header(path)?.keys().cloned().collect())
}

/// A PyTorch zip checkpoint (torch.save's default since 1.6): `.pth` / `.pt` with a zip signature.
pub fn is_pth(path: &Path) -> bool {
    use std::io::Read;
    let ext = matches!(path.extension().and_then(|x| x.to_str()), Some("pth" | "pt"));
    let mut m = [0u8; 4];
    ext && std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut m)).is_ok() && &m == b"PK\x03\x04"
}

/// The string constants of a PyTorch zip checkpoint's pickle (`<name>/data.pkl`, stored uncompressed; torch writes
/// it streamed, so its size is read from the central directory): the state dict's tensor names among them. Enough to
/// tell what the file is without unpickling.
pub fn pth_keys(path: &Path) -> Option<Vec<String>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut read_at = |at: u64, n: usize| -> Option<Vec<u8>> {
        let mut b = vec![0u8; n];
        f.seek(SeekFrom::Start(at)).ok()?;
        f.read_exact(&mut b).ok()?;
        Some(b)
    };
    let u16_ = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as u64;
    let u32_ = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64;
    let u64_ = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    // end of central directory (and its zip64 record)
    let tail_n = len.min(65536 + 22) as usize;
    let tail = read_at(len - tail_n as u64, tail_n)?;
    let e = (0..=tail.len().checked_sub(22)?).rev().find(|&i| tail[i..i + 4] == *b"PK\x05\x06")?;
    let (mut cd_at, mut cd_n) = (u32_(&tail, e + 16), u16_(&tail, e + 10));
    if cd_at == 0xffff_ffff || cd_n == 0xffff {
        let loc = e.checked_sub(20)?;
        if tail[loc..loc + 4] != *b"PK\x06\x07" {
            return None;
        }
        let rec = read_at(u64_(&tail, loc + 8), 56)?;
        (cd_n, cd_at) = (u64_(&rec, 32), u64_(&rec, 48));
    }
    let cd = read_at(cd_at, (len - cd_at).min(16 << 20) as usize)?;
    let (mut o, mut found) = (0usize, None);
    for _ in 0..cd_n {
        if o + 46 > cd.len() || cd[o..o + 4] != *b"PK\x01\x02" {
            return None;
        }
        let (method, nl, xl, cl) = (u16_(&cd, o + 10), u16_(&cd, o + 28) as usize, u16_(&cd, o + 30) as usize, u16_(&cd, o + 32) as usize);
        let name = &cd[o + 46..o + 46 + nl];
        if name.ends_with(b"/data.pkl") || name == b"data.pkl" {
            let (mut size, mut lho) = (u32_(&cd, o + 20), u32_(&cd, o + 42));
            // zip64 extra: the 0xffffffff fields in order (uncompressed, compressed, header offset)
            let usize32 = u32_(&cd, o + 24);
            let x = &cd[o + 46 + nl..o + 46 + nl + xl];
            let mut i = 0;
            while i + 4 <= x.len() {
                let (id, n) = (u16_(x, i), u16_(x, i + 2) as usize);
                if id == 1 {
                    let mut k = i + 4;
                    for (field, is64) in [(0, usize32 == 0xffff_ffff), (1, size == 0xffff_ffff), (2, lho == 0xffff_ffff)] {
                        if is64 && k + 8 <= i + 4 + n {
                            match field {
                                1 => size = u64_(x, k),
                                2 => lho = u64_(x, k),
                                _ => {}
                            }
                            k += 8;
                        }
                    }
                }
                i += 4 + n;
            }
            found = (method == 0).then_some((size, lho));
            break;
        }
        o += 46 + nl + xl + cl;
    }
    let (size, lho) = found?;
    if size == 0 || size > 64 << 20 {
        return None;
    }
    let lh = read_at(lho, 30)?;
    if lh[..4] != *b"PK\x03\x04" {
        return None;
    }
    let pkl = read_at(lho + 30 + u16_(&lh, 26) + u16_(&lh, 28), size as usize)?;
    // BINUNICODE ('X', u32 length) and SHORT_BINUNICODE (0x8c, u8 length) constants
    let mut out = Vec::new();
    let mut i = 0;
    while i < pkl.len() {
        let (len, at) = match pkl[i] {
            b'X' if i + 5 <= pkl.len() => (u32::from_le_bytes(pkl[i + 1..i + 5].try_into().ok()?) as usize, i + 5),
            0x8c if i + 2 <= pkl.len() => (pkl[i + 1] as usize, i + 2),
            _ => {
                i += 1;
                continue;
            }
        };
        if len > 0 && len < 1024 && at + len <= pkl.len() {
            if let Ok(t) = std::str::from_utf8(&pkl[at..at + len]) {
                if t.contains('.') {
                    out.push(t.to_string());
                }
                i = at + len;
                continue;
            }
        }
        i += 1;
    }
    out.sort();
    out.dedup();
    (!out.is_empty()).then_some(out)
}

/// Capabilities of a text-encoder / LLM checkpoint.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TeCaps {
    /// Qwen3-VL: Qwen-Image 2.1 text encoder
    pub qwen3vl: bool,
    /// Qwen3.5 (Gated DeltaNet hybrid) with its vision tower: MOSS-Image text encoder
    pub qwen35: bool,
    /// has an lm_head: usable as the built-in prompt enhancer
    pub lm_head: bool,
    /// hidden size (MOSS-Image needs 4096: Qwen3.5-9B)
    pub hidden: u64,
    /// approximate GPU bytes once loaded (transformer layers + lm_head as int8; GGUF: the stored tensors except the token
    /// embedding, kept in host memory unless it is the tied lm_head, and the multi-token-prediction layers)
    pub gpu_bytes: u64,
    /// a GGUF file (llama.cpp layout and per-tensor quant types, or the checkpoint's own names)
    pub gguf: bool,
    /// can see images: the vision tower is in the checkpoint (safetensors) or an mmproj GGUF goes with it
    pub vision: bool,
    /// T5Gemma (encoder-decoder; the encoder is Vidu S3's text encoder)
    pub t5gemma: bool,
}

/// The diffusion family a text encoder serves: "qwen" (Qwen3-VL-8B), "krea" (Qwen3-VL-4B), "h3" (MiniMax H3's
/// 50-layer Qwen3-VL-32B; the engine runs a full 64-layer one up to layer 50), "moss" (Qwen3.5-9B) or "". GGUF ones
/// serve the same (llama.cpp's need their mmproj next to them for images).
pub fn te_family(c: &TeCaps) -> &'static str {
    if c.t5gemma {
        "vidu"
    } else if c.qwen35 && c.hidden == 4096 {
        "moss"
    } else if c.qwen3vl && c.hidden == 5120 {
        "h3"
    } else if c.qwen3vl && c.hidden == 2560 {
        "krea"
    } else if c.qwen3vl {
        "qwen"
    } else {
        ""
    }
}

/// Whether a text encoder fits a diffusion family (Kandinsky ImageSR has none).
pub fn te_fits(family: &str, c: &TeCaps) -> bool {
    match family {
        "h3v" => te_family(c) == "h3",
        // Ideogram 4.6 taps the language model of Qwen3-VL-8B (the one Qwen-Image 2.1 uses)
        "ideogram" => te_family(c) == "qwen",
        f => te_family(c) == f,
    }
}

/// The VAE family a diffusion family decodes with: Ideogram 4.6 uses the FLUX.2 VAE (MOSS-Image's).
pub fn vae_family_for(family: &str) -> &'static str {
    match family {
        "qwen" => "qwen",
        "moss" | "ideogram" => "moss",
        "h3" => "h3",
        "h3v" => "h3v",
        "krea" => "krea",
        "ksr" => "ksr",
        "vidu" => "wan22",
        _ => "",
    }
}

pub fn te_caps(path: &Path) -> TeCaps {
    if is_gguf(path) {
        let Some(g) = gguf(path) else { return TeCaps::default() };
        if !g.is_llm() {
            return gguf_hf_te_caps(&g);
        }
        let mut c = gguf_te_caps(&g);
        c.vision = (c.qwen35 || c.qwen3vl) && mmproj_for(path).is_some();
        return c;
    }
    let Some(h) = header(path) else { return TeCaps::default() };
    te_caps_of(&h)
}

pub fn te_caps_of(h: &serde_json::Map<String, serde_json::Value>) -> TeCaps {
    let keys: Vec<String> = h.keys().cloned().collect();
    let has = |k: &str| keys.iter().any(|x| x == k);
    let shape = |k: &str| -> Vec<u64> {
        h.get(k).and_then(|v| v["shape"].as_array().cloned()).unwrap_or_default().iter().filter_map(|x| x.as_u64()).collect()
    };
    let mut gpu_bytes = 0u64;
    for (k, v) in h {
        let sh: Vec<u64> = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
        if sh.len() != 2 || !(k.contains(".layers.") || k.starts_with("lm_head")) || k.starts_with("mtp.") || k.contains("visual") {
            continue;
        }
        // grouped 4-bit storage is decoded to int8 on load: twice its packed width
        let packed = v["dtype"].as_str() == Some("I8") && h.contains_key(&k.replace(".weight", ".weight_s_rel"));
        gpu_bytes += sh[0] * sh[1] * if packed { 2 } else { 1 };
    }
    // HF Qwen3-VL (model.language_model.), the Ideogram 4.6 text encoder (language_model. + visual.), plain (model.)
    let pre = if has("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else if has("language_model.embed_tokens.weight") {
        "language_model."
    } else {
        "model."
    };
    let hybrid = has(&format!("{pre}layers.0.linear_attn.A_log"));
    // vision tower under model.visual. (HF / ComfyUI) or visual. (MiniMax H3's truncated Qwen3-VL-32B)
    let vis = has("model.visual.patch_embed.proj.weight") || has("visual.patch_embed.proj.weight");
    let qn = keys.iter().any(|k| k.starts_with(pre) && k.ends_with("self_attn.q_norm.weight"));
    let qwen3vl = !hybrid && qn && (has("model.visual.deepstack_merger_list.0.norm.weight") || has("visual.deepstack_merger_list.0.norm.weight"));
    let qwen35 = hybrid && qn && vis;
    let hidden = shape(&format!("{pre}embed_tokens.weight")).get(1).copied().unwrap_or(0);
    // (both layouts require the vision tower)
    // T5Gemma: encoder layers with Gemma's sandwich norms (HF T5GemmaForConditionalGeneration: model.encoder.)
    let t5pre = if has("model.encoder.embed_tokens.weight") { "model.encoder." } else { "encoder." };
    let t5gemma = has(&format!("{t5pre}layers.0.pre_self_attn_layernorm.weight")) && has(&format!("{t5pre}layers.0.self_attn.q_proj.weight"));
    if t5gemma {
        let hidden = shape(&format!("{t5pre}embed_tokens.weight")).get(1).copied().unwrap_or(0);
        let gpu_bytes = h.iter().filter(|(k, _)| k.starts_with(t5pre) && k.contains(".layers.")).map(|(_, v)| {
            v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).product::<u64>()).unwrap_or(0)
        }).sum::<u64>();
        return TeCaps { t5gemma, hidden, gpu_bytes, ..TeCaps::default() };
    }
    TeCaps { qwen3vl, qwen35, lm_head: (qwen3vl || qwen35) && has("lm_head.weight"), hidden, gpu_bytes, gguf: false, vision: qwen3vl || qwen35, t5gemma: false }
}

/// Model family of a diffusion model, VAE or LoRA file: "qwen" (Qwen-Image 2.1), "moss" (MOSS-Image), "h3"
/// (MiniMax-H3-Image), "h3v" (MiniMax H3 audio-video model / its video VAE), "h3a" (H3 audio VAE), "krea" (Krea 2 /
/// the Qwen-Image VAE), "ksr" (Kandinsky ImageSR 2.0 / the FLUX.1 VAE), Vidu S3's "vidu" (backbone) / "vidur"
/// (refiner) / "wan22" (Wan2.2 VAE) / "lightvae" (its distilled decoder) / "dac" (audio VAE) / "w2v" (wav2vec2, kind
/// audio_encoders) or "".
pub fn family(kind: &str, path: &Path) -> &'static str {
    let keys = if is_gguf(path) { gguf(path).map(|g| g.tensors.iter().map(|t| t.name.clone()).collect()) } else { header_keys(path) };
    let Some(keys) = keys else { return "" };
    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let fam = family_of(kind, &keys);
    match (kind, fam) {
        ("vae", "wan22") if !is_pth(path) => read_header(path).map(|(h, _)| qwen21_vae(fam, &h)).unwrap_or(fam),
        _ => fam,
    }
}

/// The Qwen-Image 2.1 VAE has Wan2.2's nested layout with 64 latent channels (Wan2.2: 48): a "wan22" VAE whose
/// header says 64 is Qwen-Image's.
fn qwen21_vae(fam: &'static str, h: &serde_json::Map<String, serde_json::Value>) -> &'static str {
    if fam == "wan22" && h.get("conv2.weight").and_then(|t| t["shape"][0].as_u64()) == Some(64) { "qwen" } else { fam }
}

fn family_of(kind: &str, keys: &[&str]) -> &'static str {
    let any = |f: &dyn Fn(&str) -> bool| keys.iter().any(|k| f(k));
    match kind {
        "diffusion_models" => {
            if any(&|k| k == "vidu_blocks.0.x_adamod.modulate_proj.weight") {
                // Vidu S3: the refiner has the latent upscaler
                if any(&|k| k == "upscaler.initial_conv.weight") { "vidur" } else if any(&|k| k == "patch_embed.0.weight") { "vidu" } else { "" }
            } else if any(&|k| k.ends_with("shared_block_modulation.weight") || k.ends_with("shared_block_modulation._weight_qdata")) {
                "moss"
            } else if any(&|k| k.ends_with("video_patch_proj.weight")) && any(&|k| k.ends_with("condition_proj.weight")) {
                if any(&|k| k.ends_with("audio_patch_proj.weight")) { "h3v" } else { "h3" }
            } else if any(&|k| k.ends_with("txtfusion.projector.weight") || k.ends_with("text_fusion.projector.weight")) {
                "krea"
            } else if any(&|k| k.ends_with("llm_cond_norm.weight")) && any(&|k| k.ends_with("embed_image_indicator.weight")) {
                "ideogram"
            } else if any(&|k| k.ends_with("xattn_bias_table")) && any(&|k| k.ends_with("time_embed_table")) {
                "ksr"
            } else if any(&|k| k.ends_with("img_in.weight") || k.ends_with("img_in._weight_qdata")) {
                "qwen"
            } else {
                ""
            }
        }
        "vae" => {
            if any(&|k| k == "bn.running_mean") {
                "moss"
            } else if any(&|k| k == "decoder.x_embedder.weight") {
                // MiniMax H3: the video VAE ships latents_mean, the image VAE does not
                if any(&|k| k == "latents_mean") { "h3v" } else { "h3" }
            } else if any(&|k| k == "dec_in_proj.weight") {
                "h3a"
            } else if any(&|k| k.starts_with("encoder.downsamples.0.downsamples.")) && any(&|k| k == "encoder.conv1.weight") {
                // Wan2.2 (TI2V-5B, 48 latent channels: nested down blocks): Vidu S3's VAE
                "wan22"
            } else if any(&|k| k.starts_with("ae.student.decoder.")) {
                // LightX2V's distilled Wan2.2 decoder (Vidu S3 lightvae/decoder.safetensors)
                "lightvae"
            } else if any(&|k| k == "encoder.proj_out.weight") && any(&|k| k.starts_with("encoder.encoder.block.")) {
                // DAC 48 kHz (Vidu S3 audio_vae)
                "dac"
            } else if any(&|k| k == "decoder.upsamples.0.residual.0.gamma") {
                // Wan2.1 layout (flat block lists): the Qwen-Image VAE of Krea 2
                "krea"
            } else if any(&|k| k.starts_with("encoder.downsamples.") || k == "conv1.weight") {
                "qwen"
            } else if any(&|k| k == "encoder.conv_in.weight") && any(&|k| k == "decoder.conv_in.weight") {
                // AutoencoderKL without FLUX.2's batch-norm statistics: the FLUX.1 VAE of Kandinsky ImageSR
                "ksr"
            } else {
                ""
            }
        }
        "loras" => {
            if any(&|k| k.contains("txtfusion") || k.contains("text_fusion") || k.contains(".attn.to_gate") || k.contains(".attn.wq.")
                || k.contains("_attn_wq.") || k.contains("_attn_gate.") || k.contains(".ff.gate.") || k.contains(".mlp.gate."))
            {
                "krea"
            } else if any(&|k| k.contains("feed_forward.w1") || k.contains("feed_forward.w2") || k.contains("feed_forward.w3")
                || k.contains("feed_forward_w") || k.contains("attention.qkv") || k.contains("attention_qkv") || k.contains("llm_cond_proj"))
            {
                "ideogram"
            } else if any(&|k| k.contains("transformer_blocks") || k.contains("img_mlp") || k.contains("txt_mlp")) {
                "qwen"
            } else if any(&|k| k.contains("layers.") && (k.contains(".proj.") || k.contains("_proj_")) || k.contains("layers_") && k.contains("_proj_")
                || k.ends_with("video_embedder.weight"))
            {
                "moss"
            } else {
                ""
            }
        }
        // wav2vec2 (HF Wav2Vec2Model / ForCTC): Vidu S3 Avatar's speech features
        "audio_encoders" => {
            if any(&|k| k.ends_with("feature_projection.projection.weight")) && any(&|k| k.contains("feature_extractor.conv_layers.0.conv.weight")) {
                "w2v"
            } else {
                ""
            }
        }
        _ => "",
    }
}

// ------------------------------------------------------------------ GGUF

/// A GGUF file's header: metadata and tensor infos (never the data).
#[derive(Debug, Clone, Default)]
pub struct Gguf {
    pub version: u32,
    /// metadata: scalars, strings and arrays of up to 64 elements (longer ones, like the tokenizer's, only when asked for)
    pub kv: serde_json::Map<String, serde_json::Value>,
    /// every array's (element type, length), kept or not
    pub arrays: HashMap<String, (u32, u64)>,
    pub tensors: Vec<GgufTensor>,
    /// where the tensor data starts (tensor offsets are relative to it)
    pub data_at: u64,
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    /// ggml order: dims[0] is the innermost one (the row length)
    pub dims: Vec<u64>,
    /// ggml type id (see [`ggml_type`])
    pub ty: u32,
    pub offset: u64,
}

/// ggml tensor types by id: (name, elements per block, bytes per block), as ggml.h / gguf-py's GGML_QUANT_SIZES.
pub fn ggml_type(id: u32) -> Option<(&'static str, u64, u64)> {
    Some(match id {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 256, 54),
        35 => ("TQ2_0", 256, 66),
        39 => ("MXFP4", 32, 17),
        40 => ("NVFP4", 64, 36),
        41 => ("Q1_0", 128, 18),
        42 => ("Q2_0", 64, 18),
        _ => return None,
    })
}

/// llama.cpp's file types (llama_ftype: general.file_type) by name.
fn file_type_name(ft: u64) -> Option<&'static str> {
    Some(match ft {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 7 => "Q8_0", 8 => "Q5_0", 9 => "Q5_1", 10 => "Q2_K",
        11 => "Q3_K_S", 12 => "Q3_K_M", 13 => "Q3_K_L", 14 => "Q4_K_S", 15 => "Q4_K_M", 16 => "Q5_K_S", 17 => "Q5_K_M",
        18 => "Q6_K", 19 => "IQ2_XXS", 20 => "IQ2_XS", 21 => "Q2_K_S", 22 => "IQ3_XS", 23 => "IQ3_XXS", 24 => "IQ1_S",
        25 => "IQ4_NL", 26 => "IQ3_S", 27 => "IQ3_M", 28 => "IQ2_S", 29 => "IQ2_M", 30 => "IQ4_XS", 31 => "IQ1_M",
        32 => "BF16", 36 => "TQ1_0", 37 => "TQ2_0", 38 => "MXFP4_MOE", 39 => "NVFP4", 40 => "Q1_0", 41 => "Q2_0",
        _ => return None,
    })
}

impl GgufTensor {
    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }
    /// Row-major shape (safetensors / PyTorch order): the ggml dims reversed.
    pub fn shape(&self) -> Vec<u64> {
        self.dims.iter().rev().copied().collect()
    }
    pub fn type_name(&self) -> String {
        ggml_type(self.ty).map(|t| t.0.to_string()).unwrap_or_else(|| format!("type{}", self.ty))
    }
    /// Stored bytes (0 for a type this reader does not know).
    pub fn bytes(&self) -> u64 {
        ggml_type(self.ty).map_or(0, |(_, blk, size)| self.numel() / blk * size)
    }
}

impl Gguf {
    pub fn str(&self, k: &str) -> &str {
        self.kv.get(k).and_then(|v| v.as_str()).unwrap_or("")
    }
    pub fn uint(&self, k: &str) -> Option<u64> {
        self.kv.get(k).and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i.max(0) as u64)))
    }
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
    /// End of the tensor data: the file is at least this long when complete.
    pub fn data_end(&self) -> u64 {
        self.data_at + self.tensors.iter().map(|t| t.offset + t.bytes()).max().unwrap_or(0)
    }
    /// A llama.cpp language model (token_embd, blk.N.*), not an mmproj or a ComfyUI-GGUF diffusion model.
    pub fn is_llm(&self) -> bool {
        self.str("general.type") != "mmproj" && self.tensors.iter().any(|t| t.name == "token_embd.weight" || t.name.starts_with("blk."))
    }
    /// LLM hidden size: <arch>.embedding_length, else the width of the token embedding ([vocab, hidden] row-major).
    pub fn hidden(&self) -> Option<u64> {
        let arch = self.str("general.architecture");
        self.uint(&format!("{arch}.embedding_length")).or_else(|| self.tensor("token_embd.weight").and_then(|t| t.shape().get(1).copied()))
    }
}

/// Whether a file is GGUF (by its magic).
pub fn is_gguf(path: &Path) -> bool {
    use std::io::Read;
    let mut m = [0u8; 4];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut m)).is_ok() && &m == b"GGUF"
}

/// The header of a GGUF file (v2 / v3, little endian). Arrays longer than 64 elements are skipped (their type and length
/// kept in `arrays`) unless named in `want`: an LLM's header holds its whole tokenizer (megabytes of strings).
pub fn read_gguf(path: &Path, want: &[&str]) -> Option<Gguf> {
    use serde_json::{json, Value};
    use std::io::{BufReader, Read, Seek};
    struct Rd(BufReader<std::fs::File>);
    impl Rd {
        fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
            let mut b = [0u8; N];
            self.0.read_exact(&mut b).ok()?;
            Some(b)
        }
        fn u32(&mut self) -> Option<u32> {
            self.bytes().map(u32::from_le_bytes)
        }
        fn u64(&mut self) -> Option<u64> {
            self.bytes().map(u64::from_le_bytes)
        }
        fn skip(&mut self, n: u64) -> Option<()> {
            self.0.seek_relative(i64::try_from(n).ok()?).ok()
        }
        fn string(&mut self) -> Option<String> {
            let n = self.u64()?;
            if n > 64 << 20 {
                return None;
            }
            let mut b = vec![0u8; n as usize];
            self.0.read_exact(&mut b).ok()?;
            Some(String::from_utf8_lossy(&b).into_owned())
        }
        fn scalar(&mut self, t: u32) -> Option<Value> {
            Some(match t {
                0 => json!(self.bytes::<1>()?[0]),
                1 => json!(self.bytes::<1>()?[0] as i8),
                2 => json!(u16::from_le_bytes(self.bytes()?)),
                3 => json!(i16::from_le_bytes(self.bytes()?)),
                4 => json!(self.u32()?),
                5 => json!(i32::from_le_bytes(self.bytes()?)),
                6 => Value::from(f32::from_le_bytes(self.bytes()?) as f64),
                7 => json!(self.bytes::<1>()?[0] != 0),
                8 => json!(self.string()?),
                9 => {
                    let (et, n) = (self.u32()?, self.u64()?);
                    self.array(et, n)?
                }
                10 => json!(self.u64()?),
                11 => json!(i64::from_le_bytes(self.bytes()?)),
                12 => Value::from(f64::from_le_bytes(self.bytes()?)),
                _ => return None,
            })
        }
        fn array(&mut self, et: u32, n: u64) -> Option<Value> {
            if n > 1 << 24 {
                return None;
            }
            (0..n).map(|_| self.scalar(et)).collect::<Option<Vec<_>>>().map(Value::Array)
        }
        fn skip_array(&mut self, et: u32, n: u64) -> Option<()> {
            let size = match et {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                10..=12 => 8,
                8 => return (0..n).try_for_each(|_| self.u64().and_then(|len| self.skip(len))),
                9 => return (0..n).try_for_each(|_| self.u32().zip(self.u64()).and_then(|(et, n)| self.skip_array(et, n))),
                _ => return None,
            };
            self.skip(n.checked_mul(size)?)
        }
    }
    let mut rd = Rd(BufReader::with_capacity(1 << 20, std::fs::File::open(path).ok()?));
    if &rd.bytes::<4>()? != b"GGUF" {
        return None;
    }
    let mut g = Gguf { version: rd.u32()?, ..Gguf::default() };
    // (v1 had 32-bit counts; a big-endian file reads as a huge version)
    if !(2..=3).contains(&g.version) {
        return None;
    }
    let (n_tensors, n_kv) = (rd.u64()?, rd.u64()?);
    if n_tensors > 1 << 22 || n_kv > 1 << 20 {
        return None;
    }
    for _ in 0..n_kv {
        let key = rd.string()?;
        let t = rd.u32()?;
        let v = if t == 9 {
            let (et, n) = (rd.u32()?, rd.u64()?);
            g.arrays.insert(key.clone(), (et, n));
            if n > 64 && !want.contains(&key.as_str()) {
                rd.skip_array(et, n)?;
                continue;
            }
            rd.array(et, n)?
        } else {
            rd.scalar(t)?
        };
        g.kv.insert(key, v);
    }
    for _ in 0..n_tensors {
        let name = rd.string()?;
        let nd = rd.u32()?;
        if nd > 8 {
            return None;
        }
        let dims = (0..nd).map(|_| rd.u64()).collect::<Option<Vec<_>>>()?;
        let (ty, offset) = (rd.u32()?, rd.u64()?);
        g.tensors.push(GgufTensor { name, dims, ty, offset });
    }
    let end = rd.0.stream_position().ok()?;
    let align = g.uint("general.alignment").filter(|a| *a > 0).unwrap_or(32);
    g.data_at = end.div_ceil(align) * align;
    Some(g)
}

/// [`read_gguf`] without the long arrays, cached by path, size and modification time.
pub fn gguf(path: &Path) -> Option<std::sync::Arc<Gguf>> {
    type Cache = HashMap<PathBuf, (u64, Option<std::time::SystemTime>, Option<std::sync::Arc<Gguf>>)>;
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let meta = std::fs::metadata(path).ok()?;
    let (len, mtime) = (meta.len(), meta.modified().ok());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((l, t, g)) = cache.lock().unwrap().get(path) {
        if *l == len && *t == mtime {
            return g.clone();
        }
    }
    let g = read_gguf(path, &[]).map(std::sync::Arc::new);
    cache.lock().unwrap().insert(path.to_path_buf(), (len, mtime, g.clone()));
    g
}

/// The vocabulary of a GGUF LLM (tokenizer.ggml.tokens, by id).
pub fn gguf_tokens(path: &Path) -> Option<Vec<String>> {
    let g = read_gguf(path, &["tokenizer.ggml.tokens"])?;
    g.kv.get("tokenizer.ggml.tokens")?.as_array()?.iter().map(|v| v.as_str().map(str::to_string)).collect()
}

/// Text-encoder capabilities of a GGUF LLM: Qwen3.5 / Qwen3-VL by general.architecture (the dense ones), an lm_head
/// (output.weight, or the token embedding when tied), the hidden size, and the GPU bytes of the stored (quantised)
/// tensors without the token embedding (gathered in host memory; when tied it is also the lm_head, so it counts) and
/// the multi-token-prediction layers (llama.cpp's nextn_predict_layers: the last blocks). `vision` is left to
/// [`te_caps`] (it depends on the folder).
fn gguf_te_caps(g: &Gguf) -> TeCaps {
    if !g.is_llm() {
        return TeCaps { gguf: true, ..TeCaps::default() };
    }
    let arch = g.str("general.architecture");
    let (qwen35, qwen3vl) = (arch == "qwen35", arch == "qwen3vl");
    let blocks = g.uint(&format!("{arch}.block_count")).unwrap_or(0);
    let mtp_from = blocks - g.uint(&format!("{arch}.nextn_predict_layers")).unwrap_or(0).min(blocks);
    let tied = g.tensor("output.weight").is_none();
    let mut gpu_bytes = 0;
    for t in &g.tensors {
        let blk = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<u64>().ok());
        if blk.is_some_and(|i| i >= mtp_from) || (t.name == "token_embd.weight" && !tied) {
            continue;
        }
        gpu_bytes += t.bytes();
    }
    let lm_head = (qwen35 || qwen3vl) && (!tied || g.tensor("token_embd.weight").is_some());
    TeCaps { qwen3vl, qwen35, lm_head, hidden: g.hidden().unwrap_or(0), gpu_bytes, gguf: true, vision: false, t5gemma: false }
}

/// Text-encoder capabilities of a GGUF with the checkpoint's own (Hugging Face / ComfyUI) tensor names, vision tower
/// included (e.g. gguf-org's Qwen3-VL conversions): as for safetensors, from the names and shapes; GPU bytes = the
/// stored decoder layers and lm_head.
fn gguf_hf_te_caps(g: &Gguf) -> TeCaps {
    let mut h = serde_json::Map::new();
    for t in &g.tensors {
        h.insert(t.name.clone(), serde_json::json!({"dtype": t.type_name(), "shape": t.shape()}));
    }
    let mut c = te_caps_of(&h);
    c.gguf = true;
    c.gpu_bytes = g.tensors.iter()
        .filter(|t| t.dims.len() == 2 && (t.name.contains(".layers.") || t.name.starts_with("lm_head")) && !t.name.starts_with("mtp.")
                && !t.name.contains("visual"))
        .map(|t| t.bytes())
        .sum();
    c
}

/// The vision projector of a GGUF LLM: an mmproj GGUF (general.type mmproj) in the same folder that projects to the
/// LLM's hidden size (clip.vision.projection_dim). With several, the one of the LLM's kind (DeepStack layers for
/// Qwen3-VL, none for Qwen3.5) whose name shares the most words with the LLM's, then the first by name. A job names
/// it to the engine (which finds a sibling mmproj on its own when a job names none).
pub fn mmproj_for(llm: &Path) -> Option<PathBuf> {
    let g = gguf(llm)?;
    if !g.is_llm() {
        return None;
    }
    let arch = g.str("general.architecture");
    let hidden = g.hidden()?;
    let words = |p: &Path| -> std::collections::HashSet<String> {
        let stem = p.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        stem.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
    };
    let mine = words(llm);
    let mut found: Vec<(usize, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(llm.parent()?).ok()?.flatten() {
        let p = e.path();
        if p == llm || p.extension().and_then(|x| x.to_str()) != Some("gguf") {
            continue;
        }
        let Some(m) = gguf(&p) else { continue };
        if m.str("general.type") != "mmproj" || m.uint("clip.vision.projection_dim") != Some(hidden) {
            continue;
        }
        let deepstack = m.kv.get("clip.vision.is_deepstack_layers").and_then(|v| v.as_array()).map(|a| a.iter().any(|x| x.as_bool() == Some(true)));
        let kind = if deepstack.is_none_or(|d| d == (arch == "qwen3vl")) { 1000 } else { 0 };
        found.push((kind + words(&p).intersection(&mine).count(), p));
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().next().map(|(_, p)| p)
}

/// Weight format of a GGUF file: "gguf " and its llama.cpp file type (else the quantised type holding the most bytes,
/// else the plain one, named bf16 / fp16 / fp32 as for safetensors), and " mix" when its tensors use several quantised
/// types (llama.cpp's per-tensor low-bit mixes).
fn gguf_format(g: &Gguf) -> String {
    let mut by: HashMap<u32, u64> = HashMap::new();
    for t in &g.tensors {
        *by.entry(t.ty).or_default() += t.bytes();
    }
    let quant: Vec<(u32, u64)> = by.iter().filter(|(t, _)| ggml_type(**t).is_some_and(|x| x.1 > 1)).map(|(t, b)| (*t, *b)).collect();
    let top = |v: &[(u32, u64)]| v.iter().max_by_key(|(t, b)| (*b, std::cmp::Reverse(*t))).and_then(|(t, _)| ggml_type(*t)).map(|x| x.0);
    let all: Vec<(u32, u64)> = by.into_iter().collect();
    let main = g.uint("general.file_type").and_then(file_type_name).or_else(|| top(&quant)).or_else(|| top(&all)).unwrap_or("");
    let main = match main {
        "BF16" => "bf16",
        "F16" => "fp16",
        "F32" => "fp32",
        m => m,
    };
    format!("gguf {main}{}", if quant.len() > 1 { " mix" } else { "" }).trim_end().to_string()
}

/// Role and format of a GGUF file. A dense Qwen3.5 / Qwen3-VL LLM (llama.cpp layout, or the checkpoint's own names) is
/// a text encoder of the family its width gives, and a prompt enhancer with an lm_head; ComfyUI-GGUF diffusion models,
/// VAEs and LoRAs get role and family from their state-dict tensor names as for safetensors; other LLMs, mmproj vision
/// projectors (they go with an LLM next to them) and other models are listed with what they are.
fn classify_gguf(path: &Path) -> Info {
    let Some(g) = gguf(path) else {
        return Info { what: "not a readable GGUF file (v2 / v3 little endian)".into(), ..Info::default() };
    };
    let format = gguf_format(&g);
    let arch = g.str("general.architecture").to_string();
    let mut detail = GgufDetail {
        arch: arch.clone(),
        kind: g.str("general.type").into(),
        file_type: g.uint("general.file_type").and_then(file_type_name).unwrap_or("").into(),
        ..GgufDetail::default()
    };
    for t in &g.tensors {
        *detail.types.entry(t.type_name()).or_default() += 1;
    }
    let with = |what: String, detail: GgufDetail| Info { what, format: format.clone(), gguf: Some(detail), ..Info::default() };
    if let Some(t) = g.tensors.iter().find(|t| ggml_type(t.ty).is_none()) {
        return with(format!("GGUF with a tensor type this backend does not know ({}: ggml type {})", t.name, t.ty), detail);
    }
    let len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if len < g.data_end() {
        return with(format!("incomplete GGUF file ({len} of {} bytes)", g.data_end()), detail);
    }
    if detail.kind == "mmproj" {
        detail.hidden = g.uint("clip.vision.projection_dim").unwrap_or(0);
        let proj = g.str("clip.projector_type");
        let what = format!("vision projector (mmproj{}) of a GGUF LLM with hidden size {}: loaded with the LLM next to it, not a model by itself",
                           if proj.is_empty() { String::new() } else { format!(", {proj}") }, detail.hidden);
        return with(what, detail);
    }
    if detail.kind == "adapter" {
        return with(format!("GGUF adapter ({}) of a language model: not supported", g.str("adapter.type")), detail);
    }
    if g.is_llm() {
        let c = gguf_te_caps(&g);
        detail.blocks = g.uint(&format!("{arch}.block_count")).unwrap_or(0) as u32;
        detail.mtp_blocks = g.uint(&format!("{arch}.nextn_predict_layers")).unwrap_or(0) as u32;
        detail.hidden = c.hidden;
        if c.lm_head {
            return Info { role: "te", family: te_family(&c), pe: true, format, gguf: Some(detail), ..Info::default() };
        }
        let why = if arch == "qwen35moe" || arch == "qwen3vlmoe" {
            "the GGUF prompt enhancer runs the dense qwen35 / qwen3vl ones, not the MoE variants"
        } else if arch == "qwen35" || arch == "qwen3vl" {
            "it has neither output.weight nor token_embd.weight"
        } else {
            "the GGUF prompt enhancer runs Qwen3.5 (qwen35) and Qwen3-VL (qwen3vl) ones only"
        };
        return with(format!("{} language model (GGUF): {why}", if arch.is_empty() { "unknown" } else { &arch }), detail);
    }
    // ComfyUI-GGUF (city96, gguf-org, sd.cpp) files keep the original state-dict names
    let keys: Vec<&str> = g.tensors.iter().map(|t| t.name.as_str()).collect();
    let arch_note = if arch.is_empty() { String::new() } else { format!(", {arch}") };
    let any = |f: &dyn Fn(&str) -> bool| keys.iter().any(|k| f(k));
    if any(&|k| k.contains("lora_A") || k.contains("lora_B") || k.contains("lora_down") || k.contains("lora_up") || k.contains("lokr_") || k.contains("hada_")) {
        let family = family_of("loras", &keys);
        let kind = if family == "moss" && any(&|k| k.ends_with("video_embedder.weight")) { "control" } else { "" };
        return Info { role: "lora", family, format, kind, gguf: Some(detail), ..Info::default() };
    }
    let fam = family_of("diffusion_models", &keys);
    if !fam.is_empty() {
        return Info { role: "dit", family: fam, blocks: block_count(fam, &keys), format, gguf: Some(detail), ..Info::default() };
    }
    let fam = family_of("vae", &keys);
    if !fam.is_empty() {
        return Info { role: if fam == "h3a" { "audio_vae" } else { "vae" }, family: fam, format, gguf: Some(detail), ..Info::default() };
    }
    let c = gguf_hf_te_caps(&g);
    if c.qwen3vl || c.qwen35 {
        detail.hidden = c.hidden;
        return Info { role: "te", family: te_family(&c), pe: c.lm_head, format, gguf: Some(detail), ..Info::default() };
    }
    with(format!("{} (GGUF{arch_note}): not a model this engine runs", guess(&keys)), detail)
}

/// The model files under `dir` (names relative to `root`): hidden folders skipped, each folder once (links that loop
/// back are not followed again), at most 32 deep.
/// The language model folders under `dir` (see [`ModelDirs::llm_folders`]), by their paths relative to `root`.
fn walk_llm(root: &Path, dir: &Path, out: &mut Vec<String>, visited: &mut std::collections::HashSet<PathBuf>, depth: u32) {
    if depth > 8 || !std::fs::canonicalize(dir).is_ok_and(|c| visited.insert(c)) {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for p in rd.flatten().map(|e| e.path()) {
        if p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')) || !p.is_dir() {
            continue;
        }
        if crate::llm::model_type(&p).is_some() {
            if let Ok(rel) = p.strip_prefix(root) {
                let rel = rel.to_string_lossy();
                out.push(if cfg!(windows) { rel.replace('\\', "/") } else { rel.into_owned() });
            }
        } else {
            walk_llm(root, &p, out, visited, depth + 1);
        }
    }
}

/// A language model folder's size on disk (its weight files, a korat-llm store's x16 ones too) and what it is (its
/// model_type; a korat-llm store says so).
pub fn llm_folder_info(dir: &Path) -> (u64, String) {
    let size = |d: &Path| -> u64 {
        std::fs::read_dir(d)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| matches!(e.path().extension().and_then(|x| x.to_str()), Some("safetensors" | "x16" | "bin")))
                    .filter_map(|e| e.metadata().ok())
                    .map(|m| m.len())
                    .sum()
            })
            .unwrap_or(0)
    };
    let store = dir.join("x16.json").is_file();
    let bytes = size(dir) + if store { size(&dir.join("x16")) } else { 0 };
    let mt = crate::llm::model_type(dir).unwrap_or_default();
    (bytes, if store { format!("{mt} · korat-llm store") } else { mt })
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<String>, visited: &mut std::collections::HashSet<PathBuf>, depth: u32) {
    if depth > 32 || !std::fs::canonicalize(dir).is_ok_and(|c| visited.insert(c)) {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    // a sharded checkpoint is one model: its index.json; the shards it names are not listed
    let mut shards = std::collections::HashSet::new();
    for p in entries.iter().filter(|p| is_index(p)) {
        for s in index_shards(p).unwrap_or_default() {
            shards.insert(s);
        }
    }
    for p in entries {
        let hidden = p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'));
        if hidden {
            continue;
        }
        if p.is_dir() {
            walk(root, &p, out, visited, depth + 1);
        } else if is_model_file(&p) && !shards.contains(&p) {
            if let Ok(rel) = p.strip_prefix(root) {
                // (with / between folders on Windows too: a name means the same file on every machine)
                let rel = rel.to_string_lossy();
                out.push(if cfg!(windows) { rel.replace('\\', "/") } else { rel.into_owned() });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A safetensors file of empty tensors with these names (and dtype / shape), and metadata.
    fn fake(dir: &Path, name: &str, tensors: &[(&str, &str, &[u64])], meta: serde_json::Value) -> PathBuf {
        let mut h = serde_json::Map::new();
        for (k, dt, shape) in tensors {
            h.insert(k.to_string(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [0, 0]}));
        }
        if !meta.is_null() {
            h.insert("__metadata__".into(), meta);
        }
        let text = serde_json::Value::Object(h).to_string();
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(text.as_bytes());
        let p = dir.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("korat-models-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Language model folders korat-llm runs are found in llm and text_encoders folders (nested too), each once, by
    /// their config.json; other folders are looked into, files stay listed as before.
    #[test]
    fn llm_folders_by_config() {
        let d = tmp("llmdirs");
        let cfg = |dir: &Path, mt: &str| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("config.json"), format!("{{\"model_type\": \"{mt}\"}}")).unwrap();
        };
        cfg(&d.join("models/llm/Qwen3.5-9B"), "qwen3_5");
        cfg(&d.join("models/llm/org/Qwen4-35B-A3B"), "qwen4_moe");
        std::fs::write(d.join("models/llm/org/Qwen4-35B-A3B/x16.json"), "{}").unwrap();
        cfg(&d.join("models/text_encoders/Qwen3-VL-8B"), "qwen3_vl");
        cfg(&d.join("models/text_encoders/hf/Qwen3.5-35B-A3B"), "qwen3_5_moe");
        // (a folder korat-llm runs is not looked into)
        cfg(&d.join("models/llm/Qwen3.5-9B/inner"), "qwen3_5");
        std::fs::write(d.join("models/llm/Qwen3.5-9B/model.safetensors"), [0u8; 16]).unwrap();
        let dirs = ModelDirs { roots: vec![d.join("models")], yaml: vec![] };
        let got: Vec<(&str, String)> = dirs.llm_folders().into_iter().map(|(k, _, n)| (k, n)).collect();
        assert_eq!(got, [("llm", "Qwen3.5-9B".to_owned()), ("llm", "org/Qwen4-35B-A3B".to_owned()), ("text_encoders", "hf/Qwen3.5-35B-A3B".to_owned())]);
        assert_eq!(dirs.resolve_llm("org/Qwen4-35B-A3B"), Some(d.join("models/llm/org/Qwen4-35B-A3B")));
        assert_eq!(dirs.resolve_llm("hf/Qwen3.5-35B-A3B"), Some(d.join("models/text_encoders/hf/Qwen3.5-35B-A3B")));
        assert_eq!(dirs.resolve_llm("Qwen3-VL-8B"), None);
        assert_eq!(dirs.resolve_llm("../models/llm/Qwen3.5-9B"), None);
        assert_eq!(llm_folder_info(&d.join("models/llm/org/Qwen4-35B-A3B")).1, "qwen4_moe · korat-llm store");
        assert_eq!(llm_folder_info(&d.join("models/llm/Qwen3.5-9B")), (16, "qwen3_5".to_owned()));
        // (the files inside are listed as before: the index of a sharded checkpoint stands for it)
        assert!(dirs.list("llm").contains(&"Qwen3.5-9B/model.safetensors".to_owned()));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn expand_vars_as_python() {
        let path = std::env::var("PATH").unwrap();
        assert_eq!(expand_vars("$PATH/x", false), format!("{path}/x"));
        assert_eq!(expand_vars("${PATH}/x", true), format!("{path}/x"));
        assert_eq!(expand_vars("${KORAT_NO_SUCH_VAR}/x $KORAT_NO_SUCH_VAR", false), "${KORAT_NO_SUCH_VAR}/x $KORAT_NO_SUCH_VAR");
        // %VAR% on Windows only (ntpath.expandvars): unknown ones stay, %% is one %, a lone % is kept
        assert_eq!(expand_vars("%PATH%/x", false), "%PATH%/x");
        assert_eq!(expand_vars("%PATH%/x", true), format!("{path}/x"));
        assert_eq!(expand_vars("%KORAT_NO_SUCH_VAR%\\m", true), "%KORAT_NO_SUCH_VAR%\\m");
        assert_eq!(expand_vars("100%% a%b", true), "100% a%b");
    }

    #[test]
    fn comfyui_folders() {
        let d = tmp("cls");
        // two models folders (ComfyUI's layout, legacy names too) and an extra_model_paths.yaml
        let (a, b, x) = (d.join("a"), d.join("b"), d.join("x"));
        // a Qwen-Image DiT in unet/, a MOSS DiT two folders down, a Kandinsky ImageSR among the upscale models
        fake(&a.join("unet"), "qwen.safetensors", &[("model.diffusion_model.img_in.weight", "BF16", &[3072, 64]), ("model.diffusion_model.transformer_blocks.0.attn.to_q.weight", "BF16", &[3072, 3072]), ("model.diffusion_model.transformer_blocks.59.attn.to_q.weight", "BF16", &[3072, 3072])], serde_json::Value::Null);
        fake(&b.join("diffusion_models"), "mine/sub/moss.safetensors", &[("layers.0.norm1.weight", "BF16", &[4]), ("layers.31.proj.q.weight", "I8", &[3072, 3072]), ("shared_block_modulation.weight", "BF16", &[8, 8])], serde_json::Value::Null);
        fake(&a.join("upscale_models"), "ksr.safetensors", &[("a.xattn_bias_table", "BF16", &[2, 2]), ("b.time_embed_table", "BF16", &[2, 2])], serde_json::Value::Null);
        // a MOSS LoRA and the control LoRA, a Qwen3-VL text encoder in clip/, an SDXL checkpoint, a FLUX.2 VAE
        fake(&b.join("loras"), "edit.safetensors", &[("layers.0.proj.q.lora_A", "BF16", &[64, 3072]), ("layers.0.proj.q.lora_B", "BF16", &[3072, 64])], serde_json::Value::Null);
        fake(&x.join("my_loras"), "ctrl.safetensors", &[("layers.0.proj.q.lora_A.weight", "BF16", &[64, 3072]), ("video_embedder.weight", "BF16", &[3072, 384])], serde_json::Value::Null);
        fake(&a.join("clip"), "qwen3vl.safetensors", &[("model.language_model.embed_tokens.weight", "BF16", &[151936, 4096]), ("model.language_model.layers.0.self_attn.q_norm.weight", "BF16", &[128]), ("model.visual.deepstack_merger_list.0.norm.weight", "BF16", &[4096])], serde_json::Value::Null);
        fake(&a.join("diffusion_models"), "sdxl.safetensors", &[("conditioner.embedders.0.transformer.text_model.x.weight", "F16", &[768, 768])], serde_json::Value::Null);
        fake(&a.join("vae"), "x/flux2.safetensors", &[("bn.running_mean", "F32", &[128]), ("decoder.conv_in.weight", "F32", &[512, 32, 3, 3])], serde_json::Value::Null);
        // not a model file, a hidden folder, a file outside every kind folder, the same name in the second folder
        std::fs::write(a.join("vae/notes.txt"), "x").unwrap();
        fake(&a.join("loras/.cache"), "hidden.safetensors", &[("layers.0.proj.q.lora_A", "BF16", &[64, 3072])], serde_json::Value::Null);
        fake(&a, "loose.safetensors", &[("layers.0.proj.q.lora_A", "BF16", &[64, 3072])], serde_json::Value::Null);
        fake(&b.join("upscale_models"), "ksr.safetensors", &[("layers.0.proj.q.lora_A", "BF16", &[64, 3072])], serde_json::Value::Null);
        std::fs::write(d.join("extra_model_paths.yaml"), "mine:\n  base_path: x\n  loras: my_loras\nfirst:\n  base_path: b\n  is_default: true\n  unet: |\n    diffusion_models\n").unwrap();
        let dirs = ModelDirs::named(&["a".into(), format!("{}", b.display())], &d);
        assert_eq!(dirs.roots, [a.clone(), b.clone()], "relative to the home");
        assert_eq!(dirs.yaml, [d.join("extra_model_paths.yaml")]);
        // ComfyUI's folder order: yaml is_default first, the models folders (legacy names first), the other yaml ones
        assert_eq!(dirs.folders("unet"), [b.join("diffusion_models"), a.join("unet"), a.join("diffusion_models"), b.join("unet")]);
        assert_eq!(dirs.folders("loras"), [a.join("loras"), b.join("loras"), x.join("my_loras")]);
        // a loader lists every model file of its kind's folders, run or not, sorted
        assert_eq!(dirs.list("diffusion_models"), ["mine/sub/moss.safetensors", "qwen.safetensors", "sdxl.safetensors"]);
        assert_eq!(dirs.list("loras"), ["ctrl.safetensors", "edit.safetensors"]);
        assert_eq!(dirs.list("vae"), ["x/flux2.safetensors"]);
        assert_eq!(dirs.list("upscale_models"), ["ksr.safetensors"], "the first folder's");
        assert_eq!(dirs.entries("upscale_models")[0].1, a.join("upscale_models"));
        assert_eq!(dirs.list("text_encoders"), ["qwen3vl.safetensors"]);
        // what they are, from their headers
        let cat = catalog(&dirs);
        let get = |n: &str| cat.iter().find(|e| e.name == n).unwrap_or_else(|| panic!("{n} missing: {cat:?}"));
        let q = get("qwen.safetensors");
        assert_eq!((q.info.role, q.info.family, q.info.blocks, q.folder, q.info.format.as_str(), q.dir.as_path()), ("dit", "qwen", 60, "diffusion_models", "bf16", a.join("unet").as_path()));
        let m = get("mine/sub/moss.safetensors");
        assert_eq!((m.info.role, m.info.family, m.info.blocks), ("dit", "moss", 32));
        assert_eq!((get("ksr.safetensors").info.family, get("ksr.safetensors").folder), ("ksr", "upscale_models"));
        assert_eq!((get("edit.safetensors").info.role, get("edit.safetensors").info.family), ("lora", "moss"));
        assert_eq!(get("ctrl.safetensors").info.kind, "control");
        assert_eq!((get("qwen3vl.safetensors").info.role, get("qwen3vl.safetensors").info.family), ("te", "qwen"));
        assert!(cat.iter().all(|e| !e.name.contains("sdxl")), "files this engine does not run: not in the catalog");
        // resolving: within the kind's folders (a diffusion model also among the upscale models), absolute
        assert_eq!(dirs.resolve("diffusion_models", "mine/sub/moss.safetensors"), Some(b.join("diffusion_models/mine/sub/moss.safetensors")));
        assert_eq!(dirs.resolve("unet", "qwen.safetensors"), Some(a.join("unet/qwen.safetensors")));
        assert_eq!(dirs.resolve("diffusion_models", "ksr.safetensors"), Some(a.join("upscale_models/ksr.safetensors")));
        assert_eq!(dirs.resolve("loras", "ctrl.safetensors"), Some(x.join("my_loras/ctrl.safetensors")));
        assert!(dirs.resolve("loras", "loose.safetensors").is_none(), "not in a loras folder");
        assert!(dirs.resolve("loras", "../loras/edit.safetensors").is_none());
        assert_eq!(dirs.resolve("vae", &a.join("vae/x/flux2.safetensors").display().to_string()), Some(a.join("vae/x/flux2.safetensors")));
        // none named: the home's models/
        assert_eq!(ModelDirs::named(&[" ".into()], &d).roots, [d.join("models")]);
        // a running instance given other folders (ctl set): a list or commas, each must be there
        let set = |v: serde_json::Value| crate::admin::edit(crate::instance::Instance::default(), &serde_json::json!({ "model_paths": v }));
        let a_b = format!("{}, {}", a.display(), b.display());
        assert_eq!(set(serde_json::json!(a_b)).unwrap().model_paths, [a.display().to_string(), b.display().to_string()]);
        assert_eq!(set(serde_json::json!([a.display().to_string()])).unwrap().dirs().roots, [a.clone()]);
        assert!(set(serde_json::json!("")).unwrap().model_paths.is_empty());
        assert!(set(serde_json::json!(d.join("nope").display().to_string())).unwrap_err().to_string().contains("is not on this machine"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn extra_model_paths_yaml() {
        let text = "comfyui:\n    base_path: /data/ComfyUI/\n    is_default: true\n    checkpoints: models/checkpoints/\n    clip: models/clip/\n    unet: |\n        models/unet\n        models/diffusion_models\n    loras: \"models/loras\"  # mine\nother:\n    base_path: ~/x\n    vae: v\n";
        let got = parse_extra_paths(text, Path::new("/etc"));
        let home = crate::home::user_home();
        assert_eq!(got, vec![
            ("text_encoders", PathBuf::from("/data/ComfyUI/models/clip/"), true),
            ("diffusion_models", PathBuf::from("/data/ComfyUI/models/unet"), true),
            ("diffusion_models", PathBuf::from("/data/ComfyUI/models/diffusion_models"), true),
            ("loras", PathBuf::from("/data/ComfyUI/models/loras"), true),
            ("vae", home.join("x/v"), false),
        ]);
    }

    #[test]
    fn ideogram_sharded_checkpoints() {
        let d = tmp("ideo");
        let dm = d.join("models/diffusion_models/Ideogram-4.6-dev-nf4");
        // a sharded nf4 transformer: one catalog entry (its index), the shards not listed
        fake(&dm, "s-00001-of-00002.safetensors", &[("llm_cond_norm.weight", "BF16", &[53248]), ("embed_image_indicator.weight", "BF16", &[2, 4608]),
            ("layers.0.feed_forward.w1.weight", "U8", &[28311552, 1]), ("layers.0.feed_forward.w1.weight.quant_state.bitsandbytes__nf4", "U8", &[83])],
            serde_json::Value::Null);
        fake(&dm, "s-00002-of-00002.safetensors", &[("layers.33.feed_forward.w1.weight", "U8", &[28311552, 1])], serde_json::Value::Null);
        std::fs::write(dm.join("t.safetensors.index.json"), serde_json::json!({"metadata": {}, "weight_map": {
            "llm_cond_norm.weight": "s-00001-of-00002.safetensors", "embed_image_indicator.weight": "s-00001-of-00002.safetensors",
            "layers.0.feed_forward.w1.weight": "s-00001-of-00002.safetensors",
            "layers.0.feed_forward.w1.weight.quant_state.bitsandbytes__nf4": "s-00001-of-00002.safetensors",
            "layers.33.feed_forward.w1.weight": "s-00002-of-00002.safetensors"}}).to_string()).unwrap();
        // the Ideogram text encoder layout (language_model. + visual.), a LoRA
        fake(&d.join("models/text_encoders"), "ideo_te.safetensors", &[("language_model.embed_tokens.weight", "BF16", &[151936, 4096]),
            ("language_model.layers.0.self_attn.q_norm.weight", "BF16", &[128]), ("visual.deepstack_merger_list.0.norm.weight", "BF16", &[4096])],
            serde_json::Value::Null);
        fake(&d.join("models/loras"), "ideo_lora.safetensors", &[("diffusion_model.layers.0.attention.qkv.lora_A.weight", "BF16", &[16, 4608])],
            serde_json::Value::Null);
        let dirs = ModelDirs { roots: vec![d.join("models")], yaml: vec![] };
        let cat = catalog(&dirs);
        let names: Vec<&str> = cat.iter().map(|e| e.name.as_str()).collect();
        assert!(!names.iter().any(|n| n.contains("-of-")), "shards listed: {names:?}");
        let ix = cat.iter().find(|e| e.name.ends_with("t.safetensors.index.json")).expect("index listed");
        assert_eq!((ix.info.role, ix.info.family, ix.info.blocks, ix.info.format.as_str()), ("dit", "ideogram", 34, "nf4"));
        assert!(ix.bytes > 0);
        let te = cat.iter().find(|e| e.name.ends_with("ideo_te.safetensors")).unwrap();
        assert_eq!((te.info.role, te.info.family), ("te", "qwen"));
        assert!(te_fits("ideogram", &te_caps(&dirs.resolve("text_encoders", "ideo_te.safetensors").unwrap())));
        assert_eq!(cat.iter().find(|e| e.name.ends_with("ideo_lora.safetensors")).unwrap().info.family, "ideogram");
        assert_eq!(vae_family_for("ideogram"), "moss");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// GGUF metadata values for [`fake_gguf`].
    enum Kv {
        S(&'static str),
        U32(u32),
        F32(f32),
        Strs(Vec<String>),
        Bools(Vec<bool>),
        I32s(Vec<i32>),
    }

    /// A GGUF v3 file with this metadata and these tensors (name, ggml dims, ggml type); the data is a hole of the
    /// right size (sparse: tiny on disk).
    fn fake_gguf(dir: &Path, name: &str, kv: &[(&str, Kv)], tensors: &[(&str, &[u64], u32)]) -> PathBuf {
        fn s(b: &mut Vec<u8>, t: &str) {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            s(&mut b, k);
            match v {
                Kv::S(x) => {
                    b.extend(8u32.to_le_bytes());
                    s(&mut b, x);
                }
                Kv::U32(x) => {
                    b.extend(4u32.to_le_bytes());
                    b.extend(x.to_le_bytes());
                }
                Kv::F32(x) => {
                    b.extend(6u32.to_le_bytes());
                    b.extend(x.to_le_bytes());
                }
                Kv::Strs(xs) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(8u32.to_le_bytes());
                    b.extend((xs.len() as u64).to_le_bytes());
                    for x in xs {
                        s(&mut b, x);
                    }
                }
                Kv::Bools(xs) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(7u32.to_le_bytes());
                    b.extend((xs.len() as u64).to_le_bytes());
                    b.extend(xs.iter().map(|x| *x as u8));
                }
                Kv::I32s(xs) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(5u32.to_le_bytes());
                    b.extend((xs.len() as u64).to_le_bytes());
                    for x in xs {
                        b.extend(x.to_le_bytes());
                    }
                }
            }
        }
        let mut off = 0u64;
        for (n, dims, ty) in tensors {
            s(&mut b, n);
            b.extend((dims.len() as u32).to_le_bytes());
            for x in *dims {
                b.extend(x.to_le_bytes());
            }
            b.extend(ty.to_le_bytes());
            b.extend(off.to_le_bytes());
            let (_, blk, size) = ggml_type(*ty).unwrap();
            off += (dims.iter().product::<u64>() / blk * size).div_ceil(32) * 32;
        }
        let data_at = (b.len() as u64).div_ceil(32) * 32;
        let p = dir.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, &b).unwrap();
        std::fs::File::options().write(true).open(&p).unwrap().set_len(data_at + off).unwrap();
        p
    }

    /// A small Qwen3.5-layout LLM: 3 blocks, the last one multi-token prediction, mixed low-bit types.
    fn fake_qwen35(dir: &Path, name: &str, hidden: u32, vocab: &[String]) -> PathBuf {
        let n = vocab.len() as u64;
        let h = hidden as u64;
        fake_gguf(dir, name, &[
            ("general.architecture", Kv::S("qwen35")), ("general.type", Kv::S("model")),
            ("qwen35.block_count", Kv::U32(3)), ("qwen35.embedding_length", Kv::U32(hidden)), ("qwen35.nextn_predict_layers", Kv::U32(1)),
            ("qwen35.rope.dimension_sections", Kv::I32s(vec![11, 11, 10, 0])), ("qwen35.rope.freq_base", Kv::F32(1e7)),
            ("tokenizer.ggml.model", Kv::S("gpt2")), ("tokenizer.ggml.tokens", Kv::Strs(vocab.to_vec())),
            ("general.file_type", Kv::U32(26)),
        ], &[
            ("token_embd.weight", &[h, n], 22),          // IQ2_S
            ("output.weight", &[h, n], 12),              // Q4_K
            ("output_norm.weight", &[h], 0),
            ("blk.0.attn_qkv.weight", &[h, 2 * h], 21),  // IQ3_S
            ("blk.0.attn_norm.weight", &[h], 0),
            ("blk.1.ffn_down.weight", &[2 * h, h], 23),  // IQ4_XS
            ("blk.1.ssm_beta.weight", &[h, 48], 30),     // BF16
            ("blk.2.nextn.eh_proj.weight", &[2 * h, h], 8),
            ("blk.2.attn_norm.weight", &[h], 0),
        ])
    }

    fn vocab(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("t{i}")).collect()
    }

    #[test]
    fn gguf_header() {
        let d = tmp("gguf");
        let p = fake_qwen35(&d, "q.gguf", 256, &vocab(1000));
        assert!(is_gguf(&p));
        let g = read_gguf(&p, &[]).unwrap();
        assert_eq!((g.version, g.str("general.architecture"), g.uint("qwen35.block_count")), (3, "qwen35", Some(3)));
        // the long tokenizer array is skipped (its length kept), short ones are read
        assert!(g.kv.get("tokenizer.ggml.tokens").is_none());
        assert_eq!(g.arrays["tokenizer.ggml.tokens"], (8, 1000));
        assert_eq!(g.kv["qwen35.rope.dimension_sections"], serde_json::json!([11, 11, 10, 0]));
        assert!((g.kv["qwen35.rope.freq_base"].as_f64().unwrap() - 1e7).abs() < 1.0);
        let t = g.tensor("blk.1.ffn_down.weight").unwrap();
        assert_eq!((t.shape(), t.type_name(), t.bytes()), (vec![256, 512], "IQ4_XS".to_string(), 512 * 136));
        assert_eq!(g.tensor("output.weight").unwrap().bytes(), 1000 * 144);
        assert_eq!(g.data_at % 32, 0);
        assert_eq!(std::fs::metadata(&p).unwrap().len(), g.data_end().div_ceil(32) * 32);
        assert_eq!(gguf_tokens(&p).unwrap(), vocab(1000));
        assert_eq!(gguf_format(&g), "gguf IQ3_S mix");
        // without general.file_type: the quantised type with the most bytes
        let mut g2 = (*gguf(&p).unwrap()).clone();
        g2.kv.remove("general.file_type");
        assert_eq!(gguf_format(&g2), "gguf Q4_K mix");
        // text-encoder caps: GPU bytes without token_embd and the MTP block 2
        let c = te_caps(&p);
        assert!(c.gguf && c.qwen35 && !c.qwen3vl && c.lm_head && !c.vision);
        assert_eq!(c.hidden, 256);
        assert_eq!(c.gpu_bytes, 1000 * 144 + 256 * 4 + 512 * 110 + 256 * 4 + 512 * 136 + 256 * 48 * 2);
        assert_eq!(te_family(&c), "", "a 256-wide Qwen3.5 serves no diffusion family");
        assert!(te_fits("moss", &TeCaps { hidden: 4096, ..c }), "a GGUF Qwen3.5-9B is MOSS-Image's text encoder");
        // not GGUF / cut short
        assert!(read_gguf(&fake(&d, "x.safetensors", &[("a", "BF16", &[2])], serde_json::Value::Null), &[]).is_none());
        std::fs::copy(&p, d.join("cut.gguf")).unwrap();
        std::fs::File::options().write(true).open(d.join("cut.gguf")).unwrap().set_len(g.data_at + 1000).unwrap();
        assert!(classify(&d.join("cut.gguf")).what.starts_with("incomplete GGUF file"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gguf_catalog_and_deployment() {
        let d = tmp("ggcat");
        let llm = d.join("models/llm");
        let q = fake_qwen35(&llm, "Qwen3.8-27B-IQ3_S.gguf", 256, &vocab(300));
        let mmproj = |name: &str, dim: u32, deepstack: bool| {
            fake_gguf(&llm, name, &[
                ("general.architecture", Kv::S("clip")), ("general.type", Kv::S("mmproj")), ("general.file_type", Kv::U32(32)),
                ("clip.projector_type", Kv::S("qwen3vl_merger")), ("clip.vision.projection_dim", Kv::U32(dim)),
                ("clip.vision.is_deepstack_layers", Kv::Bools(vec![false, deepstack, false])),
            ], &[("v.blk.0.attn_qkv.weight", &[64, 192], 30), ("v.blk.0.ln1.weight", &[64], 0), ("mm.0.weight", &[256, 256], 30)])
        };
        let good = mmproj("qwen3.8-27B-mmproj-BF16.gguf", 256, false);
        mmproj("other-mmproj.gguf", 128, false);
        mmproj("qwen3vl-deepstack-mmproj.gguf", 256, true);
        // another architecture, a Qwen3-VL LLM without an mmproj, ComfyUI-GGUF diffusion models
        fake_gguf(&llm, "llama.gguf", &[("general.architecture", Kv::S("llama")), ("llama.embedding_length", Kv::U32(256))],
                  &[("token_embd.weight", &[256, 300], 8), ("blk.0.attn_q.weight", &[256, 256], 12)]);
        // (no embedding_length: the hidden size from the token embedding's shape)
        let vl = fake_gguf(&d.join("models/text_encoders"), "qwen3vl-8b-Q4_K_M.gguf",
                  &[("general.architecture", Kv::S("qwen3vl")), ("qwen3vl.block_count", Kv::U32(1)), ("general.file_type", Kv::U32(15))],
                  &[("token_embd.weight", &[256, 300], 12), ("blk.0.attn_q.weight", &[256, 256], 12), ("blk.0.ffn_down.weight", &[256, 256], 14)]);
        fake_gguf(&d.join("models/unet"), "qwen-image-Q4_K.gguf", &[("general.architecture", Kv::S("qwen_image"))], &[
            ("img_in.weight", &[64, 3072], 8),
            ("transformer_blocks.0.attn.to_q.weight", &[3072, 3072], 12),
            ("transformer_blocks.59.attn.to_q.weight", &[3072, 3072], 14),
        ]);
        fake_gguf(&d.join("models/vae"), "vae-f16.gguf", &[("general.architecture", Kv::S("pig"))], &[
            ("conv1.weight", &[1, 1, 1, 32, 32], 1),
            ("encoder.downsamples.0.residual.0.gamma", &[1, 1, 1, 96], 0),
        ]);
        // gguf-org: a Qwen3-VL-4B text encoder under its Hugging Face names, vision tower included
        fake_gguf(&d.join("models/text_encoders"), "qwen3vl_4b-iq4_xs.gguf", &[("general.architecture", Kv::S("pig"))], &[
            ("model.language_model.embed_tokens.weight", &[2560, 1000], 30),
            ("model.language_model.layers.0.self_attn.q_norm.weight", &[128], 0),
            ("model.language_model.layers.0.self_attn.q_proj.weight", &[2560, 1024], 23),
            ("model.language_model.layers.0.mlp.down_proj.weight", &[1024, 2560], 23),
            ("model.visual.patch_embed.proj.weight", &[16, 16, 2, 3, 64], 30),
            ("model.visual.deepstack_merger_list.0.norm.weight", &[256], 0),
        ]);
        fake_gguf(&d.join("models/loras"), "krea-lora.gguf", &[], &[
            ("diffusion_model.blocks.0.attn.wq.lora_A.weight", &[3072, 16], 1),
            ("diffusion_model.blocks.0.attn.wq.lora_B.weight", &[16, 3072], 1),
        ]);
        fake_gguf(&d.join("models/unet"), "flux1-dev-Q8_0.gguf", &[("general.architecture", Kv::S("flux"))], &[
            ("double_blocks.0.img_attn.qkv.weight", &[3072, 9216], 8),
            ("single_blocks.0.linear1.weight", &[3072, 21504], 8),
        ]);
        let dirs = ModelDirs { roots: vec![d.join("models")], yaml: vec![] };
        let cat = catalog(&dirs);
        let get = |n: &str| cat.iter().find(|e| Path::new(&e.name).file_name() == Some(std::ffi::OsStr::new(n))).unwrap_or_else(|| panic!("{n} missing: {cat:#?}"));
        // (files this engine does not run are not in the catalog: their headers as read)
        let raw = |n: &str| {
            assert!(!cat.iter().any(|e| e.name.ends_with(n)), "{n} listed");
            Entry { name: n.into(), folder: "", dir: PathBuf::new(), bytes: 0, info: classify(&dirs.resolve("", n).unwrap()) }
        };
        let e = get("Qwen3.8-27B-IQ3_S.gguf");
        assert_eq!((e.info.role, e.info.family, e.info.pe, e.folder, e.info.format.as_str()), ("te", "", true, "llm", "gguf IQ3_S mix"));
        assert_eq!(e.info.mmproj.as_deref(), Some(good.as_path()), "the mmproj of the LLM's width and kind");
        let gd = e.info.gguf.as_ref().unwrap();
        assert_eq!((gd.arch.as_str(), gd.file_type.as_str(), gd.blocks, gd.mtp_blocks, gd.hidden), ("qwen35", "IQ3_S", 3, 1, 256));
        assert_eq!((gd.types["F32"], gd.types["IQ3_S"], gd.types["IQ2_S"]), (3, 1, 1));
        let j = serde_json::to_value(e).unwrap();
        assert_eq!(j["gguf"]["types"]["Q4_K"], 1);
        assert_eq!(j["mmproj"], serde_json::json!(good));
        let m = raw("qwen3.8-27B-mmproj-BF16.gguf");
        assert_eq!((m.info.role, m.info.format.as_str()), ("", "gguf bf16"));
        assert!(m.info.what.starts_with("vision projector (mmproj, qwen3vl_merger) of a GGUF LLM with hidden size 256"), "{}", m.info.what);
        let l = raw("llama.gguf");
        assert_eq!((l.info.role, l.info.pe), ("", false));
        assert!(l.info.what.starts_with("llama language model (GGUF)"), "{}", l.info.what);
        let v = get("qwen3vl-8b-Q4_K_M.gguf");
        assert_eq!((v.info.role, v.info.pe, v.info.format.as_str(), v.info.mmproj.is_none()), ("te", true, "gguf Q4_K_M mix", true));
        let c = te_caps(&vl);
        assert_eq!((c.qwen3vl, c.lm_head, c.hidden, c.gpu_bytes), (true, true, 256, 300 * 144 + 256 * 144 + 256 * 210), "tied: the embedding is the lm_head");
        let qi = get("qwen-image-Q4_K.gguf");
        assert_eq!((qi.info.role, qi.info.family, qi.info.blocks, qi.folder), ("dit", "qwen", 60, "diffusion_models"));
        assert!(qi.info.what.is_empty(), "{}", qi.info.what);
        assert_eq!(qi.info.format, "gguf Q6_K mix", "named after the type holding the most bytes");
        assert!(raw("flux1-dev-Q8_0.gguf").info.what.starts_with("FLUX-style DiT (GGUF, flux)"));
        assert_eq!(raw("flux1-dev-Q8_0.gguf").info.role, "");
        assert_eq!((v.info.family, get("vae-f16.gguf").info.role, get("vae-f16.gguf").info.family), ("qwen", "vae", "qwen"));
        let hf = get("qwen3vl_4b-iq4_xs.gguf");
        assert_eq!((hf.info.role, hf.info.family, hf.info.pe, hf.info.mmproj.is_none()), ("te", "krea", false, true));
        let hc = te_caps(&d.join("models/text_encoders/qwen3vl_4b-iq4_xs.gguf"));
        assert!(hc.gguf && hc.qwen3vl && hc.vision && hc.hidden == 2560, "{hc:?}");
        assert_eq!(hc.gpu_bytes, 2560 / 256 * 136 * 1024 + 1024 / 256 * 136 * 2560, "the decoder layers as stored");
        let lo = get("krea-lora.gguf");
        assert_eq!((lo.info.role, lo.info.family), ("lora", "krea"));
        assert_eq!(raw("flux1-dev-Q8_0.gguf").info.format, "gguf Q8_0");
        // the prompt enhancer: found in llm by name, with its mmproj; text only without one; other LLMs refused
        let pe = crate::instance::resolve_pe(&dirs, "Qwen3.8-27B-IQ3_S.gguf").unwrap();
        assert!(pe.gguf && pe.qwen35 && pe.vision);
        assert_eq!(pe.mmproj.as_deref(), Some(good.as_path()));
        assert_eq!(pe.path, q);
        let pe = crate::instance::resolve_pe(&dirs, "qwen3vl-8b-Q4_K_M.gguf").unwrap();
        assert!(pe.gguf && !pe.qwen35 && !pe.vision && pe.mmproj.is_none());
        let err = format!("{:#}", crate::instance::resolve_pe(&dirs, "llama.gguf").unwrap_err());
        assert!(err.contains("llama language model (GGUF)"), "{err}");
        // a model set of GGUF files: DiT, text encoder (llama.cpp layout) and VAE
        let mut dep = crate::instance::Instance { model_dirs: Some(dirs.clone()), ..Default::default() };
        dep.task.kind = "text-to-image".into();
        dep.models.dit = "qwen-image-Q4_K.gguf".into();
        dep.models.te = "qwen3vl-8b-Q4_K_M.gguf".into();
        dep.models.vae = "vae-f16.gguf".into();
        let r = crate::instance::resolve(&dep).unwrap();
        assert_eq!((r.family, r.blocks, r.te.as_path()), ("qwen", 60, vl.as_path()));
        // an edit shows images to the text encoder: a llama.cpp GGUF without its mmproj can't see them
        dep.task.kind = "image-edit".into();
        let err = crate::instance::resolve(&dep).unwrap_err().to_string();
        assert!(err.contains("has no vision tower for image-edit"), "{err}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The box's real files (skipped where they are not): `cargo test real_gguf -- --nocapture` prints their catalog
    /// entries and checks the LLM's vocabulary against the Qwen3.5 tokenizer.
    #[test]
    fn real_gguf_files() {
        let dir = crate::home::user_home().join("ComfyUI-Shared/models/llm");
        let llm = dir.join("RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ3_S-mtp.gguf");
        let mmproj = dir.join("qwem-3.8-27B-mmproj-BF16.gguf");
        if !llm.is_file() || !mmproj.is_file() {
            eprintln!("real_gguf_files: skipped ({} not here)", dir.display());
            return;
        }
        let dirs = ModelDirs { roots: vec![dir.parent().unwrap().to_path_buf()], yaml: vec![] };
        let t0 = std::time::Instant::now();
        let cat = catalog(&dirs);
        println!("catalog of {} in {:.1} ms (headers read cold)", dir.display(), t0.elapsed().as_secs_f64() * 1e3);
        for e in &cat {
            println!("{}", serde_json::to_string_pretty(e).unwrap());
        }
        let e = cat.iter().find(|e| e.name == "RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ3_S-mtp.gguf").unwrap();
        assert_eq!((e.info.role, e.info.family, e.info.pe, e.info.format.as_str()), ("te", "", true, "gguf IQ3_S mix"));
        assert_eq!(e.info.mmproj.as_deref(), Some(mmproj.as_path()));
        let c = te_caps(&llm);
        println!("te_caps {}", serde_json::to_string(&c).unwrap());
        assert!(c.qwen35 && c.lm_head && c.gguf && c.vision && c.hidden == 5120);
        let g = gguf(&llm).unwrap();
        assert_eq!(g.str("general.architecture"), "qwen35");
        // (the writer pads every tensor to the alignment, the last one too)
        let ends = |p: &Path, g: &Gguf| std::fs::metadata(p).unwrap().len().checked_sub(g.data_end()).is_some_and(|pad| pad < 32);
        assert!(ends(&llm, &g), "the data ends at the file's end");
        let m = gguf(&mmproj).unwrap();
        println!("mmproj deepstack layers: {}", m.kv["clip.vision.is_deepstack_layers"]);
        assert!(ends(&mmproj, &m));
        // the vocabulary against the Qwen3.5 tokenizer the backend encodes with
        let tok = crate::home::default_data_dir().join("qwen35_tokenizer.json");
        if !tok.is_file() {
            eprintln!("real_gguf_files: no {} to compare the vocabulary with", tok.display());
            return;
        }
        let t0 = std::time::Instant::now();
        let tokens = gguf_tokens(&llm).unwrap();
        println!("{} tokens read in {:.1} ms", tokens.len(), t0.elapsed().as_secs_f64() * 1e3);
        let p = crate::prompt::Prompter::load(&tok).unwrap();
        p.check_vocab(&tokens).unwrap();
        let eos = g.uint("tokenizer.ggml.eos_token_id").unwrap() as u32;
        println!("vocabulary = {} (+ {} pad rows); eos {eos} {:?}, backend stop ids {:?}", tok.display(),
                 tokens.iter().filter(|t| t.starts_with("[PAD")).count(), tokens[eos as usize], p.stop_ids);
        assert!(p.stop_ids.contains(&eos));
        assert!(p.check_vocab(&tokens[..1000]).is_err() && p.check_vocab(&[tokens.clone(), vec!["x".into()]].concat()).is_err());
        // an instance serving the box's models with this prompt enhancer (its vocabulary checked on the way)
        let mut dep = crate::instance::Instance { name: "gguf-test".into(), ..Default::default() };
        let mut dirs = ModelDirs::default();
        dirs.roots.push(dir.parent().unwrap().to_path_buf());
        dep.model_dirs = Some(dirs);
        if let Err(e) = crate::home::fill_models(&mut dep, None) {
            eprintln!("real_gguf_files: no complete model set ({e:#})");
            return;
        }
        dep.pe = Some(crate::instance::PeCfg { model: llm.file_name().unwrap().to_string_lossy().into_owned() });
        let a = crate::state::Active::new(dep).unwrap();
        let pe = a.res.pe.as_ref().unwrap();
        assert!(pe.gguf && pe.qwen35 && pe.vision && pe.mmproj.as_deref() == Some(mmproj.as_path()));
        println!("instance {} / {}: pe {}", a.res.family, a.inst.models.dit, a.describe()["pe"]);
    }
}
