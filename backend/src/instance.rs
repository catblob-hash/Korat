//! An instance: one korat-serve process on one GPU, set up by a TOML file that says how the process runs (addresses,
//! GPU, engine, mode) and nothing about models. Its requests come in two layers that share one ordered queue
//! (queue.rs):
//!
//! - the local interface (`studio`, a loopback address only, reached over an ssh tunnel; and the admin socket):
//!   switching to a setup (task, models, LoRAs, prompt enhancer), plus everything the inference API does;
//! - the inference API (`listen`, optional, and on the loopback address too): generations and prompt enhancement, run
//!   on the setup the queue last switched to.
//!
//! What is loaded is the queue's state at run time, never configuration. Model files come from the instance's model
//! directories (`model_paths`; none: $KORAT_HOME/models), each read whole and its files told apart by their headers
//! (models.rs).

use crate::models::{self, ModelDirs};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// single: one request at a time, LoRAs merged into 16-bit weights where possible (lowest latency; changing the LoRA
/// choice reloads the DiT). concurrent: up to `max_active` requests sample at once and their denoising steps run
/// as stacked batches; LoRAs stay runtime branches so every request picks its own without reloading.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Single,
    Concurrent,
}

/// Built-in prompt enhancer (a Qwen3-VL / Qwen3.5 LLM with lm_head run by the engine: safetensors, or a llama.cpp GGUF
/// with its mixed low-bit tensors and the mmproj next to it for images), optional.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct PeCfg {
    /// file in text_encoders / llm (or any model folder) or an absolute path
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Instance {
    /// the instance's name (default: the config file's stem): the `model` field of inference requests
    pub name: String,
    /// The instance runs the same queue and plugins, with no external model engine.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub no_engine: bool,
    /// the inference API's address ("" = none: the instance is used through its studio interface only)
    pub listen: String,
    /// the studio interface's address: loopback only ("" = none)
    pub studio: String,
    /// GPU index (AMD on Linux: HIP_VISIBLE_DEVICES of the engine; Windows, NVIDIA: KORAT_DEVICE, the index among the GPUs its
    /// module supports); -1 = the engine picks the first matching GPU
    pub device: i32,
    /// korat-engine (empty: the version's trunk engine, on the kernel library for this machine's GPU, see home::engine_module)
    pub engine: PathBuf,
    /// tokenizers (qwen3vl_tokenizer.json, qwen35_tokenizer.json, t5_tokenizer.json) live here (empty: home::default_data_dir)
    pub data_dir: PathBuf,
    /// the model directories, each read whole (sub-folders included, files told apart by their headers): `~` and
    /// $VARS expanded, relative ones under $KORAT_HOME (none: $KORAT_HOME/models). Where models are looked for, not
    /// which are loaded (the queue switches those).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub model_paths: Vec<String>,
    /// local admin socket (default $XDG_RUNTIME_DIR/korat/<name>.sock; Windows: a named pipe, default
    /// \\.\pipe\korat-<name>); only the machine's user can reach it
    pub admin_socket: Option<PathBuf>,
    /// optional bearer token required by the public API
    pub api_key: String,
    pub mode: Mode,
    /// concurrent mode: requests sampling at once
    pub max_active: u32,
    /// concurrent mode: activation rows of one stacked DiT pass (bounds the batch's working memory)
    pub max_batch_rows: u32,
    /// requests waiting beyond this are refused (429)
    pub max_queue: u32,
    // ---- a setup's (a switch puts them in a copy of the settings; never read from or written to the file)
    #[serde(skip)]
    pub task: TaskCfg,
    #[serde(skip)]
    pub models: ModelSet,
    #[serde(skip)]
    pub pe: Option<PeCfg>,
    /// run-time defaults for requests that leave fields out (none: the family's own)
    #[serde(skip)]
    pub defaults: serde_json::Map<String, Value>,
    /// the model directories as taken for a whole check, or a test's (none: `model_paths`)
    #[serde(skip)]
    pub model_dirs: Option<ModelDirs>,
    /// The options it starts with (args.rs), as they are written; and as they are, with the command line's.
    pub args: Vec<String>,
    #[serde(skip)]
    pub options: crate::args::Args,
}

impl Default for Instance {
    fn default() -> Self {
        Self {
            name: String::new(),
            no_engine: false,
            listen: String::new(),
            studio: String::new(),
            device: 0,
            engine: PathBuf::new(),
            data_dir: PathBuf::new(),
            model_paths: Vec::new(),
            admin_socket: None,
            api_key: String::new(),
            mode: Mode::Single,
            max_active: 4,
            max_batch_rows: 24576,
            max_queue: 64,
            task: TaskCfg::default(),
            models: ModelSet::default(),
            pe: None,
            defaults: serde_json::Map::new(),
            model_dirs: None,
            args: Vec::new(),
            options: Default::default(),
        }
    }
}

impl Instance {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut d: Instance = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        // (a file of before: its model set is ignored, the queue switches models)
        if let Ok(toml::Value::Table(t)) = toml::from_str::<toml::Value>(&text) {
            let old: Vec<&str> = ["task", "models", "pe", "defaults", "model_dirs"].into_iter().filter(|k| t.contains_key(*k)).collect();
            if !old.is_empty() {
                tracing::warn!("{}: {} ignored (models are switched at run time, not set in the instance file)", path.display(), old.join(", "));
            }
        }
        if d.name.is_empty() {
            d.name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "korat".into());
        }
        Ok(d)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, toml::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// The model directories.
    pub fn dirs(&self) -> ModelDirs {
        self.model_dirs.clone().unwrap_or_else(|| {
            let mut d = ModelDirs::named(&[&self.model_paths[..], &self.options.models].concat(), &crate::home::home());
            d.yaml.extend(self.options.model_paths.iter().cloned());
            d
        })
    }

    /// The options it was started with, over what its file says.
    pub fn start_with(&mut self, o: crate::args::Args) {
        if let Some(p) = o.port {
            self.studio = format!("127.0.0.1:{p}");
        }
        if let Some(l) = &o.listen {
            self.listen = l.clone();
        }
        if let Some(d) = o.device {
            self.device = d;
        }
        self.options = o;
    }

    pub fn prepare_plugins(&self) -> Result<()> {
        if self.no_engine {
            crate::kernels::without_engine();
        } else {
            anyhow::ensure!(cfg!(feature = "engine"), "this instance needs a backend with an engine");
            crate::kernels::of_engine(&self.engine_spec());
        }
        crate::plugins::instance_at(crate::home::plugins_of(self))
    }

    pub fn engine_spec(&self) -> crate::engine::EngineSpec {
        if self.no_engine {
            return crate::engine::EngineSpec::default();
        }
        let concurrent = self.mode == Mode::Concurrent;
        // (Unix: the module's and the trunk's lib/ on LD_LIBRARY_PATH; Windows: the trunk's lib\ on PATH and the
        // module's lib\ in KORAT_GPU_MODULE, where the engine loads korat-gpu.dll from)
        #[cfg(unix)]
        let (libs, gpu_module) = (self.engine_libs(), None);
        #[cfg(windows)]
        let (libs, gpu_module) = (self.trunk_lib().into_iter().collect(), self.module_lib());
        crate::engine::EngineSpec {
            path: self.engine_path(),
            libs,
            gpu_module,
            device: self.device,
            configure: json!({
                "max_active": if concurrent { self.max_active } else { 1 },
                "lora_mode": if concurrent { "dynamic" } else { "merge" },
                "max_batch_rows": self.max_batch_rows,
            }),
        }
    }

    pub fn admin_socket(&self) -> PathBuf {
        self.admin_socket.clone().unwrap_or_else(|| default_socket(&self.name))
    }
    pub fn engine_path(&self) -> PathBuf {
        if self.engine.as_os_str().is_empty() { crate::home::default_engine() } else { self.engine.clone() }
    }
    /// The libraries the engine loads first: the lib/ of the kernel library for this machine's GPU (with the GPU runtime it
    /// was built against; checked when the backend starts, see home::engine_module), then the trunk's lib/ next to the
    /// engine (its C++ runtime).
    #[cfg(unix)]
    pub fn engine_libs(&self) -> Vec<PathBuf> {
        let mut libs = Vec::new();
        libs.extend(self.module_lib());
        libs.extend(self.trunk_lib());
        libs
    }
    /// The lib/ of the kernel library for this machine's GPU (None: the engine needs none).
    fn module_lib(&self) -> Option<PathBuf> {
        crate::home::engine_module(None, !self.engine.as_os_str().is_empty(), crate::home::wanted_module().as_deref()).ok().flatten().map(|(_, lib)| lib)
    }
    /// The trunk's lib/ next to the engine, when there is one.
    fn trunk_lib(&self) -> Option<PathBuf> {
        self.engine_path().parent().map(|d| d.join("lib")).filter(|l| l.is_dir())
    }
    pub fn data_path(&self) -> PathBuf {
        if self.data_dir.as_os_str().is_empty() { crate::home::default_data_dir() } else { self.data_dir.clone() }
    }
    pub fn tokenizer_qwen3vl(&self) -> PathBuf {
        self.data_path().join("qwen3vl_tokenizer.json")
    }
    pub fn tokenizer_qwen35(&self) -> PathBuf {
        self.data_path().join("qwen35_tokenizer.json")
    }
    #[cfg(unix)]
    fn scratch_base(&self) -> PathBuf {
        use std::os::unix::fs::MetadataExt;
        let shm = PathBuf::from("/dev/shm");
        if !shm.is_dir() {
            let base = if self.no_engine { crate::home::home() } else { self.data_path() };
            return base.join("tmp").join(&self.name);
        }
        // (another user of the machine may run an instance of the same name)
        let (me, dir) = (unsafe { libc::geteuid() }, shm.join(format!("korat-serve-{}", self.name)));
        if std::fs::symlink_metadata(&dir).is_ok_and(|m| m.uid() != me) { shm.join(format!("korat-serve-{}-{me}", self.name)) } else { dir }
    }
    /// (Windows: the user's temp folder)
    #[cfg(windows)]
    fn scratch_base(&self) -> PathBuf {
        std::env::temp_dir().join(format!("korat-serve-{}", self.name))
    }

    /// The folder of this process's jobs' files. (Its own: what a process that was killed left is told apart by it.)
    pub fn scratch(&self) -> PathBuf {
        self.scratch_base().join(std::process::id().to_string())
    }

    /// Makes that folder, for this user alone (people's pictures lie there, in /dev/shm beside everybody's), and takes away those of processes that are gone:
    /// the frames of a job can be gigabytes, and /dev/shm is memory.
    pub fn open_scratch(&self) -> Result<()> {
        let base = self.scratch_base();
        std::fs::create_dir_all(&base).with_context(|| format!("making {}", base.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let m = std::fs::symlink_metadata(&base)?;
            if !m.is_dir() || m.uid() != unsafe { libc::geteuid() } {
                anyhow::bail!("{} is somebody else's", base.display());
            }
            std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700))?;
        }
        let all: Vec<PathBuf> = std::fs::read_dir(&base)?.flatten().map(|e| e.path()).collect();
        let pid = |p: &PathBuf| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse::<u32>().ok());
        let live = |p: &PathBuf| pid(p).is_some_and(|p| p != std::process::id() && crate::home::backend_alive(p));
        for p in all.iter().filter(|p| !live(p)) {
            // (a backend of before, which had no folder of its own, may still run beside this one: its files are left alone while they are written)
            let still = pid(p).is_none() && std::fs::metadata(p).and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|t| t.as_secs() < 3600));
            if !still {
                let _ = std::fs::remove_dir_all(p).or_else(|_| std::fs::remove_file(p));
            }
        }
        Ok(std::fs::create_dir_all(self.scratch())?)
    }
}

#[cfg(unix)]
pub fn default_socket(name: &str) -> PathBuf {
    let base = std::env::var("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    base.join("korat").join(format!("{name}.sock"))
}

/// Windows: where the named pipes are, and the start of the admin pipes' names.
#[cfg(windows)]
pub const PIPE_DIR: &str = r"\\.\pipe\";
#[cfg(windows)]
pub const PIPE_PREFIX: &str = "korat-";

/// Windows: the named pipe \\.\pipe\korat-<name> (a pipe name takes anything but a backslash).
#[cfg(windows)]
pub fn default_socket(name: &str) -> PathBuf {
    PathBuf::from(format!("{PIPE_DIR}{PIPE_PREFIX}{}", name.replace(['\\', '/'], "_")))
}

/// A `ctl` target that is a socket (pipe) path, not an instance name.
pub fn is_socket_path(target: &str) -> bool {
    target.contains('/') || (cfg!(windows) && target.contains('\\'))
}

// ------------------------------------------------------------------ tasks and setups: the picture models' crate has them

pub use korat_pictures::instance::{describe, family_describe, family_tasks, te_name, LoraEntry, ModelSet, TaskCfg, FAMILIES, TASKS};

/// A model family's name: a picture model's, or one of the others'.
pub fn family_name(f: &str) -> &'static str {
    match f {
        "omnivoice" => "OmniVoice",
        "yue2" => "YuE2",
        "higgs2" => "Higgs Audio Tokenizer v2",
        "sam3" => "SAM 3",
        "sam31" => "SAM 3.1",
        "qwen3_tts" => "Qwen3-TTS",
        "qwen3_tts_codec" => "Qwen3-TTS Tokenizer",
        "voxcpm2" => "VoxCPM2",
        "kokoro" => "Kokoro",
        "chatterbox" => "Chatterbox",
        "chatterbox_s3gen" => "Chatterbox S3Gen",
        "chatterbox_ve" => "Chatterbox Voice Encoder",
        "ace_flash" => "ACE-Music V1 Flash",
        "drama3" => "Drama 3",
        "fish_s2_codec" => "Fish Audio S2 codec",
        "voxcpm2_vae" => "VoxCPM2 AudioVAE",
        f => korat_pictures::instance::family_name(f),
    }
}

/// The prompt enhancer of a model set.
#[derive(Debug, Clone)]
pub struct PeModel {
    pub path: PathBuf,
    /// Qwen3.5 (its tokenizer and thinking template), else Qwen3-VL
    pub qwen35: bool,
    /// a GGUF LLM
    pub gguf: bool,
    /// GGUF: its vision projector (the mmproj GGUF next to it), named in the engine job
    pub mmproj: Option<PathBuf>,
    /// takes images (safetensors: its vision tower; GGUF: an mmproj was found)
    pub vision: bool,
}

pub(crate) fn file_name(p: &Path) -> String {
    p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The prompt-enhancer model: a Qwen3-VL / Qwen3.5 LLM with an lm_head, looked for in text_encoders, llm and the other
/// model folders; a GGUF one with the mmproj that goes with it (see models::mmproj_for).
pub fn resolve_pe(dirs: &ModelDirs, name: &str) -> Result<PeModel> {
    let p = dirs.resolve("text_encoders", name).ok_or_else(|| anyhow!("pe.model {name} not found"))?;
    pe_model_at(&p).with_context(|| format!("pe.model {name}"))
}

/// A language model file the engine generates text with (a Qwen3-VL / Qwen3.5 with its lm_head; a GGUF one with the
/// mmproj that goes with it).
pub fn pe_model_at(p: &Path) -> Result<PeModel> {
    let c = models::te_caps(p);
    if !c.lm_head {
        if c.gguf {
            let what = models::classify(p).what;
            bail!("{}", if what.is_empty() { "not a GGUF language model the engine runs".to_string() } else { what });
        }
        bail!("{} has no lm_head (not a chat model)", file_name(p));
    }
    let mmproj = if c.gguf { models::mmproj_for(p) } else { None };
    Ok(PeModel { path: p.to_owned(), qwen35: c.qwen35, gguf: c.gguf, mmproj, vision: c.vision })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// What a process that was killed left goes with the next start; another's that runs stays, and nobody else reads it.
    #[test]
    fn a_dead_process_leaves_nothing_in_memory() {
        use std::os::unix::fs::PermissionsExt;
        let data = std::env::temp_dir().join(format!("korat-scratch-{}", std::process::id()));
        let i = Instance { name: format!("scratch-test-{}", std::process::id()), data_dir: data.clone(), ..Default::default() };
        let base = i.scratch().parent().unwrap().to_owned();
        let (dead, live) = (base.join("999999999"), base.join(std::os::unix::process::parent_id().to_string()));
        for d in [&dead, &live] {
            std::fs::create_dir_all(d.join("graph-1")).unwrap();
            std::fs::write(d.join("graph-1/frames.rgb"), b"x").unwrap();
        }
        i.open_scratch().unwrap();
        assert!(!dead.exists() && live.join("graph-1/frames.rgb").exists() && i.scratch().is_dir());
        assert_eq!(std::fs::metadata(&base).unwrap().permissions().mode() & 0o777, 0o700);
        let _ = (std::fs::remove_dir_all(&base), std::fs::remove_dir_all(&data));
    }
}
