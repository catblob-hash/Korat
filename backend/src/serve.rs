//! `korat-serve serve <model> [options]`: one model behind the OpenAI- and Anthropic-compatible API (openai.rs), as
//! `vllm serve <model>` and SGLang's launch_server run one. Put a reverse proxy with a domain and TLS in front of it
//! and it serves the public (docs/serving.md).
//!
//! The model is a path (or a file name in the model folders):
//!   - a Hugging Face folder of a language model korat-llm runs (config.json model_type: llm.rs MODEL_TYPES), or a
//!     korat-llm store of one, or a GGUF file of such a model (gguf_lm.rs): continuous batching, prefix cache
//!   - a single-file Qwen3.5 / Qwen3-VL language model with its lm_head (safetensors, or GGUF with its mmproj next to
//!     it for pictures): the image engine runs it, one generation at a time
//!   - a diffusion model file of any family there is (korat_pictures::instance): /v1/images/* and /v1/videos; its text encoder and VAE are the first fitting ones of the model folders
//!     unless named
//!
//! (`korat-serve serve <instance.toml>` runs an instance, as `korat-serve <instance.toml>` does.)

use crate::home;
use crate::instance::{self, Instance, LoraEntry, Mode, ModelSet};
use crate::llm::{self, LlmEngine};
use crate::models;
use crate::openai::{Served, Serving};
use crate::studio::Setup;
use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const USAGE: &str = "usage: korat-serve serve <model> [options] [-- korat-llm options]
  <model>                      a language model folder (Qwen3.5 to 3.8, Qwen3-Next and Qwen4),
                               a language model file, or a diffusion model file; a path, or a name in
                               the model folders
  --host H                     address to listen on (default 0.0.0.0)
  --port N                     (default 8000)
  --api-key KEY                required of clients (Authorization: Bearer KEY, or x-api-key); also $KORAT_API_KEY
  --served-model-name NAME     the name clients give as `model` (default: the model's file or folder name)
  --model-dir DIR              a model folder (repeat; default $KORAT_HOME/models)
  --root-path PATH             serve under this path (a proxy that forwards /PATH/... as it is)
  --allowed-origins LIST       CORS: comma-separated origins, or * (default: none)
  --device N                   GPU index (default 0)
  --studio ADDR                also the studio interface on this loopback address (the app connects to it)
  --data-dir DIR               the tokenizers' folder (default: the package's data/)
  language models on korat-llm:
  --max-model-len N            context per sequence (korat-llm --ctx)
  --max-num-seqs N             sequences decoded at once (korat-llm --slots)
  --tokenizer FILE             tokenizer.json (default: the model folder's)
  --lora NAME=PATH[@STRENGTH]  an adapter (PEFT folder or GGUF) requests ask for by its name, as `model` or in `lora`;
                               a strength: on where a request does not say. PATH[@STRENGTH]: merged for good (repeat)
  --llm-engine FILE            korat-llm (default: the trunk's)
  --plugins-directory DIR      where the plugin lies that describes language models (default: $KORAT_HOME/plugins/serve;
                               korat-serve plugins --plugins-directory DIR install language)
  diffusion models:
  --te FILE  --vae FILE        the text encoder and VAE (default: the first fitting ones of the model folders)
  --audio-vae FILE             the audio VAE of a video model with sound (same default)
  --upscaler FILE              a video model's latent upscaler, for a second stage at twice the size (default: none)
  --lora FILE[:STRENGTH]       a LoRA, on unless a request turns it off (repeat)
  --max-num-seqs N             concurrent mode: generations sampled together (default: one at a time)
  --max-queue N                requests waiting beyond this are refused (429; default 64)
  --engine FILE                korat-engine (default: the trunk's)";

#[derive(Default)]
struct Opts {
    model: String,
    host: String,
    port: u16,
    api_key: String,
    name: Option<String>,
    model_dirs: Vec<String>,
    root_path: String,
    origins: Vec<String>,
    device: i32,
    studio: String,
    data_dir: Option<PathBuf>,
    plugins: Option<PathBuf>,
    ctx: Option<String>,
    slots: Option<u32>,
    tokenizer: Option<PathBuf>,
    llm_engine: Option<PathBuf>,
    engine: Option<PathBuf>,
    te: Option<String>,
    vae: Option<String>,
    audio_vae: Option<String>,
    upscaler: Option<String>,
    loras: Vec<String>,
    max_queue: Option<u32>,
    /// after `--`: korat-llm's own options
    rest: Vec<String>,
}

fn parse(args: &[String]) -> Result<Opts> {
    let mut o = Opts { host: "0.0.0.0".into(), port: 8000, api_key: std::env::var("KORAT_API_KEY").unwrap_or_default(), ..Opts::default() };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            o.rest = args[i + 1..].to_vec();
            break;
        }
        if a == "-h" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        if !a.starts_with("--") {
            if !o.model.is_empty() {
                bail!("two models given ({} and {a}): one server serves one model\n{USAGE}", o.model);
            }
            o.model = a.clone();
            i += 1;
            continue;
        }
        let (k, inline) = match a.split_once('=') {
            Some((k, v)) => (k.to_owned(), Some(v.to_owned())),
            None => (a.clone(), None),
        };
        if k == "--help" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let v = match inline {
            Some(v) => v,
            None => {
                i += 1;
                args.get(i).cloned().ok_or_else(|| anyhow!("{k} needs a value\n{USAGE}"))?
            }
        };
        let num = |v: &str| v.parse::<u32>().with_context(|| format!("{k} {v}: a number"));
        match k.as_str() {
            "--host" => o.host = v,
            "--port" => o.port = v.parse().with_context(|| format!("--port {v}"))?,
            "--api-key" => o.api_key = v,
            "--served-model-name" => o.name = Some(v),
            "--model-dir" => o.model_dirs.push(v),
            "--root-path" => o.root_path = format!("/{}", v.trim_matches('/')).trim_end_matches('/').to_owned(),
            "--allowed-origins" => o.origins = v.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect(),
            "--device" => o.device = v.parse().with_context(|| format!("--device {v}"))?,
            "--studio" => o.studio = v,
            "--data-dir" => o.data_dir = Some(PathBuf::from(v)),
            "--plugins-directory" => o.plugins = Some(PathBuf::from(v)),
            "--max-model-len" => o.ctx = Some(num(&v)?.to_string()),
            "--max-num-seqs" => o.slots = Some(num(&v)?),
            "--max-queue" => o.max_queue = Some(num(&v)?),
            "--tokenizer" => o.tokenizer = Some(v.into()),
            "--llm-engine" => o.llm_engine = Some(v.into()),
            "--engine" => o.engine = Some(v.into()),
            "--te" => o.te = Some(v),
            "--vae" => o.vae = Some(v),
            "--audio-vae" => o.audio_vae = Some(v),
            "--upscaler" => o.upscaler = Some(v),
            "--lora" => o.loras.push(v),
            _ => bail!("unknown option {k}\n{USAGE}"),
        }
        i += 1;
    }
    if o.model.is_empty() {
        bail!("{USAGE}");
    }
    Ok(o)
}

pub async fn main(args: &[String]) -> Result<()> {
    let o = parse(args)?;
    let mut inst = Instance {
        name: format!("serve-{}", o.port),
        listen: format!("{}:{}", if o.host.contains(':') { format!("[{}]", o.host) } else { o.host.clone() }, o.port),
        studio: o.studio.clone(),
        device: o.device,
        engine: o.engine.clone().unwrap_or_default(),
        model_paths: o.model_dirs.clone(),
        api_key: o.api_key.clone(),
        data_dir: o.data_dir.clone().unwrap_or_default(),
        ..Instance::default()
    };
    if let Some(q) = o.max_queue {
        inst.max_queue = q;
    }
    // (what describes language models, for every model that is served so)
    crate::kernels::of_engine(&inst.engine_spec());
    crate::plugins::instance_at(o.plugins.clone().unwrap_or_else(|| home::home().join("plugins").join("serve")))?;
    crate::language::data_at(inst.data_path());
    let dirs = inst.dirs();
    // (the model: a path, else a file of the model folders)
    let given = Path::new(&o.model);
    let path = if crate::packed::is_file(given) {
        // (links as they are: names say what some files are, and which go together; a download cache's links are to hashes)
        std::path::absolute(given).unwrap_or(given.to_owned())
    } else if given.exists() {
        home::canonical(given).unwrap_or(given.to_owned())
    } else {
        dirs.resolve("", &o.model).or_else(|| dirs.resolve_llm(&o.model)).ok_or_else(|| anyhow!("{}: no such file or folder, and not a model in the model folders", o.model))?
    };
    let name = o.name.clone().unwrap_or_else(|| path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| o.model.clone()));
    // (the kernel library for this machine's GPU: a missing one stops it here)
    crate::home::engine_module(None, !inst.engine.as_os_str().is_empty(), crate::home::wanted_module().as_deref())?;
    // (a folder with one GGUF model is that file, the weights inside a model's folder are that folder)
    let path = llm::whole(path);
    let what = if path.is_dir() || llm::model_type(&path).is_some() {
        if llm::model_type(&path).is_none() {
            if let Some(why) = llm::refused(&path) {
                bail!("{}: {why}", path.display());
            }
            bail!("{}: no installed plugin describes this model folder", path.display());
        }
        // (what the model's files rule out is said before anything starts)
        if let Some(why) = llm::refused(&path).filter(|_| o.tokenizer.is_none()) {
            bail!("{}: korat-llm does not run this model: {why}", path.display());
        }
        let longest = llm::longest(&path);
        let ctx = match (&o.ctx, longest) {
            (Some(c), Some(most)) if c.parse::<u32>().is_ok_and(|c| c > most) => bail!("--max-model-len {c}: {} takes sequences of up to {most} tokens, as its files say", path.display()),
            (Some(c), _) => Some(c.clone()),
            // (korat-llm's own default is longer than some models take)
            (None, most) => most.filter(|m| *m < crate::engine::LLM_MIN_CTX).map(|m| m.to_string()),
        };
        let program = o.llm_engine.clone().unwrap_or_else(|| home::default_program("korat-llm"));
        let mut args: Vec<String> = Vec::new();
        if let Some(c) = ctx {
            args.extend(["--ctx".into(), c]);
        }
        if let Some(s) = o.slots {
            args.extend(["--slots".into(), s.to_string()]);
        }
        for l in &o.loras {
            args.extend(["--lora".into(), l.clone()]);
        }
        args.extend(o.rest.iter().cloned());
        tracing::info!("loading {} on {} ...", path.display(), program.display());
        Served::Llm(LlmEngine::start(&inst.engine_spec(), &program, &path, o.tokenizer.clone(), &args, true).await?)
    } else {
        if !o.rest.is_empty() {
            bail!("options after -- are korat-llm's: {} is not a model it runs", path.display());
        }
        let info = models::classify(&path);
        match info.role {
            "dit" => {
                if let Some(n) = o.slots {
                    inst.mode = Mode::Concurrent;
                    inst.max_active = n.max(1);
                }
                let (setup, family) = media_setup(&dirs, &path, &info, &o)?;
                Served::Media(setup, family)
            }
            "te" if info.pe => Served::Pe(instance::pe_model_at(&path)?),
            "" => bail!("{}: {}", path.display(), if info.what.is_empty() { "not a model this server runs" } else { &info.what }),
            r => bail!("{} is a {r} file, not a model to serve (a diffusion model, or a language model with its lm_head)", path.display()),
        }
    };
    // (the prompt's tokenizer is read when the first request comes: a missing one is said now)
    let need = match &what {
        Served::Pe(pm) => Some(if pm.qwen35 { inst.tokenizer_qwen35() } else { inst.tokenizer_qwen3vl() }),
        Served::Media(_, f) if korat_pictures::instance::common_words(f) && !inst.tokenizer_qwen35().is_file() && !inst.tokenizer_qwen3vl().is_file() => Some(inst.tokenizer_qwen3vl()),
        _ => None,
    };
    if let Some(t) = need.filter(|t| !t.is_file()) {
        bail!("no tokenizer {}: give --data-dir (the service package includes the tokenizers in data/)", t.display());
    }
    let serving = Serving { name, root: o.model.clone(), what, origins: o.origins.clone(), last_task: Default::default() };
    tracing::info!("serving {} ({}) on http://{}{}", serving.name, serving.kind(), inst.listen, o.root_path);
    // (a settings file for the admin socket's `settings` command, which saves and reloads one)
    let config = std::env::temp_dir().join(format!("korat-{}.toml", inst.name));
    inst.save(&config).with_context(|| format!("writing {}", config.display()))?;
    crate::run(inst, config, Some(Arc::new(serving)), o.root_path).await
}

/// The setup a diffusion model is served on: its text encoder, VAE and the rest (named, else the first fitting ones of
/// the model folders), and its family.
fn media_setup(dirs: &models::ModelDirs, dit: &Path, info: &models::Info, o: &Opts) -> Result<(Setup, &'static str)> {
    let family = info.family;
    if family.is_empty() {
        bail!("{} is not a supported diffusion model", dit.display());
    }
    let fam = instance::family_name(family);
    // (what is not named: the first that fits; what that finds none of is said by the option that names one)
    let named = |given: &Option<String>, kind: &str, what: &str| given.as_ref().map(|g| dirs.resolve(kind, g).map(|p| p.display().to_string()).ok_or_else(|| anyhow!("{what} {g}: not found"))).transpose().map(Option::unwrap_or_default);
    let m = ModelSet {
        dit: dit.display().to_string(),
        te: named(&o.te, "text_encoders", "te")?,
        vae: named(&o.vae, "vae", "vae")?,
        audio_vae: named(&o.audio_vae, "vae", "audio vae")?,
        upscaler: named(&o.upscaler, "latent_upscale_models", "upscaler")?,
        ..ModelSet::default()
    };
    let asked = korat_pictures::instance::Setup { task: instance::TaskCfg { kind: String::new(), ..Default::default() }, models: m, ..Default::default() };
    let mut all = crate::pictures::with(crate::pictures::Folders::at(dirs), || korat_pictures::instance::filled(&asked))?;
    if let Some(what) = korat_pictures::instance::lacks(&all, family).first() {
        bail!("no {what} for {fam} in the model folders (give --{})", what.replace(' ', "-"));
    }
    let (task, m) = (std::mem::take(&mut all.task.kind), &mut all.models);
    for l in &o.loras {
        let (file, strength) = match l.rsplit_once(':') {
            Some((f, s)) if s.parse::<f32>().is_ok() => (f.to_owned(), s.parse::<f32>().unwrap()),
            _ => (l.clone(), 1.0),
        };
        m.loras.push(LoraEntry { name: String::new(), file, strength, enabled: true });
    }
    let setup = Setup { task, models: all.models, loras: Vec::new(), pe: String::new() };
    Ok((setup, family))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options() {
        let a: Vec<String> = ["/m/Qwen4", "--port=9000", "--api-key", "k", "--max-model-len", "32768", "--allowed-origins", "*", "--root-path", "llm/", "--", "--experts", "i8"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let o = parse(&a).unwrap();
        assert_eq!((o.model.as_str(), o.port, o.api_key.as_str(), o.ctx.as_deref()), ("/m/Qwen4", 9000, "k", Some("32768")));
        assert_eq!((o.origins.clone(), o.root_path.as_str(), o.rest.clone()), (vec!["*".to_owned()], "/llm", vec!["--experts".to_owned(), "i8".to_owned()]));
        assert!(parse(&["a".into(), "b".into()]).is_err());
        assert!(parse(&["a".into(), "--nope".into(), "1".into()]).is_err());
    }
}
