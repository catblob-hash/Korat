//! The options an instance starts with, called as ComfyUI calls them where it has the same: on the command line
//! (`korat-serve <instance.toml> [options]`, `korat-serve start <name> [options]`), or kept with the instance (`args` in its
//! toml, written by `korat-serve args <name> [options]`). The command line's come after the kept ones.

use anyhow::{anyhow, bail, Result};
use std::path::PathBuf;

pub const USAGE: &str = "options an instance starts with:
  --port N                         the studio interface's port on this machine (what the app connects to)
  --listen [IP[:PORT]]             also the inference API, for other machines (with no address: 0.0.0.0:8000)
  --enable-cors-header [ORIGIN]    web pages of this origin may ask the inference API (with no origin: any)
  --max-upload-size MB             the largest request taken (default 512, by the inference API 256)
  --disable-metadata               pictures, videos and sounds do not say how they were made
  --disable-api-nodes              no nodes that ask a provider's API for something
  --disable-plugins                no nodes of plugins (docs/plugins.md)
  --plugins-directory DIR          where its plugins are (default: $KORAT_HOME/plugins/<instance>)
  --models-directory DIR           a ComfyUI models folder besides the instance's (repeat)
  --extra-model-paths-config FILE  an extra_model_paths.yaml of ComfyUI's (repeat)
  --default-device N               the GPU it runs on
  --cache-lru N                    what the nodes of the last N runs made is kept (default 4)
  --cache-none                     nothing is kept from one run to the next
  --preview-method none | auto     none: no picture of each sampling step, whatever a node asks for
  --verbose [LEVEL]                how much is logged: error, warn, info (default), debug (with no level), trace
  --log-stdout                     the log goes to the standard output

songs with ACE-Music V1 Flash: ACE Music, https://acemusic.ai";

/// Whose work a program that can run it has to name in its help and its version, with the address (the help says them above): ACE Music's licence, section 3, "Attribution link", 4.
pub const CREDITS: [[&str; 2]; 1] = [["ACE Music", "https://acemusic.ai"]];

pub fn credits() -> serde_json::Value {
    CREDITS.iter().map(|[text, url]| serde_json::json!({"text": text, "url": url})).collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct Args {
    pub port: Option<u16>,
    pub listen: Option<String>,
    pub cors: Vec<String>,
    /// Bytes; else the interface's own: 512 MB for a front end, 256 MB for the inference API.
    pub max_upload: Option<usize>,
    pub metadata: bool,
    pub api_nodes: bool,
    pub plugins: bool,
    pub plugins_dir: Option<PathBuf>,
    pub models: Vec<String>,
    pub model_paths: Vec<PathBuf>,
    pub device: Option<i32>,
    pub cache_runs: u64,
    pub previews: bool,
    pub log: Option<String>,
    pub log_stdout: bool,
}

impl Default for Args {
    fn default() -> Self {
        Args { port: None, listen: None, cors: vec![], max_upload: None, metadata: true, api_nodes: true, plugins: true, plugins_dir: None, models: vec![], model_paths: vec![], device: None, cache_runs: 4, previews: true, log: None, log_stdout: false }
    }
}

/// What `korat-serve plugins` can be told to do, behind its options.
pub const DOES: [&str; 7] = ["install", "update", "enable", "disable", "remove", "updates", "index"];

/// Where the inference API listens, from `IP`, `IP:PORT` or `PORT`.
fn address(s: &str) -> Result<String> {
    let bad = || anyhow!("--listen {s}: an address like 0.0.0.0 or 192.168.1.2:8000");
    if s.parse::<std::net::SocketAddr>().is_ok() {
        return Ok(s.to_owned());
    }
    match (s.parse::<std::net::IpAddr>(), s.parse::<u16>()) {
        (Ok(ip), _) => Ok(std::net::SocketAddr::new(ip, 8000).to_string()),
        (_, Ok(port)) => Ok(format!("0.0.0.0:{port}")),
        _ => Err(bad()),
    }
}

/// Reads options (`--x V` or `--x=V`).
pub fn read(list: &[String]) -> Result<Args> {
    let mut a = Args::default();
    let mut left = list.iter().flat_map(|s| match s.split_once('=').filter(|_| s.starts_with("--")) {
        Some((k, v)) => vec![k.to_owned(), v.to_owned()],
        None => vec![s.clone()],
    }).peekable();
    while let Some(k) = left.next() {
        // (a value is what comes next, unless that is an option itself)
        let mut may = || left.next_if(|v| !v.starts_with("--"));
        let mut need = |what: &str| may().ok_or_else(|| anyhow!("{k}: {what} is missing"));
        match k.as_str() {
            "--port" => a.port = Some(need("a port")?.parse().map_err(|_| anyhow!("--port: a number"))?),
            "--listen" => a.listen = Some(address(&may().unwrap_or_else(|| "0.0.0.0".into()))?),
            "--enable-cors-header" => a.cors = vec![may().unwrap_or_else(|| "*".into())],
            "--max-upload-size" => {
                let mb: f64 = need("a size in MB")?.parse().map_err(|_| anyhow!("--max-upload-size: a number of MB"))?;
                a.max_upload = Some((mb.max(1.0) * f64::from(1 << 20)) as usize);
            }
            "--disable-metadata" => a.metadata = false,
            "--disable-api-nodes" => a.api_nodes = false,
            "--disable-plugins" => {
                a.plugins = false;
                crate::plugins::off();
            }
            "--plugins-directory" => a.plugins_dir = Some(need("a folder")?.into()),
            "--models-directory" => a.models.push(need("a folder")?),
            "--extra-model-paths-config" => {
                a.model_paths.push(need("a file")?.into());
                // (ComfyUI takes several after one)
                while let Some(more) = left.next_if(|v| !v.starts_with("--")) {
                    a.model_paths.push(more.into());
                }
            }
            "--default-device" => a.device = Some(need("a GPU's number")?.parse().map_err(|_| anyhow!("--default-device: a number"))?),
            "--cache-lru" => a.cache_runs = need("a number of runs")?.parse().map_err(|_| anyhow!("--cache-lru: a number of runs"))?,
            "--cache-none" => a.cache_runs = 0,
            "--preview-method" => a.previews = match need("none or auto")?.as_str() {
                "none" => false,
                "auto" => true,
                o => bail!("--preview-method {o}: none or auto"),
            },
            "--verbose" => {
                let level = may().unwrap_or_else(|| "debug".into()).to_lowercase();
                let level = if level == "warning" { "warn".into() } else if level == "critical" { "error".into() } else { level };
                if !["error", "warn", "info", "debug", "trace"].contains(&level.as_str()) {
                    bail!("--verbose {level}: error, warn, info, debug or trace");
                }
                a.log = Some(level);
            }
            "--log-stdout" => a.log_stdout = true,
            o => bail!("unknown option {o}\n{USAGE}"),
        }
    }
    Ok(a)
}

/// Starts the log as the options say.
pub fn log(a: &Args) {
    let level = a.log.as_deref().unwrap_or("info");
    // (RUST_LOG says it in more detail, where no level was asked for)
    let filter = match (&a.log, tracing_subscriber::EnvFilter::try_from_default_env()) {
        (None, Ok(f)) => f,
        _ => level.into(),
    };
    let s = tracing_subscriber::fmt().with_env_filter(filter);
    if a.log_stdout {
        s.with_writer(std::io::stdout).init();
    } else {
        s.with_writer(std::io::stderr).init();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(s: &str) -> Result<Args> {
        read(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
    }

    #[test]
    fn the_help_names_whom_a_licence_asks_to_name() {
        for [text, url] in CREDITS {
            assert!(USAGE.contains(&format!("{text}, {url}")), "{text}");
        }
        assert_eq!(credits()[0]["url"], "https://acemusic.ai");
    }

    #[test]
    fn options_as_comfyui_has_them() {
        assert_eq!(of("").unwrap(), Args::default());
        let a = of("--listen --port 8200 --disable-metadata --cache-lru=9 --verbose --extra-model-paths-config a.yaml b.yaml --default-device 1").unwrap();
        assert_eq!((a.listen.as_deref(), a.port, a.metadata, a.cache_runs, a.log.as_deref(), a.device), (Some("0.0.0.0:8000"), Some(8200), false, 9, Some("debug"), Some(1)));
        assert_eq!(a.model_paths, [PathBuf::from("a.yaml"), PathBuf::from("b.yaml")]);
        for (said, is) in [("192.168.1.2", "192.168.1.2:8000"), ("192.168.1.2:9", "192.168.1.2:9"), ("8188", "0.0.0.0:8188")] {
            assert_eq!(of(&format!("--listen {said}")).unwrap().listen.as_deref(), Some(is));
        }
        assert_eq!((of("--cache-none").unwrap().cache_runs, of("--preview-method none").unwrap().previews, of("--verbose WARNING").unwrap().log.as_deref()), (0, false, Some("warn")));
        assert_eq!((of("--enable-cors-header").unwrap().cors, of("--max-upload-size 100").unwrap().max_upload), (vec!["*".to_owned()], Some(100 << 20)));
        assert!(!of("--disable-api-nodes --log-stdout").unwrap().api_nodes);
        for bad in ["--port", "--port x", "--listen here", "--no-such-thing", "--cache-lru --cache-none", "--preview-method best", "--verbose loud", "8188"] {
            assert!(of(bad).is_err(), "{bad}");
        }
    }
}
