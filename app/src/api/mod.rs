//! Language models behind APIs, reached over HTTP by their makers' formats (OpenAI's, Anthropic's, Google's, …): where a
//! request of a format goes, and the models as a list to keep. The providers are `crate::media`'s (they run both);
//! `client` talks to one, `keys` holds the keys (in the system's credential store, never in the settings).

pub mod client;
pub mod keys;

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use ureq::http::Uri;

/// How a service is spoken to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Format {
    OpenaiResponses,
    #[default]
    OpenaiChat,
    Anthropic,
    Google,
    Xai,
    Azure,
    Bedrock,
    Vertex,
    /// Chat Completions as other servers speak it (also what a format of a later app reads as).
    #[serde(other)]
    OpenaiCompatible,
}

/// Vertex AI with an API key and no project (its express mode).
const VERTEX_BASE: &str = "https://aiplatform.googleapis.com/v1/publishers/google";

/// A model of a provider's.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Model {
    pub id: String,
    /// The name shown ("": the id).
    pub name: String,
    /// What it is listed under ("": by its id, see [`group_of`]).
    pub group: String,
    /// How many tokens it reads, and writes, at most (0: not known).
    pub context: u64,
    pub output: u64,
    /// It reads pictures.
    pub vision: bool,
}

impl Model {
    pub fn shown(&self) -> &str {
        if self.name.trim().is_empty() { &self.id } else { self.name.trim() }
    }
}

/// A service with its address and the models of it kept.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Provider {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub format: Format,
    pub base: String,
    /// See [`Format::settings`].
    pub settings: BTreeMap<String, String>,
    pub models: Vec<Model>,
    /// A key is in the credential store.
    pub has_key: bool,
    /// The key, read already (else the credential store's under its id).
    #[serde(skip)]
    pub key: Option<String>,
    /// What else every request carries (a ChatGPT account's).
    #[serde(skip)]
    pub headers: Vec<(String, String)>,
}

impl Default for Provider {
    fn default() -> Self {
        Provider { id: String::new(), name: String::new(), enabled: true, format: Format::default(), base: String::new(), settings: BTreeMap::new(), models: Vec::new(), has_key: false, key: None, headers: Vec::new() }
    }
}

// ---------------------------------------------------------------- addresses

/// Whether a host cannot be reached from outside the local network (plain HTTP is fine there, and no key is needed).
fn local_host(host: &str) -> bool {
    let name = host.trim_start_matches('[').trim_end_matches(']').trim_end_matches('.').to_ascii_lowercase();
    if name == "localhost" || name.ends_with(".localhost") || name == "local" || name.ends_with(".local") {
        return true;
    }
    match name.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(a)) => a.is_loopback() || a.is_private() || a.is_link_local(),
        Ok(std::net::IpAddr::V6(a)) => {
            let first = a.segments()[0];
            a.is_loopback() || first & 0xfe00 == 0xfc00 || first & 0xffc0 == 0xfe80 || a.to_ipv4_mapped().is_some_and(|m| m.is_loopback() || m.is_private() || m.is_link_local())
        }
        Err(_) => false,
    }
}

/// Whether an address is of this computer or the local network.
pub fn is_local(base: &str) -> bool {
    base.parse::<Uri>().ok().and_then(|u| u.host().map(local_host)).unwrap_or(false)
}

/// An address as typed, made the one requests are built on: a scheme added where it has none, the end of a request's
/// address (`/chat/completions`, `/models`, …) and the last slashes cut off. "" stays "".
pub fn clean_base(typed: &str) -> Result<String, String> {
    let typed = typed.trim();
    if typed.is_empty() {
        return Ok(String::new());
    }
    let full = if typed.contains("://") {
        typed.to_owned()
    } else {
        let host = typed.split(['/', '?', '#']).next().unwrap_or("");
        let name = if host.starts_with('[') { host.split_inclusive(']').next().unwrap_or(host) } else { host.split(':').next().unwrap_or(host) };
        format!("{}://{typed}", if local_host(name) { "http" } else { "https" })
    };
    if full.contains(['?', '#']) {
        return Err("地址里不能有 ? 或 #".into());
    }
    let uri: Uri = full.parse().map_err(|_| "不是一个网址".to_owned())?;
    let Some(host) = uri.host().filter(|h| !h.is_empty()) else { return Err("地址里没有主机名".into()) };
    if uri.authority().is_some_and(|a| a.as_str().contains('@')) {
        return Err("地址里不能带用户名或密码".into());
    }
    match uri.scheme_str() {
        Some("https") => {}
        Some("http") if local_host(host) => {}
        Some("http") => return Err("这台电脑和局域网以外的地址要用 https".into()),
        _ => return Err("只能是 https 地址（这台电脑和局域网也可以用 http）".into()),
    }
    let mut parts: Vec<&str> = uri.path().split('/').filter(|s| !s.is_empty()).collect();
    for tail in [&["chat", "completions"][..], &["responses", "compact"], &["models"], &["responses"], &["messages"], &["completions"]] {
        if parts.len() >= tail.len() && parts[parts.len() - tail.len()..].iter().zip(tail).all(|(a, b)| a.eq_ignore_ascii_case(b)) {
            parts.truncate(parts.len() - tail.len());
            break;
        }
    }
    let path: String = parts.iter().map(|s| format!("/{s}")).collect();
    Ok(format!("{}://{}{path}", uri.scheme_str().unwrap_or("https"), uri.authority().map(|a| a.as_str()).unwrap_or("")))
}

/// A path segment with what is not plain escaped.
pub fn escaped(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

impl Provider {
    fn setting(&self, key: &str) -> Option<&str> {
        self.settings.get(key).map(|s| s.trim()).filter(|s| !s.is_empty())
    }

    /// The address requests are built on: its own, or the one its settings make.
    pub fn root(&self) -> Result<String, String> {
        let base = clean_base(&self.base)?;
        if !base.is_empty() {
            return Ok(base);
        }
        match self.format {
            Format::Bedrock => Ok(format!("https://bedrock-runtime.{}.amazonaws.com", self.setting("region").ok_or("还没填区域")?)),
            Format::Vertex => Ok(match (self.setting("project"), self.setting("location")) {
                (Some(project), Some("global")) => format!("https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/publishers/google"),
                (Some(project), Some(at)) => format!("https://{at}-aiplatform.googleapis.com/v1/projects/{project}/locations/{at}/publishers/google"),
                _ => VERTEX_BASE.to_owned(),
            }),
            _ => Err("还没填地址".into()),
        }
    }

    /// Azure's own hosts version their addresses; a gateway in front of one does that itself.
    fn azure_path(&self, root: &str, path: &str) -> String {
        let official = root.parse::<Uri>().ok().and_then(|u| u.host().map(|h| [".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com"].iter().any(|d| h.ends_with(d)))).unwrap_or(false);
        if official { format!("{root}/v1/{path}?api-version={}", escaped(self.setting("api_version").unwrap_or("v1"))) } else { format!("{root}/{path}") }
    }

    /// Where a request to a model goes.
    pub fn ask_url(&self, model: &str) -> Result<String, String> {
        let root = self.root()?;
        Ok(match self.format {
            Format::OpenaiResponses | Format::Xai => format!("{root}/responses"),
            Format::OpenaiChat | Format::OpenaiCompatible => format!("{root}/chat/completions"),
            Format::Anthropic => format!("{root}/messages"),
            Format::Azure => self.azure_path(&root, "responses"),
            Format::Google | Format::Vertex => {
                // (a tuned model's id has its folder)
                let path = if model.contains('/') { model.to_owned() } else { format!("models/{model}") };
                format!("{root}/{path}:streamGenerateContent?alt=sse")
            }
            Format::Bedrock => format!("{root}/model/{}/converse", escaped(model)),
        })
    }

    /// Where its models are listed (None: it has no list, as Bedrock and Vertex AI themselves).
    pub fn list_url(&self) -> Result<Option<String>, String> {
        if matches!(self.format, Format::Bedrock | Format::Vertex) && self.base.trim().is_empty() {
            return Ok(None);
        }
        let root = self.root()?;
        Ok(Some(match self.format {
            Format::Anthropic => format!("{root}/models?limit=1000"),
            Format::Google => format!("{root}/models?pageSize=1000"),
            Format::Azure => self.azure_path(&root, "models"),
            _ => format!("{root}/models"),
        }))
    }
}

// ---------------------------------------------------------------- the models kept

/// What a model is listed under: its vendor (`vendor/model`) or its family (`family-…`), as its id has it.
pub fn group_of(m: &Model) -> String {
    if !m.group.trim().is_empty() {
        return m.group.trim().to_owned();
    }
    let id = m.id.trim();
    let head = id.split(if id.contains('/') { '/' } else { '-' }).next().unwrap_or(id).trim();
    if head.is_empty() { id.to_owned() } else { head.to_owned() }
}

/// Models by group, the groups by name.
pub fn grouped<'a>(models: impl IntoIterator<Item = &'a Model>) -> Vec<(String, Vec<&'a Model>)> {
    let mut groups: BTreeMap<String, (String, Vec<&Model>)> = BTreeMap::new();
    for m in models {
        let name = group_of(m);
        groups.entry(name.to_lowercase()).or_insert_with(|| (name, Vec::new())).1.push(m);
    }
    groups.into_values().collect()
}

/// What a service says of a model put into what is kept of it: what the user wrote stays, what was not known is filled.
pub fn fill(kept: &mut Model, said: &Model) {
    if kept.name.trim().is_empty() {
        kept.name = said.name.clone();
    }
    if kept.context == 0 {
        kept.context = said.context;
    }
    if kept.output == 0 {
        kept.output = said.output;
    }
}

// ---------------------------------------------------------------- in the app

/// How a trial of a model went.
#[derive(Clone, Debug, PartialEq)]
pub enum Trial {
    Running,
    /// Milliseconds to the whole answer.
    Done(u64),
    Failed(String),
}

/// The language models of the providers' page as it is used (by provider): nothing of it is saved.
#[derive(Default)]
pub struct Desk {
    /// Its model list being asked for; what it answered last; or why it did not.
    pub listing: HashSet<String>,
    pub found: HashMap<String, Vec<Model>>,
    pub list_errors: HashMap<String, String>,
    pub trials: HashMap<(String, String), Trial>,
    /// The model being added or set in its dialog.
    pub editing: Option<Edit>,
}

/// A language model being added (`was` none) or set, as it is typed.
#[derive(Clone, Debug, Default)]
pub struct Edit {
    pub provider: String,
    /// The id it is kept by.
    pub was: Option<String>,
    pub id: String,
    pub name: String,
    pub group: String,
    /// Numbers of tokens, as they are typed: 128K.
    pub context: String,
    pub output: String,
    pub vision: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(format: Format, base: &str) -> Provider {
        Provider { format, base: base.into(), ..Provider::default() }
    }

    #[test]
    fn addresses_are_cleaned_and_checked() {
        let ok = |s: &str| clean_base(s).unwrap();
        assert_eq!(ok(" https://api.openai.com/v1/ "), "https://api.openai.com/v1");
        assert_eq!(ok("https://x.example/v1/chat/completions"), "https://x.example/v1");
        assert_eq!(ok("https://x.example/v1/Responses/Compact/"), "https://x.example/v1");
        assert_eq!(ok("https://x.example/api/v1/models"), "https://x.example/api/v1");
        assert_eq!(ok("localhost:11434/v1"), "http://localhost:11434/v1");
        assert_eq!(ok("[::1]:9/v1"), "http://[::1]:9/v1");
        assert_eq!(ok("192.168.1.4:8000/v1"), "http://192.168.1.4:8000/v1");
        assert_eq!(ok("x.example/v1"), "https://x.example/v1");
        assert_eq!(ok("http://gpu.local:8000"), "http://gpu.local:8000");
        assert_eq!(ok(""), "");
        for bad in ["http://x.example/v1", "ftp://x.example", "https://user:pw@x.example/v1", "https://x.example/v1?key=1", "https://x.example/#a", "http://", "http://8.8.8.8/v1"] {
            assert!(clean_base(bad).is_err(), "{bad}");
        }
        assert!(is_local("http://127.0.0.1:1/v1") && is_local("http://[fe80::1]/v1") && !is_local("https://api.x.ai/v1"));
    }

    #[test]
    fn requests_go_where_each_format_takes_them() {
        let url = |f, b: &str, m: &str| of(f, b).ask_url(m).unwrap();
        assert_eq!(url(Format::OpenaiResponses, "https://api.openai.com/v1", "m"), "https://api.openai.com/v1/responses");
        assert_eq!(url(Format::OpenaiCompatible, "localhost:1/v1/", "m"), "http://localhost:1/v1/chat/completions");
        assert_eq!(url(Format::Anthropic, "https://api.anthropic.com/v1/messages", "m"), "https://api.anthropic.com/v1/messages");
        assert_eq!(url(Format::Google, "https://generativelanguage.googleapis.com/v1beta", "gemini-x"), "https://generativelanguage.googleapis.com/v1beta/models/gemini-x:streamGenerateContent?alt=sse");
        assert_eq!(url(Format::Azure, "https://r.openai.azure.com/openai", "m"), "https://r.openai.azure.com/openai/v1/responses?api-version=v1");
        assert_eq!(url(Format::Azure, "https://gw.example/azure", "m"), "https://gw.example/azure/responses");
        assert_eq!(url(Format::Azure, "https://r.services.ai.azure.com/openai", "m"), "https://r.services.ai.azure.com/openai/v1/responses?api-version=v1");
        let mut b = of(Format::Bedrock, "");
        assert!(b.ask_url("m").is_err());
        b.settings.insert("region".into(), "eu-west-1".into());
        assert_eq!(b.ask_url("anthropic.claude-x:0").unwrap(), "https://bedrock-runtime.eu-west-1.amazonaws.com/model/anthropic.claude-x%3A0/converse");
        assert_eq!(b.list_url().unwrap(), None);
        let mut v = of(Format::Vertex, "");
        assert_eq!(v.ask_url("gemini-x").unwrap(), "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-x:streamGenerateContent?alt=sse");
        v.settings.extend([("project".into(), "p".into()), ("location".into(), "us-central1".into())]);
        assert!(v.ask_url("g").unwrap().starts_with("https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/publishers/google/models/g:"));
        assert!(of(Format::OpenaiCompatible, "").list_url().is_err());
    }

    #[test]
    fn models_are_grouped_by_vendor_or_family() {
        let m = |id: &str| Model { id: id.into(), ..Model::default() };
        let all = [m("openai/gpt-x"), m("gpt-a"), m("GPT-b"), m("solo"), Model { group: "Mine".into(), ..m("gpt-c") }];
        let g = grouped(&all);
        let names: Vec<(&str, usize)> = g.iter().map(|(n, v)| (n.as_str(), v.len())).collect();
        assert_eq!(names, [("gpt", 2), ("Mine", 1), ("openai", 1), ("solo", 1)]);
    }

    #[test]
    fn what_the_user_wrote_stays() {
        let mut kept = Model { id: "m".into(), name: "Mine".into(), ..Model::default() };
        fill(&mut kept, &Model { id: "m".into(), name: "Theirs".into(), context: 5, output: 6, vision: true, ..Model::default() });
        assert_eq!((kept.name.as_str(), kept.context, kept.output, kept.vision), ("Mine", 5, 6, false));
    }

    /// Settings of a later app (a format this one does not know) are still read.
    #[test]
    fn an_unknown_format_reads_as_a_compatible_one() {
        let p: Provider = serde_json::from_str(r#"{"id":"a","format":"something-new","base":"https://x.example/v1"}"#).unwrap();
        assert_eq!((p.format, p.enabled), (Format::OpenaiCompatible, true));
        assert_eq!(serde_json::to_value(Format::OpenaiResponses).unwrap(), "openai-responses");
    }
}
