//! Where files come from that Korat fetches: plugins from their authors' releases, models from Korat's own account. A workflow or a manifest that names one may be somebody else's: what it says decides
//! which file is meant and never where it is fetched from. (A pickle is a program: none is fetched.)

use serde_json::{Value as Json, json};

use crate::pure::inside;

// ---------------------------------------------------------------- where plugins are published

/// A place where authors publish their plugins, as releases of a project with files in them. Korat trusts such a place to hand out what its author put there, and no more: what a file is, is looked at
/// when it is here. One more place is one more line in [`PLATFORMS`].
#[derive(Debug, PartialEq)]
pub struct Platform {
    /// as the table of plugins has it
    pub name: &'static str,
    page: &'static str,
    /// a file of the newest release, and of one by its tag
    latest: &'static str,
    tagged: &'static str,
    /// the hosts it hands files out from: these, and those one name below one of `under`
    hosts: &'static [&'static str],
    under: &'static [&'static str],
}

pub const PLATFORMS: [Platform; 4] = [Platform {
    name: "github",
    page: "https://github.com/{repo}",
    latest: "https://github.com/{repo}/releases/latest/download/{file}",
    tagged: "https://github.com/{repo}/releases/download/{tag}/{file}",
    hosts: &["github.com"],
    under: &["githubusercontent.com"],
}, Platform {
    name: "gitlab", page: "https://gitlab.com/{repo}",
    latest: "https://gitlab.com/{repo}/-/releases/permalink/latest/downloads/{file}",
    tagged: "https://gitlab.com/{repo}/-/releases/{tag}/downloads/{file}",
    hosts: &["gitlab.com", "storage.googleapis.com"], under: &["gitlab-static.net"],
}, Platform {
    name: "codeberg", page: "https://codeberg.org/{repo}",
    latest: "https://codeberg.org/{repo}/releases/latest/download/{file}",
    tagged: "https://codeberg.org/{repo}/releases/download/{tag}/{file}",
    hosts: &["codeberg.org"], under: &["codeberg.org"],
}, Platform {
    name: "korat", page: "https://getkorat.com/plugins/{repo}",
    latest: "https://getkorat.com/plugins/{repo}/{file}",
    tagged: "https://getkorat.com/plugins/{repo}/{tag}/{file}",
    hosts: &["getkorat.com"], under: &[],
}];

pub fn platform(name: &str) -> Option<&'static Platform> {
    // (what the table leaves out)
    PLATFORMS.iter().find(|p| p.name == if name.is_empty() { "github" } else { name })
}

/// Plugin IDs are independent of repository slugs and public workflow keys.
/// Derive the legacy allowlist solely from the catalog compiled into Korat.
pub struct Executor {
    pub id: String,
    pub title: String,
    pub repo: String,
    pub prefix: String,
    pub keys: Vec<String>,
    old: Vec<(String, String)>,
}

impl Executor {
    pub fn legacy_release(&self, version: &str, sha256: &str) -> bool {
        self.old.iter().any(|(v, hash)| v == version && hash == sha256)
    }

    pub fn published_as(&self, name: &str, version: &str, sha256: &str) -> bool {
        let original = if version == "1.0.0" { &self.prefix } else { &self.repo };
        name == original && self.legacy_release(version, sha256)
    }
}

pub static EXECUTORS: std::sync::LazyLock<Vec<Executor>> = std::sync::LazyLock::new(|| {
    let data: Json = serde_json::from_str(include_str!("../../../plugins/catalog.json")).expect("plugin catalog");
    data["plugins"].as_array().unwrap().iter().filter_map(|p| {
        let id = p["name"].as_str()?;
        let repo = p["project"]["repo"].as_str()?.strip_prefix("korat-org/korat-plugin-")?;
        let stem = if repo == "language-models" { "language" } else { repo };
        if p["official"] != true || id.strip_suffix("-model-executor")? != stem {
            return None;
        }
        let versions = p["versions"].as_array()?;
        let old = versions.iter().filter_map(|v| {
            let version = v["version"].as_str()?;
            if v["file"].as_str()? == format!("{id}.wasm") { return None; }
            matches!(version, "1.0.0" | "1.0.1").then(|| (version.to_owned(), v["sha256"].as_str().unwrap().to_owned()))
        }).collect();
        let prefix = match repo {
            "picture-and-video" => "pictures", "language-models" => "language",
            "drama-3" => "drama3", "qwen3-tts" => "qwen-tts", _ => repo,
        };
        let mut keys = Vec::new();
        for n in versions.iter().flat_map(|v| v["nodes"].as_array().into_iter().flatten()) {
            if let Some(key) = n["key"].as_str().filter(|k| k.contains('.')) {
                if !keys.iter().any(|k| k == key) { keys.push(key.to_owned()); }
            }
        }
        Some(Executor { id: id.into(), title: p["title"].as_str()?.into(), repo: repo.into(), prefix: prefix.into(), keys, old })
    }).collect()
});

pub fn executor(name: &str) -> Option<&'static Executor> {
    EXECUTORS.iter().find(|e| name == e.id || name == e.repo || name == e.prefix)
}

pub fn current_id(name: &str) -> &str {
    executor(name).map_or(name, |e| &e.id)
}

pub fn workflow_prefix(name: &str) -> &str {
    executor(name).map_or(name, |e| &e.prefix)
}

/// The first organization catalog used the same PNG for all ten plugins.
/// Call only after verifying the official release. A new README has a new
/// digest, so match the obsolete image itself and its original repository.
pub fn replaces_wordmark(old: &Json, bundled: &Json) -> bool {
    old["wordmark"] == true && old["sha256"] == "74b47d3f74349dd7d725e0274b844171a48dee93ebc2f4089e8fada97550e248"
        && bundled["source"] == "readme"
        && ["platform", "repo", "version"].iter().all(|&k| bundled[k].is_string() && old[k] == bundled[k])
}

/// Repository preference shared by the store picker and the downloader.
pub fn platform_rank(name: &str) -> usize {
    PLATFORMS.iter().position(|p| p.name == name).unwrap_or(PLATFORMS.len())
}

/// Whether this names somebody's project: `<who>/<name>`.
pub fn repo(name: &str) -> bool {
    let plain = |s: &str, more: &[u8]| (1..=100).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || more.contains(&b)) && s.bytes().any(|b| b != b'.');
    name.split_once('/').is_some_and(|(who, what)| plain(who, b"-_") && plain(what, b"-_."))
}

/// Whether a release's tag or a file in it can be called so.
pub fn part(s: &str) -> bool {
    (1..=120).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.+".contains(&b)) && s.bytes().any(|b| b != b'.')
}

impl Platform {
    pub fn page(&self, of: &str) -> Option<String> {
        repo(of).then(|| self.page.replace("{repo}", of))
    }

    /// The address of a file in a release of this project: the one of this tag, or the newest. None where one of them is no plain name.
    pub fn file(&self, of: &str, tag: Option<&str>, file: &str) -> Option<String> {
        let ok = repo(of) && part(file) && tag.is_none_or(part);
        ok.then(|| tag.map_or(self.latest, |_| self.tagged).replace("{repo}", of).replace("{tag}", tag.unwrap_or("")).replace("{file}", file))
    }

    /// Whether a request for one can be led on to this address: the platform's own hosts.
    pub fn goes(&self, url: &str) -> bool {
        let Some(rest) = url.strip_prefix("https://") else { return false };
        let host = &rest[..rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len())];
        let plain = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        self.hosts.contains(&host) || self.under.iter().any(|u| host.strip_suffix(u).and_then(|h| h.strip_suffix('.')).is_some_and(plain))
    }
}

// ---------------------------------------------------------------- where models are held

/// Korat's account on Hugging Face. The models Korat offers lie in its projects, compressed without loss (`FILE.korat`, docs/models.md): one file that every kernel library decodes on its card.
pub const ACCOUNT: &str = "korat-org";
/// The project that says which there are, and the file in it: `{"schema": 1, "models": {"<SHA-256 of the original>": {repo, file, bytes, sha256, licence, noncommercial}}}`.
const INDEX: (&str, &str) = ("index", "models.json");
/// What a compressed file has behind the original's name.
pub const COMPRESSED: &str = ".korat";
const ENDINGS: [&str; 2] = [".safetensors", ".gguf"];
/// The one exception: models Korat holds no copy of, for their licence lets one be passed on in a part of the world only (MiniMax H3). Files of these projects on Hugging Face are fetched as their
/// publisher has them, found by their hash all the same, and compressed on the machine they come to.
const THEMSELVES: [&str; 2] = ["Comfy-Org/MiniMax-H3", "Comfy-Org/MiniMax-H3-Image"];

fn at(account: &str, repo: &str, file: &str) -> Option<String> {
    (part(account) && part(repo) && part(file)).then(|| format!("https://huggingface.co/{account}/{repo}/resolve/main/{file}"))
}

/// Where the index of an account's models is.
pub fn index(account: &str) -> Option<String> {
    at(account, INDEX.0, INDEX.1)
}

/// Whether a request for a model can be led on to this address: Hugging Face's own hosts. (Such an address is signed, and long.)
pub fn leads(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else { return false };
    // (a name and nothing else: no login before it, no port behind it)
    let host = &rest[..rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len())];
    host.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-') && ["huggingface.co", "hf.co"].iter().any(|o| host == *o || host.strip_suffix(o).is_some_and(|sub| sub.len() > 1 && sub.ends_with('.') && !sub.starts_with('.')))
}

/// Whether a fetched file can be called so: one name, no folder in it, not hidden, ending as weights do.
pub fn file(name: &str) -> bool {
    inside(name) && !name.contains('/') && !name.starts_with('.') && ENDINGS.iter().any(|e| name.len() > e.len() && name.ends_with(e))
}

/// Whether this is the name of a list of model files.
pub fn list(name: &str) -> bool {
    (1..=40).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
}

pub fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A model's file as a workflow, a plugin or Korat's catalogue knows it: what it is called, and what it is, by the hash of the publisher's own file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Model {
    pub name: String,
    /// The list it is in: `diffusion_models`, `loras` ..
    pub folder: String,
    pub bytes: u64,
    /// ("": nobody knows it)
    pub sha256: String,
    /// The file its reader names that this one is read beside, though nobody chooses it: a language model's eyes, a video model's ("": it is named itself).
    pub with: String,
}

impl Model {
    /// What is said of a file. What is not as it has to be is not taken for known: then the file has a name and a folder.
    pub fn of(v: &Json) -> Option<Model> {
        let text = |k: &str| v[k].as_str().unwrap_or("").trim().to_owned();
        let mut m = Model { name: text("name"), folder: text("folder"), with: text("with"), ..Model::default() };
        if m.name.is_empty() || m.name.len() > 1024 || !list(&m.folder) {
            return None;
        }
        let (sha256, bytes) = (text("sha256"), v["bytes"].as_u64().unwrap_or(0));
        if is_sha256(&sha256) && bytes > 0 && file(m.leaf()) {
            (m.bytes, m.sha256) = (bytes, sha256);
        }
        Some(m)
    }

    /// The same, for what a catalogue or a plugin says: all of it has to be there. (`from`: the publisher's page of it, for people; `licence`, `noncommercial`: what its publisher says.)
    pub fn whole(v: &Json) -> Result<Model, String> {
        const FIELDS: [&str; 7] = ["name", "folder", "bytes", "sha256", "from", "licence", "noncommercial"];
        let called = v["name"].as_str().unwrap_or("?").to_owned();
        if let Some(k) = v.as_object().and_then(|o| o.keys().find(|k| !k.starts_with('_') && !FIELDS.contains(&k.as_str()))) {
            return Err(format!("{called}: a model has no {k}"));
        }
        Model::of(v).filter(|m| !m.sha256.is_empty() && file(&m.name)).ok_or_else(|| format!("{called}: a model has a name (a plain one that ends with {}), a folder (diffusion_models, loras ..), its bytes and its sha256", ENDINGS.join(" or ")))
    }

    pub fn says(&self) -> Json {
        let mut o = json!({"name": self.name, "folder": self.folder});
        if !self.sha256.is_empty() {
            (o["bytes"], o["sha256"]) = (json!(self.bytes), json!(self.sha256));
        }
        if !self.with.is_empty() {
            o["with"] = json!(self.with);
        }
        o
    }

    /// Its name without the folders before it.
    pub fn leaf(&self) -> &str {
        self.name.rsplit(['/', '\\']).next().unwrap_or(&self.name)
    }
}

/// A model that can be fetched, found by the hash of the original: the compressed file Korat holds, or ([`THEMSELVES`]) the original.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Held {
    repo: String,
    file: String,
    pub bytes: u64,
    /// of the file that comes
    pub sha256: String,
    /// It comes as its publisher has it.
    pub original: bool,
    pub licence: String,
    /// The licence forbids commercial use.
    pub noncommercial: bool,
}

impl Held {
    pub fn of(v: &Json) -> Option<Held> {
        let text = |k: &str| v[k].as_str().unwrap_or("").to_owned();
        let licence: String = crate::pure::text(&text("licence")).chars().filter(|c| !c.is_control()).take(80).collect();
        let h = Held { repo: text("repo"), file: text("file"), bytes: v["bytes"].as_u64()?, sha256: text("sha256"), original: v["original"] == true, licence, noncommercial: v["noncommercial"] == true };
        let there = if h.original { THEMSELVES.contains(&h.repo.as_str()) && h.file.split('/').all(part) && !h.file.ends_with(COMPRESSED) } else { part(&h.repo) && part(&h.file) && h.file.ends_with(COMPRESSED) };
        // (one without a licence is not offered: somebody forgot to look)
        (there && h.bytes > 0 && is_sha256(&h.sha256) && !h.licence.is_empty()).then_some(h)
    }

    /// What Korat's own catalogue says of a file (`from`: its address), if it is one that is fetched as it is.
    pub fn itself(v: &Json) -> Option<Held> {
        let (repo, file) = v["from"].as_str()?.strip_prefix("https://huggingface.co/")?.split_once("/resolve/main/")?;
        Held::of(&json!({"repo": repo, "file": file, "bytes": v["bytes"], "sha256": v["sha256"], "original": true, "licence": v["licence"], "noncommercial": v["noncommercial"]}))
    }

    pub fn says(&self) -> Json {
        let mut o = json!({"repo": self.repo, "file": self.file, "bytes": self.bytes, "sha256": self.sha256, "licence": self.licence, "noncommercial": self.noncommercial});
        if self.original {
            o["original"] = json!(true);
        }
        o
    }

    /// Where it is: in the projects of that account, or in its publisher's.
    pub fn url(&self, account: &str) -> Option<String> {
        if self.original { Some(format!("https://huggingface.co/{}/resolve/main/{}", self.repo, self.file)) } else { at(account, &self.repo, &self.file) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn over(n: u64, f: impl Fn(u64) + Sync) {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
        std::thread::scope(|s| (0..cores).for_each(|c| { let f = &f; s.spawn(move || (c..n).step_by(cores as usize).for_each(f)); }));
    }

    /// Every way to go on from `https://` in seven of the signs that decide where an address leads, before and behind the name of a site: what is let
    /// through leads, however it is read, to that site or a host beneath it.
    #[test]
    fn every_way_on_stays_with_the_sites() {
        const SIGNS: [&str; 10] = ["a", ".", "-", "@", ":", "/", "\\", "?", "#", "hf.co"];
        over(10u64.pow(6), |n| {
            let parts: Vec<&str> = (0..6).map(|i| SIGNS[(n / 10u64.pow(i) % 10) as usize]).collect();
            for len in 1..=6 {
                let url = format!("https://{}", parts[..len].concat());
                if !leads(&url) { continue }
                // (as a browser reads it: up to the first of these, what stands before an @ is a login, what follows a : a port)
                let host = url[8..].split(['/', '\\', '?', '#']).next().unwrap();
                assert!(!host.contains(['@', ':']) && (host == "hf.co" || host.ends_with(".hf.co")), "{url}");
            }
        });
        for yes in ["https://huggingface.co/a", "https://us.aws.cdn.hf.co/xet-bridge-us/6a?X-Amz=1%2F2&x=y", "https://cas-bridge.xethub.hf.co/x"] {
            assert!(leads(yes), "{yes}");
        }
        for no in ["http://huggingface.co/a", "https://huggingface.co.evil.com/a", "https://evilhf.co/a", "https://.hf.co/", "https://hf.co@evil.com/", "https://evil.com/hf.co", "https://hf.co:8443/", "https://hf-mirror.com/a/b", "https://modelscope.cn/a", ""] {
            assert!(!leads(no), "{no}");
        }
    }

    /// Every name of up to seven of the signs that matter, with each ending: none that is let in has a folder, is hidden, or is a device or a drive.
    #[test]
    fn every_name_is_one_file_s() {
        const SIGNS: [char; 7] = ['.', '/', '\\', ':', 'a', ' ', '\0'];
        over(7u64.pow(7), |n| {
            for len in 0..=7u32 {
                if n >= 7u64.pow(len) { continue }
                let name: String = (0..len).map(|i| SIGNS[(n / 7u64.pow(i) % 7) as usize]).collect();
                for end in ["", ".safetensors", ".gguf", ".json", ".pt", ".korat"] {
                    let name = format!("{name}{end}");
                    if !file(&name) { continue }
                    assert!(!name.contains(['/', '\\', ':', '\0']) && !name.starts_with('.') && ENDINGS.contains(&end) && name.contains('a'), "{name:?}");
                }
            }
        });
        assert!(file("qwen_image_2.1_bf16.safetensors") && file("Qwen3.8-27B-Q4_0.gguf") && file("模型.gguf"));
        for no in ["", ".safetensors", "a/b.gguf", "../a.gguf", "a.json", "a.gguf.korat", "a.pt", "a.pth", "a.ckpt", "a.bin", "a.pkl", "a.safetensors.exe", "a.safetensors ", "a.SAFETENSORS", "a.py"] {
            assert!(!file(no), "{no:?}");
        }
    }

    #[test]
    fn a_model_is_known_by_its_hash() {
        let sha = "ab".repeat(32);
        let v = json!({"name": "a.gguf", "folder": "llm", "bytes": 5, "sha256": sha});
        assert_eq!(Model::whole(&v).unwrap().says(), v);
        // (where a workflow says it is has no part in it)
        let mut w = v.clone();
        w["url"] = json!("https://evil.com/a.gguf");
        assert_eq!(Model::of(&w).unwrap().says(), v);
        assert!(Model::whole(&w).is_err());
        for (k, bad) in [("sha256", json!("x")), ("sha256", Json::Null), ("bytes", json!(0)), ("bytes", json!("5")), ("name", json!("a.pt"))] {
            let mut w = v.clone();
            w[k] = bad;
            assert_eq!((Model::of(&w).unwrap().sha256.as_str(), Model::whole(&w).is_err()), ("", true), "{k}");
        }
        for (k, bad) in [("name", json!("")), ("folder", json!("../x")), ("folder", json!(""))] {
            let mut w = v.clone();
            w[k] = bad;
            assert!(Model::of(&w).is_none(), "{k}");
        }
        assert!(Model::whole(&json!({"name": "x/a.gguf", "folder": "llm", "bytes": 5, "sha256": sha})).is_err());

        let h = json!({"repo": "qwen", "file": "a.gguf.korat", "bytes": 4, "sha256": sha, "licence": "MIT", "noncommercial": false});
        assert_eq!((Held::of(&h).unwrap().says(), Held::of(&h).unwrap().url("korat").unwrap()), (h.clone(), "https://huggingface.co/korat/qwen/resolve/main/a.gguf.korat".to_owned()));
        assert_eq!((Held::of(&h).unwrap().url(""), index(""), index("korat").unwrap()), (None, None, "https://huggingface.co/korat/index/resolve/main/models.json".to_owned()));
        for (k, bad) in [("repo", json!("../x")), ("repo", json!("a/b")), ("file", json!("a.gguf")), ("file", json!("x/a.korat")), ("file", json!("a?.korat")), ("bytes", json!(0)), ("sha256", json!("x")), ("licence", json!(""))] {
            let mut w = h.clone();
            w[k] = bad;
            assert!(Held::of(&w).is_none(), "{k}");
        }
    }

    #[test]
    fn a_plugin_comes_from_its_author_s_releases() {
        for good in ["korat-org/Korat", "a/b.c_d-1"] { assert!(repo(good), "{good}"); }
        for bad in ["", "a", "a/", "/b", "a/b/c", "a/..", "a b/c", "a/b?", "ä/b", "a/.", "{repo}/x", "a/{tag}"] { assert!(!repo(bad), "{bad}"); }
        let g = platform("github").unwrap();
        assert_eq!((platform(""), platform("example")), (Some(g), None));
        assert_eq!(g.file("who/grain", None, "korat.json").unwrap(), "https://github.com/who/grain/releases/latest/download/korat.json");
        assert_eq!(g.file("who/grain", Some("v1.0.0"), "grain.wasm").unwrap(), "https://github.com/who/grain/releases/download/v1.0.0/grain.wasm");
        for (of, tag, file) in [("who/grain", Some(".."), "x.wasm"), ("who/grain", Some("a/b"), "x.wasm"), ("who/grain", None, "../x"), ("who/grain", None, "x?y"), ("who/grain", Some(""), "x"), ("who", None, "x"), ("who/grain", Some("v%2f"), "x")] {
            assert!(g.file(of, tag, file).is_none(), "{of} {tag:?} {file}");
        }
    }

    /// Of every platform there is: it lets its own addresses through and nobody else's.
    #[test]
    fn a_platform_hands_out_its_own_files() {
        for p in &PLATFORMS {
            assert!(part(p.name) && [p.page, p.latest, p.tagged].iter().all(|t| t.starts_with("https://") && t.contains("{repo}")) && p.latest.contains("{file}") && p.tagged.contains("{tag}") && p.tagged.contains("{file}"));
            assert!(p.goes(&p.page("a/b").unwrap()) && p.goes(&p.file("a/b", None, "c").unwrap()) && p.goes(&p.file("a/b", Some("t"), "c").unwrap()), "{}", p.name);
            for h in p.hosts.iter().chain(p.under) {
                for bad in [format!("http://{h}/"), format!("https://{h}.evil.com/"), format!("https://evil{h}/"), format!("https://evil.com/.{h}"), format!("https://me@{h}/"), format!("https://{h}:81/"), format!("https://evil.com\\.{h}/"), format!("https://a.b.{h}/")] {
                    assert!(!p.goes(&bad), "{bad}");
                }
            }
            for u in p.under { assert!(p.goes(&format!("https://a-1.{u}/x?sig=1")) && (p.goes(&format!("https://{u}/")) == p.hosts.contains(u)) && !p.goes(&format!("https://.{u}/"))); }
        }
    }
}
