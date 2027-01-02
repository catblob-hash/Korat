//! Version-scoped plugin registry. Every host serves the same pinned file for a given version.
//! KORAT_PLUGINS_INDEX names an explicit local development catalogue.
use super::get::{self, Fault};
use crate::plugins::NodeDetail;
use korat_plugin_host::source::{self, is_sha256};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::LazyLock;

static PACKAGED: LazyLock<Index> = LazyLock::new(|| {
    Index::read(include_bytes!("../../../plugins/catalog.json"), "", false).expect("packaged plugin registry")
});

pub const AT: &str = "https://getkorat.com/plugins.json";
/// The same file, for where that host is not reached.
pub(super) const MIRROR: &str = "https://raw.githubusercontent.com/korat-org/Korat/main/plugins/catalog.json";
const SCHEMA: u32 = 2;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Index {
    schema: u32,
    pub(super) updated: String,
    pub plugins: Vec<Entry>,
    /// Where it is, up to its name: relative addresses start there. (Of Korat's own: nowhere, it has none.)
    #[serde(skip)]
    base: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Entry {
    pub name: String,
    pub title: String,
    pub about: String,
    /// The title and the rest in other languages, as in a plugin's own definition.
    pub words: Value,
    pub author: String,
    pub licence: String,
    pub home: String,
    pub official: bool,
    project: Value,
    mirrors: Vec<Value>,
    pub tags: Vec<String>,
    pub readme_url: String,
    pub readme_sha256: String,
    pub readme_bytes: u64,
    pub stats_updated: String,
    preview: Value,
    preview_unavailable: bool,
    /// Versions Korat's authors do not let through.
    pub blocked: Vec<String>,
    /// From its manifest.
    pub versions: Vec<Version>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Location {
    pub platform: String,
    pub repo: String,
    pub tag: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub downloads: Option<u64>,
}

/// Counts are snapshots of the version's .wasm asset, never estimates.
/// Keep a measured zero distinguishable from an unmetered mirror.
#[derive(Default)]
struct Downloads {
    count: Option<u64>,
    incomplete: bool,
}

impl Downloads {
    fn add(&mut self, count: Option<u64>) {
        match count {
            Some(n) => self.count = Some(self.count.unwrap_or(0) + n),
            None => self.incomplete = true,
        }
    }

    fn put(&self, row: &mut Value) {
        if let Some(n) = self.count {
            row["downloads"] = json!(n);
        }
        row["downloads_partial"] = json!(self.incomplete || self.count.is_none());
    }
}

#[derive(Clone, Debug, Deserialize)]
struct Asset {
    file: String,
    bytes: u64,
    sha256: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Version {
    files: Option<Vec<Asset>>,
    licence: String,
    pub sources: Vec<Location>,
    pub nodes: Vec<NodeDetail>,
    pub version: String,
    pub file: String,
    pub sha256: String,
    pub bytes: u64,
    /// The least `api` of a backend it runs with.
    pub api: u32,
    /// The addresses outside Korat's list that it asks or links to: its file names no other.
    pub sites: Vec<String>,
    /// The kernels it is written for (kernels.rs): `needs` of its definition.
    pub needs: Value,
    pub date: String,
    /// stable | beta | withdrawn
    pub channel: String,
}

pub fn valid_version(version: &str) -> bool {
    let mut numbers = version.split('.');
    (0..3).all(|_| numbers.next().is_some_and(|n| n.parse::<u32>().is_ok_and(|k| k.to_string() == n))) && numbers.next().is_none()
}

impl Version {
    /// Auxiliary files are verified at registration. Only the primary .wasm
    /// is installed, and it must have the same pin in both representations.
    fn valid_files(&self) -> bool {
        let Some(files) = &self.files else { return true };
        let mut names = std::collections::HashSet::new();
        let mut primary = false;
        let mut space = korat_plugin_host::LARGEST as u64;
        if !(1..=12).contains(&files.len()) { return false; }
        for f in files {
            if !source::part(&f.file) || f.file.starts_with('.') || !names.insert(f.file.to_ascii_lowercase()) ||
                !is_sha256(&f.sha256) || !(1..=space).contains(&f.bytes) {
                return false;
            }
            space -= f.bytes;
            if f.file.to_ascii_lowercase().ends_with(".wasm") {
                if primary || (f.file.as_str(), f.bytes, &f.sha256) != (self.file.as_str(), self.bytes, &self.sha256) {
                    return false;
                }
                primary = true;
            }
        }
        primary
    }

    fn compatible(&self, api: u32) -> bool {
        self.api <= api && crate::kernels::lacks(&self.needs).is_none()
    }

    fn says(&self) -> Value {
        let mut sources = Vec::new();
        for source in &self.sources {
            if !sources.contains(&source.platform) {
                sources.push(source.platform.clone());
            }
        }
        let mut row = json!({"version": self.version, "sha256": self.sha256, "bytes": self.bytes,
               "sites": self.sites, "date": self.date, "channel": self.channel,
               "sources": sources, "repositories": self.sources, "nodes": self.nodes});
        if !self.licence.is_empty() { row["licence"] = json!(self.licence); }
        let mut counts = Downloads::default();
        for source in &self.sources {
            counts.add(source.downloads);
        }
        counts.put(&mut row);
        row
    }
}

/// Versions as numbers, for "is newer" ("0.10.0" after "0.9.3").
fn key(v: &str) -> Vec<u64> {
    v.split(['.', '-', '+']).map(|p| p.parse().unwrap_or(0)).collect()
}

/// `KORAT_DEV_SITES`, in a debug build: a server that stands for every host, for tests.
fn asked(url: &str) -> (String, bool) {
    match std::env::var("KORAT_DEV_SITES").ok().filter(|_| cfg!(debug_assertions)) {
        Some(d) => (format!("{d}/{}", url.trim_start_matches("https://")), true),
        None => (url.to_owned(), false),
    }
}

impl Entry {
    /// The versions there are, the newest first: stable ones before any other.
    fn offered(&self) -> Vec<&Version> {
        let mut all: Vec<&Version> = self.versions.iter().filter(|v| v.channel != "withdrawn" && !self.blocked.contains(&v.version) && is_sha256(&v.sha256) && (1..=korat_plugin_host::LARGEST as u64).contains(&v.bytes)).collect();
        all.sort_by_key(|v| std::cmp::Reverse((v.channel != "beta", key(&v.version))));
        all
    }

    /// A pinned install uses exactly the same eligibility rules as an automatic update.
    pub fn select(&self, api: u32, requested: Option<&str>) -> Option<&Version> {
        self.offered().into_iter().find(|v| requested.is_none_or(|r| v.version == r) && v.compatible(api))
    }

    pub fn version(&self, api: u32) -> Option<&Version> {
        self.select(api, None)
    }

    /// Registry-only information never comes from a module's self-description.
    fn describe(&self, row: &mut Value) {
        let mut total = Downloads::default();
        let mut repos = Vec::new();
        let mut by_repo = std::collections::HashMap::new();
        for v in &self.versions {
            if v.sources.is_empty() {
                total.incomplete = true;
            }
            for source in &v.sources {
                total.add(source.downloads);
                let key = (&source.platform, &source.repo);
                let pos = *by_repo.entry(key).or_insert_with(|| {
                    repos.push((key, Downloads::default()));
                    repos.len() - 1
                });
                repos[pos].1.add(source.downloads);
            }
        }
        row["repositories"] = repos.into_iter().map(|((platform, repo), counts)| {
            let mut r = json!({"platform": platform, "repo": repo});
            counts.put(&mut r);
            r
        }).collect();
        total.put(row);
        for (key, text) in [("title", &self.title), ("about", &self.about), ("author", &self.author),
                            ("licence", &self.licence), ("home", &self.home),
                            ("readme_url", &self.readme_url), ("stats_updated", &self.stats_updated)] {
            if !text.is_empty() {
                row[key] = json!(text);
            }
        }
        if (1..=16 * 1024).contains(&self.readme_bytes) && is_sha256(&self.readme_sha256) {
            row["readme_bytes"] = json!(self.readme_bytes);
            row["readme_sha256"] = json!(self.readme_sha256);
        }
        row["official"] = json!(self.official);
        row["tags"] = json!(self.tags);
    }

    /// A preview describes a pinned asset. No repository URL is requested.
    fn preview(&self) -> Option<Value> {
        let p = &self.preview;
        let (platform, repo, version) = (p["platform"].as_str()?, p["repo"].as_str()?, p["version"].as_str()?);
        let (sha256, bytes) = (p["sha256"].as_str()?, p["bytes"].as_u64()?);
        if p.get("path").is_some() || !matches!(platform, "github" | "gitlab" | "codeberg") ||
            !self.offered().iter().any(|v| v.version == version && v.sources.iter().any(|s| s.platform == platform && s.repo == repo)) ||
            !(1..=36 * 1024).contains(&bytes) || !is_sha256(sha256) {
            return None;
        }
        let mut image = json!({"platform":platform, "repo":repo, "version":version, "source":p["source"], "sha256":sha256, "bytes":bytes});
        match p["source"].as_str()? {
            "readme" => {
                if let (Some(id), Some(size)) = (p["dark_sha256"].as_str(), p["dark_bytes"].as_u64()) {
                    if is_sha256(id) && (1..=36 * 1024).contains(&size) {
                        image["dark_sha256"] = json!(id);
                        image["dark_bytes"] = json!(size);
                    }
                }
            }
            "owner" => {
                for key in ["stars", "forks"] {
                    if let Some(n) = p[key].as_u64() { image[key] = json!(n); }
                }
            }
            _ => return None,
        }
        Some(image)
    }

    fn says(&self, api: u32) -> Value {
        let offered = self.offered();
        let versions: Vec<Value> = offered.iter().filter(|v| v.compatible(api)).map(|v| v.says()).collect();
        let mut o = json!({"name": self.name, "hashes": self.versions.iter().map(|v| &v.sha256).collect::<Vec<_>>()});
        if let Some(default) = versions.first().and_then(Value::as_object) {
            o.as_object_mut().unwrap().extend(default.clone());
        } else {
            o["needs"] = json!(offered.iter().map(|v| v.api).min());
            o["nodes"] = json!([]);
        }
        o["versions"] = Value::Array(versions);
        // The top level describes the whole project, including previous versions.
        self.describe(&mut o);
        if let Some(preview) = self.preview() {
            o["preview"] = preview;
        } else if self.preview_unavailable || !self.preview.is_null() {
            // An incomplete fetch or rejected asset does not prove the project has no artwork.
            o["preview_unavailable"] = json!(true);
        }
        o
    }
}

impl Index {
    /// The table. `own`: one of somebody's own, on their machine or for tests.
    pub fn read(text: &[u8], base: &str, own: bool) -> Result<Index, String> {
        let mut i: Index = serde_json::from_slice(text).map_err(|e| format!("the table of plugins: {e}"))?;
        if i.schema == SCHEMA {
            let mut names = std::collections::HashSet::new();
            for p in &mut i.plugins {
                // Older mirrors still carry the short IDs. Only recognize the
                // originally published binaries, before checking names for duplicates.
                if let Some(e) = source::executor(&p.name).filter(|e| p.official && p.name != e.id) {
                    if p.name != e.repo || !p.versions.iter().all(|v| e.legacy_release(&v.version, &v.sha256)) {
                        return Err(format!("unverified former plugin ID {}", p.name));
                    }
                    p.name.clone_from(&e.id);
                    p.title.clone_from(&e.title);
                }
                if !crate::plugins::is_name(&p.name) || p.name == super::folder::DISABLED || !names.insert(p.name.clone()) || p.versions.is_empty() {
                    return Err(format!("invalid registry entry {}", p.name));
                }
                for title in [&mut p.title, &mut p.about] {
                    if let Some(en) = p.words["en"][title.as_str()].as_str().filter(|s| !s.trim().is_empty()) {
                        *title = en.to_owned();
                    }
                }
                let slug = source::executor(&p.name).map_or(p.name.as_str(), |e| &e.repo);
                let repo = format!("korat-org/korat-plugin-{slug}");
                let original = source::workflow_prefix(&p.name);
                let original_repo = format!("catblob-hash/korat-plugin-{original}");
                if p.official && !own && (p.home != format!("https://github.com/{repo}") ||
                    p.project["platform"] != "github" || p.project["repo"] != repo || p.project["owner_id"] != 376560853 ||
                    p.project["repo_id"].as_u64().is_none_or(|id| id == 0) ||
                    p.versions.iter().flat_map(|v| &v.sources).any(|s| s.platform != "korat" &&
                        !std::iter::once(&p.project).chain(&p.mirrors).any(|r| r["platform"] == s.platform && r["repo"] == s.repo))) {
                    return Err(format!("invalid official project {}", p.name));
                }
                if !p.readme_url.is_empty() && (!p.readme_url.starts_with("https://") || p.readme_url.contains(['\\', '@']) ||
                    p.readme_url.chars().any(|c| c.is_control() || c.is_whitespace())) {
                    return Err(format!("invalid README URL {}", p.name));
                }
                let mut total = 0u64;
                let mut versions = std::collections::HashSet::new();
                for v in &mut p.versions {
                    let mut keys = std::collections::HashSet::new();
                    let mut locations = std::collections::HashSet::new();
                    for s in &v.sources {
                        if !locations.insert((&s.platform, &s.repo, &s.tag)) ||
                           (s.platform == "korat" && (!p.official || (s.repo != repo &&
                                !(v.version == "1.0.0" && s.tag == "v1.0.0" && s.repo == original_repo)))) {
                            return Err(format!("invalid source {} {}", p.name, v.version));
                        }
                        total = total.checked_add(s.downloads.unwrap_or(0)).ok_or("invalid download total")?;
                    }
                    if !valid_version(&v.version) || !v.valid_files() || v.nodes.iter_mut().any(|n| !n.qualify(&p.name) || !keys.insert(n.key.clone())) || !versions.insert(&v.version) || !is_sha256(&v.sha256) ||
                        !(1..=korat_plugin_host::LARGEST as u64).contains(&v.bytes) ||
                        !matches!(v.channel.as_str(), "stable" | "beta" | "withdrawn") ||
                        !source::part(&v.file) || !v.file.ends_with(".wasm") ||
                        (!own && v.sources.is_empty()) || v.sources.len() > 12 || v.sources.iter().any(|l|
                            source::platform(&l.platform).and_then(|h| h.file(&l.repo, Some(&l.tag), &v.file)).is_none() || l.platform.is_empty()) {
                        return Err(format!("invalid release {} {}", p.name, v.version));
                    }
                }
            }
            i.base = base.trim_end_matches('/').to_owned();
            return Ok(i);
        }
        Err(format!("unsupported plugin catalogue schema {}, expected {SCHEMA}", i.schema))
    }

    /// A custom development catalogue cannot grant an official identity.
    /// Rehosting an already published version must preserve its original bytes.
    pub(super) fn check_identity(&mut self, custom: bool) -> Result<(), String> {
        for p in &mut self.plugins {
            if source::current_id(&p.name) != p.name {
                return Err(format!("reserved plugin name {}", p.name));
            }
            let Some(pin) = PACKAGED.entry(&p.name).filter(|e| e.official) else {
                if p.official && !custom {
                    return Err(format!("unrecognized official identity {}", p.name));
                }
                p.official = false;
                continue;
            };
            if !p.official || p.home != pin.home || (!custom && p.project != pin.project) {
                return Err(format!("reserved plugin name {}", p.name));
            }
            for v in &p.versions {
                let known = pin.versions.iter().find(|k| k.version == v.version);
                if known.map_or(custom, |k| k.sha256 != v.sha256 || k.bytes != v.bytes) {
                    return Err(format!("unverified official release {} {}", p.name, v.version));
                }
            }
            // Keep the excerpt and its artwork together when an older mirror still serves the wordmark.
            if !p.preview_unavailable && p.project == pin.project && is_sha256(&p.readme_sha256)
                && source::replaces_wordmark(&p.preview, &pin.preview)
                && p.versions.iter().any(|v| pin.preview["version"] == v.version) {
                p.preview.clone_from(&pin.preview);
                p.readme_sha256.clone_from(&pin.readme_sha256);
                p.readme_bytes = pin.readme_bytes;
            }
        }
        Ok(())
    }

    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.plugins.iter().find(|p| p.name == name)
    }

    /// The version there is to have in the place of one that is here, if it is a newer one.
    pub fn newer(&self, name: &str, has: &str, api: u32) -> Option<&Version> {
        self.entry(name)?.version(api).filter(|v| key(&v.version) > key(has))
    }

    pub fn says(&self, api: u32) -> Value {
        self.plugins.iter().map(|p| p.says(api)).collect()
    }

    pub fn listing(&self, compact: bool, stale: bool) -> Value {
        let mut entries = self.says(crate::bare::API);
        if compact {
            for p in entries.as_array_mut().unwrap() {
                p.as_object_mut().unwrap().remove("nodes");
                for v in p["versions"].as_array_mut().unwrap() {
                    for n in v["nodes"].as_array_mut().unwrap() {
                        if n["en"] == n["title"] {
                            n.as_object_mut().unwrap().remove("en");
                        }
                    }
                }
            }
        }
        json!({"plugins":entries,"updated":self.updated,"compact":compact,"stale":stale})
    }

    /// The file of a version of a plugin, checked (blocking). `on` hears how much is there, and says whether to go on.
    pub(super) fn download(&self, to: &Path, name: &str, v: &Version, official: bool, preferred: &str, on: &mut dyn FnMut(u64) -> bool) -> Result<Vec<u8>, Fault> {
        std::fs::create_dir_all(to)?;
        let b = self.file(v, preferred, on)?;
        // (it is what the index says: the plugin, its version, and the addresses its user was told of)
        let r = korat_plugin_host::read(&b)?;
        let more: Vec<String> = crate::plugins::outside(&r.says).into_iter().filter(|s| !v.sites.contains(s)).collect();
        if r.says["name"] != name || r.says["version"] != v.version.as_str() {
            return Err(Fault::Said(format!("the file is {} {}, not {} {}", r.says["name"], r.says["version"], name, v.version)));
        }
        if !more.is_empty() {
            return Err(Fault::Said(format!("it asks addresses the index does not name: {}", more.join(", "))));
        }
        crate::plugins::check_in(to, name, b.clone())?;
        if official {
            remember(to, name, v)?;
        }
        Ok(b)
    }

    pub fn file(&self, v: &Version, preferred: &str, on: &mut dyn FnMut(u64) -> bool) -> Result<Vec<u8>, Fault> {
        if !v.sources.is_empty() {
            let mut sources: Vec<_> = v.sources.iter().collect();
            sources.sort_by_key(|s| (s.platform != preferred, source::platform_rank(&s.platform)));
            let mut errors = Vec::new();
            for l in sources {
                let host = source::platform(&l.platform).ok_or("unsupported repository")?;
                let url = host.file(&l.repo, Some(&l.tag), &v.file).ok_or("invalid plugin location")?;
                let mut locations = vec![url.clone()];
                if l.platform == "korat" {
                    locations.push(url.replacen("https://getkorat.com/", "https://korat-org.github.io/Korat/", 1));
                }
                for location in locations {
                    let (at, local) = asked(&location);
                    match get::plugin(&at, v.bytes, &|u| local || if location == url { host.goes(u) } else { u == location }, on) {
                        Ok(b) if b.len() as u64 == v.bytes && korat_plugin_host::id_of(&b) == v.sha256 => return Ok(b),
                        Ok(_) => errors.push(format!("{} SHA-256 or length mismatch", l.platform)),
                        Err(Fault::Stopped) => return Err(Fault::Stopped),
                        Err(e) => errors.push(format!("{} {}", l.platform, said(e))),
                    }
                }
            }
            return Err(Fault::Said(errors.join(", ")));
        }
        let at = format!("{}/{}", self.base, v.file);
        let b = if self.base.contains("://") {
            get::plugin(&at, v.bytes, &|u| u == at, on)?
        } else {
            let f = std::fs::File::open(at)?;
            use std::io::Read;
            let mut b = Vec::new();
            f.take(v.bytes + 1).read_to_end(&mut b)?;
            b
        };
        if b.len() != v.bytes as usize || korat_plugin_host::id_of(&b) != v.sha256 {
            return Err(Fault::Said("SHA-256 or length mismatch".into()));
        }
        Ok(b)
    }
}

/// Display metadata is tied to immutable content. Reading the installed list
/// never fetches a registry, a README, or a repository statistics endpoint.
pub(super) fn describe_installation(row: &mut Value) {
    let Some(name) = row["name"].as_str() else { return };
    let current = super::cached();
    let Some(entry) = current.as_deref().and_then(|i| i.entry(name)).or_else(|| PACKAGED.entry(name)) else { return };
    let Some(v) = entry.versions.iter().find(|v| row["version"] == v.version && row["module"] == v.sha256 && row["bytes"] == v.bytes) else { return };
    entry.describe(row);
    if !v.licence.is_empty() { row["licence"] = json!(v.licence); }
    if !v.nodes.is_empty() {
        row["node_details"] = json!(v.nodes);
    }
}

/// Newly released official versions can be used offline after a verified
/// install. Keep the approval outside the plugin's writable data directory.
pub(super) fn remember(dir: &Path, name: &str, v: &Version) -> Result<(), Fault> {
    if PACKAGED.entry(name).is_some_and(|p| p.versions.iter().any(|k| k.sha256 == v.sha256)) {
        return Ok(());
    }
    let records = dir.join(".verified");
    std::fs::create_dir_all(&records)?;
    let file = records.join(&v.sha256);
    if !file.exists() {
        use std::io::Write;
        std::fs::File::create_new(file)?.write_all(v.api.to_string().as_bytes())?;
    }
    Ok(())
}

/// Enabling a file manually must not circumvent the same version checks
/// used during installation. The module itself cannot award a badge.
pub(crate) fn check_activation(dir: &Path, read: &korat_plugin_host::Read, bytes: usize) -> Result<(), String> {
    let name = read.says["name"].as_str().unwrap_or("");
    if source::current_id(name) != name {
        return Err(format!("retired official plugin {name}: SHA-256 mismatch"));
    }
    let version = read.says["version"].as_str().unwrap_or("");
    let current = super::cached();
    let entry = current.as_deref().and_then(|i| i.entry(name)).or_else(|| PACKAGED.entry(name));
    let official = entry.is_some_and(|p| p.official);
    if read.says["official"] == true && !official {
        return Err(format!("unverified official plugin {name}"));
    }
    if !read.says["api"].is_null() && !read.says["api"].as_u64().is_some_and(|n| n <= u64::from(crate::bare::API)) {
        return Err(format!("{name} needs a different service API"));
    }
    let Some(p) = entry else { return Ok(()) };
    if p.blocked.iter().any(|b| b == version) {
        return Err(format!("{name} {version} is blocked"));
    }
    if let Some(v) = p.versions.iter().find(|v| v.version == version) {
        if v.channel == "withdrawn" || !v.compatible(crate::bare::API) {
            return Err(format!("{name} {version} is unavailable or incompatible"));
        }
        if v.sha256 != read.id || v.bytes != bytes as u64 {
            return Err(format!("{name} {version} SHA-256 or length mismatch"));
        }
    } else if official {
        let known = std::fs::read_to_string(dir.join(".verified").join(&read.id)).ok()
            .and_then(|s| s.parse::<u32>().ok()).is_some_and(|api| api <= crate::bare::API);
        if !known {
            return Err(format!("unverified official release {name} {version}"));
        }
    }
    Ok(())
}

pub fn said(f: Fault) -> String {
    match f {
        Fault::Stopped => "stopped".into(),
        Fault::Gated => "whoever has it wants a sign-in".into(),
        Fault::Said(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_backend_gets_the_newest_version_it_runs() {
        let v = |version: &str, api: u32, channel: &str| json!({"version": version, "file": format!("p-{version}.wasm"), "sha256": "a".repeat(64), "bytes": 9, "api": api, "sites": [], "date": "2026-12-31", "channel": channel});
        let one = |name: &str, versions: Value| json!({"name": name, "title": "T", "author": "a", "licence": "MIT", "home": "https://github.com/who/a", "official": true, "versions": versions, "blocked": ["1.11.0"]});
        let text = json!({"schema": 2, "plugins": [
            one("a", json!([v("1.9.0", 6, "stable"), v("1.10.0", 7, "stable"), v("1.11.0", 6, "stable"), v("2.0.0", 6, "beta"), v("3.0.0", 6, "withdrawn")])),
            one("beta", json!([v("0.1.0", 6, "beta")])), one("later", json!([v("1.0.0", 9, "stable")]))
        ]});
        let i = Index::read(text.to_string().as_bytes(), "https://a.com/x/", true).unwrap();
        assert_eq!(i.plugins.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["a", "beta", "later"]);
        let of = |name: &str, api: u32| i.entry(name).unwrap().version(api).map(|v| v.version.clone());
        assert_eq!([of("a", 7), of("a", 6), of("beta", 7), of("later", 7), i.newer("no-hash", "0.0.0", 7).map(|v| v.version.clone())], [Some("1.10.0".into()), Some("1.9.0".into()), Some("0.1.0".into()), None, None]);
        let says = i.says(7);
        assert_eq!((&says[0]["version"], says[0]["hashes"].as_array().unwrap().len(), &says[2]["needs"], &says[2]["version"]), (&json!("1.10.0"), 5, &json!(9), &Value::Null));
        assert_eq!(says[0]["home"], "https://github.com/who/a");
        let offered = |api| i.says(api)[0]["versions"].as_array().unwrap().iter().map(|v| v["version"].clone()).collect::<Vec<_>>();
        assert_eq!(offered(7), ["1.10.0", "1.9.0", "2.0.0"]);
        assert_eq!(offered(6), ["1.9.0", "2.0.0"]);
        assert_eq!(says[2]["versions"], json!([]));
        assert_eq!(says[2]["nodes"], json!([]));
        let a = i.entry("a").unwrap();
        assert_eq!(a.select(7, Some("1.9.0")).unwrap().version, "1.9.0");
        for hidden in ["1.11.0", "3.0.0", "5.0.0"] {
            assert!(a.select(7, Some(hidden)).is_none());
        }
        assert!(a.select(6, Some("1.10.0")).is_none());
        for bad in ["", "1", "1.0", "1.00.0", "1.2.3.4", "v1.2.3", "1.2.3-beta", "../1"] {
            assert!(!valid_version(bad));
        }
        let newer = |name: &str, has: &str| i.newer(name, has, 7).map(|v| v.version.as_str());
        assert_eq!([newer("a", "1.9.0"), newer("a", "1.10.0"), newer("a", "2.0.0"), newer("later", "0.1.0"), newer("nobody", "1.0.0")], [Some("1.10.0"), None, None, None, None]);
        assert!(Index::read(br#"{"schema":1,"plugins":[]}"#, "", false).is_err());
        assert!(Index::read(b"<html>", "", false).is_err());
        let mut bad = text.clone();
        bad["plugins"][0]["versions"][1]["version"] = json!("1.9.0");
        assert!(Index::read(bad.to_string().as_bytes(), "", true).is_err());
        bad = text.clone();
        bad["plugins"][0]["versions"][0]["sha256"] = json!("invalid");
        assert!(Index::read(bad.to_string().as_bytes(), "", true).is_err());
    }

    #[test]
    fn one_version_has_one_pin_and_only_measured_downloads() {
        let id = "a".repeat(64);
        let item = json!({"file":"film.wasm","bytes":12,"sha256":id});
        let source = json!({"platform":"github","repo":"who/film","tag":"v1"});
        let version = json!({"version":"1.0.0","file":"film.wasm","bytes":12,"sha256":id,
            "channel":"stable","files":[item],"sources":[source]});
        let doc = json!({"schema":2,"plugins":[{"name":"film","versions":[version]}]});
        let read = |d: &Value| Index::read(d.to_string().as_bytes(), "", false);
        let report = read(&doc).unwrap().says(7);
        assert!(report[0].get("preview").is_none());
        assert!(report[0].get("preview_unavailable").is_none());
        let mut offline = doc.clone();
        offline["plugins"][0]["preview_unavailable"] = json!(true);
        assert_eq!(read(&offline).unwrap().says(7)[0]["preview_unavailable"], true);
        let mut image = doc.clone();
        image["plugins"][0]["preview"] = json!({"platform":"github","repo":"who/film","version":"1.0.0",
            "path":format!("catalog/{id}.jpg"),"sha256":id,"bytes":36 * 1024});
        let shown = |d: &Value| read(d).unwrap().says(7)[0]["preview"].clone();
        assert!(shown(&image).is_null());
        image["plugins"][0]["preview"].as_object_mut().unwrap().remove("path");
        image["plugins"][0]["preview"]["source"] = json!("readme");
        image["plugins"][0]["preview"]["dark_sha256"] = json!("b".repeat(64));
        image["plugins"][0]["preview"]["dark_bytes"] = json!(100);
        assert_eq!(shown(&image), image["plugins"][0]["preview"]);
        let mut card = image.clone();
        let data = &mut card["plugins"][0]["preview"];
        data["source"] = json!("owner");
        data["stars"] = json!(0);
        data["forks"] = json!(12);
        data["avatar_url"] = json!("https://outside.example/image");
        let shown_card = shown(&card);
        assert_eq!(shown_card["stars"], 0);
        assert_eq!(shown_card["forks"], 12);
        assert!(shown_card["dark_sha256"].is_null() && shown_card["avatar_url"].is_null());
        for (key, value) in [
            ("bytes", json!(36 * 1024 + 1)), ("sha256", json!("invalid")),
            ("repo", json!("wrong/path")), ("source", json!("og:image")), ("version", json!("1.1.0")),
            ("path", json!("preview.png")),
        ] {
            let mut invalid = image.clone();
            invalid["plugins"][0]["preview"][key] = value;
            assert!(shown(&invalid).is_null());
        }
        assert!(report[0]["downloads"].is_null() && report[0]["versions"][0]["downloads"].is_null());
        assert_eq!(report[0]["downloads_partial"], true);
        for bad in [json!([]), json!([item,item]), json!([{"file":"film.wasm","bytes":13,"sha256":id}]),
                    json!([{"file":"film.wasm","bytes":12,"sha256":"b".repeat(64)}]),
                    json!([item,{"file":"../x","bytes":2,"sha256":id}])] {
            let mut altered = doc.clone();
            altered["plugins"][0]["versions"][0]["files"] = bad;
            assert!(read(&altered).is_err());
        }
        let mut altered = doc.clone();
        altered["plugins"][0]["readme_sha256"] = json!(id);
        altered["plugins"][0]["readme_bytes"] = json!(16385);
        assert!(read(&altered).unwrap().says(7)[0]["readme_bytes"].is_null());
        altered["plugins"][0]["versions"][0]["sources"] = json!([source,source]);
        assert!(read(&altered).is_err());
        let mut altered = doc;
        altered["plugins"][0]["official"] = json!(true);
        altered["plugins"][0]["home"] = json!("https://github.com/korat-org/korat-plugin-film");
        assert!(read(&altered).is_err());
    }

    #[test]
    fn official_versions_may_ship_from_an_authorized_peer_alone() {
        let mut data = serde_json::from_slice::<Value>(include_bytes!("../../../plugins/catalog.json")).unwrap();
        let peer = json!({"platform":"codeberg","repo":"owner/release","repo_id":456,"owner_id":123});
        let first = &mut data["plugins"][0];
        first["mirrors"] = json!([peer]);
        first["versions"][0]["sources"] = json!([{"platform":"codeberg","repo":"owner/release","tag":"v1.0.0"}]);
        let read = |doc: &Value| Index::read(doc.to_string().as_bytes(), "", false);
        read(&data).unwrap().check_identity(false).unwrap();
        data["plugins"][0]["mirrors"] = json!([]);
        assert!(read(&data).is_err());
    }

    #[test]
    fn published_licenses_and_readme_are_bound_to_their_release() {
        let mut index = PACKAGED.clone();
        let name = "picture-and-video-model-executor";
        let picture = index.plugins.iter_mut().find(|p| p.name == name).unwrap();
        let report = picture.says(7);
        let released = |version: &str| report["versions"].as_array().unwrap().iter().find(|v| v["version"] == version).unwrap();
        assert_eq!(released("1.0.0")["licence"], "Apache-2.0");
        picture.preview["path"] = json!("legacy.png");
        picture.preview["wordmark"] = json!(true);
        picture.readme_sha256 = "b".repeat(64);
        let mut unrelated = index.clone();
        unrelated.check_identity(false).unwrap();
        assert!(unrelated.entry(name).unwrap().preview().is_none());
        let picture = index.plugins.iter_mut().find(|p| p.name == name).unwrap();
        picture.preview["sha256"] = json!("74b47d3f74349dd7d725e0274b844171a48dee93ebc2f4089e8fada97550e248");
        let mut different = index.clone();
        different.plugins.iter_mut().find(|p| p.name == name).unwrap().readme_sha256.clear();
        different.check_identity(false).unwrap();
        assert!(different.entry(name).unwrap().preview().is_none());
        index.check_identity(false).unwrap();
        assert_eq!(index.entry(name).unwrap().preview().unwrap(), report["preview"]);
        assert_eq!(index.entry(name).unwrap().readme_sha256, report["readme_sha256"]);
    }

    #[test]
    fn custom_registries_cannot_repin_an_official_version() {
        let mut local = PACKAGED.clone();
        local.check_identity(true).unwrap();
        let plugin = local.plugins.iter_mut().find(|p| p.official).unwrap();
        plugin.versions[0].sha256 = "0".repeat(64);
        assert!(local.check_identity(true).is_err());
        assert!(local.check_identity(false).is_err());
    }

    #[test]
    fn current_binaries_cannot_be_relabelled_with_a_former_id() {
        let mut old: Value = serde_json::from_slice(include_bytes!("../../../plugins/catalog.json")).unwrap();
        let p = old["plugins"].as_array_mut().unwrap().iter_mut().find(|p| p["official"] == true).unwrap();
        let e = source::executor(p["name"].as_str().unwrap()).unwrap();
        p["name"] = json!(e.repo);
        assert!(Index::read(&serde_json::to_vec(&old).unwrap(), "", false).is_err());
    }

    #[test]
    #[cfg(not(feature = "engine"))]
    #[ignore = "load all sets of release files without a GPU or kernel library"]
    fn official_release_files_load_under_the_current_ids() {
        let dir = std::path::PathBuf::from(std::env::var_os("KORAT_VERIFIED_MODULES").unwrap());
        for p in PACKAGED.plugins.iter().filter(|p| p.official) {
            for v in &p.versions {
                let bytes = std::fs::read(dir.join(&v.version).join(&v.file)).unwrap();
                let read = korat_plugin_host::read(&bytes).unwrap();
                assert_eq!(read.says["name"], p.name);
                assert_eq!(read.says["version"], v.version);
                assert_eq!(read.id, v.sha256);
                assert_eq!(bytes.len() as u64, v.bytes);
                korat_plugin_host::Plugin::load(&bytes, &read.id).unwrap();
                let activation = check_activation(&dir, &read, bytes.len());
                let check = crate::plugins::check_in(&dir, &p.name, bytes);
                if crate::kernels::lacks(&read.says["needs"]).is_some() {
                    assert!(activation.unwrap_err().contains("incompatible"));
                    assert!(check.unwrap_err().contains("incompatible"));
                } else {
                    activation.unwrap();
                    check.unwrap();
                }
            }
        }
    }

    /// The table of this repository names plugins that can be found.
    #[test]
    fn the_repository_s_table_is_true() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let text = std::fs::read(root.join("plugins/catalog.json")).unwrap();
        let (i, all) = (Index::read(&text, "", false).unwrap(), serde_json::from_slice::<Value>(&text).unwrap());
        assert_eq!(i.plugins.len(), all["plugins"].as_array().unwrap().len());
        for p in &i.plugins {
            assert!(!p.title.is_empty() && !p.about.is_empty() && !p.author.is_empty() && !p.licence.is_empty() && p.home.starts_with("https://"), "{}", p.name);
            if p.official {
                let e = source::executor(&p.name).unwrap();
                assert_eq!(p.name, e.id);
                assert_eq!(p.project["repo"], format!("korat-org/korat-plugin-{}", e.repo));
                assert!(p.title.ends_with(" Model Executor"));
            }
        }
    }
}
