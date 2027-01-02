//! An instance’s plugins and workflow requirements. The native client manages
//! no-engine folders directly. Other instances use their server or its CLI.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Weak};
use std::time::Duration;

use fluent::el::repaint;
use korat_plugin_host::source::{Held, Model};
use serde_json::{Value, json};

use crate::app::{App, Dialog};
use crate::conn::{ConnSettings, Link};
use crate::graph::library::{self, Library};
use crate::graph::needs;
use crate::net::Endpoint;
use crate::ui::el::toast_error;

pub mod assets;
pub mod accounts;
pub mod author;

#[derive(Default, Clone, Debug, PartialEq)]
pub enum Preview {
    Readme { image: String, dark: Option<String> },
    Owner { avatar: String, repo: String, platform: String, version: String, stars: Option<u64>, forks: Option<u64> },
    #[default]
    Unavailable,
}

#[derive(Default, Clone, Debug, PartialEq)]
pub struct Media {
    pub preview: Preview,
    pub document: String,
}

fn media(v: &Value) -> Media {
    let hash = |field: &Value| field.as_str().filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())).unwrap_or("").to_ascii_lowercase();
    let image = &v["preview"];
    let id = hash(&image["sha256"]);
    let repo = image["repo"].as_str().unwrap_or_default();
    let platform = image["platform"].as_str().unwrap_or_default();
    let preview = match image["source"].as_str() {
        _ if id.is_empty() || v["preview_unavailable"] == true || image.get("path").is_some() => Preview::Unavailable,
        Some("readme") => {
            let dark = hash(&image["dark_sha256"]);
            Preview::Readme { image: id, dark: (!dark.is_empty()).then_some(dark) }
        }
        Some("owner") if matches!(platform, "github" | "gitlab" | "codeberg") && korat_plugin_host::source::repo(repo) => Preview::Owner {
            avatar: id, repo: repo.to_owned(), platform: platform.to_owned(),
            version: image["version"].as_str().unwrap_or_default().to_owned(),
            stars: image["stars"].as_u64(), forks: image["forks"].as_u64(),
        },
        _ => Preview::Unavailable,
    };
    Media { preview, document: hash(&v["readme_sha256"]) }
}


/// The key stays the same in workflows, independent of the UI language.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeInfo {
    pub key: String,
    pub title: String,
    pub en: String,
    /// Old workflow node labels remain searchable without changing catalog copy.
    pub(crate) search_alias: String,
}

impl NodeInfo {
    pub fn matches(&self, query: &str) -> bool {
        let terms = terms(query);
        terms.iter().any(|(kind,_)| *kind == ' ') && self.score(&terms).is_some()
    }

    fn score(&self, terms: &[(char, String)]) -> Option<usize> {
        let fields = [folded(&self.key), folded(&self.title), folded(&self.en), folded(&self.search_alias)];
        terms.iter().filter(|(kind, _)| *kind == ' ').map(|(_, term)| {
            fields.iter().filter_map(|field| weight(field, term, 75)).max()
        }).sum()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Repository {
    pub platform: String,
    pub repo: String,
    pub tag: String,
    pub downloads: Option<u64>,
    pub downloads_partial: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Edition {
    pub licence: String,
    pub downloads: Option<u64>,
    pub downloads_partial: bool,
    pub repositories: Vec<Repository>,
    pub version: String,
    pub date: String,
    pub channel: String,
    pub bytes: u64,
    pub sha256: String,
    pub sources: Vec<String>,
    pub sites: Vec<String>,
    pub nodes: Vec<NodeInfo>,
}

fn english(value: &str) -> Option<&str> {
    let text = value.trim();
    (!text.is_empty() && !crate::i18n::has_han(text) && !text.chars().any(|c| matches!(c,
        '\u{3040}'..='\u{30ff}' | '\u{ac00}'..='\u{d7af}' | '\u{3400}'..='\u{4dbf}'
        | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{323af}'))).then_some(text)
}

fn node_list(value: &Value, words: &Value) -> Vec<NodeInfo> {
    value.as_array().into_iter().flatten().filter_map(|n| {
        let key = n.as_str().or_else(|| n["key"].as_str()).filter(|key| !key.is_empty())?;
        // Older catalogues still attribute these built-ins to plugins.
        if matches!(key, "gateway" | "mcp-tool" | "llm-serve") {
            return None;
        }
        let original = n["title"].as_str().unwrap_or_default();
        let title = n["en"].as_str().and_then(english)
            .or_else(|| n["words"]["en"][original].as_str().and_then(english))
            .or_else(|| words["en"][original].as_str().and_then(english))
            .or_else(|| english(original))
            .unwrap_or(key);
        Some(NodeInfo {
            key: key.to_owned(), title: title.to_owned(), en: title.to_owned(),
            search_alias: if original != title { original.to_owned() } else { String::new() },
        })
    }).collect()
}

/// Only use bundled metadata for the exact same official plugin binary.
struct Bundled {
    name: String,
    nodes: Vec<NodeInfo>,
    entry: Value,
}

fn bundled(name: &str, sha256: &str) -> Option<&'static Bundled> {
    static BY_HASH: LazyLock<HashMap<String, Bundled>> = LazyLock::new(|| {
        let index: Value = serde_json::from_str(include_str!("../../plugins/catalog.json")).unwrap_or_default();
        let mut by_hash = HashMap::new();
        for p in index["plugins"].as_array().into_iter().flatten().filter(|p| p["official"] == true) {
            for v in p["versions"].as_array().into_iter().flatten() {
                if let (Some(name), Some(sha)) = (p["name"].as_str(), v["sha256"].as_str()) {
                    by_hash.insert(sha.to_owned(), Bundled {
                        name: name.to_owned(), nodes: node_list(&v["nodes"], &p["words"]), entry: p.clone(),
                    });
                }
            }
        }
        by_hash
    });
    BY_HASH.get(sha256).filter(|info| info.name == korat_plugin_host::source::current_id(name))
}

fn bundled_nodes(name: &str, sha256: &str) -> &'static [NodeInfo] {
    bundled(name, sha256).map_or(&[], |s| s.nodes.as_slice())
}

fn safe_link(v: &Value) -> String {
    let Some(url) = v.as_str() else { return String::new() };
    let Some(rest) = url.strip_prefix("https://") else { return String::new() };
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if !host.contains('.') || !host.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        || url.contains('\\') || url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return String::new();
    }
    url.to_owned()
}

fn repositories(v: &Value) -> Vec<Repository> {
    let sources = v["repositories"].as_array().or_else(|| v["sources"].as_array());
    let mut seen = std::collections::HashSet::new();
    sources.into_iter().flatten().filter_map(|s| {
        let platform = s["platform"].as_str()?;
        let repo = s["repo"].as_str()?;
        let tag = s["tag"].as_str().unwrap_or_default();
        if !seen.insert((platform, repo, tag)) { return None; }
        Some(Repository {
            platform: platform.to_owned(), repo: repo.to_owned(), tag: tag.to_owned(),
            downloads: s["downloads"].as_u64(), downloads_partial: s["downloads_partial"] == true,
        })
    }).collect()
}

/// A missing counter differs from a reported zero. Never add the per-release rows to the aggregate.
fn totals(v: &Value, repos: &[Repository]) -> (Option<u64>, bool) {
    let mut measured = repos.iter().filter_map(|r| r.downloads);
    let total = v["downloads"].as_u64().or_else(|| {
        if !repos.iter().any(|r| r.downloads.is_some()) { return None; }
        measured.try_fold(0u64, u64::checked_add)
    });
    let partial = v["downloads_partial"] == true || repos.iter().any(|r| r.downloads.is_none() || r.downloads_partial);
    (total, partial)
}

fn enrich(nodes: &mut Vec<NodeInfo>, labels: &[NodeInfo]) {
    if nodes.is_empty() {
        nodes.extend_from_slice(labels);
    } else {
        for node in nodes {
            if let Some(label) = labels.iter().find(|n| n.key == node.key) {
                if node.title == node.key { node.title.clone_from(&label.title); }
                if node.en.is_empty() || node.en == node.key { node.en.clone_from(&label.en); }
            }
        }
    }
}

fn platforms(v: &Value) -> Vec<String> {
    use korat_plugin_host::source::{platform, platform_rank};
    let mut hosts: Vec<_> = v.as_array().into_iter().flatten()
        .filter_map(|s| s.as_str().or_else(|| s["platform"].as_str()))
        .filter(|s| !s.is_empty() && platform(s).is_some()).map(str::to_owned).collect();
    hosts.sort_by_key(|s| platform_rank(s));
    hosts.dedup();
    // The CDN is a fallback, not a repository.
    if hosts.len() > 1 { hosts.retain(|s| s != "korat"); }
    hosts
}

fn editions(name: &str, versions: &Value, words: &Value) -> Vec<Edition> {
    let mut editions: Vec<_> = versions.as_array().into_iter().flatten().filter_map(|v| {
        let version = v["version"].as_str().filter(|v| !v.is_empty())?;
        let sha256 = v["sha256"].as_str().filter(|h| !h.is_empty())?;
        let channel = v["channel"].as_str().unwrap_or("stable");
        if !matches!(channel, "stable" | "beta") { return None; }
        let mut nodes = node_list(&v["nodes"], v.get("words").unwrap_or(words));
        let repositories = repositories(v);
        let (downloads, downloads_partial) = totals(v, &repositories);
        enrich(&mut nodes, bundled_nodes(name, sha256));
        Some(Edition {
            licence: v["licence"].as_str().unwrap_or_default().to_owned(),
            downloads, downloads_partial, repositories,
            version: version.to_owned(),
            date: v["date"].as_str().unwrap_or_default().to_owned(),
            channel: channel.to_owned(),
            bytes: v["bytes"].as_u64().unwrap_or_default(),
            sha256: sha256.to_owned(),
            sources: platforms(v.get("sources").unwrap_or(&v["repositories"])),
            sites: texts(&v["sites"]),
            nodes,
        })
    }).collect();
    editions.sort_by_cached_key(|v| std::cmp::Reverse(crate::releases::version_key(&v.version)));
    editions
}

/// A plugin that lies in an instance's folder.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plugin {
    /// ("": a file that is none, [`Plugin::wrong`])
    pub name: String,
    pub file: String,
    pub title: String,
    pub author: String,
    pub version: String,
    pub enabled: bool,
    /// The addresses outside Korat's list.
    pub sites: Vec<String>,
    /// The hash of its file.
    pub module: String,
    pub nodes: Vec<NodeInfo>,
    pub wrong: Option<String>,
}

/// One the index has.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Offer {
    pub media: Media,
    pub downloads: Option<u64>,
    pub downloads_partial: bool,
    pub repositories: Vec<Repository>,
    pub stats_updated: String,
    pub readme: String,
    pub readme_url: String,
    pub name: String,
    pub title: String,
    pub author: String,
    pub licence: String,
    pub tags: Vec<String>,
    /// Search across the author's translations even when a different language is shown.
    titles: Vec<String>,
    descriptions: Vec<String>,
    pub official: bool,
    /// The version this backend can have ("": none, it is too old).
    pub version: String,
    pub bytes: u64,
    pub sites: Vec<String>,
    /// What it is, and the page of its project.
    pub about: String,
    pub home: String,
    /// Why nobody knows its versions: its author's manifest cannot be read.
    pub wrong: Option<String>,
    hashes: Vec<String>,
    pub date: String,
    pub nodes: Vec<NodeInfo>,
    pub versions: Vec<Edition>,
    pub sources: Vec<String>,
    pub sha256: String,
}

/// Catalog copy comes from the repository, independent of the language of the controls.
fn said(v: &Value, key: &str) -> String {
    let original = v[key].as_str().unwrap_or_default();
    v["words"]["en"][original].as_str().and_then(english)
        .or_else(|| english(original)).unwrap_or_default().to_owned()
}

fn texts(v: &Value) -> Vec<String> {
    v.as_array().into_iter().flatten().filter_map(|s| s.as_str().map(str::to_owned)).collect()
}

fn installed(v: &Value) -> Vec<Plugin> {
    let of = |p: &Value| {
        let s = |k: &str| p[k].as_str().unwrap_or("").to_owned();
        let title = said(p, "title");
        let mut nodes = node_list(&p["node_details"], &p["words"]);
        if nodes.is_empty() { nodes = node_list(&p["nodes"], &p["words"]); }
        enrich(&mut nodes, bundled_nodes(&s("name"), &s("module")));
        Plugin { nodes, title: if title.is_empty() { s("name") } else { title }, name: s("name"), file: s("file"), author: s("author"), version: s("version"), enabled: p["enabled"] == true, sites: texts(&p["sites"]), module: s("module"), wrong: None }
    };
    let wrong = v["wrong"].as_array().into_iter().flatten().map(|w| {
        let file = w["file"].as_str().unwrap_or("").to_owned();
        Plugin { title: file.clone(), file, enabled: true, wrong: Some(w["why"].as_str().unwrap_or("").to_owned()), ..Plugin::default() }
    });
    v["plugins"].as_array().into_iter().flatten().map(of).chain(wrong).collect()
}

fn offers(v: &Value) -> Vec<Offer> {
    let of = |p: &Value| {
        let s = |k: &str| p[k].as_str().unwrap_or("").to_owned();
        // (a page: nothing else is opened)
        let home = safe_link(&p["home"]);
        let translated = |k: &str| {
            let original = s(k);
            let mut variants = vec![original.clone()];
            for words in p["words"].as_object().into_iter().flat_map(|o| o.values()) {
                if let Some(t) = words[&original].as_str() {
                    variants.push(t.to_owned());
                }
            }
            variants
        };
        let mut tags = texts(&p["tags"]);
        for repo in p["repositories"].as_array().into_iter().flatten() {
            tags.extend(texts(&repo["tags"]));
        }
        for tag in &mut tags { *tag = tag.trim().to_lowercase(); }
        tags.retain(|tag| !tag.is_empty());
        let mut seen = std::collections::HashSet::new();
        tags.retain(|tag| seen.insert(tag.clone()));
        let versions = editions(&s("name"), &p["versions"], &p["words"]);
        let sha256 = s("sha256");
        let mut nodes = node_list(&p["nodes"], &p["words"]);
        if let Some(v) = versions.iter().find(|v| v.sha256 == sha256) {
            enrich(&mut nodes, &v.nodes);
        }
        enrich(&mut nodes, bundled_nodes(&s("name"), &sha256));
        let mut hashes = texts(&p["hashes"]);
        hashes.extend(versions.iter().map(|v| v.sha256.clone()));
        if !sha256.is_empty() { hashes.push(sha256.clone()); }
        let name = s("name");
        let no_entry = Value::Null;
        let fallback = bundled(&name, &sha256).map_or(&no_entry, |b| &b.entry);
        let stats = if p.get("downloads").is_some() || p.get("repositories").is_some() || p.get("downloads_partial").is_some() { p } else { fallback };
        let repositories = repositories(stats);
        let (downloads, downloads_partial) = totals(stats, &repositories);
        let readme_url = safe_link(p.get("readme_url").unwrap_or(&fallback["readme_url"]));
        let readme = p.get("readme").unwrap_or(&fallback["readme"]).as_str().and_then(english).unwrap_or_default().to_owned();
        let copy = |k| {
            let text = said(p, k);
            if text.is_empty() { said(fallback, k) } else { text }
        };
        let title = if p["official"] == true && fallback["name"].is_string() && fallback["name"] != name {
            said(fallback, "title")
        } else {
            copy("title")
        };
        let legacy = p["official"] == true && p["preview_unavailable"] != true && fallback["home"] == home
            && p["readme_sha256"].as_str().is_some_and(korat_plugin_host::source::is_sha256)
            && korat_plugin_host::source::replaces_wordmark(&p["preview"], &fallback["preview"]);
        Offer {
            media: media(if legacy { fallback } else { p }),
            versions, nodes, date: s("date"), tags, titles: translated("title"), descriptions: translated("about"),
            wrong: p["wrong"].as_str().map(str::to_owned), about: copy("about"), home,
            title: if title.is_empty() { name.clone() } else { title }, name,
            author: s("author"), licence: s("licence"), official: p["official"] == true,
            version: s("version"), bytes: p["bytes"].as_u64().unwrap_or(0), sites: texts(&p["sites"]),
            hashes, sources: platforms(&p["sources"]), sha256,
            downloads, downloads_partial, repositories, readme_url, readme,
            stats_updated: stats["stats_updated"].as_str().unwrap_or_default().to_owned(),
        }
    };
    v["plugins"].as_array().into_iter().flatten().map(of).filter(|o| !o.name.is_empty()).collect()
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Page {
    #[default]
    All,
    Installed,
    Workflow,
    Missing,
    Updates,
    Mine,
}

impl Page {
    pub fn includes(self, line: &Line) -> bool {
        match self {
            Self::All => true,
            Self::Installed => line.here,
            Self::Workflow => line.in_workflow,
            Self::Missing => line.missing,
            Self::Updates => line.newer.is_some(),
            Self::Mine => false,
        }
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sort {
    #[default]
    Relevance,
    Name,
    Size,
    Recent,
    Downloads,
}

/// An empty version always follows the newest compatible offer.
#[derive(Default)]
pub struct Choice {
    pub version: String,
    pub source: String,
}

impl Choice {
    pub fn edition<'a>(&self, versions: &'a [Edition]) -> Option<&'a Edition> {
        versions.iter().find(|v| v.version == self.version).or_else(|| versions.first())
    }

    pub fn host<'a>(&self, edition: &'a Edition) -> &'a str {
        edition.sources.iter().find(|s| **s == self.source)
            .or_else(|| edition.sources.first()).map_or("", String::as_str)
    }
}

/// What the manager's dialog shows of an instance.
#[derive(Default)]
pub struct Shelf {
    pub author: author::Session,
    pub of: u64,
    pub page: Page,
    pub selected: String,
    pub choice: Choice,
    pub sort: Sort,
    pub tag: String,
    pub query: String,
    pub loading: bool,
    pub unavailable: bool,
    pub stale: bool,
    /// (none: not known yet)
    pub installed: Option<Vec<Plugin>>,
    pub offers: Option<Vec<Offer>>,
    /// The plugins something is being done with.
    pub busy: Vec<String>,
    /// The one whose removal is asked about, under it.
    pub removing: Option<String>,
}

/// A line of the manager's list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line {
    pub media: Media,
    pub downloads: Option<u64>,
    pub downloads_partial: bool,
    pub repositories: Vec<Repository>,
    pub stats_updated: String,
    pub readme: String,
    pub readme_url: String,
    pub nodes: Vec<NodeInfo>,
    pub versions: Vec<Edition>,
    pub date: String,
    pub bytes: u64,
    pub licence: String,
    pub in_workflow: bool,
    pub missing: bool,
    pub plugin: Plugin,
    pub tags: Vec<String>,
    /// It lies in the folder.
    pub here: bool,
    pub official: bool,
    /// The version there is to have in the place of this one.
    pub newer: Option<String>,
    /// What it is, and the page of its project, as the table says.
    pub about: String,
    pub home: String,
}

impl Line {
    pub fn display_title(&self) -> &str {
        if self.plugin.title.is_empty() { self.called() } else { &self.plugin.title }
    }

    pub fn licence_for<'a>(&'a self, edition: Option<&'a Edition>) -> &'a str {
        edition.map(|v| v.licence.as_str()).filter(|s| !s.is_empty()).unwrap_or(&self.licence)
    }

    pub fn can_update(&self, edition: Option<&Edition>) -> bool {
        self.here && self.plugin.wrong.is_none() && edition.map_or_else(|| self.newer.is_some(), |v|
            v.version != self.plugin.version && v.sha256 != self.plugin.module)
    }

    /// The one thing there is to do with it.
    pub fn does(&self) -> Option<&'static str> {
        Some(match (self.here, &self.newer, self.plugin.enabled) {
            _ if self.plugin.wrong.is_some() => return None,
            (false, ..) => "install",
            (_, Some(_), true) => "update",
            (_, _, true) => "disable",
            (_, _, false) => "enable",
        })
    }

    /// What the backend knows it by.
    pub fn called(&self) -> &str {
        if self.plugin.wrong.is_some() { &self.plugin.file } else { &self.plugin.name }
    }
}

impl Shelf {
    pub fn switch_page(&mut self, page: Page) {
        self.page = page;
        self.tag.clear();
        self.select("");
    }

    pub fn select(&mut self, name: &str) {
        self.selected = name.to_owned();
        self.choice = Choice::default();
        self.removing = None;
    }

    /// Each offer already holds a unique union of its repositories' tags.
    pub fn tag_counts(lines: &[&Line]) -> Vec<(String, usize)> {
        let mut tags = std::collections::BTreeMap::new();
        for line in lines {
            for tag in &line.tags {
                *tags.entry(tag.clone()).or_default() += 1;
            }
        }
        let mut tags: Vec<_> = tags.into_iter().collect();
        tags.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        tags
    }

    #[cfg(test)]
    pub fn lines(&self, words: &str) -> Vec<Line> {
        let all = self.catalog(None);
        self.results(&self.scoped(&all), words).into_iter().cloned().collect()
    }

    #[cfg(test)]
    fn browse(&self, app: &App) -> Vec<Line> {
        let all = self.catalog(Some(app));
        self.results(&self.scoped(&all), &self.query).into_iter().cloned().collect()
    }

    pub fn scoped<'a>(&self, all: &'a [Line]) -> Vec<&'a Line> {
        all.iter().filter(|l| self.page.includes(l)).collect()
    }

    /// Build the rows once so navigation, counts and cards use the same instance snapshot.
    pub fn catalog(&self, app: Option<&App>) -> Vec<Line> {
        let offers: HashMap<_, _> = self.offers.iter().flatten().map(|o| (o.name.as_str(), o)).collect();
        let mut all: Vec<Line> = Vec::new();
        for p in self.installed.iter().flatten() {
            let o = offers.get(p.name.as_str()).copied().filter(|_| p.wrong.is_none());
            let known = o.filter(|o| !p.module.is_empty() && o.hashes.contains(&p.module));
            // The card and version picker agree even when a newer beta is available.
            let target = known.and_then(|o| o.versions.first()).map(|v| &v.version).or_else(|| o.map(|o| &o.version));
            let newer = target.filter(|v| crate::releases::version_key(v) > crate::releases::version_key(&p.version)).cloned();
            let title = known.map(|o| o.title.clone()).filter(|t| !t.is_empty()).unwrap_or_else(|| p.title.clone());
            let author = if p.author.is_empty() { known.map(|o| o.author.clone()).unwrap_or_default() } else { p.author.clone() };
            let mut line = Line {
                here: true, newer, nodes: p.nodes.clone(),
                plugin: Plugin { title, author, ..p.clone() },
                ..Line::default()
            };
            if let Some(o) = known {
                line.official = o.official;
                line.media.clone_from(&o.media);
                line.downloads = o.downloads;
                line.downloads_partial = o.downloads_partial;
                line.repositories.clone_from(&o.repositories);
                line.stats_updated.clone_from(&o.stats_updated);
                line.readme_url.clone_from(&o.readme_url);
                line.readme.clone_from(&o.readme);
                line.tags.clone_from(&o.tags);
                line.home.clone_from(&o.home);
                line.licence.clone_from(&o.licence);
                line.about.clone_from(&o.about);
                line.versions.clone_from(&o.versions);
                if let Some(v) = o.versions.iter().find(|v| v.sha256 == p.module) {
                    enrich(&mut line.nodes, &v.nodes);
                    line.bytes = v.bytes;
                    line.date.clone_from(&v.date);
                } else if o.sha256 == p.module {
                    enrich(&mut line.nodes, &o.nodes);
                    line.bytes = o.bytes;
                    line.date.clone_from(&o.date);
                }
            }
            all.push(line);
        }
        for o in self.offers.iter().flatten().filter(|o| (!o.version.is_empty() || o.wrong.is_some()) && !self.installed.iter().flatten().any(|p| p.name == o.name)) {
            all.push(Line {
                media:o.media.clone(), downloads: o.downloads, downloads_partial: o.downloads_partial, repositories: o.repositories.clone(),
                stats_updated: o.stats_updated.clone(), readme: o.readme.clone(), readme_url: o.readme_url.clone(),
                nodes: o.nodes.clone(), versions: o.versions.clone(), bytes: o.bytes, date: o.date.clone(),
                tags: o.tags.clone(), about: o.about.clone(), home: o.home.clone(), licence: o.licence.clone(), official: o.official,
                plugin: Plugin { name: o.name.clone(), title: o.title.clone(), author: o.author.clone(), version: o.version.clone(),
                    sites: o.sites.clone(), wrong: o.wrong.clone(), file: o.name.clone(), ..Plugin::default() },
                ..Line::default()
            });
        }
        if let Some(app) = app.filter(|app| app.graph.instance == self.of) {
            workflow(app, &mut all, &offers);
        }
        all
    }

    /// Tags count the scope before the query and tag filter. A completed task can remove
    /// the last member of a tag from the missing or updates scope.
    pub fn results<'a>(&self, scoped: &[&'a Line], words: &str) -> Vec<&'a Line> {
        let filter = !self.tag.is_empty() && scoped.iter().any(|l| l.tags.contains(&self.tag));
        let terms = terms(words);
        let offers: HashMap<_, _> = if terms.is_empty() { HashMap::new() } else {
            self.offers.iter().flatten().map(|o| (o.name.as_str(), o)).collect()
        };
        let mut ranked = scoped.iter().copied().filter_map(|l| {
            if filter && !l.tags.contains(&self.tag) { return None; }
            if terms.is_empty() { return Some((0, l)); }
            let known = offers.get(l.plugin.name.as_str()).copied().filter(|o|
                !l.here || (!l.plugin.module.is_empty() && o.hashes.contains(&l.plugin.module)));
            Some((score(l, known, &terms)?, l))
        }).collect::<Vec<_>>();
        match self.sort {
            Sort::Relevance => ranked.sort_by_key(|(rank, _)| std::cmp::Reverse(*rank)),
            Sort::Downloads => ranked.sort_by_key(|(_, l)| std::cmp::Reverse(l.downloads)),
            Sort::Name => ranked.sort_by_cached_key(|(_, l)| folded(&l.plugin.title)),
            Sort::Recent => ranked.sort_by(|(_, a), (_, b)| b.date.cmp(&a.date)),
            Sort::Size => ranked.sort_by_key(|(_, l)| std::cmp::Reverse(l.bytes)),
        }
        ranked.into_iter().map(|(_, l)| l).collect()
    }
}

/// Only the workflow on this instance determines which dependencies are missing.
/// A node can require a plugin update even when its plugin is already installed.
fn workflow(app: &App, lines: &mut Vec<Line>, offers: &HashMap<&str, &Offer>) {
    for node in &app.graph.nodes {
        if crate::graph::service_op(node.op) { continue; }
        let key = node.op.key();
        let lost = library::is_missing(node.op);
        let owner = needs::plugin_of(node.op)
            .or_else(|| node.from.plugin.as_ref().filter(|_| lost).map(|(name, _)| name.as_str()))
            .or_else(|| lines.iter().find(|l| l.official && (lost || (l.here && l.plugin.enabled))
                && l.nodes.iter().any(|n| n.key == key)).map(|l| l.plugin.name.as_str()));
        let Some(name) = owner.filter(|n| !n.is_empty()) else { continue };
        // Older libraries still report the plugin ID from before the repository rename.
        let renamed = korat_plugin_host::source::current_id(name);
        let name = if offers.get(renamed).is_some_and(|o| o.official) && !offers.contains_key(name) { renamed } else { name };
        let index = match lines.iter().position(|l| l.plugin.name == name) {
            Some(i) => i,
            None => {
                let entry = offers.get(name).copied();
                let why = if entry.is_some() { "需要更新服务端" } else { "缺少插件" };
                let name = name.to_owned();
                let plugin = Plugin {
                    file: name.clone(),
                    title: entry.map(|o| o.title.clone()).unwrap_or_else(|| name.clone()),
                    version: node.from.plugin.as_ref().map(|(_, v)| v.clone()).unwrap_or_default(),
                    wrong: Some(crate::i18n::tr(why).to_string()), name, ..Plugin::default()
                };
                let mut line = Line { plugin, ..Line::default() };
                if let Some(o) = entry {
                    line.tags.clone_from(&o.tags);
                    line.about.clone_from(&o.about);
                    line.media.clone_from(&o.media);
                    line.home.clone_from(&o.home);
                    line.repositories.clone_from(&o.repositories);
                    line.licence.clone_from(&o.licence);
                    line.plugin.author.clone_from(&o.author);
                }
                lines.push(line);
                lines.len() - 1
            }
        };
        let l = &mut lines[index];
        l.in_workflow = true;
        l.missing |= !l.here || !l.plugin.enabled || l.plugin.wrong.is_some() || lost;
        if l.plugin.wrong.is_some() && !l.here && !l.nodes.iter().any(|n| n.key == key) {
            l.nodes.push(NodeInfo { key: key.to_owned(), title: key.to_owned(), ..NodeInfo::default() });
        }
    }
}

/// Ignore hyphenation, spaces and case in names such as Qwen-TTS.
fn folded(s: &str) -> String {
    s.chars().map(|c| match c {
        '！'..='～' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
        _ => c,
    }).filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

fn terms(words: &str) -> Vec<(char, String)> {
    words.split(|c: char| c.is_whitespace() || matches!(c, ',' | '，' | '、')).filter_map(|w| {
        let kind = match w.chars().next()? { '#' | '＃' => '#', '@' | '＠' => '@', _ => ' ' };
        let value = folded(w);
        (!value.is_empty()).then_some((kind, value))
    }).collect()
}

fn aliases(tag: &str) -> &'static [&'static str] {
    match tag {
        "image" | "images" | "pictures" => &["image", "pictures", "图像", "图片", "绘画"],
        "video" => &["视频", "动画"],
        "language" | "llm" => &["language", "llm", "语言", "文本"],
        "speech" | "voice" => &["语音", "人声"],
        "tts" => &["语音合成", "文本转语音"],
        "music" => &["音乐"],
        "audio" => &["音频", "声音"],
        "vision" => &["视觉"],
        _ => &[],
    }
}

fn weight(value: &str, term: &str, points: usize) -> Option<usize> {
    if value == term { Some(points * 3) }
    else if value.starts_with(term) { Some(points * 2) }
    else if value.contains(term) { Some(points) }
    else { None }
}

/// Each term must match. For node searches the words must belong to a single node.
/// Tag and author filters always refer to the plugin.
fn score(l: &Line, offer: Option<&Offer>, terms: &[(char, String)]) -> Option<usize> {
    let mut fields = Vec::new();
    let mut push = |kind, weight, text: &str| fields.push((kind, weight, folded(text)));
    push(' ', 100, &l.plugin.name);
    push(' ', 90, &l.plugin.title);
    push('@', 45, &l.plugin.author);
    push(' ', 10, &l.about);
    for tag in &l.tags {
        push('#', 65, tag);
        for alias in aliases(tag) { push('#', 50, alias); }
    }
    if let Some(o) = offer {
        for t in &o.titles { push(' ', 90, t); }
        for t in &o.descriptions { push(' ', 10, t); }
    }
    let plugin_score = |kind: char, term: &str| {
        fields.iter().filter(|(k, _, _)| kind == ' ' || kind == *k)
            .filter_map(|(_, points, value)| weight(value, term, *points)).max()
    };
    let filters: Option<usize> = terms.iter().filter(|(kind, _)| *kind != ' ')
        .map(|(kind, term)| plugin_score(*kind, term)).sum();
    let filters = filters?;
    let plugins = terms.iter().filter(|(kind, _)| *kind == ' ')
        .map(|(_, term)| plugin_score(' ', term)).sum::<Option<usize>>();
    // A plugin name and a node ID may be typed together. Keep every node term on one node.
    let combined = l.nodes.iter().filter_map(|node| {
        let fields = [folded(&node.key), folded(&node.title), folded(&node.en), folded(&node.search_alias)];
        terms.iter().filter(|(kind, _)| *kind == ' ').map(|(_, term)| {
            plugin_score(' ', term).max(fields.iter().filter_map(|field| weight(field, term, 75)).max())
        }).sum::<Option<usize>>()
    }).max();
    Some(filters + plugins.max(combined)?)
}

/// Something the open instance's backend is at, or was a moment ago.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Task {
    pub id: u64,
    /// model | install | update | enable | disable | remove
    pub what: String,
    pub name: String,
    /// queued | running | waiting | done | stopped | failed
    pub state: String,
    pub got: u64,
    pub bytes: u64,
    pub error: String,
    /// The job of the backend's queue that compresses what came ("": it came compressed).
    pub job: String,
}

impl Task {
    fn of(v: &Value) -> Task {
        let s = |k: &str| v[k].as_str().unwrap_or("").to_owned();
        let n = |k: &str| v[k].as_u64().unwrap_or(0);
        Task { id: n("id"), what: s("what"), name: s("name"), state: s("state"), got: n("got"), bytes: n("bytes"), error: s("error"), job: s("job") }
    }

    pub fn over(&self) -> bool {
        matches!(self.state.as_str(), "done" | "stopped" | "failed")
    }

    /// How much of it is there, of 1.
    pub fn part(&self) -> f32 {
        if self.bytes == 0 { 0.0 } else { (self.got as f64 / self.bytes as f64) as f32 }
    }
}

/// Model downloads stay separate from the plugin store.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Wanted {
    pub missing_plugins: bool,
    pub models: Vec<Model>,
    pub held: HashMap<String, Held>,
}

#[derive(Default)]
pub struct Desk {
    pub assets: assets::Cache,
    catalog: Option<(u64,std::time::Instant,Vec<Offer>)>,
    /// What follows the backend's tasks ends with it.
    life: Arc<()>,
    /// Whose tasks were asked about, since this backend was reached.
    asked: Option<Endpoint>,
    following: bool,
    pub tasks: Vec<Task>,
    /// Those this app asked for, while it has not heard of their end.
    mine: Vec<u64>,
    /// The backend's node library, which is put in use once no run is under way.
    library: Option<&'static Library>,
    pub shelf: Option<Shelf>,
    /// The tabs a workflow was opened in, not looked at yet.
    opened: Vec<u64>,
    /// What the workflow opened needs, in its window.
    pub wanted: Option<Wanted>,
    reading: bool,
    /// The jobs of tasks that are in the queue's panel, or were.
    packs: Vec<String>,
}

/// How an instance's backend is asked.
#[derive(Clone)]
enum Way {
    #[cfg(not(target_family = "wasm"))]
    Local(crate::nodes::Local),
    Studio(Endpoint),
    Program(ConnSettings),
}

const TOO_OLD: &str = "这个服务端太旧，不能下载插件和模型：更新服务端";

impl Way {
    fn of(app: &App, id: u64) -> Option<Way> {
        #[cfg(not(target_family = "wasm"))]
        if !app.instance(id)?.conn.has_backend() {
            return Some(Way::Local(crate::nodes::Local::of(app, id)));
        }
        if app.open == Some(id)
            && let Some(ep) = &app.conn.endpoint
        {
            return Some(Way::Studio(ep.clone()));
        }
        Some(Way::Program(app.instance(id)?.conn.clone()))
    }

    fn get(ep: &Endpoint, path: &str) -> Result<Value, String> {
        // (the index comes from further away than the backend)
        serde_json::from_slice(&ep.get_raw(path)?).map_err(|e| e.to_string())
    }

    fn run(&self, words: &[&str]) -> Result<Value, String> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Way::Local(_) => Err("no command".into()),
            Way::Studio(_) => Err("no command".into()),
            Way::Program(c) => {
                let folder = c.plugins_directory().map(|d| format!("--plugins-directory={d}"));
                let mut args = vec!["plugins", &c.name];
                args.extend(folder.as_deref());
                args.extend_from_slice(words);
                crate::machine::backend_json(c, &args, Duration::from_secs(300))
            }
        }
    }

    fn list(&self) -> Result<Value, String> {
        let v = match self {
            #[cfg(not(target_family = "wasm"))]
            Way::Local(local) if local.plugins_off => Ok(json!({"off":true})),
            #[cfg(not(target_family = "wasm"))]
            Way::Local(local) => Ok(korat_plugin_manager::list(&local.dir)),
            Way::Studio(ep) => Way::get(ep, "/studio/plugins"),
            _ => self.run(&[]),
        };
        // (one of before has no such address, or a list with less in it)
        match v {
            Ok(v) if v["off"] == true => Err("插件已用 --disable-plugins 关掉".into()),
            Ok(v) if v["store"] == true => Ok(v),
            Ok(_) => Err(TOO_OLD.into()),
            Err(e) if e.contains("HTTP 404") || e == crate::machine::OLD_BACKEND => Err(TOO_OLD.into()),
            Err(e) => Err(e),
        }
    }

    /// Which of the models with these hashes Korat holds. (Only a backend that runs has folders to put them into.)
    fn held(&self, hashes: &[String]) -> Result<HashMap<String, Held>, String> {
        let Way::Studio(ep) = self else { return Ok(HashMap::new()) };
        match ep.post_json("/studio/models/held", &json!({"sha256": hashes})) {
            Ok(v) => Ok(held_of(&v)),
            Err(e) if e.contains("HTTP 404") => Err(TOO_OLD.into()),
            Err(e) => Err(e),
        }
    }

    fn index(&self, refresh: bool) -> Result<Value, String> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Way::Local(local) => korat_plugin_manager::index(&local.dir, refresh),
            Way::Studio(ep) => Way::get(ep, if refresh {"/studio/plugins/index?compact=1&refresh=1"} else {"/studio/plugins/index?compact=1"}),
            _ if refresh => self.run(&["index","--compact","--refresh"]),
            _ => self.run(&["index","--compact"]),
        }
    }
}

fn say(e: &str) {
    toast_error(crate::i18n::from_backend(e));
}

// ---------------------------------------------------------------- the manager

/// Opens the manager of an instance.
pub fn open(app: &mut App, id: u64) {
    if cfg!(feature = "web") { return; }
    app.store.shelf = Some(Shelf { of: id, ..Shelf::default() });
    app.dialog = Some(Dialog::Plugins);
    let cached = app.store.catalog.as_ref().filter(|(of, at, _)| *of == id && at.elapsed() < Duration::from_secs(120));
    if let Some((_,_,list)) = cached {
        app.store.shelf.as_mut().unwrap().offers = Some(list.clone());
        read(app, false);
    } else {
        request(app, true, false);
    }
    repaint();
}

pub fn close(app: &mut App) {
    app.store.shelf = None;
    if app.dialog == Some(Dialog::Plugins) {
        app.dialog = None;
    }
    repaint();
}

/// Reads what the instance has, and (`index`) what there is.
pub fn read(app: &mut App, index: bool) {
    request(app, index, index);
}

fn request(app: &mut App, index:bool, refresh:bool) {
    let Some(of) = app.store.shelf.as_ref().map(|s| s.of).filter(|_| !app.demo) else { return };
    let Some(way) = Way::of(app, of) else { return };
    if index {
        if app.store.shelf.as_ref().is_some_and(|s| s.loading) { return; }
        with(app, of, |s| { s.loading = true; s.unavailable = false; });
    }
    app.spawn(move |task| {
        let list = way.list();
        let there = list.is_ok();
        task.post(move |app| with(app, of, |s| match list {
            Ok(v) => s.installed = Some(installed(&v)),
            Err(e) => { if index { s.loading = false; s.unavailable = true; } say(&e); }
        }));
        if there && index {
            let found = way.index(refresh);
            let entries = found.map(|v|(v["stale"]==true,offers(&v)));
            task.post(move|app|{
                if app.store.shelf.as_ref().is_none_or(|s| s.of != of) {return;}
                if let Ok((false,items))=&entries {
                    app.store.catalog = Some((of,std::time::Instant::now(),items.clone()));
                }
                with(app,of,|s|{
                    s.loading=false;
                    s.unavailable=entries.is_err();
                    match entries {
                        Ok((stale,items))=>{s.stale=stale; s.offers=Some(items);}
                        Err(e)=>say(&e),
                    }
                });
            });
        }
    });
}

fn with(app: &mut App, of: u64, f: impl FnOnce(&mut Shelf)) {
    if let Some(s) = app.store.shelf.as_mut().filter(|s| s.of == of) {
        f(s);
        repaint();
    }
}

/// Has something done with a plugin of the instance the manager shows.
pub fn act(app: &mut App, what: &'static str, name: &str) {
    change(app, what, name, None, "");
}

/// Re-check the exact version and source shown at click time against this instance's offers.
pub fn install_version(app: &mut App, name: &str, version: &str, source: &str) {
    let Some(shelf) = app.store.shelf.as_ref() else { return };
    let Some(edition) = shelf.offers.iter().flatten().find(|o| o.name == name)
        .and_then(|o| o.versions.iter().find(|v| v.version == version)) else { return };
    if !(source.is_empty() && edition.sources.is_empty()) && !edition.sources.iter().any(|s| s == source) {
        return;
    }
    change(app, "install", name, Some(version), source);
}

fn change(app: &mut App, what: &'static str, name: &str, version: Option<&str>, source: &str) {
    let Some(s) = app.store.shelf.as_mut() else { return };
    if s.busy.iter().any(|b| b == name) {
        return;
    }
    s.busy.push(name.to_owned());
    s.removing = None;
    let of = s.of;
    do_it(app, of, what, name, version, source);
}

/// A plugin was removed there: what its functions have of their own on this computer goes too, where that is another folder than the backend's.
fn removed(app: &App, of: u64, name: &str) {
    let plain = !name.is_empty() && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    if plain && app.instance(of).is_some_and(|i| i.conn.mode == crate::conn::Mode::Ssh) {
        let _ = std::fs::remove_dir_all(crate::plugins::folder(app, of).join(name));
    }
}

fn do_it(app: &mut App, of: u64, what: &'static str, name: &str, version: Option<&str>, source: &str) {
    repaint();
    let Some(way) = Way::of(app, of).filter(|_| !app.demo) else { return };
    let name = name.to_owned();
    let source = source.to_owned();
    let version = version.map(str::to_owned);
    app.spawn(move |task| match &way {
        #[cfg(not(target_family = "wasm"))]
        Way::Local(local) => {
            let local = local.clone();
            let result = if local.plugins_off {
                Err("插件已用 --disable-plugins 关掉".to_owned())
            } else {
                korat_plugin_manager::change(&local.dir, what, &name, version.as_deref(), &source)
            };
            let library = result.as_ref().ok().map(|_| local.library());
            task.post(move |app| {
                if app.open == Some(of) && crate::nodes::Local::of(app, of) == local && library.is_some() {
                    app.store.library = library;
                }
                with(app, of, |s| {
                    s.busy.retain(|b| *b != name);
                    match result {
                        Ok(v) => s.installed = Some(installed(&v)),
                        Err(e) => say(&e),
                    }
                });
            });
        }
        // (a task there: how it goes on is followed)
        Way::Studio(ep) => {
            let mut request = json!({"do": what, "name": name, "source": source});
            if let Some(v) = &version { request["version"] = json!(v); }
            let r = ep.post_json("/studio/plugins", &request);
            task.post(move |app| match r {
                Ok(v) => begun(app, Task::of(&v)),
                Err(e) => {
                    say(&e);
                    with(app, of, |s| s.busy.retain(|b| *b != name));
                }
            });
        }
        _ => {
            let choice = format!("--source={source}");
            let r = match &version {
                Some(v) => way.run(&[what, &choice, &format!("--version={v}"), &name]),
                None => way.run(&[what, &choice, &name]),
            };
            task.post(move |app| {
                if r.is_ok() && what == "remove" {
                    removed(app, of, &name);
                }
                with(app, of, |s| {
                    s.busy.retain(|b| *b != name);
                    match r {
                        Ok(v) => s.installed = Some(installed(&v)),
                        Err(e) => say(&e),
                    }
                });
            });
        }
    });
}

// ---------------------------------------------------------------- tasks

/// Whether a run of the open instance's is under way or waits.
fn runs(app: &App) -> bool {
    std::iter::once(&app.graph).chain(app.parked.values()).any(|g| g.run.is_some() || !g.queue.is_empty())
}

/// Every frame: what the backend is at when it was just reached; the library it has now, put in use once no run is under way (they would end with it);
/// what a workflow needs that was opened.
pub fn each_frame(app: &mut App) {
    if app.demo {
        return;
    }
    if app.conn.link == Link::Online && app.store.asked != app.conn.endpoint && app.conn.info["store"] == true {
        app.store.asked = app.conn.endpoint.clone();
        follow(app);
    }
    if app.store.library.is_some() && !runs(app) {
        let Some(l) = app.store.library.take() else { return };
        // (a page's nodes are read by its server too: it is asked to look again)
        if cfg!(target_family = "wasm") {
            crate::conn::connect(app);
        } else {
            app.conn.info["nodes"] = json!(l.id);
            crate::nodes::put(app, l);
        }
    }
    look(app);
}

/// The backend took a task of ours.
fn begun(app: &mut App, t: Task) {
    app.store.mine.push(t.id);
    app.store.tasks.retain(|x| x.id != t.id && !((x.what == "model") == (t.what == "model") && x.name == t.name));
    app.store.tasks.push(t);
    follow(app);
    repaint();
}

/// Follows what the backend is at, until all of it is over.
fn follow(app: &mut App) {
    let Some(ep) = app.conn.endpoint.clone().filter(|_| !app.store.following && !app.demo) else { return };
    app.store.following = true;
    let life: Weak<()> = Arc::downgrade(&app.store.life);
    let data_dir = app.data_dir.clone();
    let mut has = library::active().id.clone();
    app.spawn(move |task| {
        while life.strong_count() > 0 {
            let Ok(v) = ep.get_json("/studio/downloads") else {
                // (a line that is gone: it goes on there meanwhile)
                crate::conn::nap(Duration::from_secs(2));
                continue;
            };
            let tasks: Vec<Task> = v["tasks"].as_array().into_iter().flatten().map(Task::of).collect();
            let over = tasks.iter().all(Task::over);
            let id = v["nodes"].as_str().unwrap_or("").to_owned();
            let library = if id != has { crate::nodes::of_backend(&data_dir, &ep, &id).ok() } else { None };
            if library.is_some() {
                has = id;
            }
            let here = life.clone();
            task.post(move |app| {
                if here.strong_count() > 0 {
                    app.store.following = !over;
                    told(app, tasks, library);
                }
            });
            if over {
                return;
            }
            std::thread::sleep(Duration::from_millis(600));
        }
    });
}

/// How the tasks are now.
fn told(app: &mut App, tasks: Vec<Task>, library: Option<&'static Library>) {
    let was = std::mem::replace(&mut app.store.tasks, tasks);
    if library.is_some() {
        app.store.library = library;
    }
    let (now, mine) = (&mut app.store.tasks, &mut app.store.mine);
    // (one asked for since the backend said this)
    now.extend(was.iter().filter(|w| mine.contains(&w.id)).filter(|w| !now.iter().any(|t| t.id == w.id)).cloned().collect::<Vec<_>>());
    let ended: Vec<Task> = now.iter().filter(|t| t.over() && (mine.contains(&t.id) || was.iter().any(|w| w.id == t.id && !w.over()))).cloned().collect();
    mine.retain(|id| !ended.iter().any(|t| t.id == *id));
    let more = !mine.is_empty();
    for t in &ended {
        if t.state == "failed" {
            toast_error(format!("{}：{}", t.name, crate::i18n::from_backend(&t.error)));
        }
        if let Some(s) = app.store.shelf.as_mut() {
            s.busy.retain(|b| *b != t.name);
        }
        if let Some(of) = app.open.filter(|_| t.what == "remove" && t.state == "done") {
            removed(app, of, &t.name);
        }
    }
    if ended.iter().any(|t| t.what == "model" && t.state == "done") {
        crate::conn::load_models(app);
    }
    // (the queue is at them, whoever asked for the files)
    let packs: Vec<(String, String)> = app.store.tasks.iter().filter(|t| !t.job.is_empty() && !app.store.packs.contains(&t.job)).map(|t| (t.name.clone(), t.job.clone())).collect();
    for (name, job) in packs {
        app.store.packs.push(job.clone());
        crate::compress::follow(app, &name, job);
    }
    if ended.iter().any(|t| t.what != "model") {
        read(app, false);
    }
    if more {
        follow(app);
    }
    repaint();
}

/// The files on their way, and those that came, for the queue's panel.
pub fn downloads(app: &App) -> impl Iterator<Item = &Task> {
    app.store.tasks.iter().filter(|t| t.what == "model")
}

/// Those that are over leave the panel.
pub fn forget(app: &mut App) {
    app.store.tasks.retain(|t| !t.over());
}

pub fn stop(app: &mut App, id: u64) {
    let Some(ep) = app.conn.endpoint.clone() else { return };
    app.spawn(move |_| drop(ep.post_json(&format!("/studio/downloads/{id}/stop"), &Value::Null)));
}

// ---------------------------------------------------------------- what a workflow needs

/// A workflow was opened in a tab: it is looked at once the instance has its nodes and its lists of models.
pub fn workflow_opened(app: &mut App, tab: u64) {
    app.store.opened.push(tab);
}

/// Looks at the workflow in view as at one just opened.
pub fn look_again(app: &mut App) {
    app.store.opened = vec![app.graph.tab];
    repaint();
}

fn look(app: &mut App) {
    let Some(&tab) = app.store.opened.last() else { return };
    let known = app.conn.link == Link::Online && app.conn.models.is_object();
    if !known || app.dialog.is_some() || app.store.reading || app.home || app.store.library.is_some() {
        return;
    }
    app.store.opened.clear();
    if app.graph.tab != tab {
        return;
    }
    let mut m = needs::missing(app);
    if cfg!(feature = "web") { m.plugins.clear(); }
    if m.is_empty() {
        return;
    }
    let (plugins, hashes) = (!m.plugins.is_empty(), m.models.iter().map(|m| m.sha256.clone()).filter(|h| !h.is_empty()).collect::<Vec<_>>());
    if !plugins && hashes.is_empty() {
        return show(app, m, &[], &[], HashMap::new());
    }
    let Some(way) = app.open.and_then(|id| Way::of(app, id)) else { return };
    app.store.reading = true;
    app.spawn(move |task| {
        // (what the index or the folder does not say is not known: the plugin is named all the same)
        let (list, index) = if plugins { (way.list(), way.index(false)) } else { (Ok(Value::Null), Ok(Value::Null)) };
        let there = if hashes.is_empty() { Ok(HashMap::new()) } else { way.held(&hashes) };
        task.post(move |app| {
            app.store.reading = false;
            if app.graph.tab != tab || app.dialog.is_some() {
                return;
            }
            if let Some(e) = list.as_ref().err().or(index.as_ref().err()).or(there.as_ref().err()) {
                say(e);
            }
            let (list, index) = (list.as_ref().map(installed).unwrap_or_default(), index.as_ref().map(offers).unwrap_or_default());
            show(app, m, &list, &index, there.unwrap_or_default());
        });
    });
}

fn show(app: &mut App, mut m: needs::Missing, here: &[Plugin], index: &[Offer], held: HashMap<String, Held>) {
    let key = crate::releases::version_key;
    let newer = |name: &str, has: &str| index.iter().any(|o| o.name == name && key(&o.version) > key(has));
    let used = &library::active().plugins;
    // (one that is here, and of which there is no other: its node is one it does not have, and says so)
    m.plugins.retain(|(name, _)| used.get(name).is_none_or(|has| newer(name, has)));
    if m.is_empty() {
        return;
    }
    if m.models.is_empty() {
        // A workflow needing only plugins goes straight to the same store.
        app.store.shelf = Some(Shelf {
            of: app.graph.instance, page: Page::Missing,
            installed: Some(here.to_vec()), offers: Some(index.to_vec()), ..Shelf::default()
        });
        app.dialog = Some(Dialog::Plugins);
    } else {
        app.store.wanted = Some(Wanted { missing_plugins: !m.plugins.is_empty(), models: m.models, held });
        app.dialog = Some(Dialog::Missing);
    }
    repaint();
}

/// The window as it would be for the workflow in view, with these lists (the demo's, the tests').
pub fn show_with(app: &mut App, list: &Value, index: &Value, held: &Value) {
    let m = needs::missing(app);
    show(app, m, &installed(list), &offers(index), held_of(held));
}

fn held_of(v: &Value) -> HashMap<String, Held> {
    v["models"].as_object().into_iter().flatten().filter_map(|(k, h)| Some((k.clone(), Held::of(h)?))).collect()
}

/// A manager as it would be with these lists.
pub fn shelf_with(app: &mut App, of: u64, list: &Value, index: &Value) {
    app.store.shelf = Some(Shelf { of, installed: Some(installed(list)), offers: Some(offers(index)), ..Shelf::default() });
    app.dialog = Some(Dialog::Plugins);
}

/// Tasks as they would be told.
pub fn tasks_with(app: &mut App, tasks: &Value) {
    app.store.tasks = tasks.as_array().into_iter().flatten().map(Task::of).collect();
}

pub fn close_wanted(app: &mut App) {
    app.store.wanted = None;
    if app.dialog == Some(Dialog::Missing) {
        app.dialog = None;
    }
    repaint();
}

/// How far one of the things a workflow needs is.
#[derive(Clone, Debug, PartialEq)]
pub enum How {
    /// A button has it fetched.
    Can(&'static str),
    /// On its way: how much of 1, and what stops it.
    Comes(f32, Option<u64>),
    Here,
    /// Nobody knows it, Korat does not hold it, or it is for a newer backend.
    Named,
}

/// What Korat holds of a model the window names.
pub fn held<'a>(app: &'a App, m: &Model) -> Option<&'a Held> {
    app.store.wanted.as_ref()?.held.get(&m.sha256)
}

pub fn how_model(app: &App, m: &Model) -> How {
    if needs::is_here(&app.conn.models, m) {
        return How::Here;
    }
    match app.store.tasks.iter().find(|t| t.what == "model" && t.name == m.leaf()) {
        Some(t) if !t.over() => How::Comes(t.part(), Some(t.id)),
        // (there, and the lists are being read again)
        Some(t) if t.state == "done" && app.conn.models_busy => How::Comes(1.0, None),
        Some(t) if t.state == "done" => How::Here,
        _ if held(app, m).is_some() => How::Can("下载"),
        _ => How::Named,
    }
}

/// Has a model fetched, by its hash.
pub fn fetch_model(app: &mut App, m: &Model) {
    let Some(ep) = app.conn.endpoint.clone().filter(|_| !app.demo) else { return };
    let mut said = m.says();
    said["name"] = json!(m.leaf());
    let body = json!({"model": said});
    app.spawn(move |task| {
        let r = ep.post_json("/studio/downloads", &body);
        task.post(move |app| match r {
            Ok(v) => begun(app, Task::of(&v)),
            Err(e) if e.contains("HTTP 404") => say(TOO_OLD),
            Err(e) => say(&e),
        });
    });
}

pub fn fetch_all(app: &mut App) {
    let Some(w) = app.store.wanted.clone() else { return };
    for m in &w.models {
        if matches!(how_model(app, m), How::Can(_)) {
            fetch_model(app, m);
        }
    }
}

#[cfg(test)]
mod tests;
