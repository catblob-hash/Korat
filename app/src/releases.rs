//! The release index: the versions of the backend and of this app there are, from `https://korat.mewrk.dev/index.json`
//! (Cloudflare R2; `scripts/release.py` writes it). A release is published once and its files never change; its
//! channel says how far to trust it: stable, beta, withdrawn (hidden).
//!
//! A backend version is a trunk and device modules. The trunk (host code: the data path, models, pipelines) is the same
//! for every device, one per OS. A device module is everything built for one architecture, with the runtime it needs
//! bundled, and is named after both: "RDNA 4 Korat+HIP7.1.0" (Korat's own kernels over a thin HIP 7.1.0); later, say,
//! "RDNA 3 ROCm7.2" or "Blackwell CUDA12.8". An architecture may have several (other runtimes, newer ones). Making an
//! instance installs the newest stable version for the machine and, unless another is picked, the newest module of the
//! architecture of its GPU. The engine loads only that module. The instance manager says when there is a newer app
//! and puts it in (update.rs).
//!
//! `KORAT_RELEASES` points the app at another index: a URL, or a file (whose files are then beside it).

use std::time::Duration;

use serde::Deserialize;

pub const ORIGIN: &str = "https://korat.mewrk.dev";

/// This app's version.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The backend `api`s this app talks (the output of `ls`, `new`, `use` ... it understands).
pub const API_MIN: u64 = 5;
pub const API_MAX: u64 = 5;

pub fn api_ok(api: u64) -> bool {
    (API_MIN..=API_MAX).contains(&api)
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct Index {
    pub schema: u32,
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub backend: Vec<Release>,
    #[serde(default)]
    pub app: Vec<Release>,
    /// Where the files are (the index's own folder when empty).
    #[serde(skip)]
    pub base: String,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct Release {
    pub version: String,
    pub channel: String,
    #[serde(default)]
    pub date: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub api: Option<u64>,
    #[serde(default)]
    pub commit: String,
    #[serde(default)]
    pub files: Vec<File>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct File {
    pub name: String,
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    #[serde(default)]
    pub os: String,
    #[serde(default)]
    pub arch: String,
    /// backend releases: "trunk" or "module"
    #[serde(default)]
    pub kind: String,
    /// GPU modules: what it is for and carries
    #[serde(default)]
    pub module: Option<Module>,
}

/// A device module of a backend version: everything built for one architecture, with the runtime it needs.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct Module {
    /// its folder in the version (modules/<id>), "rdna4"
    #[serde(default)]
    pub id: String,
    /// amd | nvidia
    #[serde(default)]
    pub vendor: String,
    /// AMD: the gfx targets it is for (empty: every AMD GPU)
    #[serde(default)]
    pub gfx: Vec<String>,
    /// the architecture it is built for, "RDNA 4" (older modules do not say: see `device_name`)
    #[serde(default)]
    pub device: String,
    /// what it is called, "RDNA 4 Korat+HIP7.1.0" (older modules do not say: see `words`)
    #[serde(default)]
    pub label: String,
    /// "korat": Korat's own kernels
    #[serde(default)]
    pub kernels: String,
    /// the version of Korat's code for its device (kernels, launch plans): "1.0" (modules from before it was kept: 1.0)
    #[serde(default)]
    pub korat: String,
    /// the GPU runtime it carries ("HIP 7.1.0")
    #[serde(default)]
    pub runtime: String,
}

/// The architecture of a gfx target, as a device module is named after it.
pub fn device_of_gfx(gfx: &str) -> Option<&'static str> {
    let g = gfx.strip_prefix("gfx")?;
    Some(match g {
        _ if g.starts_with("12") => "RDNA 4",
        _ if g.starts_with("115") => "RDNA 3.5",
        _ if g.starts_with("11") => "RDNA 3",
        _ if g.starts_with("103") => "RDNA 2",
        _ if g.starts_with("101") => "RDNA",
        "950" => "CDNA 4",
        "940" | "941" | "942" => "CDNA 3",
        "90a" => "CDNA 2",
        "908" => "CDNA",
        _ => return None,
    })
}

impl Module {
    /// The architecture it is for: "RDNA 4".
    pub fn device_name(&self) -> String {
        if !self.device.trim().is_empty() {
            return self.device.trim().to_owned();
        }
        if let Some(d) = self.gfx.iter().find_map(|g| device_of_gfx(g)) {
            return d.to_owned();
        }
        match self.id.as_str() {
            "rdna4" => "RDNA 4".into(),
            id => id.to_owned(),
        }
    }

    /// The version of Korat's code in it ("" for a module without Korat's kernels).
    pub fn korat_version(&self) -> &str {
        match (self.kernels == "korat", self.korat.trim()) {
            (false, _) => "",
            (true, "") => "1.0",
            (true, v) => v,
        }
    }

    /// What it runs on: "Korat1.0+HIP7.1.0".
    pub fn deps(&self) -> String {
        let rt: String = self.runtime.split_whitespace().collect();
        match (self.kernels == "korat", rt.is_empty()) {
            (true, false) => format!("Korat{}+{rt}", self.korat_version()),
            (true, true) => format!("Korat{}", self.korat_version()),
            (false, _) => rt,
        }
    }

    /// Its name: "RDNA 4 Korat1.0+HIP7.1.0" (a label of before the Korat version was kept, "RDNA 4 Korat+HIP7.1.0",
    /// gets it).
    pub fn words(&self) -> String {
        let made = format!("{} {}", self.device_name(), self.deps()).trim().to_owned();
        let label = self.label.trim();
        let rt: String = self.runtime.split_whitespace().collect();
        if label.is_empty() || (self.kernels == "korat" && label == format!("{} Korat+{rt}", self.device_name())) {
            return made;
        }
        label.to_owned()
    }

    /// How new it is, for "the newest of an architecture": its Korat version, then its runtime's.
    fn newness(&self) -> (Vec<u64>, Vec<u64>) {
        let digits: String = self.runtime.chars().skip_while(|c| !c.is_ascii_digit()).collect();
        (version_key(self.korat_version()), version_key(&digits))
    }
}

/// Modules by architecture: (device, its modules, newest first); the architectures in the order met.
pub fn by_device<'a>(mods: &[&'a Module]) -> Vec<(String, Vec<&'a Module>)> {
    let mut out: Vec<(String, Vec<&'a Module>)> = Vec::new();
    for m in mods {
        let d = m.device_name();
        match out.iter_mut().find(|(x, _)| *x == d) {
            Some((_, v)) => v.push(m),
            None => out.push((d, vec![m])),
        }
    }
    for (_, v) in &mut out {
        v.sort_by(|a, b| b.newness().cmp(&a.newness()));
    }
    out
}

/// The module a machine gets when none is picked: the newest one of the architecture `module_for` finds for its GPUs.
pub fn default_module<'a>(mods: &[&'a Module], gfx: &[String], nvidia: bool) -> Option<&'a Module> {
    let first = module_for(mods, gfx, nvidia)?;
    let d = first.device_name();
    let fits = |m: &&&Module| m.device_name() == d && m.vendor == first.vendor && (m.gfx.is_empty() == first.gfx.is_empty()) && (m.gfx.is_empty() || m.gfx.iter().any(|g| gfx.contains(g)));
    mods.iter().filter(fits).max_by(|a, b| a.newness().cmp(&b.newness())).copied().or(Some(first))
}

/// The module for a machine's GPUs (`gfx`: its AMD ones; `nvidia`: it has NVIDIA ones): an AMD one that lists one of
/// its GPUs before one for every AMD GPU, then an NVIDIA one (the backend's rule: the one its engine loads).
pub fn module_for<'a>(mods: &[&'a Module], gfx: &[String], nvidia: bool) -> Option<&'a Module> {
    let amd = |m: &&&Module| m.vendor == "amd" && !gfx.is_empty();
    mods.iter().filter(amd).find(|m| m.gfx.iter().any(|g| gfx.contains(g))).or_else(|| mods.iter().filter(amd).find(|m| m.gfx.is_empty())).or_else(|| mods.iter().find(|m| m.vendor == "nvidia" && nvidia)).copied()
}

impl Release {
    pub fn stable(&self) -> bool {
        self.channel == "stable"
    }

    pub fn channel_name(&self) -> &'static str {
        match self.channel.as_str() {
            "stable" => "稳定版",
            "beta" => "测试版",
            "withdrawn" => "已撤回",
            _ => "其他",
        }
    }
}

/// Versions as numbers, for "is newer" ("0.10.0" after "0.9.3").
pub fn version_key(v: &str) -> Vec<u64> {
    v.split(['.', '-', '+']).map(|p| p.parse().unwrap_or(0)).collect()
}

/// Where the index is: `KORAT_RELEASES`, else the official address.
pub fn index_location() -> String {
    std::env::var("KORAT_RELEASES").ok().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| format!("{ORIGIN}/index.json"))
}

fn is_url(s: &str) -> bool {
    s.starts_with("https://") || s.starts_with("http://")
}

/// Reads the index (blocking: off the UI thread).
pub fn fetch() -> Result<Index, String> {
    let at = index_location();
    let (bytes, base) = if is_url(&at) {
        let bytes = crate::net::get_bytes(&at, 4 << 20, Duration::from_secs(20)).map_err(|e| format!("读不到版本列表（{at}）：{e}"))?;
        (bytes, at.rsplit_once('/').map(|(b, _)| b.to_owned()).unwrap_or_default())
    } else {
        let bytes = std::fs::read(&at).map_err(|e| format!("读不到版本列表 {at}：{e}"))?;
        (bytes, std::path::Path::new(&at).parent().map(|p| p.display().to_string()).unwrap_or_default())
    };
    parse(&bytes, &base)
}

pub fn parse(bytes: &[u8], base: &str) -> Result<Index, String> {
    let mut idx: Index = serde_json::from_slice(bytes).map_err(|e| format!("版本列表看不懂：{e}"))?;
    if idx.schema != 1 {
        return Err(format!("版本列表是第 {} 版格式，这个 app 只认第 1 版：更新 app", idx.schema));
    }
    idx.base = base.to_owned();
    Ok(idx)
}

impl Index {
    /// Where a file of the index is: a URL, or a path when the index is a file.
    pub fn locate(&self, f: &File) -> String {
        // (a test index may name files anywhere)
        if f.path.starts_with("https://") || f.path.starts_with("http://") || f.path.starts_with('/') {
            return f.path.clone();
        }
        format!("{}/{}", self.base.trim_end_matches('/'), f.path)
    }
}

/// A device module of a release, as a file to install.
#[derive(Clone, Debug, PartialEq)]
pub struct ModFile {
    pub file: File,
    /// URL (or path) of it
    pub at: String,
    pub info: Module,
}

/// A backend version a machine can take: the release, its trunk for the machine's OS and CPU, its device modules there
/// (every architecture's: one may be picked) and the one the machine's GPU gets when none is.
#[derive(Clone, Debug, PartialEq)]
pub struct Offer {
    pub release: Release,
    pub file: File,
    /// URL (or path) of the trunk
    pub at: String,
    pub modules: Vec<ModFile>,
    /// the id of the module for the machine's GPU (None: none of them is for it)
    pub sniffed: Option<String>,
}

impl Offer {
    pub fn version(&self) -> &str {
        &self.release.version
    }

    /// "0.4.0 · 稳定版"
    pub fn label(&self) -> String {
        format!("{} · {}", self.release.version, self.release.channel_name())
    }

    /// A module by id; None: the one for the machine's GPU.
    pub fn module(&self, id: Option<&str>) -> Option<&ModFile> {
        let id = id.or(self.sniffed.as_deref())?;
        self.modules.iter().find(|m| m.info.id == id)
    }

    /// What the download is: size (trunk and the machine's module), date.
    pub fn about(&self) -> String {
        let module = self.module(None).map(|m| m.file.bytes).unwrap_or(0);
        let mut w = vec![format!("{:.0} MB", (self.file.bytes + module) as f64 / 1048576.0)];
        if !self.release.date.is_empty() {
            w.push(format!("{} 发布", self.release.date));
        }
        w.join(" · ")
    }
}

/// The trunk and the device modules for a machine (its OS as the index names it: linux, windows) of a backend release
/// (None: no trunk for its OS and CPU, or no module).
pub fn release_offer(idx: &Index, r: &Release, os: &str, arch: &str, gfx: &[String], nvidia: bool) -> Option<Offer> {
    let trunk = r.files.iter().find(|f| f.kind == "trunk" && f.os == os && f.arch == arch)?;
    let modules: Vec<ModFile> = r.files.iter().filter(|f| f.kind == "module" && f.os == os && f.arch == arch).filter_map(|f| Some(ModFile { info: f.module.clone()?, at: idx.locate(f), file: f.clone() })).collect();
    if modules.is_empty() {
        return None;
    }
    let infos: Vec<&Module> = modules.iter().map(|m| &m.info).collect();
    let sniffed = default_module(&infos, gfx, nvidia).map(|m| m.id.clone());
    Some(Offer { release: r.clone(), file: trunk.clone(), at: idx.locate(trunk), modules, sniffed })
}

/// The backend versions for a machine, newest first: those with a trunk for its OS and CPU and device modules
/// (withdrawn ones and ones this app cannot talk to left out).
pub fn backend_offers(idx: &Index, os: &str, arch: &str, gfx: &[String], nvidia: bool) -> Vec<Offer> {
    let mut out: Vec<Offer> = idx.backend.iter().filter(|r| r.channel != "withdrawn" && r.api.is_some_and(api_ok)).filter_map(|r| release_offer(idx, r, os, arch, gfx, nvidia)).collect();
    out.sort_by(|a, b| version_key(b.version()).cmp(&version_key(a.version())));
    out
}

/// What to install when nothing says otherwise: the newest stable version with a module for the machine's GPU, else the
/// newest with one, else the newest stable, else the newest.
pub fn default_offer(offers: &[Offer]) -> Option<&Offer> {
    let fits = |o: &&Offer| o.sniffed.is_some();
    offers.iter().filter(fits).find(|o| o.release.stable()).or_else(|| offers.iter().find(fits)).or_else(|| offers.iter().find(|o| o.release.stable())).or(offers.first())
}

/// The OS and CPU names the app files of the index use.
pub fn this_platform() -> (&'static str, &'static str) {
    (std::env::consts::OS, std::env::consts::ARCH)
}

/// A newer app for this computer: the release, its file here and where that is (a URL, or a path when the index is a
/// file).
#[derive(Clone, Debug, PartialEq)]
pub struct AppUpdate {
    pub release: Release,
    pub file: File,
    pub at: String,
}

/// A newer app than this one for this computer: the newest stable release above this version (a beta when this app
/// is a beta that a newer beta follows).
pub fn app_update(idx: &Index) -> Option<AppUpdate> {
    let (os, arch) = this_platform();
    app_update_for(idx, APP_VERSION, os, arch)
}

/// The same for an app of version `mine` on another system.
pub fn app_update_for(idx: &Index, mine: &str, os: &str, arch: &str) -> Option<AppUpdate> {
    let me_beta = idx.app.iter().any(|r| r.version == mine && r.channel == "beta");
    let mine = version_key(mine);
    // (what the app can put in itself: the disk image on macOS, the installer on Windows; else whatever there is)
    let kind = match os {
        "macos" => ".dmg",
        "windows" => "-setup.exe",
        _ => "",
    };
    let mut best: Option<(&Release, &File)> = None;
    for r in &idx.app {
        if version_key(&r.version) <= mine || !(r.stable() || me_beta && r.channel == "beta") {
            continue;
        }
        let here = || r.files.iter().filter(|f| f.os == os && f.arch == arch);
        let Some(f) = here().find(|f| f.name.ends_with(kind)).or_else(|| here().next()) else { continue };
        if best.is_none_or(|(b, _)| version_key(&r.version) > version_key(&b.version)) {
            best = Some((r, f));
        }
    }
    best.map(|(r, f)| AppUpdate { release: r.clone(), file: f.clone(), at: idx.locate(f) })
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: &str = r#"{"schema": 1, "backend": [
      {"version": "0.5.1", "channel": "beta", "api": 5, "files": [
        {"name": "korat-backend-0.5.1-linux-x86_64.tar.gz", "kind": "trunk", "path": "backend/v0.5.1/t.tar.gz", "sha256": "aa", "bytes": 10, "os": "linux", "arch": "x86_64"},
        {"name": "korat-module-rocm7-0.5.1-linux-x86_64.tar.gz", "kind": "module", "path": "backend/v0.5.1/r.tar.gz", "sha256": "ab", "bytes": 900, "os": "linux", "arch": "x86_64",
         "module": {"id": "rocm7", "vendor": "amd", "gfx": [], "runtime": "ROCm 7.2.0"}},
        {"name": "korat-module-gfx1201-0.5.1-linux-x86_64.tar.gz", "kind": "module", "path": "backend/v0.5.1/m.tar.gz", "sha256": "ac", "bytes": 90, "os": "linux", "arch": "x86_64",
         "module": {"id": "gfx1201", "vendor": "amd", "gfx": ["gfx1201"], "kernels": "korat", "runtime": "HIP 7.1.0"}},
        {"name": "korat-module-cuda12-0.5.1-linux-x86_64.tar.gz", "kind": "module", "path": "backend/v0.5.1/c.tar.gz", "sha256": "ad", "bytes": 900, "os": "linux", "arch": "x86_64",
         "module": {"id": "cuda12", "vendor": "nvidia", "runtime": "CUDA 12.8"}}]},
      {"version": "0.5.0", "channel": "stable", "api": 5, "files": [
        {"name": "korat-backend-0.5.0-linux-x86_64.tar.gz", "kind": "trunk", "path": "backend/v0.5.0/t.tar.gz", "sha256": "ba", "bytes": 10, "os": "linux", "arch": "x86_64"},
        {"name": "korat-module-gfx1201-0.5.0-linux-x86_64.tar.gz", "kind": "module", "path": "backend/v0.5.0/m.tar.gz", "sha256": "bb", "bytes": 90, "os": "linux", "arch": "x86_64",
         "module": {"id": "gfx1201", "vendor": "amd", "gfx": ["gfx1201"], "kernels": "korat", "runtime": "HIP 7.1.0", "label": "RDNA 4 Korat+HIP7.1.0 x"}}]},
      {"version": "0.4.0", "channel": "stable", "api": 3, "files": [
        {"name": "x", "path": "backend/v0.4.0/x.tar.gz", "sha256": "cc", "bytes": 30, "os": "linux", "arch": "x86_64", "gfx": ["gfx1201"], "hip": "system"}]},
      {"version": "0.3.5", "channel": "withdrawn", "api": 5, "files": [
        {"name": "korat-backend-0.3.5-linux-x86_64.tar.gz", "kind": "trunk", "path": "backend/v0.3.5/y.tar.gz", "sha256": "dd", "bytes": 30, "os": "linux", "arch": "x86_64"}]}
    ], "app": [
      {"version": "9.0.0", "channel": "stable", "files": [{"name": "Korat-9.0.0-macos-aarch64.dmg", "path": "app/v9.0.0/k.dmg", "sha256": "ff", "bytes": 5, "os": "macos", "arch": "aarch64"},
        {"name": "Korat-9.0.0-windows-x86_64.zip", "path": "app/v9.0.0/k.zip", "sha256": "fe", "bytes": 5, "os": "windows", "arch": "x86_64"},
        {"name": "Korat-9.0.0-windows-x86_64-setup.exe", "path": "app/v9.0.0/k.exe", "sha256": "fd", "bytes": 5, "os": "windows", "arch": "x86_64"}]},
      {"version": "9.1.0", "channel": "beta", "files": [{"name": "Korat-9.1.0-macos-aarch64.dmg", "path": "app/v9.1.0/k.dmg", "sha256": "ff", "bytes": 5, "os": "macos", "arch": "aarch64"}]}
    ]}"#;

    #[test]
    fn offers_fit_the_machine_and_the_app() {
        let idx = parse(INDEX.as_bytes(), "https://x.dev").unwrap();
        let g = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let o = backend_offers(&idx, "linux", "x86_64", &g(&["gfx1036", "gfx1201"]), false);
        // withdrawn and api 2 left out, newest first; the module for the GPU, not the one for every AMD GPU
        assert_eq!(o.iter().map(|o| o.version()).collect::<Vec<_>>(), ["0.5.1", "0.5.0"]);
        let m = o[0].module(None).unwrap();
        assert_eq!((o[0].at.as_str(), m.at.as_str()), ("https://x.dev/backend/v0.5.1/t.tar.gz", "https://x.dev/backend/v0.5.1/m.tar.gz"));
        assert_eq!(m.info.id, "gfx1201");
        // named after the architecture and what it runs on (a label, when the index has one, as it is)
        assert_eq!(m.info.words(), "RDNA 4 Korat1.0+HIP7.1.0");
        assert_eq!(o[1].module(None).unwrap().info.words(), "RDNA 4 Korat+HIP7.1.0 x");
        assert_eq!(o[0].module(Some("cuda12")).unwrap().info.words(), "cuda12 CUDA12.8");
        assert_eq!(o[0].modules.len(), 3);
        assert_eq!(o[0].about(), "0 MB");
        // the default is the newest stable one, not the newer beta
        assert_eq!(default_offer(&o).unwrap().version(), "0.5.0");
        // another AMD GPU: the ROCm module (0.5.0 has none for it: offered, not the default); NVIDIA: CUDA
        let other = backend_offers(&idx, "linux", "x86_64", &g(&["gfx1100"]), false);
        assert_eq!(other.iter().map(|o| (o.version(), o.sniffed.clone())).collect::<Vec<_>>(), [("0.5.1", Some("rocm7".to_owned())), ("0.5.0", None)]);
        assert_eq!(default_offer(&other).unwrap().version(), "0.5.1");
        assert_eq!(backend_offers(&idx, "linux", "x86_64", &[], true)[0].sniffed.as_deref(), Some("cuda12"));
        assert!(backend_offers(&idx, "linux", "x86_64", &[], false).iter().all(|o| o.sniffed.is_none()));
        assert!(backend_offers(&idx, "linux", "aarch64", &g(&["gfx1201"]), false).is_empty());
        assert!(backend_offers(&idx, "windows", "x86_64", &g(&["gfx1201"]), false).is_empty(), "no Windows packages in that index");
    }

    #[test]
    fn every_rdna4_gpu_gets_the_korat_module() {
        let m = |id: &str, gfx: &[&str]| Module { id: id.into(), vendor: "amd".into(), gfx: gfx.iter().map(|g| g.to_string()).collect(), ..Module::default() };
        let (rocm, rdna4) = (m("rocm7", &[]), m("rdna4", &["gfx1200", "gfx1201"]));
        let mods = [&rocm, &rdna4];
        let pick = |gpu: &str| module_for(&mods, &[gpu.to_owned()], false).map(|m| m.id.clone());
        // RX 9060 XT / 9060 and the gfx1201 parts on Korat's kernels, never the ROCm module; other AMD GPUs on ROCm
        assert_eq!(pick("gfx1200").as_deref(), Some("rdna4"));
        assert_eq!(pick("gfx1201").as_deref(), Some("rdna4"));
        assert_eq!(pick("gfx1100").as_deref(), Some("rocm7"));
        // the newest of the architecture by default; grouped by architecture, newest first
        let newer = Module { id: "rdna4-hip72".into(), vendor: "amd".into(), gfx: vec!["gfx1200".into(), "gfx1201".into()], kernels: "korat".into(), runtime: "HIP 7.2.0".into(), ..Module::default() };
        let rdna4 = Module { runtime: "HIP 7.1.0".into(), kernels: "korat".into(), ..rdna4 };
        let mods = [&rocm, &rdna4, &newer];
        assert_eq!(default_module(&mods, &["gfx1201".to_owned()], false).map(|m| m.id.as_str()), Some("rdna4-hip72"));
        let groups = by_device(&mods);
        assert_eq!(
            groups.iter().map(|(d, v)| (d.as_str(), v.iter().map(|m| m.words()).collect::<Vec<_>>())).collect::<Vec<_>>(),
            [("rocm7", vec!["rocm7".to_owned()]), ("RDNA 4", vec!["RDNA 4 Korat1.0+HIP7.2.0".to_owned(), "RDNA 4 Korat1.0+HIP7.1.0".to_owned()])]
        );
        // a newer Korat version is newer than a newer runtime; a label of before the Korat version gets it
        let korat11 = Module { id: "rdna4-11".into(), korat: "1.1".into(), ..rdna4.clone() };
        let mods = [&rdna4, &newer, &korat11];
        assert_eq!(default_module(&mods, &["gfx1201".to_owned()], false).map(|m| m.id.as_str()), Some("rdna4-11"));
        assert_eq!(korat11.words(), "RDNA 4 Korat1.1+HIP7.1.0");
        let old = Module { device: "RDNA 4".into(), label: "RDNA 4 Korat+HIP7.1.0".into(), ..rdna4.clone() };
        assert_eq!(old.words(), "RDNA 4 Korat1.0+HIP7.1.0");
    }

    #[test]
    fn app_updates() {
        let idx = parse(INDEX.as_bytes(), "https://x.dev").unwrap();
        let (os, arch) = this_platform();
        if (os, arch) == ("macos", "aarch64") {
            let up = app_update(&idx).unwrap();
            assert_eq!((up.release.version.as_str(), up.at.as_str()), ("9.0.0", "https://x.dev/app/v9.0.0/k.dmg"));
        }
        let found = |mine: &str, os: &str, arch: &str| app_update_for(&idx, mine, os, arch).map(|u| (u.release.version, u.file.name));
        // the newest stable one above this version; the beta only for an app that is a beta itself
        assert_eq!(found("1.0.0", "macos", "aarch64"), Some(("9.0.0".into(), "Korat-9.0.0-macos-aarch64.dmg".into())));
        assert_eq!(found("9.0.0", "macos", "aarch64"), None);
        assert_eq!(found("9.0.5", "macos", "aarch64"), None);
        assert_eq!(found("1.0.0", "macos", "x86_64"), None);
        // Windows: the installer, not the zip beside it
        assert_eq!(found("1.0.0", "windows", "x86_64"), Some(("9.0.0".into(), "Korat-9.0.0-windows-x86_64-setup.exe".into())));
        let beta = INDEX.replace(r#""version": "9.0.0", "channel": "stable""#, r#""version": "9.0.0", "channel": "beta""#);
        let idx = parse(beta.as_bytes(), "https://x.dev").unwrap();
        assert_eq!(app_update_for(&idx, "9.0.0", "macos", "aarch64").map(|u| u.release.version), Some("9.1.0".into()));
        assert_eq!(app_update_for(&idx, "1.0.0", "macos", "aarch64"), None);
        assert!(parse(br#"{"schema": 2}"#, "").is_err());
    }
}
