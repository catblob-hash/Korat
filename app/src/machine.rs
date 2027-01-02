//! The machine a backend runs on, as making an instance sees it: what it is (its GPUs, the instance names taken there,
//! and for an instance, what its backend is and runs), and putting a backend there for an instance (a trunk and the
//! kernel library for the machine's GPU, fresh from the release index), making an instance, giving one another version,
//! and the one-time steps a login may need (trusting the host key, a key instead of a password). What GPU runtime the
//! machine has installed itself is not looked at: a kernel library carries the one it needs.
//!
//! The backend keeps everything in one folder on that machine ($KORAT_HOME, default ~/.korat, see the backend's
//! home.rs), and every instance has a backend of its own there (backends/<name>/): a new instance gets one installed
//! for it, whatever else the machine has, and deleting the instance deletes it. The app runs an instance's commands
//! with that instance's own program and never decides a path itself. An instance is a machine (this one or an SSH
//! host) and a name there.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;

use crate::local;
use crate::proc::command;
use std::time::{Duration, Instant};

use fluent::el::repaint;
use serde_json::Value;

use crate::app::App;
use crate::conn::{ConnSettings, Mode, sh_quote};
use crate::i18n::{Lang, tr_in};
use crate::releases::{self, Offer};

/// Why a command did not get to run on the machine (the login failed); the command's own failure is not this.
#[derive(Clone, Debug, PartialEq)]
pub enum Reach {
    /// The machine's host key is not in known_hosts yet.
    HostKey,
    /// The login wants a password (no key of this computer is accepted there).
    Auth,
    BadHost(String),
    Unreachable(String),
    Other(String),
}

impl Reach {
    pub fn words(&self, host: &str) -> String {
        match self {
            Reach::HostKey => format!("第一次连 {host}：还没记下它的主机密钥"),
            Reach::Auth if cfg!(feature = "phone") => format!("{host} 没接受这台手机的 ssh 密钥"),
            Reach::Auth => format!("{host} 要密码登录（还没有这台电脑的 ssh 密钥）"),
            // (what is left of "ssh: Could not resolve hostname nope: nodename nor servname provided, or not known")
            Reach::BadHost(e) => format!("找不到主机 {host}（{}）", e.rsplit_once(": ").map_or(e.as_str(), |(_, why)| why)),
            Reach::Unreachable(e) => format!("连不上 {host}：{e}。开机了吗？在同一个网络里吗？"),
            Reach::Other(e) => e.clone(),
        }
    }

    fn from_ssh(err: &str) -> Reach {
        let e = err.trim();
        let last = e.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or(e).trim().to_owned();
        if e.contains("Host key verification failed") || e.contains("No ED25519 host key is known") || e.contains("host key for") && e.contains("not known") {
            Reach::HostKey
        } else if e.contains("Permission denied") || e.contains("Too many authentication failures") {
            Reach::Auth
        } else if e.contains("Could not resolve hostname") || e.contains("nodename nor servname") {
            Reach::BadHost(last)
        } else if ["timed out", "No route to host", "Connection refused", "Network is unreachable", "Connection closed", "Connection reset"].iter().any(|w| e.contains(w)) {
            Reach::Unreachable(last)
        } else {
            Reach::Other(if last.is_empty() { "ssh 失败".into() } else { last })
        }
    }
}

/// What came back from a command on the machine.
pub struct Ran {
    pub ok: bool,
    pub code: Option<i32>,
    pub out: String,
    pub err: String,
}

fn ssh_args(s: &ConnSettings) -> Vec<String> {
    let mut a = Vec::new();
    if !s.key.trim().is_empty() {
        // (ssh expands the ~ of -i itself)
        a.extend(["-i".to_owned(), s.key.trim().to_owned()]);
    }
    a.extend(s.ssh_options.split_whitespace().map(str::to_owned));
    a
}

/// `ssh` with the options every call shares: no prompts (the app has no terminal), a login shared between calls.
pub fn ssh(s: &ConnSettings, trust_new: bool) -> Command {
    let mut c = command("ssh");
    // (a connection nothing comes over any more is given up after 20 seconds, for another to be tried)
    c.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=4"]);
    if trust_new {
        c.args(["-o", "StrictHostKeyChecking=accept-new"]);
    }
    c.args(ssh_args(s));
    c
}

/// The shell words that run the instance's backend program there: its own (`$KORAT_HOME/backends/<name>/korat-serve`;
/// `current/korat-serve` only for an instance of before backends of their own, which has none).
pub fn backend(s: &ConnSettings) -> String {
    format!("{}\"$B\"", backend_vars(s))
}

/// What a script that runs it begins with: $KORAT_HOME, and the program as $B.
pub fn backend_vars(s: &ConnSettings) -> String {
    let mut c = home_prefix(s);
    c.push_str(&format!("B=\"${{KORAT_HOME:-$HOME/.korat}}/backends\"/{}/korat-serve; ", sh_quote(&s.name)));
    c.push_str("[ -x \"$B\" ] || B=\"${KORAT_HOME:-$HOME/.korat}/current/korat-serve\"; ");
    c
}

/// A command for the machine: `backend <words...>`.
pub fn backend_cmd(s: &ConnSettings, words: &[&str]) -> String {
    let mut c = backend(s);
    for w in words {
        c.push(' ');
        c.push_str(&sh_quote(w));
    }
    c
}

/// Where the shared logins of this very process are (two that shared one place could end each other's).
fn control_path() -> String {
    format!("ControlPath=/tmp/korat-ssh-{}-%C", std::process::id())
}

/// The shared logins, by how they log in: whether one was made. Held while one is looked for and made: a second master at the
/// same time would find the place taken, go on without one, and with it lose the time after which it leaves.
type Masters = Mutex<Vec<(ConnSettings, std::sync::Arc<Mutex<bool>>)>>;

fn masters() -> &'static Masters {
    static M: Masters = Mutex::new(Vec::new());
    &M
}

/// The app leaves: no login of its own stays behind it.
#[cfg_attr(not(feature = "desktop"), allow(dead_code))]
pub fn end_masters() {
    #[cfg(feature = "phone")]
    crate::far::reset();
    for (s, made) in std::mem::take(&mut *masters().lock().unwrap_or_else(|p| p.into_inner())) {
        if *made.lock().unwrap_or_else(|p| p.into_inner()) {
            let _ = ssh(&s, false).args(["-o", &control_path(), "-O", "exit"]).arg(s.host.trim()).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status();
        }
    }
}

/// A shared login to the host for the calls that follow (kept 10 minutes after the last, which is also how long one is
/// left of an app that crashed). Started on its own with no output to inherit: a master started by a call whose output
/// is read keeps that output open, and the read waits for the master to end.
fn ensure_master(s: &ConnSettings, trust_new: bool) {
    let mine = {
        let mut all = masters().lock().unwrap_or_else(|p| p.into_inner());
        match all.iter().find(|(a, _)| (&a.host, &a.key, &a.ssh_options) == (&s.host, &s.key, &s.ssh_options)) {
            Some((_, mine)) => mine.clone(),
            None => {
                all.push((s.clone(), Default::default()));
                all[all.len() - 1].1.clone()
            }
        }
    };
    let mut made = mine.lock().unwrap_or_else(|p| p.into_inner());
    let path = control_path();
    let mut check = ssh(s, false);
    check.args(["-o", &path, "-O", "check"]).arg(s.host.trim()).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    if *made && check.status().is_ok_and(|st| st.success()) {
        return;
    }
    let mut m = ssh(s, trust_new);
    m.args(["-o", &path, "-o", "ControlMaster=yes", "-o", "ControlPersist=600", "-N", "-f"]).arg(s.host.trim()).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    // (-f: back once logged in; a failed login shows in the call itself)
    *made = m.status().is_ok_and(|st| st.success());
}

/// Runs a POSIX shell script on the machine (over ssh, or here), with `input` on its stdin; `progress` hears how much
/// of it went. Err only when the machine could not be reached.
pub fn run_script(s: &ConnSettings, script: &str, input: Option<&Path>, timeout: Duration, trust_new: bool, progress: impl FnMut(u64, u64)) -> Result<Ran, Reach> {
    run_script_lines(s, script, input, timeout, trust_new, progress, |_| {})
}

/// The same, with every line of the script's output to `on_line` as it comes.
pub fn run_script_lines(s: &ConnSettings, script: &str, input: Option<&Path>, timeout: Duration, trust_new: bool, mut progress: impl FnMut(u64, u64), mut on_line: impl FnMut(&str)) -> Result<Ran, Reach> {
    // (a phone starts no ssh)
    #[cfg(feature = "phone")]
    if s.mode == Mode::Ssh {
        return crate::far::run(s, script, input, timeout, trust_new, progress, on_line);
    }
    let mut c = match s.mode {
        Mode::Ssh => {
            if s.host.trim().is_empty() {
                return Err(Reach::Other("没填主机".into()));
            }
            let mut c = ssh(s, trust_new);
            if cfg!(unix) && input.is_none() {
                // through the shared login (without one, ssh logs in by itself)
                ensure_master(s, trust_new);
                c.args(["-o", "ControlMaster=no", "-o", &control_path()]);
            } else {
                c.args(["-o", "ControlMaster=no", "-o", "ControlPath=none"]);
            }
            // (through sh whatever the login shell is)
            c.arg(s.host.trim()).arg(format!("sh -c {}", sh_quote(script)));
            c
        }
        Mode::NoEngine => return Err(Reach::Other("无引擎".into())),
        Mode::Local => {
            let mut c = command("sh");
            c.arg("-c").arg(script);
            c
        }
    };
    c.stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| Reach::Other(format!("启动 {} 失败：{e}", if s.mode == Mode::Ssh { "ssh" } else { "sh" })))?;
    let out = child.stdout.take().expect("stdout");
    let mut err = child.stderr.take().expect("stderr");
    let (line_tx, lines) = std::sync::mpsc::channel::<String>();
    let reader = std::thread::spawn(move || {
        use std::io::BufRead;
        let mut all = String::new();
        let mut r = std::io::BufReader::new(out);
        let mut line = String::new();
        while r.read_line(&mut line).is_ok_and(|n| n > 0) {
            let _ = line_tx.send(line.trim_end().to_owned());
            all.push_str(&line);
            line.clear();
        }
        all
    });
    let err_reader = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = err.read_to_end(&mut b);
        #[cfg(windows)]
        return crate::win::said_by_ssh(&b);
        #[cfg(not(windows))]
        String::from_utf8_lossy(&b).into_owned()
    });
    let started = Instant::now();
    if let (Some(path), Some(mut stdin)) = (input, child.stdin.take()) {
        let total = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let mut f = std::fs::File::open(path).map_err(|e| Reach::Other(format!("{}：{e}", path.display())))?;
        let mut buf = vec![0u8; 1 << 18];
        let mut sent = 0u64;
        loop {
            let n = f.read(&mut buf).map_err(|e| Reach::Other(e.to_string()))?;
            if n == 0 {
                break;
            }
            if stdin.write_all(&buf[..n]).is_err() {
                break;
            }
            sent += n as u64;
            progress(sent, total);
            while let Ok(l) = lines.try_recv() {
                on_line(&l);
            }
        }
    }
    let status = loop {
        while let Ok(l) = lines.try_recv() {
            on_line(&l);
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if started.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Reach::Other("超时".into()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => return Err(Reach::Other(e.to_string())),
        }
    };
    let out = reader.join().unwrap_or_default();
    while let Ok(l) = lines.try_recv() {
        on_line(&l);
    }
    let err = err_reader.join().unwrap_or_default();
    // ssh itself failing exits 255 (a command there could too, but none of ours does)
    if s.mode == Mode::Ssh && status.code() == Some(255) {
        return Err(Reach::from_ssh(&err));
    }
    Ok(Ran { ok: status.success(), code: status.code(), out, err })
}

/// Whether these words say that the machine could not be reached ([`Reach::Unreachable`]), and not that something went wrong there.
pub fn unreached(words: &str) -> bool {
    words.starts_with("连不上 ")
}

/// What ssh said when it failed, in words.
pub fn ssh_words(s: &ConnSettings, err: &str) -> String {
    Reach::from_ssh(err).words(&where_(s))
}

/// Starts the instance with its options; its answer. (On another machine: as one that is held there, see `hold`.)
pub fn start(s: &ConnSettings) -> Result<Value, String> {
    const LIMIT: Duration = Duration::from_secs(180);
    if !crate::hold::holds(s) {
        return backend_json(s, &s.start_words().iter().map(String::as_str).collect::<Vec<_>>(), LIMIT);
    }
    let script = crate::hold::start_script(s, &crate::conn::words(&s.args));
    answer(run_script(s, &script, None, LIMIT, false, |_, _| {}).map_err(|e| e.words(&where_(s)))?)
}

/// Runs the backend program there with these words; its JSON answer, or what went wrong in words.
pub fn backend_json(s: &ConnSettings, words: &[&str], timeout: Duration) -> Result<Value, String> {
    let host = where_(s);
    answer(backend_run(s, words, timeout).map_err(|e| e.words(&host))?)
}

fn answer(r: Ran) -> Result<Value, String> {
    if r.code == Some(127) || r.err.contains("No such file or directory") && r.out.trim().is_empty() {
        return Err(NOT_INSTALLED.into());
    }
    let v: Value = serde_json::from_str(r.out.trim()).unwrap_or(Value::Null);
    if !r.ok || v.is_null() {
        let msg = v["error"].as_str().map(str::to_owned).unwrap_or_else(|| {
            let e = r.err.trim();
            let e = e.strip_prefix("Error: ").unwrap_or(e);
            if e.is_empty() { r.out.trim().chars().take(400).collect() } else { e.chars().take(1200).collect() }
        });
        return Err(if msg.starts_with("usage: korat-serve") { OLD_BACKEND.into() } else { msg });
    }
    Ok(v)
}

/// Runs the instance's backend program there with these words: through the machine's shell, or (this computer, when
/// it has no POSIX shell) by itself.
pub fn backend_run(s: &ConnSettings, words: &[&str], timeout: Duration) -> Result<Ran, Reach> {
    if !s.has_backend() { return Err(Reach::Other("无引擎".into())); }
    if native(s) { local::run(s, words, timeout) } else { run_script(s, &backend_cmd(s, words), None, timeout, false, |_, _| {}) }
}

/// Use the local program directly on Windows.
fn native(s: &ConnSettings) -> bool {
    s.mode == Mode::Local && cfg!(windows)
}

pub const NOT_INSTALLED: &str = "那台机器上还没装服务端";
pub const OLD_BACKEND: &str = "那个安装目录里的服务端是旧版（没有 ls / start 这些命令）：换一个安装目录";

// ---------------------------------------------------------------- what the machine is

#[derive(Clone, Debug, Default)]
pub struct Probe {
    /// its own name (`hostname`)
    pub hostname: String,
    pub os: String,
    /// the system's own name ("Ubuntu 26.04.1 LTS")
    pub os_name: String,
    pub arch: String,
    /// the CPU's model and its hardware threads
    pub cpu: String,
    pub threads: u32,
    /// memory, bytes
    pub ram: u64,
    /// (bytes, model) of every NVMe drive
    pub nvme: Vec<(u64, String)>,
    /// (gfx target, memory in bytes) of every AMD GPU the kernel driver lists (integrated ones too)
    pub gpus: Vec<(String, u64)>,
    /// (name, memory in bytes) of every NVIDIA GPU
    pub nvidia: Vec<(String, u64)>,
    /// their targets ("sm_120"), as far as they are known
    pub sm: Vec<String>,
    /// the shells there: name and path (the Agent's commands run in one)
    pub shells: Vec<(String, String)>,
    /// /dev/kfd: ok | denied (not in the render group) | none (no amdgpu driver)
    pub kfd: String,
    pub home: String,
    /// the names instances have there (instance files, backends): a new one gets another
    pub names: Vec<String>,
    /// the instance's backend program there, when it is (only looked for when the probe is for an instance)
    pub bin: Option<String>,
    /// its `ls`
    pub ls: Option<Value>,
    pub ls_error: Option<String>,
    /// looked at over SSH
    pub far: bool,
}

impl Probe {
    pub fn installed(&self) -> bool {
        self.ls.is_some()
    }

    pub fn instances(&self) -> Vec<Value> {
        self.ls.as_ref().and_then(|l| l["instances"].as_array().cloned()).unwrap_or_default()
    }

    /// An instance there, as its backend's `ls` says.
    pub fn instance(&self, name: &str) -> Option<Value> {
        self.instances().into_iter().find(|i| i["name"].as_str() == Some(name))
    }

    /// The targets of the GPUs there ("gfx1201", "sm_120").
    pub fn gfx(&self) -> Vec<String> {
        self.gpus.iter().map(|(g, _)| g).chain(&self.sm).cloned().collect()
    }

    /// Whether a backend can run there: Linux, or this computer when it is Windows (over SSH the app speaks to a POSIX shell).
    pub fn hosts(&self) -> bool {
        self.os == "Linux" || self.os == "Windows" && !self.far
    }

    /// The backend versions there are for this machine (newest first), from the release index.
    pub fn offers(&self, idx: &releases::Index) -> Vec<Offer> {
        releases::backend_offers(idx, self.os_key(), &self.arch, &self.gfx(), !self.nvidia.is_empty())
    }

    /// Its OS as the release index names it.
    pub fn os_key(&self) -> &'static str {
        match self.os.as_str() {
            "Windows" => "windows",
            "Darwin" => "macos",
            _ => "linux",
        }
    }

    /// What stands between this machine and running the backend, in words (none: it can).
    pub fn problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        if self.os == "Windows" {
            if self.far {
                p.push("这台机器是 Windows：在它上面装 Korat 来用（SSH 只能连 Linux）".into());
            } else if self.gpus.is_empty() && !self.nvidia.is_empty() {
                p.push("这台电脑是 NVIDIA 显卡：服务端在 Windows 上还只支持 AMD 显卡".into());
            } else if self.gpus.is_empty() {
                p.push("这台电脑上没有找到服务端支持的 AMD 显卡（RX 9070 / 9060 系列、AI PRO R9700）".into());
            }
            return p;
        }
        if self.os.is_empty() {
            p.push("认不出这台机器的系统：SSH 只能连 Linux".into());
            return p;
        }
        if self.os != "Linux" {
            p.push(format!("这台机器是 {}：服务端只能在 Linux 和 Windows 上跑", if self.os == "Darwin" { "macOS" } else { &self.os }));
            return p;
        }
        // (the GPU of a CPU does not count beside an NVIDIA card)
        if !self.nvidia.is_empty() && self.gpus.iter().all(|(g, _)| integrated(g)) {
            if !self.sm.iter().any(|t| t == "sm_120") {
                p.push("这台机器的 NVIDIA 显卡服务端还不支持（支持的是 Blackwell：RTX 50 系列、RTX PRO Blackwell）".into());
            }
            return p;
        }
        match self.kfd.as_str() {
            "none" => p.push("没有 AMD 显卡驱动（/dev/kfd 不存在）：要装 amdgpu 驱动".into()),
            "denied" => p.push("当前用户不能用显卡（不在 render 组）：在那台机器上运行 sudo usermod -aG render,video $USER，再重新登录".into()),
            _ => {}
        }
        if self.kfd != "none" && self.gpus.is_empty() {
            p.push("驱动没有列出任何 AMD 显卡".into());
        }
        p
    }

    /// The system and every device found that the backend computes or keeps data on: GPUs (not an integrated one:
    /// that is part of the CPU), the CPU, memory, NVMe drives. "Ubuntu 26.04.1 LTS · RX 9070 Series 16 GB · AMD Ryzen 7
    /// 7700 · RAM 32 GB · NVMe BIWIN X570 2TB".
    pub fn summary(&self) -> String {
        self.summary_in(crate::i18n::lang())
    }

    /// The same in one language, whichever the interface is in (the Agent keeps it).
    pub fn summary_in(&self, l: Lang) -> String {
        let os = if !self.os_name.trim().is_empty() {
            self.os_name.trim().to_owned()
        } else if self.os == "Darwin" {
            "macOS".into()
        } else {
            self.os.clone()
        };
        let mut w = vec![os];
        let gpus = self.gpu_words_in(l);
        if !gpus.is_empty() {
            w.push(gpus);
        }
        if !self.cpu.trim().is_empty() {
            w.push(cpu_name(&self.cpu));
        }
        if self.ram > 0 {
            w.push(tr_in(l, &format!("内存 {} GB", ram_gb(self.ram))));
        }
        for (bytes, model) in &self.nvme {
            w.push(nvme_name(*bytes, model));
        }
        w.join(" · ")
    }

    /// Its GPUs (not integrated ones), in words ("RX 9070 系列 / AI PRO R9700 16 GB").
    fn gpu_words_in(&self, l: Lang) -> String {
        let mut words = Vec::new();
        let gb = |m: u64| format!("{:.0} GB", m as f64 / (1u64 << 30) as f64);
        for (gfx, mem) in self.gpus.iter().filter(|(g, _)| !integrated(g)) {
            let name = tr_in(l, gpu_zh(gfx));
            words.push(if *mem > 0 { format!("{name} {}", gb(*mem)) } else { name });
        }
        for (name, mem) in &self.nvidia {
            let name = name.trim_start_matches("NVIDIA ").to_owned();
            words.push(if *mem > 0 { format!("{name} {}", gb(*mem)) } else { name });
        }
        crate::i18n::list_in(l, &words)
    }
}

/// GPUs that are part of a CPU (APUs): their gfx targets.
pub fn integrated(gfx: &str) -> bool {
    ["gfx902", "gfx909", "gfx90c", "gfx1013", "gfx1033", "gfx1035", "gfx1036", "gfx1037", "gfx103c", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"].contains(&gfx)
}

/// A CPU's model without the marks and the core count ("AMD Ryzen 7 7700 8-Core Processor" -> "AMD Ryzen 7 7700").
fn cpu_name(model: &str) -> String {
    let mut m = model.replace("(R)", "").replace("(TM)", "").replace("(tm)", "");
    if let Some(at) = m.find("-Core Processor") {
        m.truncate(at);
        // (and the count before it)
        let cut = m.trim_end().rfind(' ').unwrap_or(m.len());
        m.truncate(cut);
    }
    for tail in [" Processor", " CPU"] {
        if let Some(at) = m.find(tail) {
            m.truncate(at);
        }
    }
    let m = m.split('@').next().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    if m.is_empty() { model.trim().to_owned() } else { m }
}

/// Memory as a module size: the kernel keeps some, so up to the next multiple of 8 GB (30.0 GiB of 32 GB -> 32).
fn ram_gb(bytes: u64) -> u64 {
    let gib = bytes as f64 / (1u64 << 30) as f64;
    if gib < 8.0 { gib.ceil() as u64 } else { ((gib / 8.0).ceil() * 8.0) as u64 }
}

/// Whether a drive's model says its size ("X570 2TB", "990 PRO 4T").
fn says_size(model: &str) -> bool {
    model.to_ascii_uppercase().split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
        let digits = w.trim_end_matches(|c: char| c.is_ascii_alphabetic());
        let unit = &w[digits.len()..];
        !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) && ["TB", "GB", "T", "G"].contains(&unit)
    })
}

/// An NVMe drive: its model, and its size when the model does not say ("NVMe BIWIN X570 2TB").
fn nvme_name(bytes: u64, model: &str) -> String {
    let model = model.trim();
    let tb = bytes as f64 / 1e12;
    let size = if tb >= 1.0 { format!("{} TB", (tb * 10.0).round() / 10.0) } else { format!("{:.0} GB", bytes as f64 / 1e9) };
    match (model.is_empty(), says_size(model)) {
        (true, _) => format!("NVMe {size}"),
        (false, true) => format!("NVMe {model}"),
        (false, false) => format!("NVMe {model} {size}"),
    }
}

/// `gfx_target_version` of the kernel driver (120001) as a target name (gfx1201).
pub fn gfx_name(v: u64) -> String {
    format!("gfx{}{}{:x}", v / 10000, (v / 100) % 100, v % 100)
}

fn gpu_zh(gfx: &str) -> &str {
    match gfx {
        "gfx1201" => "RX 9070 系列 / AI PRO R9700",
        "gfx1200" => "RX 9060 系列",
        g => g,
    }
}

const PROBE: &str = r#"H="${KORAT_HOME:-$HOME/.korat}"
echo "hostname=$(hostname 2>/dev/null || uname -n)"
echo "os=$(uname -s)"
echo "osname=$( (. /etc/os-release && echo "$PRETTY_NAME") 2>/dev/null )"
echo "arch=$(uname -m)"
echo "cpu=$(awk -F: '/^model name/ {sub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo 2>/dev/null)"
echo "threads=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null)"
echo "ram=$(awk '/^MemTotal:/ {printf "%.0f", $2 * 1024}' /proc/meminfo 2>/dev/null)"
for b in /sys/block/nvme*; do
  [ -r "$b/size" ] || continue
  echo "nvme=$(( $(cat "$b/size") * 512 )) $(cat "$b/device/model" 2>/dev/null)"
done
for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  [ -r "$f" ] || continue
  v=$(awk '$1=="gfx_target_version"{print $2}' "$f")
  [ -n "$v" ] && [ "$v" != 0 ] || continue
  m=$(awk '$1=="size_in_bytes"{print $2}' "$(dirname "$f")/mem_banks/0/properties" 2>/dev/null)
  echo "gpu=$v ${m:-0}"
done
if [ -e /dev/kfd ]; then if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then echo kfd=ok; else echo kfd=denied; fi; else echo kfd=none; fi
if command -v nvidia-smi >/dev/null 2>&1; then
  # (an old driver does not know compute_cap)
  q=$(nvidia-smi --query-gpu=memory.total,compute_cap,name --format=csv,noheader,nounits 2>/dev/null) || q=$(nvidia-smi --query-gpu=memory.total,name --format=csv,noheader,nounits 2>/dev/null | sed 's/,/,,/')
  [ -z "$q" ] || echo "$q" | while IFS=, read -r m c n; do echo "nvgpu=$m $n"; echo "nvcap=$c"; done
elif [ -d /proc/driver/nvidia/gpus ]; then
  for f in /proc/driver/nvidia/gpus/*/information; do
    echo "nvgpu=0 $(awk -F: '$1=="Model" {sub(/^[ \t]+/, "", $2); print $2}' "$f")"
    d=${f%/information}; echo "nvid=$(cat "/sys/bus/pci/devices/${d##*/}/device" 2>/dev/null)"
  done
fi
if [ "$(uname -s)" = Darwin ]; then
  echo "osname=$(sw_vers -productName) $(sw_vers -productVersion)"
  echo "cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
  echo "ram=$(sysctl -n hw.memsize 2>/dev/null)"
fi
for s in bash zsh sh; do p=$(command -v "$s" 2>/dev/null) && echo "shell=$s $p"; done
echo "home=$H"
for f in "$H"/instances/*.toml "$H"/backends/*/korat-serve; do
  [ -f "$f" ] || continue
  case "$f" in *.toml) n=${f##*/}; echo "name=${n%.toml}" ;; *) n=${f%/korat-serve}; echo "name=${n##*/}" ;; esac
done
[ -n "$N" ] || exit 0
B="$H/backends/$N/korat-serve"
[ -x "$B" ] || B="$H/current/korat-serve"
if [ -x "$B" ]; then
  echo "bin=$B"
  echo "---ls---"
  "$B" ls 2>&1
  echo "---ls-exit=$?"
else
  echo "bin-missing=$B"
fi
"#;

/// Looks at the machine (reads only): what it is, the names taken there, and (the settings name an instance) what its
/// backend says.
pub fn probe(s: &ConnSettings, trust_new: bool) -> Result<Probe, Reach> {
    if native(s) {
        return Ok(local::probe(s));
    }
    let script = format!("{}N={}\n{PROBE}", home_prefix(s), sh_quote(&s.name));
    let r = run_script(s, &script, None, Duration::from_secs(40), trust_new, |_, _| {})?;
    let mut p = parse_probe(&r.out);
    p.far = s.mode == Mode::Ssh;
    if p.far && p.os.is_empty() && is_windows(s) {
        p.os = "Windows".into();
    }
    Ok(p)
}

/// The machine an ssh login leads to, whose shell ran no script of ours, is Windows (cmd reads the first word, PowerShell the
/// second).
fn is_windows(s: &ConnSettings) -> bool {
    // (a phone starts no ssh)
    if cfg!(feature = "phone") {
        return false;
    }
    let mut c = ssh(s, false);
    c.args(["-o", "ControlMaster=no", "-o", "ControlPath=none"]).arg(s.host.trim()).arg("echo %OS% $env:OS");
    c.stdin(Stdio::null()).stderr(Stdio::null()).output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("Windows_NT"))
}

/// The target of an NVIDIA card by its PCI device id, for the chips there is a module for (backend home.rs has the same):
/// GB202, GB203, GB206, GB207, GB205.
pub fn sm_of_pci(id: u16) -> Option<&'static str> {
    matches!(id, 0x2b80..=0x2dff | 0x2f00..=0x2fff).then_some("sm_120")
}

pub fn parse_probe(out: &str) -> Probe {
    let mut p = Probe::default();
    let (head, ls) = match out.split_once("---ls---\n") {
        Some((h, rest)) => (h, Some(rest)),
        None => (out, None),
    };
    for line in head.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        match k {
            "hostname" => p.hostname = v.trim().to_owned(),
            "os" => p.os = v.trim().to_owned(),
            "osname" => p.os_name = v.trim().to_owned(),
            "arch" => p.arch = v.trim().to_owned(),
            "cpu" => p.cpu = v.trim().to_owned(),
            "threads" => p.threads = v.trim().parse().unwrap_or(0),
            "ram" => p.ram = v.trim().parse().unwrap_or(0),
            "nvme" => {
                let (b, m) = v.trim().split_once(' ').unwrap_or((v.trim(), ""));
                if let Ok(b) = b.parse::<u64>() {
                    p.nvme.push((b, m.trim().to_owned()));
                }
            }
            "gpu" => {
                let mut it = v.split_whitespace();
                if let Some(g) = it.next().and_then(|g| g.parse::<u64>().ok()) {
                    p.gpus.push((gfx_name(g), it.next().and_then(|m| m.parse().ok()).unwrap_or(0)));
                }
            }
            "shell" => p.shells.extend(v.trim().split_once(' ').map(|(name, path)| (name.to_owned(), path.trim().to_owned()))),
            "kfd" => p.kfd = v.trim().to_owned(),
            "nvgpu" => {
                let (m, n) = v.trim().split_once(' ').unwrap_or(("0", v.trim()));
                p.nvidia.push((n.trim().to_owned(), m.trim().parse::<u64>().unwrap_or(0) << 20));
            }
            // (compute capability 12.0 = sm_120)
            "nvcap" => p.sm.extend(v.trim().split_once('.').filter(|(a, b)| [a, b].iter().all(|x| !x.is_empty() && x.bytes().all(|c| c.is_ascii_digit()))).map(|(a, b)| format!("sm_{a}{b}"))),
            "nvid" => p.sm.extend(u16::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok().and_then(sm_of_pci).map(str::to_owned)),
            "home" => p.home = v.trim().to_owned(),
            "name" => {
                let n = v.trim().to_owned();
                if !n.is_empty() && !p.names.contains(&n) {
                    p.names.push(n);
                }
            }
            "bin" => p.bin = Some(v.trim().to_owned()),
            _ => {}
        }
    }
    if let Some(rest) = ls {
        let (body, code) = match rest.rsplit_once("---ls-exit=") {
            Some((b, c)) => (b, c.trim().parse::<i32>().unwrap_or(1)),
            None => (rest, 1),
        };
        match serde_json::from_str::<Value>(body.trim()) {
            Ok(v) if code == 0 && v.is_object() => {
                if !v["api"].as_u64().is_some_and(releases::api_ok) {
                    let newer = v["api"].as_u64().is_some_and(|a| a > releases::API_MAX);
                    p.ls_error = Some(if newer {
                        format!("那台机器上的服务端（{}）比这个 app 新（接口版本 {}）：更新 app", v["version"].as_str().unwrap_or("?"), v["api"])
                    } else {
                        format!("那台机器上的服务端（{}）太旧，这个 app 用不了：装一个新版本", v["version"].as_str().unwrap_or("?"))
                    });
                } else {
                    p.ls = Some(v);
                }
            }
            _ => {
                let t = body.trim();
                p.ls_error = Some(if t.starts_with("usage: korat-serve") { OLD_BACKEND.to_owned() } else { format!("服务端的 ls 失败了：{}", t.chars().take(600).collect::<String>()) });
            }
        }
    }
    p
}

// ---------------------------------------------------------------- packages

/// What a package is: a backend version's trunk (host code, the same for every device) or one of its kernel libraries
/// (installed into the trunk put there before it). Packages come from the release index only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Backend,
    Module,
}

/// Where the version an instance gets comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// A version of the release index: the machine downloads it itself (else this app does and sends it).
    Release(Offer),
    /// The version an instance runs, when the index does not list it: nothing to install.
    Installed(String),
}

impl Source {
    pub fn version(&self) -> &str {
        match self {
            Source::Release(o) => o.version(),
            Source::Installed(v) => v,
        }
    }
}

/// Puts a package into the backend being made for instance NAME: $KORAT_HOME/backends/.next.<NAME> (KIND backend: a
/// trunk, fresh, whatever was there before) or its modules/<M> (KIND module: a kernel library of version V, into that
/// trunk). Nothing that runs changes until it is put in place (`COMMIT`). FROM is `url` (downloaded there, with curl or
/// wget, telling how far with got=<bytes> lines) or `stdin`; SHA, when given, must match. What it replaces goes into
/// its own temporary folder, deleted with it.
const INSTALL: &str = r#"set -e
H="${KORAT_HOME:-$HOME/.korat}"
mkdir -p "$H/backends" "$H/instances" "$H/logs" "$H/models"
X="$H/backends/.next.${NAME:?}"
if [ "$KIND" = module ]; then
  [ -x "$X/korat-serve" ] || { echo "那台机器上还没有给实例 $NAME 装的服务端：先装它，再装它的Kernel 库" >&2; exit 3; }
  D="$X/modules"; P="korat-${M:?}-"
  mkdir -p "$D"
else
  P=korat-service-
fi
t=$(mktemp -d "$H/backends/.incoming.XXXXXX")
trap 'rm -rf "${t:?}"' EXIT
if [ "$FROM" = url ]; then
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 --connect-timeout 20 -o "$t/p.tar.gz" "$URL" &
  elif command -v wget >/dev/null 2>&1; then
    wget -q -T 30 -t 3 -O "$t/p.tar.gz" "$URL" &
  else
    echo "这台机器上没有 curl 也没有 wget" >&2
    exit 5
  fi
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    echo "got=$({ wc -c < "$t/p.tar.gz"; } 2>/dev/null || echo 0)"
    sleep 0.5 2>/dev/null || sleep 1
  done
  wait "$pid" || { echo "那台机器下载不了 $URL" >&2; exit 6; }
else
  cat > "$t/p.tar.gz"
fi
if [ -n "$SHA" ]; then
  if command -v sha256sum >/dev/null 2>&1; then s=$(sha256sum "$t/p.tar.gz"); else s=$(shasum -a 256 "$t/p.tar.gz"); fi
  [ "${s%% *}" = "$SHA" ] || { echo "安装包校验不对（下载坏了？）" >&2; exit 7; }
fi
mkdir "$t/x"
tar -xzf "$t/p.tar.gz" -C "$t/x"
d=$(ls -d "$t/x/$P"* 2>/dev/null | head -n 1)
if [ "$KIND" = module ]; then
  [ -n "$d" ] && [ -f "$d/module.json" ] && [ -f "$d/lib/libkorat-gpu.so" ] || { echo "这个安装包不是Kernel 库 $M（没有 module.json 和 lib/libkorat-gpu.so）" >&2; exit 3; }
  [ "${d##*/$P}" = "$V" ] || { echo "这个Kernel 库是服务端 ${d##*/$P} 的，不是 $V 的" >&2; exit 3; }
  [ ! -e "$D/$M" ] || mv "$D/$M" "$t/old"
  mv "$d" "$D/$M"
  echo "installed=$M"
else
  [ -n "$d" ] && [ -x "$d/korat-serve" ] || { echo "这个安装包里没有 korat-serve" >&2; exit 3; }
  "$d/korat-serve" version >/dev/null || { echo "安装包里的 korat-serve 在这台机器上跑不起来" >&2; exit 3; }
  [ -z "$SHA" ] || echo "$SHA" > "$d/.sha256"
  # (when it came: `gc` leaves a backend of no instance alone for a while after, so the step that makes it gets to it)
  date +%s > "$d/.installed"
  [ ! -e "$X" ] || mv "$X" "$t/old"
  mv "$d" "$X"
  echo "installed=${d##*/$P}"
fi
"#;

/// Puts the backend made for instance NAME in place: the one it had moves aside (a program running from it keeps its
/// files; `gc` deletes it once nothing runs from it).
const COMMIT: &str = r#"set -e
H="${KORAT_HOME:-$HOME/.korat}"
X="$H/backends/.next.${NAME:?}"
[ -x "$X/korat-serve" ] || { echo "没有给实例 $NAME 装好的服务端" >&2; exit 3; }
if [ -e "$H/backends/$NAME" ]; then mv "$H/backends/$NAME" "$H/backends/.old.$NAME.$$"; fi
mv "$X" "$H/backends/$NAME"
echo "backend=$H/backends/$NAME"
"#;

/// What making instance NAME left when it failed: the backend being made, and (a new instance, NEW=1, whose instance
/// file was not made) the one put in place for it.
const DISCARD: &str = r#"H="${KORAT_HOME:-$HOME/.korat}"
rm -rf "${H:?}/backends/.next.${NAME:?}"
if [ "$NEW" = 1 ] && [ ! -e "$H/instances/$NAME.toml" ]; then rm -rf "${H:?}/backends/${NAME:?}"; fi
"#;

/// Puts instance NAME, which does not run, into another home ($T): its backend, its plugins, its file (last: from there on
/// it is the one there), then what it was away from here. A copy first, so that whatever goes wrong before that leaves it as it was.
/// The models stay where they are.
const MOVE: &str = r#"set -e
H="${KORAT_HOME:-$HOME/.korat}"
I="$H/instances/${NAME:?}"
[ -f "$I.toml" ] && [ -x "$H/backends/$NAME/korat-serve" ] || { echo "$H 里没有实例 $NAME 和它自己的服务端" >&2; exit 3; }
mkdir -p "${T:?}"
a=$(cd "$H" && pwd -P); b=$(cd "$T" && pwd -P)
[ "$a" != "$b" ] || { echo "moved=$b"; exit 0; }
if [ -e "$T/instances/$NAME.toml" ] || [ -e "$T/backends/$NAME" ]; then echo "$T 里已经有一个叫 $NAME 的实例" >&2; exit 4; fi
mkdir -p "$T/backends" "$T/instances" "$T/logs" "$T/plugins" "$T/models"
X="$T/backends/.incoming.$NAME.$$"
trap 'rm -rf "${X:?}"' EXIT
cp -pPR "$H/backends/$NAME" "$X"
"$X/korat-serve" version >/dev/null || { echo "服务端在 $T 里跑不起来" >&2; exit 3; }
[ ! -d "$H/plugins/$NAME" ] || cp -pPR "$H/plugins/$NAME" "$T/plugins/"
for e in module version; do [ ! -f "$I.$e" ] || cp -p "$I.$e" "$T/instances/$NAME.$e"; done
[ ! -f "$H/logs/$NAME.log" ] || cp -p "$H/logs/$NAME.log" "$T/logs/$NAME.log"
[ ! -f "$H/extra_model_paths.yaml" ] || [ -e "$T/extra_model_paths.yaml" ] || cp -p "$H/extra_model_paths.yaml" "$T/extra_model_paths.yaml"
mv "$X" "$T/backends/$NAME"
cp -p "$I.toml" "$T/instances/.$NAME.toml.next"
mv "$T/instances/.$NAME.toml.next" "$T/instances/$NAME.toml"
rm -f "$I.toml" "$I.module" "$I.version" "$H/logs/$NAME.log" "$H/logs/$NAME.pid"
rm -rf "${H:?}/backends/${NAME:?}" "${H:?}/plugins/${NAME:?}" || true
echo "moved=$b"
"#;

/// The model directories (paths on the machine, as `new --model-dir` reads them: ~ for the home, relative ones under
/// $KORAT_HOME) that are not there, one `missing=` line each; ones with a $VARIABLE are left to `new`.
const CHECK_DIRS: &str = r#"H="${KORAT_HOME:-$HOME/.korat}"
for d in "$@"; do
  case "$d" in
    *'$'*) continue ;;
    "~") p=$HOME ;;
    "~/"*) p="$HOME/${d#??}" ;;
    /*) p=$d ;;
    *) p="$H/$d" ;;
  esac
  [ -d "$p" ] || echo "missing=$d"
done
"#;

/// A folder on the machine, for the folder browser: `home=` (the machine's $HOME), `path=` (the folder listed: the one
/// asked for, else the nearest folder above it that is there), then `d=<name>` per sub-folder and `f=<bytes>/<name>`
/// per model file; `denied=1` when it cannot be read. "" is the home; a relative path is under $BASE. POSIX sh and
/// stat (GNU, uutils or BSD), no GNU find; sizes from stat, as uutils' `wc -c` reads the whole file.
const LIST_DIR: &str = r#"d=$1
case "$d" in
  ""|"~") d=$HOME ;;
  "~/"*) d="$HOME/${d#??}" ;;
  /*) ;;
  *) d="$BASE/$d" ;;
esac
while [ "$d" != / ] && [ ! -d "$d" ]; do d=$(dirname -- "$d"); done
echo "home=$HOME"
if ! cd -- "$d" 2>/dev/null; then echo "path=$d"; echo "denied=1"; exit 0; fi
echo "path=$(pwd)"
[ -r . ] || { echo "denied=1"; exit 0; }
for f in * .[!.]* ..?*; do
  if [ -d "$f" ]; then echo "d=$f"
  elif [ -f "$f" ]; then
    case "$f" in *.safetensors|*.gguf|*.pth|*.sft) echo "f=$(stat -L -c %s -- "$f" 2>/dev/null || stat -L -f %z -- "$f" 2>/dev/null)/$f" ;; esac
  fi
done | head -n 5000
"#;

/// A folder on the machine as `LIST_DIR` saw it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Listing {
    /// The machine's home folder (paths under it are given as `~/…`).
    pub home: String,
    /// The folder listed, absolute.
    pub path: String,
    /// Its sub-folders: the visible ones by name, then the hidden ones.
    pub dirs: Vec<String>,
    /// The model files in it: (name, bytes).
    pub files: Vec<(String, u64)>,
    /// It could not be read.
    pub denied: bool,
}

impl Listing {
    /// `path` as the dialog's path fields take it: `~/…` under the machine's home.
    pub fn shown(&self, path: &str) -> String {
        let home = self.home.trim_end_matches('/');
        if home.is_empty() {
            return path.to_owned();
        }
        match path.strip_prefix(home) {
            Some("") | Some("/") => "~".into(),
            Some(rest) if rest.starts_with('/') => format!("~{rest}"),
            _ => path.to_owned(),
        }
    }

    /// A sub-folder's path.
    pub fn child(&self, name: &str) -> String {
        format!("{}/{name}", self.path.trim_end_matches('/'))
    }

    /// The folder above, `/` at the top.
    pub fn parent(&self) -> String {
        match self.path.trim_end_matches('/').rsplit_once('/') {
            Some((up, _)) if !up.is_empty() => up.to_owned(),
            _ => "/".into(),
        }
    }
}

pub fn parse_listing(out: &str) -> Listing {
    let mut l = Listing::default();
    for line in out.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        match k {
            "home" => l.home = v.to_owned(),
            "path" => l.path = v.to_owned(),
            "denied" => l.denied = true,
            // (a glob that matched nothing is left as itself, and is no folder)
            "d" => l.dirs.push(v.to_owned()),
            "f" => {
                if let Some((n, name)) = v.split_once('/') {
                    l.files.push((name.to_owned(), n.parse().unwrap_or(0)));
                }
            }
            _ => {}
        }
    }
    l.dirs.sort_by_key(|d| (d.starts_with('.'), d.to_lowercase()));
    l.files.sort_by_key(|f| f.0.to_lowercase());
    l
}

/// Lists folder `path` on the machine (blocking); `relative_to_home`: a relative path is under the home, else under
/// $KORAT_HOME (as a model directory is read).
pub fn list_dir(s: &ConnSettings, path: &str, relative_to_home: bool) -> Result<Listing, String> {
    if native(s) {
        return Ok(local::list_dir(s, path, relative_to_home));
    }
    let base = if relative_to_home { "BASE=$HOME".to_owned() } else { format!("{}BASE=\"${{KORAT_HOME:-$HOME/.korat}}\"", home_prefix(s)) };
    let script = format!("{base}\nset -- {}\n{LIST_DIR}", sh_quote(path.trim()));
    let r = run_script(s, &script, None, Duration::from_secs(30), false, |_, _| {}).map_err(|e| e.words(&where_(s)))?;
    let l = parse_listing(&r.out);
    if l.path.is_empty() {
        let err = r.err.trim();
        return Err(if err.is_empty() { format!("{} 没有回答", where_(s)) } else { err.lines().last().unwrap_or(err).to_owned() });
    }
    Ok(l)
}

/// Which path field of the dialog the folder browser fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathFor {
    Home,
    ModelDir(usize),
}

/// The folder browser: the machine's folders, for a path field (the path is used there, so this computer's own folder
/// dialog will not do).
pub struct Browse {
    pub target: PathFor,
    pub listing: Option<Listing>,
    /// The path field as typed (Return lists it).
    pub typed: String,
    pub busy: bool,
    pub error: Option<String>,
    /// Bumped by every listing asked for: answers for older ones are dropped.
    pub generation: u64,
}

const UNINSTALL: &str = r#"H="${KORAT_HOME:-$HOME/.korat}"
case "$H" in ""|"/"|"$HOME"|"$HOME/") echo "不删 $H" >&2; exit 4 ;; esac
for b in "$H"/backends/*/korat-serve "$H/current/korat-serve"; do
  if [ -x "$b" ]; then "$b" stop --all >/dev/null 2>&1 || true; break; fi
done
if [ -d "$H" ]; then
  for f in "${H:?}"/* "${H:?}"/.[!.]* "${H:?}"/..?*; do
    case " $KEEP " in *" ${f##*/} "*) continue ;; esac
    if [ -e "$f" ] || [ -h "$f" ]; then rm -rf "$f" || exit 1; fi
  done
  rmdir "$H" 2>/dev/null || true
fi
echo "removed=$H"
"#;

/// What the Agent keeps in `~/.korat`, where the backend's home is too: its global level (`agent`), and the memory,
/// rules, skills and the rest of a project whose folder is the home folder. Uninstalling the backend leaves them.
pub const PROJECT_FILES: [&str; 13] = ["KORAT.md", "KORAT.local.md", "agent", "agents", "hooks.json", "launch.json", "lsp.json", "mcp.json", "memory", "rules", "skills", "tool-descriptions", "worktrees"];

fn uninstall_script(s: &ConnSettings) -> String {
    format!("{}KEEP='{}'\n{UNINSTALL}", home_prefix(s), PROJECT_FILES.join(" "))
}

fn home_prefix(s: &ConnSettings) -> String {
    if s.home.trim().is_empty() { String::new() } else { format!("export KORAT_HOME={}; ", sh_quote(s.home.trim())) }
}

#[allow(clippy::too_many_arguments)]
fn install_script(s: &ConnSettings, kind: Kind, from: &str, name: &str, version: &str, module: &str, url: &str, sha: &str) -> String {
    let k = if kind == Kind::Module { "module" } else { "backend" };
    format!("{}KIND={k} FROM={} NAME={} V={} M={} URL={} SHA={}\n{INSTALL}", home_prefix(s), sh_quote(from), sh_quote(name), sh_quote(version), sh_quote(module), sh_quote(url), sh_quote(sha))
}

/// COMMIT or DISCARD for instance `name` (`new`: one being made).
fn name_script(s: &ConnSettings, name: &str, new: bool, body: &str) -> String {
    format!("{}NAME={} NEW={}\n{body}", home_prefix(s), sh_quote(name), if new { 1 } else { 0 })
}

fn where_(s: &ConnSettings) -> String {
    if s.mode == Mode::Ssh { s.host.trim().to_owned() } else { "这台电脑".into() }
}

/// Throttled progress for the dialog: (done, total) bytes and what is moving.
fn progress_poster(task: &crate::app::Task, what: &'static str) -> impl FnMut(u64, u64) + use<> {
    let t = task.clone();
    let mut last = Instant::now() - Duration::from_secs(1);
    move |done, total| {
        if last.elapsed() > Duration::from_millis(120) || done == total {
            last = Instant::now();
            t.post(move |app| {
                app.setup.progress = Some((done, total));
                app.setup.moving = what;
                repaint();
            });
        }
    }
}

/// Puts a package of the release index (`at`: its URL, or a path when the index is a file) into the backend being made
/// for instance `name` (blocking): a trunk (`module` empty) or the module `module` of `version`. Answers the version
/// (or the module) installed.
#[allow(clippy::too_many_arguments)]
pub fn put_package(s: &ConnSettings, kind: Kind, name: &str, version: &str, module: &str, at: &str, file: &releases::File, data_dir: &Path, task: &crate::app::Task) -> Result<String, String> {
    let host = where_(s);
    let (down, up) = if kind == Kind::Module { ("下载Kernel 库", "上传Kernel 库") } else { ("下载服务端", "上传服务端") };
    let ran = |r: Ran, fallback: &str| -> Result<String, String> {
        if !r.ok {
            return Err(format!("安装失败（退出码 {}）：{}", r.code.unwrap_or(-1), r.err.trim()));
        }
        Ok(r.out.lines().find_map(|l| l.strip_prefix("installed=")).unwrap_or(fallback).trim().to_owned())
    };
    let send = |path: &Path, sha: &str| -> Result<String, String> {
        let script = install_script(s, kind, "stdin", name, version, module, "", sha);
        let r = run_script(s, &script, Some(path), Duration::from_secs(3600), false, progress_poster(task, up)).map_err(|e| e.words(&host))?;
        ran(r, version)
    };
    let is_url = at.starts_with("https://") || at.starts_with("http://");
    if is_url && !native(s) {
        // the machine downloads it (the release host is near everyone; this computer may be far from it)
        let total = file.bytes;
        let mut prog = progress_poster(task, down);
        let script = install_script(s, kind, "url", name, version, module, at, &file.sha256);
        let r = run_script_lines(
            s,
            &script,
            None,
            Duration::from_secs(3600),
            false,
            |_, _| {},
            |line| {
                if let Some(n) = line.strip_prefix("got=").and_then(|n| n.trim().parse::<u64>().ok()) {
                    prog(n, total);
                }
            },
        )
        .map_err(|e| e.words(&host))?;
        // 5: no curl / wget there, 6: it cannot reach the release host: this app downloads it and sends it
        if r.ok || !matches!(r.code, Some(5 | 6)) {
            return ran(r, version);
        }
    }
    let local = if is_url {
        let path = data_dir.join("packages").join(&file.name);
        let have = std::fs::metadata(&path).is_ok_and(|m| m.len() == file.bytes) && sha256_file(&path).as_deref() == Some(file.sha256.as_str());
        if !have {
            let sha = crate::net::download(at, &path, progress_poster(task, "下载到这台电脑")).map_err(|e| format!("下载 {} 失败：{e}", file.name))?;
            if sha != file.sha256 {
                let _ = std::fs::remove_file(&path);
                return Err(format!("{} 校验不对（下载坏了？）", file.name));
            }
        }
        path
    } else {
        PathBuf::from(at)
    };
    if native(s) {
        return local::install(s, kind, name, version, module, &local, &file.sha256);
    }
    send(&local, &file.sha256)
}

/// Moves instance `s.name`, which does not run, into the home `to` (blocking).
fn move_home(s: &ConnSettings, to: &str) -> Result<(), String> {
    if native(s) {
        return local::move_home(s, to);
    }
    let to = if to.trim().is_empty() { "~/.korat" } else { to.trim() };
    let script = format!("{}NAME={} T={}\n{MOVE}", home_prefix(s), sh_quote(&s.name), sh_quote(to));
    let r = run_script(s, &script, None, Duration::from_secs(1800), false, |_, _| {}).map_err(|e| e.words(&where_(s)))?;
    if r.ok { Ok(()) } else { Err(format!("换不了安装位置：{}", r.err.trim())) }
}

/// Has the instance file `file` name these model directories (none: the home's own), for its next start (blocking).
fn write_model_dirs(s: &ConnSettings, file: &str, dirs: &[String]) -> Result<(), String> {
    let failed = |e: &str| format!("写不了实例的设置文件：{}", e.trim());
    if native(s) {
        let text = std::fs::read_to_string(file).map_err(|e| failed(&e.to_string()))?;
        return std::fs::write(file, with_model_paths(&text, dirs)).map_err(|e| failed(&e.to_string()));
    }
    let run = |script: String| -> Result<String, String> {
        let r = run_script(s, &script, None, Duration::from_secs(30), false, |_, _| {}).map_err(|e| e.words(&where_(s)))?;
        if r.ok { Ok(r.out) } else { Err(failed(&r.err)) }
    };
    let text = run(format!("cat {}", sh_quote(file)))?;
    let next = sh_quote(&format!("{file}.next"));
    run(format!("printf '%s' {} > {next} && mv {next} {}", sh_quote(&with_model_paths(&text, dirs)), sh_quote(file))).map(|_| ())
}

/// An instance file's text with these model directories.
fn with_model_paths(text: &str, dirs: &[String]) -> String {
    let named = |line: &str| line.trim_start().strip_prefix("model_paths").is_some_and(|rest| rest.trim_start().starts_with('='));
    let (mut out, mut open, mut top) = (String::new(), 0i32, true);
    let line_now = format!("model_paths = {}\n", Value::from(dirs.to_vec()));
    let mut put = false;
    for line in text.split_inclusive('\n') {
        if open == 0 {
            // (from the first table on, nothing is the instance's own any more)
            top &= !line.trim_start().starts_with('[');
            if !(top && named(line)) {
                out.push_str(line);
                continue;
            }
            if !dirs.is_empty() {
                out.push_str(&line_now);
            }
            put = true;
        }
        // (its value may go over several lines: until its brackets close, those in strings aside)
        let (mut quote, mut skip) = (None, false);
        for c in line.chars() {
            match (quote, c) {
                _ if skip => skip = false,
                (Some('"'), '\\') => skip = true,
                (Some(q), _) if c == q => quote = None,
                (Some(_), _) => {}
                (None, '"' | '\'') => quote = Some(c),
                (None, '#') => break,
                (None, '[') => open += 1,
                (None, ']') => open -= 1,
                _ => {}
            }
        }
    }
    if put || dirs.is_empty() { out } else { format!("{line_now}{out}") }
}

/// Runs COMMIT or DISCARD for instance `name` (blocking).
fn run_named(s: &ConnSettings, name: &str, new: bool, body: &str) -> Result<Ran, String> {
    run_script(s, &name_script(s, name, new, body), None, Duration::from_secs(120), false, |_, _| {}).map_err(|e| e.words(&where_(s)))
}

/// Puts the backend made for instance `name` in place (COMMIT).
fn commit(s: &ConnSettings, name: &str, new: bool) -> Result<(), String> {
    if native(s) {
        return local::commit(s, name).map(|_| ()).map_err(|e| format!("放不好实例 {name} 的服务端：{e}"));
    }
    let r = run_named(s, name, new, COMMIT)?;
    if !r.ok {
        return Err(format!("放不好实例 {name} 的服务端：{}", r.err.trim()));
    }
    Ok(())
}

/// What making instance `name` left when it failed, away (DISCARD).
fn discard(s: &ConnSettings, name: &str, new: bool) {
    if native(s) {
        local::discard(s, name, new);
    } else {
        let _ = run_named(s, name, new, DISCARD);
    }
}

/// The model directories among `dirs` that are not on the machine (blocking).
fn missing_dirs(s: &ConnSettings, dirs: &[String]) -> Result<Vec<String>, String> {
    if dirs.is_empty() {
        return Ok(Vec::new());
    }
    if native(s) {
        return Ok(local::missing_dirs(s, dirs));
    }
    let args: Vec<String> = dirs.iter().map(|d| sh_quote(d)).collect();
    let script = format!("{}set -- {}\n{CHECK_DIRS}", home_prefix(s), args.join(" "));
    let r = run_script(s, &script, None, Duration::from_secs(30), false, |_, _| {}).map_err(|e| e.words(&where_(s)))?;
    Ok(r.out.lines().filter_map(|l| l.strip_prefix("missing=")).map(str::to_owned).collect())
}

pub fn sha256_file(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 18];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

// ---------------------------------------------------------------- the dialog's work

/// The instance dialog's view of the machine and the work it does there.
#[derive(Default)]
pub struct Setup {
    /// Bumped by every new look at a machine: answers for older ones are dropped.
    pub generation: u64,
    /// Work on the machine is under way.
    pub busy: bool,
    pub probe: Option<Result<Probe, Reach>>,
    /// The settings the probe was for.
    pub probed: Option<ConnSettings>,
    /// Bytes of a package moving: (done, total), and how ("下载", "上传").
    pub progress: Option<(u64, u64)>,
    pub moving: &'static str,
    pub error: Option<String>,
    pub note: Option<String>,
    /// The release index (asked for when the dialog opens).
    pub releases: Option<Result<releases::Index, String>>,
    pub releases_busy: bool,
    /// The instance whose version the dialog changes (None: a new one).
    pub instance: Option<String>,
    /// The version picked (None: the default, the newest stable one; for an instance, the one it runs).
    pub pick_new: Option<String>,
    /// The hosts of ~/.ssh/config.
    pub hosts: Vec<String>,
    /// A host typed in (not one of `hosts`).
    pub typed: String,
    pub password: String,
    /// The step of a new instance: 0 the machine, 1 the backend, 2 the overview with the name.
    pub step: u8,
    /// The new instance's name as the app shows it (the one on the machine is made from it, see `backend_name`).
    pub new_name: String,
    /// The name was typed: it no longer follows the machine and the backend.
    pub name_edited: bool,
    /// The machine's advanced options (the key, the ssh command) shown.
    pub advanced: bool,
    /// The kernel library picked (its id; None: the one for the machine's GPU, or the one the instance runs on).
    pub pick_module: Option<String>,
    /// The new instance's model directories as typed, paths on the machine (none filled in: the backend's
    /// <home>/models).
    pub model_dirs: Vec<String>,
    /// The folder browser, open over the dialog's page.
    pub browse: Option<Browse>,
    /// The page of an instance's details in view.
    pub page: u8,
}

impl Setup {
    /// The model directory rows: one at least.
    pub fn model_dir_rows(&self) -> Vec<String> {
        if self.model_dirs.is_empty() { vec![String::new()] } else { self.model_dirs.clone() }
    }

    pub fn set_model_dir(&mut self, i: usize, path: String) {
        self.model_dirs = self.model_dir_rows();
        if let Some(d) = self.model_dirs.get_mut(i) {
            *d = path;
        }
    }

    pub fn add_model_dir(&mut self) {
        self.model_dirs = self.model_dir_rows();
        self.model_dirs.push(String::new());
    }

    pub fn drop_model_dir(&mut self, i: usize) {
        self.model_dirs = self.model_dir_rows();
        if i < self.model_dirs.len() {
            self.model_dirs.remove(i);
        }
    }

    /// The model directories filled in, once each, for `new --model-dir` (none: the backend's own).
    pub fn model_dirs_arg(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for d in self.model_dirs.iter().map(|d| d.trim()).filter(|d| !d.is_empty()) {
            if !out.iter().any(|o| o == d) {
                out.push(d.to_owned());
            }
        }
        out
    }

    /// The backend versions for the machine looked at.
    pub fn offers(&self) -> Vec<Offer> {
        match (&self.releases, &self.probe) {
            (Some(Ok(idx)), Some(Ok(p))) => p.offers(idx),
            _ => Vec::new(),
        }
    }

    /// The version to install / make an instance with: the one picked, else the newest stable one.
    pub fn new_offer(&self) -> Option<Offer> {
        let offers = self.offers();
        match &self.pick_new {
            Some(v) => offers.iter().find(|o| o.version() == v).cloned(),
            None => releases::default_offer(&offers).cloned(),
        }
    }

    fn probed(&self) -> Option<&Probe> {
        self.probe.as_ref().and_then(|p| p.as_ref().ok())
    }

    /// What the instance being changed runs now: (its backend's version, the kernel library it runs on when it runs,
    /// the module it named), from its backend's `ls`.
    pub fn runs(&self) -> Option<(String, String, String)> {
        let name = self.instance.as_deref()?;
        let i = self.probed()?.instance(name)?;
        let text = |k: &str| i[k].as_str().unwrap_or("").to_owned();
        Some((i["version"].as_str().or(i["pinned"].as_str()).unwrap_or("").to_owned(), text("module"), text("module_choice")))
    }

    /// The model directories the instance being changed has, as its machine reads them: whether they are its home's own (it names
    /// none), and where they are.
    pub fn dirs_now(&self) -> Option<(bool, Vec<String>)> {
        let probe = self.probed()?;
        let dirs: Vec<String> = probe.instance(self.instance.as_deref()?)?["model_dirs"].as_array()?.iter().filter_map(|d| d["path"].as_str().map(str::to_owned)).collect();
        let own = dirs.len() == 1 && Path::new(&dirs[0]) == Path::new(&probe.home).join("models");
        Some((own, dirs))
    }

    /// The same as the panel has them at first: nothing for the home's own.
    fn dirs_shown(&self) -> Vec<String> {
        self.dirs_now().filter(|(own, _)| !own).map(|(_, d)| d).unwrap_or_default()
    }

    /// Whether the instance being changed runs, whoever started it.
    pub fn runs_now(&self) -> bool {
        self.instance.as_deref().and_then(|n| self.probed()?.instance(n)).is_some_and(|i| i["running"] == true)
    }

    /// Another version or kernel library was picked than the instance being changed runs: what it gets.
    pub fn other_backend(&self) -> Option<(Source, releases::ModFile)> {
        let (runs, running_module, named) = self.runs()?;
        let target = self.target().filter(|t| matches!(t, Source::Release(_)))?;
        let module = self.module_of(&target)?;
        let now = if named.is_empty() { running_module } else { named };
        (target.version() != runs || self.pick_module.is_some() && module.info.id != now).then_some((target, module))
    }

    /// The version that will run: the one picked, else (an instance) the one it runs (as the index offers it, when it
    /// does), else the default.
    pub fn target(&self) -> Option<Source> {
        if self.pick_new.is_none() {
            if let Some((v, ..)) = self.runs().filter(|r| !r.0.is_empty()) {
                return Some(match self.offers().into_iter().find(|o| o.version() == v) {
                    Some(o) => Source::Release(o),
                    None => Source::Installed(v),
                });
            }
        }
        self.picked()
    }

    /// The kernel libraries the version of `src` can run on, as the index has them (every architecture's). None: none to
    /// install (a version the index does not list).
    pub fn module_options(&self, src: &Source) -> Option<Vec<releases::ModFile>> {
        match src {
            Source::Release(o) => Some(o.modules.clone()),
            Source::Installed(_) => None,
        }
    }

    /// The kernel library the version of `src` gets: the one picked, else (an instance) the one it named or runs on,
    /// else the newest for the machine's GPU. None: not known, or none fits.
    pub fn module_of(&self, src: &Source) -> Option<releases::ModFile> {
        let opts = self.module_options(src)?;
        let had = self.runs().and_then(|r| [r.2, r.1].into_iter().find(|m| !m.is_empty()));
        let named = self.pick_module.clone().or(had);
        if let Some(m) = named.and_then(|id| opts.iter().find(|m| m.info.id == id)) {
            return Some(m.clone());
        }
        let p = self.probed()?;
        let infos: Vec<&releases::Module> = opts.iter().map(|m| &m.info).collect();
        let id = releases::default_module(&infos, &p.gfx(), !p.nvidia.is_empty()).map(|m| m.id.clone()).or_else(|| match src {
            Source::Release(o) => o.sniffed.clone(),
            Source::Installed(_) => None,
        })?;
        opts.into_iter().find(|m| m.info.id == id)
    }

    /// The machine's name for a new instance's: the ssh host (without the user), else its own hostname.
    pub fn host_label(&self, d: &ConnSettings) -> String {
        let host = d.host.trim();
        match d.mode {
            Mode::Ssh if !host.is_empty() => host.rsplit_once('@').map_or(host, |(_, h)| h).to_owned(),
            _ => self.probed().map(|p| p.hostname.trim_end_matches(".local").to_owned()).filter(|h| !h.is_empty()).unwrap_or_else(|| "本机".into()),
        }
    }

    /// The device backend the version picked runs on there, in a word: its module's device ("RDNA 4"), else by vendor.
    pub fn gpu_backend(&self) -> String {
        if let Some(m) = self.picked().and_then(|s| self.module_of(&s)) {
            let d = m.info.device_name();
            if !d.is_empty() {
                return d;
            }
        }
        let Some(p) = self.probed() else { return String::new() };
        let known = |own: bool| p.gfx().iter().filter(|g| integrated(g) == own).find_map(|g| releases::device_of_gfx(g));
        match known(false).or_else(|| known(true)) {
            Some(d) => d.into(),
            None if !p.nvidia.is_empty() => "NVIDIA".into(),
            None => String::new(),
        }
    }

    /// A new instance's name until one is typed: "ubuntu · RDNA 4".
    pub fn default_name(&self, d: &ConnSettings) -> String {
        let gpu = self.gpu_backend();
        let host = self.host_label(d);
        if gpu.is_empty() { host } else { format!("{host} · {gpu}") }
    }

    /// Bytes to download for the version picked: its trunk and its kernel library (a new instance gets both, always).
    pub fn download_bytes(&self) -> u64 {
        let Some(Source::Release(o)) = self.picked() else { return 0 };
        o.file.bytes + self.module_of(&Source::Release(o.clone())).map(|m| m.file.bytes).unwrap_or(0)
    }

    /// The version picked, from the index (None: the index is not there, or has nothing for the machine).
    pub fn picked(&self) -> Option<Source> {
        self.new_offer().map(Source::Release)
    }
}

/// Asks for the release index (in the background).
pub fn load_releases(app: &mut App) {
    if app.setup.releases_busy || app.demo {
        return;
    }
    app.setup.releases_busy = true;
    let generation = app.setup.generation;
    app.spawn(move |task| {
        let r = releases::fetch();
        task.post(move |app| {
            app.setup.releases_busy = false;
            if let Ok(idx) = &r {
                app.releases = Some(Ok(idx.clone()));
            }
            if app.setup.generation >= generation {
                app.setup.releases = Some(r);
            }
            repaint();
        });
    });
}

/// The settings of the machine the dialog is about: for an instance there is, its own, whatever is being typed.
fn draft(app: &App) -> Option<ConnSettings> {
    match app.editing.and_then(|id| app.instance(id)) {
        Some(i) => Some(i.conn.clone()),
        None => app.draft.clone(),
    }
}

/// Looks at the machine of the settings being edited (what the last piece of work there said goes).
pub fn look(app: &mut App, trust_new: bool) {
    app.setup.error = None;
    app.setup.note = None;
    refresh(app, trust_new);
}

/// Looks at the machine again, keeping what the work just done there said.
fn refresh(app: &mut App, trust_new: bool) {
    let Some(s) = draft(app) else { return };
    if s.mode == Mode::Ssh && s.host.trim().is_empty() {
        app.setup.probe = None;
        return;
    }
    if app.demo {
        return;
    }
    app.setup.generation += 1;
    let generation = app.setup.generation;
    app.setup.busy = true;
    if s.engine() && !matches!(app.setup.releases, Some(Ok(_))) {
        load_releases(app);
    }
    repaint();
    app.spawn(move |task| {
        let r = probe(&s, trust_new);
        task.post(move |app| {
            if app.setup.generation != generation {
                return;
            }
            app.setup.busy = false;
            app.setup.probed = Some(s);
            app.setup.probe = Some(r);
            if app.setup.model_dirs.is_empty() {
                app.setup.model_dirs = app.setup.dirs_shown();
            }
            repaint();
        });
    });
}

/// The name on the machine of an instance shown as `shown` (the backend's names are letters, digits, - and _): its
/// letters and digits, lower case, the rest as -; one the machine does not have yet (`taken`).
pub fn backend_name(shown: &str, taken: &[String]) -> String {
    let mut base = String::new();
    for c in shown.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            base.push(c.to_ascii_lowercase());
        } else if !base.is_empty() && !base.ends_with('-') {
            base.push('-');
        }
    }
    let mut base = base.trim_end_matches('-').chars().take(48).collect::<String>().trim_end_matches('-').to_owned();
    if base.is_empty() {
        base = "korat".into();
    }
    if !taken.contains(&base) {
        return base;
    }
    (2..).map(|k| format!("{base}-{k}")).find(|n| !taken.contains(n)).unwrap_or_default()
}

/// Work on the machine in the background; then a fresh look at it.
fn work(app: &mut App, job: impl FnOnce(&ConnSettings, &crate::app::Task) -> Result<String, String> + Send + 'static) {
    work_then(app, job, |_, _| {});
}

/// The same, with `after` told how it went before the fresh look.
fn work_then(app: &mut App, job: impl FnOnce(&ConnSettings, &crate::app::Task) -> Result<String, String> + Send + 'static, after: impl FnOnce(&mut App, bool) + Send + 'static) {
    let Some(s) = draft(app) else { return };
    if app.demo || app.setup.busy {
        return;
    }
    app.setup.busy = true;
    app.setup.error = None;
    app.setup.note = None;
    app.setup.progress = None;
    repaint();
    app.spawn(move |task| {
        let r = job(&s, &task);
        task.post(move |app| {
            app.setup.busy = false;
            app.setup.progress = None;
            let ok = r.is_ok();
            match r {
                Ok(note) => {
                    if !note.is_empty() {
                        crate::ui::el::toast_note(note.as_str());
                    }
                    app.setup.note = Some(note);
                }
                Err(e) => {
                    // (its dialog says it, unless it was closed meanwhile)
                    if app.dialog != Some(crate::app::Dialog::Instance) {
                        crate::ui::el::toast_error(e.as_str());
                    }
                    app.setup.error = Some(e);
                }
            }
            after(app, ok);
            if app.draft.is_some() {
                refresh(app, false);
            }
        });
    });
}

/// Puts a fresh backend for instance `s.name` beside the one it has, if it has one: the trunk of `src` and its kernel library
/// `module` (blocking). Nothing changes until `commit`. Answers its version.
fn fetch_backend(s: &ConnSettings, src: &Source, module: Option<&releases::ModFile>, data_dir: &Path, task: &crate::app::Task) -> Result<String, String> {
    let Source::Release(o) = src else {
        return Err(format!("版本列表里没有服务端 {}：装不了", src.version()));
    };
    let v = put_package(s, Kind::Backend, &s.name, o.version(), "", &o.at, &o.file, data_dir, task)?;
    // its kernel library: the backend is no use on this machine without it
    if let Some(m) = module {
        put_package(s, Kind::Module, &s.name, &v, &m.info.id, &m.at, &m.file, data_dir, task)?;
    }
    Ok(v)
}

/// The blocking part of making an instance named `s.name` there, reading these model directories (paths on the machine; none:
/// its home's own): a fresh backend of its own put in place, then `new` by that program; what nothing uses any more
/// away. Whatever failed leaves nothing behind. Answers what to tell.
fn make(s: &ConnSettings, src: &Source, module: Option<&releases::ModFile>, dirs: &[String], data_dir: &Path, task: &crate::app::Task) -> Result<String, String> {
    let name = &s.name;
    // (before anything is downloaded)
    if let Some(d) = missing_dirs(s, dirs)?.first() {
        return Err(format!("那台机器上没有模型目录 {d}"));
    }
    let r = (|| {
        let v = fetch_backend(s, src, module, data_dir, task)?;
        commit(s, name, true)?;
        let mut words = vec!["new", name.as_str()];
        if let Some(m) = module {
            words.extend(["--module", m.info.id.as_str()]);
        }
        for d in dirs {
            words.extend(["--model-dir", d.as_str()]);
        }
        let r = backend_json(s, &words, Duration::from_secs(120)).map_err(|e| new_error(&e))?;
        let module_words = module.map(|m| format!("，{}", m.info.words())).unwrap_or_default();
        Ok(format!("建好了：{}（服务端 {}{module_words}）", r["name"].as_str().unwrap_or(name), r["version"].as_str().unwrap_or(&v)))
    })();
    match r {
        Ok(_) => {
            let _ = backend_json(s, &["gc"], Duration::from_secs(60));
        }
        Err(_) => discard(s, name, true),
    }
    r
}

/// What the details of an instance change on its machine.
#[derive(Clone, Default)]
struct Change {
    /// Another install directory ("": the usual one).
    home: Option<String>,
    /// Its model directories from now on (none: its home's own).
    dirs: Option<Vec<String>>,
    backend: Option<(Source, releases::ModFile)>,
}

impl Change {
    fn is_none(&self) -> bool {
        self.home.is_none() && self.dirs.is_none() && self.backend.is_none()
    }
}

/// What came of it on the machine, as far as it went.
#[derive(Clone, Default)]
struct Changed {
    home: Option<String>,
    dirs: Option<Vec<String>>,
}

/// The blocking part of a change. What can take long or fail for a reason that can be known beforehand comes first, while the
/// instance may still run; `pause` then has it stop here, and what is left are steps that each are done or not (`done`
/// says which).
fn change(s: &ConnSettings, c: &Change, now: Option<(bool, Vec<String>)>, file: &str, data_dir: &Path, task: &crate::app::Task, pause: impl FnOnce(), done: &Mutex<Changed>) -> Result<(), String> {
    let mut dirs = c.dirs.clone();
    let there = ConnSettings { home: c.home.clone().unwrap_or_else(|| s.home.clone()), ..s.clone() };
    if let Some(d) = missing_dirs(&there, dirs.as_deref().unwrap_or_default())?.first() {
        return Err(format!("那台机器上没有模型目录 {d}"));
    }
    // (going to another home, it goes on reading the models it has: those stay where they are)
    if let (Some(_), None, Some((own, paths))) = (&c.home, &dirs, now) {
        let empty = |p: &String| list_dir(s, p, false).is_ok_and(|l| l.dirs.iter().all(|d| d.starts_with('.')) && l.files.is_empty());
        dirs = (!own || !paths.iter().all(empty)).then_some(paths);
    }
    if let Some((src, module)) = &c.backend
        && let Err(e) = fetch_backend(s, src, Some(module), data_dir, task)
    {
        discard(s, &s.name, false);
        return Err(e);
    }
    pause();
    crate::conn::wait_stop(s);
    backend_json(s, &["stop", &s.name], Duration::from_secs(60))?;
    if let Some((_, module)) = &c.backend {
        commit(s, &s.name, false)?;
        backend_json(s, &["use", &s.name, "--module", &module.info.id], Duration::from_secs(60))?;
        let _ = backend_json(s, &["gc"], Duration::from_secs(60));
    }
    if let Some(d) = &dirs {
        write_model_dirs(s, file, d)?;
        done.lock().unwrap_or_else(|p| p.into_inner()).dirs = Some(d.clone());
    }
    if let Some(home) = &c.home {
        move_home(s, home)?;
        done.lock().unwrap_or_else(|p| p.into_inner()).home = Some(home.clone());
    }
    Ok(())
}

/// Whether the details as they stand change something that a running instance takes only from its next start on.
pub fn restarts(app: &App) -> bool {
    let (Some(d), Some(i)) = (&app.draft, app.editing.and_then(|id| app.instance(id))) else { return false };
    let running = app.open == Some(i.id) || app.setup.runs_now();
    running && (d.args.trim() != i.conn.args.trim() && app.open == Some(i.id) || !changes(app).is_none())
}

/// Whether the details as they stand are not those the instance has.
pub fn unsaved(app: &App) -> bool {
    let (Some(d), Some(i)) = (&app.draft, app.editing.and_then(|id| app.instance(id))) else { return false };
    let name = app.draft_name.trim();
    (!name.is_empty() && name != i.name) || d.args.trim() != i.conn.args.trim() || !changes(app).is_none()
}

fn changes(app: &App) -> Change {
    let (Some(d), Some(i)) = (&app.draft, app.editing.and_then(|id| app.instance(id))) else { return Change::default() };
    // (the usual one is as good unsaid)
    let place = |h: &str| Some(h.trim().trim_end_matches('/')).filter(|h| *h != "~/.korat").unwrap_or_default().to_owned();
    let dirs = app.setup.model_dirs_arg();
    Change { home: (place(&d.home) != place(&i.conn.home)).then(|| place(&d.home)), dirs: (app.setup.dirs_now().is_some() && dirs != app.setup.dirs_shown()).then_some(dirs), backend: d.engine().then(|| app.setup.other_backend()).flatten() }
}

/// Keeps the details of the instance being edited: its name, the options it starts with, where it is installed, its model directories, its
/// backend's version. What is only this app's is there at once; the rest is done on its machine, the instance stopped for
/// it and started again if it ran.
pub fn save(app: &mut App) {
    let (Some(d), Some(id)) = (app.draft.clone(), app.editing) else { return };
    if app.setup.busy {
        return;
    }
    let change_ = changes(app);
    let name = app.draft_name.trim().to_owned();
    let Some(i) = app.instance_mut(id) else { return };
    if !name.is_empty() {
        i.name = name;
    }
    let args = d.args.trim().to_owned();
    let other_args = i.conn.args.trim() != args;
    i.conn.args = args;
    let s = i.conn.clone();
    app.save();
    let open = app.open == Some(id);
    if !s.has_backend() || change_.is_none() {
        crate::ui::connect::close(app);
        if open && other_args {
            crate::instances::pause(app);
            crate::conn::connect(app);
        }
        return;
    }
    // (one that runs though nobody here opened it: it was started by somebody else, and is again after this)
    let theirs = !open && app.setup.runs_now() && !crate::services::has(id);
    let now = app.setup.dirs_now();
    let file = app.setup.probed().and_then(|p| p.instance(&s.name)).and_then(|i| i["config"].as_str().map(str::to_owned)).unwrap_or_default();
    let dir = app.data_dir.clone();
    let done = std::sync::Arc::new(Mutex::new(Changed::default()));
    let came = done.clone();
    work_then(
        app,
        move |_, task| {
            let pause = || {
                let (told, heard) = std::sync::mpsc::channel();
                task.post(move |app| {
                    if app.open == Some(id) {
                        crate::instances::pause(app);
                    }
                    let _ = told.send(());
                });
                let _ = heard.recv_timeout(Duration::from_secs(20));
                crate::services::let_go(id);
            };
            let r = change(&s, &change_, now, &file, &dir, task, pause, &done);
            let done = done.lock().unwrap_or_else(|p| p.into_inner());
            if theirs {
                let at = ConnSettings { home: done.home.clone().unwrap_or_else(|| s.home.clone()), ..s.clone() };
                let _ = backend_json(&at, &["start", &at.name], Duration::from_secs(180));
            }
            r.map(|()| String::new())
        },
        move |app, ok| {
            let came = came.lock().unwrap_or_else(|p| p.into_inner()).clone();
            if let Some(i) = app.instance_mut(id) {
                i.conn.home = came.home.unwrap_or(std::mem::take(&mut i.conn.home));
                i.model_dirs = came.dirs.unwrap_or(std::mem::take(&mut i.model_dirs));
            }
            app.save();
            if app.editing == Some(id) && ok {
                crate::ui::connect::close(app);
            }
            if app.open == Some(id) && app.conn.link == crate::conn::Link::Idle {
                crate::conn::connect(app);
            }
        },
    );
}

/// What `new` said, in the app's words where it is about the model directories.
fn new_error(e: &str) -> String {
    if let Some(dir) = e.strip_prefix("model directory ").and_then(|r| r.strip_suffix(" is not on this machine")) {
        format!("那台机器上没有模型目录 {dir}")
    } else if e.starts_with("unknown argument --model-dir") {
        "这个服务端版本还不能指定模型目录".to_owned()
    } else {
        e.to_owned()
    }
}

/// Stops every backend there and deletes $KORAT_HOME (models elsewhere stay, and a project's files in it).
pub fn uninstall(app: &mut App) {
    work(app, |s, _| {
        if native(s) {
            return local::uninstall(s).map(|h| format!("已卸载（删除了 {h}）"));
        }
        let host = where_(s);
        let r = run_script(s, &uninstall_script(s), None, Duration::from_secs(120), false, |_, _| {}).map_err(|e| e.words(&host))?;
        if !r.ok {
            return Err(format!("卸载失败：{}", r.err.trim()));
        }
        Ok(format!("已卸载（删除了 {}）", r.out.lines().find_map(|l| l.strip_prefix("removed=")).unwrap_or("").trim()))
    });
}

/// Whether a name can be an instance's (the backend's rule: letters, digits, - and _).
#[cfg(test)]
fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 64 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Makes the instance there (a backend of its own installed for it, then `korat-serve new` under a name made from the
/// one typed, one the machine does not have yet) on the version picked, then adds it here and opens it.
pub fn create(app: &mut App) {
    let Some(mut conn) = app.draft.clone() else { return };
    let mut shown = app.setup.new_name.trim().to_owned();
    // The client assigns the plugin directory without provisioning a machine.
    if !conn.engine() {
        let id = crate::instances::add(app, shown, ConnSettings::no_engine());
        crate::ui::connect::close(app);
        crate::instances::open(app, id);
        return;
    }
    if shown.is_empty() {
        shown = app.setup.default_name(&conn);
    }
    let Some(src) = app.setup.picked() else {
        refuse(app, "没有适合这台机器的服务端版本");
        repaint();
        return;
    };
    let taken: Vec<String> = app.setup.probed().map(|p| p.names.clone()).unwrap_or_default();
    let name = backend_name(&shown, &taken);
    conn.name = name.clone();
    let module = app.setup.module_of(&src);
    let dirs = app.setup.model_dirs_arg();
    let dir = app.data_dir.clone();
    let made = conn.clone();
    work_then(
        app,
        move |_, task| make(&made, &src, module.as_ref(), &dirs, &dir, task),
        move |app, ok| {
            if !ok {
                return;
            }
            let id = crate::instances::add(app, shown, conn);
            crate::ui::connect::close(app);
            crate::instances::open(app, id);
        },
    );
}

/// Why something was not begun, said each time it is asked for.
fn refuse(app: &mut App, words: &str) {
    crate::ui::el::toast_error(words);
    app.setup.error = Some(words.into());
}

/// Lets the login use this computer's ssh key from now on: makes one when there is none, and adds it to the
/// machine's authorized_keys with the password typed once (handed to ssh through this program as its askpass).
pub fn add_key(app: &mut App) {
    let password = std::mem::take(&mut app.setup.password);
    let dir = app.data_dir.clone();
    work(app, move |s, _| let_in(s, &password, &dir).map(|()| "免密登录设好了".into()));
}

/// What lets a public key in from then on; says ok.
fn let_in_script(public: &str) -> String {
    format!("umask 077; mkdir -p \"$HOME/.ssh\"; touch \"$HOME/.ssh/authorized_keys\"; grep -qxF {k} \"$HOME/.ssh/authorized_keys\" || echo {k} >> \"$HOME/.ssh/authorized_keys\"; echo ok", k = sh_quote(public))
}

/// The same, for one login.
#[cfg(feature = "phone")]
pub fn let_in(s: &ConnSettings, password: &str, _dir: &Path) -> Result<(), String> {
    crate::far::let_in(s, password, &let_in_script(&crate::far::public_line(&s.key)?))
}

/// The same, for one login; the password is in a file of `dir` while ssh asks for it.
#[cfg(not(feature = "phone"))]
pub fn let_in(s: &ConnSettings, password: &str, dir: &Path) -> Result<(), String> {
    let pubkey = if s.key.trim().is_empty() {
        let key = local_key().map_err(|e| format!("生成 ssh 密钥失败：{e}"))?;
        std::fs::read_to_string(&key).map_err(|e| e.to_string())?.trim().to_owned()
    } else {
        public_key(s.key.trim())?
    };
    let file = dir.join(format!(".askpass-{}", fastrand::u64(..)));
    write_secret(&file, password).map_err(|e| e.to_string())?;
    let script = let_in_script(&pubkey);
    let mut c = command("ssh");
    c.args(["-o", "BatchMode=no", "-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=keyboard-interactive,password", "-o", "NumberOfPasswordPrompts=1", "-o", "ConnectTimeout=8", "-o", "ControlMaster=no", "-o", "ControlPath=none"]);
    c.args(ssh_args(s));
    c.arg(s.host.trim()).arg(format!("sh -c {}", sh_quote(&script)));
    if let Ok(exe) = std::env::current_exe() {
        c.env("SSH_ASKPASS", exe);
    }
    c.env("SSH_ASKPASS_REQUIRE", "force").env("DISPLAY", std::env::var("DISPLAY").unwrap_or_else(|_| ":0".into())).env(ASKPASS_ENV, &file);
    c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let r = c.output();
    let _ = std::fs::remove_file(&file);
    let o = r.map_err(|e| format!("启动 ssh 失败：{e}"))?;
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    if o.status.success() && String::from_utf8_lossy(&o.stdout).contains("ok") {
        Ok(())
    } else if err.contains("Permission denied") {
        Err("密码不对（或者那台机器不允许密码登录）".into())
    } else {
        Err(Reach::from_ssh(&err).words(s.host.trim()))
    }
}

/// The environment variable that makes this program answer ssh's password question (with the file's contents)
/// instead of opening a window.
pub const ASKPASS_ENV: &str = "KORAT_ASKPASS";

/// As ssh's askpass: the password from the file, never a yes to a question.
pub fn askpass(file: &std::ffi::OsStr) {
    let prompt = std::env::args().nth(1).unwrap_or_default();
    if prompt.contains("yes/no") || prompt.contains("(yes") {
        println!("no");
        return;
    }
    if let Ok(p) = std::fs::read_to_string(file) {
        println!("{p}");
    }
}

fn write_secret(path: &Path, text: &str) -> std::io::Result<()> {
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(path)?;
    f.write_all(text.as_bytes())
}

/// The public half of the key at `key` (`~/` allowed): its .pub, else what ssh-keygen reads out of it (a key
/// without a passphrase).
fn public_key(key: &str) -> Result<String, String> {
    let path = expand_home(key);
    let mut pubfile = path.clone().into_os_string();
    pubfile.push(".pub");
    if let Ok(t) = std::fs::read_to_string(&pubfile) {
        return Ok(t.trim().to_owned());
    }
    let o = command("ssh-keygen").args(["-y", "-P", ""]).arg("-f").arg(&path).stdin(Stdio::null()).output().map_err(|e| e.to_string())?;
    if o.status.success() { Ok(String::from_utf8_lossy(&o.stdout).trim().to_owned()) } else { Err(format!("读不出密钥 {key} 的公钥（没有 {key}.pub）")) }
}

/// A path with `~/` as this user's home.
pub fn expand_home(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => home_dir().join(rest),
        None if p == "~" => home_dir(),
        None => PathBuf::from(p),
    }
}

/// A path under this user's home as `~/…`.
pub fn tilde(p: &Path) -> String {
    match p.strip_prefix(home_dir()) {
        Ok(rest) if !home_dir().as_os_str().is_empty() => format!("~/{}", rest.display()),
        _ => p.display().to_string(),
    }
}

/// This computer's public ssh key (one is made when there is none).
fn local_key() -> Result<PathBuf, String> {
    let ssh = home_dir().join(".ssh");
    for k in ["id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"] {
        if ssh.join(k).is_file() {
            return Ok(ssh.join(k));
        }
    }
    let _ = std::fs::create_dir_all(&ssh);
    let o = command("ssh-keygen").args(["-t", "ed25519", "-N", "", "-q", "-C", "korat"]).arg("-f").arg(ssh.join("id_ed25519")).output().map_err(|e| e.to_string())?;
    if !o.status.success() {
        return Err(String::from_utf8_lossy(&o.stderr).trim().to_owned());
    }
    Ok(ssh.join("id_ed25519.pub"))
}

/// This user's home folder ($HOME; Windows: %USERPROFILE%).
pub fn home_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    if cfg!(windows) { var("USERPROFILE").or_else(|| var("HOME")) } else { var("HOME") }.map(PathBuf::from).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    #[test]
    fn listing_parses_and_sorts() {
        let l = parse_listing("home=/home/u\npath=/home/u/models\nd=vae\nd=.cache\nd=Loras\nd=a b\nf=12/z.gguf\nf=1073741824/A.safetensors\nf=bad\njunk\n");
        assert_eq!(l.dirs, vec!["a b", "Loras", "vae", ".cache"]);
        assert_eq!(l.files, vec![("A.safetensors".to_owned(), 1073741824), ("z.gguf".to_owned(), 12)]);
        assert!(!l.denied);
        assert_eq!(l.shown(&l.path), "~/models");
        assert_eq!(l.shown("/home/u"), "~");
        assert_eq!(l.shown("/home/user2/x"), "/home/user2/x");
        assert_eq!(l.child("vae"), "/home/u/models/vae");
        assert_eq!(l.parent(), "/home/u");
        let top = Listing { path: "/data".into(), ..Listing::default() };
        assert_eq!(top.parent(), "/");
        assert_eq!(Listing { path: "/".into(), ..Listing::default() }.child("etc"), "/etc");
    }

    /// Uninstalling on this computer's shell: all of the home goes, but for what a project keeps there.
    #[test]
    #[cfg(unix)]
    fn uninstall_leaves_a_projects_files() {
        let root = std::env::temp_dir().join(format!("korat-uninstall {}", std::process::id()));
        let run = |home: &std::path::Path| {
            let s = ConnSettings { home: home.display().to_string(), ..ConnSettings::default() };
            let r = std::process::Command::new("sh").arg("-c").arg(uninstall_script(&s)).output().unwrap();
            (r.status.success(), String::from_utf8_lossy(&r.stdout).trim().to_owned())
        };
        let make = |files: &[&str]| {
            let _ = std::fs::remove_dir_all(&root);
            for f in files {
                std::fs::create_dir_all(root.join(f).parent().unwrap()).unwrap();
                std::fs::write(root.join(f), "x").unwrap();
            }
        };
        let own = ["backends/a b/file", "instances/a.toml", "models/m.safetensors", ".hidden/x", "current"];
        make(&own);
        assert_eq!(run(&root), (true, format!("removed={}", root.display())));
        assert!(!root.exists());
        assert!(run(&root).0, "nothing there is nothing to do");
        make(&[&own[..], &["memory/a.md", "KORAT.md", "memory-old/x"]].concat());
        assert!(run(&root).0);
        let mut left: Vec<String> = std::fs::read_dir(&root).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["KORAT.md", "memory"]);
        assert!(root.join("memory/a.md").is_file());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The listing script on this computer (any POSIX shell): folders, hidden ones, model files with sizes, names with
    /// spaces and quotes, a missing folder falling back to the nearest one above, a relative path under $BASE.
    #[test]
    fn list_dir_script_runs_here() {
        let root = std::env::temp_dir().join(format!("korat-list-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for d in ["models/Krea 2", "models/.cache", "models/it's"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        std::fs::write(root.join("models/a.safetensors"), vec![0u8; 1000]).unwrap();
        std::fs::write(root.join("models/notes.txt"), b"x").unwrap();
        let s = ConnSettings { mode: Mode::Local, home: root.display().to_string(), ..ConnSettings::default() };
        let l = list_dir(&s, &root.join("models").display().to_string(), false).unwrap();
        let canon = std::fs::canonicalize(root.join("models")).unwrap();
        assert!(l.path == root.join("models").display().to_string() || std::path::Path::new(&l.path) == canon, "{}", l.path);
        assert_eq!(l.dirs, vec!["it's", "Krea 2", ".cache"]);
        assert_eq!(l.files, vec![("a.safetensors".to_owned(), 1000)]);
        let up = list_dir(&s, &root.join("models/missing/deeper").display().to_string(), false).unwrap();
        assert_eq!(up.path, l.path);
        let rel = list_dir(&s, "models", false).unwrap();
        assert_eq!(rel.dirs, l.dirs);
        let _ = std::fs::remove_dir_all(&root);
    }

    use super::*;

    #[test]
    fn gfx_names() {
        assert_eq!(gfx_name(120001), "gfx1201");
        assert_eq!(gfx_name(100306), "gfx1036");
        assert_eq!(gfx_name(90010), "gfx90a");
    }

    #[test]
    fn versions_in_order() {
        assert!(releases::version_key("0.10.0") > releases::version_key("0.9.3"));
    }

    #[test]
    fn hosts_of_ssh_config() {
        let t = "Host ubuntu win\n  HostName 10.0.0.2\nHost *\n  ServerAliveInterval 30\nhost gpu-? box # comment\nMatch all\n";
        assert_eq!(korat_parts::ssh::parse_hosts(t), ["ubuntu", "win", "box"]);
    }

    #[test]
    fn probe_output() {
        let out = "hostname=box\nos=Linux\narch=x86_64\ngpu=120001 17095983104\ngpu=100306 0\nkfd=ok\nhome=/home/u/.korat\nname=moss\nname=old\nname=moss\nbin=/home/u/.korat/backends/moss/korat-serve\n---ls---\n{\"version\": \"1.2.0\", \"api\": 6, \"instances\": [{\"name\": \"moss\", \"running\": true, \"port\": 8300, \"version\": \"1.1.0\", \"module\": \"rdna4\", \"module_choice\": \"rdna4\"}, {\"name\": \"old\", \"version\": \"1.0.0\", \"pinned\": \"1.0.0\"}]}\n---ls-exit=0\n";
        let p = parse_probe(out);
        assert_eq!(p.gpus, [("gfx1201".to_owned(), 17095983104), ("gfx1036".to_owned(), 0)]);
        assert_eq!(p.hostname, "box");
        assert_eq!(p.names, ["moss", "old"], "each name once: an instance file and its backend");
        assert!(p.installed());
        assert_eq!(p.instances().len(), 2);
        assert_eq!(p.instance("moss").and_then(|i| i["module"].as_str().map(str::to_owned)).as_deref(), Some("rdna4"));
        // (what the instance being changed runs: its backend's version and module)
        let s = Setup { instance: Some("moss".into()), probe: Some(Ok(p.clone())), ..Setup::default() };
        assert_eq!(s.runs(), Some(("1.1.0".into(), "rdna4".into(), "rdna4".into())));
        assert_eq!(s.target(), Some(Source::Installed("1.1.0".into())), "not in an index: nothing to install");
        let old_api = parse_probe("os=Linux\nbin=/x\n---ls---\n{\"version\": \"1.0.0\", \"api\": 3}\n---ls-exit=0\n");
        assert!(!old_api.installed() && old_api.ls_error.as_deref().is_some_and(|e| e.contains("太旧")));
        assert!(p.problems().is_empty());
        let old = parse_probe("os=Linux\nkfd=denied\nbin=/x\n---ls---\nusage: korat-serve <deployment.toml>\n---ls-exit=2\n");
        assert_eq!(old.ls_error.as_deref(), Some(OLD_BACKEND));
        assert!(old.problems().iter().any(|p| p.contains("render")));
        let missing = parse_probe("os=Darwin\narch=arm64\nkfd=none\nhome=/u/.korat\nbin-missing=x\n");
        assert!(!missing.installed() && missing.problems()[0].contains("macOS"));
        let nv = parse_probe("os=Linux\narch=x86_64\nkfd=none\nnvgpu=24576 NVIDIA GeForce RTX 4090\n");
        assert_eq!(nv.nvidia, [("NVIDIA GeForce RTX 4090".to_owned(), 24576u64 << 20)]);
        assert!(nv.problems()[0].contains("Blackwell") && nv.summary().contains("GeForce RTX 4090 24 GB") && nv.gfx().is_empty());
        // Blackwell by its compute capability (beside the CPU's own GPU), or by its PCI id where there is no nvidia-smi
        let bw = parse_probe("os=Linux\narch=x86_64\nkfd=ok\ngpu=100306 0\nnvgpu=32607 NVIDIA GeForce RTX 5090\nnvcap= 12.0\n");
        assert!(bw.problems().is_empty() && bw.gfx() == ["gfx1036", "sm_120"] && bw.hosts(), "{:?}", bw.problems());
        assert_eq!(parse_probe("os=Linux\nnvgpu=0 NVIDIA RTX PRO 6000\nnvid=0x2bb1\n").gfx(), ["sm_120"]);
        assert!(parse_probe("os=Linux\nnvgpu=0 NVIDIA GeForce RTX 4090\nnvid=0x2684\n").gfx().is_empty());
        assert!(parse_probe("os=Linux\nnvgpu=11264 NVIDIA GeForce GTX 1080 Ti\nnvcap=\n").gfx().is_empty());
        assert_eq!((sm_of_pci(0x2f04), sm_of_pci(0x2d04), sm_of_pci(0x2e12), sm_of_pci(0x2941)), (Some("sm_120"), Some("sm_120"), None, None));
        // Windows runs the backend itself, but not one that is reached over ssh
        let win = parse_probe("os=Windows\narch=x86_64\ngpu=120001 17095983104\nkfd=ok\n");
        assert!(win.hosts() && win.problems().is_empty());
        let win = Probe { far: true, ..win };
        assert!(!win.hosts() && win.problems()[0].contains("Windows"));
        assert!(p.hosts() && !missing.hosts());
        // the system and its devices, the integrated GPU left out (it is part of the CPU)
        let box_ = parse_probe(
            "os=Linux\nosname=Ubuntu 26.04.1 LTS\narch=x86_64\ncpu=AMD Ryzen 7 7700 8-Core Processor\nthreads=16\nram=32109547520\nnvme=2048408248320 BIWIN X570 2TB                          \nnvme=1000204886016 Samsung SSD 990 PRO\ngpu=120001 17095983104\ngpu=100306 16054771712\nkfd=ok\n",
        );
        assert_eq!(box_.summary(), "Ubuntu 26.04.1 LTS · RX 9070 系列 / AI PRO R9700 16 GB · AMD Ryzen 7 7700 · 内存 32 GB · NVMe BIWIN X570 2TB · NVMe Samsung SSD 990 PRO 1 TB");
        // in the Agent's language, whatever this app's is
        assert!(box_.summary_in(Lang::ZH).contains("内存 32 GB") && box_.summary_in(Lang::EN).contains("RX 9070 series / AI PRO R9700 16 GB") && !box_.summary_in(Lang::EN).contains("内存"), "{}", box_.summary_in(Lang::EN));
        // a Mac, and the shells an agent can run commands in
        let mac = parse_probe("hostname=mini\nos=Darwin\nosname=\narch=arm64\ncpu=\nthreads=12\nram=\nkfd=none\nosname=macOS 27.2.1\ncpu=Apple M6\nram=17179869184\nshell=bash /bin/bash\nshell=zsh /opt/my shells/zsh\n");
        assert_eq!(mac.summary_in(Lang::EN), "macOS 27.2.1 · Apple M6 · 16 GB RAM");
        assert_eq!(mac.shells, [("bash".to_owned(), "/bin/bash".to_owned()), ("zsh".to_owned(), "/opt/my shells/zsh".to_owned())]);
        assert_eq!(cpu_name("Intel(R) Core(TM) i9-14900K CPU @ 3.20GHz"), "Intel Core i9-14900K");
        assert_eq!(cpu_name("AMD Ryzen Threadripper PRO 7995WX 96-Cores"), "AMD Ryzen Threadripper PRO 7995WX 96-Cores");
        assert_eq!(ram_gb(6 << 30), 6);
        assert_eq!(ram_gb(46 << 30), 48);
        assert!(says_size("WD_BLACK SN850X 4000GB") && says_size("990 PRO 4T") && !says_size("Samsung SSD 990 PRO"));
    }

    #[test]
    fn model_directories_of_a_new_instance() {
        let mut s = Setup::default();
        // one row to start with, empty: the backend's own models/ (no --model-dir)
        assert_eq!(s.model_dir_rows(), [""]);
        assert!(s.model_dirs_arg().is_empty());
        s.set_model_dir(0, "~/ComfyUI/models".into());
        s.add_model_dir();
        s.add_model_dir();
        s.set_model_dir(2, " /data/models ".into());
        assert_eq!(s.model_dir_rows(), ["~/ComfyUI/models", "", " /data/models "]);
        assert_eq!(s.model_dirs_arg(), ["~/ComfyUI/models", "/data/models"], "blank rows left out, paths trimmed");
        s.add_model_dir();
        s.set_model_dir(3, "~/ComfyUI/models".into());
        assert_eq!(s.model_dirs_arg().len(), 2, "each once");
        s.drop_model_dir(0);
        assert_eq!(s.model_dirs_arg(), ["/data/models", "~/ComfyUI/models"]);
        // the backend's words about them in the app's
        assert_eq!(new_error("model directory /x y is not on this machine"), "那台机器上没有模型目录 /x y");
        assert_eq!(new_error("unknown argument --model-dir (new <name> ...)"), "这个服务端版本还不能指定模型目录");
        assert_eq!(new_error("there is an instance called a already"), "there is an instance called a already");
    }

    #[test]
    fn model_directories_in_an_instance_file() {
        let dirs = |d: &[&str]| d.iter().map(|d| (*d).to_owned()).collect::<Vec<_>>();
        let one = "name = \"a\"\nmodel_paths = [\"/m\"]\napi_key = \"\"\n";
        assert_eq!(with_model_paths(one, &dirs(&["/a \"b\"", "~/c"])), "name = \"a\"\nmodel_paths = [\"/a \\\"b\\\"\",\"~/c\"]\napi_key = \"\"\n");
        assert_eq!(with_model_paths(one, &[]), "name = \"a\"\napi_key = \"\"\n");
        // (over several lines, brackets in a path; one that names none yet; a table's own key of the name is not the instance's)
        let many = "name = \"a\"\nmodel_paths = [\n    \"/x]\", # ]\n    '/y[',\n]\nport = 1\n";
        assert_eq!(with_model_paths(many, &dirs(&["/z"])), "name = \"a\"\nmodel_paths = [\"/z\"]\nport = 1\n");
        assert_eq!(with_model_paths("name = \"a\"\n[t]\nmodel_paths = [1]\n", &dirs(&["/z"])), "model_paths = [\"/z\"]\nname = \"a\"\n[t]\nmodel_paths = [1]\n");
    }

    /// Into another home on this computer's shell: all that is the instance's goes, what is another's or everybody's stays;
    /// where there is one of its name already, nothing changes.
    #[test]
    #[cfg(unix)]
    fn an_instance_moves_to_another_home() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("korat-move {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (from, to) = (root.join("from"), root.join("to it's"));
        for f in ["backends/a/korat-serve", "backends/a/lib/x.so", "backends/b/korat-serve", "instances/a.toml", "instances/a.module", "instances/b.toml", "plugins/a/p.wasm", "logs/a.log", "logs/a.pid", "models/m.safetensors"] {
            std::fs::create_dir_all(from.join(f).parent().unwrap()).unwrap();
            std::fs::write(from.join(f), if f.ends_with("korat-serve") { "#!/bin/sh\nexit 0\n" } else { f }).unwrap();
        }
        std::fs::set_permissions(from.join("backends/a/korat-serve"), std::fs::Permissions::from_mode(0o755)).unwrap();
        let s = ConnSettings { mode: Mode::Local, name: "a".into(), home: from.display().to_string(), ..ConnSettings::default() };
        std::fs::create_dir_all(to.join("backends/a")).unwrap();
        assert!(move_home(&s, &to.display().to_string()).unwrap_err().contains("已经有一个叫 a 的实例"));
        assert!(from.join("instances/a.toml").exists() && from.join("backends/a/korat-serve").exists());
        std::fs::remove_dir_all(&to).unwrap();
        // (to where it is: nothing to do)
        move_home(&s, &from.display().to_string()).unwrap();
        assert!(from.join("instances/a.toml").exists());
        move_home(&s, &to.display().to_string()).unwrap();
        for f in ["backends/a/korat-serve", "backends/a/lib/x.so", "instances/a.toml", "instances/a.module", "plugins/a/p.wasm", "logs/a.log"] {
            assert!(to.join(f).exists() && !from.join(f).exists(), "{f}");
        }
        assert!(["backends/b/korat-serve", "instances/b.toml", "models/m.safetensors"].iter().all(|f| from.join(f).exists()) && !to.join("logs/a.pid").exists());
        assert_eq!(std::fs::read_dir(to.join("backends")).unwrap().count(), 1, "nothing half made is left");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn backend_names() {
        let taken = vec!["ubuntu-hip".to_owned(), "korat".to_owned()];
        assert_eq!(backend_name("kt", &[]), "kt");
        assert_eq!(backend_name("ubuntu · RDNA 4", &[]), "ubuntu-rdna-4");
        assert_eq!(backend_name("ubuntu · HIP", &taken), "ubuntu-hip-2");
        assert_eq!(backend_name("显卡机", &taken), "korat-2");
        assert_eq!(backend_name("  my_box (gfx1201) ", &[]), "my_box-gfx1201");
        assert!(valid_name(&backend_name(&"x·".repeat(80), &[])));
    }

    #[test]
    fn ssh_errors() {
        assert_eq!(Reach::from_ssh("Host key verification failed.\r\n"), Reach::HostKey);
        assert_eq!(Reach::from_ssh("user@10.0.0.2: Permission denied (publickey,password)."), Reach::Auth);
        assert!(matches!(Reach::from_ssh("ssh: Could not resolve hostname nope: nodename nor servname provided"), Reach::BadHost(_)));
        assert!(matches!(Reach::from_ssh("ssh: connect to host 10.0.0.9 port 22: Operation timed out"), Reach::Unreachable(_)));
    }
}
