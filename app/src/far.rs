//! SSH without the `ssh` program, for a phone, which starts no other programs: what `machine`, `hold` and `conn` run `ssh` for everywhere
//! else is said by this app itself (the `russh` crate), on a small runtime of its own. The threads that ask wait for their answers as they
//! wait for a process.
//!
//! There is one login for a machine, and everything goes through it side by side: scripts, holds, the connections of the tunnels. It is
//! made when something needs it, and again when it is lost, which is noticed within some 20 seconds (`KEEPALIVE`) or at once
//! ([`reset`], [`alive`]: a phone's sockets die while the app sleeps, and nothing says so). What was under way on a lost login fails;
//! a tunnel stays, and what connects to it next goes over the next login.
//!
//! A machine's host key is remembered in a file of the app's folder (`known_hosts`, lines as OpenSSH has them). One not seen before is asked
//! about ([`Reach::HostKey`], and [`host_key`] has its fingerprint to show); another one than before is never taken.
//!
//! The app logs in with a key of its own, made when it is first needed, or with one that was brought in ([`import_key`]), all of them in
//! the keychain of the phone and nowhere else.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use russh::client::{self, KeyboardInteractiveAuthResponse as Asked};
use russh::keys::ssh_key::LineEnding;
use russh::keys::{self, Algorithm, HashAlg, PrivateKey, PrivateKeyWithHashAlg, PublicKey, PublicKeyOrCertificate};
use russh::{Channel, ChannelMsg, ChannelOpenFailure, ChannelReadHalf, ChannelWriteHalf, MethodKind};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::task::JoinSet;
use tokio::time::{Instant, sleep, sleep_until, timeout};

use crate::conn::{ConnSettings, sh_quote};
use crate::machine::{Ran, Reach};

/// How long a machine has to take a connection, and then to say who it is.
const CONNECT: Duration = Duration::from_secs(8);
/// How long logging in may take after that.
const AUTH: Duration = Duration::from_secs(20);
/// A login nothing was heard on for this long is asked whether it is there; the fourth time without an answer it is given up.
const KEEPALIVE: Duration = Duration::from_secs(5);
const UNANSWERED: usize = 3;
/// A write the network takes nothing of for this long is the end of a login as well.
const STUCK: Duration = Duration::from_secs(40);
/// A login nothing has used for this long is let go of.
const UNUSED: Duration = Duration::from_secs(120);
/// How much of a channel's data may be under way and not read yet: what a fast network needs, and the most one that is not read keeps.
const WINDOW: u32 = 4 << 20;
/// How many scripts run on one login at the same time (sshd takes ten sessions, the holds among them).
const SCRIPTS: usize = 6;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn runtime() -> &'static tokio::runtime::Runtime {
    static R: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    R.get_or_init(|| {
        // (in a program that is not Rust's: writing to a connection its other end has closed is an error, not the end of the app)
        #[cfg(unix)]
        // SAFETY: sets how a signal is taken, no handler.
        unsafe {
            libc::signal(libc::SIGPIPE, libc::SIG_IGN);
        }
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_name("korat-far").enable_all().build().expect("a runtime for ssh")
    })
}

static FOLDER: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The app's folder: where the known host keys are. (Not said: `app::data_dir`.)
pub fn keep_in(dir: &Path) {
    *lock(&FOLDER) = Some(dir.to_owned());
}

fn folder() -> PathBuf {
    // (a test never comes near the folder of the app of who runs it)
    lock(&FOLDER).clone().unwrap_or_else(|| if cfg!(test) { std::env::temp_dir().join("korat-far") } else { crate::app::data_dir() })
}

// ---------------------------------------------------------------- who logs in where

/// A login, as an instance's settings say it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct At {
    user: String,
    host: String,
    port: u16,
    /// (as `ConnSettings::key`)
    key: String,
}

impl At {
    fn of(s: &ConnSettings) -> Result<At, Reach> {
        let whole = s.host.trim();
        if whole.is_empty() {
            return Err(Reach::Other("没填主机".into()));
        }
        let (mut user, host) = whole.rsplit_once('@').map_or((String::new(), whole), |(u, h)| (u.to_owned(), h));
        let mut port = 22;
        let mut words = s.ssh_options.split_whitespace();
        while let Some(w) = words.next() {
            let (flag, rest) = w.split_at_checked(2).unwrap_or((w, ""));
            let cannot = || Err(Reach::Other(format!("手机上用不了 ssh 选项 {w}")));
            if ["-J", "-W", "-w", "-F"].contains(&flag) {
                return cannot();
            }
            // (those that have a value; the others change nothing here)
            if !["-p", "-l", "-o", "-b", "-c", "-D", "-E", "-e", "-I", "-i", "-L", "-m", "-R", "-S", "-B"].contains(&flag) {
                continue;
            }
            let value = if rest.is_empty() { words.next().unwrap_or("") } else { rest };
            let (what, value) = match flag {
                "-p" => ("port", value),
                "-l" => ("user", value),
                "-o" => value.split_once('=').unwrap_or((value, "")),
                _ => continue,
            };
            match what.to_ascii_lowercase().as_str() {
                "port" => port = value.parse().map_err(|_| Reach::Other(format!("ssh 的端口不对：{value}")))?,
                // (the host's own goes first, as with ssh)
                "user" if user.is_empty() => user = value.to_owned(),
                "proxyjump" | "proxycommand" => return cannot(),
                _ => {}
            }
        }
        if user.is_empty() {
            return Err(Reach::Other("没写登录的用户名：主机写成 用户名@地址".into()));
        }
        let host = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
        Ok(At { user, host: host.to_lowercase(), port, key: s.key.trim().to_owned() })
    }
}

// ---------------------------------------------------------------- host keys

/// What is known of the key a machine shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Known {
    /// None was remembered for it.
    New,
    Same,
    /// Another one was: a machine set up anew, or another one in its place.
    Changed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostKey {
    /// `ssh-ed25519`
    pub kind: String,
    /// `SHA256:…`, as `ssh-keygen -l` says it.
    pub fingerprint: String,
    pub known: Known,
}

type Place = (String, u16);

static SEEN: LazyLock<Mutex<HashMap<Place, HostKey>>> = LazyLock::new(Mutex::default);

/// The key the machine showed when it was last asked.
pub fn host_key(s: &ConnSettings) -> Option<HostKey> {
    let at = At::of(s).ok()?;
    lock(&SEEN).get(&(at.host, at.port)).cloned()
}

/// Forgets the machine's key: the next one it shows is a new one again. What a person does about a changed one, once they know why it did.
pub fn forget_host(s: &ConnSettings) -> Result<(), String> {
    let at = At::of(s).map_err(|e| e.words(s.host.trim()))?;
    lock(&SEEN).remove(&(at.host.clone(), at.port));
    let _one = lock(&HOSTS);
    let path = hosts_file();
    let Some(text) = read_hosts(&path)? else { return Ok(()) };
    let name = host_name(&at);
    let mut left: Vec<String> = Vec::new();
    for line in text.lines() {
        match line.split_once(' ') {
            Some((names, rest)) if names.split(',').any(|n| n == name) => {
                let others: Vec<&str> = names.split(',').filter(|n| *n != name).collect();
                if !others.is_empty() {
                    left.push(format!("{} {rest}", others.join(",")));
                }
            }
            _ => left.push(line.to_owned()),
        }
    }
    write_file(&path, &left.iter().flat_map(|l| [l.as_str(), "\n"]).collect::<String>()).map_err(|e| e.to_string())
}

/// Held while the file is read and written.
static HOSTS: Mutex<()> = Mutex::new(());

fn hosts_file() -> PathBuf {
    folder().join("known_hosts")
}

/// (None: there is none yet. One that cannot be read is not one that knows nothing.)
fn read_hosts(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("known_hosts: {e}")),
    }
}

/// Only this user's, whole or as it was.
fn write_file(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let part = path.with_extension(format!("{:x}.part", fastrand::u32(..)));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    let done = o.open(&part).and_then(|mut f| f.write_all(text.as_bytes())).and_then(|()| std::fs::rename(&part, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    done
}

/// A machine as the file has it.
fn host_name(at: &At) -> String {
    if at.port == 22 { at.host.clone() } else { format!("[{}]:{}", at.host, at.port) }
}

/// The keys remembered for a machine.
fn known_keys(text: &str, at: &At) -> Vec<PublicKey> {
    let name = host_name(at);
    text.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.trim().split_once(char::is_whitespace)).filter(|(names, _)| names.split(',').any(|n| n == name)).filter_map(|(_, key)| PublicKey::from_openssh(key.trim()).ok()).collect()
}

/// Judges the key a machine shows, and remembers one that is new and to be trusted: only that which was shown to who trusts it, if one was.
fn judge(at: &At, key: &PublicKey, trust_new: bool) -> Result<(), Reach> {
    let _one = lock(&HOSTS);
    let path = hosts_file();
    let text = read_hosts(&path).map_err(Reach::Other)?.unwrap_or_default();
    let known = known_keys(&text, at);
    let mut seen = HostKey { kind: key.algorithm().to_string(), fingerprint: key.fingerprint(HashAlg::Sha256).to_string(), known: Known::New };
    // (one of another kind than those remembered is a changed one too: the kinds that are remembered were asked for first)
    seen.known = match () {
        () if known.iter().any(|k| k.key_data() == key.key_data()) => Known::Same,
        () if known.is_empty() => Known::New,
        () => Known::Changed,
    };
    let before = lock(&SEEN).insert((at.host.clone(), at.port), seen.clone());
    match seen.known {
        Known::Same => Ok(()),
        Known::Changed => Err(changed(at)),
        Known::New if !trust_new || before.is_some_and(|b| b.fingerprint != seen.fingerprint) => Err(Reach::HostKey),
        Known::New => {
            let line = PublicKey::new(key.key_data().clone(), "").to_openssh().map_err(|e| Reach::Other(e.to_string()))?;
            let gap = if text.is_empty() || text.ends_with('\n') { "" } else { "\n" };
            write_file(&path, &format!("{text}{gap}{} {}\n", host_name(at), line.trim())).map_err(|e| Reach::Other(format!("known_hosts: {e}")))?;
            lock(&SEEN).insert((at.host.clone(), at.port), HostKey { known: Known::Same, ..seen });
            Ok(())
        }
    }
}

fn changed(at: &At) -> Reach {
    let host = &at.host;
    Reach::Other(format!("{host} 的主机密钥和上次的不一样，没有登录：它重装过系统，或者有别的机器在冒充它"))
}

// ---------------------------------------------------------------- the keys to log in with

/// A private key that was brought in, by the name it was given: `ConnSettings::key` has it as `key:<name>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    pub name: String,
    /// Its public line, as authorized_keys has it.
    pub public: String,
}

/// What a name of a key that was brought in begins with, in `ConnSettings::key`.
pub const NAMED: &str = "key:";
/// What the app's own is called where they are kept (no name that can be given).
const OWN: &str = "/own";

/// The public line of the key a login uses (`ConnSettings::key`: "" the app's own, `key:<name>`, or a file).
pub fn public_line(key: &str) -> Result<String, String> {
    public_of(&*private(key)?)
}

/// The keys that were brought in.
pub fn keys() -> Result<Vec<Key>, String> {
    let mut all = Vec::new();
    for name in store::names()?.into_iter().filter(|n| n != OWN) {
        if let Some(k) = kept(&name)? {
            all.push(Key { public: public_of(&k)?, name });
        }
    }
    all.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(all)
}

/// Brings in a private key (the text of an OpenSSH, PEM or PuTTY file) under a name; a passphrase opens it now and is not kept. Answers its public line.
pub fn import_key(name: &str, text: &str, passphrase: Option<&str>) -> Result<String, String> {
    let name = name.trim();
    if name.is_empty() || name.len() > 64 || name == OWN || name.chars().any(char::is_control) {
        return Err("给密钥起个名字（最多 64 个字符）".into());
    }
    let _one = lock(&KEYS);
    if store::names()?.iter().any(|n| n == name) {
        return Err(format!("已经有一把叫 {name} 的密钥了"));
    }
    // (as it comes out of a mail or a chat: spaces around its lines)
    let text: String = text.trim().lines().flat_map(|l| [l.trim(), "\n"]).collect();
    if text.starts_with("ssh-") || text.starts_with("ecdsa-") {
        return Err("这是公钥，要的是私钥（没有 .pub 的那个文件）".into());
    }
    let locked = text.contains("ENCRYPTED") || text.starts_with("PuTTY") && !text.contains("Encryption: none");
    if text.contains("DEK-Info:") && !(text.contains("DEK-Info: AES-128-CBC") && text.contains("BEGIN RSA")) {
        return Err("这把密钥的加密方式太旧：在电脑上用 ssh-keygen -p 换成新的，再导入".into());
    }
    // (one that an OpenSSH file needs shows only when it is opened; the others say so)
    let passphrase = passphrase.filter(|p| !p.is_empty() && (locked || text.contains("OPENSSH")));
    let mut key = keys::decode_secret_key(&text, passphrase).map_err(|e| match (e, passphrase) {
        (keys::Error::KeyIsEncrypted, _) => "这把密钥有口令：把口令也填上".to_owned(),
        (keys::Error::SshKey(keys::ssh_key::Error::Crypto), Some(_)) => "密钥的口令不对".to_owned(),
        (_, None) if locked => "这把密钥有口令：把口令也填上".to_owned(),
        (_, Some(_)) if locked => "密钥的口令不对".to_owned(),
        _ => "读不懂这把密钥（要 OpenSSH、PEM 或 PuTTY 格式的私钥）".to_owned(),
    })?;
    if key.is_encrypted() {
        return Err("这把密钥有口令：把口令也填上".into());
    }
    if key.comment().as_bytes().is_empty() {
        key.set_comment(name);
    }
    keep(name, &key)?;
    public_of(&key)
}

/// Deletes one that was brought in.
pub fn remove_key(name: &str) -> Result<(), String> {
    if name == OWN {
        return Err("no such key".into());
    }
    let _one = lock(&KEYS);
    store::remove(name)
}

/// Held while a key is looked for and made.
static KEYS: Mutex<()> = Mutex::new(());

fn public_of(k: &PrivateKey) -> Result<String, String> {
    k.public_key().to_openssh().map(|l| l.trim().to_owned()).map_err(|e| e.to_string())
}

fn kept(name: &str) -> Result<Option<PrivateKey>, String> {
    let Some(text) = store::get(name)? else { return Ok(None) };
    PrivateKey::from_openssh(text).map(Some).map_err(|e| format!("the key {name} does not read: {e}"))
}

fn keep(name: &str, key: &PrivateKey) -> Result<(), String> {
    store::set(name, &key.to_openssh(LineEnding::LF).map_err(|e| e.to_string())?)
}

/// The private key a login uses. (One that cannot be got at is an error and never a reason to make another.)
fn private(key: &str) -> Result<Arc<PrivateKey>, String> {
    let key = key.trim();
    if key.is_empty() {
        let _one = lock(&KEYS);
        if let Some(k) = kept(OWN)? {
            return Ok(Arc::new(k));
        }
        let mut k = PrivateKey::random(&mut keys::key::safe_rng(), Algorithm::Ed25519).map_err(|e| e.to_string())?;
        k.set_comment("korat");
        keep(OWN, &k)?;
        return Ok(Arc::new(k));
    }
    if let Some(name) = key.strip_prefix(NAMED) {
        return kept(name.trim())?.map(Arc::new).ok_or_else(|| format!("没有叫 {} 的密钥了", name.trim()));
    }
    keys::load_secret_key(crate::machine::expand_home(key), None).map(Arc::new).map_err(|_| format!("读不出密钥 {key}"))
}

/// The keychain, for this app alone, on this device alone, from when it is first unlocked after a start on.
#[cfg(target_os = "ios")]
mod store {
    use security_framework::access_control::{ProtectionMode, SecAccessControl};
    use security_framework::item::{ItemClass, ItemSearchOptions, Limit};
    use security_framework::passwords::{PasswordOptions, delete_generic_password, generic_password, set_generic_password_options};

    const SERVICE: &str = "dev.mewrk.korat.ssh";
    /// errSecItemNotFound
    const NONE: i32 = -25300;

    fn words(e: security_framework::base::Error) -> String {
        format!("钥匙串：{e}")
    }

    pub fn get(name: &str) -> Result<Option<String>, String> {
        match generic_password(PasswordOptions::new_generic_password(SERVICE, name)) {
            Ok(b) => String::from_utf8(b).map(Some).map_err(|_| "a key in the keychain is not a text".into()),
            Err(e) if e.code() == NONE => Ok(None),
            Err(e) => Err(words(e)),
        }
    }

    pub fn set(name: &str, text: &str) -> Result<(), String> {
        remove(name)?;
        let mut o = PasswordOptions::new_generic_password(SERVICE, name);
        o.set_access_control(SecAccessControl::create_with_protection(Some(ProtectionMode::AccessibleAfterFirstUnlockThisDeviceOnly), 0).map_err(words)?);
        set_generic_password_options(text.as_bytes(), o).map_err(words)
    }

    pub fn remove(name: &str) -> Result<(), String> {
        match delete_generic_password(SERVICE, name) {
            Err(e) if e.code() != NONE => Err(words(e)),
            _ => Ok(()),
        }
    }

    pub fn names() -> Result<Vec<String>, String> {
        match ItemSearchOptions::new().class(ItemClass::generic_password()).service(SERVICE).load_attributes(true).limit(Limit::All).search() {
            Ok(all) => Ok(all.iter().filter_map(|i| i.simplify_dict()?.remove("acct")).collect()),
            Err(e) if e.code() == NONE => Ok(Vec::new()),
            Err(e) => Err(words(e)),
        }
    }
}

/// Where this is only tried out (a Mac, the tests): a file of the app's folder, never the user's own keychain.
#[cfg(not(target_os = "ios"))]
mod store {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn file() -> PathBuf {
        super::folder().join("ssh-keys.json")
    }

    fn all() -> Result<BTreeMap<String, String>, String> {
        match std::fs::read(file()) {
            Ok(b) => serde_json::from_slice(&b).map_err(|e| format!("ssh-keys.json: {e}")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(e) => Err(format!("ssh-keys.json: {e}")),
        }
    }

    fn write(all: &BTreeMap<String, String>) -> Result<(), String> {
        super::write_file(&file(), &serde_json::to_string(all).map_err(|e| e.to_string())?).map_err(|e| format!("ssh-keys.json: {e}"))
    }

    pub fn get(name: &str) -> Result<Option<String>, String> {
        Ok(all()?.remove(name))
    }

    pub fn set(name: &str, text: &str) -> Result<(), String> {
        let mut a = all()?;
        a.insert(name.to_owned(), text.to_owned());
        write(&a)
    }

    pub fn remove(name: &str) -> Result<(), String> {
        let mut a = all()?;
        if a.remove(name).is_some() { write(&a) } else { Ok(()) }
    }

    pub fn names() -> Result<Vec<String>, String> {
        Ok(all()?.into_keys().collect())
    }
}

// ---------------------------------------------------------------- logins

/// Whether a machine takes a password as well, by who logs in where: as it said when it did not let a key in.
static PASSWORDS: LazyLock<Mutex<HashMap<(String, Place), bool>>> = LazyLock::new(Mutex::default);

/// Whether a password may be of use at the machine. (It may until the machine says that it takes none.)
pub fn takes_password(s: &ConnSettings) -> bool {
    At::of(s).is_ok_and(|at| lock(&PASSWORDS).get(&(at.user, (at.host, at.port))).copied().unwrap_or(true))
}

/// The connection of a login, from the far end's side: whose key it shows, and that it is over.
struct Eyes {
    at: At,
    trust_new: bool,
    /// Why there is no login: its key was not taken, or it said that it wants no more tries.
    no: Arc<Mutex<Option<Reach>>>,
    up: Arc<watch::Sender<bool>>,
}

impl client::Handler for Eyes {
    type Error = russh::Error;

    async fn check_server_key(&mut self, key: &PublicKeyOrCertificate) -> Result<bool, russh::Error> {
        // (no certificates were asked for)
        let PublicKeyOrCertificate::PublicKey { key, .. } = key else { return Ok(false) };
        match judge(&self.at, key, self.trust_new) {
            Ok(()) => Ok(true),
            Err(e) => {
                *lock(&self.no) = Some(e);
                Ok(false)
            }
        }
    }

    async fn disconnected(&mut self, why: client::DisconnectReason<russh::Error>) -> Result<(), russh::Error> {
        if matches!(why, client::DisconnectReason::ReceivedDisconnect(_)) {
            lock(&self.no).get_or_insert(Reach::Auth);
        }
        self.up.send_replace(false);
        Ok(())
    }
}

/// (it goes with its session, however that ended)
impl Drop for Eyes {
    fn drop(&mut self) {
        self.up.send_replace(false);
    }
}

/// A login that stands.
struct Live {
    ssh: client::Handle<Eyes>,
    up: Arc<watch::Sender<bool>>,
    /// Its connection once more, to end it whatever the session is waiting for.
    socket: std::net::TcpStream,
    /// Room for scripts.
    room: Semaphore,
    uses: AtomicUsize,
    used: Mutex<Instant>,
}

impl Live {
    fn up(&self) -> bool {
        *self.up.borrow()
    }

    /// Waits until it is over.
    async fn lost(&self) {
        let _ = self.up.subscribe().wait_for(|up| !*up).await;
    }

    fn end(&self) {
        self.up.send_replace(false);
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
    }
}

/// A login in use: not one to let go of.
struct Using(Arc<Live>);

impl Using {
    fn of(live: Arc<Live>) -> Using {
        live.uses.fetch_add(1, Ordering::SeqCst);
        Using(live)
    }
}

impl Deref for Using {
    type Target = Live;
    fn deref(&self) -> &Live {
        &self.0
    }
}

impl Drop for Using {
    fn drop(&mut self) {
        *lock(&self.0.used) = Instant::now();
        self.0.uses.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One machine's login, there or not.
struct Login {
    at: At,
    live: Mutex<Option<Arc<Live>>>,
    /// Held while one is made: whoever waits for it takes what came of it.
    gate: tokio::sync::Mutex<()>,
    /// How many times it was tried, and why the last one did not come to be.
    tries: AtomicU64,
    failed: Mutex<Option<Reach>>,
}

static LOGINS: Mutex<Vec<Arc<Login>>> = Mutex::new(Vec::new());

/// Counts what [`reset`] did: a login being made meanwhile is begun again.
static RESETS: LazyLock<watch::Sender<u64>> = LazyLock::new(|| watch::Sender::new(0));

impl Login {
    fn of(at: &At) -> Arc<Login> {
        let mut all = lock(&LOGINS);
        if let Some(l) = all.iter().find(|l| l.at == *at) {
            return l.clone();
        }
        let new = Arc::new(Login { at: at.clone(), live: Mutex::new(None), gate: Default::default(), tries: AtomicU64::new(0), failed: Mutex::new(None) });
        all.push(new.clone());
        new
    }

    fn standing(&self) -> Option<Using> {
        lock(&self.live).as_ref().filter(|l| l.up()).cloned().map(Using::of)
    }

    /// The login, made if there is none.
    async fn get(self: &Arc<Self>, trust_new: bool) -> Result<Using, Reach> {
        if let Some(l) = self.standing() {
            return Ok(l);
        }
        let before = self.tries.load(Ordering::SeqCst);
        let _one = self.gate.lock().await;
        if let Some(l) = self.standing() {
            return Ok(l);
        }
        // (tried while this waited: not again, a machine that is off would be waited for by each in turn)
        if self.tries.load(Ordering::SeqCst) != before
            && let Some(e) = lock(&self.failed).clone().filter(|e| !(trust_new && *e == Reach::HostKey))
        {
            return Err(e);
        }
        let mut resets = RESETS.subscribe();
        let made = loop {
            tokio::select! {
                r = log_in(&self.at, trust_new, None) => if !resets.has_changed().unwrap_or(false) { break r },
                _ = resets.changed() => {}
            }
            resets.mark_unchanged();
        };
        *lock(&self.failed) = made.as_ref().err().cloned();
        self.tries.fetch_add(1, Ordering::SeqCst);
        let live = Using::of(Arc::new(made?));
        *lock(&self.live) = Some(live.0.clone());
        tokio::spawn(self.clone().see_it_out(live.0.clone()));
        Ok(live)
    }

    /// Ends a login once nothing has used it for a while (an idle one keeps the phone's radio awake), and lets go of one that is over.
    async fn see_it_out(self: Arc<Self>, live: Arc<Live>) {
        while timeout(UNUSED / 4, live.lost()).await.is_err() {
            if live.uses.load(Ordering::SeqCst) == 0 && lock(&live.used).elapsed() > UNUSED {
                live.end();
            }
        }
        lock(&self.live).take_if(|l| Arc::ptr_eq(l, &live));
    }
}

fn unreachable(e: impl ToString) -> Reach {
    let words = e.to_string();
    Reach::Unreachable(words.split(" (os error").next().unwrap_or_default().to_owned())
}

fn lost() -> Reach {
    unreachable("Connection lost")
}

/// Connects to the machine: to all of its addresses, each begun a moment after the one before, and the first that answers is it.
async fn dial(at: &At) -> Result<TcpStream, Reach> {
    let found = tokio::net::lookup_host((at.host.as_str(), at.port)).await.map_err(|e| Reach::BadHost(e.to_string().rsplit(": ").next().unwrap_or_default().to_owned()))?;
    let mut tries = JoinSet::new();
    for (i, a) in found.enumerate() {
        tries.spawn(async move {
            sleep(Duration::from_millis(250) * i as u32).await;
            TcpStream::connect(a).await
        });
    }
    let mut why = "no address".to_owned();
    while let Some(r) = tries.join_next().await {
        match r {
            Ok(Ok(s)) => return Ok(s),
            Ok(Err(e)) => why = e.to_string(),
            Err(_) => {}
        }
    }
    Err(unreachable(why))
}

/// Nothing taken from what was sent for 20 seconds ends a connection, whatever waits to be sent on it. (Elsewhere: `STUCK`.)
fn give_up_early(socket: &std::net::TcpStream) {
    #[cfg(target_vendor = "apple")]
    {
        use std::os::fd::AsRawFd;
        const TCP_RXT_CONNDROPTIME: libc::c_int = 0x80;
        let secs: libc::c_int = 20;
        // SAFETY: an option of a socket that is open here, its value and that value's size.
        unsafe { libc::setsockopt(socket.as_raw_fd(), libc::IPPROTO_TCP, TCP_RXT_CONNDROPTIME, (&raw const secs).cast(), size_of::<libc::c_int>() as libc::socklen_t) };
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = socket;
}

/// The kinds of host keys taken, those that are known of the machine first (it has several, and is to show the one it showed before).
fn host_kinds(at: &At) -> Vec<Algorithm> {
    let text = read_hosts(&hosts_file()).ok().flatten().unwrap_or_default();
    let known: Vec<Algorithm> = known_keys(&text, at).iter().map(PublicKey::algorithm).collect();
    // (not RSA with SHA-1, which nobody takes any more)
    let mut all: Vec<Algorithm> = russh::Preferred::DEFAULT.key.iter().filter(|a| **a != Algorithm::Rsa { hash: None }).cloned().collect();
    let same = |a: &Algorithm, b: &Algorithm| a == b || matches!((a, b), (Algorithm::Rsa { .. }, Algorithm::Rsa { .. }));
    all.sort_by_key(|a| !known.iter().any(|k| same(a, k)));
    all
}

fn config(at: &At) -> client::Config {
    let mut c = client::Config::default();
    c.client_id = russh::SshId::Standard(concat!("SSH-2.0-korat_", env!("CARGO_PKG_VERSION")).into());
    c.window_size = WINDOW;
    c.keepalive_interval = Some(KEEPALIVE);
    c.keepalive_max = UNANSWERED;
    c.inactivity_timeout = Some(STUCK);
    c.nodelay = true;
    // (a phone's processor does AES by itself: several times as fast as the other)
    c.preferred.cipher = vec![russh::cipher::AES_256_GCM, russh::cipher::CHACHA20_POLY1305, russh::cipher::AES_256_CTR, russh::cipher::AES_128_CTR].into();
    c.preferred.key = host_kinds(at).into();
    c
}

/// Logs in: with the login's key, or once with a password.
async fn log_in(at: &At, trust_new: bool, password: Option<&str>) -> Result<Live, Reach> {
    let late = |_| unreachable("Connection timed out");
    // (a key that is not there is said before anything is asked of the machine)
    let key = if password.is_none() { Some(private(&at.key).map_err(Reach::Other)?) } else { None };
    let tcp = timeout(CONNECT, dial(at)).await.map_err(late)??;
    let _ = tcp.set_nodelay(true);
    let tcp = tcp.into_std().map_err(unreachable)?;
    give_up_early(&tcp);
    let socket = tcp.try_clone().map_err(unreachable)?;
    let tcp = TcpStream::from_std(tcp).map_err(unreachable)?;
    let up = Arc::new(watch::Sender::new(true));
    let no = Arc::new(Mutex::new(None));
    let eyes = Eyes { at: at.clone(), trust_new, no: no.clone(), up: up.clone() };
    let ssh = timeout(CONNECT, client::connect_stream(Arc::new(config(at)), tcp, eyes)).await.map_err(late)?;
    let ssh = ssh.map_err(|e| lock(&no).take().unwrap_or_else(|| of_ssh(e)))?;
    let live = Live { ssh, up, socket, room: Semaphore::new(SCRIPTS), uses: AtomicUsize::new(0), used: Mutex::new(Instant::now()) };
    let mut live = Ending(Some(live));
    let l = live.0.as_mut().expect("the login");
    let let_in = async {
        match (&key, password) {
            (Some(k), _) => {
                // (what an RSA key signs with, as far as the machine says what it takes)
                let hash = if matches!(k.algorithm(), Algorithm::Rsa { .. }) { l.ssh.best_supported_rsa_hash().await?.unwrap_or(Some(HashAlg::Sha512)) } else { None };
                Ok(match l.ssh.authenticate_publickey(&at.user, PrivateKeyWithHashAlg::new(k.clone(), hash)).await? {
                    client::AuthResult::Success => true,
                    client::AuthResult::Failure { remaining_methods: left, .. } => {
                        let takes = [MethodKind::Password, MethodKind::KeyboardInteractive].iter().any(|m| left.contains(m));
                        lock(&PASSWORDS).insert((at.user.clone(), (at.host.clone(), at.port)), takes);
                        false
                    }
                })
            }
            (None, p) => by_password(&mut l.ssh, &at.user, p.unwrap_or_default()).await,
        }
    };
    let done = timeout(AUTH, let_in).await.map_err(late)?;
    let there = live.0.as_ref().is_some_and(Live::up);
    match done {
        Ok(true) => Ok(live.0.take().expect("the login")),
        Ok(false) if there => Err(Reach::Auth),
        // (some end the connection over it, and say so; a network that went says nothing)
        r => Err(lock(&no).take().unwrap_or_else(|| of_ssh(r.err().unwrap_or(russh::Error::Disconnect)))),
    }
}

/// A login that ends unless it is taken out: nothing of one that did not come to be stays.
struct Ending(Option<Live>);

impl Drop for Ending {
    fn drop(&mut self) {
        if let Some(l) = &self.0 {
            l.end();
        }
    }
}

/// With a password, asked for as such or as the answer to a question.
async fn by_password(ssh: &mut client::Handle<Eyes>, user: &str, password: &str) -> Result<bool, russh::Error> {
    if ssh.authenticate_password(user, password).await?.success() {
        return Ok(true);
    }
    let mut now = ssh.authenticate_keyboard_interactive_start(user, None::<String>).await?;
    let mut told = false;
    loop {
        match now {
            Asked::Success => return Ok(true),
            Asked::Failure { .. } => return Ok(false),
            // (asked again: it was not the right one. One with no question is only a word to who logs in.)
            Asked::InfoRequest { prompts, .. } => {
                if told && !prompts.is_empty() {
                    return Ok(false);
                }
                told |= !prompts.is_empty();
                let answers = prompts.iter().map(|p| if p.echo { String::new() } else { password.to_owned() }).collect();
                now = ssh.authenticate_keyboard_interactive_respond(answers).await?;
            }
        }
    }
}

fn of_ssh(e: russh::Error) -> Reach {
    match e {
        russh::Error::NoCommonAlgo { .. } | russh::Error::Version => Reach::Other(format!("ssh: {e}")),
        russh::Error::IO(e) => unreachable(e),
        russh::Error::Disconnect | russh::Error::HUP | russh::Error::RecvError | russh::Error::SendError => unreachable("Connection closed"),
        e => unreachable(e),
    }
}

/// The way out of a channel, which is closed when this goes, whatever became of it: a channel left open goes on at its far end.
struct Out(Option<ChannelWriteHalf<client::Msg>>);

impl Deref for Out {
    type Target = ChannelWriteHalf<client::Msg>;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("a channel until it goes")
    }
}

impl Drop for Out {
    fn drop(&mut self) {
        if let Some(w) = self.0.take() {
            runtime().spawn(async move { timeout(STUCK, w.close()).await });
        }
    }
}

/// What a channel is for.
#[derive(Clone, Copy)]
enum To {
    Script,
    Port(u16),
}

/// A channel on the machine's login. (With one that turns out to be over, another is tried.)
async fn channel(at: &At, trust_new: bool, to: To) -> Result<(Using, Channel<client::Msg>), Reach> {
    let login = Login::of(at);
    let since = Instant::now();
    let mut again = true;
    loop {
        let live = login.get(trust_new).await?;
        let opening = async {
            match to {
                To::Script => live.ssh.channel_open_session().await,
                To::Port(p) => live.ssh.channel_open_direct_tcpip("127.0.0.1", u32::from(p), "127.0.0.1", 0).await,
            }
        };
        let opened = tokio::select! {
            r = opening => r,
            () = live.lost() => Err(russh::Error::Disconnect),
        };
        match (opened, to) {
            (Ok(c), _) => return Ok((live, c)),
            (Err(russh::Error::ChannelOpenFailure(ChannelOpenFailure::AdministrativelyProhibited)), To::Port(_)) => return Err(Reach::Other("那台机器的 ssh 不让转发端口（sshd 设置里的 AllowTcpForwarding）".into())),
            // (nothing listens there: who asked finds out)
            (Err(russh::Error::ChannelOpenFailure(_)), To::Port(_)) => return Err(Reach::Other(String::new())),
            // (as many sessions as its sshd takes: one of them ends sooner or later)
            (Err(russh::Error::ChannelOpenFailure(_)), To::Script) if since.elapsed() < Duration::from_secs(10) => sleep(Duration::from_millis(300)).await,
            (Err(russh::Error::ChannelOpenFailure(why)), To::Script) => return Err(Reach::Other(format!("ssh: no session there ({why:?})"))),
            (Err(_), _) if again => {
                live.end();
                again = false;
            }
            (Err(_), _) => return Err(lost()),
        }
    }
}

// ---------------------------------------------------------------- scripts

/// Runs a POSIX shell script on the machine, with `input` on its stdin (`machine::run_script_lines`): how much of the file went is told to
/// `progress`, every line it says to `on_line`, both on this thread. `limit` begins once the file is there. Err: it did not run, or not to its end.
pub fn run(s: &ConnSettings, script: &str, input: Option<&Path>, limit: Duration, trust_new: bool, progress: impl FnMut(u64, u64), on_line: impl FnMut(&str)) -> Result<Ran, Reach> {
    let at = At::of(s)?;
    let input = match input {
        Some(p) => {
            let file = std::fs::File::open(p).and_then(|f| Ok((f.metadata()?.len(), f)));
            Some(file.map_err(|e| Reach::Other(format!("{}：{e}", p.display())))?)
        }
        None => None,
    };
    runtime().block_on(async {
        let login = Login::of(&at).get(trust_new).await?;
        // (its turn, or the login is over and another has room)
        let _turn = tokio::select! { t = login.room.acquire() => t.ok(), () = login.lost() => None };
        let (live, c) = channel(&at, trust_new, To::Script).await?;
        run_on(&live, c, script, input, limit, progress, on_line).await
    })
}

fn command(script: &str) -> String {
    // (through sh whatever the login shell is)
    format!("sh -c {}", sh_quote(script))
}

fn no_commands() -> Reach {
    Reach::Other("ssh: the login there runs no commands".into())
}

async fn run_on(live: &Live, c: Channel<client::Msg>, script: &str, input: Option<(u64, std::fs::File)>, limit: Duration, mut progress: impl FnMut(u64, u64), mut on_line: impl FnMut(&str)) -> Result<Ran, Reach> {
    let (mut read, write) = c.split();
    let write = Out(Some(write));
    write.exec(true, command(script)).await.map_err(|_| lost())?;
    let sending = async {
        if let Some((total, mut f)) = input {
            let mut buf = vec![0u8; 1 << 17];
            let mut sent = 0;
            loop {
                let n = f.read(&mut buf).map_err(|e| Reach::Other(e.to_string()))?;
                // (or it wants no more of it)
                if n == 0 || write.data_bytes(buf[..n].to_vec()).await.is_err() {
                    break;
                }
                sent += n as u64;
                progress(sent, total);
            }
        }
        let _ = write.eof().await;
        Ok::<_, Reach>(())
    };
    let mut sending = std::pin::pin!(sending);
    let mut sent = false;
    let mut until = Instant::now() + limit;
    let (mut out, mut at, mut err) = (Vec::new(), 0, Vec::new());
    let (mut code, mut eof, mut closed) = (None, false, false);
    loop {
        tokio::select! {
            biased;
            m = read.wait() => match m {
                Some(ChannelMsg::Data { data }) => {
                    out.extend_from_slice(&data);
                    while let Some(n) = out[at..].iter().position(|b| *b == b'\n') {
                        on_line(String::from_utf8_lossy(&out[at..at + n]).trim_end());
                        at += n + 1;
                    }
                }
                Some(ChannelMsg::ExtendedData { data, .. }) => err.extend_from_slice(&data),
                Some(ChannelMsg::ExitStatus { exit_status }) => code = Some(exit_status as i32),
                Some(ChannelMsg::Failure) => return Err(no_commands()),
                Some(ChannelMsg::Eof) => eof = true,
                Some(ChannelMsg::Close) => {
                    closed = true;
                    break;
                }
                Some(_) => {}
                None => break,
            },
            r = &mut sending, if !sent => {
                r?;
                sent = true;
                until = Instant::now() + limit;
            }
            () = sleep_until(until), if sent => return Err(Reach::Other("超时".into())),
            () = live.lost() => break,
        }
    }
    // (cut off before it was over)
    if !closed && !(eof && code.is_some()) {
        return Err(lost());
    }
    if at < out.len() {
        on_line(String::from_utf8_lossy(&out[at..]).trim_end());
    }
    let text = |b: Vec<u8>| String::from_utf8_lossy(&b).into_owned();
    Ok(Ran { ok: code == Some(0), code, out: text(out), err: text(err) })
}

/// Logs in once with a password and runs this script, which lets the login's key in from then on (`machine::let_in`).
pub fn let_in(s: &ConnSettings, password: &str, script: &str) -> Result<(), String> {
    let words = |e: Reach| if e == Reach::Auth { "密码不对（或者那台机器不允许密码登录）".to_owned() } else { e.words(s.host.trim()) };
    let at = At::of(s).map_err(words)?;
    runtime().block_on(async {
        let live = log_in(&at, false, Some(password)).await.map_err(words)?;
        let live = Ending(Some(live));
        let l = live.0.as_ref().expect("the login");
        let c = l.ssh.channel_open_session().await.map_err(|e| words(of_ssh(e)))?;
        let r = run_on(l, c, script, None, AUTH, |_, _| {}, |_| {}).await.map_err(words)?;
        if r.ok && r.out.contains("ok") { Ok(()) } else { Err(r.err.trim().to_owned()) }
    })
}

// ---------------------------------------------------------------- what stays: holds and tunnels

/// Something kept up at the machine: there until it is ended or dropped, or ends by itself.
pub struct Held {
    ask: mpsc::UnboundedSender<Ask>,
    up: Arc<AtomicBool>,
}

enum Ask {
    /// To end. Answered once nothing of it is in the way of another.
    End(std::sync::mpsc::Sender<()>),
    /// (a tunnel) To listen anew.
    Anew(std::sync::mpsc::Sender<()>),
}

impl Held {
    pub fn up(&self) -> bool {
        self.up.load(Ordering::SeqCst)
    }

    pub fn end(&self) {
        let (tx, rx) = std::sync::mpsc::channel();
        if self.ask.send(Ask::End(tx)).is_ok() {
            let _ = rx.recv_timeout(Duration::from_secs(2));
        }
        self.up.store(false, Ordering::SeqCst);
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.end();
    }
}

/// Says that it is over, however it came to be.
struct Over(Arc<AtomicBool>);

impl Drop for Over {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Runs a script that stays: -> the first line it says, and it, which hears a line from here every `beat` from then on.
/// Err: it did not get to run, or ended without a word on its stdout (its last on the other are the words).
pub fn hold(s: &ConnSettings, script: &str, beat: Duration) -> Result<(String, Held), Reach> {
    let at = At::of(s)?;
    runtime().block_on(async {
        let (live, c) = channel(&at, false, To::Script).await?;
        let (mut read, write) = c.split();
        let write = Out(Some(write));
        write.exec(true, command(script)).await.map_err(|_| lost())?;
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let said = loop {
            let m = tokio::select! { biased; m = read.wait() => m, () = live.lost() => None };
            match m {
                Some(ChannelMsg::Data { data }) => out.extend_from_slice(&data),
                Some(ChannelMsg::ExtendedData { data, .. }) => err.extend_from_slice(&data),
                Some(ChannelMsg::Failure) => return Err(no_commands()),
                Some(ChannelMsg::Close) if out.is_empty() => {
                    let err = String::from_utf8_lossy(&err);
                    return Err(Reach::Other(err.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("ssh 失败").to_owned()));
                }
                None if out.is_empty() => return Err(lost()),
                Some(ChannelMsg::Close) | None => break String::from_utf8_lossy(&out).trim().to_owned(),
                Some(_) => {}
            }
            if let Some(n) = out.iter().position(|b| *b == b'\n') {
                break String::from_utf8_lossy(&out[..n]).trim().to_owned();
            }
        };
        let (ask, asks) = mpsc::unbounded_channel();
        let up = Arc::new(AtomicBool::new(true));
        tokio::spawn(beat_on(live, read, write, beat, asks, Over(up.clone())));
        Ok((said, Held { ask, up }))
    })
}

async fn beat_on(live: Using, mut read: ChannelReadHalf, write: Out, beat: Duration, mut asks: mpsc::UnboundedReceiver<Ask>, _over: Over) {
    let mut beats = tokio::time::interval(beat);
    beats.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            a = asks.recv() => {
                if let Some(Ask::End(done) | Ask::Anew(done)) = a {
                    let _ = done.send(());
                }
                return;
            }
            m = read.wait() => if matches!(m, None | Some(ChannelMsg::Close)) { return },
            () = live.lost() => return,
            // (not longer than to the next one: a login that hangs is noticed as such)
            _ = beats.tick() => if matches!(timeout(beat, write.data_bytes(vec![b'\n'])).await, Ok(Err(_))) { return },
        }
    }
}

/// The tunnels there are, to have them listen anew: (port here, the way to ask).
static TUNNELS: Mutex<Vec<(u16, mpsc::WeakUnboundedSender<Ask>)>> = Mutex::new(Vec::new());

/// Leads port `local` of this device to `remote` of the machine. It stays when the login is lost: whoever connects next makes another.
/// Why a connection could not be led on is in `err`, until one was (nothing there when it is only that nobody listens at its far end).
pub fn tunnel(s: &ConnSettings, local: u16, remote: u16, err: Arc<Mutex<String>>) -> Result<Held, String> {
    let at = At::of(s).map_err(|e| e.words(s.host.trim()))?;
    lock(&err).clear();
    let listener = runtime().block_on(TcpListener::bind(("127.0.0.1", local))).map_err(|e| format!("port {local}: {e}"))?;
    let (ask, asks) = mpsc::unbounded_channel();
    let up = Arc::new(AtomicBool::new(true));
    {
        let mut all = lock(&TUNNELS);
        all.retain(|(_, t)| t.upgrade().is_some());
        all.push((local, ask.downgrade()));
    }
    runtime().spawn(listen(at, local, remote, listener, asks, err, Over(up.clone())));
    Ok(Held { ask, up })
}

async fn listen(at: At, local: u16, remote: u16, mut listener: TcpListener, mut asks: mpsc::UnboundedReceiver<Ask>, err: Arc<Mutex<String>>, _over: Over) {
    let mut pipes = JoinSet::new();
    loop {
        let anew = tokio::select! {
            biased;
            a = asks.recv() => match a {
                Some(Ask::Anew(done)) => Some(done),
                Some(Ask::End(done)) => {
                    drop(listener);
                    let _ = done.send(());
                    return;
                }
                None => return,
            },
            c = listener.accept() => match c {
                Ok((c, _)) => {
                    pipes.spawn(pipe(at.clone(), remote, c, err.clone()));
                    continue;
                }
                // (the system took its socket away)
                Err(_) => {
                    sleep(Duration::from_millis(50)).await;
                    None
                }
            },
            Some(_) = pipes.join_next() => continue,
        };
        drop(listener);
        let since = Instant::now();
        listener = loop {
            match TcpListener::bind(("127.0.0.1", local)).await {
                Ok(l) => break l,
                Err(_) if since.elapsed() < Duration::from_secs(3) => sleep(Duration::from_millis(50)).await,
                Err(e) => {
                    *lock(&err) = format!("port {local}: {e}");
                    return;
                }
            }
        };
        if let Some(done) = anew {
            let _ = done.send(());
        }
    }
}

/// One connection, led on to the machine's port.
async fn pipe(at: At, remote: u16, mut here: TcpStream, err: Arc<Mutex<String>>) {
    let _ = here.set_nodelay(true);
    // (one that says nothing only looked whether anybody listens)
    if !matches!(here.peek(&mut [0]).await, Ok(1..)) {
        return;
    }
    let (live, c) = match channel(&at, false, To::Port(remote)).await {
        Ok(c) => c,
        Err(e) => {
            *lock(&err) = e.words(&at.host);
            return;
        }
    };
    lock(&err).clear();
    let (mut read, write) = c.split();
    let write = Out(Some(write));
    let (mut from_here, mut to_here) = here.split();
    let down = async {
        loop {
            match read.wait().await {
                Some(ChannelMsg::Data { data }) => to_here.write_all(&data).await?,
                Some(ChannelMsg::Eof) => to_here.shutdown().await?,
                Some(ChannelMsg::Close) => return Ok(()),
                Some(_) => {}
                // (cut off)
                None => return Err(std::io::ErrorKind::ConnectionReset.into()),
            }
        }
    };
    let up = async {
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let n = from_here.read(&mut buf).await?;
            if n == 0 {
                let _ = write.eof().await;
                // (what is still to come is waited for)
                return std::future::pending().await;
            }
            write.data_bytes(buf[..n].to_vec()).await.map_err(|_| std::io::Error::from(std::io::ErrorKind::ConnectionReset))?;
        }
    };
    let whole: std::io::Result<()> = tokio::select! {
        biased;
        r = down => r,
        r = up => r,
        () = live.lost() => Err(std::io::ErrorKind::ConnectionReset.into()),
    };
    // (cut off: not an end that could be taken for the end of what was sent)
    if whole.is_err() {
        let _ = here.set_zero_linger();
    }
}

// ---------------------------------------------------------------- when the app has slept

fn standing() -> Vec<Using> {
    lock(&LOGINS).iter().filter_map(|l| l.standing()).collect()
}

/// Has every tunnel listen anew that `which` says.
fn anew(which: impl Fn(u16) -> bool) {
    let asked: Vec<_> = lock(&TUNNELS)
        .iter()
        .filter(|(port, _)| which(*port))
        .filter_map(|(_, t)| {
            let (tx, rx) = std::sync::mpsc::channel();
            t.upgrade()?.send(Ask::Anew(tx)).ok()?;
            Some(rx)
        })
        .collect();
    for rx in asked {
        let _ = rx.recv_timeout(Duration::from_secs(2));
    }
}

/// Drops every login at once, and has the tunnels listen anew: the app was asleep, and its sockets may be dead with nobody to say so.
/// What needs a login makes one; what was under way fails now instead of in a while.
pub fn reset() {
    RESETS.send_modify(|n| *n += 1);
    standing().iter().for_each(|l| l.end());
    anew(|_| true);
}

/// Asks each login whether it is there: one that does not answer within `limit` is dropped, and a tunnel that takes no connections any
/// more listens anew. True: nothing was amiss.
pub fn alive(limit: Duration) -> bool {
    let ports: Vec<u16> = lock(&TUNNELS).iter().filter(|(_, t)| t.upgrade().is_some()).map(|(p, _)| *p).collect();
    let (well, deaf) = runtime().block_on(async {
        let mut asks = JoinSet::new();
        for l in standing() {
            asks.spawn(async move {
                let there = timeout(limit, l.ssh.send_ping()).await.is_ok() && l.up();
                if !there {
                    l.end();
                }
                there
            });
        }
        let mut deaf = Vec::new();
        for p in ports {
            if !matches!(timeout(limit, TcpStream::connect(("127.0.0.1", p))).await, Ok(Ok(_))) {
                deaf.push(p);
            }
        }
        (asks.join_all().await.into_iter().all(|x| x), deaf)
    });
    anew(|p| deaf.contains(&p));
    well && deaf.is_empty()
}

#[cfg(test)]
mod tests;
