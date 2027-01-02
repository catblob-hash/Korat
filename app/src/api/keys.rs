//! The providers' keys, one per provider id, in the system's credential store: the login keychain on macOS, the
//! Credential Manager on Windows, the Secret Service (through `secret-tool`) elsewhere. Tests and demo scenes keep
//! theirs in memory. These calls can wait for the user (a keychain that is locked): not for the UI thread.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// What the keys are filed under.
#[cfg_attr(test, allow(dead_code))]
const SERVICE: &str = "dev.mewrk.korat";

static IN_MEMORY: AtomicBool = AtomicBool::new(cfg!(test));

fn memory() -> &'static Mutex<HashMap<String, String>> {
    static KEYS: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    KEYS.get_or_init(Mutex::default)
}

/// From here on nothing is read from or written to the system's store.
pub fn keep_in_memory() {
    IN_MEMORY.store(true, Ordering::Relaxed);
}

/// A provider's key (None: none is stored).
pub fn get(id: &str) -> Result<Option<String>, String> {
    if IN_MEMORY.load(Ordering::Relaxed) {
        return Ok(memory().lock().unwrap_or_else(|p| p.into_inner()).get(id).cloned());
    }
    store::get(id)
}

/// Stores a provider's key (empty: removes it).
pub fn set(id: &str, key: &str) -> Result<(), String> {
    if IN_MEMORY.load(Ordering::Relaxed) {
        let mut m = memory().lock().unwrap_or_else(|p| p.into_inner());
        if key.is_empty() {
            m.remove(id);
        } else {
            m.insert(id.to_owned(), key.to_owned());
        }
        return Ok(());
    }
    store::set(id, key)
}

#[cfg(any(all(target_os = "macos", not(feature = "web")), target_os = "ios"))]
mod store {
    use super::SERVICE;
    use security_framework::passwords::{delete_generic_password, get_generic_password, set_generic_password};

    /// errSecItemNotFound
    const NONE: i32 = -25300;

    pub fn get(id: &str) -> Result<Option<String>, String> {
        match get_generic_password(SERVICE, id) {
            Ok(bytes) => Ok(String::from_utf8(bytes).ok()),
            Err(e) if e.code() == NONE => Ok(None),
            Err(e) => Err(format!("钥匙串：{e}")),
        }
    }

    pub fn set(id: &str, key: &str) -> Result<(), String> {
        let r = if key.is_empty() { delete_generic_password(SERVICE, id) } else { set_generic_password(SERVICE, id, key.as_bytes()) };
        match r {
            Err(e) if e.code() != NONE => Err(format!("钥匙串：{e}")),
            _ => Ok(()),
        }
    }
}

#[cfg(all(windows, not(feature = "web")))]
mod store {
    use super::SERVICE;

    pub fn get(id: &str) -> Result<Option<String>, String> {
        crate::win::credential(&format!("{SERVICE}/{id}")).map(|k| k.and_then(|b| String::from_utf8(b).ok())).map_err(|e| format!("凭据管理器：{e}"))
    }

    pub fn set(id: &str, key: &str) -> Result<(), String> {
        crate::win::set_credential(&format!("{SERVICE}/{id}"), key.as_bytes()).map_err(|e| format!("凭据管理器：{e}"))
    }
}

/// `korat-web`: a rented machine has no keychain, so they are in a file of the data folder that nobody else on it may read (`KEYS`; the page
/// reads and writes it as the rest of its disk).
#[cfg(feature = "web")]
mod store {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    /// (one change at a time)
    static ONE: Mutex<()> = Mutex::new(());

    fn all() -> Result<BTreeMap<String, String>, String> {
        match std::fs::read(crate::app::data_dir().join(super::KEYS)) {
            Ok(b) => serde_json::from_slice(&b).map_err(|e| format!("{}：{e}", super::KEYS)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(e) => Err(format!("{}：{e}", super::KEYS)),
        }
    }

    pub fn get(id: &str) -> Result<Option<String>, String> {
        all().map(|mut a| a.remove(id))
    }

    pub fn set(id: &str, key: &str) -> Result<(), String> {
        let _one = ONE.lock().unwrap_or_else(|p| p.into_inner());
        let mut a = all()?;
        if key.is_empty() { drop(a.remove(id)) } else { drop(a.insert(id.to_owned(), key.to_owned())) }
        let bytes = serde_json::to_vec_pretty(&a).map_err(|e| e.to_string())?;
        let path = crate::app::data_dir().join(super::KEYS);
        // (another name on the way would be another file's rights)
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let _ = std::fs::OpenOptions::new().write(true).create(true).truncate(false).mode(0o600).open(&path);
        }
        std::fs::write(path, bytes).map_err(|e| format!("{}：{e}", super::KEYS))
    }
}

/// Where `korat-web` keeps them, in the data folder.
#[cfg(feature = "web")]
pub const KEYS: &str = "keys.json";

#[cfg(not(any(target_os = "macos", target_os = "ios", windows, feature = "web")))]
mod store {
    use super::SERVICE;
    use std::io::Write;
    use std::process::{Command, Stdio};

    fn tool(verb: &str) -> Command {
        let mut c = Command::new("secret-tool");
        c.arg(verb).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
        c
    }

    fn failed(e: std::io::Error) -> String {
        if e.kind() == std::io::ErrorKind::NotFound { "存密钥要用 secret-tool（libsecret-tools）".into() } else { e.to_string() }
    }

    pub fn get(id: &str) -> Result<Option<String>, String> {
        let out = tool("lookup").args(["service", SERVICE, "provider", id]).stdout(Stdio::piped()).output().map_err(failed)?;
        let said = String::from_utf8_lossy(&out.stderr);
        // (nothing found: it leaves with 1 and says nothing)
        if !out.status.success() && !said.trim().is_empty() {
            return Err(said.trim().to_owned());
        }
        Ok(String::from_utf8(out.stdout).ok().map(|k| k.trim_end_matches('\n').to_owned()).filter(|k| !k.is_empty()))
    }

    pub fn set(id: &str, key: &str) -> Result<(), String> {
        if key.is_empty() {
            tool("clear").args(["service", SERVICE, "provider", id]).output().map_err(failed)?;
            return Ok(());
        }
        // (by its input: a command line can be read by every process)
        let mut child = tool("store").args(["--label", "Korat", "service", SERVICE, "provider", id]).stdin(Stdio::piped()).spawn().map_err(failed)?;
        if let Some(mut to) = child.stdin.take() {
            to.write_all(key.as_bytes()).map_err(|e| e.to_string())?;
        }
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if out.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&out.stderr).trim().to_owned()) }
    }
}

#[cfg(test)]
mod tests {
    /// Puts a made-up key into the real store and takes it out again; only when asked for:
    /// `cargo test -- --ignored credential_store`.
    #[test]
    #[ignore]
    fn the_credential_store_round_trips() {
        let id = format!("test-{:016x}", fastrand::u64(..));
        assert_eq!(super::store::get(&id), Ok(None));
        super::store::set(&id, "made-up").unwrap();
        assert_eq!(super::store::get(&id), Ok(Some("made-up".into())));
        super::store::set(&id, "changed").unwrap();
        assert_eq!(super::store::get(&id), Ok(Some("changed".into())));
        super::store::set(&id, "").unwrap();
        assert_eq!(super::store::get(&id), Ok(None));
        super::store::set(&id, "").unwrap();
    }
}
