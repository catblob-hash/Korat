//! Who is let in. The address of a rented machine is open to whoever has it, and what is behind it reads and writes files, so a Korat has
//! an owner: the first browser that comes. It is told apart by a cookie; the server keeps only what the cookie hashes to
//! (`web-owner.json` in the data folder). One more browser gets in with a link from the machine's own terminal (`korat-web key`).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::http::Request;

const FILE: &str = "web-owner.json";
/// How long a link of [`new_key`] is good for, in seconds.
const GOOD_FOR: u64 = 3600;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Known {
    /// What its cookie is called with: a browser has one jar for all the ports of a machine, and `localhost` may be several of them.
    id: String,
    /// What the cookies of the browsers let in hash to.
    browsers: Vec<String>,
    /// What the links not used yet hash to, and until when they are good.
    keys: Vec<(String, u64)>,
}

fn hash(secret: &str) -> String {
    Sha256::digest(secret.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

fn secret() -> Result<String, String> {
    let mut b = [0u8; 24];
    getrandom::fill(&mut b).map_err(|e| e.to_string())?;
    Ok(b.iter().map(|b| format!("{b:02x}")).collect())
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn read(data: &Path) -> Result<Known, String> {
    match std::fs::read(data.join(FILE)) {
        Ok(b) => serde_json::from_slice(&b).map_err(|e| format!("{FILE}: {e}")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Known::default()),
        Err(e) => Err(format!("{FILE}: {e}")),
    }
}

fn write(data: &Path, k: &Known) -> Result<(), String> {
    let part = data.join(format!("{FILE}.part"));
    let bytes = serde_json::to_vec_pretty(k).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let _ = std::fs::remove_file(&part);
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&part).map_err(|e| e.to_string())?;
        std::io::Write::write_all(&mut f, &bytes).map_err(|e| e.to_string())?;
    }
    #[cfg(not(unix))]
    std::fs::write(&part, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&part, data.join(FILE)).map_err(|e| e.to_string())
}

/// Whether a path is this file's: no page reads or writes it.
pub fn is_its(data: &Path, path: &Path) -> bool {
    path.parent() == Some(data) && path.file_name().is_some_and(|n| n.to_string_lossy().starts_with(FILE))
}

/// What to put after the page's address to let one more browser in, once.
pub fn new_key(data: &Path) -> Result<String, String> {
    let mut k = read(data)?;
    let key = secret()?;
    k.keys.retain(|(_, until)| *until > now());
    k.keys.push((hash(&key), now() + GOOD_FOR));
    write(data, &k)?;
    Ok(format!("open the page with this after its address, within an hour:  /?key={key}"))
}

pub fn reset(data: &Path) -> Result<(), String> {
    write(data, &Known { id: read(data).unwrap_or_default().id, ..Known::default() })
}

pub struct Door {
    data: PathBuf,
    open: bool,
    cookie: String,
    /// (one at a time: two that come at once are not both the first)
    one: Mutex<()>,
}

impl Door {
    pub fn new(data: &Path, open: bool) -> Self {
        let mut k = read(data).unwrap_or_default();
        if k.id.is_empty() && !open {
            k.id = secret().map(|s| s[..8].to_owned()).unwrap_or_default();
            if let Err(e) = write(data, &k) {
                eprintln!("{FILE}: {e}");
            }
        }
        Self { data: data.to_owned(), open, cookie: format!("korat-{}", k.id), one: Mutex::new(()) }
    }

    pub fn lets(&self, r: &Request) -> bool {
        self.open || r.cookie(&self.cookie).is_some_and(|c| read(&self.data).is_ok_and(|k| k.browsers.contains(&hash(c))))
    }

    /// A browser comes, perhaps with a key: the cookie it is to have (`None`: it has one, or needs none).
    pub fn enter(&self, r: &Request, key: &str) -> Result<Option<String>, String> {
        let _one = self.one.lock().unwrap_or_else(|p| p.into_inner());
        if self.lets(r) {
            return Ok(None);
        }
        let mut k = read(&self.data)?;
        let at = k.keys.iter().position(|(h, until)| !key.is_empty() && *h == hash(key) && *until > now());
        if !k.browsers.is_empty() && at.is_none() {
            return Err("this Korat has an owner".into());
        }
        if let Some(i) = at {
            k.keys.remove(i);
        }
        let own = secret()?;
        k.browsers.push(hash(&own));
        write(&self.data, &k)?;
        // (over https, where the page says that is how it was opened)
        let safe = r.header("origin").is_some_and(|o| o.starts_with("https://"));
        Ok(Some(format!("{}={own}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000{}", self.cookie, if safe { "; Secure" } else { "" })))
    }
}
