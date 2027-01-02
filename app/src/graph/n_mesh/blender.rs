//! Models into the Blender that is open on this computer (`integrations/blender`, `inbox.py` is the other side). Each Blender with the add-on has a
//! folder in `~/.korat/blender` and touches its `alive` every second or so. What it is to take lies there as `<n>.json` beside its files; how that went
//! it writes into `<n>.state`. No address, no port: files of the same user's.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Value, json};

/// Older than this, `alive` is of a Blender that is gone, or held up by something long.
const FRESH: Duration = Duration::from_secs(8);
/// How long it may take to look into its folder, and to read in what is there.
const LOOKS: Duration = Duration::from_secs(10);
const READS: Duration = Duration::from_secs(180);

fn boxes() -> Option<PathBuf> {
    // (`KORAT_BLENDER_DIR`: another place, for tests; the add-on goes by it too)
    std::env::var_os("KORAT_BLENDER_DIR").map(PathBuf::from).or_else(|| Some(std::env::home_dir()?.join(".korat").join("blender")))
}

/// The Blender that was opened last, and what it says of itself.
fn open(boxes: &Path, now: SystemTime) -> Option<(PathBuf, Value)> {
    let of = |dir: PathBuf| {
        let at = dir.join("alive");
        let seen = std::fs::metadata(&at).ok()?.modified().ok()?;
        // (a clock that was put back: seen just now)
        let fresh = now.duration_since(seen).map_or(true, |d| d < FRESH);
        let v: Value = serde_json::from_slice(&std::fs::read(&at).ok()?).ok()?;
        fresh.then_some((dir, v))
    };
    let all = std::fs::read_dir(boxes).ok()?.flatten().filter_map(|e| of(e.path()));
    all.max_by(|a, b| a.1["since"].as_f64().unwrap_or(0.0).total_cmp(&b.1["since"].as_f64().unwrap_or(0.0)))
}

/// Hands files over and waits until they are in the scene: what is to be said of it.
pub fn send(files: &[PathBuf], name: &str) -> Result<String, String> {
    send_to(&boxes().ok_or("没有主文件夹")?, files, name, LOOKS, READS)
}

fn send_to(boxes: &Path, files: &[PathBuf], name: &str, looks: Duration, reads: Duration) -> Result<String, String> {
    let (dir, who) = open(boxes, SystemTime::now()).ok_or("这台电脑上没有开着的 Blender，或者它没装 Korat 插件")?;
    let n = format!("{:016x}", fastrand::u64(..));
    let bad = |e: std::io::Error| format!("交不给 Blender：{e}");
    let mut list = Vec::new();
    for (k, f) in files.iter().enumerate() {
        // (its own copy: the one here goes when Korat is started again)
        let to = dir.join(format!("{n}-{k}.{}", f.extension().and_then(|e| e.to_str()).unwrap_or("glb")));
        std::fs::hard_link(f, &to).or_else(|_| std::fs::copy(f, &to).map(|_| ())).map_err(bad)?;
        list.push(json!({"path": to.to_string_lossy(), "kind": "mesh"}));
    }
    let (part, ticket, state) = (dir.join(format!("{n}.part")), dir.join(format!("{n}.json")), dir.join(format!("{n}.state")));
    std::fs::write(&part, json!({"name": name, "files": list}).to_string()).and_then(|()| std::fs::rename(&part, &ticket)).map_err(bad)?;
    let took_back = || {
        let _ = std::fs::remove_file(&ticket);
        let _ = std::fs::remove_file(&state);
        list.iter().filter_map(|f| f["path"].as_str()).for_each(|f| drop(std::fs::remove_file(f)));
    };
    let blender = format!("Blender {}", who["blender"].as_str().unwrap_or(""));
    let began = Instant::now();
    loop {
        let s: Value = std::fs::read(&state).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        match s["state"].as_str() {
            Some("done") => {
                took_back();
                let names: Vec<&str> = s["names"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                return Ok(format!("放进了 {blender}：{}", names.join("、")));
            }
            Some("failed") => {
                took_back();
                return Err(format!("{blender} 读不进来：{}", s["why"].as_str().unwrap_or("")));
            }
            // (it is Blender's from now on, whenever it gets to it)
            Some("waiting") => return Ok(format!("{blender} 不在物体模式：回到物体模式就会放进去")),
            Some(_) if began.elapsed() > reads => return Ok(format!("{blender} 还在读")),
            None if began.elapsed() > looks => {
                took_back();
                return Err(format!("{blender} 没有回应"));
            }
            _ => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Blender that is open takes what is there; one that is gone, busy or cannot read it is told of.
    #[test]
    fn what_blender_says_is_what_is_said() {
        let root = std::env::temp_dir().join(format!("korat-boxes-{}-{}", std::process::id(), fastrand::u64(..)));
        let file = root.join("a.glb");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&file, b"glTF").unwrap();
        let boxes = root.join("boxes");
        let short = Duration::from_millis(300);
        let send = |looks: Duration| send_to(&boxes, std::slice::from_ref(&file), "cat", looks, short);
        assert!(send(short).unwrap_err().contains("没有开着的 Blender"));
        let blender = |name: &str, since: f64| {
            std::fs::create_dir_all(boxes.join(name)).unwrap();
            std::fs::write(boxes.join(name).join("alive"), json!({"blender": name, "since": since}).to_string()).unwrap();
        };
        blender("4.2", 1.0);
        blender("5.3", 2.0);
        // (nobody looks: what was put there is taken back)
        assert!(send(short).unwrap_err().contains("5.3 没有回应"));
        assert_eq!(std::fs::read_dir(boxes.join("5.3")).unwrap().count(), 1);
        for (says, ok, what) in [(json!({"state": "done", "names": ["cat"]}), true, "cat"), (json!({"state": "failed", "why": "no mesh"}), false, "no mesh"), (json!({"state": "waiting"}), true, "物体模式"), (json!({"state": "reading"}), true, "还在读")] {
            let dir = boxes.join("5.3");
            let answers = std::thread::spawn(move || {
                loop {
                    let ticket = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|e| e == "json"));
                    if let Some(t) = ticket {
                        let v: Value = serde_json::from_slice(&std::fs::read(&t).unwrap()).unwrap();
                        assert!(v["name"] == "cat" && std::fs::read(v["files"][0]["path"].as_str().unwrap()).unwrap() == b"glTF");
                        std::fs::write(t.with_extension("state"), says.to_string()).unwrap();
                        let _ = std::fs::remove_file(t);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            });
            let said = send(Duration::from_secs(5));
            answers.join().unwrap();
            assert!(said.is_ok() == ok && said.as_ref().unwrap_or_else(|e| e).contains(what), "{said:?}");
        }
        let _ = std::fs::remove_dir_all(root);
    }
}
