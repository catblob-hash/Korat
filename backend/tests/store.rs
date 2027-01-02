//! A backend while it runs, and what its manager does to it (backend/src/store.rs): plugins installed, updated, switched off and removed; model files
//! fetched. The program itself, asked over its interface; the index and the sites are a server here.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[path = "../src/store/get/served.rs"]
mod served;

const PROGRAM: &str = env!("CARGO_BIN_EXE_korat-serve");

/// A module that only says what it is.
fn wasm(says: &Value) -> Vec<u8> {
    let body = says.to_string();
    let leb = |mut n: usize| { let mut v = vec![]; loop { let b = (n & 0x7f) as u8; n >>= 7; if n == 0 { v.push(b); return v } v.push(b | 0x80) } };
    let name = b"korat.plugin";
    let inner = [&[name.len() as u8], &name[..], body.as_bytes()].concat();
    [b"\0asm\x01\0\0\0\0", &leb(inner.len())[..], &inner].concat()
}

fn film(version: &str, more: Value) -> Vec<u8> {
    let mut says = json!({"name": "film", "version": version, "nodes": [{"key": "grain", "title": format!("Grain {version}"), "in": [{"key": "image", "type": "image"}], "out": [{"key": "image", "type": "image"}]}]});
    for (k, v) in more.as_object().into_iter().flatten() {
        says[k] = v.clone();
    }
    wasm(&says)
}

struct Rig {
    dir: PathBuf,
    child: Child,
    port: u16,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("korat-store-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_named_instance_without_an_engine_owns_its_plugins() {
    let dir = folder("named");
    let name = format!("cpu-{}", std::process::id());
    let run = |words: &[&str]| {
        let out = Command::new(PROGRAM).args(words).env("KORAT_HOME", &dir).env("XDG_RUNTIME_DIR", &dir).output().unwrap();
        assert!(out.status.success(), "{words:?}: {}", String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    assert_eq!(run(&["new", &name, "--no-engine"])["no_engine"], true);
    let folder = dir.join("plugins").join(&name);
    let empty = run(&["plugins", &name]);
    assert_eq!(empty["folder"], json!(folder));
    assert_eq!(empty["plugins"], json!([]));
    std::fs::write(folder.join("film.wasm"), film("1.0.0", Value::Null)).unwrap();
    assert_eq!(run(&["plugins", &name])["plugins"][0]["name"], "film");
    let other = run(&["plugins", &name, "--plugins-directory=other"]);
    assert_eq!(other["folder"], json!(dir.join("instances/other")));
    assert_eq!(other["plugins"], json!([]));
    run(&["rm", &name]);
    assert!(!folder.exists());
    std::fs::remove_dir_all(dir).unwrap();
}

impl Rig {
    /// A foreground backend without an engine.
    fn bare(name: &str, index: &str) -> Rig {
        let dir = folder(name);
        let mut child = Command::new(PROGRAM).arg("bare").env("KORAT_HOME", &dir).env("XDG_RUNTIME_DIR", &dir).arg("--plugins-directory").arg(dir.join("plugins")).env("KORAT_PLUGINS_INDEX", index).env("KORAT_DEV_SITES", index.rsplit_once('/').map_or("", |b| b.0)).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let port = serde_json::from_str::<Value>(&line).unwrap()["port"].as_u64().unwrap() as u16;
        Rig { dir, child, port }
    }

    fn ask(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        let mut c = std::net::TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        let body = if body.is_null() { String::new() } else { body.to_string() };
        write!(c, "{method} {path} HTTP/1.1\r\nhost: 127.0.0.1:{}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", self.port, body.len()).unwrap();
        let mut all = Vec::new();
        c.read_to_end(&mut all).unwrap();
        let at = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&all[..at]).to_lowercase();
        let mut text = all[at + 4..].to_vec();
        if head.contains("transfer-encoding: chunked") {
            let (mut out, mut rest) = (vec![], &text[..]);
            while let Some(n) = rest.windows(2).position(|w| w == b"\r\n") {
                let len = usize::from_str_radix(std::str::from_utf8(&rest[..n]).unwrap().trim(), 16).unwrap();
                if len == 0 { break }
                out.extend(&rest[n + 2..n + 2 + len]);
                rest = &rest[n + 4 + len..];
            }
            text = out;
        }
        (head.split(' ').nth(1).unwrap().parse().unwrap(), serde_json::from_slice(&text).unwrap_or(Value::Null))
    }

    fn get(&self, path: &str) -> Value {
        self.ask("GET", path, Value::Null).1
    }

    fn tasks(&self) -> Vec<Value> {
        self.get("/studio/downloads")["tasks"].as_array().unwrap().clone()
    }

    /// Waits for a task until it is as `is` says.
    fn until(&self, id: &Value, is: impl Fn(&Value) -> bool) -> Value {
        let t0 = Instant::now();
        loop {
            let t = self.tasks().into_iter().find(|t| t["id"] == *id).unwrap();
            if is(&t) {
                return t;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "{t}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn over(&self, id: &Value) -> Value {
        self.until(id, |t| ["done", "failed", "stopped"].contains(&t["state"].as_str().unwrap()))
    }

    /// Does something with a plugin: how it ended.
    fn does(&self, what: &str, name: &str) -> Value {
        let (status, t) = self.ask("POST", "/studio/plugins", json!({"do": what, "name": name}));
        assert_eq!(status, 202, "{t}");
        self.over(&t["id"])
    }

    /// The titles of the plugins' nodes, and the library's id.
    fn nodes(&self) -> (Vec<String>, String) {
        let l = self.get("/studio/nodes");
        (l["nodes"].as_array().unwrap().iter().filter(|n| n["key"].as_str().unwrap().contains('.')).map(|n| n["title"].as_str().unwrap().to_owned()).collect(), l["id"].as_str().unwrap().to_owned())
    }
}

fn sha(b: &[u8]) -> String {
    korat_plugin_host::id_of(b)
}

fn index(versions: Value) -> Vec<u8> {
    json!({"schema": 2, "plugins": [{"name": "film", "title": "Film", "author": "somebody", "licence": "MIT", "official": true, "versions": versions}]}).to_string().into_bytes()
}

fn version(v: &str, file: &[u8]) -> Value {
    json!({"version": v, "file": format!("film-{v}.wasm"), "sha256": sha(file), "bytes": file.len(), "api": 6, "sites": [], "date": "2026-12-31", "channel": "stable"})
}

#[test]
fn plugins_come_and_go_while_it_runs() {
    let (one, two) = (film("1.0.0", json!({})), film("1.1.0", json!({"models": [{"name": "grain.safetensors", "folder": "plugin_models", "bytes": 3, "sha256": "0".repeat(64)}]})));
    let s = served::start(vec![("/plugins.json", 200, String::new(), index(json!([version("1.0.0", &one)]))), ("/film-1.0.0.wasm", 200, String::new(), one.clone()), ("/film-1.1.0.wasm", 200, String::new(), two.clone())]);
    let r = Rig::bare("bare", &format!("{}/plugins.json", s.at));
    let dir = r.dir.join("plugins");
    let (none, bare) = r.nodes();
    assert!(none.is_empty() && r.get("/studio/plugins")["plugins"] == json!([]));
    assert_eq!(r.get("/studio/plugins/index")["plugins"][0]["version"], "1.0.0");
    // (installed: its nodes are there, and the library is another)
    assert_eq!(r.does("install", "film")["state"], "done");
    let (nodes, with) = r.nodes();
    assert_eq!((nodes, with != bare), (vec!["Grain 1.0.0".to_owned()], true));
    assert_eq!((r.get("/studio/info")["nodes"].as_str(), r.get("/studio/downloads")["nodes"].as_str()), (Some(with.as_str()), Some(with.as_str())));
    let l = r.get("/studio/plugins");
    assert_eq!((&l["plugins"][0]["name"], &l["plugins"][0]["enabled"], &l["plugins"][0]["nodes"], &l["wrong"]), (&json!("film"), &json!(true), &json!(["film.grain"]), &json!([])));
    assert_eq!(r.ask("GET", &format!("/studio/plugins/{}", sha(&one)), Value::Null).0, 200);
    assert_eq!(l["plugins"][0]["node_details"], json!([{"key":"film.grain", "title":"Grain 1.0.0"}]));
    // (what it has of its own)
    std::fs::create_dir_all(dir.join("film")).unwrap();
    std::fs::write(dir.join("film/kept"), b"mine").unwrap();
    // switched off, on, and again another one's library
    assert_eq!(r.does("disable", "film")["state"], "done");
    assert_eq!(r.nodes(), (vec![], bare.clone()));
    assert!(dir.join("disabled/film.wasm").is_file() && r.get("/studio/plugins")["plugins"][0]["enabled"] == false);
    assert_eq!(r.get("/studio/plugins")["plugins"][0]["node_details"], json!([{"key":"film.grain", "title":"Grain 1.0.0"}]));
    assert_eq!(r.does("enable", "film")["state"], "done");
    assert_eq!(r.nodes().1, with);
    // a file by hand counts from when somebody looks
    std::fs::write(dir.join("other.wasm"), wasm(&json!({"name": "other", "version": "1", "nodes": [{"key": "x", "title": "X", "out": [{"key": "t", "type": "text"}]}]}))).unwrap();
    std::fs::write(dir.join("broken.wasm"), b"MZ").unwrap();
    let l = r.get("/studio/plugins");
    assert_eq!((l["plugins"].as_array().unwrap().len(), &l["wrong"][0]["file"], r.nodes().0.len()), (2, &json!("broken.wasm"), 2));
    assert_eq!((r.does("remove", "broken.wasm")["state"].as_str(), r.does("remove", "other")["state"].as_str()), (Some("done"), Some("done")));
    // The module parses, but its node has no title. It can still be removed by file name.
    std::fs::write(dir.join("invalid.wasm"), wasm(&json!({"name":"bad","nodes":[{"key":"a"}]}))).unwrap();
    let bad = r.get("/studio/plugins");
    assert_eq!(bad["plugins"].as_array().unwrap().len(), 1);
    assert_eq!(bad["wrong"][0]["file"], "invalid.wasm");
    assert!(bad["wrong"][0]["why"].as_str().unwrap().contains("title"));
    assert_eq!(r.does("remove", "invalid.wasm")["state"], "done");
    assert!(!dir.join("invalid.wasm").exists());
    // removed: with what it had
    assert_eq!(r.does("remove", "film")["state"], "done");
    assert!(r.nodes() == (vec![], bare) && !dir.join("film").exists());
    // what cannot be
    for (what, name) in [("eat", "film"), ("install", "../film"), ("remove", "../film.wasm"), ("install", "")] {
        assert_eq!(r.ask("POST", "/studio/plugins", json!({"do": what, "name": name})).0, 400, "{what} {name}");
    }
    assert!(r.does("install", "nobody")["error"].as_str().unwrap().contains("no plugin nobody") && r.does("enable", "film")["state"] == "failed");
}

/// What a file is that is not what the index says of it: refused, and the version that was there stays.
#[test]
fn a_file_is_what_the_index_says() {
    let one = film("1.0.0", json!({}));
    let asks = film("1.0.0", json!({"nodes": [{"key": "find", "title": "Find", "options": [{"key": "q", "kind": "text"}], "out": [{"key": "t", "type": "text"}], "run": {"plugin": "find", "net": ["https://evil.com/x"]}}]}));
    let broken = film("1.0.0", json!({"nodes": [{"key": "x"}]}));
    let named = |file: &[u8], says: &str| { let mut v = version(says, file); v["file"] = json!("f.wasm"); v };
    let mut other = named(&one, "1.0.0");
    other["sha256"] = json!("0".repeat(64));
    let mut told = named(&asks, "1.0.0");
    told["sites"] = json!(["https://evil.com/x"]);
    for (k, (v, file, why)) in [(other, &one, "SHA-256"), (named(&one, "2.0.0"), &one, "not film 2.0.0"), (named(&asks, "1.0.0"), &asks, "https://evil.com/x"), (named(&broken, "1.0.0"), &broken, "no title"), (told, &asks, ""), (named(&one, "1.0.0"), &one, "")].into_iter().enumerate() {
        let s = served::start(vec![("/plugins.json", 200, String::new(), index(json!([v]))), ("/f.wasm", 200, String::new(), file.clone())]);
        let r = Rig::bare(&format!("says-{k}"), &format!("{}/plugins.json", s.at));
        let end = r.does("install", "film");
        assert_eq!((end["state"].as_str().unwrap(), r.nodes().0.len()), if why.is_empty() { ("done", 1) } else { ("failed", 0) }, "{end}");
        assert!(end["error"].as_str().unwrap_or("").contains(why), "{end}");
        assert_eq!(std::fs::read_dir(r.dir.join("plugins")).unwrap().count(), usize::from(why.is_empty()), "nothing is left lying");
    }
}

#[cfg(debug_assertions)]
#[test]
fn mirrors_are_versioned_and_verified_before_replacing_a_plugin() {
    let one = film("1.0.0", json!({}));
    let two = film("1.1.0", json!({}));
    let mut initial = version("1.0.0", &one);
    initial["sources"] = json!([{"platform":"codeberg","repo":"who/film","tag":"v1"},{"platform":"github","repo":"who/film","tag":"v1"}]);
    let mut update = version("1.1.0", &two);
    update["sources"] = json!([{"platform":"codeberg","repo":"who/film","tag":"v2"}]);
    let first = "/codeberg.org/who/film/releases/download/v1/film-1.0.0.wasm";
    let second = "/github.com/who/film/releases/download/v1/film-1.0.0.wasm";
    let third = "/codeberg.org/who/film/releases/download/v2/film-1.1.0.wasm";
    let s = served::start(vec![
        ("/plugins.json",200,String::new(),index(json!([initial]))),
        (first,200,String::new(),vec![0; one.len()]),
        (second,200,String::new(),one.clone()),
        (third,200,String::new(),vec![0; two.len()]),
    ]);
    let r = Rig::bare("versioned", &format!("{}/plugins.json", s.at));
    let (status, t) = r.ask("POST", "/studio/plugins", json!({"do":"install","name":"film","source":"codeberg"}));
    assert_eq!(status,202);
    assert_eq!(r.over(&t["id"])["state"],"done");
    let requests = s.asked.lock().unwrap().clone();
    assert!(requests.ends_with(&[(first.into(),0),(second.into(),0)]), "{requests:?}");
    let before = requests.len();
    assert_eq!(r.does("install", "film")["state"], "done");
    assert_eq!(&s.asked.lock().unwrap()[before..], &[(second.into(),0)]);
    assert_eq!(r.get("/studio/plugins/updates"), json!({"updates":[]}));
    s.has.lock().unwrap()[0].3 = index(json!([initial, update]));
    let run = |words: &[&str]| Command::new(PROGRAM).args(["plugins","--plugins-directory"]).arg(r.dir.join("plugins"))
        .args(words).env("KORAT_PLUGINS_INDEX",format!("{}/plugins.json",s.at)).env("KORAT_DEV_SITES",&s.at).output().unwrap();
    assert!(!run(&["update","film"]).status.success());
    assert_eq!(std::fs::read(r.dir.join("plugins/film.wasm")).unwrap(), one);
    s.has.lock().unwrap()[3].3 = two.clone();
    let result = run(&["update","--source=github"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert_eq!(std::fs::read(r.dir.join("plugins/film.wasm")).unwrap(), two);
    assert_eq!(s.asked.lock().unwrap().last().unwrap().0, third);
}

/// The version picker must pin the file, mirrors and node names together.
/// A rejected choice never changes the current installation.
#[cfg(debug_assertions)]
#[test]
fn a_version_can_be_chosen_and_rolled_back() {
    let one = film("1.0.0", json!({"words": {"en":{"Grain 1.0.0":"Film Grain"}}}));
    let two = film("2.0.0", json!({}));
    let mut old = version("1.0.0", &one);
    old["sources"] = json!([{"platform":"github","repo":"who/film","tag":"v1"},{"platform":"codeberg","repo":"who/film","tag":"v1"}]);
    old["nodes"] = json!([{"key":"film.grain", "title":"Film Grain", "en":"Film Grain"}]);
    old["sites"] = json!(["https://example.org/demo"]);
    let mut new = version("2.0.0", &two);
    new["sources"] = json!([{"platform":"codeberg","repo":"who/film","tag":"v2"}]);
    new["nodes"] = json!([{"key":"film.grain", "title":"Grain 2.0.0"}]);
    let mut withdrawn = version("3.0.0", &two);
    withdrawn["channel"] = json!("withdrawn");
    let mut future = version("4.0.0", &two);
    future["api"] = json!(999);
    let mut catalogue: Value = serde_json::from_slice(&index(json!([old, new, withdrawn, future, version("5.0.0", &two)]))).unwrap();
    catalogue["plugins"][0]["blocked"] = json!(["5.0.0"]);
    let first = "/github.com/who/film/releases/download/v1/film-1.0.0.wasm";
    let preferred = "/codeberg.org/who/film/releases/download/v1/film-1.0.0.wasm";
    let latest = "/codeberg.org/who/film/releases/download/v2/film-2.0.0.wasm";
    let s = served::start(vec![
        ("/plugins.json", 200, String::new(), catalogue.to_string().into_bytes()),
        (first, 200, String::new(), vec![0; one.len()]),
        (preferred, 200, String::new(), one.clone()),
        (latest, 200, String::new(), two.clone()),
    ]);
    let r = Rig::bare("pin", &format!("{}/plugins.json", s.at));
    let catalogue = r.get("/studio/plugins/index");
    let entry = &catalogue["plugins"][0];
    let versions = entry["versions"].as_array().unwrap();
    assert_eq!(versions.len(), 2);
    assert_eq!(entry["version"], "2.0.0");
    assert_eq!(entry["nodes"], new["nodes"]);
    assert_eq!(versions[0]["sources"], json!(["codeberg"]));
    assert_eq!(versions[1]["sources"], json!(["github", "codeberg"]));
    for field in ["version", "date", "channel", "bytes", "sha256", "nodes", "sites"] {
        assert_eq!(versions[0][field], new[field]);
        assert_eq!(versions[1][field], old[field]);
    }
    let installed = || std::fs::read(r.dir.join("plugins/film.wasm")).unwrap();
    assert_eq!(r.does("install", "film")["state"], "done");
    assert_eq!(installed(), two);
    let choose = |number: &str| {
        let (status, t) = r.ask("POST", "/studio/plugins", json!({"do":"install","name":"film","source":"codeberg","version":number}));
        assert_eq!(status, 202, "{t}");
        assert_eq!(t["version"], number);
        r.over(&t["id"])
    };
    assert_eq!(choose("1.0.0")["state"], "done");
    assert_eq!(s.asked.lock().unwrap().last().unwrap().0, preferred);
    assert_eq!(installed(), one);
    assert_eq!(r.get("/studio/plugins")["plugins"][0]["node_details"], old["nodes"]);
    assert_eq!(r.get("/studio/plugins/updates")["updates"][0]["newer"], "2.0.0");
    let before = s.asked.lock().unwrap().len();
    for bad in ["3.0.0", "4.0.0", "5.0.0", "9.0.0"] {
        assert_eq!(choose(bad)["state"], "failed");
    }
    for (action, version) in [("update", json!("1.0.0")), ("install", json!("1.0")), ("install", json!(1)), ("install", json!(""))] {
        assert_eq!(r.ask("POST", "/studio/plugins", json!({"do":action,"name":"film","version":version})).0, 400);
    }
    assert_eq!(s.asked.lock().unwrap().len(), before);
    assert_eq!(installed(), one);
    assert_eq!(r.does("update", "film")["state"], "done");
    assert_eq!(installed(), two);
    s.has.lock().unwrap()[2].3 = vec![0; one.len()];
    assert_eq!(choose("1.0.0")["state"], "failed");
    assert_eq!(installed(), two);
}

/// An English manager can display an older plugin without translating workflow nodes.
#[test]
fn english_manager_metadata_and_per_source_download_counts() {
    let file = film("1.0.0", json!({
        "title":"胶片", "about":"添加颗粒",
        "words":{"en":{"胶片":"Film","添加颗粒":"Add grain","胶片颗粒":"Film Grain"}},
        "nodes":[{"key":"grain","title":"胶片颗粒","out":[{"key":"image","type":"image"}]}]
    }));
    let mut release = version("1.0.0", &file);
    release["sources"] = json!([
        {"platform":"github","repo":"film/repo","tag":"v1","downloads":3},
        {"platform":"codeberg","repo":"film/repo","tag":"v1"},
        {"platform":"github","repo":"film/alt","tag":"v1","downloads":0}
    ]);
    release["nodes"] = json!([{"key":"film.grain","title":"胶片颗粒","en":"Film Grain"}]);
    let mut next = version("2.0.0", &film("2.0.0", json!({})));
    next["sources"] = json!([{"platform":"github","repo":"film/repo","tag":"v2","downloads":4}]);
    let mut doc: Value = serde_json::from_slice(&index(json!([release,next]))).unwrap();
    let p = &mut doc["plugins"][0];
    p["title"] = json!("胶片");
    p["about"] = json!("专业颗粒");
    p["words"] = json!({"en":{"胶片":"Film","专业颗粒":"Professional grain"}});
    p["readme"] = json!("legacy inline content");
    p["readme_sha256"] = json!(sha(b"# Film"));
    p["readme_bytes"] = json!(6);
    p["readme_url"] = json!("https://github.com/film/repo#readme");
    p["tags"] = json!(["image", "grain"]);
    p["stats_updated"] = json!("2027-01-01T00:00:00Z");
    let server = served::start(vec![("/plugins.json",200,String::new(),doc.to_string().into_bytes())]);
    let r = Rig::bare("english", &format!("{}/plugins.json", server.at));
    let folder = r.dir.join("plugins");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("film.wasm"), file).unwrap();
    let local = &r.get("/studio/plugins")["plugins"][0];
    assert_eq!(local["title"], "Film");
    assert_eq!(local["about"], "Add grain");
    assert_eq!(local["node_details"][0]["title"], "Film Grain");
    assert_eq!(r.nodes().0, ["胶片颗粒"]);
    assert!(server.asked.lock().unwrap().is_empty());
    let entry = &r.get("/studio/plugins/index")["plugins"][0];
    assert_eq!(entry["title"], "Film");
    assert_eq!(entry["about"], "Professional grain");
    assert_eq!(entry["official"], false);
    assert_eq!(entry["downloads"], 7);
    assert_eq!(entry["downloads_partial"], true);
    assert_eq!(entry["versions"][0]["downloads"], 4);
    assert_eq!(entry["versions"][0]["downloads_partial"], false);
    assert_eq!(entry["versions"][1]["downloads"], 3);
    assert_eq!(entry["versions"][1]["downloads_partial"], true);
    assert_eq!(entry["versions"][1]["nodes"][0]["title"], "Film Grain");
    assert_eq!(entry["versions"][1]["sources"], json!(["github","codeberg"]));
    assert_eq!(entry["repositories"], json!([
        {"platform":"github","repo":"film/repo","downloads":7,"downloads_partial":false},
        {"platform":"codeberg","repo":"film/repo","downloads_partial":true},
        {"platform":"github","repo":"film/alt","downloads":0,"downloads_partial":false}
    ]));
    let installed = &r.get("/studio/plugins")["plugins"][0];
    assert!(entry.get("readme").is_none() && installed.get("readme").is_none());
    assert_eq!(entry["readme_sha256"], sha(b"# Film"));
    for field in ["about","readme_sha256","readme_bytes","readme_url","tags","stats_updated","downloads","repositories"] {
        assert_eq!(installed[field],entry[field],"{field}");
    }
    assert_eq!(installed["node_details"], entry["versions"][1]["nodes"]);
    assert_eq!(r.nodes().0, ["胶片颗粒"]);
    assert_eq!(server.asked.lock().unwrap().len(), 1);
    assert_eq!(r.does("disable","film")["state"], "done");
    std::fs::write(folder.join("disabled/film.wasm"), film("1.0.0",json!({}))).unwrap();
    assert_eq!(r.does("enable","film")["state"], "failed");
    assert!(folder.join("disabled/film.wasm").exists() && !folder.join("film.wasm").exists());
}

#[test]
fn manual_enable_rechecks_plugin_compatibility_and_identity() {
    let r = Rig::bare("identity", "http://127.0.0.1:1/no-catalogue");
    let folder = r.dir.join("plugins/disabled");
    std::fs::create_dir_all(&folder).unwrap();
    for (name, fields) in [
        ("language",json!({"name":"language"})), ("pictures",json!({"name":"pictures","version":"2.0.0"})),
        ("picture-and-video",json!({"name":"picture-and-video","version":"1.0.1"})),
        ("language-models",json!({"name":"language-models","version":"1.0.0"})),
        ("kokoro",json!({"name":"kokoro","version":"1.0.1"})),
        ("kokoro-model-executor",json!({"name":"kokoro-model-executor","version":"1.0.1"})),
        ("copy",json!({"name":"copy","official":true})), ("future",json!({"name":"future","api":999})),
        ("unsupported",json!({"name":"unsupported","needs":{"network":999}})),
    ] {
        let file = folder.join(format!("{name}.wasm"));
        std::fs::write(&file, film("1.0.0",fields)).unwrap();
        let t = r.does("enable",name);
        assert_eq!(t["state"],"failed","{t}");
        assert!(file.is_file());
    }
    std::fs::write(r.dir.join("plugins/fake.wasm"),film("1.0.0",json!({"name":"language"}))).unwrap();
    let current = r.get("/studio/plugins");
    assert_eq!(current["wrong"][0]["file"], "fake.wasm");
    assert!(current["wrong"][0]["why"].as_str().unwrap().contains("SHA-256"));
    assert!(r.nodes().0.is_empty());
}

/// The same by the command line, for an instance that does not run: an index that is a file, with its files beside it.
#[test]
fn the_command_does_the_same() {
    let d = folder("command");
    let (one, two) = (film("1.0.0", json!({})), film("1.1.0", json!({})));
    std::fs::write(d.join("film-1.0.0.wasm"), &one).unwrap();
    std::fs::write(d.join("film-1.1.0.wasm"), &two).unwrap();
    let say = |v: Value| std::fs::write(d.join("index.json"), index(v)).unwrap();
    let run = |words: &[&str]| {
        let out = Command::new(PROGRAM).args(["plugins", "--plugins-directory"]).arg(d.join("p")).args(words).env("KORAT_PLUGINS_INDEX", d.join("index.json")).output().unwrap();
        (out.status.success(), serde_json::from_slice::<Value>(&out.stdout).unwrap_or(Value::Null), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let now = |v: &Value| v["plugins"].as_array().unwrap().iter().map(|p| (p["version"].as_str().unwrap().to_owned(), p["enabled"] == true)).collect::<Vec<_>>();
    say(json!([version("1.0.0", &one)]));
    assert_eq!(now(&run(&["install", "film"]).1), [("1.0.0".into(), true)]);
    say(json!([version("1.0.0", &one), version("1.1.0", &two)]));
    assert_eq!(run(&["index"]).1["plugins"][0]["version"], "1.1.0");
    assert_eq!(now(&run(&["disable", "film"]).1), [("1.0.0".into(), false)]);
    assert_eq!(now(&run(&["update", "film"]).1), [("1.1.0".into(), false)]);
    assert_eq!(now(&run(&["enable", "film"]).1), [("1.1.0".into(), true)]);
    assert_eq!(now(&run(&[]).1), [("1.1.0".into(), true)]);
    assert_eq!(now(&run(&["install", "--source=github", "--version=1.0.0", "film"]).1), [("1.0.0".into(), true)]);
    assert_eq!(now(&run(&["install", "--version=1.1.0", "--source=codeberg", "film"]).1), [("1.1.0".into(), true)]);
    for words in [
        &["install", "--version=9.0.0", "film"][..], &["install", "--version=", "film"],
        &["install", "--version=1.1.0", "--version=1.0.0", "film"], &["update", "--version=1.0.0", "film"]
    ] {
        assert!(!run(words).0, "{words:?}");
    }
    assert_eq!(std::fs::read(d.join("p/film.wasm")).unwrap(), two);
    let (ok, _, why) = run(&["install", "nobody"]);
    assert!(!ok && why.contains("no plugin nobody"), "{why}");
    assert_eq!(now(&run(&["remove", "film"]).1), []);
    let _ = std::fs::remove_dir_all(&d);
}

/// An instance with an engine (a stand-in, which nothing asks here): models come into its folders by the hash of the original, compressed, from the one account; what it does not hold does not come,
/// whatever is asked for.
#[cfg(all(feature = "engine", unix, debug_assertions))]
#[test]
fn models_come_by_their_hash() {
    use std::sync::atomic::Ordering::SeqCst;
    let (known, other) = ("ab".repeat(32), "cd".repeat(32));
    let b: Vec<u8> = (0..2_000_000usize).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8).collect();
    let held = json!({"repo": "loras", "file": "one.safetensors.korat", "bytes": b.len(), "sha256": sha(&b), "licence": "Research", "noncommercial": true});
    let index = json!({"schema": 1, "models": {&known: held, &other: {"repo": "../x", "file": "x.korat", "bytes": 1, "sha256": sha(&b), "licence": "MIT"}}}).to_string().into_bytes();
    let s = served::start(vec![("/huggingface.co/tests/index/resolve/main/models.json", 200, String::new(), index), ("/huggingface.co/tests/loras/resolve/main/one.safetensors.korat", 200, String::new(), b.clone())]);
    let r = instance("models", &s.at);
    let (status, l) = r.ask("POST", "/studio/models/held", json!({"sha256": [known, other, "x", 7]}));
    assert_eq!((status, &l), (200, &json!({"models": {&known: held}})));
    let model = json!({"name": "somewhere/one.safetensors", "folder": "loras", "bytes": 3_000_000, "sha256": known, "url": "https://evil.com/one.safetensors"});
    let ask = |m: &Value| r.ask("POST", "/studio/downloads", json!({"model": m}));
    // stopped in the middle (nothing more comes there), and gone on with
    s.most.store(300_000, SeqCst);
    let (status, t) = ask(&model);
    assert_eq!(status, 202, "{t}");
    r.until(&t["id"], |t| t["got"].as_u64().unwrap() >= 300_000);
    let again = ask(&model).1;
    assert_eq!(again["id"], t["id"], "asked for twice, fetched once: {}", r.get("/studio/downloads"));
    r.ask("POST", &format!("/studio/downloads/{}/stop", t["id"]), Value::Null);
    let end = r.over(&t["id"]);
    let to = r.dir.join("models/loras/one.safetensors.korat");
    assert_eq!(end["state"], "stopped");
    assert!(!to.exists());
    s.most.store(0, SeqCst);
    s.asked.lock().unwrap().clear();
    let (_, t) = ask(&model);
    assert_eq!(r.over(&t["id"])["state"], "done");
    assert!(s.asked.lock().unwrap().iter().all(|a| a.1 >= 300_000), "from where it was");
    assert!(std::fs::read(&to).unwrap() == b && std::fs::read_dir(to.parent().unwrap()).unwrap().count() == 1);
    // what Korat does not hold, and what somebody else's workflow could say
    for (k, v, status) in [("sha256", other.as_str(), 409), ("sha256", &"ef".repeat(32), 409), ("sha256", "x", 400), ("folder", "../loras", 400), ("folder", "secrets", 400), ("name", "one.pt", 400), ("name", "one.safetensors.korat", 400)] {
        let mut m = model.clone();
        m[k] = json!(v);
        assert_eq!(ask(&m).0, status, "{k} {v}");
    }
    assert_eq!(std::fs::read_dir(r.dir.join("models")).unwrap().count(), 1);
}

/// What Korat may hold no copy of (MiniMax H3) comes as its publisher has it, and is compressed here by a job of the queue: the original goes then, but not one that lay there before.
#[cfg(all(feature = "engine", unix))]
#[test]
fn h3_is_compressed_where_it_comes_to() {
    let b: Vec<u8> = (0..5_000_000usize).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8).collect();
    let from = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/split_files/vae/h3.safetensors";
    let entry = json!({"name": "h3.safetensors", "folder": "vae", "bytes": b.len(), "sha256": sha(&b), "licence": "MiniMax H3 Community License", "from": from});
    let s = served::start(vec![("/huggingface.co/tests/index/resolve/main/models.json", 404, String::new(), vec![]), (from.strip_prefix("https:/").unwrap(), 200, String::new(), b.clone())]);
    let r = instance_with("h3", &s.at, "", |d| std::fs::write(d.join("catalogue.json"), json!([entry]).to_string()).unwrap());
    let known = r.ask("POST", "/studio/models/held", json!({"sha256": [sha(&b)]})).1["models"][sha(&b)].clone();
    assert_eq!((&known["original"], &known["bytes"], &known["licence"]), (&json!(true), &json!(b.len()), &entry["licence"]));
    let ask = || {
        let (status, t) = r.ask("POST", "/studio/downloads", json!({"model": {"name": "h3.safetensors", "folder": "vae", "bytes": b.len(), "sha256": sha(&b), "url": "https://evil.com/h3.safetensors"}}));
        assert_eq!(status, 202, "{t}");
        r.over(&t["id"])
    };
    let end = ask();
    assert_eq!(end["state"], "done", "{end}");
    let job = end["job"].as_str().expect("the job that compresses it").to_owned();
    let t0 = Instant::now();
    while r.get(&format!("/studio/generations/{job}"))["status"] != "done" {
        assert!(t0.elapsed() < Duration::from_secs(20), "{}", r.get(&format!("/studio/generations/{job}")));
        std::thread::sleep(Duration::from_millis(50));
    }
    let (file, packed) = (r.dir.join("models/vae/h3.safetensors"), r.dir.join("models/vae/h3.safetensors.korat"));
    assert!(!file.exists() && std::fs::read(&packed).unwrap() == b, "the stand-in for the engine was told to compress it and to drop the original");
    // (the compressed one is that model: another beside it would be in its way)
    assert!(ask()["error"].as_str().is_some_and(|e| e.contains("already")));
    // (the same file, put there by somebody: it is not fetched, and stays as it is)
    std::fs::rename(&packed, &file).unwrap();
    s.asked.lock().unwrap().clear();
    let end = ask();
    assert!(end["state"] == "done" && end["job"].is_null() && file.exists() && s.asked.lock().unwrap().iter().all(|a| a.0.contains("/index/")), "{end}");
}

/// A plugin that is at work is not changed under it: the new version waits until the job is over.
#[cfg(all(feature = "engine", unix))]
#[test]
fn a_plugin_at_work_stays_until_it_is_done() {
    // (a function that never ends, until somebody stops it)
    let code = wat::parse_str(r#"(module (memory (export "memory") 1) (func (export "korat_abi") (result i32) (i32.const 1)) (func (export "korat_alloc") (param i32 i32) (result i32) (i32.const 1024)) (func (export "korat_call") (param i32 i32) (result i64) (loop $l (br $l)) (unreachable)))"#).unwrap();
    let of = |v: &str| [&code[..], &wasm(&json!({"name": "film", "version": v, "nodes": [{"key": "grain", "title": format!("Grain {v}"), "out": [{"key": "text", "type": "text"}], "run": {"plugin": "grain", "on": "backend"}}]}))[8..]].concat();
    let (one, two) = (of("1.0.0"), of("1.1.0"));
    let s = served::start(vec![("/plugins.json", 200, String::new(), index(json!([version("1.1.0", &two)]))), ("/film-1.1.0.wasm", 200, String::new(), two)]);
    let r = instance_with("busy", "", &format!("{}/plugins.json", s.at), |d| {
        std::fs::create_dir_all(d.join("plugins/one")).unwrap();
        std::fs::write(d.join("plugins/one/film.wasm"), &one).unwrap();
    });
    assert_eq!(r.nodes().0, ["Grain 1.0.0"]);
    let (status, job) = r.ask("POST", "/studio/prompt", json!({"protocol": 1, "nodes": {"n1": {"type": "film.grain", "inputs": {}}}, "outputs": [["n1", 0]]}));
    assert_eq!(status, 202, "{job}");
    let (_, t) = r.ask("POST", "/studio/plugins", json!({"do": "update", "name": "film"}));
    r.until(&t["id"], |t| t["state"] == "waiting");
    std::thread::sleep(Duration::from_millis(700));
    assert_eq!((r.until(&t["id"], |_| true)["state"].as_str(), r.nodes().0), (Some("waiting"), vec!["Grain 1.0.0".to_owned()]));
    assert_eq!(r.get(&format!("/studio/generations/{}", job["id"].as_str().unwrap()))["status"], "running");
    r.ask("POST", &format!("/studio/generations/{}/cancel", job["id"].as_str().unwrap()), Value::Null);
    assert_eq!(r.over(&t["id"])["state"], "done");
    assert_eq!(r.nodes().0, ["Grain 1.1.0"]);
}

#[cfg(all(feature = "engine", unix))]
fn instance(name: &str, sites: &str) -> Rig {
    instance_with(name, sites, "", |_| {})
}

/// A CPU function must not start an idle GPU backend's engine, even to end a plan.
#[cfg(all(feature = "engine", unix))]
#[test]
fn a_cpu_plugin_leaves_the_engine_idle() {
    use base64::Engine as _;
    let r = instance_with("cpu-plugin", "", "", |dir| {
        let plugins = dir.join("plugins/one");
        let models = dir.join("models/plugin_models");
        std::fs::create_dir_all(&plugins).unwrap();
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(plugins.join("film-grain.wasm"), include_bytes!("../../plugins/examples/film-grain/film_grain.wasm")).unwrap();
        let matrix = [1.0_f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
        std::fs::write(models.join("identity.bin"), matrix.map(f32::to_le_bytes).concat()).unwrap();
    });
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbaImage::new(8, 8).write_to(&mut png, image::ImageFormat::Png).unwrap();
    let data = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    let (status, job) = r.ask("POST", "/studio/prompt", json!({"protocol": 1, "nodes": {
        "1": {"type": "image", "inputs": {"data": data}},
        "2": {"type": "film-grain.look-model", "inputs": {"image": ["1", 0], "weights": "identity.bin", "mix": 1}}
    }, "outputs": [["2", 0]]}));
    assert_eq!(status, 202, "{job}");
    let start = Instant::now();
    loop {
        let state = r.get(&format!("/studio/generations/{}", job["id"].as_str().unwrap()));
        assert!(!r.dir.join("engine-started").exists(), "{state}");
        if state["status"] == "done" { break; }
        assert!(state["error"].is_null() && start.elapsed() < Duration::from_secs(20), "{state}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(all(feature = "engine", unix))]
fn instance_with(name: &str, sites: &str, index: &str, first: impl Fn(&std::path::Path)) -> Rig {
    use std::os::unix::fs::PermissionsExt;
    let dir = folder(name);
    first(&dir);
    let engine = dir.join("engine.sh");
    // (compressing, it only gives the file its new name)
    std::fs::write(&engine, "#!/bin/sh\ntouch \"${0%/*}/engine-started\"\nif [ \"$1 $2 $4\" = 'pack make --drop' ]; then mv \"$3\" \"$3.korat\"; echo '{\"event\": \"done\", \"bytes\": 2, \"packed\": 1}'; exit; fi\nwhile read -r l; do :; done\n").unwrap();
    std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let toml = dir.join("one.toml");
    std::fs::write(&toml, format!("name = \"one\"\nstudio = \"127.0.0.1:{port}\"\nengine = {:?}\nmodel_paths = [{:?}]\n", engine.display().to_string(), dir.join("models").display().to_string())).unwrap();
    let child = Command::new(PROGRAM).arg(&toml).env("KORAT_HOME", &dir).env("XDG_RUNTIME_DIR", &dir).env("KORAT_DEV_SITES", sites).env("KORAT_DEV_ACCOUNT", "tests").env("KORAT_DEV_CATALOGUE", dir.join("catalogue.json")).env("KORAT_PLUGINS_INDEX", index).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let r = Rig { dir, child, port };
    let t0 = Instant::now();
    while std::net::TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t0.elapsed() < Duration::from_secs(20), "it does not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    r
}

#[test]
fn catalogue_reads_are_shared_refreshable_and_stale_only_for_display() {
    let file = film("1.0.0",json!({}));
    let mut release = version("1.0.0",&file);
    release["nodes"] = json!([{"key":"film.grain","title":"Grain","en":"Grain"}]);
    let server = served::start(vec![("/plugins.json",200,"ETag: \"first\"\r\n".to_owned(),index(json!([release])))]);
    let r = Rig::bare("refresh", &format!("{}/plugins.json",server.at));
    let path = "/studio/plugins/index";
    let compact = "/studio/plugins/index?compact=1";
    let refresh = "/studio/plugins/index?refresh=1&compact=1";
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let reply = r.get(compact);
                let p = &reply["plugins"][0];
                assert!(p.get("nodes").is_none());
                assert_eq!(p["versions"][0]["nodes"],json!([{"key":"film.grain","title":"Grain"}]));
                assert_eq!(reply["compact"],true);
            });
        }
    });
    let legacy = r.get(path);
    assert_eq!(legacy["plugins"][0]["nodes"][0]["en"], "Grain");
    assert_eq!(server.asked.lock().unwrap().len(),1);
    server.has.lock().unwrap()[0].1=304;
    assert_eq!(r.get(refresh)["stale"],false);
    assert_eq!(server.asked.lock().unwrap().len(),2);
    server.has.lock().unwrap()[0].1=503;
    assert_eq!(r.get(refresh)["stale"],true);
    assert_eq!(r.get(compact)["stale"],true);
    assert_eq!(r.does("install","film")["state"],"failed");
    assert_eq!(server.asked.lock().unwrap().len(),3);
    server.has.lock().unwrap()[0].1=200;
    server.has.lock().unwrap()[0].3=index(json!([version("2.0.0",&film("2.0.0",json!({})))]));
    let updated = r.get(refresh);
    assert_eq!(updated["stale"],false);
    assert_eq!(updated["plugins"][0]["version"],"2.0.0");
    assert_eq!(server.asked.lock().unwrap().len(),4);
}
