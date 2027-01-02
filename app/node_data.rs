//! The same definitions for the embedded library and the demo's engine fixtures.
use std::path::{Path, PathBuf};
use serde_json::{Value, json};

pub fn read(p: PathBuf) -> Value {
    std::fs::read(&p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| panic!("{}: no JSON", p.display()))
}

pub fn compose(root: &Path, engine: bool) -> Value {
    let mut all = json!({"protocol": 1, "nodes": [], "words": {}});
    for part in if engine { &["basic", "engine"][..] } else { &["basic"] } {
        let mut files: Vec<_> = std::fs::read_dir(root.join(part)).expect("backend/nodes").flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
        files.sort();
        for f in files {
            let (name, v) = (f.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_owned(), read(f));
            match name.as_str() {
                "library" => v.as_object().into_iter().flatten().for_each(|(k, v)| all[k] = v.clone()),
                "models" => all[name.as_str()] = v,
                _ => all["nodes"].as_array_mut().expect("a list").extend(v.as_array().cloned().unwrap_or_default()),
            }
        }
    }
    all["workflows"] = all["workflows"].as_array().into_iter().flatten().map(|n| read(root.join("workflows").join(format!("{}.json", n.as_str().unwrap_or(""))))).collect();
    let folder = |name: &str| {
        let mut files: Vec<_> = std::fs::read_dir(root.join("api").join(name)).expect("backend/nodes/api").flatten().map(|e| e.path()).collect();
        files.sort();
        files.into_iter().map(read).collect::<Value>()
    };
    all["api"] = json!({"models": folder("models"), "providers": folder("providers"), "words": read(root.join("api/words.json"))});
    all["words"]["en"] = read(root.join("words/en.json"));
    all
}
