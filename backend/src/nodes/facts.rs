//! What the library's expressions read of the model files besides what their headers say (`models` in docs/node-protocol.md): which files
//! serve which family (`fit`), and what a model offers in the words the nodes have for it.

use serde_json::{json, Value};
use korat_pictures::lower::families;

fn entries<'a>(models: &'a Value, list: &str) -> impl Iterator<Item = &'a Value> {
    models[list].as_array().into_iter().flatten()
}

fn str_of<'a>(m: &'a Value, k: &str) -> &'a str {
    m[k].as_str().unwrap_or("")
}

fn name_of(m: &Value) -> String {
    str_of(m, "name").to_owned()
}

/// The language models a text is generated with: the folders and GGUF files korat-llm runs, then the text encoders with their lm_head (on the
/// image engine; these see pictures) but the weights of those folders (the folder stands for them).
fn language(models: &Value) -> Vec<String> {
    let folders: Vec<&Value> = entries(models, "llm").collect();
    let inside = |m: &Value| folders.iter().any(|f| f["dir"] == m["dir"] && { let (n, d) = (str_of(m, "name"), str_of(f, "name")); n == d || n.strip_prefix(d).and_then(|r| r.strip_prefix('/')).is_some_and(|r| r.starts_with("model.") || r.starts_with("consolidated.") || r.contains("-of-")) });
    let mut v: Vec<String> = folders.iter().map(|m| name_of(m)).collect();
    v.extend(entries(models, "text_encoders").filter(|m| (m["pe"] == true || m["extra"]["pe"] == true) && !inside(m)).map(name_of));
    v
}

/// How much a model can be told to think, as the nodes say it.
pub const EFFORTS: [(&str, &str); 5] = [("off", "关"), ("low", "低"), ("medium", "中"), ("high", "高"), ("xhigh", "极高")];

/// What a song can be made of, and whether its score is written first, as the nodes say it.
pub const TASKS: &[(&str, &str)] = &[("text", "文生音乐"), ("continue", "续写"), ("cover", "翻唱"), ("render", "重新演绎")];
pub const MODES: &[(&str, &str)] = &[("full", "有和弦"), ("melody", "仅旋律"), ("off", "不写谱")];

/// The languages a speech model can be told, as the nodes call them (`None`: the model does not say).
fn spoken(can: &Value) -> Option<Vec<&'static str>> {
    let l: Vec<&str> = can["languages"].as_array()?.iter().filter_map(Value::as_str).collect();
    // (by their English names or by their codes)
    use super::engine::words::{word, LANGUAGES, NAMES, OTHER_CODES};
    let is = |zh: &str, name: &str| l.iter().any(|x| x.eq_ignore_ascii_case(name) || *x == word(LANGUAGES, zh) || OTHER_CODES.contains(&(zh, *x)));
    let rest = LANGUAGES.iter().filter(|(zh, code)| !code.is_empty() && NAMES.iter().all(|n| n.0 != *zh)).map(|x| (x.0, ""));
    Some(std::iter::once("自动").chain(NAMES.iter().copied().chain(rest).filter(|(zh, name)| is(zh, name)).map(|x| x.0)).collect())
}

/// Adds to the lists of model files what the library reads of them.
pub fn add(models: &mut Value) {
    for m in models.as_object_mut().into_iter().flat_map(|o| o.iter_mut()).filter_map(|(_, l)| l.as_array_mut()).flatten().filter(|m| m.is_object()) {
        if matches!(str_of(m, "role"), "llm" | "te") {
            // (a file on the image engine: pictures)
            m["takes"] = if m["role"] == "llm" { m["modalities"].as_array().cloned().unwrap_or_default().into() } else { json!(["image"]) };
        }
        if m["role"] == "music" {
            for (list, name, all) in [("tasks", "music_tasks", TASKS), ("modes", "score_modes", MODES)] {
                let Some(l) = m["can"][list].as_array() else { continue };
                // (a model that writes scores covers a song by the score that is heard in it: a node of its own)
                let of: Vec<&str> = all.iter().filter(|(k, _)| l.iter().any(|x| x == k) && !(*k == "cover" && m["can"]["scores"] == true)).map(|x| x.1).collect();
                m[name] = json!(of);
            }
            if let Some(l) = spoken(&m["can"]) {
                m["language_names"] = json!(l);
            }
        }
        if m["role"] == "speech" {
            if let Some(l) = spoken(&m["can"]) {
                m["language_names"] = json!(l);
            }
        }
    }
    let every: Vec<&str> = families().as_object().into_iter().flatten().map(|x| x.0.as_str()).chain([""]).collect();
    let mut fit = korat_pictures::facts::fit(models, &every);
    fit.insert("language".into(), json!(language(models)));
    models["fit"] = fit.into();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    fn sets() -> &'static Value {
        static ALL: OnceLock<Value> = OnceLock::new();
        ALL.get_or_init(|| serde_json::from_str::<Value>(include_str!("../../nodes/engine/library.json")).expect("library.json")["sets"].clone())
    }

    /// The app's demo machine has these facts beside its lists: `KORAT_WRITE_DEMO=1` writes them anew.
    #[test]
    fn the_demo_machine_has_these_facts() {
        let at = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../app/src/demo/models.json");
        let was: Value = serde_json::from_slice(&std::fs::read(&at).unwrap()).unwrap();
        let mut now = was.clone();
        add(&mut now);
        if std::env::var_os("KORAT_WRITE_DEMO").is_some() {
            let lists: Vec<String> = now.as_object().unwrap().iter().map(|(k, v)| match v.as_array() {
                Some(l) => format!("  {k:?}: [\n    {}\n  ]", l.iter().map(Value::to_string).collect::<Vec<_>>().join(",\n    ")),
                None => format!("  {k:?}: {v}"),
            }).collect();
            std::fs::write(&at, format!("{{\n{}\n}}\n", lists.join(",\n"))).unwrap();
            return;
        }
        assert!(was == now, "app/src/demo/models.json is not this build's: run this test again with KORAT_WRITE_DEMO=1");
    }

    /// Text generation lists the language model folders first, then the files with their lm_head outside them.
    #[test]
    fn language_models_folders_first() {
        let mut m = json!({
            "llm": [{"name": "Qwen4-35B-A3B", "dir": "/m/llm", "role": "llm"}, {"name": "qwen3.5-9b", "dir": "/m/llm", "role": "llm"}, {"name": "Qwen3.5-9B-Q4_K_M.gguf", "dir": "/m/text_encoders", "role": "llm"}],
            "text_encoders": [
                {"name": "qwen3.5_9b_int8.safetensors", "dir": "/m/text_encoders", "pe": true},
                {"name": "qwen3vl_4b.safetensors", "dir": "/m/text_encoders", "pe": false},
                {"name": "Qwen4-35B-A3B/model.safetensors.index.json", "dir": "/m/llm", "extra": {"pe": true}},
                {"name": "qwen3.5-9b/model.safetensors", "dir": "/m/llm", "pe": true},
                {"name": "qwen3.5-9b/model.safetensors", "dir": "/other/text_encoders", "pe": true},
                {"name": "Qwen3.5-9B-Q4_K_M.gguf", "dir": "/m/text_encoders", "pe": true}
            ]
        });
        add(&mut m);
        assert_eq!(m["fit"]["language"], json!(["Qwen4-35B-A3B", "qwen3.5-9b", "Qwen3.5-9B-Q4_K_M.gguf", "qwen3.5_9b_int8.safetensors", "qwen3.5-9b/model.safetensors"]));
    }

    #[test]
    fn every_set_of_languages_is_known() {
        let set: Vec<&str> = sets()["languages"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        assert_eq!(set, super::super::engine::words::LANGUAGES.iter().map(|x| x.0).collect::<Vec<_>>());
    }
}
