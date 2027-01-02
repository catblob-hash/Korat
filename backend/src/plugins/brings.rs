//! What a plugin's definition can have beside its nodes (docs/plugins.md): `models`, the files its nodes read, by their hashes, so that
//! a workflow which names one that is not here can have it fetched, where Korat holds it; and `workflows`, which show what it is for.

use korat_plugin_host::source::Model;
use serde_json::Value;

/// The most of each.
const MOST: usize = 256;

fn list<'a>(says: &'a Value, what: &str) -> Result<&'a [Value], String> {
    match &says[what] {
        Value::Null => Ok(&[]),
        Value::Array(l) if l.len() <= MOST => Ok(l),
        _ => Err(format!("plugin.json: {what}: a list of at most {MOST}")),
    }
}

/// The models it names. One that is not said whole is no use to anybody: the plugin's author hears of it.
pub fn models(says: &Value) -> Result<Vec<Model>, String> {
    list(says, "models")?.iter().map(|m| Model::whole(m).map_err(|e| format!("plugin.json: models: {e}"))).collect()
}

/// The workflows it brings: `{"title": "..", "workflow": {..}}`, each a workflow file as the app writes one. (The app lists them under the
/// plugin's title.)
pub fn workflows(says: &Value) -> Result<usize, String> {
    let all = list(says, "workflows")?;
    for w in all {
        let title = w["title"].as_str().filter(|t| !t.trim().is_empty() && t.len() <= 200).ok_or("plugin.json: workflows: each has a title")?;
        if let Some(k) = w.as_object().and_then(|o| o.keys().find(|k| !k.starts_with('_') && !["title", "about", "workflow"].contains(&k.as_str()))) {
            return Err(format!("plugin.json: workflows: {title}: a workflow has no {k}"));
        }
        let f = &w["workflow"];
        let whole = f["version"].as_u64().is_some_and(|v| v >= 13) && f["wires"].is_array() && f["nodes"].as_array().is_some_and(|l| !l.is_empty() && l.iter().all(|n| n["id"].is_u64() && n["op"].is_string()));
        if !whole {
            return Err(format!("plugin.json: workflows: {title}: not a workflow file (version, nodes, wires)"));
        }
    }
    Ok(all.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_it_brings_is_said_whole() {
        let model = json!({"name": "voice.safetensors", "folder": "plugin_models", "bytes": 3, "sha256": "0".repeat(64)});
        assert_eq!(models(&json!({"models": [model]})).unwrap()[0].says(), model);
        assert!(models(&json!({})).unwrap().is_empty());
        for (k, v) in [("url", json!("https://example.com/voice.safetensors")), ("bytes", json!(0)), ("name", json!("voice.pt")), ("sha256", Value::Null)] {
            let mut m = model.clone();
            m[k] = v;
            assert!(models(&json!({"models": [m]})).unwrap_err().contains("models: voice"), "{k}");
        }
        assert!(models(&json!({"models": {}})).is_err());
        let file = json!({"version": 13, "nodes": [{"id": 1, "op": "a.x"}], "wires": []});
        assert_eq!(workflows(&json!({"workflows": [{"title": "A", "about": "b", "workflow": file}]})), Ok(1));
        for bad in [json!([{"workflow": file}]), json!([{"title": "A"}]), json!([{"title": "A", "file": "x.json", "workflow": file}]), json!([{"title": "A", "workflow": {"version": 13, "nodes": [], "wires": []}}]), json!("x")] {
            assert!(workflows(&json!({"workflows": bad})).is_err(), "{bad}");
        }
    }
}
