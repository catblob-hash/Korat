/// `"needs": {"kernels": 1, "ops": {"conv1d": 1}}`; of a plugin that describes language models `{"network": 1}`.
#[derive(Debug, Default, PartialEq)]
struct Need {
    abi: u64,
    ops: BTreeMap<String, u64>,
}

/// The form of networks this backend and its engine take from a plugin that describes language models (engine/src/llm/network.h).
pub const NETWORK: u64 = 1;
/// The host binds the symbolic takes returned by the speech plugin (dialogue.rs).
pub const DIALOGUE: u64 = 1;

fn need(v: &Value) -> Result<Option<Need>, String> {
    if v.is_null() {
        return Ok(None);
    }
    let bad = || "needs: {\"kernels\": 1, \"ops\": {\"<op>\": <version>, ..}, \"network\": 1, \"dialogue\": 1}".to_owned();
    let o = v.as_object().filter(|o| !o.is_empty() && o.keys().all(|k| ["kernels", "ops", "network", "dialogue"].contains(&k.as_str()))).ok_or_else(bad)?;
    for (key, supported) in [("network", NETWORK), ("dialogue", DIALOGUE)] {
        if let Some(n) = o.get(key) {
            let n = n.as_u64().ok_or_else(bad)?;
            if n != supported {
                return Err(format!("it describes {key} graphs of the form {n}, this backend knows {supported}: update the {}", if n > supported { "backend" } else { "plugin" }));
            }
        }
    }
    if !o.contains_key("kernels") && !o.contains_key("ops") { return Ok(None); }
    let ops = match o.get("ops") {
        None => BTreeMap::new(),
        Some(l) => l.as_object().ok_or_else(bad)?.iter().map(|(k, v)| Some((k.clone(), v.as_u64()?))).collect::<Option<_>>().ok_or_else(bad)?,
    };
    Ok(Some(Need { abi: v["kernels"].as_u64().ok_or_else(bad)?, ops }))
}
