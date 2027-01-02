pub const NAME: &str = "picture-and-video-model-executor";
pub const MISSING: &str = "Install or enable the pictures plugin to run picture and video nodes";

pub fn nodes() -> &'static [Value] {
    static MANIFEST: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(include_str!("../../official/picture-and-video/plugin.json")).expect("pictures/plugin.json"));
    MANIFEST["nodes"].as_array().unwrap()
}

pub fn has(key: &str) -> bool {
    nodes().iter().any(|n| n["key"] == key)
}

pub fn definitions() -> impl Iterator<Item = Value> {
    nodes().iter().cloned().map(|mut n| {
        n["run"] = json!({"backend": n["run"]["pictures"]});
        n
    })
}
