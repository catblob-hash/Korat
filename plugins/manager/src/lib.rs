//! In-process plugin management for a client with no backend. Only file, catalogue
//! and manifest code is shared. No server, engine, process or instance singleton.
use serde_json::Value;
use std::path::Path;

mod plugins;
mod store;
pub use store::{change, index};

mod bare {
    pub const API: u32 = 7;
}

mod kernels {
    use serde_json::Value;
    use std::collections::BTreeMap;
    include!("needs.rs");

    pub fn lacks(needs: &Value) -> Option<String> {
        match need(needs) {
            Err(e) => Some(format!("plugin.json: {e}")),
            Ok(None) => None,
            Ok(Some(_)) => Some("this plugin needs a model engine".into()),
        }
    }
}

/// Add enabled nodes before assigning the library its content id.
pub fn extend(dir: &Path, library: &mut Value) {
    plugins::put(library, &plugins::scan(dir));
}

/// Includes disabled and invalid files as well as loaded modules.
pub fn list(dir: &Path) -> Value {
    plugins::list(dir)
}

/// A manually installed module's filename need not match its manifest.
pub fn module(dir: &Path, id: &str) -> Result<Vec<u8>, String> {
    for file in plugins::files(dir) {
        if let Ok(bytes) = plugins::read(&file) {
            if korat_plugin_host::id_of(&bytes) == id {
                return Ok(bytes);
            }
        }
    }
    Err("plugin file has changed or is missing".into())
}
