//! What the kernel library offers to the plugins that run models here: its kernel library's ops and their versions (docs/kernels.md). A plugin says in `needs` which ones it is written for; one
//! that needs what this module has not is not used, and the index offers no version of it, but the newest that runs.

use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Library {
    pub abi: u64,
    pub ops: BTreeMap<String, u64>,
}

impl Library {
    /// From what `korat-engine kernels` prints.
    pub fn of(v: &Value) -> Option<Library> {
        let ops = v["ops"].as_object()?.iter().filter_map(|(k, o)| Some((k.clone(), o["version"].as_u64()?))).collect();
        Some(Library { abi: v["abi"].as_u64()?, ops })
    }

    /// Why a plugin that says this of itself cannot run here (`None`: it can).
    fn lacks(&self, needs: &Need) -> Option<String> {
        if needs.abi != self.abi {
            return Some(format!("it is written for version {} of the kernel library, the kernel library here has {}", needs.abi, self.abi));
        }
        let gone: Vec<String> = needs.ops.iter().filter(|(k, v)| self.ops.get(*k) != Some(*v)).map(|(k, v)| format!("{k} {v}")).collect();
        (!gone.is_empty()).then(|| format!("the kernel library here has not the kernels it needs: {}", gone.join(", ")))
    }
}

include!("../../plugins/manager/src/needs.rs");

type Asks = Arc<dyn Fn() -> Option<Library> + Send + Sync>;
/// How the library is asked, and what it said: asked once, when the first plugin comes that needs to know.
static NOW: Mutex<(Option<Asks>, Option<Option<Library>>)> = Mutex::new((None, None));

/// Another engine, or kernel library: what is known of the one before does not count any more.
pub fn ask_by(f: impl Fn() -> Option<Library> + Send + Sync + 'static) {
    *NOW.lock().unwrap_or_else(|p| p.into_inner()) = (Some(Arc::new(f)), None);
}

// One backend process serves one instance, including the node and plugin catalogues.
static NO_ENGINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn without_engine() {
    NO_ENGINE.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn enabled() -> bool {
    !NO_ENGINE.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn of_engine(spec: &crate::engine::EngineSpec) {
    let spec = spec.clone();
    ask_by(move || {
        let mut c = crate::engine::command(&spec, &spec.path).ok()?;
        // (it opens no card for this, and says it at once)
        let o = c.as_std_mut().arg("kernels").stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null()).output().ok()?;
        Library::of(&serde_json::from_slice(&o.stdout).ok()?)
    });
}

/// Why this backend cannot run a plugin with these `needs`; `None` where it can, or where nothing is needed.
pub fn lacks(needs: &Value) -> Option<String> {
    let n = match need(needs) {
        Err(e) => return Some(format!("plugin.json: {e}")),
        Ok(None) => return None,
        Ok(Some(n)) => n,
    };
    let mut now = NOW.lock().unwrap_or_else(|p| p.into_inner());
    if now.1.is_none() {
        now.1 = Some(now.0.clone().and_then(|f| f()));
    }
    match now.1.as_ref().and_then(Option::as_ref) {
        Some(l) => l.lacks(&n),
        None => Some("it runs a model, and there is no kernel library here: update the backend and its kernel library".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_plugin_runs_where_its_kernels_are() {
        let l = Library::of(&json!({"abi": 1, "card": "x", "ops": {"add": {"version": 1, "fields": []}, "conv1d": {"version": 2}}})).unwrap();
        let why = |v: Value| need(&v).map(|n| n.and_then(|n| l.lacks(&n)));
        assert_eq!(why(json!(null)), Ok(None));
        assert_eq!(why(json!({"kernels": 1})), Ok(None));
        // (networks alone need no kernels)
        assert_eq!((why(json!({"network": 1})), why(json!({"network": 1, "kernels": 1}))), (Ok(None), Ok(None)));
        assert!(why(json!({"network": 2})).unwrap_err().contains("form 2"));
        assert_eq!(why(json!({"dialogue": 1})), Ok(None));
        assert!(why(json!({"dialogue": 2})).unwrap_err().contains("form 2"));
        assert!(why(json!({"dialogue": 1, "ops": {}})).is_err());
        assert_eq!(why(json!({"kernels": 1, "ops": {"add": 1, "conv1d": 2}})), Ok(None));
        // (another version of an op is another op)
        assert!(why(json!({"kernels": 1, "ops": {"add": 1, "conv1d": 1}})).unwrap().unwrap().ends_with("conv1d 1"));
        assert!(why(json!({"kernels": 1, "ops": {"moe": 1, "add": 2}})).unwrap().unwrap().ends_with("add 2, moe 1"));
        assert!(why(json!({"kernels": 2})).unwrap().unwrap().contains("version 2"));
        for bad in [json!(1), json!({}), json!({"ops": {}}), json!({"kernels": "1"}), json!({"kernels": 1, "ops": []}), json!({"kernels": 1, "ops": {"add": "1"}}), json!({"kernels": 1, "card": "RDNA 4"})] {
            assert!(why(bad.clone()).is_err(), "{bad}");
        }
    }
}
