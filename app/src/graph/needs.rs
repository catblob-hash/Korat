//! What a workflow needs that is not on every machine: the plugins its nodes are of, and the model files they name. A file says of each node which plugin
//! (and version) it is of, and of each model what is known of it (its list, its size, the hash of the publisher's file: `korat_plugin_host::source::Model`), so that
//! what is missing where it is opened can be fetched (`store`). What a file said of a node stays with it while nothing here knows better.

use korat_plugin_host::source::Model;
use serde_json::Value;

use super::*;

/// What the file a node came from said of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct From {
    /// The plugin, and its version ("": not said).
    pub plugin: Option<(String, String)>,
    pub models: Vec<Model>,
}

/// The lists of an option that are folders of model files.
fn folders(m: &More) -> impl Iterator<Item = &'static str> {
    m.lists.iter().copied().filter(|l| *l != "voices")
}

/// The file of a value: one inside a checkpoint is the checkpoint's.
fn file_of(value: &str) -> &str {
    value.split_once('#').map_or(value, |f| f.0)
}

/// The model files a node names: (the lists it was chosen from, the name).
fn named(n: &Node) -> Vec<(Vec<&'static str>, String)> {
    let mut all = Vec::new();
    for m in &def(n.op).more {
        let lists: Vec<&'static str> = folders(m).collect();
        if lists.is_empty() {
            continue;
        }
        let names = match def(n.op).widget(m.key) {
            Some(W::Loras { .. }) => n.loras().into_iter().map(|l| l.0).collect(),
            _ => vec![n.text(m.key)],
        };
        all.extend(names.into_iter().map(|v| file_of(&v).to_owned()).filter(|v| !v.is_empty()).map(|v| (lists.clone(), v)));
    }
    all
}

/// Where a file is listed.
fn listed<'a>(models: &'a Value, lists: &[&str], name: &str) -> Option<&'a Value> {
    let one = |l: &str| models[l].as_array()?.iter().find(|m| m["name"].as_str().is_some_and(|n| file_of(n) == name));
    lists.iter().find_map(|l| one(l))
}

/// All that is known of a file a node names: what the catalogue has of the name (unless the one here is another file), else what the workflow said, else
/// its name and its list.
fn known(n: &Node, models: &Value, lists: &[&'static str], name: &str) -> Model {
    let here = listed(models, lists, name);
    let leaf = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let fits = |m: &&Model| here.and_then(|h| h["bytes"].as_u64()).is_none_or(|b| b == m.bytes);
    let folder = here.and_then(|h| h["folder"].as_str()).unwrap_or(lists[0]);
    if let Some(m) = library::active().models.get(leaf).filter(fits) {
        return Model { name: name.to_owned(), ..m.clone() };
    }
    match n.from.models.iter().find(|m| m.name == name).filter(|m| m.sha256.is_empty() || fits(m)) {
        Some(m) => m.clone(),
        None => Model { name: name.to_owned(), folder: folder.to_owned(), ..Model::default() },
    }
}

/// A moved key may still be built into an older service without needing a plugin.
pub(crate) fn plugin_of(op: Op) -> Option<&'static str> {
    let key = def(op).key;
    let lib = library::active();
    lib.plugin_of(key).filter(|p| library::is_missing(op) || lib.plugins.contains_key(*p) || !lib.moved.contains_key(key))
}

/// What a file says of a node.
pub(super) fn of(app: &App, n: &Node) -> From {
    let lib = library::active();
    let plugin = plugin_of(n.op).map(|name| match lib.plugins.get(name) {
        Some(v) if !library::is_missing(n.op) => (name.to_owned(), v.clone()),
        _ => n.from.plugin.clone().unwrap_or_else(|| (name.to_owned(), String::new())),
    });
    // (one that is not there has no options to be asked)
    if library::is_missing(n.op) {
        return From { plugin, models: n.from.models.clone() };
    }
    let mut models: Vec<Model> = named(n).iter().map(|(lists, name)| known(n, &app.conn.models, lists, name)).collect();
    // (what goes with a file is needed as long as that one is chosen)
    let beside = n.from.models.iter().filter(|m| !m.with.is_empty() && models.iter().any(|x| x.name == m.with));
    let beside: Vec<Model> = beside.map(|m| library::active().models.get(m.leaf()).map_or_else(|| m.clone(), |k| Model { with: m.with.clone(), ..k.clone() })).collect();
    models.extend(beside);
    From { plugin, models }
}

/// What the open workflow needs and has not got.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Missing {
    /// (its name, the version the workflow was made with)
    pub plugins: Vec<(String, String)>,
    pub models: Vec<Model>,
}

impl Missing {
    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty() && self.models.is_empty()
    }
}

/// Whether a file is in the lists of the machine, under the name a node has for it or in another folder of a list.
pub fn is_here(models: &Value, m: &Model) -> bool {
    let leaf = m.leaf();
    if !m.with.is_empty() {
        // (no list has a language model's eyes: the model itself says whether it sees, whichever they are; and what this backend has no list of, it says nothing of)
        if leaf.starts_with("mmproj") {
            let seer = listed(models, &[&m.folder], m.with.as_str());
            return seer.is_some_and(|s| s["takes"].as_array().is_some_and(|t| t.iter().any(|t| t == "image")));
        }
        if !models[&m.folder].is_array() {
            return true;
        }
    }
    models.as_object().into_iter().flatten().flat_map(|(_, l)| l.as_array().into_iter().flatten()).filter_map(|m| m["name"].as_str()).any(|n| {
        let n = file_of(n);
        n == m.name || n.rsplit('/').next() == Some(leaf)
    })
}

/// What the workflow in view needs that this machine has not got, each once.
pub fn missing(app: &App) -> Missing {
    let mut all = Missing::default();
    let models: &Value = &app.conn.models;
    for n in &app.graph.nodes {
        let f = of(app, n);
        if let Some(p) = f.plugin.filter(|_| library::is_missing(n.op) && !all.plugins.iter().any(|x| library::active().plugin_of(def(n.op).key) == Some(&x.0))) {
            all.plugins.push(p);
        }
        // A backend plugin can read files from its model folder even without GPU kernels.
        if !models.is_object() || (!app.engine() && library::is_missing(n.op)) {
            continue;
        }
        for m in f.models {
            if !is_here(models, &m) && !all.models.iter().any(|x| x.leaf() == m.leaf() && x.folder == m.folder) {
                all.models.push(m);
            }
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn app(name: &str) -> App {
        let dir = std::env::temp_dir().join(format!("korat-needs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = App::new(dir, Arc::new(|| {}));
        let id = crate::instances::add(&mut app, "a".into(), crate::conn::ConnSettings::default());
        app.open = Some(id);
        app.graph = Graph::new(app.instance(id).unwrap().tabs[0].id, id);
        app.graph.loaded = true;
        app
    }

    fn file(app: &App) -> Value {
        serde_json::from_slice(&super::super::workflow_bytes(app).unwrap().0).unwrap()
    }

    /// A file says where its models are published, what the catalogue knows of them; one that is another file under the same name is only named; a file of
    /// before, which says nothing, opens as it did.
    #[test]
    fn a_file_says_what_its_nodes_need() {
        let mut app = app("says");
        let known = library::active().models.get("qwen_image_2.1_bf16.safetensors").expect("the catalogue").clone();
        app.conn.models = json!({"diffusion_models": [{"name": "my/qwen_image_2.1_bf16.safetensors", "folder": "diffusion_models", "bytes": known.bytes, "role": "dit", "family": "qwen"}], "loras": [], "vae": [{"name": "ae.safetensors", "folder": "vae", "bytes": 7}], "text_encoders": []}).into();
        let load = app.graph.add(Op::LoadModel, 0.0, 0.0);
        app.graph.node_mut(load).unwrap().params.insert("dit".into(), json!("my/qwen_image_2.1_bf16.safetensors"));
        app.graph.node_mut(load).unwrap().params.insert("loras".into(), json!([["somebody_s.safetensors", 1.0]]));
        let vae = app.graph.add(Op::LoadVae, 0.0, 300.0);
        app.graph.node_mut(vae).unwrap().params.insert("vae".into(), json!("ae.safetensors"));
        app.graph.add(Op::LoadTe, 0.0, 600.0);
        let f = file(&app);
        let of = |k: usize| f["nodes"][k]["models"].clone();
        assert_eq!(of(0)[0], json!({"name": "my/qwen_image_2.1_bf16.safetensors", "folder": "diffusion_models", "bytes": known.bytes, "sha256": known.sha256}));
        assert_eq!(of(0)[1], json!({"name": "somebody_s.safetensors", "folder": "loras"}));
        assert_eq!(of(1), json!([{"name": "ae.safetensors", "folder": "vae"}]), "another file of that name");
        assert!(f["nodes"][2]["models"].is_null() && f["nodes"][0]["plugin"].is_null());
        // what is missing where none of them is: each once
        let m = missing(&app);
        assert_eq!(m.models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["somebody_s.safetensors"]);
        app.conn.models = json!({"diffusion_models": [], "loras": [], "vae": [], "text_encoders": []}).into();
        let m = missing(&app);
        assert_eq!(m.models.iter().map(|m| (m.name.as_str(), m.sha256.is_empty())).collect::<Vec<_>>(), [("my/qwen_image_2.1_bf16.safetensors", false), ("somebody_s.safetensors", true), ("ae.safetensors", false)]);
        // (in another folder of the machine's it is there: the loader finds it by its name)
        app.conn.models = json!({"diffusion_models": [{"name": "elsewhere/qwen_image_2.1_bf16.safetensors"}], "loras": [{"name": "x/somebody_s.safetensors"}], "vae": [{"name": "ae.safetensors"}]}).into();
        assert!(missing(&app).is_empty());
        // while the lists are not known nothing is missing
        app.conn.models = Value::Null.into();
        assert!(missing(&app).is_empty());
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }

    /// Korat's own workflows open whole, no node over another, and what each lacks on a machine with nothing is every model it runs, with those nobody chooses: a video model's and a language
    /// model's eyes. Those are needed for as long as what they go with is, and a saved copy still says so.
    #[test]
    fn korat_s_workflows_say_all_they_need() {
        let mut app = app("made");
        let lists = ["diffusion_models", "loras", "vae", "text_encoders", "llm", "vision_models", "clip_vision", "latent_upscale_models"];
        let empty: Value = lists.iter().map(|l| ((*l).to_owned(), json!([]))).collect::<serde_json::Map<_, _>>().into();
        app.conn.models = empty.clone().into();
        let names: Vec<(String, &library::Made)> = crate::library::made_groups().into_iter().flat_map(|g| g.1).collect();
        assert!(names.len() >= 8 && names.iter().all(|n| n.0.starts_with("官方:")));
        for (name, w) in &names {
            let tabs = app.instance(app.open.unwrap()).unwrap().tabs.len();
            crate::library::open(&mut app, name);
            let g = &app.graph;
            assert_eq!(app.instance(app.open.unwrap()).unwrap().tabs.len(), tabs + 1);
            assert_eq!((g.nodes.len(), g.wires.len()), (w.file["nodes"].as_array().unwrap().len(), w.file["wires"].as_array().unwrap().len()), "{name}");
            assert!(g.nodes.iter().all(|n| def(n.op).lost.is_none()), "{name}");
            let boxes = g.outline();
            for (i, (a, x)) in boxes.iter().enumerate() {
                for (b, y) in &boxes[i + 1..] {
                    let apart = x.right() + 20.0 <= y.x || y.right() + 20.0 <= x.x || x.bottom() + 20.0 <= y.y || y.bottom() + 20.0 <= x.y;
                    assert!(apart, "{name}: {} {x:?} over {} {y:?}", def(g.node(*a).unwrap().op).key, def(g.node(*b).unwrap().op).key);
                }
            }
            let m = missing(&app);
            assert!(m.plugins.is_empty() && !m.models.is_empty() && m.models.iter().all(|m| m.sha256.len() == 64 && m.bytes > 0), "{name}: {:?}", m.models);
        }
        // the figure's clip: not said where the backend has no such list; not needed by another model
        let open = |app: &mut App, title: &str| crate::library::open(app, &format!("官方:{title}"));
        let lacks = |app: &App| missing(app).models.iter().map(|m| m.leaf().to_owned()).collect::<Vec<_>>();
        open(&mut app, "动作迁移");
        assert_eq!(lacks(&app).len(), 6);
        assert!(lacks(&app).contains(&"clip_vision_h.safetensors".to_owned()));
        let saved = file(&app);
        assert_eq!(saved["nodes"][0]["models"][2]["with"], "wan2.1_14B_SCAIL_2_int8_convrot.safetensors");
        let mut less = empty.clone();
        less.as_object_mut().unwrap().remove("clip_vision");
        app.conn.models = less.into();
        assert!(!lacks(&app).contains(&"clip_vision_h.safetensors".to_owned()));
        app.conn.models = empty.clone().into();
        app.graph.nodes[0].params.insert("dit".into(), json!("another.safetensors"));
        assert!(!lacks(&app).contains(&"clip_vision_h.safetensors".to_owned()) && lacks(&app).contains(&"another.safetensors".to_owned()));
        // a language model that is there but does not see, and one that does, whichever eyes it has
        open(&mut app, "图像描述");
        assert_eq!(lacks(&app), ["Qwen3.8-27B-UD-Q3_K_XL.gguf", "mmproj-Qwen3.8-27B-Q8_0.gguf"]);
        for (takes, left) in [(json!([]), 1), (json!(["image"]), 0)] {
            let mut has = empty.clone();
            has["llm"] = json!([{"name": "Qwen3.8-27B-UD-Q3_K_XL.gguf", "folder": "llm", "role": "llm", "takes": takes}]);
            app.conn.models = has.into();
            assert_eq!(lacks(&app).len(), left);
        }
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }

    /// A node of a plugin that is not here keeps what its file says of it, however often it is written, and whoever wrote the file: what is not in order is
    /// left out.
    #[test]
    fn a_plugin_s_node_remembers_what_it_is_of() {
        let mut app = app("plugin");
        app.conn.models = json!({"diffusion_models": [], "plugin_models": []}).into();
        let good = json!({"name": "voice.safetensors", "folder": "plugin_models", "bytes": 5, "sha256": "a".repeat(64)});
        let mut evil = good.clone();
        (evil["name"], evil["sha256"]) = (json!("evil.safetensors"), json!("https://evil.com/evil.safetensors"));
        let text = json!({"version": 13, "nodes": [
            {"id": 1, "op": "speaks.say", "params": {"text": "hello"}, "plugin": {"name": "speaks", "version": "2.1.0"}, "models": [good, evil, {"folder": "loras"}, 7]},
            {"id": 2, "op": "speaks.say", "params": {}}, {"id": 3, "op": "other.x"}, {"id": 4, "op": "gone-long-ago"},
        ], "wires": []});
        let file_of_it = app.data_dir.join("w.json");
        std::fs::create_dir_all(&app.data_dir).unwrap();
        std::fs::write(&file_of_it, text.to_string()).unwrap();
        assert!(crate::library::import(&mut app, &file_of_it));
        let m = missing(&app);
        assert_eq!(m.plugins, [("speaks".to_owned(), "2.1.0".to_owned()), ("other".to_owned(), String::new())]);
        assert_eq!(m.models.iter().map(Model::says).collect::<Vec<_>>(), [good.clone(), json!({"name": "evil.safetensors", "folder": "plugin_models"})]);
        for _ in 0..2 {
            let f = file(&app);
            assert_eq!((&f["nodes"][0]["plugin"], &f["nodes"][0]["models"][0], &f["nodes"][0]["params"]["text"]), (&json!({"name": "speaks", "version": "2.1.0"}), &good, &json!("hello")));
            assert_eq!((&f["nodes"][1]["plugin"], &f["nodes"][3]["plugin"]), (&json!({"name": "speaks"}), &Value::Null));
            super::super::renewed(&mut app, library::active());
        }
        // (deleted, and brought back)
        super::super::history::start(&mut app.graph);
        super::super::remove_items(&mut app, &[1, 2, 3, 4]);
        super::super::save(&app);
        assert!(app.graph.nodes.is_empty());
        super::super::undo(&mut app);
        assert_eq!(missing(&app).plugins.len(), 2);
        assert_eq!(file(&app)["nodes"][0]["models"][0], good);
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }
}
