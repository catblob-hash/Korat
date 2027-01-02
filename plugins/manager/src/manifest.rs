pub struct Plugin {
    pub name: String,
    pub id: String,
    pub bytes: Arc<[u8]>,
    /// The definitions, checked, as the library has them.
    nodes: Vec<Value>,
    /// Those that need a backend with an engine, where this has none.
    left: Vec<String>,
    /// The model files it knows where to find.
    models: Vec<korat_plugin_host::source::Model>,
    pub says: Value,
}

/// A node that runs here.
#[derive(Clone, Debug, PartialEq)]
pub struct Here {
    pub plugin: String,
    pub name: String,
    pub function: String,
    pub dialogue: bool,
    pub bands: Option<u32>,
    pub whole: Vec<String>,
    pub outs: Vec<String>,
}

#[derive(Default)]
pub struct Found {
    pub plugins: Vec<Plugin>,
    /// A file, and why it is not one of them.
    pub wrong: Vec<(String, String)>,
    /// by the library's key
    pub here: Vec<(String, Here)>,
    /// Nodes that run a step of this backend's on the language models a plugin describes, by the library's key: which step.
    pub steps: Vec<(String, &'static str)>,
}

/// Nodes that were Korat's own and are a plugin's now: they keep the names they have in workflows, without the plugin's before them, and a front end that misses one knows which plugin has it.
pub const MOVED: [(&str, &str); 3] = [
    ("load-llm", "language-model-executor"), ("text-gen", "language-model-executor"),
    ("llm-serve", "language-model-executor"),
];

/// Saved workflows keep the original node names across plugin renames.
fn full_key(plugin: &str, key: &str) -> String {
    let prefix = source::workflow_prefix(plugin);
    if prefix == "pictures" || MOVED.contains(&(key, source::current_id(plugin))) {
        key.to_owned()
    } else {
        format!("{prefix}.{key}")
    }
}

/// Compact, searchable metadata for a node in a particular plugin version.
/// The public key is the one used on a workflow wire.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct NodeDetail {
    pub key: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub en: String,
}

impl NodeDetail {
    pub fn qualify(&mut self, plugin: &str) -> bool {
        let key = self.key.split_once('.').and_then(|(prefix, key)|
            (prefix == plugin || prefix == source::workflow_prefix(plugin)).then_some(key)).unwrap_or(&self.key);
        if !is_name(key) || self.title.trim().is_empty() {
            return false;
        }
        if !self.en.trim().is_empty() {
            self.title.clone_from(&self.en);
        }
        self.key = full_key(plugin, key);
        true
    }
}

/// Works for disabled plugins too. Reading node names never executes a module.
pub fn node_details(says: &Value) -> Vec<NodeDetail> {
    static ENGLISH: OnceLock<Value> = OnceLock::new();
    let name = says["name"].as_str().unwrap_or("");
    says["nodes"].as_array().into_iter().flatten().filter_map(|n| {
        let title = n["title"].as_str()?;
        let en = says["words"]["en"][title].as_str().or_else(|| {
            if source::workflow_prefix(name) != "pictures" { return None; }
            let words = ENGLISH.get_or_init(|| serde_json::from_str(include_str!("../../../backend/nodes/words/en.json")).expect("nodes/words/en.json"));
            words[title].as_str()
        });
        let mut detail = NodeDetail { key: n["key"].as_str()?.to_owned(), title: title.to_owned(), en: en.unwrap_or_default().to_owned() };
        detail.qualify(name).then_some(detail)
    }).collect()
}

/// The addresses outside Korat's list that a plugin's functions ask, or that its links lead to: its user is asked about them.
pub fn outside(says: &Value) -> Vec<String> {
    let list = |v: &Value| match v { Value::Array(l) => l.clone(), Value::Null => vec![], one => vec![one.clone()] };
    let mut all: Vec<String> = Vec::new();
    for n in list(&says["nodes"]) {
        let asks = list(&n["run"]).into_iter().flat_map(|s| list(&s["net"])).filter(|s| !s.as_str().is_some_and(korat_plugin_host::sites::site));
        let links = list(&n["options"]).into_iter().filter(|o| o["kind"] == "link").map(|o| o["url"].clone()).filter(|u| !u.as_str().is_some_and(korat_plugin_host::sites::page));
        for s in asks.chain(links).filter_map(|s| s.as_str().map(str::to_owned)) {
            if !all.contains(&s) {
                all.push(s);
            }
        }
    }
    all
}

pub fn read(p: &std::path::Path) -> std::io::Result<Vec<u8>> {
    if std::fs::metadata(p)?.len() > korat_plugin_host::LARGEST as u64 {
        return Err(std::io::Error::other(format!("larger than {} MB", korat_plugin_host::LARGEST >> 20)));
    }
    std::fs::read(p)
}

/// The engine is required for model operations. Plain backend functions run in the Wasm host.
fn parse_files(files: Vec<(String, std::io::Result<Vec<u8>>)>, engine: bool, client: bool, folder: Option<&std::path::Path>) -> Found {
    let mut f = Found::default();
    for (file, bytes) in files {
        type One = (Plugin, Vec<(String, Here)>, Vec<(String, &'static str)>);
        let one = || -> Result<One, String> {
            let bytes = bytes.map_err(|e| e.to_string())?;
            let r = korat_plugin_host::read(&bytes)?;
            let name = r.says["name"].as_str().filter(|n| is_name(n)).ok_or("plugin.json: name: small letters, digits and hyphens")?.to_owned();
            if let Some(dir) = folder {
                crate::store::check_activation(dir, &r, bytes.len())?;
            }
            if name == crate::store::folder::DISABLED {
                return Err(format!("plugin.json: name: {name} is a folder's"));
            }
            if f.plugins.iter().any(|p| p.name == name) {
                return Err(format!("there is a plugin {name} already"));
            }
            let models = brings::models(&r.says)?;
            brings::workflows(&r.says)?;
            let describes = steps::describes(&r.says)?;
            if let Some(why) = crate::kernels::lacks(&r.says["needs"]) {
                return Err(why);
            }
            let (mut nodes, mut here, mut left, mut own) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let picture = source::workflow_prefix(&name) == "pictures";
            if !r.says["pictures"].is_null() || picture {
                // Picture workflows have their own stable node keys.
                if !picture || r.says["pictures"] != json!({"lower":"lower"}) {
                    return Err("plugin.json: expected the pictures plugin's lower function".into());
                }
                let said = r.says["nodes"].as_array().filter(|l| !l.is_empty()).ok_or("plugin.json: no picture nodes")?;
                if said != pictures::nodes() {
                    return Err("plugin.json: incompatible picture node definitions".into());
                }
                if engine {
                    nodes.extend(pictures::definitions());
                } else {
                    left.extend(said.iter().filter_map(|v| v["key"].as_str().map(str::to_owned)));
                }
                return Ok((Plugin { name, id: r.id, bytes: bytes.into(), nodes, left, models, says: r.says }, here, own));
            }
            let mut keys = std::collections::HashSet::new();
            for n in r.says["nodes"].as_array().filter(|l| !l.is_empty()).ok_or("plugin.json: no nodes")? {
                let key = n["key"].as_str().filter(|k| is_name(k)).ok_or("plugin.json: key: small letters, digits and hyphens")?;
                if !keys.insert(key) {
                    return Err(format!("two nodes {key}"));
                }
                if let Some(step) = steps::of(n).map_err(|e| format!("{key}: {e}"))? {
                    let n = steps::node(n, &full_key(&name, key), step, describes).map_err(|e| format!("{key}: {e}"))?;
                    if engine {
                        own.push((full_key(&name, key), step.name));
                        nodes.push(n);
                    } else {
                        left.push(key.to_owned());
                    }
                    continue;
                }
                let Some((n, h)) = node(n, &name, key, &r.id, engine, client).map_err(|e| format!("{key}: {e}"))? else {
                    left.push(key.to_owned());
                    continue;
                };
                let full = full_key(&name, key);
                here.extend(h.map(|h| (full, h)));
                nodes.push(n);
            }
            Ok((Plugin { name, id: r.id, bytes: bytes.into(), nodes, left, models, says: r.says }, here, own))
        };
        match one() {
            Ok((p, here, own)) => {
                f.plugins.push(p);
                f.here.extend(here);
                f.steps.extend(own);
            }
            Err(e) => f.wrong.push((file, e)),
        }
    }
    f
}

pub fn is_name(s: &str) -> bool {
    (1..=40).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') && !s.starts_with('-')
}

/// What goes into a plugin's functions and comes out of them; what one that runs here has.
const VALUES: [&str; 13] = ["image", "mask", "text", "number", "bool", "audio", "video", "mesh", "rig", "splat", "motion", "midi", "file"];
const VALUES_HERE: [&str; 5] = ["image", "mask", "text", "audio", "number"];
/// What comes out: data of these kinds and nothing that could be more than it says. A file could hold a program; files are written by Korat.
const GIVES: [&str; 8] = ["image", "mask", "text", "number", "bool", "audio", "mesh", "rig"];

/// All a plugin's definition can say. What is not here is refused, so that a plugin has Korat do nothing for it but show its node and carry its inputs
/// and outputs: no button that opens an address with its values in it, no list of the user's keys, no gateway's address, no model's settings.
const NODE: [&str; 13] = ["key", "title", "category", "about", "icon", "width", "in", "out", "between", "options", "written", "refuse", "run"];
const SLOT: [&str; 10] = ["key", "name", "type", "optional", "more", "option", "show", "insist", "as", "with"];
const OPTION: [&str; 19] = ["key", "name", "kind", "lines", "min", "max", "step", "start", "of", "from", "auto", "fits", "fill", "strict", "called", "socket", "show", "advanced", "form"];
const KINDS: [&str; 10] = ["text", "int", "float", "choice", "toggle", "color", "seed", "file", "link", "loras"];
/// A link is what is written in the plugin's file, for everybody the same: no expression has a part in where it leads, in what it is called or in
/// whether it is there (one shown of a thousand would tell as much as an address made up).
const LINK: [&str; 5] = ["key", "kind", "name", "url", "advanced"];

/// The most addresses one node asks.
const SITES: usize = 16;

/// A node with the network: the addresses it asks are written in its definition, and it sees none of its user's data. Nothing goes into it, it lists
/// none of the user's files and none is picked on it, and no wire reaches its options; what it knows is what is typed on it. The app looks again
/// (`graph/library.rs`), and the sandbox runs no function that has both.
fn asks(o: &mut Map<String, Value>, last: &Value, here: bool, steps: usize) -> Result<(), String> {
    let list = last["net"].as_array().filter(|l| (1..=SITES).contains(&l.len())).ok_or_else(|| format!("net: a list of 1 to {SITES} addresses"))?;
    if let Some(x) = list.iter().find(|x| !x.as_str().is_some_and(korat_plugin_host::base)) {
        return Err(format!("net: {x} is not https://<host>/<path>, written out"));
    }
    if here {
        return Err("net: a function with the network runs with the app".into());
    }
    if steps > 0 || !last["bands"].is_null() || o.get("in").is_some_and(|l| l.as_array().is_none_or(|l| !l.is_empty())) || o.contains_key("written") {
        return Err("net: a node with the network has no inputs and one step: it sees what is typed on it, and nothing else".into());
    }
    for x in o.get_mut("options").and_then(Value::as_array_mut).into_iter().flatten().filter(|x| x["kind"] != "link") {
        if x["kind"] == "file" || !x["from"].is_null() || x["socket"] == true {
            return Err(format!("net: {}: a node with the network has no files, no lists of them and no wires into its options", x["key"]));
        }
        x["socket"] = json!(false);
    }
    Ok(())
}

fn only(v: &Value, fields: &[&str], what: &str) -> Result<(), String> {
    match v.as_object().and_then(|o| o.keys().find(|k| !k.starts_with('_') && !fields.contains(&k.as_str()))) {
        Some(k) => Err(format!("{what}: a plugin has no {k}")),
        None if v.is_object() => Ok(()),
        None => Err(format!("{what}: no definition")),
    }
}

fn allowed(n: &Value) -> Result<(), String> {
    only(n, &NODE, "the node")?;
    allowed_in(n, &VALUES, &KINDS, &OPTION)
}

/// ... its slots of these types and its options of these kinds, with these fields.
fn allowed_in(n: &Value, types: &[&str], kinds: &[&str], fields: &[&str]) -> Result<(), String> {
    let list = |k: &str| n[k].as_array().into_iter().flatten();
    for s in list("in").chain(list("out")).chain(list("between")) {
        only(s, &SLOT, "an input or output")?;
        let tys = s["type"].as_array().map_or_else(|| vec![&s["type"]], |l| l.iter().collect());
        if let Some(t) = tys.iter().find(|t| !t.as_str().is_some_and(|t| types.contains(&t))) {
            return Err(format!("{}: a plugin's node takes and gives {}, not {t}", s["key"], types.join(", ")));
        }
    }
    for o in list("options") {
        if o["kind"] == "link" {
            only(o, &LINK, "a link")?;
            if !o["name"].is_string() || !(o["advanced"].is_null() || o["advanced"].is_boolean()) || o["url"].as_str().and_then(korat_plugin_host::address).is_none() {
                return Err(format!("{}: a link has a name and an https address of a page on the web, both written out", o["key"]));
            }
            continue;
        }
        only(o, fields, "an option")?;
        if !o["kind"].as_str().is_some_and(|k| kinds.contains(&k)) {
            return Err(format!("{}: a plugin's option is {}, not {}", o["key"], kinds.join(", "), o["kind"]));
        }
        // (`keys`: the names of the user's keys)
        if o["from"] == "keys" {
            return Err(format!("{}: a plugin does not see the user's keys", o["key"]));
        }
        // (the app keeps a node's LoRAs under this name)
        if o["kind"] == "loras" && (o["key"] != "loras" || o["from"].is_null()) {
            return Err(format!("{}: an option of the kind loras is called loras, and has a list to choose from (from)", o["key"]));
        }
    }
    Ok(())
}

/// A definition as the library has it: its key and its steps made whole, and how the function runs that runs here, if one does. Which side a function
/// is on is said at the function (`on`), so a plugin has both, and a node can go from one side to the other and back.
/// None: a node with a function for a backend with an engine, on one that has none.
#[allow(clippy::type_complexity)]
fn node(n: &Value, plugin: &str, key: &str, id: &str, engine: bool, client: bool) -> Result<Option<(Value, Option<Here>)>, String> {
    allowed(n)?;
    let mut n = n.clone();
    let full = full_key(plugin, key);
    let o = n.as_object_mut().ok_or("no definition")?;
    if o.get("title").and_then(Value::as_str).is_none_or(str::is_empty) {
        return Err("no title".into());
    }
    o.insert("key".into(), json!(full));
    o.entry("category").or_insert(json!("插件"));
    let steps = match o.remove("run") {
        None | Some(Value::Null) => vec![json!({"plugin": key})],
        Some(Value::Array(l)) if !l.is_empty() => l,
        Some(one) => vec![one],
    };
    // (the kinds of what is in a list of slots)
    let kinds = |o: &Map<String, Value>, side: &str| -> Vec<(String, Vec<String>)> {
        let of = |s: &Value| s["type"].as_array().map_or_else(|| vec![&s["type"]], |l| l.iter().collect()).into_iter().filter_map(|t| t.as_str().map(str::to_owned)).collect();
        o.get(side).and_then(Value::as_array).into_iter().flatten().map(|s| (s["key"].as_str().unwrap_or("").to_owned(), of(s))).collect()
    };
    let (ins, outs, between) = (kinds(o, "in"), kinds(o, "out"), kinds(o, "between"));
    let functions = steps.iter().filter(|s| s["plugin"].is_string()).count();
    let first = steps.iter().position(|s| s["app"].is_null()).ok_or("run: steps of the app's first, and then functions of the plugin's (or a node of the backend's)")?;
    let mut runs = None;
    let mut whole_run = Vec::new();
    for (at, mut s) in steps.iter().cloned().enumerate() {
        if s["app"].is_string() && at < first {
            whole_run.push(s);
            continue;
        }
        let there = |l: &[Value]| l.iter().any(|x| x["backend"].is_string());
        if s["backend"].is_string() {
            if !engine { return Ok(None); }
            if there(&whole_run) {
                return Err("run: one step at most is on the backend".into());
            }
            whole_run.push(s);
            continue;
        }
        let function = s["plugin"].as_str().ok_or("run: steps of the app's first, and then functions of the plugin's (or a node of the backend's)")?.to_owned();
        let here = match s.as_object_mut().and_then(|s| s.remove("on")) {
            None => false,
            Some(v) if v == "app" => false,
            Some(v) if v == "backend" => true,
            Some(_) => return Err(format!("{function}: on: app or backend")),
        };
        if let Some(t) = outs.iter().chain(&between).flat_map(|x| &x.1).find(|t| !GIVES.contains(&t.as_str())) {
            return Err(format!("{function}: a plugin's function gives {}, not {t}", GIVES.join(", ")));
        }
        let whole: Vec<String> = s["whole"].as_array().into_iter().flatten().filter_map(|k| k.as_str().map(str::to_owned)).collect();
        if let Some(k) = whole.iter().find(|k| !ins.iter().chain(&outs).chain(&between).any(|x| x.0 == **k)) {
            return Err(format!("whole: no input {k}"));
        }
        let bands = match &s["bands"] {
            Value::Null => None,
            v => Some(v.as_u64().filter(|m| *m <= 4096).ok_or("bands: rows, 0 to 4096")? as u32),
        };
        if s["reads"].as_array().is_some_and(|l| l.iter().any(|x| x != "inputs" && x != "outputs")) || !(s["reads"].is_null() || s["reads"].is_array()) {
            return Err(format!("{function}: reads: inputs, outputs"));
        }
        // (the 3D models it has as data, not as the file they came in)
        let meshes = |k: &Value| k.as_str().is_some_and(|k| ins.iter().chain(&between).any(|x| x.0 == k && x.1.iter().any(|t| t == "mesh")));
        if !s["data"].is_null() && !s["data"].as_array().is_some_and(|l| l.iter().all(meshes)) {
            return Err(format!("{function}: data: inputs that take a mesh"));
        }
        if !s["net"].is_null() {
            asks(o, &s, here, steps.len() - 1)?;
        }
        if !here {
            s.as_object_mut().unwrap().remove("model_files");
            s["module"] = json!(id);
            whole_run.push(s);
            continue;
        }
        if there(&whole_run) {
            return Err("run: one step at most is on the backend".into());
        }
        if !s["reads"].is_null() {
            return Err(format!("{function}: reads: the assets are with the app: a function there hands them on"));
        }
        // (alone it is all the node has: what it cannot take or give, nobody does. A file is picked on the computer its user sits at)
        if functions == 1 && first == at {
            for (side, all) in [("takes", &ins), ("gives", &outs)] {
                if let Some((k, _)) = all.iter().find(|x| x.1.iter().any(|t| !VALUES_HERE.contains(&t.as_str()))) {
                    return Err(format!("{k}: a function on the backend {side} {}", VALUES_HERE.join(", ")));
                }
            }
            if let Some(x) = o.get("options").and_then(Value::as_array).into_iter().flatten().find(|x| x["kind"] == "file") {
                return Err(format!("{}: a file is picked on the user's computer: a function on the backend reads the model folders and the plugin's own", x["key"]));
            }
        }
        let names = outs.iter().chain(&between).map(|x| x.0.clone()).collect();
        let dialogue = match s.get("form") {
            None => false,
            Some(v) if v == "dialogue" && steps.len() == 1 && between.is_empty() && bands.is_none() &&
                s["net"].is_null() && whole.is_empty() && ins.iter().all(|(k, types)| match k.as_str() {
                    "text" => types == &["text"],
                    "before" | "mend" => types == &["audio"],
                    _ => false,
                }) && outs == [("audio".into(), vec!["audio".into()]), ("subtitles".into(), vec!["text".into()])] => true,
            _ => return Err(format!("{function}: unknown execution form or incompatible slots")),
        };
        if dialogue && !engine {
            return Ok(None);
        }
        if client {
            s["model_files"] = json!(true);
            // Standalone Wasm needs no model or process. Keep its original inputs,
            // whole/bands and file permissions, and execute it in the app sandbox.
            s["module"] = json!(id);
            whole_run.push(s);
            continue;
        }
        runs = Some(Here { plugin: id.to_owned(), name: plugin.to_owned(), function, dialogue, bands, whole, outs: names });
        let mut step = json!({"backend": full});
        if let Some(i) = s.get("in") {
            step["in"] = i.clone();
        }
        whole_run.push(step);
    }
    buttons(&mut n);
    n["run"] = if whole_run.len() == 1 { whole_run.remove(0) } else { Value::Array(whole_run) };
    Ok(Some((n, runs)))
}

/// A file: the system's dialog. A link: a button of the app's that opens the system's browser, with the host it leads to written on it.
fn buttons(n: &mut Value) {
    for x in n.get_mut("options").and_then(Value::as_array_mut).into_iter().flatten() {
        let opens = match x["kind"].as_str() {
            Some("file") => "pick",
            Some("link") => "link",
            _ => continue,
        };
        (x["kind"], x["opens"]) = (json!("button"), json!(opens));
    }
}

/// Puts the plugins into a library: their nodes behind its own, their categories and words where it has none.
pub fn put(all: &mut Value, f: &Found) {
    let mut add = |at: &str, v: Value| {
        if let Some(l) = all[at].as_array_mut() {
            if !l.contains(&v) {
                l.push(v);
            }
        }
    };
    for p in &f.plugins {
        for n in &p.nodes {
            add("categories", n["category"].clone());
            add("nodes", n.clone());
        }
    }
    all["moved"] = MOVED.iter().map(|(k, p)| ((*k).to_owned(), json!(p))).collect::<Map<_, _>>().into();
    for e in source::EXECUTORS.iter() {
        for key in &e.keys {
            all["moved"][key] = json!(e.id);
        }
    }
    for n in pictures::nodes() {
        all["moved"][n["key"].as_str().unwrap()] = json!(pictures::NAME);
    }
    let models: Vec<Value> = f.plugins.iter().flat_map(|p| &p.models).map(|m| m.says()).collect();
    if !models.is_empty() {
        match all["models"].as_array_mut() {
            Some(l) => l.extend(models),
            None => all["models"] = models.into(),
        }
    }
    // (the title of a plugin is what its workflows are listed under)
    if let Some(l) = all.get_mut("workflows").and_then(Value::as_array_mut) {
        for p in &f.plugins {
            for w in p.says["workflows"].as_array().into_iter().flatten() {
                let mut w = w.clone();
                w["plugin"] = p.says["title"].as_str().filter(|t| !t.is_empty()).unwrap_or(&p.name).into();
                l.push(w);
            }
        }
    }
    for p in &f.plugins {
        for (tongue, words) in p.says["words"].as_object().into_iter().flatten() {
            if let Some(has) = all["words"].as_object_mut().and_then(|w| w.entry(tongue).or_insert_with(|| json!({})).as_object_mut()) {
                for (k, v) in words.as_object().into_iter().flatten().filter(|x| x.1.is_string()) {
                    has.entry(k).or_insert_with(|| v.clone());
                }
            }
        }
    }
    if !f.plugins.is_empty() {
        if let Some(en) = all["words"]["en"].as_object_mut() {
            en.entry("插件").or_insert(json!("Plugins"));
        }
        all["plugins"] = f.plugins.iter().map(|p| json!({"name": p.name, "version": p.says["version"], "about": p.says["about"], "module": p.id, "bytes": p.bytes.len()})).collect();
    }
    if !f.wrong.is_empty() {
        all["plugins_wrong"] = f.wrong.iter().map(|(file, why)| json!({"file": file, "why": why})).collect();
    }
}

fn describe(folder: Option<&std::path::Path>, f: &Found, lies: &[crate::store::folder::Lies]) -> Value {
    let (mut all, mut wrong) = (Vec::new(), Vec::new());
    for l in lies {
        if let Some(why) = l.problem(&f.wrong) {
            wrong.push(json!({"file": l.file, "why": why, "enabled": l.enabled, "bytes": l.bytes}));
            continue;
        }
        let mut o = crate::store::folder::says(l);
        if let Some(p) = f.plugins.iter().find(|p| l.enabled && o["module"] == p.id.as_str()) {
            o["nodes"] = p.nodes.iter().map(|n| n["key"].clone()).collect();
            o["need_an_engine"] = json!(p.left);
        }
        all.push(o);
    }
    json!({"store": true, "folder": folder, "plugins": all, "wrong": wrong})
}
