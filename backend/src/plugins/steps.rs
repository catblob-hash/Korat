//! Nodes of a plugin that run a step of this backend's on the language models it describes (docs/plugins.md, "Language models"): `"run": {"language": "load" | "answer"}`, `{"service": "llm"}`.
//! Everything of theirs is written in the definition but what the step does, so its inputs, outputs and options are those the step has, by their keys.

use super::*;

pub struct Step {
    /// `run` in a plugin's definition
    run: (&'static str, &'static str),
    /// the node of this backend's that it is
    pub name: &'static str,
    ins: &'static [&'static str],
    outs: &'static [&'static str],
    options: &'static [&'static str],
}

const STEPS: [Step; 3] = [
    Step { run: ("language", "load"), name: "load-llm", ins: &[], outs: &["llm"], options: &["model", "loras", "args"] },
    Step { run: ("language", "answer"), name: "text-gen", ins: &["llm", "image_1", "image_2", "image_3", "image_4", "images", "video", "prompt", "system"], outs: &["thinking", "reply"], options: &["prompt", "system", "together", "args"] },
    Step { run: ("service", "llm"), name: "llm-serve", ins: &["gateway", "llm"], outs: &[], options: &["enabled", "name", "protocol"] },
];

/// Whether a plugin describes language models: `"language": {"describe": "<function>"}`.
pub fn describes(says: &Value) -> Result<bool, String> {
    match &says["language"] {
        Value::Null => Ok(false),
        Value::Object(o) if o.len() == 1 && o.get("describe").is_some_and(Value::is_string) => Ok(true),
        _ => Err("plugin.json: language: {\"describe\": \"<function>\"}".into()),
    }
}

/// The step a node runs (None: it runs functions, as any other).
pub fn of(n: &Value) -> Result<Option<&'static Step>, String> {
    let Some(r) = n["run"].as_object().filter(|r| STEPS.iter().any(|s| r.contains_key(s.run.0))) else { return Ok(None) };
    let step = STEPS.iter().find(|s| r.len() == 1 && r.get(s.run.0).is_some_and(|v| v == s.run.1));
    step.map(Some).ok_or_else(|| format!("run: {}: the steps are {}", n["run"], STEPS.iter().map(|s| json!({s.run.0: s.run.1}).to_string()).collect::<Vec<_>>().join(", ")))
}

/// Its definition as the library has it.
pub fn node(n: &Value, full: &str, s: &Step, describes: bool) -> Result<Value, String> {
    if !describes {
        return Err(format!("run: {}: a step for a plugin that describes language models (`language`)", s.run.0));
    }
    const MORE: [&str; 3] = ["ends", "anew", "model"];
    only(n, &[&NODE[..], &MORE].concat(), "the node")?;
    if n["title"].as_str().is_none_or(str::is_empty) {
        return Err("no title".into());
    }
    allowed_in(n, &[&VALUES[..], &["llm", "gateway"]].concat(), &[&KINDS[..], &["loras"]].concat(), &[&OPTION[..], &["row"]].concat())?;
    let list = |k: &str| n[k].as_array().into_iter().flatten();
    // (what each LoRA of a list has besides: plain options)
    for o in list("options").filter(|o| !o["row"].is_null()) {
        if o["kind"] != "loras" || !o["row"].is_array() {
            return Err(format!("{}: row: options of a list of LoRAs", o["key"]));
        }
        allowed_in(&json!({"options": o["row"]}), &[], &["toggle", "int", "float", "choice"], &OPTION)?;
    }
    for (side, all) in [("in", s.ins), ("options", s.options)] {
        if let Some(x) = list(side).find(|x| x["kind"] != "link" && !x["key"].as_str().is_some_and(|k| all.contains(&k))) {
            return Err(format!("{side}: {}: the step has {}", x["key"], all.join(", ")));
        }
    }
    if let Some(x) = list("in").find(|x| (x["key"] == "llm") != (x["type"] == "llm") || (x["key"] == "gateway") != (x["type"] == "gateway")) {
        return Err(format!("in: {}: {}", x["key"], x["type"]));
    }
    // (they are taken by their number)
    if !list("out").map(|x| x["key"].as_str().unwrap_or("")).eq(s.outs.iter().copied()) {
        return Err(format!("out: the step gives {}", s.outs.join(", ")));
    }
    if !(n["between"].is_null() && n["written"].is_null()) {
        return Err("between, written: a step has none".into());
    }
    let mut n = n.clone();
    n["key"] = json!(full);
    if n["category"].is_null() {
        n["category"] = json!("插件");
    }
    buttons(&mut n);
    n["run"] = if s.run.0 == "service" { json!({"service": s.run.1}) } else { json!({"backend": full}) };
    Ok(n)
}

/// The test library uses the same definitions as the released plugin.
#[cfg(test)]
pub fn fixture_nodes() -> (Vec<Value>, Map<String, Value>) {
    let mut says: Value = serde_json::from_str(include_str!("../../../plugins/official/language-models/plugin.json")).expect("plugins/official/language-models/plugin.json");
    let name = says["name"].as_str().unwrap_or("").to_owned();
    let nodes = says["nodes"].as_array().into_iter().flatten().map(|n| node(n, &full_key(&name, n["key"].as_str().unwrap_or("")), of(n).ok().flatten().expect("a step"), true).unwrap_or_else(|e| panic!("{}: {e}", n["key"]))).collect();
    (nodes, says["words"]["en"].take().as_object().cloned().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The official plugin's own nodes as the library has them, and what the definition of such a node cannot say.
    #[test]
    fn nodes_that_run_a_step_of_the_backend() {
        let says: Value = serde_json::from_str(include_str!("../../../plugins/official/language-models/plugin.json")).unwrap();
        let file = |s: &Value| vec![("l.wasm".to_owned(), Ok(super::super::tests::wasm(s)))];
        let f = super::super::of(file(&says), true);
        assert!(f.wrong.is_empty(), "{:?}", f.wrong);
        // (under the names they had in workflows, before there was the plugin)
        assert_eq!(f.steps.iter().map(|s| (s.0.as_str(), s.1)).collect::<Vec<_>>(), [("load-llm", "load-llm"), ("text-gen", "text-gen"), ("llm-serve", "llm-serve")]);
        let runs: Vec<Value> = f.plugins[0].nodes.iter().map(|n| n["run"].clone()).collect();
        assert_eq!(runs, [json!({"backend": "load-llm"}), json!({"backend": "text-gen"}), json!({"service": "llm"})]);
        let doc = f.plugins[0].nodes[0]["options"].as_array().unwrap().iter().find(|o| o["key"] == "args_doc").unwrap().clone();
        assert_eq!((&doc["kind"], &doc["opens"], &doc["advanced"]), (&json!("button"), &json!("link"), &json!(true)));
        // a backend without an engine has none of them
        let bare = super::super::of(file(&says), false);
        assert!(bare.wrong.is_empty() && bare.steps.is_empty() && bare.plugins[0].nodes.is_empty() && bare.plugins[0].left.len() == 3, "{:?}", bare.wrong);
        // another plugin's have its name before theirs, whatever they are called
        let mut other = says.clone();
        other["name"] = json!("other");
        assert_eq!(super::super::of(file(&other), true).steps[1], ("other.text-gen".to_owned(), "text-gen"));
        let why = |change: &dyn Fn(&mut Value)| {
            let mut s = says.clone();
            change(&mut s);
            super::super::of(file(&s), true).wrong.pop().unwrap_or_else(|| panic!("taken")).1
        };
        assert!(why(&|s| s["language"] = Value::Null).contains("describes language models"));
        assert!(why(&|s| s["language"] = json!({"describe": "d", "run": "r"})).contains("language:"));
        assert!(why(&|s| s["needs"]["network"] = json!(2)).contains("form 2"));
        assert!(why(&|s| s["nodes"][1]["out"].as_array_mut().unwrap().reverse()).contains("the step gives thinking, reply"));
        assert!(why(&|s| s["nodes"][1]["in"][0]["type"] = json!("text")).contains("llm"));
        assert!(why(&|s| s["nodes"][0]["options"][0]["key"] = json!("path")).contains("the step has"));
        assert!(why(&|s| s["nodes"][0]["options"][1]["row"][0]["kind"] = json!("button")).contains("not \"button\""));
        assert!(why(&|s| s["nodes"][2]["options"][1]["opens"] = json!("address")).contains("no opens"));
        assert!(why(&|s| s["nodes"][0]["renews"] = json!("loras")).contains("no renews"));
        assert!(why(&|s| s["nodes"][0]["run"] = json!({"language": "read"})).contains("run:"));
        assert!(why(&|s| s["nodes"][1] = s["nodes"][0].clone()).contains("two nodes load-llm"));
        assert!(why(&|s| s["nodes"][2]["run"] = json!({"service": "gateway"})).contains("run:"));
    }
}
