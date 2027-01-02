//! The grammars of testdata/shapes.json (made by cat 77's mk_shapes.py; engine/tests/test_grammar.cpp judges the texts beside them by the engine's own reader), and those of replies in
//! messages (shapes_messages.json: `<[N]>` in a text is the token N, that program's last three).
use super::*;

#[test]
fn grammars_as_the_engine_has_judged_them() {
    judged(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/shapes.json"), None);
}

#[test]
fn replies_in_messages_as_the_engine_has_judged_them() {
    judged(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/shapes_messages.json"), Some(Marks { start: 5997, message: 5998, end: 5999 }));
}

fn judged(path: &str, marks: Option<Marks>) {
    let Json::List(mut cases) = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap() else { panic!("a list") };
    let write = std::env::var_os("KORAT_SHAPES_WRITE").is_some();
    let list = |c: &Json, k: &str| match c.get(k) {
        Some(Json::List(l)) => l.clone(),
        _ => Vec::new(),
    };
    let mut wrong = Vec::new();
    for c in &mut cases {
        let name = c.get("name").and_then(Json::str).unwrap().to_owned();
        let lead = c.get("lead").is_some();
        let made = if let Some(m) = marks {
            in_messages(c, m)
        } else if let Some(s) = c.get("schema") {
            schema(s, lead)
        } else if c.get("object").is_some() {
            Ok(object(lead))
        } else if let Some(r) = c.get("regex").and_then(Json::str) {
            regex(r, lead)
        } else if let Some(t) = c.get("tags") {
            structural(t, lead, &|t| (t == "<|im_end|>").then_some(5997))
        } else if c.get("choice").is_some() {
            choice(&list(c, "choice").iter().filter_map(Json::str).map(str::to_owned).collect::<Vec<_>>(), lead)
        } else {
            let tools: Vec<Tool> = list(c, "tools").into_iter().map(|t| Tool::openai(t).unwrap()).collect();
            let must = match c.get("must").and_then(Json::str).unwrap() {
                "any" => Must::Call(None),
                "fit" => Must::Fit,
                n => Must::Call(Some(n.to_owned())),
            };
            let way = match c.get("way").and_then(Json::str) {
                None => Way::Tags,
                Some("hermes") => Way::Hermes,
                // (the judging program's last tokens)
                Some(_) => Way::Names { calls: 5997, args: 5998 },
            };
            calls(way, &tools, &must, matches!(c.get("many"), Some(Json::Leaf(Value::Bool(true)))), c.get("or"))
        };
        match (c.get("refused").and_then(Json::str), made) {
            (Some(why), Err(e)) if e.contains(why) => {}
            (Some(why), r) => wrong.push(format!("{name}: {why} expected, {r:?}")),
            (None, Err(e)) => wrong.push(format!("{name}: {e}")),
            (None, Ok(g)) if write => {
                let Json::Map(m) = c else { unreachable!() };
                m.retain(|(k, _)| k != "grammar");
                m.push(("grammar".into(), Json::Leaf(g.into())));
            }
            (None, Ok(g)) => {
                if c.get("grammar").and_then(Json::str) != Some(&g) {
                    wrong.push(format!("{name}: another grammar than the judged one:\n{g}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    if write {
        std::fs::write(path, format!("[\n{}\n]\n", cases.iter().map(Json::dump).collect::<Vec<_>>().join(",\n"))).unwrap();
    }
}

fn in_messages(c: &Json, m: Marks) -> Out<String> {
    let list = |k: &str| if let Some(Json::List(l)) = c.get(k) { l.clone() } else { Vec::new() };
    let yes = |k: &str| c.get(k) == Some(&Json::Leaf(true.into()));
    let tools: Vec<Tool> = list("tools").into_iter().map(|t| Tool::openai(t).unwrap()).collect();
    let must = match c.get("must").and_then(Json::str) {
        Some("fit") => Must::Fit,
        Some("any") | None => Must::Call(None),
        Some(n) => Must::Call(Some(n.to_owned())),
    };
    let form = if let Some(s) = c.get("schema") {
        Some(schema(s, false)?)
    } else if c.get("choice").is_some() {
        Some(choice(&list("choice").iter().filter_map(Json::str).map(str::to_owned).collect::<Vec<_>>(), false)?)
    } else {
        c.get("grammar_given").and_then(Json::str).map(str::to_owned)
    };
    let what = match (&form, c.get("or")) {
        (Some(f), _) => Reply::Form(f),
        (None, Some(s)) => Reply::Either(s),
        (None, None) => Reply::Calls(&must),
    };
    messages(m, yes("opened"), &tools, &what, yes("many"))
}
