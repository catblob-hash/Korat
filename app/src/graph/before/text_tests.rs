//! The nodes of before do the same as the ones they become: what the code of before gave (its own is kept here, as short as it goes)
//! against what comes out of the graph that is made of the node.

use std::collections::HashMap;

use super::super::super::local::{self, Own};
use super::super::n_text::{Py, format_spec, py_str_repr};
use super::*;

/// A graph with a node of before: `values` in it, `wired` into its inputs (by their names), each output seen in a Preview.
struct Case {
    g: Graph,
    /// What comes out of the nodes that stand for whatever was wired.
    fed: HashMap<u64, Data>,
    seen: Vec<u64>,
    id: u64,
}

fn case(op: Op, values: &[(&str, Value)], wired: &[(&str, Data)]) -> Case {
    let mut g = Graph::default();
    let id = g.add(op, 400.0, 100.0);
    set(&mut g, id, values);
    let mut fed = HashMap::new();
    for (name, d) in wired {
        let from = match d.ty() {
            Ty::Number => Op::Number,
            Ty::Bool => Op::Boolean,
            Ty::Image => Op::SolidImage,
            Ty::Mask => Op::SolidMask,
            _ => Op::TextBox,
        };
        let from = g.add(from, 0.0, 0.0);
        fed.insert(from, d.clone());
        g.connect(from, 0, id, input_at(op, name).unwrap_or_else(|| panic!("{name}"))).unwrap();
    }
    let seen = (0..def(op).outputs.len()).map(|o| {
        let p = g.add(Op::Preview, 800.0, 0.0);
        g.connect(id, o, p, 0).unwrap();
        p
    }).collect();
    Case { g, fed, seen, id }
}

impl Case {
    fn renewed(mut self) -> Case {
        renew(&mut self.g);
        for n in &self.g.nodes {
            assert!(!def(n.op).title.is_empty(), "{:?} is of before", n.op);
            assert!(n.op == shapes::of(n.op, &n.text(if n.op.key() == "expression" { "expression" } else { "text" })), "a node is what is written in it");
        }
        // (nothing happens to it a second time)
        let all = |g: &Graph| (g.nodes.iter().map(|n| (n.id, n.op, n.params.clone())).collect::<Vec<_>>(), g.wires.clone());
        let was = all(&self.g);
        super::super::renew(&mut self.g);
        assert_eq!(all(&self.g), was);
        self
    }

    fn made(&self, (id, out): (u64, usize)) -> Result<Data, String> {
        if let Some(d) = self.fed.get(&id) {
            return Ok(d.clone());
        }
        let n = self.g.node(id).unwrap();
        let ins = def(n.op).inputs.iter().enumerate().map(|(p, s)| match self.g.input_of(id, p) {
            Some(from) => {
                let d = self.made(from)?;
                let ty = s.as_which(d.ty());
                d.convert(ty).map(Some).ok_or_else(|| format!("{} does not go into {}", s.name, ty.name()))
            }
            None if s.optional => Ok(None),
            None => Err(format!("{} is not wired", s.name)),
        }).collect::<Result<Vec<_>, String>>()?;
        let dirs = local::Dirs { outputs: std::env::temp_dir(), temp: std::env::temp_dir(), inputs: std::env::temp_dir(), origin: None };
        let outs = local::run_node(def(n.op), &n.params, &ins, Own::default(), &dirs)?.outs;
        outs.into_iter().nth(out).flatten().ok_or_else(|| "nothing".into())
    }

    /// What is seen of an output, in words.
    fn says(&self, out: usize) -> Result<Vec<String>, String> {
        self.made(self.g.input_of(self.seen[out], 0).ok_or("its wire is gone")?).map(|d| d.words())
    }

    fn numbers(&self, out: usize) -> Vec<f64> {
        match self.made(self.g.input_of(self.seen[out], 0).unwrap()).unwrap() {
            Data::Number(v) => v,
            other => panic!("{other:?}"),
        }
    }

    fn text(&self, key: &str) -> String {
        say(&self.g, self.id, key)
    }

    fn op(&self) -> Op {
        self.g.node(self.id).unwrap().op
    }
}

fn texts(v: &[&str]) -> Data {
    Data::Text(v.iter().map(|s| (*s).to_owned()).collect())
}

fn some(rng: &mut fastrand::Rng, of: &[&str], most: usize) -> String {
    (0..rng.usize(0..=most)).map(|_| of[rng.usize(0..of.len())]).collect()
}

/// Every node of before has the inputs, outputs and options the releases' files have.
#[test]
fn they_are_as_the_releases_had_them() {
    let mut mine = Vec::new();
    super::defs(&mut mine);
    for (release, nodes) in [("1.0.0", include_str!("../testdata/nodes-1.0.0.json")), ("12-23", include_str!("../testdata/nodes-20261223.json"))] {
        let list: Value = serde_json::from_str(nodes).unwrap();
        for d in &mine {
            let k = list["nodes"].as_array().unwrap().iter().find(|k| k["op"] == d.key).unwrap_or_else(|| panic!("{release} has no {}", d.key));
            let d = def(d.op);
            let ins: Vec<Value> = d.inputs.iter().map(|s| json!([slot_id(s), format!("{:?}", s.ty)])).collect();
            let outs: Vec<Value> = d.outputs.iter().map(|s| json!(format!("{:?}", s.ty))).collect();
            let widgets: Vec<&str> = d.widgets.iter().map(W::key).collect();
            let has: Vec<&str> = k["w"].as_array().unwrap().iter().map(|w| w[0].as_str().unwrap()).collect();
            let had = k["in"].as_array().unwrap();
            assert_eq!((&ins[..had.len()], &json!(outs), &widgets[..has.len()]), (&had[..], &k["out"], &has[..]), "{release}: {}", d.key);
            // (Concatenate Text got its last option after them)
            let since = usize::from(d.op == Op::TextConcat);
            assert_eq!((ins.len() - had.len(), widgets.len() - has.len()), (since, since), "{release}: {}", d.key);
        }
    }
}

/// Text as it was.
fn text_node(text: &str, split: bool, one: Option<&[&str]>, two: Option<&[&str]>) -> Vec<String> {
    let base: Vec<String> = if split { text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect() } else { vec![text.trim().to_owned()] };
    let base = if base.is_empty() { vec![String::new()] } else { base };
    let n = base.len().max(one.map_or(0, <[&str]>::len)).max(two.map_or(0, <[&str]>::len));
    (0..n)
        .map(|k| {
            let mut s = base[k % base.len()].clone();
            for (mark, list) in [("{1}", one), ("{2}", two)] {
                let Some(v) = list else { continue };
                let item = v[k % v.len()];
                if s.contains(mark) {
                    s = s.replace(mark, item);
                } else {
                    s = if s.trim().is_empty() { item.to_owned() } else { format!("{s}, {item}") };
                }
            }
            s
        })
        .collect()
}

#[test]
fn a_text_says_what_it_said() {
    let mut rng = fastrand::Rng::with_seed(1);
    let of = ["{1}", "{2}", "{", "}", "{{1}}", "cat", " ", "，", "{foo}", "{{foo}}", "\n", "{1:d}", "{a|b}", "{\"k\": 1}", "{foo:.2f}"];
    let lists: [&[&str]; 3] = [&["one"], &["x", "y"], &["猫", "狗", "鸟"]];
    for _ in 0..5000 {
        let (t, split) = (some(&mut rng, &of, 7), rng.bool());
        let mut list = || rng.bool().then(|| lists[rng.usize(0..3)]);
        let (one, two) = (list(), list());
        let wired: Vec<(&str, Data)> = [("文本1", one), ("文本2", two)].into_iter().filter_map(|(k, v)| Some((k, texts(v?)))).collect();
        let c = case(Op::Text, &[("text", json!(t)), ("split", json!(split))], &wired).renewed();
        assert_eq!(c.says(0).unwrap(), text_node(&t, split, one, two), "{t:?} {split} {one:?} {two:?} → {:?}", c.text("text"));
    }
    // as a person would write it
    let c = |t: &str, split: bool, wired: &[(&str, Data)]| case(Op::Text, &[("text", json!(t)), ("split", json!(split))], wired).renewed();
    assert_eq!(c("a cat", false, &[("文本1", texts(&["x"]))]).text("text"), "a cat, {1}");
    assert_eq!(c("a\n\nb {1}", true, &[("文本1", texts(&["x"])), ("文本2", texts(&["y"]))]).text("text"), "a, {1}, {2}\nb {1}, {2}");
    assert_eq!(c("", false, &[("文本2", texts(&["x"]))]).text("text"), "{2}");
    assert_eq!(c("no wire {1}", false, &[]).text("text"), "no wire {1}");
}

#[test]
fn a_text_that_came_over_a_wire() {
    let run = |wired: &[(&str, Data)], split: bool| {
        let c = case(Op::Text, &[("text", json!("typed, not seen")), ("split", json!(split))], wired).renewed();
        (c.says(0).unwrap(), c.g.nodes.len())
    };
    assert_eq!(run(&[("text", texts(&["a {x} {{y}}\nb"]))], false), (vec!["a {x} {{y}}\nb".into()], 3));
    assert_eq!(run(&[("text", texts(&["a\n\nb"]))], true).0, ["a", "b"]);
    assert_eq!(run(&[("text", texts(&["a", "b"])), ("文本1", texts(&["x"]))], false).0, ["a, x", "b, x"]);
    assert_eq!(run(&[("text", texts(&["a\nb\nc"])), ("文本1", texts(&["x"])), ("文本2", texts(&["y", "z"]))], true).0, ["a, x, y", "b, x, z", "c, x, y"]);
    // one with the marks in it, as another Text has them
    let mut c = case(Op::Text, &[], &[("文本1", texts(&["cat", "dog"]))]);
    let lines = c.g.add(Op::Text, 0.0, 0.0);
    set(&mut c.g, lines, &[("text", json!("photo of a {1}\npainting of a {1}")), ("split", json!(true))]);
    wire(&mut c.g, (lines, 0), c.id, "text");
    assert_eq!(c.renewed().says(0).unwrap(), ["photo of a cat", "painting of a dog"]);
}

/// Format Text as it was: Python's.
fn format(template: &str, get: &dyn Fn(&str) -> Option<Py>) -> Option<String> {
    let str_of = |v: &Py| match v {
        Py::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
        v => format_spec(v, "").unwrap(),
    };
    let (mut out, mut rest) = (String::new(), template);
    while let Some(c) = rest.chars().next() {
        if rest.starts_with("{{") || rest.starts_with("}}") {
            out.push(c);
            rest = &rest[2..];
        } else if c == '}' {
            return None;
        } else if c == '{' {
            let (field, after) = rest[1..].split_once('}')?;
            rest = after;
            let (head, spec) = field.split_once(':').unwrap_or((field, ""));
            let (name, conv) = head.split_once('!').unwrap_or((head, ""));
            let v = match name.split_once('[') {
                Some((n, i)) => {
                    let Py::Str(s) = get(n)? else { return None };
                    Py::Str(s.chars().nth(i.strip_suffix(']')?.parse().ok()?)?.to_string())
                }
                None => get(name)?,
            };
            let v = match (conv, &v) {
                ("", _) => v,
                ("r", Py::Str(s)) => Py::Str(py_str_repr(s)),
                _ => Py::Str(str_of(&v)),
            };
            out.push_str(&if spec.is_empty() { str_of(&v) } else { format_spec(&v, spec).ok()? });
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    Some(out)
}

#[test]
fn a_format_is_filled_as_it_was() {
    let mut rng = fastrand::Rng::with_seed(2);
    let of = ["{{", "}}", "{a}", "{b}", "{c}", "{b:.2f}", "{a!r}", "{a:>6}", "{b: .1f}", "{a: <5}", "{a[1]}", "{c:d}", "{c!s}", "x", " ", "{{a}}", "{{{b}}}", "\"k\": "];
    let values = [("a", texts(&["cat"])), ("b", Data::Number(vec![3.14159])), ("c", Data::Bool(vec![true]))];
    let get = |n: &str| values.iter().find(|v| v.0 == n).map(|v| Py::all(&v.1)[0].clone());
    for _ in 0..5000 {
        let t = some(&mut rng, &of, 7);
        let was = format(&t, &get).expect("a template Python takes");
        let c = case(Op::FormatText, &[("f_string", json!(t))], &values).renewed();
        assert_eq!(c.says(0).unwrap(), [was], "{t:?} → {:?}", c.text("text"));
    }
    let c = case(Op::FormatText, &[("f_string", json!("{a} × {b} {{x}}"))], &[("a", Data::Number(vec![1.0, 2.0])), ("b", Data::Number(vec![0.5]))]).renewed();
    assert_eq!((c.text("text").as_str(), c.says(0).unwrap()), ("{a} × {b} {{x}}", vec!["1 × 0.5 {x}".into(), "2 × 0.5 {x}".into()]));
    // the template over a wire
    let c = case(Op::FormatText, &[("f_string", json!("{a}"))], &[("a", texts(&["x"])), ("c", texts(&["y"])), ("f_string", texts(&["{c}-{a}", "{a}"]))]).renewed();
    assert_eq!(c.says(0).unwrap(), ["y-x", "x"]);
}

#[test]
fn texts_are_joined_as_they_were() {
    let mut rng = fastrand::Rng::with_seed(3);
    let of = ["{A}", "{B}", "{{A}}", "{", "}", "x", " ", "\n", "{y}", "\\n"];
    for _ in 0..3000 {
        let typed = [0; 3].map(|_| some(&mut rng, &of, 3));
        let wired: Vec<bool> = (0..3).map(|_| rng.bool()).collect();
        let keys = ["string_a", "delimiter", "string_b"];
        let values: Vec<(&str, Value)> = keys.iter().zip(&typed).map(|(k, v)| (*k, json!(v))).collect();
        let fed: Vec<(&str, Data)> = keys.iter().zip(&wired).enumerate().filter(|(_, (_, w))| **w).map(|(i, (k, _))| (*k, texts(&[["one", "two"][i % 2], "{A}"]))).collect();
        let c = case(Op::TextConcat, &values, &fed).renewed();
        let was = |k: usize| (0..3).map(|i| if wired[i] { [["one", "two"][i % 2], "{A}"][k].to_owned() } else { typed[i].clone() }).collect::<String>();
        let was: Vec<String> = (0..if wired.contains(&true) { 2 } else { 1 }).map(was).collect();
        assert_eq!(c.says(0).unwrap(), was, "{typed:?} {wired:?} → {:?}", c.text("text"));
    }
    // a list as one
    let three = ("string_a", texts(&["one", "two", "three"]));
    let whole = |delimiter: &str, wired: &[(&str, Data)]| {
        let c = case(Op::TextConcat, &[("whole", json!(true)), ("string_a", json!("a {A}")), ("string_b", json!("b")), ("delimiter", json!(delimiter))], wired).renewed();
        (c.op(), c.says(0).unwrap().join("|"))
    };
    assert_eq!(whole("", &[three.clone()]), (Op::TextJoin, "one\n\ntwo\n\nthree".into()));
    assert_eq!(whole("\\n ", &[three.clone()]).1, "one\\n two\\n three", "typed so, it was no new line");
    assert_eq!(whole("", &[three.clone(), ("delimiter", texts(&["-"]))]).1, "one-two-three");
    assert_eq!(whole("", &[]).1, "a {A}");
}

/// A tool's parameter into a text keeps its name.
#[test]
fn a_tool_s_parameter_keeps_its_name() {
    let mut g = Graph::default();
    let (tool, node, text, number) = (g.add(Op::McpTool, 0.0, 0.0), g.add(Op::TextConcat, 0.0, 0.0), g.add(Op::Text, 0.0, 0.0), g.add(Op::Int, 0.0, 0.0));
    set(&mut g, node, &[("string_b", json!(", a photo"))]);
    set(&mut g, text, &[("text", json!("a cat"))]);
    wire(&mut g, (tool, 0), node, "string_a");
    wire(&mut g, (tool, 1), text, "text");
    wire(&mut g, (tool, 2), number, "value");
    let said = |g: &Graph| tool::params(g, tool).into_iter().map(|p| (p.is.name, p.is.required, p.is.schema["default"].clone())).collect::<Vec<_>>();
    let was = said(&g);
    renew(&mut g);
    assert_eq!(g.node(node).unwrap().text("text"), "{string_a}, a photo");
    assert_eq!(said(&g), was);
    assert_eq!(was.iter().map(|p| (p.0.as_str(), p.1)).collect::<Vec<_>>(), [("string_a", true), ("text", false), ("value", false)]);
}

#[test]
fn a_piece_of_a_text_is_the_same_piece() {
    // (Python's slice)
    let slice = |s: &str, start: i64, end: i64| {
        let v: Vec<char> = s.chars().collect();
        let at = |i: i64| if i < 0 { (i + v.len() as i64).max(0) } else { i.min(v.len() as i64) } as usize;
        if at(start) >= at(end) { String::new() } else { v[at(start)..at(end)].iter().collect::<String>() }
    };
    let mut rng = fastrand::Rng::with_seed(4);
    let strings = ["", "猫", "ab", "abcde", "一二三四五六七"];
    for start in -8..=8_i64 {
        for end in -8..=8_i64 {
            let (over_a, over_b) = (rng.bool() && rng.bool(), rng.bool() && rng.bool());
            let mut wired = vec![("string", texts(&strings))];
            if over_a {
                wired.push(("start", Data::Number(vec![start as f64])));
            }
            if over_b {
                wired.push(("end", Data::Number(vec![end as f64])));
            }
            let c = case(Op::Substring, &[("start", json!(if over_a { 99 } else { start })), ("end", json!(if over_b { 99 } else { end }))], &wired).renewed();
            assert_eq!(c.says(0).unwrap(), strings.map(|s| slice(s, start, end)), "{start}:{end} {over_a} {over_b}");
        }
    }
    let c = case(Op::Substring, &[("string", json!("abcdef")), ("start", json!(-4)), ("end", json!(4))], &[]).renewed();
    assert_eq!(c.says(0).unwrap(), ["cd"]);
    let c = case(Op::Truncate, &[("max_length", json!(3))], &[("string", texts(&["猫狗鸟鱼", "ab"]))]).renewed();
    assert_eq!((c.op(), c.says(0).unwrap()), (Op::TextSlice, vec!["猫狗鸟".into(), "ab".into()]));
    let c = case(Op::Truncate, &[], &[("string", texts(&["abcd"])), ("max_length", Data::Number(vec![1.0, 2.0]))]).renewed();
    assert_eq!(c.says(0).unwrap(), ["a", "ab"]);
}

#[test]
fn texts_are_searched_as_they_were() {
    let t = ("string", texts(&["Cat 1\ncat 22", "dog"]));
    let run = |op: Op, values: &[(&str, Value)], more: &[(&str, Data)]| case(op, values, &[&[t.clone()], more].concat()).renewed().says(0).unwrap();
    assert_eq!(run(Op::TextReplace, &[("find", json!("cat")), ("replace", json!("\\1"))], &[]), ["Cat 1\n\\1 22", "dog"]);
    let replace = |ci: bool, m: bool, count: f64| run(Op::RegexReplace, &[("regex_pattern", json!(r"^(c)at")), ("replace", json!(r"<\1>")), ("case_insensitive", json!(ci)), ("multiline", json!(m)), ("count", json!(count))], &[]);
    assert_eq!(replace(true, true, 0.0), ["<C> 1\n<c> 22", "dog"]);
    assert_eq!(replace(true, true, 1.0), ["<C> 1\ncat 22", "dog"]);
    assert_eq!(replace(false, true, 0.0), ["Cat 1\n<c> 22", "dog"]);
    assert_eq!(replace(true, false, 0.0), ["<C> 1\ncat 22", "dog"]);
    // (whether case counts, and the pattern of one with flags, over a wire)
    let over = run(Op::RegexReplace, &[("replace", json!("-")), ("multiline", json!(true))], &[("case_insensitive", Data::Bool(vec![false])), ("regex_pattern", texts(&["^cat"]))]);
    assert_eq!(over, ["Cat 1\n- 22", "dog"]);
    let contains = |what: &str, case: bool| run(Op::TextContains, &[("substring", json!(what)), ("case_sensitive", json!(case))], &[]);
    assert_eq!([contains("CAT", true), contains("CAT", false), contains("og", true)], [["false", "false"], ["true", "false"], ["false", "true"]]);
    let compare = |mode: &str, b: &str| case(Op::TextCompare, &[("mode", json!(mode)), ("string_b", json!(b)), ("case_sensitive", json!(false))], &[("string_a", texts(&["Cat"]))]).renewed().says(0).unwrap();
    assert_eq!([compare("开头是", "ca"), compare("结尾是", "ca"), compare("相同", "cat"), compare("相同", "ca")], [["true"], ["false"], ["true"], ["false"]]);
    let matches = |p: &str, s: bool| run(Op::RegexMatch, &[("regex_pattern", json!(p)), ("case_insensitive", json!(true)), ("dotall", json!(s))], &[]);
    assert_eq!([matches("CAT 1.*22", false), matches("CAT 1.*22", true), matches("^D", false)], [["false", "false"], ["true", "false"], ["false", "true"]]);
}

#[test]
fn what_is_extracted_is_the_same_text() {
    let run = |mode: &str, pattern: &str, group: f64| {
        let c = case(Op::RegexExtract, &[("regex_pattern", json!(pattern)), ("mode", json!(mode)), ("group_index", json!(group)), ("case_insensitive", json!(true))], &[("string", texts(&["a1 B22 c333"]))]).renewed();
        (c.says(0).unwrap().join("|"), c.g.nodes.iter().any(|n| n.op == Op::TextJoin))
    };
    assert_eq!(run("第一个匹配", r"B\d+", 1.0), ("B22".into(), false));
    assert_eq!(run("第一个匹配", "z", 1.0), ("".into(), false));
    assert_eq!(run("全部匹配", r"[a-z]\d+", 1.0), ("a1\nB22\nc333".into(), true));
    assert_eq!(run("全部匹配", r"[a-z](\d+)", 1.0), ("1\n22\n333".into(), true));
    assert_eq!(run("全部匹配", "z", 1.0), ("".into(), true));
    assert_eq!(run("第一个分组", r"([a-z])(\d+)", 2.0), ("1".into(), false));
    assert_eq!(run("全部分组", r"([a-z])(\d+)", 2.0), ("1\n22\n333".into(), true));
}

/// Math as it was.
fn compute(op: usize, a: f64, b: f64, round: usize) -> f64 {
    let r = [a + b, a - b, a * b, a / b, a.min(b), a.max(b), a.powf(b), a.rem_euclid(b)][op];
    match round {
        0 => r,
        1 => r.round(),
        k => (r / [8.0, 16.0, 64.0][k - 2]).round() * [8.0, 16.0, 64.0][k - 2],
    }
}

#[test]
fn numbers_come_out_to_the_last_bit() {
    const OPS: [&str; 8] = ["A + B", "A − B", "A × B", "A ÷ B", "较小的", "较大的", "A 的 B 次方", "A 除以 B 的余数"];
    const ROUNDINGS: [&str; 5] = ["不取整", "取整", "8 的倍数", "16 的倍数", "64 的倍数"];
    let mut rng = fastrand::Rng::with_seed(5);
    let numbers = [1000.0, 1032.0, 0.5, -7.25, 3.0, -2.5, 1920.0, 0.1, 13.0, 2.0];
    for k in 0..4000 {
        let (op, round) = (k % 8, rng.usize(0..5));
        let (a, b) = (numbers[rng.usize(0..10)], numbers[rng.usize(0..10)]);
        let was = compute(op, a, b, round);
        if !was.is_finite() {
            continue;
        }
        let (over_a, over_b) = (rng.bool(), rng.bool());
        let wired: Vec<(&str, Data)> = [("a", a, over_a), ("b", b, over_b)].into_iter().filter(|x| x.2).map(|x| (x.0, Data::Number(vec![x.1]))).collect();
        let c = case(Op::Math, &[("a", json!(if over_a { 0.0 } else { a })), ("b", json!(if over_b { 0.0 } else { b })), ("op", json!(OPS[op])), ("round", json!(ROUNDINGS[round]))], &wired).renewed();
        assert_eq!(c.numbers(0)[0].to_bits(), was.to_bits(), "{a} {} {b} {} → {}: {was}", OPS[op], ROUNDINGS[round], c.text("expression"));
    }
    let c = case(Op::Math, &[("b", json!(0.5)), ("op", json!("A × B")), ("round", json!("16 的倍数"))], &[("a", Data::Number(vec![1000.0]))]).renewed();
    assert_eq!((c.text("expression").as_str(), c.numbers(0)), ("round(a * 0.5 / 16) * 16", vec![496.0]));
    for (op, value, wired, is) in [(Op::Int, 42.0, None, 42.0), (Op::Float, 0.25, None, 0.25), (Op::Int, 0.0, Some(2.5), 3.0), (Op::Int, 0.0, Some(-2.5), -3.0), (Op::Float, 0.0, Some(-2.5), -2.5)] {
        let c = case(op, &[("value", json!(value))], &wired.map(|x| ("value", Data::Number(vec![x]))).into_iter().collect::<Vec<_>>()).renewed();
        assert_eq!(c.numbers(0), [is], "{op:?} {value} {wired:?}");
    }
}

#[test]
fn an_expression_gives_its_three_outputs() {
    let run = |text: &str| {
        let c = case(Op::Expression, &[("expression", json!(text))], &[("a", Data::Number(vec![1000.0, 7.0])), ("b", Data::Number(vec![16.0])), ("d", Data::Bool(vec![true]))]).renewed();
        (c.numbers(0), c.numbers(1), c.says(2).unwrap().join(" "), c.text("expression"))
    };
    assert_eq!(run("a / b"), (vec![62.5, 0.4375], vec![62.0, 0.0], "true true".into(), "a / b".into()));
    assert_eq!(run("round(a / b) * b"), (vec![992.0, 0.0], vec![992.0, 0.0], "true false".into(), "rint(a / b) * b".into()), "Python's round: a half to the even one");
    assert_eq!(run("sum(values) - max(values)"), (vec![17.0, 8.0], vec![17.0, 8.0], "true true".into(), "sum([a, b, d]) - max([a, b, d])".into()));
    assert_eq!(run("-a % b if d else 0").0, [8.0, 9.0]);
    // only the whole one is used
    let mut c = case(Op::Expression, &[("expression", json!("a / 2"))], &[("a", Data::Number(vec![7.0]))]);
    let (value, truth) = (c.seen[0], c.seen[2]);
    c.g.wires.retain(|w| w.to != value && w.to != truth);
    let c = c.renewed();
    assert_eq!((c.text("expression").as_str(), c.numbers(1), c.g.nodes.len()), ("int(a / 2)", vec![3.0], 5));
    // Convert Number
    let c = case(Op::NumberConvert, &[], &[("值", texts(&["-2.7", "42"]))]).renewed();
    assert_eq!((c.op(), c.numbers(0), c.numbers(1)), (Op::ToNumber, vec![-2.7, 42.0], vec![-2.0, 42.0]));
    let mut c = case(Op::NumberConvert, &[], &[("值", Data::Number(vec![2.7]))]);
    let value = c.seen[0];
    c.g.wires.retain(|w| w.to != value);
    let c = c.renewed();
    assert_eq!((c.text("expression").as_str(), c.numbers(1)), ("int(x)", vec![2.0]));
}

#[test]
fn logic_and_lists_go_on_as_they_were() {
    let bools = |v: &[bool]| Data::Bool(v.to_vec());
    let (a, b) = (bools(&[true, true, false, false]), bools(&[true, false]));
    let run = |op: Op| case(op, &[], &[("值1", a.clone()), ("值2", b.clone()), ("值3", texts(&["x"]))]).renewed().says(0).unwrap().join(" ");
    assert_eq!((run(Op::And), run(Op::Or)), ("true false false false".into(), "true true true true".into()));
    let not = case(Op::Not, &[], &[("值", Data::Number(vec![0.0, 2.0]))]).renewed();
    assert_eq!((not.op(), not.says(0).unwrap()), (Op::Logic, vec!["true".into(), "false".into()]));
    let switch = |on: bool, wired: Option<bool>| {
        let more: Vec<(&str, Data)> = wired.map(|w| ("switch", bools(&[w]))).into_iter().collect();
        case(Op::Switch, &[("switch", json!(on))], &[&[("假", texts(&["no"])), ("真", texts(&["yes"]))], &more[..]].concat()).renewed().says(0).unwrap().remove(0)
    };
    assert_eq!([switch(true, None), switch(false, None), switch(false, Some(true))], ["yes", "no", "yes"]);
    // lists
    let px = |w: u32| Px::rgba(RgbaImage::from_pixel(w, 1, ::image::Rgba([w as u8, 0, 0, 255])));
    let pictures = |v: &[u32]| Data::Image(v.iter().map(|w| px(*w)).collect());
    let widths = |c: &Case, out: usize| match c.made(c.g.input_of(c.seen[out], 0).unwrap()).unwrap() {
        Data::Image(v) => v.iter().map(|p| p.w).collect::<Vec<_>>(),
        other => panic!("{other:?}"),
    };
    let c = case(Op::ImageBatch, &[], &[("图像1", pictures(&[1])), ("图像2", pictures(&[2, 3])), ("图像3", pictures(&[4]))]).renewed();
    assert_eq!((c.op(), widths(&c, 0)), (Op::ListMake, vec![1, 2, 3, 4]));
    let pick = |start: i64, count: i64| widths(&case(Op::ImagePick, &[("start", json!(start)), ("count", json!(count))], &[("图像", pictures(&[1, 2, 3]))]).renewed(), 0);
    assert_eq!([pick(0, 1), pick(-1, 1), pick(1, 9)], [vec![1], vec![3], vec![2, 3]]);
    let item = |k: i64| case(Op::ListPick, &[("index", json!(k))], &[("列表", texts(&["a", "b", "c"]))]).renewed().says(0);
    assert_eq!([item(1).unwrap(), item(-1).unwrap()], [["b"], ["c"]]);
    assert!(item(3).is_err());
    assert_eq!(widths(&case(Op::RepeatImage, &[("amount", json!(2))], &[("图像", pictures(&[1, 2]))]).renewed(), 0), [1, 2, 1, 2]);
    let c = case(Op::ShuffleImages, &[("seed", json!(7)), (SEED_CONTROL, json!(SEED_RANDOM))], &[("列表", pictures(&[1, 2, 3, 4, 5])), ("文本", texts(&["1", "2", "3", "4", "5"]))]).renewed();
    assert_eq!(c.says(1).unwrap().join(" "), widths(&c, 0).iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    assert_eq!((widths(&c, 0), c.g.node(c.id).unwrap().seed_random()), (n_image::Mt::new(7).permutation(5).iter().map(|k| *k as u32 + 1).collect(), true));
    let mask = |v: u8| Px::gray(GrayImage::from_pixel(2, 2, ::image::Luma([v])));
    let c = case(Op::MaskBatch, &[], &[("遮罩1", Data::Mask(vec![mask(1)])), ("遮罩2", Data::Mask(vec![mask(2)]))]).renewed();
    assert!(matches!(c.made((c.id, 0)), Ok(Data::Mask(v)) if v.len() == 2 && v[1].px[0] == 2));
}

/// Preview as Text: a Preview, and what its text went into has it still.
#[test]
fn a_preview_hands_its_text_on() {
    let c = case(Op::PreviewText, &[], &[("输入", Data::Number(vec![0.5, 2.0]))]).renewed();
    assert_eq!((c.op(), c.says(0).unwrap()), (Op::Preview, vec!["0.5".into(), "2".into()]));
    assert!(matches!(c.made(c.g.input_of(c.seen[0], 0).unwrap()), Ok(Data::Text(_))), "a text, as it was");
    assert_eq!(c.g.input_of(c.id, 0).map(|f| c.g.node(f.0).unwrap().op), Some(Op::Number));
    let c = case(Op::PreviewText, &[], &[("输入", texts(&["a"]))]).renewed();
    assert_eq!((c.says(0).unwrap().join(""), c.g.nodes.len()), ("a".into(), 3), "straight on");
}

/// Choices that are called something else now.
#[test]
fn choices_have_their_names_of_now() {
    for (op, key, then, now) in [(Op::TextCase, "mode", "首字母大写", "句首大写"), (Op::TextTrim, "mode", "两头", "两端"), (Op::Resolution, "aspect_ratio", "21:9 超宽", "21:9"), (Op::TextTrim, "mode", "结尾", "结尾")] {
        let mut g = Graph::default();
        let id = g.add(op, 0.0, 0.0);
        set(&mut g, id, &[(key, json!(then))]);
        super::super::renew(&mut g);
        assert_eq!(g.node(id).unwrap().text(key), now);
    }
    // (each is one of the option's)
    for (op, key, names) in RENAMED {
        let W::Combo { src: Src::Fixed(list), .. } = def(*op).widgets.iter().find(|w| w.key() == *key).unwrap() else { panic!() };
        assert!(names.iter().all(|(then, now)| list.contains(now) && !list.contains(then)));
    }
}
