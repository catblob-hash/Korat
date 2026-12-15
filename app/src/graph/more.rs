//! ComfyUI's model-free core nodes, ported: logic (If/Else Switch, Branch, Not / And / Or), primitives (Boolean, Seed),
//! Math Expression, Convert Number, Resolution Selector, Color Picker, Preview as Text, Save Text, lists (Create List,
//! Get Item From List) and Custom Combo. Each works item by item on its input lists, as every local node here does.

use std::collections::HashMap;

use serde_json::Value;

use super::expr::{self, V};
use super::local::{Dirs, LocalOut, Nums, cyc, num_of, str_of};
use super::{Data, Def, Op, Params, SlotDef, Src, Ty, W, slot_any, slot_of};

/// The categories of these nodes (in the library's order, see `CATEGORIES`).
pub const LOGIC: &str = "逻辑";
pub const TOOLS: &str = "工具";

/// Resolution Selector's aspect ratios: (shown, width, height).
pub const ASPECTS: &[(&str, u32, u32)] = &[("1:1 方形", 1, 1), ("2:3 竖版照片", 2, 3), ("3:2 照片", 3, 2), ("3:4 竖版标准", 3, 4), ("4:3 标准", 4, 3), ("9:16 竖版宽屏", 9, 16), ("16:9 宽屏", 16, 9), ("21:9 超宽", 21, 9)];
const ASPECT_NAMES: &[&str] = &["1:1 方形", "2:3 竖版照片", "3:2 照片", "3:4 竖版标准", "4:3 标准", "9:16 竖版宽屏", "16:9 宽屏", "21:9 超宽"];
/// Save Text's formats.
pub const TEXT_FORMATS: &[&str] = &["txt", "csv", "md", "json"];
/// How many inputs the growing nodes have (Branch, And / Or, Create List).
pub const GROW: usize = 8;
/// Math Expression's inputs: a … z.
pub(super) const LETTERS: [&str; 26] = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"];
const NUMBERED: [&str; GROW] = ["输入1", "输入2", "输入3", "输入4", "输入5", "输入6", "输入7", "输入8"];
const VALUES: [&str; GROW] = ["值1", "值2", "值3", "值4", "值5", "值6", "值7", "值8"];

/// Inputs that show one by one: the first, then the next once the one before is wired.
pub(super) fn growing(names: &[&'static str], ty: Ty, first_required: bool) -> Vec<SlotDef> {
    names.iter().enumerate().map(|(i, n)| SlotDef { optional: i > 0 || !first_required, grow: i > 0, ..slot_of(n, ty) }).collect()
}

pub(super) fn node(op: Op, key: &'static str, title: &'static str, cat: &'static str, blurb: &'static str, inputs: Vec<SlotDef>, outputs: Vec<SlotDef>, widgets: Vec<W>) -> Def {
    Def { op, key, title, cat, blurb, inputs, outputs, widgets, when: vec![], wired: vec![], width: 260.0, preview: false, output_node: false }
}

pub fn defs(v: &mut Vec<Def>) {
    use Ty::{Bool as B, Number as N, Text as T};
    // ---- logic
    v.push(node(
        Op::Switch,
        "switch",
        "如果 / 否则",
        LOGIC,
        "开关开着给「真」接进来的，关着给「假」的；没选中的那边不运行",
        vec![SlotDef { optional: true, ..slot_any("假") }, SlotDef { optional: true, ..slot_any("真") }],
        vec![slot_any("输出")],
        vec![W::Toggle { key: "switch", label: "开关", def: false }],
    ));
    v.push(node(
        Op::Branch,
        "branch",
        "分支选择",
        LOGIC,
        "给第几个输入接进来的；没选中的输入不运行",
        growing(&NUMBERED, Ty::Any, false),
        vec![slot_any("输出")],
        vec![W::Int { key: "index", label: "选第几个", min: 1.0, max: GROW as f64, step: 1.0, def: 1.0 }],
    ));
    v.push(node(Op::Not, "not", "非", LOGIC, "真变假、假变真（数 0、空文本算假）", vec![slot_any("值")], vec![slot_of("布尔", B)], vec![]));
    v.push(node(Op::And, "and", "与", LOGIC, "接进来的都为真才是真", growing(&VALUES, Ty::Any, true), vec![slot_of("布尔", B)], vec![]));
    v.push(node(Op::Or, "or", "或", LOGIC, "接进来的有一个为真就是真", growing(&VALUES, Ty::Any, true), vec![slot_of("布尔", B)], vec![]));
    v.push(Def { width: 220.0, ..node(Op::Boolean, "boolean", "布尔", LOGIC, "一个真或假", vec![], vec![slot_of("布尔", B)], vec![W::Toggle { key: "value", label: "值", def: false }]) });
    // ---- numbers
    v.push(Def {
        width: 240.0,
        ..node(Op::Seed, "seed", "种子", "数值", "一个种子，可以接到多个采样器；骰子开着每次运行后换一个", vec![], vec![slot_of("种子", N)], vec![W::Int { key: "seed", label: "种子", min: 0.0, max: super::SEED_MAX, step: 1.0, def: 0.0 }])
    });
    let letters: Vec<SlotDef> = growing(&LETTERS, N, false);
    v.push(Def {
        width: 280.0,
        ..node(
            Op::Expression,
            "math-expression",
            "表达式",
            "数值",
            "按算式算：接进来的数叫 a、b、c…（values 是全部）；+ - * / // % **、比较、and or not、x if 条件 else y，函数 sum min max abs round pow sqrt ceil floor log log2 log10 sin cos tan int float",
            letters,
            vec![slot_of("小数", N), slot_of("整数", N), slot_of("布尔", B)],
            vec![W::Text { key: "expression", label: "算式", multiline: true }],
        )
    });
    v.push(node(Op::NumberConvert, "number-convert", "转成数", "数值", "数、文本或真假变成小数和整数（整数向 0 取整）", vec![slot_any("值")], vec![slot_of("小数", N), slot_of("整数", N)], vec![]));
    v.push(node(
        Op::Resolution,
        "resolution",
        "分辨率",
        "数值",
        "按比例和百万像素算宽高，取整到倍数",
        vec![],
        vec![slot_of("宽度", N), slot_of("高度", N)],
        vec![
            W::Combo { key: "aspect_ratio", label: "比例", src: Src::Fixed(ASPECT_NAMES), def: "1:1 方形" },
            W::Float { key: "megapixels", label: "百万像素", min: 0.1, max: 16.0, step: 0.01, def: 1.0 },
            W::Int { key: "multiple", label: "倍数", min: 8.0, max: 128.0, step: 4.0, def: 8.0 },
        ],
    ));
    v.push(node(
        Op::ColorPick,
        "color-picker",
        "颜色",
        TOOLS,
        "#RRGGBB 或 #RRGGBBAA：RGB 整数、十六进制、透明度",
        vec![],
        vec![slot_of("RGB 整数", N), slot_of("十六进制", T), slot_of("透明度", N)],
        vec![W::Text { key: "color", label: "颜色", multiline: false }],
    ));
    // ---- tools
    v.push(Def { preview: true, output_node: true, width: 300.0, ..node(Op::PreviewText, "preview-text", "预览为文本", TOOLS, "接进来的东西写成文本看", vec![slot_any("输入")], vec![slot_of("文本", T)], vec![]) });
    v.push(Def {
        preview: true,
        output_node: true,
        width: 300.0,
        ..node(
            Op::SaveText,
            "save-text",
            "保存文本",
            "文本",
            "存进输出文件夹，名字是 前缀_00001_.txt；JSON 读得懂就排好版再存",
            vec![slot_of("文本", T)],
            vec![slot_of("文本", T)],
            vec![W::Text { key: "prefix", label: "文件名前缀", multiline: false }, W::Combo { key: "format", label: "格式", src: Src::Fixed(TEXT_FORMATS), def: "txt" }],
        )
    });
    v.push(node(Op::ListMake, "list-make", "合成列表", TOOLS, "几串接成一串，按接口的顺序（要同一种东西）", growing(&NUMBERED, Ty::Any, true), vec![slot_any("列表")], vec![]));
    v.push(Def {
        width: 240.0,
        ..node(Op::ListPick, "list-pick", "取列表项", TOOLS, "取出一串里的第几项：0 是第一项，负数从结尾数", vec![slot_any("列表")], vec![slot_any("项")], vec![W::Int { key: "index", label: "序号", min: -4096.0, max: 4096.0, step: 1.0, def: 0.0 }])
    });
    v.push(node(
        Op::CustomCombo,
        "custom-combo",
        "自定选项",
        TOOLS,
        "自己写选项（一行一个），选一个：给出它和它的序号",
        vec![],
        vec![slot_of("文本", T), slot_of("序号", N)],
        vec![W::Text { key: "options", label: "选项", multiline: true }, W::Combo { key: "choice", label: "选择", src: Src::Lines("options"), def: "" }],
    ));
}

/// The inputs a node takes lazily (ComfyUI's lazy inputs): only the one it picks is made.
pub fn lazy_ports(op: Op) -> Vec<usize> {
    match op {
        Op::Switch => vec![0, 1],
        Op::Branch => (0..GROW).collect(),
        _ => Vec::new(),
    }
}

/// The lazy inputs a switch picks, from what decides it (`eager`: its other inputs) and its widgets; `wired`: whether
/// an input has a wire.
pub fn picked_ports(op: Op, p: &Params, eager: &[Option<Data>], wired: &dyn Fn(usize) -> bool) -> Result<Vec<usize>, String> {
    let port = match op {
        Op::Switch => {
            let on = match eager.get(2) {
                Some(Some(Data::Bool(v))) => one(v, "开关")?,
                _ => p.get("switch").and_then(Value::as_bool).unwrap_or(false),
            };
            usize::from(on)
        }
        Op::Branch => {
            let k = match eager.get(GROW) {
                Some(Some(Data::Number(v))) => one(v, "选第几个")?,
                _ => num_of(p, "index"),
            };
            let k = k.round();
            if !(1.0..=GROW as f64).contains(&k) {
                return Err(format!("没有第 {k} 个输入"));
            }
            k as usize - 1
        }
        _ => return Ok(Vec::new()),
    };
    if !wired(port) {
        let names = if op == Op::Switch { ["假", "真"][port].to_owned() } else { NUMBERED[port].to_owned() };
        return Err(format!("选中的「{names}」没接"));
    }
    Ok(vec![port])
}

/// A switch's value: one for the whole node (a list of differing ones is refused).
fn one<T: PartialEq + Copy>(v: &[T], what: &str) -> Result<T, String> {
    let first = *v.first().ok_or_else(|| format!("「{what}」接进来的是空的"))?;
    if v.iter().any(|x| *x != first) {
        return Err(format!("「{what}」接进来 {} 个不一样的值，只能用一个", v.len()));
    }
    Ok(first)
}

/// Whether item `k` of what came in counts as true (Python's truth: 0, an empty text are false; a picture is true).
fn truthy(d: &Data, k: usize) -> bool {
    match d {
        Data::Bool(v) => *cyc(v, k),
        Data::Number(v) => *cyc(v, k) != 0.0,
        Data::Text(v) => !cyc(v, k).is_empty(),
        _ => true,
    }
}

impl Data {
    /// Lists one after another (of one kind).
    pub fn concat(parts: Vec<Data>) -> Result<Data, String> {
        let mut it = parts.into_iter();
        let Some(mut out) = it.next() else { return Err("什么都没接进来".into()) };
        for d in it {
            let ty = (out.ty(), d.ty());
            out = match (out, d) {
                (Data::Image(mut a), Data::Image(b)) | (Data::Mask(mut a), Data::Mask(b)) => {
                    a.extend(b);
                    if ty.0 == Ty::Image { Data::Image(a) } else { Data::Mask(a) }
                }
                (Data::Text(mut a), Data::Text(b)) => {
                    a.extend(b);
                    Data::Text(a)
                }
                (Data::Number(mut a), Data::Number(b)) => {
                    a.extend(b);
                    Data::Number(a)
                }
                (Data::Bool(mut a), Data::Bool(b)) => {
                    a.extend(b);
                    Data::Bool(a)
                }
                (Data::Video(mut a), Data::Video(b)) => {
                    a.extend(b);
                    Data::Video(a)
                }
                (Data::Audio(mut a), Data::Audio(b)) => {
                    a.extend(b);
                    Data::Audio(a)
                }
                _ if ty.0 != ty.1 => return Err(format!("{}和{}接不成一串", ty.0.name(), ty.1.name())),
                _ => return Err(format!("{}不能接成一串", ty.0.name())),
            };
        }
        Ok(out)
    }

    /// Its items `idx`, in that order.
    pub fn pick(&self, idx: &[usize]) -> Data {
        fn of<T: Clone>(v: &[T], idx: &[usize]) -> Vec<T> {
            idx.iter().map(|i| v[*i].clone()).collect()
        }
        match self {
            Data::Image(v) => Data::Image(of(v, idx)),
            Data::Mask(v) => Data::Mask(of(v, idx)),
            Data::Text(v) => Data::Text(of(v, idx)),
            Data::Number(v) => Data::Number(of(v, idx)),
            Data::Bool(v) => Data::Bool(of(v, idx)),
            Data::Video(v) => Data::Video(of(v, idx)),
            Data::Audio(v) => Data::Audio(of(v, idx)),
            other => other.clone(),
        }
    }

    /// Items `from..to` of it.
    pub fn range(&self, from: usize, to: usize) -> Data {
        match self {
            Data::Image(v) => Data::Image(v[from..to].to_vec()),
            Data::Mask(v) => Data::Mask(v[from..to].to_vec()),
            Data::Text(v) => Data::Text(v[from..to].to_vec()),
            Data::Number(v) => Data::Number(v[from..to].to_vec()),
            Data::Bool(v) => Data::Bool(v[from..to].to_vec()),
            Data::Video(v) => Data::Video(v[from..to].to_vec()),
            Data::Audio(v) => Data::Audio(v[from..to].to_vec()),
            other => other.clone(),
        }
    }
}

/// Runs one of these nodes (None: not one of them).
pub fn run(op: Op, p: &Params, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Option<Result<LocalOut, String>> {
    let out = |outs: Vec<Option<Data>>| Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() });
    let wired = |i: usize| ins.get(i).cloned().flatten();
    let items = || 0..nums.len().max(1);
    if let Some(r) = super::n_text::run(op, nums, ins) {
        return Some(r);
    }
    if let Some(r) = super::n_image::run(op, nums, ins, dirs) {
        return Some(r);
    }
    if let Some(r) = super::n_media::run(op, nums, ins, dirs) {
        return Some(r);
    }
    Some(match op {
        Op::Switch | Op::Branch => (|| {
            let ports = picked_ports(op, p, ins, &|i| ins.get(i).is_some_and(Option::is_some))?;
            let d = ports.first().and_then(|i| wired(*i)).ok_or("选中的那边没有东西")?;
            out(vec![Some(d)])
        })(),
        Op::Not => match wired(0) {
            Some(d) => out(vec![Some(Data::Bool((0..d.len()).map(|k| !truthy(&d, k)).collect()))]),
            None => Err("什么都没接进来".into()),
        },
        Op::And | Op::Or => {
            let all: Vec<Data> = ins.iter().take(GROW).flatten().cloned().collect();
            if all.is_empty() {
                return Some(Err("什么都没接进来".into()));
            }
            let n = all.iter().map(Data::len).max().unwrap_or(1);
            let v = (0..n).map(|k| if op == Op::And { all.iter().all(|d| truthy(d, k)) } else { all.iter().any(|d| truthy(d, k)) }).collect();
            out(vec![Some(Data::Bool(v))])
        }
        Op::Boolean => out(vec![Some(Data::Bool(items().map(|k| nums.params(k).get("value").and_then(Value::as_bool).unwrap_or(false)).collect()))]),
        Op::Seed => out(vec![Some(Data::Number(items().map(|k| num_of(&nums.params(k), "seed").max(0.0).round()).collect()))]),
        Op::Expression => expression(nums, ins),
        Op::NumberConvert => match wired(0) {
            Some(d) => (|| {
                let (mut f, mut i) = (Vec::new(), Vec::new());
                for k in 0..d.len() {
                    let (x, n) = convert_number(&d, k)?;
                    f.push(x);
                    i.push(n);
                }
                out(vec![Some(Data::Number(f)), Some(Data::Number(i))])
            })(),
            None => Err("什么都没接进来".into()),
        },
        Op::Resolution => {
            let (mut w, mut h) = (Vec::new(), Vec::new());
            for k in items() {
                let pk = nums.params(k);
                let (a, b) = resolution(&str_of(&pk, "aspect_ratio"), num_of(&pk, "megapixels"), num_of(&pk, "multiple").max(1.0));
                w.push(a);
                h.push(b);
            }
            out(vec![Some(Data::Number(w)), Some(Data::Number(h))])
        }
        Op::ColorPick => (|| {
            let (mut rgb, mut hex, mut alpha) = (Vec::new(), Vec::new(), Vec::new());
            for k in items() {
                let (i, h, a) = color_picker(&str_of(&nums.params(k), "color"))?;
                rgb.push(i);
                hex.push(h);
                alpha.push(a);
            }
            out(vec![Some(Data::Number(rgb)), Some(Data::Text(hex)), Some(Data::Number(alpha))])
        })(),
        Op::PreviewText => match wired(0) {
            Some(d) => {
                let words = d.words();
                Ok(LocalOut { outs: vec![Some(Data::Text(words.clone()))], shown: Vec::new(), texts: words })
            }
            None => Err("什么都没接进来".into()),
        },
        Op::SaveText => save_text(p, wired(0), dirs),
        Op::ListMake => Data::concat(ins.iter().take(GROW).flatten().cloned().collect()).and_then(|d| out(vec![Some(d)])),
        Op::ListPick => match wired(0) {
            Some(d) => (|| {
                let len = d.len() as i64;
                let at = num_of(&nums.params(0), "index").round() as i64;
                let k = if at < 0 { len + at } else { at };
                if k < 0 || k >= len {
                    return Err(format!("只有 {len} 项，取不到第 {at} 项"));
                }
                out(vec![Some(d.range(k as usize, k as usize + 1))])
            })(),
            None => Err("什么都没接进来".into()),
        },
        Op::CustomCombo => {
            let lines = option_lines(&str_of(p, "options"));
            let (mut t, mut i) = (Vec::new(), Vec::new());
            for k in items() {
                let choice = str_of(&nums.params(k), "choice");
                // (as ComfyUI's: the choice, and where it is among the options; 0 if it is not one)
                i.push(lines.iter().position(|l| *l == choice).unwrap_or(0) as f64);
                t.push(choice);
            }
            out(vec![Some(Data::Text(t)), Some(Data::Number(i))])
        }
        _ => return None,
    })
}

/// Custom Combo's options: its text's lines, trimmed, the empty ones left out.
pub fn option_lines(s: &str) -> Vec<String> {
    s.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect()
}

fn expression(nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let wired: Vec<(usize, &Data)> = ins.iter().take(26).enumerate().filter_map(|(i, d)| d.as_ref().map(|d| (i, d))).collect();
    let n = wired.iter().map(|(_, d)| d.len()).max().unwrap_or(1).max(nums.len()).max(1);
    let (mut f, mut i, mut b) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..n {
        let mut names: HashMap<String, V> = HashMap::new();
        let mut values = Vec::new();
        for (port, d) in &wired {
            let v = match d {
                Data::Number(x) => {
                    let x = *cyc(x, k);
                    if x.fract() == 0.0 { V::Int(x) } else { V::Float(x) }
                }
                Data::Bool(x) => V::Bool(*cyc(x, k)),
                other => return Err(format!("「{}」要数，接进来的是{}", LETTERS[*port], other.ty().name())),
            };
            names.insert(LETTERS[*port].to_owned(), v.clone());
            values.push(v);
        }
        names.insert("values".into(), V::List(values));
        let v = expr::eval(&str_of(&nums.params(k), "expression"), &names)?;
        let (x, int, truth) = expr::outputs(&v)?;
        f.push(x);
        i.push(int);
        b.push(truth);
    }
    Ok(LocalOut { outs: vec![Some(Data::Number(f)), Some(Data::Number(i)), Some(Data::Bool(b))], shown: Vec::new(), texts: Vec::new() })
}

/// Convert Number: item `k` as a float and an int (towards zero; a text of an int is read as one).
fn convert_number(d: &Data, k: usize) -> Result<(f64, f64), String> {
    let (f, i) = match d {
        Data::Bool(v) => {
            let x = f64::from(u8::from(*cyc(v, k)));
            (x, x)
        }
        Data::Number(v) => {
            let x = *cyc(v, k);
            (x, x.trunc())
        }
        Data::Text(v) => {
            let t = cyc(v, k).trim();
            if t.is_empty() {
                return Err("空文本变不成数".into());
            }
            let x: f64 = t.parse().map_err(|_| format!("「{t}」变不成数"))?;
            (x, t.parse::<i64>().map(|n| n as f64).unwrap_or(x.trunc()))
        }
        other => return Err(format!("{}变不成数", other.ty().name())),
    };
    if !f.is_finite() {
        return Err("变出来不是有限的数".into());
    }
    Ok((f, i))
}

/// Resolution Selector: the width and height of `megapixels` (of 1024 × 1024) at an aspect ratio, each rounded to a
/// multiple (Python's round: half to even).
pub fn resolution(aspect: &str, megapixels: f64, multiple: f64) -> (f64, f64) {
    let (w, h) = ASPECTS.iter().find(|(n, ..)| *n == aspect).map(|(_, w, h)| (*w as f64, *h as f64)).unwrap_or((1.0, 1.0));
    let scale = (megapixels * 1024.0 * 1024.0 / (w * h)).sqrt();
    let r = |x: f64| {
        let q = x / multiple;
        let n = q.round();
        let n = if (q - q.trunc()).abs() == 0.5 && n % 2.0 != 0.0 { n - q.signum() } else { n };
        n * multiple
    };
    (r(w * scale), r(h * scale))
}

/// Color Picker: #RRGGBB or #RRGGBBAA as an RGB integer, its #rrggbb and its alpha.
pub fn color_picker(c: &str) -> Result<(f64, String, f64), String> {
    let c = c.trim();
    let bad = || "颜色要写成 #RRGGBB 或 #RRGGBBAA".to_owned();
    if !(c.len() == 7 || c.len() == 9) || !c.starts_with('#') || !c[1..].chars().all(|x| x.is_ascii_hexdigit()) {
        return Err(bad());
    }
    let byte = |i: usize| u8::from_str_radix(&c[i..i + 2], 16).map_err(|_| bad());
    let (r, g, b) = (byte(1)?, byte(3)?, byte(5)?);
    let alpha = if c.len() == 9 { f64::from(byte(7)?) / 255.0 } else { 1.0 };
    Ok((f64::from(r) * 65536.0 + f64::from(g) * 256.0 + f64::from(b), c[..7].to_owned(), alpha))
}

fn save_text(p: &Params, text: Option<Data>, dirs: &Dirs) -> Result<LocalOut, String> {
    let Some(Data::Text(texts)) = text else { return Err("什么都没接进来".into()) };
    let prefix = str_of(p, "prefix");
    let prefix = if prefix.trim().is_empty() { "Korat".to_owned() } else { prefix };
    let format = str_of(p, "format");
    let ext = if TEXT_FORMATS.contains(&format.as_str()) { format } else { "txt".to_owned() };
    for t in &texts {
        let body = if ext == "json" {
            // (JSON it can read is written laid out; else as it is)
            serde_json::from_str::<Value>(t).ok().and_then(|v| serde_json::to_string_pretty(&v).ok()).unwrap_or_else(|| t.clone())
        } else {
            t.clone()
        };
        let path = crate::outputs::next_output(&dirs.outputs, &prefix, &ext);
        std::fs::write(&path, body).map_err(|e| format!("没能保存文本：{e}"))?;
    }
    crate::outputs::touch();
    Ok(LocalOut { outs: vec![Some(Data::Text(texts.clone()))], shown: Vec::new(), texts })
}

/// The icon of one of these nodes.
pub fn icon(op: Op) -> Option<&'static str> {
    Some(match op {
        Op::Switch => "GitBranch",
        Op::Branch => "GitFork",
        Op::Not => "CircleSlash",
        Op::And => "CheckCircle2",
        Op::Or => "Circle",
        Op::Boolean => "SquareCheck",
        Op::Seed => "Sparkles",
        Op::Expression => "Code2",
        Op::NumberConvert => "RefreshCw",
        Op::Resolution => "Maximize",
        Op::ColorPick => "Palette",
        Op::PreviewText => "FileText",
        Op::SaveText => "Download",
        Op::ListMake => "ListChecks",
        Op::ListPick => "Filter",
        Op::CustomCombo => "ChevronsUpDown",
        op => return super::n_text::icon(op).or_else(|| super::n_image::icon(op)).or_else(|| super::n_media::icon(op)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolution_as_comfyuis() {
        assert_eq!(resolution("1:1 方形", 1.0, 8.0), (1024.0, 1024.0));
        assert_eq!(resolution("16:9 宽屏", 1.0, 8.0), (1368.0, 768.0));
        assert_eq!(resolution("2:3 竖版照片", 1.0, 64.0), (832.0, 1280.0));
    }

    #[test]
    fn color_picker_as_comfyuis() {
        assert_eq!(color_picker("#ff8000").unwrap(), (16744448.0, "#ff8000".to_owned(), 1.0));
        assert_eq!(color_picker("#00000080").unwrap().2, 128.0 / 255.0);
        assert!(color_picker("ff8000").is_err());
        assert!(color_picker("#ff80").is_err());
    }

    #[test]
    fn convert_number_as_comfyuis() {
        assert_eq!(convert_number(&Data::Text(vec![" 42 ".into()]), 0).unwrap(), (42.0, 42.0));
        assert_eq!(convert_number(&Data::Text(vec!["-2.7".into()]), 0).unwrap(), (-2.7, -2.0));
        assert_eq!(convert_number(&Data::Bool(vec![true]), 0).unwrap(), (1.0, 1.0));
        assert!(convert_number(&Data::Text(vec!["".into()]), 0).is_err());
        assert!(convert_number(&Data::Text(vec!["inf".into()]), 0).is_err());
    }

    #[test]
    fn lists_join_and_pick() {
        let d = Data::concat(vec![Data::Text(vec!["a".into()]), Data::Text(vec!["b".into(), "c".into()])]).unwrap();
        assert_eq!(d.words(), ["a", "b", "c"]);
        assert_eq!(d.range(2, 3).words(), ["c"]);
        assert!(Data::concat(vec![Data::Text(vec![]), Data::Number(vec![1.0])]).is_err());
        assert_eq!(option_lines(" a \n\n b"), vec!["a".to_string(), "b".to_string()]);
    }
}
