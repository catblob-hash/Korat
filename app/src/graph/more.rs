//! ComfyUI's model-free core nodes, ported: logic (If / Else, Switch, Logic), numbers (Number, Seed, Math Expression, whose inputs are the
//! names in it: see `shapes`; Convert to Number, Resolution, Color) and lists. Each works item by item on its input lists, as every local node
//! here does.

use std::collections::HashMap;

use serde_json::Value;

use super::expr::{self, V};
use super::local::{Dirs, LocalOut, Nums, cyc, num_of, str_of};
use super::{Data, Do, Params, Ty};

/// Logic's operations.
pub const LOGIC_OPS: &[&str] = &["与", "或", "异或", "非"];
/// How many inputs the growing nodes have (Switch, Logic, Create List, Join Text).
pub const GROW: usize = 8;
/// Every one of them.
pub(super) const ALL: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
pub(super) const NUMBERED: [&str; GROW] = ["输入1", "输入2", "输入3", "输入4", "输入5", "输入6", "输入7", "输入8"];

/// If / Else's inputs.
const SIDES: [&str; 2] = ["为真时", "为假时"];

/// The lazy inputs a switch picks, from what decides it (`eager`: its other inputs) and its widgets; `wired`: whether
/// an input has a wire.
pub fn picked_ports(op: Do, p: &Params, eager: &[Option<Data>], wired: &dyn Fn(usize) -> bool) -> Result<Vec<usize>, String> {
    let port = match op {
        Do::IfElse => {
            let on = match eager.get(2) {
                Some(Some(Data::Bool(v))) => one(v, "判断条件")?,
                _ => p.get("condition").and_then(Value::as_bool).unwrap_or(false),
            };
            usize::from(!on)
        }
        Do::Branch => {
            let k = match eager.get(GROW) {
                Some(Some(Data::Number(v))) => one(v, "选择")?,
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
        return Err(format!("选中的「{}」没接", if op == Do::IfElse { SIDES[port] } else { NUMBERED[port] }));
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
    /// Lists one after another: of one kind, or of what all of them can be told as (numbers among texts, masks among pictures).
    pub fn concat(mut parts: Vec<Data>) -> Result<Data, String> {
        if let Some(ty) = parts.iter().map(Data::ty).find(|t| parts.iter().all(|d| d.ty().fits(*t)) && parts.iter().any(|d| d.ty() != *t)) {
            parts = parts.into_iter().filter_map(|d| d.convert(ty)).collect();
        }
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
                (Data::Files(t, mut a), Data::Files(u, b)) if t == u => {
                    a.extend(b);
                    Data::Files(t, a)
                }
                _ if ty.0 != ty.1 => return Err(format!("{}和{}不能放进一个列表", ty.0.name(), ty.1.name())),
                _ => return Err(format!("{}不能合成列表", ty.0.name())),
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
            Data::Files(t, v) => Data::Files(*t, of(v, idx)),
            other => other.clone(),
        }
    }
}

/// Runs an ability.
pub fn run(op: Do, p: &Params, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let out = |outs: Vec<Option<Data>>| Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() });
    let wired = |i: usize| ins.get(i).cloned().flatten();
    let items = || 0..nums.len().max(1);
    match op.0.split('.').next().unwrap_or("") {
        "text" => return super::n_text::run(op, nums, ins),
        "image" | "mask" => return super::n_image::run(op, nums, ins, dirs),
        "audio" | "video" if op != Do::BurnSubtitles => return super::n_media::run(op, nums, ins, dirs),
        "mesh" | "splat" => return super::n_mesh::run(op, nums, ins, dirs),
        "video" | "subtitle" | "midi" | "file" => return super::n_doc::run(op, nums, ins, dirs),
        _ => {}
    }
    match op {
        Do::IfElse | Do::Branch => (|| {
            let ports = picked_ports(op, p, ins, &|i| ins.get(i).is_some_and(Option::is_some))?;
            let d = ports.first().and_then(|i| wired(*i)).ok_or("选中的那边没有东西")?;
            out(vec![Some(d)])
        })(),
        Do::Logic => {
            let all: Vec<Data> = ins.iter().take(GROW).flatten().filter(|d| d.len() > 0).cloned().collect();
            if all.is_empty() {
                return Err("什么都没接进来".into());
            }
            let is = |k: usize| {
                let on = all.iter().filter(|d| truthy(d, k)).count();
                match LOGIC_OPS.iter().position(|o| *o == str_of(&nums.params(k), "op")).unwrap_or(0) {
                    0 => on == all.len(),
                    1 => on > 0,
                    2 => on % 2 == 1,
                    _ => on == 0,
                }
            };
            out(vec![Some(Data::Bool((0..all.iter().map(Data::len).max().unwrap_or(1).max(nums.len())).map(is).collect()))])
        }
        Do::Boolean => out(vec![Some(Data::Bool(items().map(|k| nums.params(k).get("value").and_then(Value::as_bool).unwrap_or(false)).collect()))]),
        Do::Seed => out(vec![Some(Data::Number(items().map(|k| num_of(&nums.params(k), "seed").max(0.0).round()).collect()))]),
        Do::Number => out(vec![Some(Data::Number(items().map(|k| num_of(&nums.params(k), "value")).collect()))]),
        Do::Formula => expression(nums, ins),
        Do::ToNumber => match wired(0) {
            Some(d) => (0..d.len()).map(|k| to_number(&d, k)).collect::<Result<_, _>>().and_then(|v| out(vec![Some(Data::Number(v))])),
            None => Err("什么都没接进来".into()),
        },
        Do::Resolution => {
            let (mut w, mut h) = (Vec::new(), Vec::new());
            for k in items() {
                let pk = nums.params(k);
                let (a, b) = resolution(&str_of(&pk, "aspect_ratio"), num_of(&pk, "megapixels"), num_of(&pk, "multiple").max(1.0));
                w.push(a);
                h.push(b);
            }
            out(vec![Some(Data::Number(w)), Some(Data::Number(h))])
        }
        Do::ColorPick => (|| {
            let (mut rgb, mut hex, mut alpha) = (Vec::new(), Vec::new(), Vec::new());
            for k in items() {
                let (i, h, a) = color_picker(&str_of(&nums.params(k), "color"))?;
                rgb.push(i);
                hex.push(h);
                alpha.push(a);
            }
            out(vec![Some(Data::Number(rgb)), Some(Data::Text(hex)), Some(Data::Number(alpha))])
        })(),
        Do::ListMake => Data::concat(ins.iter().take(GROW).flatten().cloned().collect()).and_then(|d| out(vec![Some(d)])),
        Do::ListSlice | Do::ListRepeat | Do::ListShuffle => {
            let Some(d) = wired(0).filter(|d| d.len() > 0) else { return Err("什么都没接进来".into()) };
            let p = nums.params(0);
            let len = d.len();
            let idx: Vec<usize> = match op {
                Do::ListSlice => {
                    let (start, count) = (num_of(&p, "start").round() as i64, num_of(&p, "count").max(0.0) as usize);
                    let Some(from) = usize::try_from(if start < 0 { len as i64 + start } else { start }).ok().filter(|f| *f < len) else {
                        return Err(format!("列表只有 {len} 项，起始 {start} 超出了范围"));
                    };
                    (from..if count == 0 { len } else { len.min(from + count) }).collect()
                }
                Do::ListRepeat => (0..num_of(&p, "amount").max(1.0) as usize).flat_map(|_| 0..len).collect(),
                _ => super::n_image::Mt::new(num_of(&p, "seed").max(0.0) as u64).permutation(len),
            };
            // (what goes along: the item beside each, as lists of two lengths always go together)
            let along = wired(1).filter(|b| op == Do::ListShuffle && b.len() > 0).map(|b| b.pick(&idx.iter().map(|i| i % b.len()).collect::<Vec<_>>()));
            out(std::iter::once(Some(d.pick(&idx))).chain((op == Do::ListShuffle).then_some(along)).collect())
        }
        _ => Err(format!("{op:?} is not done here")),
    }
}

/// Custom Combo's options: its text's lines, trimmed, the empty ones left out.
pub fn option_lines(s: &str) -> Vec<String> {
    s.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect()
}

/// Math Expression: what comes in for each name, an item of each at a time.
fn expression(nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let named: Vec<(&str, &Data)> = nums.d.inputs.iter().zip(ins).filter(|(s, _)| s.widget.is_none()).filter_map(|(s, d)| Some((s.key, d.as_ref()?))).filter(|(_, d)| d.len() > 0).collect();
    let n = named.iter().map(|(_, d)| d.len()).max().unwrap_or(1).max(nums.len());
    let (mut x, mut truth) = (Vec::new(), Vec::new());
    for k in 0..n {
        let mut names: HashMap<String, V> = HashMap::new();
        for (name, d) in &named {
            let v = match d {
                Data::Number(x) => {
                    let x = *cyc(x, k);
                    if x.fract() == 0.0 { V::Int(x) } else { V::Float(x) }
                }
                Data::Bool(x) => V::Bool(*cyc(x, k)),
                other => return Err(format!("「{name}」要数值，接进来的是{}", other.ty().name())),
            };
            names.insert((*name).to_owned(), v);
        }
        let (v, is) = expr::outputs(&expr::eval(&str_of(&nums.params(k), "expression"), &names)?)?;
        x.push(v);
        truth.push(is);
    }
    Ok(LocalOut { outs: vec![Some(Data::Number(x)), Some(Data::Bool(truth))], shown: Vec::new(), texts: Vec::new() })
}

/// Convert to Number: item `k` of what came in.
fn to_number(d: &Data, k: usize) -> Result<f64, String> {
    let x = match d {
        Data::Bool(v) => f64::from(u8::from(*cyc(v, k))),
        Data::Number(v) => *cyc(v, k),
        Data::Text(v) => {
            let t = cyc(v, k).trim();
            if t.is_empty() {
                return Err("空文本不是数值".into());
            }
            t.parse().map_err(|_| format!("「{t}」不是数值"))?
        }
        other => return Err(format!("{}不能转换为数值", other.ty().name())),
    };
    if x.is_finite() { Ok(x) } else { Err("结果不是有限的数".into()) }
}

/// Resolution: the width and height of `megapixels` (of 1024 × 1024) at an aspect ratio, each rounded to a
/// multiple (Python's round: half to even).
pub fn resolution(aspect: &str, megapixels: f64, multiple: f64) -> (f64, f64) {
    let (w, h) = aspect.split_once(':').and_then(|(w, h)| Some((w.parse::<f64>().ok()?, h.parse::<f64>().ok()?))).unwrap_or((1.0, 1.0));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolution_as_comfyuis() {
        assert_eq!(resolution("1:1", 1.0, 8.0), (1024.0, 1024.0));
        assert_eq!(resolution("16:9", 1.0, 8.0), (1368.0, 768.0));
        assert_eq!(resolution("2:3", 1.0, 64.0), (832.0, 1280.0));
        assert!(super::super::ability::choices(Do::Resolution, "aspect_ratio").iter().all(|a| *a == "1:1" || resolution(a, 1.0, 8.0) != (1024.0, 1024.0)), "every one is read");
    }

    #[test]
    fn color_picker_as_comfyuis() {
        assert_eq!(color_picker("#ff8000").unwrap(), (16744448.0, "#ff8000".to_owned(), 1.0));
        assert_eq!(color_picker("#00000080").unwrap().2, 128.0 / 255.0);
        assert!(color_picker("ff8000").is_err());
        assert!(color_picker("#ff80").is_err());
    }

    #[test]
    fn a_text_or_a_truth_is_a_number() {
        assert_eq!(to_number(&Data::Text(vec![" 42 ".into(), "-2.7".into()]), 1), Ok(-2.7));
        assert_eq!(to_number(&Data::Bool(vec![true]), 0), Ok(1.0));
        for bad in ["", "inf", "12 px"] {
            assert!(to_number(&Data::Text(vec![bad.into()]), 0).is_err(), "{bad}");
        }
    }

    #[test]
    fn lists_join_and_pick() {
        let d = Data::concat(vec![Data::Text(vec!["a".into()]), Data::Text(vec!["b".into(), "c".into()])]).unwrap();
        assert_eq!(d.words(), ["a", "b", "c"]);
        assert_eq!(d.pick(&[2, 0]).words(), ["c", "a"]);
        // (what can be told as the others' kind is, whichever comes first)
        assert_eq!(Data::concat(vec![Data::Number(vec![0.5]), Data::Text(vec!["b".into()]), Data::Bool(vec![true])]).unwrap().words(), ["0.5", "b", "true"]);
        let px = |ty: Ty| if ty == Ty::Mask { Data::Mask(vec![super::super::Px::gray(image::GrayImage::new(2, 3))]) } else { Data::Image(vec![super::super::Px::rgba(image::RgbaImage::new(1, 1))]) };
        assert!(matches!(Data::concat(vec![px(Ty::Mask), px(Ty::Image)]), Ok(Data::Image(v)) if v.len() == 2 && (v[0].w, v[0].h) == (2, 3)));
        assert!(matches!(Data::concat(vec![px(Ty::Mask), px(Ty::Mask)]), Ok(Data::Mask(_))));
        assert_eq!(Data::concat(vec![px(Ty::Image), Data::Text(vec!["a".into()])]).unwrap_err(), "图像和文本不能放进一个列表");
        assert_eq!(option_lines(" a \n\n b"), vec!["a".to_string(), "b".to_string()]);
    }
}
