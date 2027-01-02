//! What the interface asks for: `{"do": "…"}` with what goes with it. Everything the user does to a workflow is here; the instances, the files and the
//! settings are in `pages`.

use std::path::PathBuf;
use std::sync::Arc;

use image::GrayImage;
use serde_json::{Value, json};

use crate::app::{App, Paint};
use crate::form::LayoutBox;
use crate::graph::{self, def};
use crate::phone::tr;
use crate::instances;
use crate::ui::flow::touch;

#[path = "pages.rs"]
mod pages;
pub use pages::setup;

pub type Done = Result<Value, String>;

pub const OK: Done = Ok(Value::Null);

/// What an act is given.
pub struct With<'a>(pub &'a Value);

impl With<'_> {
    pub fn id(&self, k: &str) -> Result<u64, String> {
        self.0[k].as_u64().ok_or_else(|| format!("{}: no {k}", self.0["do"]))
    }
    pub fn at(&self, k: &str) -> Result<usize, String> {
        self.id(k).map(|v| v as usize)
    }
    pub fn num(&self, k: &str) -> f32 {
        self.0[k].as_f64().unwrap_or(0.0) as f32
    }
    pub fn text(&self, k: &str) -> &str {
        self.0[k].as_str().unwrap_or("")
    }
    pub fn flag(&self, k: &str) -> bool {
        self.0[k] == true
    }
    pub fn ids(&self, k: &str) -> Vec<u64> {
        self.0[k].as_array().into_iter().flatten().filter_map(Value::as_u64).collect()
    }
    pub fn row(&self) -> Option<usize> {
        self.0["row"].as_u64().map(|r| r as usize)
    }
}

fn view(((x, y), zoom): ((f32, f32), f32)) -> Value {
    json!({"x": x, "y": y, "zoom": zoom})
}

pub fn act(app: &mut App, v: &Value, size: (f32, f32)) -> Done {
    let w = With(v);
    let what = w.text("do");
    if app.open.is_some() {
        if let Some(done) = on_canvas(app, what, &w, size) {
            return done;
        }
    }
    pages::act(app, what, &w)
}

fn on_canvas(app: &mut App, what: &str, w: &With, (width, height): (f32, f32)) -> Option<Done> {
    let (x, y) = (w.num("x"), w.num("y"));
    // (what a panel at the side covers is not seen)
    let width = touch::seen(width);
    Some((|| -> Done {
        match what {
            // ---- touches
            "tap" => return Ok(touch::tap(app, x, y, w.flag("many"))),
            "double" => return Ok(touch::double_tap(app, x, y)),
            "hold" => return Ok(touch::hold(app, x, y)),
            "let_go" => return Ok(touch::let_go(app, x, y)),
            "box" => touch::begin_box(app, x, y),
            "resize" => touch::begin_resize(app, w.id("id")?, x, y),
            "forget" => touch::forget(app),
            // ---- the view
            "covered" => touch::covered(w.num("top"), w.num("foot"), w.num("side")),
            "whole" => return Ok(view(touch::whole(app, width, height))),
            // (where a test's finger goes: the outputs of every node, then its inputs)
            "slots" => {
                let g = &app.graph;
                let on = |(x, y): (f32, f32)| json!([g.pan.0 + x * g.zoom, g.pan.1 + y * g.zoom]);
                return Ok(g.nodes.iter().filter(|n| n.pack == g.view).flat_map(|n| { let m = crate::graph::geom(n); m.outputs.iter().chain(&m.inputs).map(|q| on(*q)).collect::<Vec<_>>() }).collect());
            }
            "at" => {
                let id = w.id("id")?;
                return Ok(touch::at_item(app, id, width, height).map_or(Value::Null, view));
            }
            "sight" => {
                let id = w.id("id")?;
                return Ok(touch::into_sight(app, id, width, height).map_or(Value::Null, |(x, y)| json!({"x": x, "y": y})));
            }
            "settle" => {
                graph::save(app);
                return Ok(json!(touch::zoom_ends(app)));
            }
            // ---- what is chosen
            "select" => app.graph.sel = w.ids("ids"),
            "select_all" => graph::select_all(app),
            "bypass" => graph::toggle_bypass(app, &w.ids("ids")),
            "collapse" => {
                let ids = w.ids("ids");
                graph::set_collapsed(app, &ids, w.flag("on"));
            }
            "remove" => {
                let mut ids = w.ids("ids");
                if w.flag("inside") {
                    let within: Vec<u64> = ids.iter().flat_map(|id| app.graph.group_members(*id)).collect();
                    ids.extend(within);
                }
                graph::remove_items(app, &ids);
            }
            "duplicate" => graph::duplicate(app),
            "copy" => return Ok(json!(graph::copy_items(app, &app.graph.sel.clone()))),
            "paste" => {
                let (gx, gy) = app.graph.to_canvas((0.0, 0.0), x, y);
                if !graph::paste_items(app, w.text("text"), Some((gx, gy)), false) {
                    return Err("剪贴板里没有节点".into());
                }
            }
            "is_clip" => return Ok(json!(graph::is_clip(w.text("text")))),
            "align" => touch::align(app, w.text("how")),
            "tidy" => graph::tidy(app, w.num("gap")),
            "group" => graph::group_sel(app),
            "add_group" => {
                let at = app.graph.to_canvas((0.0, 0.0), x, y);
                graph::add_group(app, at);
            }
            "group_color" => {
                let (id, color) = (w.id("id")?, w.at("color")?);
                if let Some(q) = app.graph.group_mut(id) {
                    q.color = color;
                }
                graph::save(app);
            }
            "fit_group" => graph::fit_group(app, w.id("id")?),
            "members" => app.graph.sel = app.graph.group_members(w.id("id")?),
            "pack" => graph::pack_sel(app),
            "unpack" => graph::unpack(app, w.id("id")?),
            "open_pack" => graph::open_pack(app, w.id("id")?),
            "leave" => graph::leave_to(app, w.id("to")?),
            "unexpose" => graph::unexpose(app, w.flag("out"), w.at("k")?),
            "rename" => touch::rename(app, w.id("id")?, w.text("title")),
            // ---- wires
            "wait" => touch::wait_for(app, (w.id("id")?, w.at("k")?), w.flag("out")),
            "partners" => return Ok(touch::partners(app, (w.id("id")?, w.at("k")?), w.flag("out"))),
            "connect" => {
                let (from, out, to, port) = (w.id("from")?, w.at("out")?, w.id("to")?, w.at("port")?);
                let g = &mut app.graph;
                graph::shapes::take(g, to, Some(port), (from, out)).unwrap_or_else(|| g.connect(from, out, to, port))?;
                graph::save(app);
            }
            "disconnect" => {
                app.graph.disconnect(w.id("to")?, w.at("port")?);
                graph::save(app);
            }
            // ---- nodes to add
            "kinds" => return Ok(touch::kinds(app, w.text("q"), w.flag("wire"))),
            "add" => {
                let op = graph::op_of(w.text("key")).ok_or("服务端没有这个节点")?;
                let spot = w.0["x"].is_number().then_some((x, y));
                return Ok(json!(touch::add(app, op, spot, w.flag("wire"), (width, height))));
            }
            // ---- options
            "set" => touch::set(app, w.id("id")?, w.text("key"), &w.0["value"]),
            "saved" => {
                // (a text was typed: the names in it are the node's inputs from here on)
                graph::shapes::typed_out(&mut app.graph);
                graph::save(app);
            }
            "step" => touch::step(app, w.id("id")?, w.text("key"), f64::from(w.num("by"))),
            "dice" => {
                let id = w.id("id")?;
                let on = if w.flag("on") { graph::SEED_RANDOM } else { graph::SEED_FIXED };
                graph::set_param(app, id, graph::SEED_CONTROL, json!(on));
                graph::save(app);
            }
            "roll" => {
                let id = w.id("id")?;
                if let Some(op) = app.graph.node(id).map(|n| n.op) {
                    graph::set_param(app, id, "seed", json!(graph::new_seed(op)));
                    graph::save(app);
                }
            }
            "choices" => return Ok(touch::choices_of(app, w.id("id")?, w.text("key"), w.row())),
            "choose" => {
                let (id, key, value) = (w.id("id")?, w.text("key"), w.text("value").to_owned());
                if app.graph.node(id).and_then(|n| def(n.op).widget(key)).is_some_and(|x| matches!(x, graph::W::Loras { .. })) {
                    graph::set_lora(app, id, w.row(), value);
                } else {
                    graph::set_param(app, id, key, json!(value));
                }
                graph::save(app);
            }
            "strength" => {
                let (id, row, v) = (w.id("id")?, w.at("row")?, w.0["value"].as_f64().ok_or("LoRA 强度必须是数字")?);
                graph::set_lora_strength(app, id, row, v.clamp(-4.0, 4.0));
            }
            "drop_lora" => graph::remove_lora(app, w.id("id")?, w.at("row")?),
            "lora_more" => return Ok(lora_more(app, w.id("id")?)),
            "set_lora_more" => {
                graph::set_lora_has(app, w.id("id")?, w.at("row")?, w.text("key"), w.0["value"].clone());
                graph::save(app);
            }
            "press" => graph::press_button(app, w.id("id")?, w.text("key")),
            // ---- files
            "choose_file" => graph::choose_file(app, w.id("id")?, w.text("value").to_owned()),
            "put_file" => graph::put_file(app, w.id("id")?, PathBuf::from(w.text("path"))),
            "drop" => {
                let paths = w.0["paths"].as_array().into_iter().flatten().filter_map(Value::as_str).map(PathBuf::from).collect();
                let at = w.0["x"].is_number().then(|| app.graph.to_canvas((0.0, 0.0), x, y));
                graph::drop_files(app, paths, at);
            }
            // ---- what is drawn on a picture
            "mask" => return mask(app, w.id("id")?),
            "set_mask" => return set_mask(app, w.id("id")?, w.text("path")),
            "clear_mask" => graph::clear_mask(app, w.id("id")?),
            "boxes" => return boxes(app, w.id("id")?),
            "set_boxes" => {
                let id = w.id("id")?;
                let l: Vec<LayoutBox> = serde_json::from_value(w.0["boxes"].clone()).map_err(|e| e.to_string())?;
                let meta = w.text("meta").trim().to_owned();
                let n = app.graph.node_mut(id).ok_or("节点不在了")?;
                n.layout = l;
                if meta.is_empty() { drop(n.params.remove(graph::LAYOUT_META)) } else { drop(n.params.insert(graph::LAYOUT_META.into(), json!(meta))) }
                graph::save(app);
            }
            "marks" => return marks(app, w.id("id")?, w.text("key")),
            "set_marks" => {
                let id = w.id("id")?;
                let v = &w.0["marks"];
                graph::set_param(app, id, w.text("key"), if v.as_array().is_none_or(Vec::is_empty) { Value::Null } else { v.clone() });
                graph::refresh_families(app);
                graph::save(app);
            }
            // ---- back and forth
            "undo" => graph::undo(app),
            "redo" => graph::redo(app),
            // ---- runs
            "run" => {
                let targets = w.ids("ids");
                let count = w.0["count"].as_u64().map_or(app.graph.batch, |c| c as u32);
                graph::enqueue_to(app, &targets, w.0["anew"].as_u64(), count);
            }
            "run_chosen" => {
                let ends = touch::ends(app);
                let batch = app.graph.batch;
                graph::enqueue_to(app, &ends, None, batch);
            }
            "batch" => app.graph.batch = w.id("n")?.clamp(1, 99) as u32,
            "withdraw" => {
                let (tab, no) = (w.id("tab")?, w.id("no")?);
                app.in_tab(tab, |app| graph::withdraw(app, no));
            }
            "clear_waits" => each_tab(app, graph::clear_queue),
            "clear_over" => each_tab(app, graph::clear_done),
            "show" => {
                let (tab, id) = (w.id("tab")?, w.id("id")?);
                instances::switch_tab(app, tab);
                crate::ui::flow::show_node(app, id);
                return Ok(touch::at_item(app, id, width, height).map_or(Value::Null, view));
            }
            _ => return Err(String::new()),
        }
        OK
    })())
    .filter(|r| !matches!(r, Err(e) if e.is_empty()))
}

fn each_tab(app: &mut App, f: fn(&mut App)) {
    let tabs: Vec<u64> = app.current().map(|i| i.tabs.iter().map(|t| t.id).collect()).unwrap_or_default();
    for t in tabs {
        app.in_tab(t, f);
    }
}

/// What each LoRA of a loader has besides its strength.
fn lora_more(app: &App, id: u64) -> Value {
    let Some(n) = app.graph.node(id) else { return Value::Null };
    let of: Vec<&(graph::W, graph::More)> = def(n.op).more.iter().flat_map(|m| m.row).filter(|(_, m)| !n.lacks.contains(graph::of_row(m.key))).collect();
    let rows = n.loras().into_iter().enumerate().map(|(row, (file, _))| {
        let options: Vec<Value> = of
            .iter()
            .map(|(w, m)| {
                let (label, start) = (tr(w.label()), w.default_value());
                let (name, rest) = graph::name_and_rest(&label);
                let kind = match w {
                    graph::W::Toggle { .. } => "toggle",
                    graph::W::Int { .. } | graph::W::Float { .. } => "number",
                    _ => "text",
                };
                let hint = if m.key == "blocks" { "0-9: 0.5, 10: 0".to_owned() } else { rest.map_or_else(|| crate::form::num_text(&start), str::to_owned) };
                json!({"key": m.key, "name": name, "kind": kind, "hint": hint, "start": start, "value": graph::lora_has(n, row, m.key)})
            })
            .collect();
        json!({"file": file, "name": graph::file_label(&file).rsplit('/').next().unwrap_or("").trim_end_matches(".safetensors"), "options": options})
    });
    rows.collect()
}

/// A loader's picture and the mask painted on it (as a file, white where it is masked).
fn mask(app: &mut App, id: u64) -> Done {
    let n = app.graph.node(id).ok_or("节点不在了")?;
    let l = n.images.first().ok_or("先加载一张图像，再编辑遮罩")?;
    let (w, h) = crate::imgops::canvas_size(l.input.natural, crate::pics::FULL);
    let picture = graph::input_path(app, &l.file);
    let file = match &l.mask {
        Some(m) if m.painted() => {
            let img = GrayImage::from_raw(m.w, m.h, m.px.clone()).ok_or("the mask has another size")?;
            let to = crate::outputs::next_temp(&app.temp_dir(), "png");
            img.save(&to).map_err(|e| e.to_string())?;
            Some(to)
        }
        _ => None,
    };
    Ok(json!({"picture": picture, "w": w, "h": h, "mask": file}))
}

fn set_mask(app: &mut App, id: u64, path: &str) -> Done {
    let (dir, tab) = (PathBuf::from(path), app.graph.tab);
    app.spawn(move |task| {
        let read = std::fs::read(&dir).map_err(|e| e.to_string()).and_then(|b| image::load_from_memory(&b).map_err(|e| e.to_string())).map(|i| i.into_luma8());
        task.post(move |app| {
            app.in_tab(tab, |app| match read {
                Ok(img) => {
                    let (w, h) = img.dimensions();
                    if let Some(l) = app.graph.node_mut(id).and_then(|n| n.images.first_mut()) {
                        let pic = l.input.pic;
                        let old = l.mask.replace(Paint::new(w, h, img.into_raw(), pic));
                        if let Some(m) = old {
                            m.release();
                        }
                    }
                    graph::save(app);
                    fluent::el::repaint();
                }
                Err(e) => app.graph.note = Some(e),
            });
        });
    });
    OK
}

/// The boxes of an encoder's layout or a prompt's regions, and the shape they are drawn on.
fn boxes(app: &App, id: u64) -> Done {
    let n = app.graph.node(id).ok_or("节点不在了")?;
    let regions = def(n.op).boxes().is_some_and(|b| b.1);
    let (w, h) = crate::ui::canvas::sampled_from(app, id).unwrap_or((1024, 1024));
    Ok(json!({"boxes": n.layout, "regions": regions, "meta": n.text(graph::LAYOUT_META), "w": w, "h": h}))
}

/// The marks of a node, and what they are set on.
fn marks(app: &App, id: u64, key: &str) -> Done {
    let n = app.graph.node(id).ok_or("节点不在了")?;
    let on = crate::ui::marks::marked(app, id);
    let colors: Vec<String> = graph::marks::COLOURS.iter().map(|c| format!("#{c:06x}")).collect();
    Ok(json!({"marks": n.params.get(key).cloned().unwrap_or(json!([])), "on": on, "video": on.as_deref().is_some_and(|p| crate::outputs::played(p) == Some(graph::Ty::Video)), "colors": colors}))
}

/// A picture of a job as its file, made when it has none (what is only shown may be in memory alone).
pub fn file_of(app: &mut App, job: u64) -> Option<PathBuf> {
    let j = app.jobs.get(&job)?;
    if let Some(f) = &j.file {
        return Some(f.clone());
    }
    let bytes: Arc<Vec<u8>> = j.bytes.clone()?;
    let to = crate::outputs::next_temp(&app.temp_dir(), crate::imgops::kind_of(&bytes).1);
    std::fs::write(&to, bytes.as_slice()).ok()?;
    if let Some(j) = app.jobs.get_mut(&job) {
        j.file = Some(to.clone());
    }
    Some(to)
}

