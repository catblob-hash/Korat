//! Generating: a node's request with its pictures put in (off the UI thread), queued on the backend as one batch per
//! request (the switch to its setup, then the generation: `/studio/queue`), its events followed, and what comes back saved on this machine with its parameters. Also the painters' live textures and a few
//! file actions.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use fluent::el::repaint;
use serde_json::{Value, json};

use crate::app::{App, Job, Paint, Task};
use crate::conn::cancel_remote;

use crate::graph::remote::{self, RNode};
use crate::imgops;
use crate::net::Endpoint;
use crate::pics;

fn post_job(task: &Task, id: u64, f: impl FnOnce(&mut Job) + Send + 'static) {
    task.post(move |app| {
        if let Some(j) = app.jobs.get_mut(&id) {
            f(j);
        }
        repaint();
    });
}

/// What a backend graph made for this machine: a picture or a video, saved under `outputs/`.
pub struct Made {
    pub bytes: Arc<Vec<u8>>,
    pub video: bool,
    pub file: PathBuf,
    pub shown: Option<(pics::Pic, (u32, u32))>,
    pub params: Value,
    pub ms: u64,
    pub error: Option<String>,
}

/// What a backend graph's outputs made: pictures and videos, and texts (by output, one per item).
#[derive(Default)]
pub struct Ran {
    pub made: Vec<Made>,
    pub texts: BTreeMap<usize, Vec<String>>,
    pub ms: u64,
}

/// Runs a piece of the backend's graph (`/studio/prompt`): its progress on job `id` (a text as it is generated to
/// `on_text`: output, item, the new part), then what its outputs made, fetched and saved. Err("cancelled") when it was
/// cancelled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_graph(
    task: &Task,
    endpoint: &Endpoint,
    id: u64,
    nodes: &BTreeMap<String, Arc<RNode>>,
    outputs: &[(String, usize)],
    preview: bool,
    place: String,
    out_dir: PathBuf,
    on_text: &dyn Fn(&Task, usize, usize, String),
) -> Result<Ran, String> {
    let t0 = std::time::Instant::now();
    post_job(task, id, |j| {
        j.state = "queued".into();
        j.stage = "queued".into();
    });
    let cancel = {
        let (tx, rx) = std::sync::mpsc::channel();
        task.post(move |app| {
            let _ = tx.send(app.jobs.get(&id).map(|j| j.cancel.clone()));
        });
        rx.recv_timeout(std::time::Duration::from_secs(5)).ok().flatten()
    };
    if cancel.as_ref().is_some_and(|c| c.load(Ordering::SeqCst)) {
        return Err("cancelled".into());
    }
    let body = remote::request(nodes, outputs, preview)?;
    let answer = endpoint.post_json("/studio/prompt", &body)?;
    let rid = answer["id"].as_str().ok_or("后端的队列没有回答")?.to_owned();
    {
        let rid = rid.clone();
        post_job(task, id, move |j| j.remote = Some(rid));
    }
    let mut cancel_sent = false;
    let mut files: Vec<u64> = Vec::new();
    let mut texts: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut done = false;
    let mut failure: Option<String> = None;
    let r = endpoint.get_sse(&format!("/studio/generations/{rid}/events"), |event, data| {
        if let Some(c) = &cancel
            && c.load(Ordering::SeqCst)
            && !cancel_sent
        {
            cancel_sent = true;
            cancel_remote(endpoint, &rid);
        }
        if event == ":" {
            return true;
        }
        let v: Value = serde_json::from_str(data).unwrap_or(Value::Null);
        match event {
            "started" => {
                post_job(task, id, |j| {
                    j.state = "running".into();
                    j.stage = "engine".into();
                });
                true
            }
            "stage" => {
                let stage = v["stage"].as_str().unwrap_or("").to_owned();
                post_job(task, id, move |j| {
                    j.state = "running".into();
                    j.stage = stage;
                });
                true
            }
            "step" => {
                let (step, total, ms) = (v["step"].as_u64().unwrap_or(0), v["total"].as_u64().unwrap_or(0), v["ms"].as_f64().unwrap_or(0.0));
                let preview = v["preview"].as_str().and_then(pics::data_url_bytes).and_then(|b| pics::texture(&b, 1024).ok()).map(|(pic, _)| pic);
                task.post(move |app| {
                    match app.jobs.get_mut(&id) {
                        Some(j) => {
                            j.state = "running".into();
                            j.stage = "sampling".into();
                            j.step = step;
                            j.total = total;
                            j.ms = ms;
                            if let Some(pic) = preview
                                && let Some(old) = j.preview.replace(pic)
                            {
                                old.release();
                            }
                        }
                        None => {
                            if let Some(pic) = preview {
                                pic.release();
                            }
                        }
                    }
                    repaint();
                });
                true
            }
            "text" => {
                let (k, i) = (v["output"].as_u64().unwrap_or(0) as usize, v["index"].as_u64().unwrap_or(0) as usize);
                if let Some(d) = v["delta"].as_str().filter(|d| !d.is_empty()) {
                    on_text(task, k, i, d.to_owned());
                }
                true
            }
            "output" => {
                match v["text"].as_str() {
                    Some(t) => {
                        let (k, i) = (v["output"].as_u64().unwrap_or(0) as usize, v["index"].as_u64().unwrap_or(0) as usize);
                        let l = texts.entry(k).or_default();
                        if l.len() <= i {
                            l.resize(i + 1, String::new());
                        }
                        l[i] = t.to_owned();
                    }
                    None => files.extend(v["file"].as_u64()),
                }
                true
            }
            "done" => {
                done = true;
                false
            }
            "error" | "cancelled" => {
                failure = Some(if event == "cancelled" { "cancelled".into() } else { v["message"].as_str().map(crate::i18n::from_backend).unwrap_or_else(|| "出错了".to_owned()) });
                false
            }
            _ => true,
        }
    });
    if let Err(e) = r {
        failure.get_or_insert(e);
    }
    if !done {
        return Err(failure.unwrap_or_else(|| "后端没给结果就断开了".into()));
    }
    // ---- fetched and saved
    let _ = std::fs::create_dir_all(&out_dir);
    let total_ms = t0.elapsed().as_millis() as u64;
    let kept = remote::kept(nodes, outputs);
    let prompt = remote::prompt_of(nodes);
    let mut made = Vec::new();
    for k in files {
        let bytes = endpoint.get_raw(&format!("/studio/generations/{rid}/files/{k}"))?;
        let video = bytes.len() > 12 && &bytes[4..8] == b"ftyp";
        let shown = if video { None } else { pics::texture(&bytes, pics::FULL).ok() };
        let mut params = json!({"graph": kept, "backend": place, "prompt": prompt, "total_ms": total_ms, "output": k});
        if let Some((_, (w, h))) = &shown {
            (params["width"], params["height"]) = (json!(w), json!(h));
        }
        // (shown only: into the temp folder, as ComfyUI's previews; Save writes to the outputs folder)
        let path = crate::outputs::next_temp(&out_dir, if video { "mp4" } else { imgops::kind_of(&bytes).1 });
        let saved = std::fs::write(&path, &bytes);
        made.push(Made { bytes: Arc::new(bytes), video, file: path, shown, params, ms: total_ms, error: saved.err().map(|e| format!("没能保存：{e}")) });
    }
    Ok(Ran { made, texts, ms: total_ms })
}

/// `YYYYmmdd_HHMMSS` in local time where the system says what that is.
#[cfg_attr(windows, allow(unreachable_code))]
pub(crate) fn timestamp() -> String {
    #[cfg(windows)]
    {
        let (y, mo, d, h, mi, s) = crate::win::local_now();
        return format!("{y:04}{mo:02}{d:02}_{h:02}{mi:02}{s:02}");
    }
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    #[cfg(unix)]
    {
        // SAFETY: localtime_r writes into the tm we own; time_t is i64 on the platforms built for.
        unsafe {
            let t = secs as libc::time_t;
            let mut tm: libc::tm = std::mem::zeroed();
            if !libc::localtime_r(&t, &mut tm).is_null() {
                return format!("{:04}{:02}{:02}_{:02}{:02}{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
            }
        }
    }
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // civil from days (UTC)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}{m:02}{d:02}_{:02}{:02}{:02}", rem / 3600, rem / 60 % 60, rem % 60)
}

/// An empty mask (or one given), as a live texture.
pub fn new_mask(w: u32, h: u32, px: Vec<u8>) -> Paint {
    let tex = fluent::queue_live_image(w, h);
    fluent::write_image(tex, 0, 0, w, h, imgops::mask_overlay(&px, w, (0, 0, w, h)));
    Paint { w, h, color: false, px, tex, undo: Vec::new(), last: None, version: 0 }
}

/// Shows a whole painted canvas again after a change to all of it.
pub fn upload_paint(p: &mut Paint) {
    let bytes = if p.color { p.px.clone() } else { imgops::mask_overlay(&p.px, p.w, (0, 0, p.w, p.h)) };
    fluent::write_image(p.tex, 0, 0, p.w, p.h, bytes);
    p.version += 1;
}

/// Writes a picture where the user picks.
pub fn save_as(app: &mut App, bytes: Arc<Vec<u8>>, name: String) {
    app.spawn(move |_| {
        if let Some(path) = rfd::FileDialog::new().set_file_name(&name).save_file() {
            let _ = std::fs::write(path, bytes.as_slice());
        }
    });
}

pub fn copy_image(app: &mut App, bytes: Arc<Vec<u8>>) {
    app.spawn(move |_| {
        if let Some((rgba, w, h)) = pics::rgba(&bytes)
            && let Ok(mut clipboard) = arboard::Clipboard::new()
        {
            let _ = clipboard.set_image(arboard::ImageData { width: w as usize, height: h as usize, bytes: std::borrow::Cow::Owned(rgba) });
        }
    });
}

/// Opens a file with the system's default program (videos, the outputs folder).
pub fn open_path(path: &Path) {
    crate::proc::open(path);
}

/// Shows a file in the system's file manager, selected.
pub fn reveal_path(path: &Path) {
    #[cfg(target_os = "macos")]
    let _ = crate::proc::command("open").arg("-R").arg(path).spawn();
    #[cfg(windows)]
    let _ = crate::proc::command("explorer").arg(format!("/select,{}", path.display())).spawn();
    #[cfg(not(any(target_os = "macos", windows)))]
    let _ = crate::proc::command("xdg-open").arg(path.parent().unwrap_or(path)).spawn();
}

/// What a stage is called on screen.
pub fn stage_label(stage: &str) -> String {
    let (head, tail) = stage.split_once(' ').unwrap_or((stage, ""));
    let name = match head {
        "sending" => "准备请求",
        "pe" => "提示词增强",
        "queued" => "后端排队",
        "engine" => "引擎启动",
        "text_encoder" => "文本编码",
        "vae_encode" => "VAE 编码",
        "load_dit" => "加载 DiT",
        "load_pe" => "加载 PE 模型",
        "pe_generate" => "生成文本",
        "load_llm" => "加载语言模型",
        "prefix" => "前缀 KV",
        "sampling" => "采样",
        "vae_decode" => "VAE 解码",
        "mux" => "封装视频",
        "" => "排队中",
        other => other,
    };
    if tail.is_empty() { name.to_owned() } else { format!("{name} {tail}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_requests_drop_their_pictures() {
        let mut nodes = BTreeMap::new();
        nodes.insert("px1".to_owned(), Arc::new(RNode::Pictures(vec![crate::graph::Px::rgba(image::RgbaImage::new(2, 2))], false)));
        nodes.insert("n1".to_owned(), Arc::new(RNode::Node(json!({"type": "encode-krea", "inputs": {"prompt": "x"}}))));
        let k = remote::kept(&nodes, &[("n1".to_owned(), 0)]);
        assert_eq!(k["nodes"]["px1"], json!({"type": "image", "inputs": {"pictures": 1, "mask": false}}));
        assert_eq!(remote::prompt_of(&nodes), "x");
        assert_eq!(timestamp().len(), 15);
    }
}
