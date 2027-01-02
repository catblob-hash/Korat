//! Compressing models: a job of the instance's one queue like any other, run by `korat-engine pack make` on the GPU (engine/src/runtime/datapath/codec/pak).
//! Asked for by a front end (POST /studio/compress, below), or by a loader's startup options: `--compress` has a model compressed before it is loaded the
//! first time, `--compress-replace` lets the original go too. A model that is compressed already is known by its file's size and time (packed.rs), else by the hash
//! in the compressed file, and is left alone.

use crate::api::{err, ApiResult};
use crate::models::{self, ModelDirs};
use crate::packed;
use crate::queue::Work;
use crate::state::App;
use anyhow::{anyhow, bail, Result};
use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::watch;

/// (what is smaller gains nothing worth a file of its own)
const LEAST: u64 = 4 << 20;

/// One model to compress.
#[derive(Debug, Clone, PartialEq)]
pub struct Ask {
    /// as the front end names it
    pub name: String,
    pub files: Vec<PathBuf>,
    /// the originals go once the compressed files have given every byte of them back
    pub replace: bool,
    /// the job that waits for it, which is told how far it is
    pub ahead_of: Option<String>,
}

/// The files a model's weights are in: itself, the files of a list of shards, a language model folder's, the parts of a split GGUF file.
pub fn files_of(p: &Path) -> Vec<PathBuf> {
    let p = crate::one_file::file(p);
    if models::is_index(&p) {
        return models::index_shards(&p).unwrap_or_default().into_iter().filter(|f| packed::is_file(f)).collect();
    }
    if p.is_dir() || p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) {
        let own = crate::llm::files(&p);
        if !own.is_empty() || p.is_dir() {
            return own;
        }
    }
    if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) {
        return crate::gguf_lm::parts(&p).into_iter().filter(|f| packed::is_file(f)).collect();
    }
    if packed::is_file(&p) { vec![p] } else { Vec::new() }
}

/// Whether a file is of a kind that can be compressed, and is not yet.
fn can(f: &Path) -> bool {
    f.extension().and_then(|x| x.to_str()).is_some_and(|x| ["safetensors", "sft", "gguf"].iter().any(|e| x.eq_ignore_ascii_case(e))) && packed::of(f).is_none() && std::fs::metadata(f).is_ok_and(|m| m.is_file() && m.len() >= LEAST)
}

/// What a model list says of a model: {"compressed": all of its weights are, "stored": the bytes it takes then}, or {"compressible": true}.
pub fn say(p: &Path, v: &mut Value) {
    let files = files_of(p);
    if files.iter().any(|f| can(f)) {
        v["compressible"] = json!(true);
    } else if files.iter().any(|f| packed::of(f).is_some()) {
        v["compressed"] = json!(true);
        v["stored"] = json!(files.iter().map(packed::on_disk).sum::<u64>());
    }
}

/// The files of a model that a loader asked to have compressed did not get smaller, or found no room: not tried at every load. (By size and time: a new file is
/// another one. Who asks for it by hand has it tried again.)
fn given_up() -> &'static Mutex<HashSet<(PathBuf, u64, Option<std::time::SystemTime>)>> {
    static SET: OnceLock<Mutex<HashSet<(PathBuf, u64, Option<std::time::SystemTime>)>>> = OnceLock::new();
    SET.get_or_init(Default::default)
}
fn mark(f: &Path) -> Option<(PathBuf, u64, Option<std::time::SystemTime>)> {
    packed::stamp(f).map(|(n, t)| (f.to_owned(), n, t))
}

/// What is still to do of a model's files: those not compressed, and with `replace` those whose original still lies there.
fn todo(files: Vec<PathBuf>, replace: bool) -> Vec<PathBuf> {
    files.into_iter().filter(|f| can(f) || replace && packed::of(f).is_some() && f.symlink_metadata().is_ok_and(|m| m.is_file())).collect()
}

fn resolve(dirs: &ModelDirs, kind: &str, name: &str) -> Option<PathBuf> {
    let lm = || dirs.resolve_llm(name);
    if kind == "llm" { lm().or_else(|| dirs.resolve("text_encoders", name)) } else { dirs.resolve(kind, name).or_else(|| if kind == "text_encoders" { lm() } else { None }) }
}

/// What loaders ask for before they load (kind, name, whether the original goes): the jobs to queue ahead of `job`. One for each model, each file once.
pub fn ahead(dirs: &ModelDirs, asked: &[(&'static str, String, bool)], job: Option<&str>) -> Vec<Ask> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (kind, name, replace) in asked {
        let Some(p) = resolve(dirs, kind, name) else { continue };
        let gone = given_up().lock().unwrap().clone();
        let files: Vec<PathBuf> = todo(files_of(&p), *replace).into_iter().filter(|f| mark(f).is_some_and(|m| !gone.contains(&m)) && seen.insert(f.clone())).collect();
        if !files.is_empty() {
            out.push(Ask { name: name.clone(), files, replace: *replace, ahead_of: job.map(str::to_owned) });
        }
    }
    out
}

/// POST /studio/compress {"kind", "name", "replace"}: a model of the lists of /studio/models, queued. The answer: {"id"}; how it goes and its end come as any job's
/// (/studio/generations/{id}/events), `cancel` stops it and leaves nothing behind.
pub async fn compress(State(app): State<Arc<App>>, Json(b): Json<Value>) -> ApiResult<axum::response::Response> {
    let (kind, name) = (b["kind"].as_str().unwrap_or("").to_owned(), b["name"].as_str().unwrap_or("").to_owned());
    let replace = b["replace"].as_bool() == Some(true);
    let dirs = app.inst().dirs();
    let asked = name.clone();
    let files = tokio::task::spawn_blocking(move || resolve(&dirs, &kind, &asked).map(|p| (todo(files_of(&p), replace), files_of(&p).iter().any(|f| packed::of(f).is_some())))).await.map_err(|e| anyhow!("{e}"))?;
    let files = match files {
        None => return Err(err(StatusCode::NOT_FOUND, format!("{name} 不在模型文件夹里"))),
        Some((f, true)) if f.is_empty() => return Err(err(StatusCode::BAD_REQUEST, format!("{name} 已经压缩过了"))),
        Some((f, _)) if f.is_empty() => return Err(err(StatusCode::BAD_REQUEST, format!("{name} 不能压缩：只能压缩 safetensors 和 GGUF 文件"))),
        Some((f, _)) => f,
    };
    let (id, _) = app.new_job("pack");
    app.queue.push(vec![(id.clone(), Work::Pack(Ask { name, files, replace, ahead_of: None }))]);
    Ok((StatusCode::ACCEPTED, Json(json!({"id": id, "object": "compression", "status": "queued"}))).into_response())
}

/// A model's file that was fetched as its publisher has it (store.rs): compressed, and gone then, as those are that come compressed. The job (none: such a file is not compressed).
pub fn came(app: &Arc<App>, name: &str, file: PathBuf) -> Option<String> {
    let files = todo(vec![file], true);
    if files.is_empty() {
        return None;
    }
    let (id, _) = app.new_job("pack");
    app.queue.push(vec![(id.clone(), Work::Pack(Ask { name: name.to_owned(), files, replace: true, ahead_of: None }))]);
    Some(id)
}

/// Those that run, by their own ids and by the ids of the jobs that wait for them: told to stop by a change of the value.
fn running() -> &'static Mutex<HashMap<String, watch::Sender<bool>>> {
    static MAP: OnceLock<Mutex<HashMap<String, watch::Sender<bool>>>> = OnceLock::new();
    MAP.get_or_init(Default::default)
}

/// Stops the compression that is, or that is ahead of, this job. True: it was this job itself.
pub fn cancel(id: &str) -> bool {
    let g = running().lock().unwrap();
    g.get(id).is_some_and(|s| s.send(true).is_ok()) && id.starts_with("pack-")
}

/// Why the engine did not compress a file, for who uses the app.
fn why(e: &str, file: &str) -> String {
    let file = Path::new(file).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if e.contains("not enough room") || e.contains("No space left") {
        format!("硬盘空间不够，没有压缩 {file}")
    } else if e.contains("nothing to spare") {
        format!("{file} 压缩了也不会变小")
    } else if e.contains("cannot be deleted") {
        format!("{file} 已经压缩，但是原文件删不掉：{e}")
    } else {
        format!("{file} 压缩失败：{e}")
    }
}

/// One file, by a process of the engine's program: `progress` (bytes done, all) as it goes. Ok(its last word); Err("cancelled") when it was told to stop.
async fn one(app: &App, file: &Path, replace: bool, stop: &mut watch::Receiver<bool>, progress: &mut (dyn FnMut(u64, u64) + Send)) -> Result<Value> {
    let spec = app.inst().engine_spec();
    let mut cmd = crate::engine::command(&spec, &spec.path)?;
    cmd.arg("pack").arg("make").arg(file);
    if replace {
        cmd.arg("--drop");
    }
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true).spawn().map_err(|e| anyhow!("{}: {e}", spec.path.display()))?;
    let (Some(mut tell), Some(out), Some(log)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else { bail!("no pipes") };
    let logged = tokio::spawn(async move {
        let (mut r, mut b) = (BufReader::new(log), Vec::new());
        while let Some(l) = crate::engine::next_line(&mut r, &mut b).await {
            tracing::info!("[pack] {l}");
        }
    });
    let mut lines = BufReader::new(out).lines();
    let mut end: Option<Value> = None;
    let mut told = false;
    loop {
        tokio::select! {
            l = lines.next_line() => {
                let Ok(Some(l)) = l else { break };
                let v: Value = serde_json::from_str(&l).unwrap_or(Value::Null);
                match v["event"].as_str() {
                    Some("progress") => progress(v["done"].as_u64().unwrap_or(0), v["all"].as_u64().unwrap_or(0)),
                    Some("done" | "error" | "fatal") => end = Some(v),
                    _ => {}
                }
            }
            r = stop.changed(), if !told => {
                told = true;
                if r.is_ok() && *stop.borrow() {
                    let _ = tell.write_all(b"cancel\n").await;
                    let _ = tell.flush().await;
                }
            }
        }
    }
    let status = child.wait().await?;
    let _ = logged.await;
    let cancelled = *stop.borrow();
    match end {
        Some(v) if v["event"] == "done" => Ok(v),
        _ if cancelled => bail!("cancelled"),
        Some(v) => bail!("{}", v["message"].as_str().unwrap_or("?")),
        None => bail!("korat-engine ended ({status})"),
    }
}

/// A job of the queue: its files one after the other. What goes wrong is its error; a job that waits for it runs all the same, on the originals.
pub async fn run(app: &Arc<App>, id: &str, ask: Ask) {
    let over = |j: &str| app.jobs.lock().unwrap().get(j).is_none_or(|j| j.finished.is_some());
    if ask.ahead_of.as_deref().is_some_and(over) {
        app.job_event(id, json!({"event": "cancelled", "id": id, "message": "cancelled"}));
        return;
    }
    // (asked for twice, or done meanwhile)
    let ask = Ask { files: todo(ask.files, ask.replace), ..ask };
    let (tx, mut stop) = watch::channel(false);
    let names: Vec<String> = std::iter::once(id.to_owned()).chain(ask.ahead_of.clone()).collect();
    names.iter().for_each(|n| drop(running().lock().unwrap().insert(n.clone(), tx.clone())));
    app.job_event(id, json!({"event": "started", "id": id}));
    let sizes: Vec<u64> = ask.files.iter().map(packed::len).collect();
    let all: u64 = sizes.iter().sum();
    let mut before = 0;
    let (mut packs, mut wrong) = (Vec::new(), None);
    // (one at a time over all files, and over the instance's other programs: the queue holds nothing beside it)
    for (f, size) in ask.files.iter().zip(&sizes) {
        let file = f.display().to_string();
        let mut tell = |done: u64, _: u64| {
            let ev = json!({"event": "stage", "stage": "compress", "name": ask.name, "done": before + done.min(*size), "all": all});
            for j in &names {
                let mut e = ev.clone();
                e["id"] = json!(j);
                app.job_event(j, e);
            }
        };
        tell(0, 0);
        let mut r = one(app, f, ask.replace, &mut stop, &mut tell).await;
        if r.as_ref().is_err_and(|e| e.to_string().contains("out of memory")) {
            // (what is loaded takes the card: it loads again when it is needed)
            app.engine.stop_llm().await;
            if app.engine.running().await {
                let _ = app.engine.run(json!({"cmd": "unload", "id": format!("unload-{id}"), "what": "all"}), |_| {}).await;
            }
            r = one(app, f, ask.replace, &mut stop, &mut tell).await;
        }
        match r {
            Ok(v) => {
                tracing::info!("compressed {file}: {} -> {} bytes in {} ms{}", v["bytes"], v["packed"], v["ms"], if v["already"] == true { " (it was already)" } else { "" });
                packs.push(json!({"file": file, "bytes": v["bytes"], "packed": v["packed"], "hash": v["hash"], "already": v["already"]}));
            }
            Err(e) if e.to_string() == "cancelled" => {
                wrong = Some("cancelled".to_owned());
                break;
            }
            Err(e) => {
                tracing::warn!("{file} was not compressed: {e:#}");
                given_up().lock().unwrap().extend(mark(f));
                wrong = Some(why(&format!("{e:#}"), &file));
                break;
            }
        }
        before += size;
    }
    names.iter().for_each(|n| drop(running().lock().unwrap().remove(n)));
    match wrong {
        None => app.job_event(id, json!({"event": "done", "id": id, "object": "compression", "name": ask.name, "files": packs})),
        Some(w) if w == "cancelled" => app.job_event(id, json!({"event": "cancelled", "id": id, "message": "cancelled"})),
        Some(w) => {
            if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
                j.error = Some(w.clone());
            }
            app.job_event(id, json!({"event": "error", "id": id, "message": w}));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::tests::{fake, folder};

    fn model(d: &Path, name: &str, mb: usize) -> PathBuf {
        let p = d.join("models/diffusion_models").join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        let n = mb << 20;
        let h = serde_json::to_vec(&json!({"model.diffusion_model.img_in.weight": {"dtype": "BF16", "shape": [4096, 64], "data_offsets": [0, 524288]}, "x": {"dtype": "U8", "shape": [n - 524288], "data_offsets": [524288, n]}})).unwrap();
        std::fs::write(&p, [&(h.len() as u64).to_le_bytes()[..], &h, &vec![3u8; n]].concat()).unwrap();
        p
    }

    /// Which files are compressed ahead of a job: each once, none that is, and none that did not get smaller.
    #[test]
    fn what_is_to_do() {
        let d = folder("todo");
        let (a, b) = (model(&d, "a.safetensors", 5), model(&d, "b.safetensors", 5));
        model(&d, "small.safetensors", 1);
        let dirs = ModelDirs { roots: vec![d.join("models")], yaml: vec![] };
        let ask = |l: &[(&str, bool)]| ahead(&dirs, &l.iter().map(|(n, r)| ("diffusion_models", (*n).to_owned(), *r)).collect::<Vec<_>>(), Some("graph-1")).into_iter().map(|a| (a.name, a.files.len(), a.replace)).collect::<Vec<_>>();
        assert_eq!(ask(&[("a.safetensors", false), ("a.safetensors", false), ("b.safetensors", true), ("small.safetensors", false), ("none.safetensors", false)]), [("a.safetensors".to_owned(), 1, false), ("b.safetensors".to_owned(), 1, true)]);
        // compressed: nothing to do, but where the original is to go
        fake(&a, (4096, 4 << 20));
        assert_eq!((ask(&[("a.safetensors", false)]), ask(&[("a.safetensors", true)])), (vec![], vec![("a.safetensors".to_owned(), 1, true)]));
        let mut v = json!({});
        say(&a, &mut v);
        assert_eq!((v["compressed"].clone(), v["compressible"].clone(), v["stored"].as_u64()), (json!(true), Value::Null, Some(std::fs::metadata(crate::packed::beside(&a)).unwrap().len())));
        std::fs::remove_file(&a).unwrap();
        assert_eq!(ask(&[("a.safetensors", true)]), []);
        assert_eq!(dirs.resolve("diffusion_models", "a.safetensors"), Some(a.clone()));
        assert_eq!(models::header(&a).unwrap().len(), 2, "its header, out of the compressed file");
        given_up().lock().unwrap().extend(mark(&b));
        assert_eq!(ask(&[("b.safetensors", false)]), []);
        let mut v = json!({});
        say(&b, &mut v);
        assert_eq!(v, json!({"compressible": true}), "by hand it is tried again");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The job, with a stand-in for the engine's program: progress to it and to the job behind it, its end, its error, a stop.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_job_of_the_queue() {
        use std::os::unix::fs::PermissionsExt;
        let d = folder("job");
        let p = model(&d, "m.safetensors", 5);
        let engine = d.join("korat-engine");
        let script = |s: &str| {
            std::fs::write(&engine, format!("#!/bin/sh\n{s}\n")).unwrap();
            std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
        };
        let app = crate::queue::tests::app();
        app.inst.write().unwrap().engine = engine.clone();
        let end = |id: String| {
            let app = app.clone();
            async move {
                for _ in 0..500 {
                    if let Some(e) = app.jobs.lock().unwrap().get(&id).filter(|j| j.finished.is_some()).and_then(|j| j.events.last().cloned()) {
                        return e;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
                panic!("{id} did not end")
            }
        };
        let queue = |behind: Option<&str>| {
            let (id, _) = app.new_job("pack");
            app.queue.push(vec![(id.clone(), Work::Pack(Ask { name: "m.safetensors".into(), files: vec![p.clone()], replace: false, ahead_of: behind.map(str::to_owned) }))]);
            id
        };
        script(r#"[ "$1 $2" = "pack make" ] || exit 3
echo '{"event":"progress","done":1000000,"all":5242880}'
echo '{"event":"done","bytes":5242880,"packed":77,"hash":"ab","already":false,"ms":5}'"#);
        let (behind, _) = app.new_job("graph");
        let e = end(queue(Some(&behind))).await;
        assert_eq!((e["event"].as_str(), e["files"][0]["packed"].as_u64()), (Some("done"), Some(77)), "{e}");
        let told: Vec<Value> = app.jobs.lock().unwrap()[&behind].events.iter().filter(|e| e["stage"] == "compress").cloned().collect();
        assert_eq!((told.last().unwrap()["done"].as_u64(), told.last().unwrap()["id"].as_str()), (Some(1000000), Some(behind.as_str())));
        assert!(app.jobs.lock().unwrap()[&behind].finished.is_none());
        // told to stop, by the job behind it too: the program is told, and what it says last does not matter
        script(r#"read -r l; [ "$l" = cancel ] && echo '{"event":"error","message":"cancelled"}'; exit 1"#);
        for by in [None, Some(behind.as_str())] {
            let id = queue(by);
            for _ in 0..200 {
                if running().lock().unwrap().contains_key(&id) {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            assert_eq!(cancel(by.unwrap_or(&id)), by.is_none());
            assert_eq!(end(id).await["event"], "cancelled");
        }
        script(r#"echo '{"event":"error","message":"m.safetensors would not get smaller: its weights have nothing to spare"}'; exit 1"#);
        let e = end(queue(None)).await;
        assert_eq!((e["event"].as_str(), e["message"].as_str()), (Some("error"), Some("m.safetensors 压缩了也不会变小")));
        // (the job it was ahead of is over: nothing is done for it)
        app.job_event(&behind, json!({"event": "cancelled"}));
        assert_eq!(end(queue(Some(&behind))).await["event"], "cancelled");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
