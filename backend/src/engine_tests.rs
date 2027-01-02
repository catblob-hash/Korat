//! The engine's process as it should not behave: lines that are no text, a death in the middle of a job, a pipe it does not read, silence. Stand-ins in sh.

use crate::engine::{Engine, EngineSpec};
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Rig {
    dir: PathBuf,
    engine: Arc<Engine>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// `each`: what the stand-in does with a line $l whose id is $i (after `configure`, which it answers); `$n`: how many processes there have been.
fn rig(each: &str) -> Rig {
    static N: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!("korat-engine-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("engine.sh");
    let script = format!(
        r#"#!/bin/sh
cd '{}' || exit 1
echo $$ >> starts
n=$(wc -l < starts)
done_() {{ printf '{{"id":"%s","event":"done"}}\n' "$1"; }}
while IFS= read -r l; do
  i=$(printf '%s' "$l" | sed -n 's/^.*"id":"\([^"]*\)".*$/\1/p')
  case "$l" in *'"cmd":"quit"'*) exit 0 ;; *'"cmd":"configure"'*) done_ "$i"; continue ;; esac
  {each}
done
"#,
        dir.display()
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    Rig { engine: Engine::new(EngineSpec { path, libs: vec![], gpu_module: None, device: -1, configure: json!({}) }), dir }
}

impl Rig {
    async fn job(&self, id: &str) -> Result<Value, String> {
        let r = tokio::time::timeout(Duration::from_secs(20), self.engine.run(json!({"cmd": "x", "id": id}), |_| {})).await;
        r.map_err(|_| "it hangs".to_owned())?.map_err(|e| format!("{e:#}"))
    }
    fn starts(&self) -> usize {
        std::fs::read_to_string(self.dir.join("starts")).unwrap_or_default().lines().count()
    }
}

/// Half a character in a file's name, in what the engine says or logs, ends neither the job nor the reading: before, the first was taken for the engine's
/// death and nothing was heard of it again, the second filled its stderr until it stood still.
#[tokio::test]
async fn what_is_no_text_is_read_over() {
    let r = rig(r#"printf '{"event":"note","message":"\344\275"}\n'; printf 'cannot open \344\275\n' >&2; head -c 200000 /dev/zero | tr '\0' 'x' >&2; echo >&2; done_ "$i""#);
    for k in 0..3 {
        assert_eq!(r.job(&format!("a{k}")).await.map(|v| v["event"].clone()), Ok(json!("done")));
    }
    assert_eq!(r.starts(), 1);
    r.engine.stop().await;
}

/// Every second job kills the engine: that one says so, the next gets a new one and is not told of the old one's end.
#[tokio::test]
async fn a_death_is_one_jobs_alone() {
    let r = rig(r#"case "$i" in die*) exit 3 ;; esac; done_ "$i""#);
    for k in 0..15 {
        assert!(r.job(&format!("die{k}")).await.unwrap_err().contains("exited"));
        assert!(r.job(&format!("live{k}")).await.is_ok(), "{k}");
        assert_eq!(r.engine.epoch(), k + 1);
    }
    r.engine.stop().await;
}

/// A long command given up in the middle (its job was let go of) leaves no half a line that takes the next job's with it.
#[tokio::test]
async fn a_line_is_written_whole_or_not_at_all() {
    let r = rig(r#"case "$l" in *'"cmd":"long"'*) sleep 0.3 ;; esac; printf '%s\n' "$l" | cut -c1-20 >> log; done_ "$i""#);
    assert!(r.job("one").await.is_ok());
    let much = "A".repeat(2_000_000);
    for k in 0..2 {
        let long = r.engine.run(json!({"cmd": "long", "id": format!("long{k}"), "much": much}), |_| {});
        assert!(tokio::time::timeout(Duration::from_millis(100), long).await.is_err(), "it is still being written");
    }
    assert!(r.job("two").await.is_ok());
    let log = std::fs::read_to_string(r.dir.join("log")).unwrap();
    assert!(log.lines().count() == 4 && log.lines().all(|l| l.starts_with("{\"cmd\":\"") || l.starts_with("{\"")), "{log}");
    r.engine.stop().await;
}

/// One that reads nothing more and says nothing more (a GPU that hangs): others are answered, a job that is told to stop ends it after a while, and the next
/// job has a new one.
#[tokio::test]
async fn silence_after_a_cancel_ends_it() {
    let r = rig(r#"case "$i" in hang*) exec sleep 60 ;; esac; done_ "$i""#);
    r.engine.set_patience(Duration::from_millis(400));
    let (e, t) = (r.engine.clone(), Instant::now());
    let job = tokio::spawn(async move { e.run(json!({"cmd": "x", "id": "hang", "much": "B".repeat(1_000_000)}), |_| {}).await });
    while !r.engine.has("hang") {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(r.engine.running().await && !job.is_finished(), "nobody has given it up: it may be loading");
    r.engine.cancel("hang").await.unwrap();
    let end = tokio::time::timeout(Duration::from_secs(10), job).await.unwrap().unwrap();
    assert_eq!(end.unwrap_err().to_string(), "cancelled");
    assert!(t.elapsed() < Duration::from_secs(9));
    assert!(r.job("next").await.is_ok() && r.starts() == 2);
    r.engine.stop().await;
}

/// Telling an engine to stop what it does not have does not start one (which would take the GPU from korat-llm).
#[tokio::test]
async fn a_cancel_starts_nothing() {
    let r = rig(r#"done_ "$i""#);
    r.engine.cancel("over").await.unwrap();
    assert_eq!(r.starts(), 0);
    assert!(r.job("a").await.is_ok());
    r.engine.cancel("a").await.unwrap();
    r.engine.stop().await;
    r.engine.cancel("a").await.unwrap();
    assert_eq!(r.starts(), 1);
}

/// What it says when it finds no GPU reaches who asked for something, not the log alone.
#[tokio::test]
async fn why_it_cannot_run_is_told() {
    let r = rig(r#"echo '{"event":"fatal","message":"no GPU of a target this build has code for"}'; exit 1"#);
    assert_eq!(r.job("a").await.unwrap_err(), "the engine cannot run: no GPU of a target this build has code for");
}

/// korat-llm gets the GPU once the engine's jobs are done, not in the middle of one.
#[tokio::test]
async fn korat_llm_waits_for_the_engines_jobs() {
    let r = rig(r#"sleep 0.5; done_ "$i""#);
    let model = crate::chat_tests::folder(&r.dir.join("Qwen3-Next"), "qwen3_next", &["<|endoftext|>", "<|im_end|>", "<|im_start|>"], None);
    crate::chat_tests::engine(&r.dir);
    std::fs::rename(r.dir.join("engine.sh"), r.dir.join("korat-engine")).unwrap();
    let mut spec = EngineSpec { path: r.dir.join("korat-engine"), libs: vec![], gpu_module: None, device: -1, configure: json!({}) };
    spec.configure = json!({});
    r.engine.set_spec(spec).await.unwrap();
    let (e, m) = (r.engine.clone(), model.clone());
    let job = tokio::spawn(async move { e.run(json!({"cmd": "x", "id": "long"}), |_| {}).await });
    while !r.engine.has("long") {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let lease = r.engine.llm(&m, &[], 100, || {}).await.unwrap();
    assert!(job.await.unwrap().is_ok(), "the job under way came to its end");
    drop(lease);
    assert!(r.job("after").await.is_ok());
    r.engine.stop_llm().await;
    r.engine.stop().await;
}
