//! An engine of one's own on a line: how a model executor is tried without a plugin's sandbox and without a backend. It is asked and answers as the backend would have it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

use crate::model::Carrier;
use crate::{Error, Json, Result, json};

/// What the runs took since [`Line::turn`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Runs {
    pub plans: u64,
    pub ops: u64,
    pub launches: u64,
    pub engine_ms: f64,
}

struct Talk {
    child: Child,
    to: Option<ChildStdin>,
    from: BufReader<ChildStdout>,
    n: u64,
    dir: PathBuf,
    /// what a model's maker kept on its side, as the backend keeps it
    kept: HashMap<String, (Json, Vec<u8>)>,
    sent: HashMap<u64, (Json, Instant, usize)>,
    said: HashMap<u64, Json>,
    runs: Runs,
    session: u64,
    since: Instant,
}
pub struct Line(RefCell<Talk>);

impl Line {
    /// Starts `engine` (`korat-engine`). `PLAN_TIMES=1` prints when each plan was sent and answered.
    pub fn new(engine: &str) -> Result<Line> {
        let mut child = Command::new(engine).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let (Some(to), Some(from)) = (child.stdin.take(), child.stdout.take()) else { return Err(Error::new("no pipes")) };
        let dir = std::env::temp_dir().join(format!("korat-line-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(Line(RefCell::new(Talk {
            child, to: Some(to), from: BufReader::new(from), n: 0, dir, kept: HashMap::new(), sent: HashMap::new(), said: HashMap::new(), runs: Runs::default(), session: 0, since: Instant::now(),
        })))
    }
    /// A run of a node begins: it has a session of its own, and the counts begin anew.
    pub fn turn(&self) {
        let t = &mut *self.0.borrow_mut();
        // (its session goes when what was sent has run: nobody may have waited for the last of it)
        let open: Vec<u64> = t.sent.keys().copied().collect();
        for n in open { let _ = t.heard(n); }
        let _ = t.say(&json!({"cmd": "plan_end", "id": "end", "session": format!("s{}", t.session)}));
        (t.session, t.runs, t.since) = (t.session + 1, Runs::default(), Instant::now());
    }
    pub fn runs(&self) -> Runs {
        self.0.borrow().runs
    }
}
impl Drop for Line {
    fn drop(&mut self) {
        let t = self.0.get_mut();
        // (it ends when nobody can say anything more)
        t.to = None;
        let _ = t.child.wait();
        let _ = std::fs::remove_dir_all(&t.dir);
    }
}
impl Talk {
    fn say(&mut self, j: &Json) -> Result<()> {
        writeln!(self.to.as_mut().ok_or_else(|| Error::new("the engine ended"))?, "{j}")?;
        Ok(())
    }
    /// Reads what the engine says until it has answered this.
    fn heard(&mut self, n: u64) -> Result<()> {
        while !self.said.contains_key(&n) {
            let mut line = String::new();
            if self.from.read_line(&mut line)? == 0 {
                return Err(Error::new("the engine ended"));
            }
            let Ok(a) = serde_json::from_str::<Json>(&line) else { continue };
            let id = a["id"].as_str().and_then(|i| i.strip_prefix('r')).and_then(|i| i.parse().ok());
            if let Some(id) = id.filter(|_| ["done", "error"].contains(&a["event"].as_str().unwrap_or(""))) {
                self.said.insert(id, a);
            }
        }
        Ok(())
    }
    fn file(&self, n: u64, what: &str) -> PathBuf {
        self.dir.join(format!("{what}{n}"))
    }
}
/// `FILE|SECOND` as the engine takes it, which the sandbox makes of it (plugins/host `source`).
fn apart(of: &mut Json) {
    if let Some((a, b)) = of["path"].as_str().and_then(|p| p.split_once('|')).map(|(a, b)| (json!(a), json!(b))) {
        (of["path"], of["beside"]) = (a, b);
    }
}
impl Carrier for &Line {
    fn send(&self, what: &Json, with: &[u8]) -> Result<u64> {
        let t = &mut *self.0.borrow_mut();
        t.n += 1;
        let (mut j, n) = (what.clone(), t.n);
        apart(&mut j);
        j.get_mut("files").and_then(Json::as_object_mut).into_iter().flatten().for_each(|(_, f)| apart(f));
        (j["id"], j["output"]) = (json!(format!("r{n}")), json!(t.file(n, "out")));
        let key = j["key"].as_str().unwrap_or("").to_owned();
        let about = j.as_object_mut().and_then(|o| o.remove("about"));
        if !with.is_empty() || j["cmd"] == "plan_run" || about.is_some() {
            std::fs::write(t.file(n, "blob"), with)?;
            j["blob"] = json!(t.file(n, "blob"));
        }
        if j["cmd"] == "plan_run" {
            j["session"] = json!(format!("s{}", t.session));
        }
        if let Some(a) = about {
            t.kept.insert(key, (a, with[j["host"].as_u64().unwrap_or(0) as usize..].to_vec()));
        }
        t.say(&j)?;
        t.sent.insert(n, (j, Instant::now(), with.len()));
        Ok(n)
    }
    fn wait(&self, n: u64) -> Result<(Json, Vec<u8>)> {
        let t = &mut *self.0.borrow_mut();
        t.heard(n)?;
        let (Some(mut a), Some((j, sent, bytes))) = (t.said.remove(&n), t.sent.remove(&n)) else { return Err(Error::new("nobody asked that")) };
        let numbers = std::fs::read(t.file(n, "out")).unwrap_or_default();
        for f in ["out", "blob"] {
            let _ = std::fs::remove_file(t.file(n, f));
        }
        if a["event"] == "error" {
            return Err(Error::new(a["message"].as_str().unwrap_or("?")));
        }
        if j["cmd"] == "plan_run" {
            let ms = a["timings"]["total_ms"].as_f64().unwrap_or(0.0);
            let n = |k: &str| a[k].as_u64().unwrap_or(0);
            t.runs = Runs { plans: t.runs.plans + 1, ops: t.runs.ops + n("ops"), launches: t.runs.launches + n("launches"), engine_ms: t.runs.engine_ms + ms };
            if std::env::var_os("PLAN_TIMES").is_some() {
                let at = |i: Instant| i.duration_since(t.since).as_secs_f64() * 1e3;
                let t = |k: &str| a["timings"][k].as_f64().unwrap_or(0.0);
                eprintln!("  plan of {} ops: sent at {:.2} ms, had at {:.2}, engine {ms:.2} (read {:.2}, launched {:.2}), {bytes} bytes", a["ops"], at(sent), at(Instant::now()), t("read_ms"), t("sent_ms"));
            }
        }
        if a["loaded"] == true {
            let (about, host) = t.kept[j["key"].as_str().unwrap_or("")].clone();
            a["about"] = about;
            return Ok((a, host));
        }
        Ok((a, numbers))
    }
}
