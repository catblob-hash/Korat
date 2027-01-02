//! What this app starts on an SSH machine goes when this app does, however that happens: closed, crashed, killed, its
//! computer asleep or off the network. Nothing here has to run for that. The far end sees to it: beside an instance this app
//! starts, a small shell script runs there (`HOLD`) which hears a beat from here every few seconds, and once there are
//! none stops the instance by itself.
//!
//! It is the front end's doing and not a property of the backend, which knows nothing of it: an instance started on that
//! machine by hand, by a service or by anything else has no such script beside it, and is left alone by this app too
//! (`join`). What tells them apart is `$KORAT_HOME/run/<name>.pid`, the process a front end's start made (`START`).
//!
//! A connection's end (the app went) and beats that stop coming (its network did) are waited out for a while, for the
//! app to come back to: whichever front end beat last is who the instance is held by, and a script whose own beat is
//! not the last leaves it to that one.
//!
//! The tunnels have a script of their own at their far end (`WAIT`): it reads the same beats, so neither the ssh here nor
//! its login there outlives the app.
//!
//! A phone is another matter (`AWAY`): it puts an app to sleep the moment something else is looked at, and a video takes ten minutes. There,
//! an app not heard of is not one that is gone: the instance goes on for as long as it has work, and is stopped once it has had none, and
//! nothing was heard, for ten minutes. Its connections are channels of the app's own login (`far`), with no ssh here and no script for a tunnel.

use std::io::Write;
#[cfg(not(feature = "phone"))]
use std::io::{BufRead, BufReader, Read};
#[cfg(not(feature = "phone"))]
use std::process::Stdio;
use std::process::{Child, ChildStdin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::conn::{ConnSettings, Line, Mode, nap, sh_quote};
use crate::machine;

/// How often the far end hears from here.
const BEAT: Duration = Duration::from_secs(10);
/// How long it waits, in seconds, with the connection there and nothing heard on it (this computer sleeps, or its
/// network went), and after the connection's end (the app went).
const LATE: u32 = 180;
const SOON: u32 = 20;
/// A phone's: how long after the last beat, or the last work seen, it stops (seconds), and how often it looks.
const QUIET: u32 = 600;
const LOOK: u32 = 20;

/// What the scripts share: the names of their files, and whether the backend a front end started still runs.
const COMMON: &str = r#"H="${KORAT_HOME:-$HOME/.korat}"
F="$H/run/${NAME:?}"
mkdir -p "$H/run" || exit 5
command -v flock >/dev/null 2>&1 || flock() { :; }
ours() {
  p=$(cat "$F.pid" 2>/dev/null) || return 1
  case "$p" in unit) return 0 ;; ''|*[!0-9]*) return 1 ;; esac
  case "$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)" in *korat-serve*"/$NAME.toml"*) return 0 ;; esac
  return 1
}
"#;

/// Beside an instance: says `held` once it is (JOIN=1, one that runs already: `free` when no front end started it),
/// then reads the beats. After the last one it waits for a front end to come back, and stops what was started, if
/// nobody did: as `stop` does it, and by force if that left anything. (`HOLD`, then `BEATS` or a phone's `AWAY`, then `STOP`.)
/// (AGAIN=1, a phone's: whose one is that is starting shows once it has; it may be this app's, cut off from it.)
/// (`kill -s`: dash takes a whole group by no other name. Lock 9: one script at a time decides who holds the instance. Lock 7: a start under way.)
const HOLD: &str = r#"trap '' HUP PIPE
command -v timeout >/dev/null 2>&1 || timeout() { shift; "$@"; }
take() { echo "$ID" > "$F.hold.$$" && mv -f "$F.hold.$$" "$F.hold"; }
if [ "$JOIN$AGAIN" = 11 ]; then exec 7>>"$F.start"; flock -w 120 7; exec 7>&-; fi
exec 9>>"$F.lock"
flock 9
if [ "$JOIN" = 1 ] && ! ours; then echo free; exit 0; fi
take || exit 5
flock -u 9
echo held
"#;

const BEATS: &str = r#"while timeout "$LATE" sh -c 'read -r beat' 9>&-; do take; done
exec </dev/null >/dev/null 2>&1
sleep "$SOON" 9>&-
"#;

/// A phone's: the beats are listened for all the while (it wakes, and its connection may still be there), and work counts as one. What
/// work there is, the instance says on its own port (`/v1/status`), to whichever program there is that can ask; `ctl` knows the port, and
/// by itself only what waits for its turn. Who finds that another holds it by now leaves it to that one.
const AWAY: &str = r#"now() { read -r up rest < /proc/uptime; echo "${up%%.*}"; }
ask() {
  unset http_proxy HTTP_PROXY all_proxy ALL_PROXY
  if command -v curl >/dev/null 2>&1; then curl -s -m 10 "http://$1/v1/status"
  elif command -v wget >/dev/null 2>&1; then wget -q -T 10 -O - "http://$1/v1/status"
  elif command -v python3 >/dev/null 2>&1; then python3 -c 'import sys, urllib.request as u; print(u.urlopen(sys.argv[1], timeout=10).read().decode())' "http://$1/v1/status"
  elif command -v bash >/dev/null 2>&1; then timeout 10 bash -c 'exec 3<>"/dev/tcp/${1%:*}/${1##*:}" && printf "GET /v1/status HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n" >&3 && cat <&3' ask "$1"
  fi
}
busy() {
  told=$("$B" ctl "$NAME" status) || return 1
  at=$(printf '%s\n' "$told" | sed -n 's/.*"studio": *"\([^"]*\)".*/\1/p' | head -n 1)
  told="$told $(ask "$at")"
  case "$told" in *'"queued":'[1-9]* | *'"queued": '[1-9]* | *'"running":'[1-9]* | *'"running": '[1-9]*) return 0 ;; esac
  return 1
}
last=$(now)
while [ $(($(now) - last)) -lt "$QUIET" ]; do
  timeout "$LOOK" sh -c 'read -r beat || exit 3' 9>&-
  case $? in
    0) take; last=$(now); continue ;;
    3) exec </dev/null >/dev/null 2>&1; sleep "$LOOK" 9>&- ;;
  esac
  [ "$(cat "$F.hold")" = "$ID" ] || exit 0
  if ours && busy </dev/null 2>/dev/null 9>&-; then last=$(now); fi
done
exec </dev/null >/dev/null 2>&1
"#;

const STOP: &str = r#"exec 7>>"$F.start"
flock -w 120 7
exec 7>&-
flock 9
[ "$(cat "$F.hold")" = "$ID" ] || exit 0
if ours; then
  "$B" stop "$NAME" 9>&-
  if [ "$p" != unit ]; then
    n=0
    while ours && [ "$n" -lt 20 ]; do sleep 1; n=$((n + 1)); done
    if ours; then kill -s KILL -- "-$p" || kill -s KILL "$p"; fi
  fi
fi
rm -f "$F.hold" "$F.pid"
"#;

/// Starts the instance (the words after NAME: its options) and notes which process that made. AGAIN=1 (a phone's): one that a start before this
/// made, whose answer was lost with the connection, stays the front end's.
const START: &str = r#"exec 7>>"$F.start"
flock 7
out="$F.out.$$"
trap '' HUP PIPE
trap 'rm -f "$out"' EXIT
[ "$AGAIN" = 1 ] && ours || rm -f "$F.pid"
"$B" start "$NAME" "$@" > "$out" 7>&-
code=$?
if [ "$code" = 0 ] && ! grep -q '"already": *true' "$out"; then
  p=$(sed -n 's/.*"pid": *\([0-9][0-9]*\).*/\1/p' "$out" | head -n 1)
  if grep -q '"how": *"systemd"' "$out"; then p=unit; fi
  echo "$p" > "$F.pid"
fi
cat "$out"
exit "$code"
"#;

/// At the far end of a tunnel: there while the beats come.
const WAIT: &str = r#"command -v timeout >/dev/null 2>&1 || timeout() { shift; "$@"; }
while timeout "$LATE" sh -c 'read -r beat'; do :; done"#;

/// The beats of a connection, for as long as it takes them.
fn beat(mut to: ChildStdin) {
    std::thread::spawn(move || {
        while to.write_all(b"\n").and_then(|()| to.flush()).is_ok() {
            std::thread::sleep(BEAT);
        }
    });
}

/// Whether what is started there is held: only another machine's needs it.
pub fn holds(s: &ConnSettings) -> bool {
    s.mode == Mode::Ssh
}

/// The words of ssh's last one: what a tunnel runs at its far end.
pub fn wait_command() -> String {
    format!("sh -c {}", sh_quote(&format!("LATE={LATE}\n{WAIT}")))
}

/// Gives a tunnel its beats.
pub fn keep_open(tunnel: &mut Child) {
    if let Some(stdin) = tunnel.stdin.take() {
        beat(stdin);
    }
}

fn hold_script(s: &ConnSettings, id: &str, join: bool) -> String {
    script_of(s, id, join, cfg!(feature = "phone"))
}

fn script_of(s: &ConnSettings, id: &str, join: bool, phone: bool) -> String {
    let (times, beats) = if phone { (format!("QUIET={QUIET} LOOK={LOOK}"), AWAY) } else { (format!("LATE={LATE} SOON={SOON}"), BEATS) };
    format!("{}NAME={} ID={} JOIN={} AGAIN={} {times}\n{COMMON}{HOLD}{beats}{STOP}", machine::backend_vars(s), sh_quote(&s.name), sh_quote(id), u8::from(join), u8::from(phone))
}

/// The script that starts an instance there with these options.
pub fn start_script(s: &ConnSettings, options: &[String]) -> String {
    start_script_of(s, options, cfg!(feature = "phone"))
}

fn start_script_of(s: &ConnSettings, options: &[String], phone: bool) -> String {
    let words: Vec<String> = options.iter().map(|w| sh_quote(w)).collect();
    format!("{}NAME={} AGAIN={}\nset -- {}\n{COMMON}{START}", machine::backend_vars(s), sh_quote(&s.name), u8::from(phone), words.join(" "))
}

/// An instance held: let go of when this is dropped, which is as good as this app gone.
pub struct Hold {
    gone: Arc<AtomicBool>,
    line: Arc<Mutex<Option<Line>>>,
    /// There was nothing to hold any more when it was connected to anew.
    over: Arc<AtomicBool>,
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::SeqCst);
        end(&self.line);
    }
}

/// Whose an instance is, as far as it is known.
#[derive(Default)]
pub enum Grip {
    /// Not looked at yet, or on this computer, where nothing is held.
    #[default]
    Unknown,
    /// It ran already, and no front end started it.
    Free,
    /// A front end started it: held for as long as this is there.
    Held(#[allow(dead_code)] Hold),
}

impl Grip {
    /// Whether it is this app's to stop by itself: leaving, going to another, nothing asked of it for a while.
    pub fn ours(&self, s: &ConnSettings) -> bool {
        match self {
            Grip::Held(_) => true,
            Grip::Free => false,
            Grip::Unknown => !holds(s),
        }
    }
}

fn lock(grip: &Mutex<Grip>) -> std::sync::MutexGuard<'_, Grip> {
    grip.lock().unwrap_or_else(|p| p.into_inner())
}

/// Looks whose an instance that runs already is, and holds it if a front end started it.
pub fn running(s: &ConnSettings, grip: &Mutex<Grip>) -> Result<(), String> {
    // (a phone: the connection was lost while it started, and it did not run yet when that was made again)
    let held = matches!(&*lock(grip), Grip::Held(h) if !cfg!(feature = "phone") || !h.over.load(Ordering::SeqCst));
    if holds(s) && !held {
        let now = Hold::join(s)?.map_or(Grip::Free, Grip::Held);
        *lock(grip) = now;
    }
    Ok(())
}

/// Starts an instance, held from before it runs.
pub fn start(s: &ConnSettings, grip: &Mutex<Grip>) -> Result<(), String> {
    if holds(s) {
        let now = Grip::Held(Hold::begin(s)?);
        *lock(grip) = now;
    }
    machine::start(s).map(|_| ())
}

/// Lets go of it. Answers what [`Grip::ours`] said.
pub fn let_go(s: &ConnSettings, grip: &Mutex<Grip>) -> bool {
    let was = std::mem::take(&mut *lock(grip));
    was.ours(s)
}

fn end(line: &Mutex<Option<Line>>) {
    if let Some(mut l) = line.lock().unwrap_or_else(|p| p.into_inner()).take() {
        l.end();
    }
}

impl Hold {
    /// Before an instance is started.
    fn begin(s: &ConnSettings) -> Result<Hold, String> {
        Self::with(s, false)?.ok_or_else(|| "the instance could not be held".to_owned())
    }

    /// For one that runs already. None: no front end started it, so it is not this one's to stop.
    fn join(s: &ConnSettings) -> Result<Option<Hold>, String> {
        Self::with(s, true)
    }

    fn with(s: &ConnSettings, join: bool) -> Result<Option<Hold>, String> {
        let Some(first) = connect(s, join)? else { return Ok(None) };
        let hold = Hold { gone: Arc::default(), line: Arc::new(Mutex::new(Some(first))), over: Arc::default() };
        let (gone, line, over, s) = (hold.gone.clone(), hold.line.clone(), hold.over.clone(), s.clone());
        std::thread::spawn(move || {
            keep(&s, &gone, &line);
            over.store(true, Ordering::SeqCst);
        });
        Ok(Some(hold))
    }
}

/// Connects again whenever the connection is lost, until the hold is let go of or there is nothing to hold.
fn keep(s: &ConnSettings, gone: &AtomicBool, line: &Mutex<Option<Line>>) {
    while !gone.load(Ordering::SeqCst) {
        nap(Duration::from_secs(2));
        let up = line.lock().unwrap_or_else(|p| p.into_inner()).as_mut().is_some_and(Line::up);
        if up || gone.load(Ordering::SeqCst) {
            continue;
        }
        match connect(s, true) {
            Ok(Some(l)) => {
                *line.lock().unwrap_or_else(|p| p.into_inner()) = Some(l);
                // (let go of meanwhile)
                if gone.load(Ordering::SeqCst) {
                    end(line);
                }
            }
            // (it stopped: whoever starts it again holds it again)
            Ok(None) => return,
            Err(_) => nap(Duration::from_secs(3)),
        }
    }
}

/// A connection with the script at its far end, once it says that it holds the instance. None: it is free.
/// (Each has an id of its own: the script a lost connection left there is not to take the next one's beats for its own.)
#[cfg(feature = "phone")]
fn connect(s: &ConnSettings, join: bool) -> Result<Option<Line>, String> {
    let id = format!("{:016x}", fastrand::u64(..));
    let words = |e: machine::Reach| e.words(s.host.trim());
    let (said, held) = crate::far::hold(s, &hold_script(s, &id, join), BEAT).map_err(words)?;
    match said.as_str() {
        "held" => Ok(Some(Line::Far(held))),
        "free" => Ok(None),
        _ => Err(said),
    }
}

/// (as above, with the `ssh` program)
#[cfg(not(feature = "phone"))]
fn connect(s: &ConnSettings, join: bool) -> Result<Option<Line>, String> {
    let id = format!("{:016x}", fastrand::u64(..));
    let mut c = machine::ssh(s, false);
    c.args(["-o", "ControlMaster=no", "-o", "ControlPath=none"]);
    c.arg(s.host.trim()).arg(format!("sh -c {}", sh_quote(&hold_script(s, &id, join))));
    let mut child = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("启动 ssh 失败：{e}"))?;
    let mut said = String::new();
    if let Some(out) = child.stdout.take() {
        let _ = BufReader::new(out).read_line(&mut said);
    }
    match said.trim() {
        "held" => {
            keep_open(&mut child);
            // (nothing more is said; what ssh itself says goes nowhere, but must not fill its pipe)
            if let Some(mut err) = child.stderr.take() {
                std::thread::spawn(move || std::io::copy(&mut err, &mut std::io::sink()));
            }
            Ok(Some(Line::Program(child)))
        }
        answer => {
            let free = answer == "free";
            let mut err = String::new();
            if let Some(mut e) = child.stderr.take().filter(|_| !free) {
                let _ = e.read_to_string(&mut err);
            }
            let _ = child.kill();
            let _ = child.wait();
            if free { Ok(None) } else { Err(machine::ssh_words(s, &err)) }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    //! The scripts as they are, on this machine: a stand-in for the backend that starts a process, and stops it.

    use super::*;
    use std::io::{BufRead, BufReader};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::Instant;

    const BACKEND: &str = r#"#!/bin/sh
H=$KORAT_HOME; N=$2
case "$1" in
  start) if kill -0 "$(cat "$H/logs/$N.pid")" 2>/dev/null; then printf '{\n  "already": true\n}\n'; exit 0; fi
    setsid "$H/backends/$N/run/korat-serve" "$H/instances/$N.toml" </dev/null >/dev/null 2>&1 & p=$!
    echo $p > "$H/logs/$N.pid"; sleep "${SLOW:-0}"; printf '{\n  "pid": %s,\n  "how": "process"\n}\n' "$p" ;;
  stop) [ -e "$H/stubborn" ] || kill "$(cat "$H/logs/$N.pid")"; echo "$1" >> "$H/said" ;;
  ctl) cat "$H/ctl" ;;
esac
"#;

    struct Rig {
        home: PathBuf,
        s: ConnSettings,
    }

    impl Rig {
        fn new(name: &str) -> Rig {
            use std::os::unix::fs::PermissionsExt;
            let home = std::env::temp_dir().join(format!("korat-hold-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&home);
            let dir = home.join("backends/box");
            for d in ["backends/box/run", "instances", "logs"] {
                std::fs::create_dir_all(home.join(d)).unwrap();
            }
            for (file, text) in [("korat-serve", BACKEND), ("run/korat-serve", "#!/bin/sh\nsleep 600 & wait\n")] {
                std::fs::write(dir.join(file), text).unwrap();
                std::fs::set_permissions(dir.join(file), std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            let s = ConnSettings { mode: Mode::Ssh, host: "x".into(), name: "box".into(), home: home.to_string_lossy().into_owned(), ..ConnSettings::default() };
            Rig { home, s }
        }

        fn hold(&self, id: &str, join: bool, late: u32, soon: u32) -> (Child, String) {
            let script = hold_script(&self.s, id, join).replace(&format!("LATE={LATE} SOON={SOON}"), &format!("LATE={late} SOON={soon}"));
            let mut c = Command::new("sh").arg("-c").arg(script).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut said = String::new();
            BufReader::new(c.stdout.take().unwrap()).read_line(&mut said).unwrap();
            (c, said.trim().to_owned())
        }

        /// A phone's (`path`: where it finds its programs, "" as usual).
        fn away(&self, id: &str, join: bool, quiet: u32, path: &str) -> (Child, String) {
            let script = script_of(&self.s, id, join, true).replace(&format!("QUIET={QUIET} LOOK={LOOK}"), &format!("QUIET={quiet} LOOK=1"));
            let mut c = Command::new("/bin/sh");
            if !path.is_empty() {
                c.env("PATH", path);
            }
            let mut c = c.arg("-c").arg(script).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut said = String::new();
            BufReader::new(c.stdout.take().unwrap()).read_line(&mut said).unwrap();
            (c, said.trim().to_owned())
        }

        /// What `ctl` and the instance's own port say: so many jobs waiting, so many running.
        fn work(&self) -> Arc<Mutex<(u32, u32)>> {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            std::fs::write(self.home.join("ctl"), format!("{{\n  \"instance\": {{\n    \"max_queue\": 64,\n    \"studio\": \"127.0.0.1:{port}\"\n  }},\n  \"queued\": 0\n}}\n")).unwrap();
            let work = Arc::new(Mutex::new((0, 0)));
            let told = work.clone();
            std::thread::spawn(move || {
                for c in l.incoming() {
                    let mut c = c.unwrap();
                    let mut head = String::new();
                    let mut r = BufReader::new(c.try_clone().unwrap());
                    while !head.ends_with("\r\n\r\n") && r.read_line(&mut head).unwrap() > 0 {}
                    assert!(head.starts_with("GET /v1/status HTTP/1.") && (head.contains("127.0.0.1") || head.contains("localhost")), "{head}");
                    let (queued, running) = *told.lock().unwrap();
                    let body = format!("{{\"done\":7,\"engine\":{{\"running\":false}},\"queued\":{queued},\"running\":{running}}}");
                    let _ = write!(c, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}", body.len());
                }
            });
            work
        }

        fn start(&self) {
            assert!(self.start_with(&start_script(&self.s, &["--x".into(), "a b".into()])).contains("\"pid\""));
        }

        fn start_with(&self, script: &str) -> String {
            let r = Command::new("sh").arg("-c").arg(script).output().unwrap();
            assert!(r.status.success(), "{r:?}");
            String::from_utf8_lossy(&r.stdout).into_owned()
        }

        fn runs(&self) -> bool {
            let pid = std::fs::read_to_string(self.home.join("logs/box.pid")).unwrap();
            let line = std::fs::read(Path::new("/proc").join(pid.trim()).join("cmdline")).unwrap_or_default();
            !line.is_empty()
        }

        /// Whether anything it started still runs (it leads a group of its own).
        fn leaves_any(&self) -> bool {
            let pid = std::fs::read_to_string(self.home.join("logs/box.pid")).unwrap();
            Command::new("sh").arg("-c").arg(format!("kill -s 0 -- -{}", pid.trim())).stderr(Stdio::null()).status().unwrap().success()
        }

        fn stops_within(&self, secs: u64) -> bool {
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(secs) {
                if !self.runs() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            false
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            if let Ok(pid) = std::fs::read_to_string(self.home.join("logs/box.pid")) {
                let _ = Command::new("sh").arg("-c").arg(format!("kill -s KILL -- -{}", pid.trim())).stderr(Stdio::null()).status();
            }
            let _ = std::fs::remove_dir_all(&self.home);
        }
    }

    #[test]
    fn it_stops_once_the_app_is_gone() {
        let r = Rig::new("gone");
        let (mut hold, said) = r.hold("a", false, 60, 1);
        assert_eq!(said, "held");
        r.start();
        std::thread::sleep(Duration::from_secs(2));
        assert!(r.runs(), "held, it runs");
        drop(hold.stdin.take());
        assert!(r.stops_within(8));
        hold.wait().unwrap();
        assert!(!r.home.join("run/box.pid").exists() && !r.home.join("run/box.hold").exists());
    }

    #[test]
    fn it_stops_when_nothing_is_heard_and_goes_on_while_something_is() {
        let r = Rig::new("late");
        let (mut hold, _) = r.hold("a", false, 2, 0);
        r.start();
        let mut to = hold.stdin.take().unwrap();
        for _ in 0..8 {
            to.write_all(b"\n").unwrap();
            std::thread::sleep(Duration::from_millis(500));
        }
        assert!(r.runs());
        // (the connection stays, silent)
        assert!(r.stops_within(8));
        hold.wait().unwrap();
        drop(to);
    }

    #[test]
    fn whoever_comes_back_in_time_has_it() {
        let r = Rig::new("back");
        let (mut first, _) = r.hold("a", false, 60, 2);
        r.start();
        drop(first.stdin.take());
        let (mut second, said) = r.hold("b", true, 60, 1);
        assert_eq!(said, "held");
        first.wait().unwrap();
        assert!(r.runs(), "the first left it to the second");
        drop(second.stdin.take());
        assert!(r.stops_within(8));
        second.wait().unwrap();
    }

    #[test]
    fn what_no_front_end_started_is_left_alone() {
        let r = Rig::new("free");
        let by_hand = |r: &Rig| assert!(Command::new(r.home.join("backends/box/korat-serve")).args(["start", "box"]).env("KORAT_HOME", &r.home).output().unwrap().status.success());
        by_hand(&r);
        let (mut hold, said) = r.hold("a", true, 60, 0);
        assert_eq!(said, "free");
        hold.wait().unwrap();
        assert!(r.runs());
        // (started by a front end, stopped and started again by hand)
        let _ = Command::new(r.home.join("backends/box/korat-serve")).args(["stop", "box"]).env("KORAT_HOME", &r.home).output();
        assert!(r.stops_within(3));
        let (mut hold, _) = r.hold("a", false, 60, 1);
        r.start();
        let _ = Command::new(r.home.join("backends/box/korat-serve")).args(["stop", "box"]).env("KORAT_HOME", &r.home).output();
        assert!(r.stops_within(3));
        by_hand(&r);
        drop(hold.stdin.take());
        hold.wait().unwrap();
        assert!(r.runs(), "the one started by hand is not the front end's");
    }

    #[test]
    fn a_start_under_way_is_waited_for_and_a_stubborn_one_is_killed() {
        let r = Rig::new("slow");
        std::fs::write(r.home.join("stubborn"), "").unwrap();
        let (mut hold, _) = r.hold("a", false, 60, 0);
        let script = format!("export SLOW=3\n{}", start_script(&r.s, &[]));
        let mut start = Command::new("sh").arg("-c").arg(script).stdout(Stdio::null()).spawn().unwrap();
        std::thread::sleep(Duration::from_secs(1));
        // (the app goes while it starts)
        drop(hold.stdin.take());
        std::thread::sleep(Duration::from_secs(1));
        assert!(r.runs());
        assert!(r.stops_within(40));
        std::thread::sleep(Duration::from_millis(200));
        assert!(!r.leaves_any(), "nor what it had started");
        (start.wait().unwrap(), hold.wait().unwrap());
        assert_eq!(std::fs::read_to_string(r.home.join("said")).unwrap(), "stop\n");
    }

    /// Whichever of the programs that can ask there is.
    #[test]
    fn a_phones_goes_on_while_there_is_work() {
        let tools = ["cat", "sed", "head", "tr", "flock", "timeout", "sleep", "mv", "mkdir", "rm", "sh", "setsid"];
        let runs: Vec<_> = ["curl", "wget", "python3", "bash"].into_iter().map(|asks| std::thread::spawn(move || {
            let r = Rig::new(&format!("away-{asks}"));
            let bin = r.home.join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            for t in tools.into_iter().chain([asks]) {
                let at = Command::new("sh").arg("-c").arg(format!("command -v {t}")).output().unwrap();
                std::os::unix::fs::symlink(String::from_utf8_lossy(&at.stdout).trim(), bin.join(t)).unwrap();
            }
            let work = r.work();
            let (mut hold, said) = r.away("a", false, 5, bin.to_str().unwrap());
            assert_eq!(said, "held");
            r.start();
            *work.lock().unwrap() = (0, 1);
            // (the app is gone)
            drop(hold.stdin.take());
            assert!(!r.stops_within(9), "{asks}: it has work");
            *work.lock().unwrap() = (12, 0);
            assert!(!r.stops_within(8), "{asks}: some waits for its turn");
            *work.lock().unwrap() = (0, 0);
            let t = Instant::now();
            assert!(r.stops_within(14), "{asks}");
            assert!(t.elapsed() > Duration::from_secs(2), "{asks}: a while after the last of it, {:?}", t.elapsed());
            hold.wait().unwrap();
            assert!(!r.home.join("run/box.pid").exists() && !r.home.join("run/box.hold").exists());
        })).collect();
        runs.into_iter().for_each(|t| t.join().unwrap());
    }

    #[test]
    fn a_phone_that_wakes_has_it_again() {
        let r = Rig::new("wakes");
        let _work = r.work();
        let (mut hold, _) = r.away("a", false, 4, "");
        r.start();
        let mut to = hold.stdin.take().unwrap();
        // (asleep for less than it waits, over and over; its connection stayed)
        for _ in 0..3 {
            to.write_all(b"\n").unwrap();
            assert!(!r.stops_within(3));
        }
        // (and over another one, the first still there: that one is let go of)
        let (mut second, said) = r.away("b", true, 4, "");
        assert_eq!(said, "held");
        let mut on = second.stdin.take().unwrap();
        for _ in 0..12 {
            on.write_all(b"\n").unwrap();
            std::thread::sleep(Duration::from_millis(500));
        }
        assert!(r.runs() && matches!(hold.try_wait(), Ok(Some(c)) if c.success()));
        drop(to);
        // (nothing heard, no work: it is over)
        assert!(r.stops_within(12));
        second.wait().unwrap();
        drop(on);
    }

    #[test]
    fn a_window_takes_over_what_a_phone_left() {
        let r = Rig::new("over");
        let _work = r.work();
        let (mut phone, _) = r.away("a", false, 3, "");
        r.start();
        drop(phone.stdin.take());
        let (mut window, said) = r.hold("b", true, 60, 1);
        assert_eq!(said, "held");
        phone.wait().unwrap();
        assert!(!r.stops_within(5));
        // (and the other way round)
        drop(window.stdin.take());
        let (mut phone, said) = r.away("c", true, 60, "");
        assert_eq!(said, "held");
        window.wait().unwrap();
        assert!(r.runs());
        phone.kill().unwrap();
        phone.wait().unwrap();
    }

    /// The app is left while an instance starts, and starts it again when it is back.
    #[test]
    fn a_start_whose_answer_was_lost_is_a_front_ends_all_the_same() {
        let r = Rig::new("again");
        let _work = r.work();
        let (mut hold, _) = r.away("a", false, 9, "");
        let start = start_script_of(&r.s, &[], true);
        let mut first = Command::new("sh").arg("-c").arg(format!("export SLOW=2\n{start}")).stdout(Stdio::null()).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(500));
        // (it runs, and nobody has noted yet whose it is)
        assert!(r.runs() && !r.home.join("run/box.pid").exists());
        let (mut third, said) = r.away("z", true, 9, "");
        assert_eq!(said, "held");
        third.kill().unwrap();
        third.wait().unwrap();
        r.start_with(&start);
        first.wait().unwrap();
        let (mut second, said) = r.away("b", true, 1, "");
        assert_eq!(said, "held");
        drop((hold.stdin.take(), second.stdin.take()));
        assert!(r.stops_within(8));
        (hold.wait().unwrap(), second.wait().unwrap());
        // (one that runs by hand by then is not)
        assert!(Command::new(r.home.join("backends/box/korat-serve")).args(["start", "box"]).env("KORAT_HOME", &r.home).output().unwrap().status.success());
        r.start_with(&start);
        assert_eq!(r.away("c", true, 1, "").1, "free");
        assert!(r.runs());
    }

    #[test]
    fn a_tunnels_far_end_goes_with_its_beats() {
        let run = |late: u32| Command::new("sh").arg("-c").arg(format!("LATE={late}\n{WAIT}")).stdin(Stdio::piped()).spawn().unwrap();
        let mut c = run(60);
        std::thread::sleep(Duration::from_millis(300));
        assert!(matches!(c.try_wait(), Ok(None)));
        drop(c.stdin.take());
        c.wait().unwrap();
        // (nothing heard for too long)
        let mut c = run(1);
        let kept = c.stdin.take();
        c.wait().unwrap();
        drop(kept);
    }
}
