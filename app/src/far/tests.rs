//! Against a server in this process (russh's other half) that runs what it is told with this machine's `sh`; and, asked for by name, against
//! this machine's own sshd.

use std::io::{BufRead, BufReader, ErrorKind};
use std::process::{Command, Stdio};

use russh::ChannelId;
use russh::server::{self, Auth, ChannelOpenHandle, Msg, Session};

use super::*;
use crate::conn::Mode;

/// One at a time: they share the logins, and some of them drop all there are. And a folder of their own.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    let one = lock(&ONE);
    keep_in(&std::env::temp_dir().join(format!("korat-far-{}", std::process::id())));
    one
}

fn new_key(kind: Algorithm) -> PrivateKey {
    PrivateKey::random(&mut keys::key::safe_rng(), kind).unwrap()
}

/// A machine: its home (with its authorized_keys), and how it takes who logs in.
struct Machine {
    home: PathBuf,
    port: u16,
    key: PrivateKey,
    password: &'static str,
    /// Asks for it as a question alone.
    questions: bool,
    /// Takes keys, and no password.
    keys_only: bool,
    logins: Arc<AtomicUsize>,
    /// Connections go nowhere from here on: no end of them is said either.
    mute: Arc<AtomicBool>,
    /// The network goes while somebody logs in.
    goes: Arc<AtomicBool>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl Machine {
    fn new(name: &str) -> Machine {
        Machine::with(name, false, 0, Algorithm::Ed25519)
    }

    fn with(name: &str, questions: bool, port: u16, kind: Algorithm) -> Machine {
        let home = std::env::temp_dir().join(format!("korat-far-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&home).unwrap();
        let mut m = Machine { home, port, key: new_key(kind), password: "a pass'word", questions, keys_only: false, logins: Arc::default(), mute: Arc::default(), goes: Arc::default(), task: Mutex::new(None) };
        m.start();
        m
    }

    fn start(&mut self) {
        let l = runtime().block_on(TcpListener::bind(("127.0.0.1", self.port))).unwrap();
        self.port = l.local_addr().unwrap().port();
        let mut c = server::Config::default();
        c.auth_rejection_time = Duration::from_millis(20);
        c.keys = vec![self.key.clone()];
        if self.keys_only {
            c.methods = russh::MethodSet::from(&[MethodKind::PublicKey][..]);
        }
        let c = Arc::new(c);
        let (home, password, questions, logins, mute, goes) = (self.home.clone(), self.password, self.questions, self.logins.clone(), self.mute.clone(), self.goes.clone());
        let task = runtime().spawn(async move {
            let mut all = JoinSet::new();
            while let Ok((tcp, _)) = l.accept().await {
                // (a wire of its own between them, to cut without a word)
                let (ours, theirs) = tokio::io::duplex(1 << 16);
                all.spawn(wire(tcp, theirs, mute.clone()));
                let who = There { home: home.clone(), password, questions, logins: logins.clone(), goes: goes.clone(), open: HashMap::new() };
                let c = c.clone();
                all.spawn(async move {
                    if let Ok(s) = server::run_stream(c, ours, who).await {
                        let _ = s.await;
                    }
                });
            }
        });
        *lock(&self.task) = Some(task);
    }

    fn stop(&self) {
        if let Some(t) = lock(&self.task).take() {
            t.abort();
            let _ = runtime().block_on(t);
        }
    }

    fn at(&self) -> ConnSettings {
        ConnSettings { mode: Mode::Ssh, host: "me@127.0.0.1".into(), ssh_options: format!("-p {}", self.port), name: "box".into(), ..ConnSettings::default() }
    }

    /// One that takes the app's own key, known to it.
    fn known(name: &str) -> (Machine, ConnSettings) {
        let m = Machine::new(name);
        std::fs::create_dir_all(m.home.join(".ssh")).unwrap();
        std::fs::write(m.home.join(".ssh/authorized_keys"), public_line("").unwrap() + "\n").unwrap();
        let s = m.at();
        assert_eq!(say(&s, "echo hello", true).unwrap().out, "hello\n");
        (m, s)
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        self.stop();
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

/// Both ways, until it is told to say nothing any more (and then it does not end either).
async fn wire(mut tcp: TcpStream, mut ssh: tokio::io::DuplexStream, mute: Arc<AtomicBool>) {
    let _ = tcp.set_nodelay(true);
    let silent = async {
        while !mute.load(Ordering::SeqCst) {
            sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        _ = tokio::io::copy_bidirectional_with_sizes(&mut tcp, &mut ssh, 1 << 18, 1 << 18) => return,
        () = silent => {}
    }
    std::future::pending::<()>().await;
}

struct There {
    home: PathBuf,
    password: &'static str,
    questions: bool,
    logins: Arc<AtomicUsize>,
    goes: Arc<AtomicBool>,
    open: HashMap<ChannelId, Channel<Msg>>,
}

impl There {
    fn yes(&self, right: bool) -> Result<Auth, russh::Error> {
        if right { Ok(Auth::Accept) } else { Ok(Auth::reject()) }
    }
}

impl server::Handler for There {
    type Error = russh::Error;

    async fn auth_password(&mut self, _: &str, password: &str) -> Result<Auth, russh::Error> {
        self.yes(!self.questions && password == self.password)
    }

    async fn auth_keyboard_interactive<'a>(&'a mut self, _: &str, _: &str, response: Option<server::Response<'a>>) -> Result<Auth, russh::Error> {
        match response {
            _ if !self.questions => self.yes(false),
            None => Ok(Auth::Partial { name: "".into(), instructions: "".into(), prompts: vec![("Password: ".into(), false)].into() }),
            Some(mut r) => {
                let right = r.next().is_some_and(|a| *a == *self.password.as_bytes());
                self.yes(right)
            }
        }
    }

    async fn auth_publickey(&mut self, _: &str, key: server::VerifiedPublicKey<'_>) -> Result<Auth, russh::Error> {
        if self.goes.load(Ordering::SeqCst) {
            return Err(russh::Error::HUP);
        }
        let known = std::fs::read_to_string(self.home.join(".ssh/authorized_keys")).unwrap_or_default();
        self.yes(known.lines().filter_map(|l| PublicKey::from_openssh(l).ok()).any(|k| k.key_data() == key.public_key.key_data()))
    }

    async fn auth_succeeded(&mut self, _: &mut Session) -> Result<(), russh::Error> {
        self.logins.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn channel_open_session(&mut self, c: Channel<Msg>, reply: ChannelOpenHandle, _: &mut Session) -> Result<(), russh::Error> {
        self.open.insert(c.id(), c);
        reply.accept().await;
        Ok(())
    }

    async fn channel_open_direct_tcpip(&mut self, c: Channel<Msg>, host: &str, port: u32, _: &str, _: u32, reply: ChannelOpenHandle, _: &mut Session) -> Result<(), russh::Error> {
        let to = (host.to_owned(), port as u16);
        tokio::spawn(async move {
            match TcpStream::connect(to).await {
                Ok(mut tcp) => {
                    reply.accept().await;
                    let _ = tokio::io::copy_bidirectional_with_sizes(&mut c.into_stream(), &mut tcp, 1 << 18, 1 << 18).await;
                }
                Err(_) => reply.reject(russh::ChannelOpenFailure::ConnectFailed).await,
            }
        });
        Ok(())
    }

    async fn exec_request(&mut self, id: ChannelId, command: &[u8], session: &mut Session) -> Result<(), russh::Error> {
        let c = self.open.remove(&id).unwrap();
        session.channel_success(id)?;
        let mut run = Command::new("sh").arg("-c").arg(String::from_utf8_lossy(command).as_ref()).env("HOME", &self.home).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let (mut stdin, mut out, mut err) = (run.stdin.take(), run.stdout.take().unwrap(), run.stderr.take().unwrap());
        let (mut read, write) = c.split();
        let write = Arc::new(write);
        tokio::spawn(async move {
            while let Some(m) = read.wait().await {
                match m {
                    ChannelMsg::Data { data } => {
                        if let Some(mut to) = stdin.take() {
                            stdin = tokio::task::spawn_blocking(move || to.write_all(&data).and_then(|()| to.flush()).ok().map(|()| to)).await.unwrap();
                        }
                    }
                    ChannelMsg::Eof | ChannelMsg::Close => stdin = None,
                    _ => {}
                }
            }
        });
        let of_err = {
            let write = write.clone();
            std::thread::spawn(move || {
                let mut b = [0u8; 4096];
                while let Ok(n @ 1..) = err.read(&mut b) {
                    let _ = runtime().block_on(write.extended_data_bytes(1, b[..n].to_vec()));
                }
            })
        };
        std::thread::spawn(move || {
            let mut b = vec![0u8; 1 << 15];
            while let Ok(n @ 1..) = out.read(&mut b) {
                let _ = runtime().block_on(write.data_bytes(b[..n].to_vec()));
            }
            let _ = of_err.join();
            let code = run.wait().unwrap().code();
            runtime().block_on(async {
                if let Some(code) = code {
                    let _ = write.exit_status(code as u32).await;
                }
                let _ = (write.eof().await, write.close().await);
            });
        });
        Ok(())
    }
}

fn say(s: &ConnSettings, script: &str, trust_new: bool) -> Result<Ran, Reach> {
    run(s, script, None, Duration::from_secs(20), trust_new, |_, _| {}, |_| {})
}

/// What a tunnel leads to: `/big/<n>` is n bytes, `/events` one a tenth of a second for ever, anything else its own words again.
fn origin() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for c in l.incoming() {
            std::thread::spawn(move || -> std::io::Result<()> {
                let mut c = c?;
                let mut line = String::new();
                BufReader::new(c.try_clone()?).read_line(&mut line)?;
                match line.trim().split('/').collect::<Vec<_>>()[..] {
                    ["", "big", n] => {
                        let block: Vec<u8> = (0..1u32 << 18).map(|i| (i * 7 + (i >> 8)) as u8).collect();
                        let mut left: usize = n.parse().unwrap();
                        while left > 0 {
                            let n = left.min(block.len());
                            c.write_all(&block[..n])?;
                            left -= n;
                        }
                    }
                    ["", "events"] => loop {
                        c.write_all(b"event\n")?;
                        std::thread::sleep(Duration::from_millis(100));
                    },
                    _ => c.write_all(line.to_uppercase().as_bytes())?,
                }
                Ok(())
            });
        }
    });
    port
}

fn ask(port: u16, what: &str) -> std::net::TcpStream {
    let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    writeln!(c, "{what}").unwrap();
    c
}

fn tunnel_to(s: &ConnSettings, to: u16) -> (u16, Held, Arc<Mutex<String>>) {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let err = Arc::<Mutex<String>>::default();
    (port, tunnel(s, port, to, err.clone()).unwrap(), err)
}

fn whole(port: u16) -> bool {
    let mut all = String::new();
    ask(port, "hello").read_to_string(&mut all).is_ok() && all == "HELLO\n"
}

#[test]
fn a_login_as_the_settings_say_it() {
    let at = |host: &str, options: &str| At::of(&ConnSettings { host: host.into(), ssh_options: options.into(), ..ConnSettings::default() }).map(|a| (a.user, a.host, a.port));
    let is = |u: &str, h: &str, p: u16| Ok((u.to_owned(), h.to_owned(), p));
    assert_eq!(at("me@box", ""), is("me", "box", 22));
    assert_eq!(at(" Me@Box ", "-p 2222"), is("Me", "box", 2222));
    assert_eq!(at("me@[fe80::1]", "-p2222 -v -i ~/k -l other"), is("me", "fe80::1", 2222));
    assert_eq!(at("box", "-o Port=23 -oUser=you -o ServerAliveInterval=3"), is("you", "box", 23));
    assert_eq!(at("a@b@box", ""), is("a@b", "box", 22));
    for (host, options) in [("", ""), ("box", ""), ("me@box", "-J jump"), ("me@box", "-o ProxyJump=jump"), ("me@box", "-p x")] {
        assert!(matches!(at(host, options), Err(Reach::Other(_))), "{host} {options}");
    }
}

#[test]
fn a_new_machine_is_asked_about_then_a_password_lets_the_key_in() {
    let _one = alone();
    for questions in [false, true] {
        let m = Machine::with("password", questions, 0, Algorithm::Ed25519);
        let s = m.at();
        // (nothing is said to a machine that is not known, a password least of all)
        assert_eq!(say(&s, "echo", false).err(), Some(Reach::HostKey));
        let let_in = |password: &str| crate::machine::let_in(&s, password, Path::new(""));
        assert!(let_in(m.password).unwrap_err().contains("主机密钥"));
        assert_eq!(m.logins.load(Ordering::SeqCst), 0);
        let shown = host_key(&s).unwrap();
        assert_eq!(shown, HostKey { kind: "ssh-ed25519".into(), fingerprint: m.key.fingerprint(HashAlg::Sha256).to_string(), known: Known::New });
        assert!(shown.fingerprint.starts_with("SHA256:"));
        // (trusted, and the key is not let in)
        assert_eq!(say(&s, "echo", true).err(), Some(Reach::Auth));
        assert_eq!(host_key(&s).unwrap().known, Known::Same);
        assert!(let_in("wrong").unwrap_err().contains("密码不对"));
        assert_eq!(m.logins.load(Ordering::SeqCst), 0);
        // (twice: it is let in once)
        let_in(m.password).unwrap();
        let_in(m.password).unwrap();
        assert_eq!(std::fs::read_to_string(m.home.join(".ssh/authorized_keys")).unwrap(), public_line("").unwrap() + "\n");
        assert_eq!(say(&s, "echo \"$HOME\"", false).unwrap().out.trim(), m.home.to_str().unwrap());
        assert_eq!(m.logins.load(Ordering::SeqCst), 3);
    }
}

/// No password is asked for where none is of use, and the key let in by hand is taken at the next try.
#[test]
fn a_machine_says_whether_it_takes_a_password() {
    let _one = alone();
    let mut m = Machine::new("keys only");
    let s = m.at();
    assert!(takes_password(&s), "nothing is known of it yet");
    assert_eq!(say(&s, "echo", true).err(), Some(Reach::Auth));
    assert!(takes_password(&s));
    m.stop();
    reset();
    m.keys_only = true;
    m.start();
    assert_eq!(say(&s, "echo", false).err(), Some(Reach::Auth));
    assert!(!takes_password(&s));
    assert!(takes_password(&ConnSettings { host: "you@127.0.0.1".into(), ..s.clone() }), "it may be another matter for somebody else");
    std::fs::create_dir_all(m.home.join(".ssh")).unwrap();
    std::fs::write(m.home.join(".ssh/authorized_keys"), public_line("").unwrap()).unwrap();
    assert!(say(&s, "echo", false).unwrap().ok);
}

#[test]
fn another_host_key_than_before_is_never_taken() {
    let _one = alone();
    let (mut m, s) = Machine::known("changed");
    // (of its kind, and of another: a machine that shows one of a kind not seen yet is not a new machine)
    for kind in [Algorithm::Ed25519, Algorithm::Ecdsa { curve: keys::EcdsaCurve::NistP256 }] {
        m.stop();
        reset();
        m.key = new_key(kind);
        m.start();
        for trust_new in [false, true, true] {
            assert!(matches!(say(&s, "echo", trust_new), Err(Reach::Other(e)) if e.contains("主机密钥") && e.contains("冒充")));
        }
        let k = host_key(&s).unwrap();
        assert_eq!((k.known, k.fingerprint), (Known::Changed, m.key.fingerprint(HashAlg::Sha256).to_string()));
    }
    // (a person says that it is in order: it is a new one then)
    let others = "# a line\n[other]:23,[127.0.0.1]:1 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJdD7y3aLq454yWBdwLWbieU1ebz9/cu7/QEXn9OIeZJ";
    let text = std::fs::read_to_string(hosts_file()).unwrap();
    std::fs::write(hosts_file(), format!("{text}{others}")).unwrap();
    forget_host(&s).unwrap();
    assert!(std::fs::read_to_string(hosts_file()).unwrap().contains(others));
    assert_eq!(say(&s, "echo", false).err(), Some(Reach::HostKey));
    // (what is trusted is what was shown, not what is there when it is said)
    m.stop();
    m.key = new_key(Algorithm::Ed25519);
    m.start();
    assert_eq!(say(&s, "echo", true).err(), Some(Reach::HostKey));
    assert_eq!(host_key(&s).unwrap().fingerprint, m.key.fingerprint(HashAlg::Sha256).to_string());
    assert!(say(&s, "echo", true).unwrap().ok);
    // (as OpenSSH writes and reads it)
    let line = format!("[127.0.0.1]:{} {}\n", m.port, PublicKey::new(m.key.public_key().key_data().clone(), "").to_openssh().unwrap());
    assert!(std::fs::read_to_string(hosts_file()).unwrap().ends_with(&format!("{others}\n{line}")));
    let found = Command::new("ssh-keygen").arg("-F").arg(format!("[127.0.0.1]:{}", m.port)).arg("-l").arg("-f").arg(hosts_file()).output().unwrap();
    assert!(String::from_utf8_lossy(&found.stdout).contains(&host_key(&s).unwrap().fingerprint), "{found:?}");
}

#[test]
fn scripts() {
    let _one = alone();
    let (m, s) = Machine::known("scripts");
    let r = say(&s, "echo out; echo \"it's\" >&2; exit 3", false).unwrap();
    assert_eq!((r.ok, r.code, r.out.as_str(), r.err.as_str()), (false, Some(3), "out\n", "it's\n"));
    // (its own 255 is not a login that failed)
    assert_eq!(say(&s, "exit 255", false).unwrap().code, Some(255));
    let mut lines = Vec::new();
    let r = run(&s, "echo one; echo two; printf three", None, Duration::from_secs(9), false, |_, _| {}, |l| lines.push(l.to_owned())).unwrap();
    assert_eq!((lines, r.out.as_str(), r.ok), (vec!["one".to_owned(), "two".into(), "three".into()], "one\ntwo\nthree", true));
    // (nothing on its stdin when nothing is given, and it does not wait for any)
    assert_eq!(say(&s, "cat; echo end", false).unwrap().out, "end\n");
    let file = m.home.join("a file");
    let bytes: Vec<u8> = (0..9_000_000u32).map(|i| (i.wrapping_mul(i) >> 7) as u8).collect();
    std::fs::write(&file, &bytes).unwrap();
    let mut went = Vec::new();
    let r = run(&s, "cat > got; wc -c < got", Some(&file), Duration::from_secs(20), false, |n, of| went.push((n, of)), |_| {}).unwrap();
    assert_eq!(r.out.trim(), "9000000");
    assert_eq!((went.last(), went.is_sorted()), (Some(&(9_000_000, 9_000_000)), true));
    assert!(std::fs::read("got").unwrap() == bytes);
    std::fs::remove_file("got").unwrap();
    // (one that has read enough)
    let r = run(&s, "head -c 5 >/dev/null; echo enough", Some(&file), Duration::from_secs(20), false, |_, _| {}, |_| {}).unwrap();
    assert_eq!(r.out, "enough\n");
    assert!(matches!(run(&s, "cat", Some(&m.home.join("nowhere")), Duration::from_secs(9), false, |_, _| {}, |_| {}), Err(Reach::Other(e)) if e.contains("nowhere")));
    let t = Instant::now();
    let r = run(&s, "echo a; sleep 9", None, Duration::from_millis(400), false, |_, _| {}, |_| {});
    assert!(r.err() == Some(Reach::Other("超时".into())) && t.elapsed() < Duration::from_secs(2));
    // (many at once, all of them over the one login)
    let all: Vec<_> = (0..30).map(|i| (s.clone(), i)).map(|(s, i)| std::thread::spawn(move || say(&s, &format!("sleep 0.1; echo {i}"), false).unwrap().out)).collect();
    for (i, t) in all.into_iter().enumerate() {
        assert_eq!(t.join().unwrap().trim(), i.to_string());
    }
    assert_eq!(m.logins.load(Ordering::SeqCst), 1);
    // (a network that goes at the wrong moment is not a machine that wants a password)
    m.goes.store(true, Ordering::SeqCst);
    reset();
    assert_eq!(say(&s, "echo", false).err(), Some(unreachable("Connection closed")));
    // (one that is not there: said at once, and by its name)
    m.stop();
    assert!(matches!(say(&s, "echo", false), Err(Reach::Unreachable(e)) if e == "Connection refused"));
    let nowhere = ConnSettings { host: "me@no-such-machine.invalid".into(), ..s };
    assert!(matches!(say(&nowhere, "echo", false), Err(Reach::BadHost(_))));
}

#[test]
fn a_tunnel() {
    let _one = alone();
    let (m, s) = Machine::known("tunnel");
    let (port, t, err) = tunnel_to(&s, origin());
    assert!(t.up() && whole(port));
    let mut all = Vec::new();
    ask(port, "/big/50000000").read_to_end(&mut all).unwrap();
    assert_eq!(all.len(), 50_000_000);
    assert!(all.chunks(1 << 18).all(|c| *c == all[..c.len()]));
    // (one that is not read keeps no other from going on, and what waits of it is no more than its window)
    let slow = ask(port, "/big/300000000");
    std::thread::sleep(Duration::from_millis(500));
    for _ in 0..5 {
        assert!(whole(port));
    }
    assert!(say(&s, "echo still", false).unwrap().ok && alive(Duration::from_secs(2)));
    drop(slow);
    assert_eq!(m.logins.load(Ordering::SeqCst), 1);
    // (nobody at its far end)
    let (none, u, why) = tunnel_to(&s, 9);
    assert!(!whole(none) && u.up() && lock(&why).is_empty() && lock(&err).is_empty());
    // (its port is free again the moment it has ended)
    t.end();
    assert!(!t.up());
    let again = tunnel(&s, port, origin(), err.clone()).unwrap();
    assert!(whole(port) && tunnel(&s, port, 9, err).is_err());
    drop(again);
    assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_err());
}

#[test]
fn a_reset_cuts_what_is_under_way_and_all_goes_on() {
    let _one = alone();
    let (m, s) = Machine::known("reset");
    let (port, t, _) = tunnel_to(&s, origin());
    let mut big = ask(port, "/big/2000000000");
    let mut events = BufReader::new(ask(port, "/events"));
    let mut b = vec![0u8; 1 << 20];
    big.read_exact(&mut b).unwrap();
    let mut line = String::new();
    events.read_line(&mut line).unwrap();
    assert_eq!(line, "event\n");
    let script = std::thread::spawn({
        let s = s.clone();
        move || say(&s, "sleep 30", false)
    });
    let (said, held) = hold(&s, "echo held; cat >/dev/null", Duration::from_millis(100)).unwrap();
    assert!(said == "held" && held.up());
    std::thread::sleep(Duration::from_millis(300));
    let at = Instant::now();
    reset();
    assert!(at.elapsed() < Duration::from_millis(500), "{:?}", at.elapsed());
    // (an error, and not an end that looks like one)
    let end = |r: &mut dyn Read| loop {
        match r.read(&mut [0; 4096]) {
            Ok(0) => break None,
            Ok(_) => {}
            Err(e) => break Some(e.kind()),
        }
    };
    assert_eq!(end(&mut big), Some(ErrorKind::ConnectionReset));
    assert_eq!(end(&mut events), Some(ErrorKind::ConnectionReset));
    assert_eq!(script.join().unwrap().err(), Some(lost()));
    assert!(at.elapsed() < Duration::from_secs(2), "{:?}", at.elapsed());
    assert!(!held.up() && t.up());
    // (and at once: the same tunnel, another login)
    assert!(whole(port) && say(&s, "echo", false).unwrap().ok);
    assert_eq!(m.logins.load(Ordering::SeqCst), 2);
    // (again and again, while things begin: what comes in the moment nobody listens is refused, and no more than that)
    let try_it = move || std::net::TcpStream::connect(("127.0.0.1", port)).is_ok_and(|_| whole(port));
    let busy: Vec<_> = (0..4).map(|_| std::thread::spawn(move || (0..40).filter(|_| std::panic::catch_unwind(try_it).unwrap_or(false)).count())).collect();
    for _ in 0..10 {
        reset();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(busy.into_iter().all(|b| b.join().unwrap() > 0));
    assert!(whole(port) && say(&s, "echo", false).unwrap().ok && alive(Duration::from_secs(2)));
}

#[test]
fn a_login_that_no_longer_answers_is_noticed_when_asked() {
    let _one = alone();
    let (m, s) = Machine::known("mute");
    let (port, _t, _) = tunnel_to(&s, origin());
    assert!(alive(Duration::from_secs(2)));
    let mut events = BufReader::new(ask(port, "/events"));
    events.read_line(&mut String::new()).unwrap();
    m.mute.store(true, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(50));
    assert!(!alive(Duration::from_millis(500)));
    while !matches!(events.read(&mut [0; 64]), Err(e) if e.kind() == ErrorKind::ConnectionReset) {}
    m.mute.store(false, Ordering::SeqCst);
    assert!(whole(port) && alive(Duration::from_secs(2)));
}

#[test]
#[ignore = "takes half a minute"]
fn a_login_that_no_longer_answers_is_noticed_by_itself() {
    let _one = alone();
    let (m, s) = Machine::known("silent");
    // (idle, and in the middle of sending more than the network takes)
    let file = m.home.join("big");
    std::fs::File::create(&file).unwrap().set_len(1 << 30).unwrap();
    let send = |s: ConnSettings, file: Option<PathBuf>| {
        std::thread::spawn(move || {
            let t = std::time::Instant::now();
            (run(&s, "cat >/dev/null; sleep 60", file.as_deref(), Duration::from_secs(90), false, |_, _| {}, |_| {}).err(), t.elapsed())
        })
    };
    for f in [None, Some(file)] {
        m.mute.store(false, Ordering::SeqCst);
        let sending = send(s.clone(), f.clone());
        std::thread::sleep(Duration::from_millis(300));
        m.mute.store(true, Ordering::SeqCst);
        let (e, took) = sending.join().unwrap();
        println!("{} noticed after {took:?}", if f.is_some() { "sending:" } else { "idle:" });
        assert!(e == Some(lost()) && took < Duration::from_secs(45), "{e:?} {took:?}");
    }
}

#[test]
fn a_hold_beats_until_it_is_let_go_of() {
    let _one = alone();
    let (m, s) = Machine::known("hold");
    let file = m.home.join("beats");
    let script = format!("echo held; while read -r x; do echo beat >> {f}; done; echo over >> {f}", f = sh_quote(file.to_str().unwrap()));
    let (said, h) = hold(&s, &script, Duration::from_millis(50)).unwrap();
    assert!(said == "held" && h.up());
    std::thread::sleep(Duration::from_millis(600));
    h.end();
    assert!(!h.up());
    let t = Instant::now();
    let beats = loop {
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        if text.ends_with("over\n") {
            break text.lines().count() - 1;
        }
        assert!(t.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!((5..=15).contains(&beats), "{beats}");
    // (one that ends by itself, and one that does not come to be)
    let (said, h) = hold(&s, "echo free", Duration::from_secs(1)).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    assert!(said == "free" && !h.up());
    assert_eq!(hold(&s, "echo 'mkdir: no' >&2; exit 5", Duration::from_secs(1)).err(), Some(Reach::Other("mkdir: no".into())));
}

#[test]
fn keys_that_are_brought_in() {
    let _one = alone();
    let (m, own) = Machine::known("keys");
    let made = |args: &[&str]| {
        let f = m.home.join("k");
        let _ = (std::fs::remove_file(&f), std::fs::remove_file(m.home.join("k.pub")));
        assert!(Command::new("ssh-keygen").args(["-q", "-C", "a comment", "-f"]).arg(&f).args(args).status().unwrap().success());
        (std::fs::read_to_string(&f).unwrap(), std::fs::read_to_string(m.home.join("k.pub")).unwrap())
    };
    let same = |a: &str, b: &str| a.split(' ').take(2).eq(b.split(' ').take(2));
    let kinds: [&[&str]; 7] = [
        &["-t", "ed25519", "-N", ""],
        &["-t", "ed25519", "-N", "open it"],
        &["-t", "rsa", "-b", "2048", "-N", "", "-m", "PEM"],
        &["-t", "rsa", "-b", "2048", "-N", "open it", "-m", "PEM"],
        &["-t", "ecdsa", "-N", "", "-m", "PEM"],
        &["-t", "ecdsa", "-b", "384", "-N", "open it"],
        &["-t", "rsa", "-b", "3072", "-N", "open it", "-m", "PKCS8"],
    ];
    for (i, args) in kinds.into_iter().enumerate() {
        let (text, public) = made(args);
        let locked = args.contains(&"open it");
        let name = format!("no {i}");
        if locked {
            assert!(import_key(&name, &text, None).unwrap_err().contains("有口令"), "{args:?}");
            assert!(import_key(&name, &text, Some("not it")).unwrap_err().contains("口令不对"), "{args:?}: {:?}", import_key(&name, &text, Some("not it")));
        }
        // (as it comes out of a mail)
        let text = format!("\r\n  {}  ", text.replace('\n', " \r\n"));
        let line = import_key(&name, &text, locked.then_some("open it")).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        assert!(same(&line, &public), "{line} {public}");
        assert_eq!(public_line(&format!("key:{name}")).unwrap(), line);
        let s = ConnSettings { key: format!("{NAMED}{name}"), ..own.clone() };
        assert_eq!(say(&s, "echo", false).err(), Some(Reach::Auth), "{args:?}");
        std::fs::write(m.home.join(".ssh/authorized_keys"), &line).unwrap();
        assert!(say(&s, "echo", false).unwrap().ok, "{args:?}");
    }
    assert_eq!(keys().unwrap().iter().map(|k| k.name.clone()).collect::<Vec<_>>(), (0..7).map(|i| format!("no {i}")).collect::<Vec<_>>());
    // (in a way nobody writes them any more; and a passphrase told of one that has none)
    assert!(import_key("x", &made(&["-t", "ecdsa", "-N", "open it", "-m", "PEM"]).0, Some("open it")).unwrap_err().contains("ssh-keygen -p"));
    for args in [&["-t", "rsa", "-N", "", "-m", "PKCS8"] as &[&str], kinds[0], kinds[4]] {
        import_key("x", &made(args).0, Some("why")).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        remove_key("x").unwrap();
    }
    let (text, public) = made(kinds[0]);
    assert!(import_key("no 1", &text, None).unwrap_err().contains("已经有一把"));
    assert!(import_key("x", &public, None).unwrap_err().contains("公钥"));
    assert!(import_key("x", "what is this", None).unwrap_err().contains("读不懂"));
    assert!(import_key(" ", &text, None).is_err() && import_key(OWN, &text, None).is_err() && remove_key(OWN).is_err());
    for i in 0..7 {
        remove_key(&format!("no {i}")).unwrap();
    }
    assert!(keys().unwrap().is_empty() && public_line("key:no 1").unwrap_err().contains("没有叫 no 1"));
    // (the app's own is one, and stays the same)
    let line = public_line("").unwrap();
    assert!(line.starts_with("ssh-ed25519 AAAA") && line.ends_with(" korat") && line == public_line("").unwrap());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(folder().join("ssh-keys.json")).unwrap().permissions().mode() & 0o777, 0o600);
    }
}

/// This machine's own sshd, as this user, with keys and settings made for it alone.
struct Sshd {
    dir: PathBuf,
    run: std::process::Child,
}

impl Sshd {
    fn new() -> (Sshd, ConnSettings) {
        let dir = std::env::temp_dir().join(format!("korat-sshd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for kind in ["ed25519", "rsa"] {
            assert!(Command::new("ssh-keygen").args(["-q", "-N", "", "-t", kind, "-f"]).arg(dir.join(kind)).status().unwrap().success());
        }
        std::fs::write(dir.join("authorized"), public_line("").unwrap() + "\n").unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let d = dir.display();
        let config = format!(
            "Port {port}\nListenAddress 127.0.0.1\nHostKey {d}/ed25519\nHostKey {d}/rsa\nAuthorizedKeysFile {d}/authorized\nPidFile {d}/pid\nStrictModes no\nUsePAM no\nPasswordAuthentication no\nKbdInteractiveAuthentication no\nLogLevel ERROR\n"
        );
        std::fs::write(dir.join("config"), config).unwrap();
        let run = Command::new("/usr/sbin/sshd").arg("-D").arg("-e").arg("-f").arg(dir.join("config")).stdin(Stdio::null()).spawn().unwrap();
        let user = Command::new("id").arg("-un").output().unwrap();
        let host = format!("{}@127.0.0.1", String::from_utf8_lossy(&user.stdout).trim());
        std::thread::sleep(Duration::from_millis(500));
        (Sshd { dir, run }, ConnSettings { mode: Mode::Ssh, host, ssh_options: format!("-p {port}"), name: "box".into(), ..ConnSettings::default() })
    }
}

impl Drop for Sshd {
    fn drop(&mut self) {
        let _ = (self.run.kill(), self.run.wait());
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn megabytes_a_second(bytes: usize, since: Instant) -> f64 {
    bytes as f64 / 1e6 / since.elapsed().as_secs_f64()
}

/// How fast a tunnel is.
fn pull(port: u16, bytes: usize) -> f64 {
    let t = Instant::now();
    let mut c = ask(port, &format!("/big/{bytes}"));
    let mut b = vec![0u8; 1 << 20];
    let mut got = 0;
    while let Ok(n @ 1..) = c.read(&mut b) {
        got += n;
    }
    assert_eq!(got, bytes);
    megabytes_a_second(bytes, t)
}

#[test]
#[ignore = "starts this machine's sshd"]
fn against_a_real_sshd() {
    let _one = alone();
    let (d, s) = Sshd::new();
    assert_eq!(say(&s, "echo", false).err(), Some(Reach::HostKey));
    let shown = Command::new("ssh-keygen").arg("-l").arg("-f").arg(d.dir.join("ed25519.pub")).output().unwrap();
    assert!(String::from_utf8_lossy(&shown.stdout).contains(&host_key(&s).unwrap().fingerprint));
    let r = say(&s, "echo out; echo err >&2; exit 255", true).unwrap();
    assert_eq!((r.code, r.out.as_str(), r.err.as_str()), (Some(255), "out\n", "err\n"));
    assert!(matches!(say(&ConnSettings { key: format!("{NAMED}none"), ..s.clone() }, "echo", false), Err(Reach::Other(_))));
    let file = d.dir.join("file");
    std::fs::write(&file, vec![7u8; 200_000_000]).unwrap();
    let t = Instant::now();
    let r = run(&s, "wc -c", Some(&file), Duration::from_secs(60), false, |_, _| {}, |_| {}).unwrap();
    assert_eq!(r.out.trim(), "200000000");
    println!("a file on a script's stdin: {:.0} MB/s", megabytes_a_second(200_000_000, t));
    // (more at once than sshd takes sessions, with holds beside them)
    let holds: Vec<_> = (0..3).map(|_| hold(&s, "echo held; cat >/dev/null", Duration::from_millis(200)).unwrap()).collect();
    let all: Vec<_> = (0..40).map(|_| s.clone()).map(|s| std::thread::spawn(move || say(&s, "sleep 0.2; echo x", false).map(|r| r.out))).collect();
    assert!(all.into_iter().all(|t| t.join().unwrap().as_deref() == Ok("x\n")));
    assert!(holds.iter().all(|(said, h)| said == "held" && h.up()));
    let (port, t, err) = tunnel_to(&s, origin());
    println!("a tunnel: {:.0} MB/s", pull(port, 2_000_000_000));
    assert!(whole(port) && lock(&err).is_empty());
    let mut big = ask(port, "/big/2000000000");
    big.read_exact(&mut [0; 4096]).unwrap();
    let mut events = BufReader::new(ask(port, "/events"));
    events.read_line(&mut String::new()).unwrap();
    assert!(alive(Duration::from_secs(5)));
    reset();
    for c in [&mut big as &mut dyn Read, &mut events] {
        let e = loop {
            match c.read(&mut [0; 4096]) {
                Ok(0) => panic!("it looks whole"),
                Ok(_) => {}
                Err(e) => break e.kind(),
            }
        };
        assert_eq!(e, ErrorKind::ConnectionReset);
    }
    assert!(holds.iter().all(|(_, h)| !h.up()) && t.up());
    assert!(whole(port) && alive(Duration::from_secs(5)));
    // (the far end of a hold hears that it is let go of, and that its connection is gone)
    for (name, cut) in [("ended", false), ("cut", true)] {
        let f = d.dir.join(name);
        let script = format!("echo held; while read -r x; do echo beat; done > {f}; echo over >> {f}", f = sh_quote(f.to_str().unwrap()));
        let (_, h) = hold(&s, &script, Duration::from_millis(50)).unwrap();
        std::thread::sleep(Duration::from_millis(400));
        if cut {
            reset()
        } else {
            h.end()
        }
        let t = Instant::now();
        while !std::fs::read_to_string(&f).unwrap().ends_with("beat\nover\n") {
            assert!(t.elapsed() < Duration::from_secs(5), "{name}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    // (its sessions are processes of their own, and go with their connections)
    reset();
    drop(d);
    assert!(matches!(say(&s, "echo", false), Err(Reach::Unreachable(_))));
}
