//! A machine reached with `ssh`, as the app embedding the host and the host see it alike. Korat logs in to the machines
//! its instances are on and looks at them with a program of its own; the Agent in it uses that same program ([`set`]),
//! so a machine is what it is in both. How a login is written ([`split_command`]) and the hosts of the user's own ssh
//! configuration ([`hosts`]) are read here for both.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use korat_lang::Lang;
use serde::{Deserialize, Serialize};

pub use crate::machine_shells::Endpoint;
use korat_parts::ssh::valued;
pub use korat_parts::ssh::{hosts, parse_hosts, split_command};
use crate::machine_shells::MachineShells;
use crate::run_environment::ShellRunner;

/// What a machine is, in one line: its system and what it computes with. In every language the app has, by its code.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct About(BTreeMap<String, String>);

impl About {
    /// The line in `lang`; in English where it was seen before the app had that language.
    pub fn words(&self, lang: Lang) -> &str {
        self.0.get(lang.code()).or_else(|| self.0.get(Lang::EN.code())).map_or("", String::as_str)
    }
}

impl FromIterator<(Lang, String)> for About {
    fn from_iter<T: IntoIterator<Item = (Lang, String)>>(all: T) -> Self {
        Self(all.into_iter().map(|(lang, words)| (lang.code().to_owned(), words)).collect())
    }
}

/// What the embedding app's probe saw of a machine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    /// `uname -s`; empty where nothing answered as a POSIX shell does.
    pub os: String,
    /// The shells it has: name and path.
    pub shells: Vec<(String, String)>,
    pub about: About,
}

/// Why a machine could not be looked at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reach {
    /// Its host key has not been met.
    HostKey,
    /// It takes none of this computer's keys: a password would let in.
    Auth,
    BadHost(String),
    Unreachable(String),
    Other(String),
}

/// The embedding app's own way to machines.
pub trait Machines: Send + Sync {
    /// Looks at a machine, asking nobody anything; `trust_new` takes the host key it shows for its own.
    fn look(&self, at: &Endpoint, trust_new: bool) -> Result<Seen, Reach>;
    /// Lets this computer's key in from now on, with the password given for this once.
    fn add_key(&self, at: &Endpoint, password: &str) -> Result<(), String>;
}

static OUTSIDE: RwLock<Option<Arc<dyn Machines>>> = RwLock::new(None);

/// Says who looks at machines, in place of who did before.
pub fn set(machines: Arc<dyn Machines>) {
    *OUTSIDE.write().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(machines);
}

fn outside() -> Option<Arc<dyn Machines>> {
    OUTSIDE.read().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
}

/// The embedding app's look at a machine; `None` when no app looks.
pub(crate) fn look_outside(at: &Endpoint, trust_new: bool) -> Option<Result<Seen, Reach>> {
    outside().map(|machines| machines.look(at, trust_new))
}

/// Looks at a machine that need not be registered yet, for the dialog that adds it. Blocks.
pub fn look(at: &Endpoint, trust_new: bool) -> Result<MachineShells, Reach> {
    let own = || {
        let runner = ShellRunner::Ssh { host: at.host.clone(), port: at.port, identity_file: at.identity_file.clone(), options: at.options.clone(), env: Default::default(), agent_shell: Default::default() };
        crate::machine_shells::probe_away(&runner).map_err(Reach::Other)
    };
    match look_outside(at, trust_new) {
        // (one its script does not run on)
        Some(Ok(seen)) => MachineShells::from_seen(seen).map_or_else(own, Ok),
        Some(Err(why)) => Err(why),
        None => own(),
    }
}

/// Lets this computer's key in on a machine that asked for a password. Blocks.
pub fn add_key(at: &Endpoint, password: &str) -> Result<(), String> {
    match outside() {
        Some(machines) => machines.add_key(at, password),
        None => Err(crate::ui_text::pick("这里不能设置免密登录", "A key cannot be set up from here").to_owned()),
    }
}

impl Endpoint {
    /// A login given as its host, its key and further options for `ssh`: the port and the key among those are its own.
    pub fn new(host: &str, key: &str, options: &str) -> Self {
        let (mut port, mut identity, mut rest) = (0, key.trim().to_owned(), Vec::new());
        let mut words = options.split_whitespace();
        while let Some(word) = words.next() {
            if let Some(value) = word.strip_prefix("-p") {
                let value = if value.is_empty() { words.next().unwrap_or("") } else { value };
                match value.parse() {
                    Ok(n) if port == 0 => port = n,
                    _ => {}
                }
            } else if let Some(value) = word.strip_prefix("-i").filter(|_| identity.is_empty()) {
                identity = if value.is_empty() { words.next().unwrap_or("").to_owned() } else { value.to_owned() };
            } else {
                rest.push(word);
                // (an option's value is no option, whatever it looks like)
                if word.len() == 2 && valued(word) {
                    rest.extend(words.next());
                }
            }
        }
        Self { host: host.trim().to_owned(), port, identity_file: identity, options: rest.join(" ") }
    }

    /// Every option but the key's: what [`Endpoint::new`] takes.
    pub fn option_words(&self) -> String {
        match (self.port, self.options.trim()) {
            (0, rest) => rest.to_owned(),
            (port, "") => format!("-p {port}"),
            (port, rest) => format!("-p {port} {rest}"),
        }
    }

    /// The command that logs in: `ssh -i <key> <options> <host>`.
    pub fn command(&self) -> String {
        let key = Some(self.identity_file.trim()).filter(|key| !key.is_empty()).map(|key| format!("-i {key}"));
        let words = [Some("ssh".to_owned()), key, Some(self.option_words()), Some(self.host.clone())];
        words.into_iter().flatten().filter(|word| !word.is_empty()).collect::<Vec<_>>().join(" ")
    }

    /// The same as [`split_command`] reads it.
    pub fn of_command(command: &str) -> Self {
        let (host, key, options) = split_command(command);
        Self::new(&host, &key, &options)
    }

    /// The machine a login is to, whatever way it goes there and with whichever key: the host and the port.
    pub fn place(&self) -> (String, u16) {
        (self.host.trim().to_owned(), if self.port == 0 { 22 } else { self.port })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ExecutionEnvironmentAssets, RunTarget, SshMachineConfig};
    use crate::shell_backend::{MachineOs, ShellBackend};

    #[test]
    fn a_login_keeps_its_port_and_key_apart_from_the_rest() {
        let at = Endpoint::new(" me@box ", "", "-J gate -p 2222 -i ~/.ssh/box -o HostKeyAlias=x");
        assert_eq!(at, Endpoint { host: "me@box".into(), port: 2222, identity_file: "~/.ssh/box".into(), options: "-J gate -o HostKeyAlias=x".into() });
        assert_eq!(at.command(), "ssh -i ~/.ssh/box -p 2222 -J gate -o HostKeyAlias=x me@box");
        assert_eq!(Endpoint::of_command(&at.command()), at);
        assert_eq!(Endpoint::new(&at.host, &at.identity_file, &at.option_words()), at);
        assert_eq!(Endpoint::of_command("ssh box -p 22"), Endpoint { host: "box".into(), port: 22, ..Endpoint::default() }, "ssh takes options after the host too");
        assert_eq!(Endpoint::new("box", "mine", "-p2200 -ihis").identity_file, "mine");
        assert_eq!(Endpoint::new("box", "", "-l -p").options, "-l -p", "a value that looks like an option");
        assert_eq!(Endpoint::new("box", "", "").place(), Endpoint::new("box", "k", "-p 22 -J gate").place());
    }

    #[test]
    fn the_hosts_of_the_configuration_without_its_patterns() {
        assert_eq!(parse_hosts("Host box gate # home\n  HostName 10.0.0.2\nhost *.lan !x\nHOST box win\n"), ["box", "gate", "win"]);
    }

    /// An app that looks at the machines of these tests and at no others.
    struct Fake;

    impl Machines for Fake {
        fn look(&self, at: &Endpoint, trust_new: bool) -> Result<Seen, Reach> {
            match at.host.as_str() {
                "seen.outside.invalid" => Ok(Seen { os: "Linux".into(), shells: vec![("sh".into(), "/bin/sh".into()), ("bash".into(), "/usr/bin/bash".into())], about: [(Lang::ZH, "一台".into()), (Lang::EN, "one".into())].into_iter().collect() }),
                "new.outside.invalid" if !trust_new => Err(Reach::HostKey),
                "new.outside.invalid" => self.look(&Endpoint::new("seen.outside.invalid", "", ""), false),
                "off.outside.invalid" => Err(Reach::Unreachable("Connection timed out".into())),
                _ => Err(Reach::Other("not looked at".into())),
            }
        }
        fn add_key(&self, _: &Endpoint, password: &str) -> Result<(), String> {
            if password == "right" { Ok(()) } else { Err("wrong".into()) }
        }
    }

    #[test]
    fn the_embedding_apps_probe_is_the_hosts() {
        set(Arc::new(Fake));
        let seen = look(&Endpoint::new("seen.outside.invalid", "", ""), false).expect("looked at");
        assert_eq!((seen.os, seen.backends()), (MachineOs::Linux, vec![ShellBackend::Bash, ShellBackend::Sh]));
        assert_eq!(seen.about.as_ref().map(|about| about.words(Lang::EN)), Some("one"));
        let new = Endpoint::new("new.outside.invalid", "", "");
        assert_eq!(look(&new, false), Err(Reach::HostKey), "asked in the dialog, not over it");
        assert!(look(&new, true).is_ok());
        assert_eq!((add_key(&new, "wrong"), add_key(&new, "right")), (Err("wrong".to_owned()), Ok(())));

        // A registered machine's probe is the same one, and is what is kept of it.
        let machine = |id: &str, host: &str| SshMachineConfig { id: id.into(), name: id.into(), host: host.into(), ..SshMachineConfig::default() };
        let assets = ExecutionEnvironmentAssets { ssh_machines: vec![machine("outside-seen", "seen.outside.invalid"), machine("outside-off", "off.outside.invalid")], ..Default::default() };
        let probe = |id: &str| {
            let target = RunTarget::Ssh { machine_id: id.into() };
            let runner = crate::run_environment::resolve_shell_runner(&assets, Some(&target), None).expect("registered");
            crate::machine_shells::probe(Some(&target), &runner)
        };
        let kept = probe("outside-seen").expect("probed");
        assert_eq!((kept.backends(), kept.about.clone()), (seen.backends(), seen.about));
        assert_eq!(crate::machine_shells::all(&assets).get("ssh:outside-seen"), Some(&kept));
        assert_eq!(probe("outside-off"), Err("Connection timed out".to_owned()), "off for one is off for both");
    }

    #[test]
    fn a_machine_without_a_posix_shell_is_not_one_the_script_saw() {
        let seen = |os: &str, shells: &[(&str, &str)]| Seen { os: os.into(), shells: shells.iter().map(|(n, p)| ((*n).to_owned(), (*p).to_owned())).collect(), about: About::default() };
        assert!(MachineShells::from_seen(seen("", &[])).is_none());
        assert!(MachineShells::from_seen(seen("MINGW64_NT-10.0", &[("bash", "/usr/bin/bash")])).is_none());
        assert!(MachineShells::from_seen(seen("Linux", &[])).is_none());
        assert_eq!(MachineShells::from_seen(seen("Darwin", &[("zsh", "/bin/zsh")])).expect("a Mac").os, MachineOs::Macos);
    }
}
