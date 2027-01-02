//! The machines a workspace can be on, as one menu wherever one is picked: this machine, the WSL distributions of this
//! computer, the SSH machines, and one more to add. A gear beside each opens its settings.

use agent_client::model::{RunTarget, SshMachineConfig};
use agent_client::prelude::*;
use agent_client::workspaces::run_env_key;

use crate::popover_menu::{PopoverMenuAction, PopoverMenuItem, PopoverMenuSection};

pub type OnMachine<R = ()> = Rc<dyn Fn(&mut App, Option<RunTarget>) -> R>;

/// The row that adds an SSH machine.
pub const ADD_MACHINE: &str = "ssh:add";

pub struct MachineMenu<'a> {
    pub ssh: &'a [SshMachineConfig],
    /// `None` while they are being listed.
    pub distros: Option<&'a [String]>,
    /// The machine chosen now, where the menu changes one: `Some(None)` is this machine.
    pub chosen: Option<Option<&'a RunTarget>>,
    /// With the machine's name.
    pub on_pick: Rc<dyn Fn(&mut App, Option<RunTarget>, String)>,
    pub on_settings: Option<OnMachine>,
    pub on_add: Option<Rc<dyn Fn(&mut App)>>,
}

impl MachineMenu<'_> {
    pub fn sections(self) -> Vec<PopoverMenuSection> {
        let Self { ssh, distros, chosen, on_pick, on_settings, on_add } = self;
        let chosen = chosen.map(run_env_key);
        let item = |icon: &'static str, name: &str, machine: Option<RunTarget>| {
            let key = run_env_key(machine.as_ref());
            let (pick, target, label) = (on_pick.clone(), machine.clone(), name.to_owned());
            let mut item = PopoverMenuItem::new(key.clone(), name).icon(icon).on(move |app: &mut App| pick(app, target.clone(), label.clone()));
            if let Some(chosen) = &chosen {
                item = item.checked(*chosen == key);
            }
            if let Some(settings) = on_settings.clone() {
                item = item.action(PopoverMenuAction::new(tf("{name} 的设置", "Settings for {name}", &[("name", &name)]), "Settings", move |app: &mut App| settings(app, machine.clone())));
            }
            item
        };
        let mut here = PopoverMenuSection::new("here").item(item("Monitor", t("本机", "This machine"), None));
        here = match distros {
            None => here,
            Some(list) => here.items(list.iter().map(|distro| item("SquareTerminal", distro, Some(RunTarget::Wsl { distro: distro.clone() })).hint("WSL"))),
        };
        let mut sections = vec![here];
        if !ssh.is_empty() {
            sections.push(PopoverMenuSection::new("ssh").items(ssh.iter().map(|machine| item("Server", &machine.name, Some(RunTarget::Ssh { machine_id: machine.id.clone() })))));
        }
        if let Some(add) = on_add {
            sections.push(PopoverMenuSection::new("add").item(PopoverMenuItem::new(ADD_MACHINE, t("添加 SSH 机器…", "Add SSH machine…")).icon("Plus").on(move |app: &mut App| add(app))));
        }
        sections
    }
}
