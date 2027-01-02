//! Where a new file goes: the level every conversation reads, or the `.korat` of one of the workspaces.

use agent_client::model::SshMachineConfig;
use agent_client::prelude::*;
use agent_client::workspaces::workspace_directory_label;

use crate::logic::{parse_capability_workspace_key, workspace_location_title, CapabilityWorkspace};
use crate::widgets::*;

pub struct LocationField<'a> {
    /// The window it is in.
    pub scope: &'a str,
    /// What the files are kept in, under either level.
    pub folder: &'a str,
    pub workspaces: &'a [CapabilityWorkspace],
    /// For naming the machine a workspace is on.
    pub ssh_machines: &'a [SshMachineConfig],
    /// The workspace it is set to; `None` is the global level.
    pub level: Option<&'a str>,
    pub on_pick: Rc<dyn Fn(&mut App, Option<String>)>,
}

/// The field's own key, and with a level (`global`, or a workspace's key) that of the level's row in its menu.
pub fn location_key(scope: &str) -> (&'static str, String) {
    ("select-box-anchor", format!("location:{scope}"))
}

pub fn location_row_key(scope: &str, level: &str) -> (&'static str, String, String) {
    ("select-row", format!("location:{scope}"), level.to_owned())
}

impl LocationField<'_> {
    /// Nothing without a workspace: there is only the one place then, and nothing to pick.
    pub fn view(self) -> Option<E> {
        if self.workspaces.is_empty() {
            return None;
        }
        let title = t("位置", "Location");
        let places: Vec<(String, String)> = self.workspaces.iter().map(|w| (workspace_directory_label(&w.path), workspace_location_title(&w.path, w.machine.as_ref(), self.ssh_machines))).collect();
        // (two folders of one name are told apart by where they are)
        let name_of = |at: usize| if places.iter().filter(|(name, _)| *name == places[at].0).count() > 1 { places[at].1.clone() } else { places[at].0.clone() };
        let pick = self.on_pick.clone();
        let mut rows = vec![SelectRow::new("global", t("全局", "Global"), move |app: &mut App| pick(app, None)).checked(self.level.is_none())];
        rows[0].description = Some(format!("~/.korat/agent/{}", self.folder));
        // (a workspace the project lost while the window was open)
        let mut trigger = self.level.map_or_else(|| t("全局", "Global").to_owned(), |key| parse_capability_workspace_key(key).1);
        for (at, workspace) in self.workspaces.iter().enumerate() {
            let on = self.level == Some(workspace.key.as_str());
            if on {
                trigger = name_of(at);
            }
            let (pick, key) = (self.on_pick.clone(), workspace.key.clone());
            let mut row = SelectRow::new(workspace.key.clone(), name_of(at), move |app: &mut App| pick(app, Some(key.clone()))).checked(on);
            row.description = Some(places[at].1.clone());
            rows.push(row);
        }
        let hint = match self.level {
            None => t("所有对话都能选它。保存后不可改。", "Every conversation can pick it. Fixed once saved."),
            Some(_) => t("用到这个工作区的对话才能选它。保存后不可改。", "Only conversations that use this workspace can pick it. Fixed once saved."),
        };
        let control = SelectBox::new(format!("location:{}", self.scope), trigger, rows).view().w(240.0).aria_label(title);
        Some(field_block(title, row().child(control), Some(Hint::new(hint))))
    }
}
