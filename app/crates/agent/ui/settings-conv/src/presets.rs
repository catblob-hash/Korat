//! The conversation presets: the settings of a conversation saved under a name, listed the way the templates are. A press on a row puts its settings on this
//! conversation, and its opening messages if it has any. That is a one-time action: the row says it is the current one until a setting is changed, and what
//! was changed since is nobody's business here.
//!
//! What a preset names and this conversation cannot have is left out when it is applied ([`agent_client::reach`]). That is said once, as it happens
//! ([`agent_client::reach::left_out_words`]); no row carries a mark of it.

use std::collections::HashSet;

use agent_client::model::ConversationPreset;
use agent_client::prelude::*;

use crate::capability_editor::add_button_key;
use crate::catalog::{catalog_list, Badge, CatalogRow, CatalogSort, Press};
use crate::logic::{catalog_order, is_builtin_conversation_preset, reorder_ids, sort_by_order, write_catalog_order, OrderScope};
use crate::templates::busy_words;
use crate::widgets::*;

/// The button that makes a preset of the conversation's settings as they are.
pub fn save_current_key(list_id: &str) -> (&'static str, String) {
    ("preset-save-current", list_id.to_owned())
}

pub fn untitled_preset() -> &'static str {
    t("未命名预设", "Untitled preset")
}

pub fn preset_name(preset: &ConversationPreset) -> String {
    if preset.name.is_empty() { untitled_preset().to_owned() } else { preset.name.clone() }
}

pub struct PresetsPage {
    pub list_id: String,
    pub presets: Vec<ConversationPreset>,
    /// The preset last applied, if no setting was changed since.
    pub applied_id: String,
    /// A reply is on its way into the timeline, which the presets with messages of their own (`with_messages`) would replace.
    pub busy: bool,
    pub with_messages: HashSet<String>,
    pub on_apply: Rc<dyn Fn(&mut App, String)>,
    pub on_open: Rc<dyn Fn(&mut App, String)>,
    pub on_rename: Rc<dyn Fn(&mut App, String, String)>,
    pub on_delete: Rc<dyn Fn(&mut App, String)>,
    /// Writes this conversation's settings over a preset's.
    pub on_overwrite: Rc<dyn Fn(&mut App, String)>,
    pub on_new: Rc<dyn Fn(&mut App)>,
    pub on_save_current: Rc<dyn Fn(&mut App)>,
}

#[derive(Clone, Default)]
struct Renaming {
    id: String,
    original: String,
    name: String,
}

/// What waits for a yes: the preset it is about.
#[derive(Clone, PartialEq)]
enum Asking {
    Delete(String),
    Overwrite(String),
}

impl PresetsPage {
    pub fn view(self, app: &mut App) -> E {
        let list_id = self.list_id.as_str();
        // (the search over the whole pane narrows a list through the same key)
        let query = use_state(("capability-query", list_id), String::new);
        let renaming = use_state(("preset-renaming", list_id), || None::<Renaming>);
        let asking = use_state(("preset-asking", list_id), || None::<Asking>);
        let order = use_state(("catalog-order-presets", list_id), || catalog_order(app, OrderScope::Presets));
        let ordered = sort_by_order(&self.presets, &order.borrow(), |p| p.id.as_str());
        let needle = query.with(|q| q.trim().to_lowercase());
        let shown: Vec<&ConversationPreset> = ordered.iter().filter(|p| [&preset_name(p), &p.description].iter().any(|hay| hay.to_lowercase().contains(&needle))).collect();
        let on_reorder: Rc<dyn Fn(&mut App, String, String, bool)> = {
            let (ids, order): (Vec<String>, _) = (ordered.iter().map(|p| p.id.clone()).collect(), order.clone());
            Rc::new(move |app, source, target, before| {
                let next = reorder_ids(&ids, &source, &target, before);
                order.set(next.clone());
                write_catalog_order(app, OrderScope::Presets, next);
            })
        };
        let sort = CatalogSort { list_id: list_id.to_owned(), ids: Rc::new(shown.iter().map(|p| p.id.clone()).collect()), enabled: needle.is_empty(), on_reorder };
        let rows: Vec<E> = shown.iter().map(|preset| self.row(preset, &renaming, &asking, &sort)).collect();
        let list = if rows.is_empty() {
            row().h(120.0).center().child(small(t("没有匹配的条目", "No matching entry")).ty(CAPTION))
        } else {
            catalog_list(rows)
        };

        let (new, save) = (self.on_new.clone(), self.on_save_current.clone());
        let save = btn(save_current_key(list_id), Look::Subtle, t("存当前设置", "Save current")).h(28.0).shrink0().tooltip(t("把本对话现在的设置存成一份新预设", "Saves this conversation's settings as a new preset")).on_click(move |app: &mut App| save(app));
        let add = icon_btn(add_button_key(list_id), "Plus", t("新建对话预设", "New conversation preset")).size(28.0, 28.0).on_click(move |app: &mut App| new(app));
        let search = search_box(("capability-search", self.list_id.clone()), &query, t("搜索对话预设", "Search conversation presets"));
        let toolbar = row().items_center().gap(4.0).min_w(0.0).child(search.mr(4.0)).child(save).child(add);
        let dialog = self.question(&asking);
        col().gap(12.0).min_w(0.0).child(toolbar).child(list).child(dialog)
    }

    fn row(&self, preset: &ConversationPreset, renaming: &Local<Option<Renaming>>, asking: &Local<Option<Asking>>, sort: &CatalogSort) -> E {
        let applied = preset.id == self.applied_id;
        let is_renaming = renaming.with(|r| r.as_ref().is_some_and(|x| x.id == preset.id));
        // The built-in ships with the build: the host rewrites it on every start and keeps it through every save, so it can only be applied and looked at.
        let editable = !is_builtin_conversation_preset(&preset.id);
        let name = preset_name(preset);
        let mut detail: Vec<String> = Vec::new();
        if !preset.description.is_empty() {
            detail.push(preset.description.clone());
        }
        if !editable {
            detail.push(t("内置预设，随 Korat 版本更新，不能改名、修改或删除。", "Built in. It updates with Korat and cannot be renamed, edited or deleted.").to_owned());
        }
        if applied {
            say(&format!("applied:{name}"));
        }

        let mut menu: Vec<RowAction> = Vec::new();
        let (open, id) = (self.on_open.clone(), preset.id.clone());
        menu.push(RowAction::new("open", if editable { t("编辑预设…", "Edit preset…") } else { t("查看预设…", "View preset…") }, "Settings2", move |app: &mut App| open(app, id.clone())));
        // Not while its own field is open: the entry that opened the field has nothing left to do until it closes.
        if editable && !is_renaming {
            let (renaming, id, original, list_id) = (renaming.clone(), preset.id.clone(), preset.name.clone(), self.list_id.clone());
            menu.push(RowAction::new("rename", t("重命名", "Rename"), "Pencil", move |_| {
                renaming.set(Some(Renaming { id: id.clone(), original: original.clone(), name: original.clone() }));
                focus_request(("field", ("preset-rename", list_id.as_str(), id.as_str())));
            }));
        }
        if editable {
            let ask = |what: Asking| {
                let asking = asking.clone();
                move |_: &mut App| asking.set(Some(what.clone()))
            };
            menu.push(RowAction::new("overwrite", t("用当前设置覆盖…", "Overwrite with current settings…"), "SlidersHorizontal", ask(Asking::Overwrite(preset.id.clone()))));
            menu.push(RowAction::new("delete", t("删除…", "Delete…"), "Trash2", ask(Asking::Delete(preset.id.clone()))));
        }

        // (a press in the row while its name is being typed ends the typing, and no more)
        let press = (!is_renaming).then(|| {
            let (apply, id) = (self.on_apply.clone(), preset.id.clone());
            Press {
                label: tf("把「{name}」套用到本对话", "Apply “{name}” here", &[("name", &name)]),
                held: (self.busy && self.with_messages.contains(&preset.id)).then(|| busy_words().to_owned()),
                run: Rc::new(move |app: &mut App| apply(app, id.clone())),
            }
        });
        CatalogRow {
            id: Some(preset.id.clone()),
            name,
            detail: Some(detail.join("\n")),
            icon: Some("SlidersHorizontal"),
            press,
            menu,
            badge: applied.then(|| Badge::plain(t("当前", "Current"))),
            name_editor: is_renaming.then(|| self.name_editor(&preset.id, renaming)),
            on: applied,
            sort: Some(sort.clone()),
            ..CatalogRow::default()
        }
        .view()
    }

    /// Renaming commits by leaving the field, the way the sidebar renames a conversation: there is no Save button to forget to press.
    fn name_editor(&self, id: &str, renaming: &Local<Option<Renaming>>) -> E {
        let (name, original) = renaming.with(|r| r.as_ref().map(|x| (x.name.clone(), x.original.clone())).unwrap_or_default());
        let field_key = ("preset-rename", self.list_id.as_str(), id);
        let (writer, escape) = (renaming.clone(), renaming.clone());
        let finish = rename_finisher(renaming, &self.on_rename);
        let label = tf("重命名预设 {name}", "Rename preset {name}", &[("name", &if original.is_empty() { untitled_preset().to_owned() } else { original })]);
        say(&label);
        let input = field(field_key, name)
            .on_change(move |_, v| writer.update(|r| {
                if let Some(x) = r {
                    x.name = v;
                }
            }))
            .on_submit({
                let finish = finish.clone();
                move |app, _| finish(app)
            })
            .build()
            .flex1()
            .aria_label(label);
        row()
            .flex1()
            .min_w(0.0)
            // Global because a field's focus is its own id rather than a node's, so a handler around it would not hear the key. Enter is the field's submit.
            .on_key_global(move |_: &mut App, press| {
                if press.key != Key::Escape {
                    return false;
                }
                escape.set(None);
                true
            })
            .child(input)
            .child(rename_blur_watcher(field_key, finish))
    }

    /// The question before a preset, or what is in one, goes.
    fn question(&self, asking: &Local<Option<Asking>>) -> Option<E> {
        let asked = asking.get()?;
        let (Asking::Delete(id) | Asking::Overwrite(id)) = &asked;
        let preset = self.presets.iter().find(|p| p.id == *id)?;
        let (cancel, confirm, id, name) = (asking.clone(), asking.clone(), id.clone(), preset_name(preset));
        let cancel: Rc<dyn Fn(&mut App)> = Rc::new(move |_| cancel.set(None));
        if matches!(asked, Asking::Delete(_)) {
            let delete = self.on_delete.clone();
            let words = t("预设会被删掉。已经套用过它的对话不受影响。不能撤销。", "The preset is deleted. Conversations it was applied to keep their settings. This cannot be undone.");
            return Some(delete_dialog(("preset-delete", self.list_id.as_str()), &name, "", words, cancel, Rc::new(move |app: &mut App| {
                confirm.set(None);
                delete(app, id.clone());
            })));
        }
        let (overwrite, close) = (self.on_overwrite.clone(), cancel.clone());
        let words = t("这份预设原来的设置会换成本对话现在的设置，开局消息不变。不能撤销。", "This preset's settings are replaced by this conversation's; its opening messages stay. This cannot be undone.");
        say(words);
        let foot = vec![
            btn(("preset-overwrite-cancel", self.list_id.as_str()), Look::Standard, t("取消", "Cancel")).on_click(move |app: &mut App| cancel(app)),
            btn(("preset-overwrite-confirm", self.list_id.as_str()), Look::Accent, t("覆盖", "Overwrite")).on_click(move |app: &mut App| {
                confirm.set(None);
                overwrite(app, id.clone());
            }),
        ];
        Some(conv_sheet(("preset-overwrite", self.list_id.as_str()), 440.0, tf("覆盖「{name}」？", "Overwrite “{name}”?", &[("name", &name)]), close).child([sheet_words(words.to_owned())]).foot(foot).build())
    }
}

/// A name emptied or left alone is not a rename, so it closes without writing rather than storing a blank.
fn rename_finisher(renaming: &Local<Option<Renaming>>, on_rename: &Rc<dyn Fn(&mut App, String, String)>) -> Rc<dyn Fn(&mut App)> {
    let (renaming, on_rename) = (renaming.clone(), on_rename.clone());
    Rc::new(move |app: &mut App| {
        let Some(current) = renaming.get() else { return };
        renaming.set(None);
        let name = current.name.trim().to_owned();
        if !name.is_empty() && name != current.original {
            on_rename(app, current.id, name);
        }
    })
}

/// Commits when the field is left. A leaf rather than a handler because `field` has no blur of its own: it watches focus from inside the frame.
fn rename_blur_watcher(field_key: (&str, &str, &str), finish: Rc<dyn Fn(&mut App)>) -> E {
    let id = hash_key(("field", field_key));
    let had_focus = use_state(("rename-had-focus", id), || false);
    custom::<App>(move |app, ui, _| {
        let focused = ui.mem.focus == id;
        if focused {
            had_focus.set(true);
        } else if had_focus.get() {
            had_focus.set(false);
            finish(app);
        }
    })
    .size(0.0, 0.0)
}
