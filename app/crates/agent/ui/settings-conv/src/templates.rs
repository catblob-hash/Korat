//! The conversation templates: message queues saved by themselves, listed the way the skills and MCP pages list theirs. A press on a row lays its messages into
//! this conversation. That is a one-time action, so the one last applied is only marked.
//!
//! What a preset or a role opens with is stored beside these without a name, belongs to it, and is not listed here.

use agent_client::doc::TemplateBody;
use agent_client::model::{ContextItem, ToolDescriptor};
use agent_client::prelude::*;

use crate::capability_editor::add_button_key;
use crate::catalog::{catalog_list, Badge, CatalogRow, CatalogSort, Press};
use crate::logic::{catalog_order, reorder_ids, sort_by_order, write_catalog_order, OrderScope};
use crate::ops::{Done, TemplateHandlers, TemplateSummary};
use crate::template_editor::{editor_state, EditorState, TemplateEditor};
use crate::widgets::*;

/// The window's name field, by the template's id, or `new`.
pub fn name_key(scope: &str) -> (&'static str, String) {
    ("template-name", scope.to_owned())
}

/// The window's buttons and its check box: `save`, `cancel`, `keep`, `discard`, `take`.
pub fn window_key(scope: &str, id: &str) -> (&'static str, String, String) {
    ("template-window", scope.to_owned(), id.to_owned())
}

/// The templates that are listed: the ones with a name.
pub fn listed(templates: &[TemplateSummary]) -> Vec<TemplateSummary> {
    templates.iter().filter(|template| !template.name.is_empty()).cloned().collect()
}

pub(crate) fn busy_words() -> &'static str {
    t("对话正在回复，等它停下来再套用。", "The conversation is replying; apply this once it stops.")
}

#[derive(Clone)]
enum Open {
    Create,
    Edit(TemplateSummary),
}

pub struct TemplatesPage {
    pub list_id: String,
    pub templates: Vec<TemplateSummary>,
    /// The template the conversation was opened with, listed or not.
    pub applied_id: String,
    /// A reply is on its way into the timeline, which is no moment to replace it.
    pub busy: bool,
    pub has_messages: bool,
    pub tools: Rc<Vec<ToolDescriptor>>,
    pub enabled_tools: Vec<String>,
    pub image_input_supported: bool,
    pub handlers: TemplateHandlers,
    pub on_read: Rc<dyn Fn(&mut App, String, Done<Vec<ContextItem>>)>,
}

impl TemplatesPage {
    pub fn view(self, app: &mut App) -> E {
        let list_id = self.list_id.as_str();
        // (the search over the whole pane narrows a list through the same key)
        let query = use_state(("capability-query", list_id), String::new);
        let deleting = use_state(("template-deleting", list_id), || None::<TemplateSummary>);
        let open = use_state(("template-open", list_id), || None::<Open>);
        let order = use_state(("catalog-order-templates", list_id), || catalog_order(app, OrderScope::Templates));

        let ordered = sort_by_order(&self.templates, &order.borrow(), |template| template.id.as_str());
        let needle = query.with(|q| q.trim().to_lowercase());
        let shown: Vec<&TemplateSummary> = ordered.iter().filter(|template| template.name.to_lowercase().contains(&needle)).collect();
        let on_reorder: Rc<dyn Fn(&mut App, String, String, bool)> = {
            let (ids, order): (Vec<String>, _) = (ordered.iter().map(|template| template.id.clone()).collect(), order.clone());
            Rc::new(move |app, source, target, before| {
                let next = reorder_ids(&ids, &source, &target, before);
                order.set(next.clone());
                write_catalog_order(app, OrderScope::Templates, next);
            })
        };
        let sort = CatalogSort { list_id: list_id.to_owned(), ids: Rc::new(shown.iter().map(|template| template.id.clone()).collect()), enabled: needle.is_empty(), on_reorder };

        let rows: Vec<E> = shown
            .iter()
            .map(|template| {
                let applied = template.id == self.applied_id;
                if applied {
                    say(&format!("applied:{}", template.name));
                }
                let (apply, id) = (self.handlers.on_apply.clone(), template.id.clone());
                let (edit, edited) = (open.clone(), (*template).clone());
                let (delete, deleted) = (deleting.clone(), (*template).clone());
                CatalogRow {
                    id: Some(template.id.clone()),
                    name: template.name.clone(),
                    detail: Some(tf("{n} 条消息", "{n} messages", &[("n", &template.message_count)])),
                    icon: Some("FileText"),
                    press: Some(Press { label: tf("把「{name}」套用到本对话", "Apply “{name}” here", &[("name", &template.name)]), held: self.busy.then(|| busy_words().to_owned()), run: Rc::new(move |app: &mut App| apply(app, id.clone())) }),
                    badge: applied.then(|| Badge::plain(t("当前", "Current"))),
                    menu: vec![
                        RowAction::new("edit", t("编辑…", "Edit…"), "Pencil", move |_| edit.set(Some(Open::Edit(edited.clone())))),
                        RowAction::new("delete", t("删除…", "Delete…"), "Trash2", move |_| delete.set(Some(deleted.clone()))),
                    ],
                    on: applied,
                    sort: Some(sort.clone()),
                    ..CatalogRow::default()
                }
                .view()
            })
            .collect();
        let list = if rows.is_empty() {
            let words = if needle.is_empty() { t("还没有对话模板", "No conversation templates yet") } else { t("没有匹配的条目", "No matching entry") };
            say(words);
            row().h(120.0).center().child(small(words).ty(CAPTION))
        } else {
            catalog_list(rows)
        };

        let create = open.clone();
        let add = icon_btn(add_button_key(list_id), "Plus", t("新建对话模板", "New conversation template")).size(28.0, 28.0).on_click(move |_| create.set(Some(Open::Create)));
        let search = search_box(("capability-search", self.list_id.clone()), &query, t("搜索对话模板", "Search conversation templates"));
        let toolbar = row().items_center().gap(4.0).min_w(0.0).child(search.mr(4.0)).child(add);

        let dialog = deleting.get().map(|template| {
            let (cancel, confirm, delete) = (deleting.clone(), deleting.clone(), self.handlers.on_delete.clone());
            delete_dialog(
                ("template-delete", list_id),
                &template.name,
                "",
                t("模板会被删掉。用它开头的对话会留着自己的消息。不能撤销。", "The template is deleted. Conversations that opened with it keep their messages. This cannot be undone."),
                Rc::new(move |_| cancel.set(None)),
                Rc::new(move |app: &mut App| {
                    confirm.set(None);
                    delete(app, template.id.clone());
                }),
            )
        });
        let window = open.get().map(|opened| {
            let close = open.clone();
            let template = match opened {
                Open::Create => None,
                Open::Edit(template) => Some(template),
            };
            TemplateWindow { template, page: self, on_close: Rc::new(move |_| close.set(None)) }.view(app)
        });
        col().gap(12.0).min_w(0.0).child(toolbar).child(list).child(dialog).child(window)
    }
}

// ---------------------------------------------------------------- the window

/// One template: what it is called, and its messages in the ordinary timeline. Not dismissed by a press beside it, which would lose what was
/// written; closing with changes asks first.
struct TemplateWindow {
    /// `None` makes a new one.
    template: Option<TemplateSummary>,
    page: TemplatesPage,
    on_close: Rc<dyn Fn(&mut App)>,
}

/// Dropped with the window: it lives as long as a frame draws it.
#[derive(Default)]
struct WindowState {
    name: String,
    /// What the editor starts from. `None` until the host has read it.
    body: Option<Vec<ContextItem>>,
    /// The messages as the window opened, to tell whether closing loses anything.
    was: Vec<ContextItem>,
    /// The conversation's own messages, shown in place of the editor while they are to be the template's.
    taken: Option<Vec<ContextItem>>,
    /// Starts the editor again, on `body`, when it comes back.
    round: u32,
    asked: bool,
    focus: bool,
    saving: bool,
    asking_to_discard: bool,
}

impl TemplateWindow {
    fn changed(&self, state: &Local<WindowState>, editor: &Local<EditorState>) -> bool {
        let was_name = self.template.as_ref().map_or("", |template| template.name.as_str());
        let written = editor.with(|e| e.writing() || e.body().is_some_and(|body| state.with(|s| body != s.was.as_slice())));
        state.with(|s| s.name.trim() != was_name || s.taken.is_some() || written)
    }

    fn save(&self, app: &mut App, state: &Local<WindowState>, editor: &Local<EditorState>) {
        if state.with(|s| s.saving) {
            return;
        }
        let (name, taken) = state.with(|s| (s.name.trim().to_owned(), s.taken.is_some()));
        let body = editor.with(|e| if e.writing() { None } else { Some(e.body().unwrap_or_default().to_vec()) });
        let complaint = match &body {
            _ if name.is_empty() => Some(t("名称不能为空。", "A name is required.")),
            _ if taken => None,
            None => Some(t("有一条消息还没写完，先保存或取消它。", "A message is still being written. Save or cancel it first.")),
            Some(body) if body.is_empty() => Some(t("模板至少要保留一条消息。", "A template must keep at least one message.")),
            Some(_) => None,
        };
        if let Some(complaint) = complaint {
            return fail(complaint);
        }
        state.update(|s| s.saving = true);
        let (st, close) = (state.clone(), self.on_close.clone());
        let id = self.template.as_ref().map_or_else(String::new, |template| template.id.clone());
        let body = if taken { TemplateBody::ActiveConversation } else { TemplateBody::Written(body.unwrap_or_default()) };
        (self.page.handlers.on_save)(app, id, name, body, Box::new(move |app, result| match result {
            Ok(_) => close(app),
            Err(reason) => {
                st.update(|s| s.saving = false);
                fail(reason);
            }
        }));
    }

    fn view(self, app: &mut App) -> E {
        let this = Rc::new(self);
        let scope = this.template.as_ref().map_or_else(|| "new".to_owned(), |template| template.id.clone());
        let state = use_state(("template-window", scope.as_str()), || match &this.template {
            None => WindowState { body: Some(Vec::new()), focus: true, ..WindowState::default() },
            Some(template) => WindowState { name: template.name.clone(), ..WindowState::default() },
        });
        // Read once, when it opens: what is written here is not lost to a later answer.
        if !state.with(|s| s.asked || s.body.is_some()) {
            state.borrow_mut().asked = true;
            let st = state.clone();
            (this.page.on_read)(app, scope.clone(), Box::new(move |_, result| {
                let body = result.unwrap_or_else(|reason| {
                    fail(reason);
                    Vec::new()
                });
                st.update(|s| {
                    s.was = body.clone();
                    s.body = Some(body);
                });
            }));
        }
        // It comes up with its messages in it.
        let Some(body) = state.with(|s| s.body.clone()) else { return div() };
        if std::mem::take(&mut state.borrow_mut().focus) {
            focus_request(("field", name_key(&scope)));
        }
        let (name, taken, round, saving, asking) = state.with(|s| (s.name.clone(), s.taken.clone(), s.round, s.saving, s.asking_to_discard));
        let editor_key = format!("window:{scope}:{round}");
        let editor = editor_state(&editor_key);

        let (st_name, th_enter, st_enter, ed_enter) = (state.clone(), this.clone(), state.clone(), editor.clone());
        let name_field = field(name_key(&scope), name)
            .placeholder(t("例如：代码评审", "e.g. Code review"))
            .on_change(move |_, v| st_name.update(|s| {
                s.name = v;
                s.asking_to_discard = false;
            }))
            .on_submit(move |app, _| th_enter.save(app, &st_enter, &ed_enter))
            .build()
            .aria_label(t("名称", "Name"));
        // A new template can be the conversation as it stands. The host copies it, so nothing here is written by hand and nothing is lost of it.
        let take = (this.template.is_none() && this.page.has_messages).then(|| {
            let (st, ed, current) = (state.clone(), editor.clone(), this.page.handlers.current.clone());
            let box_ = check_row(window_key(&scope, "take"), taken.is_some(), t("用当前对话的消息", "Use this conversation's messages"), move |app: &mut App| {
                let messages = st.with(|s| s.taken.is_none()).then(|| current(app));
                st.update(|s| {
                    // What was written so far is kept for when the box is cleared again.
                    if messages.is_some() {
                        s.body = Some(ed.with(|e| e.body().unwrap_or_default().to_vec()));
                    } else {
                        s.round += 1;
                    }
                    s.taken = messages;
                });
            });
            sheet_under(box_)
        });
        let head = col().gap(6.0).px(SHEET_X).py(12.0).shrink0().child(sheet_item(t("名称", "Name"), name_field)).child(take);

        let (key, contexts, editable) = match taken {
            Some(taken) => (format!("window:{scope}:taken"), taken, false),
            None => (editor_key, body, true),
        };
        let messages = TemplateEditor {
            key,
            template_id: this.template.as_ref().map_or_else(String::new, |template| template.id.clone()),
            contexts: Some(contexts),
            tools: this.page.tools.clone(),
            enabled_tools: this.page.enabled_tools.clone(),
            editable,
            image_input_supported: this.page.image_input_supported,
            autosave: false,
            // (saved with the name, by the window's own button)
            on_save: None,
            on_enable_tools: None,
        }
        .view(app);

        let close: Rc<dyn Fn(&mut App)> = {
            let (th, st, ed) = (this.clone(), state.clone(), editor.clone());
            Rc::new(move |app: &mut App| {
                if st.with(|s| s.saving) {
                    return;
                }
                if th.changed(&st, &ed) {
                    st.update(|s| s.asking_to_discard = true);
                } else {
                    (th.on_close)(app);
                }
            })
        };
        let foot = if asking {
            let (keep, discard) = (state.clone(), this.on_close.clone());
            vec![
                btn(window_key(&scope, "keep"), Look::Standard, t("继续编辑", "Keep editing")).on_click(move |_| keep.update(|s| s.asking_to_discard = false)),
                btn(window_key(&scope, "discard"), Look::Danger, t("放弃", "Discard")).on_click(move |app: &mut App| discard(app)),
            ]
        } else {
            let (cancel, th, st, ed) = (close.clone(), this.clone(), state.clone(), editor);
            vec![
                btn(window_key(&scope, "cancel"), Look::Standard, t("取消", "Cancel")).on_click(move |app: &mut App| cancel(app)),
                btn(window_key(&scope, "save"), Look::Accent, t("保存", "Save")).disabled(saving).on_click(move |app: &mut App| th.save(app, &st, &ed)),
            ]
        };
        let title = match &this.template {
            Some(template) => tf("编辑 {name}", "Edit {name}", &[("name", &template.name)]),
            None => t("新建对话模板", "New conversation template").to_owned(),
        };
        conv_sheet(("template-window", scope.as_str()), 760.0, title, close)
            .leaves(false)
            .filled(680.0)
            .child([head, sheet_line(), messages])
            .foot_start(asking.then(|| label(t("有未保存的修改，要放弃吗？", "There are unsaved changes. Discard them?"))))
            .foot(foot)
            .build()
    }
}
