//! The small pieces every page of the pane draws with: `Common.tsx`'s `Field`, `IconButton` and `ConfirmDeleteButton`, the cache tone,
//! `DocsLink.tsx`, `SettingsLayout.tsx`, `SettingsPageHeading.tsx` and `PopoverMenu.tsx`'s select shape.

use std::cell::{Cell, RefCell};
use std::hash::Hash;

use agent_client::prelude::*;

use crate::lock::{lock_hint, LockTone};

/// There is no DOM to ask what a frame said, so scripted tests read what the views handed to the text layer.
pub mod probe {
    use super::*;

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    pub fn enable() {
        ON.with(|on| on.set(true));
    }

    pub fn clear() {
        LOG.with(|l| l.borrow_mut().clear());
    }

    /// Everything said since the last `clear`.
    pub fn said() -> Vec<String> {
        LOG.with(|l| l.borrow().clone())
    }

    pub fn say(s: &str) {
        if ON.with(Cell::get) {
            LOG.with(|l| l.borrow_mut().push(s.to_owned()));
        }
    }
}

pub use probe::say;

/// Plain text, as the page's type ramp draws most of it.
pub fn label(s: impl Into<Arc<str>>) -> E {
    let s: Arc<str> = s.into();
    say(&s);
    text(s).ty(BODY_SMALL)
}

pub fn small(s: impl Into<Arc<str>>) -> E {
    let s: Arc<str> = s.into();
    say(&s);
    text(s).ty(FINE).color(theme().text_tertiary)
}

pub fn strong(s: impl Into<Arc<str>>) -> E {
    let s: Arc<str> = s.into();
    say(&s);
    text(s).ty(BODY_SMALL_STRONG)
}

/// What a reader says for an element, which tests can read as well. Nothing is drawn for it.
pub trait Tip {
    fn tip(self, s: impl Into<Arc<str>>) -> Self;
}

impl Tip for E {
    fn tip(self, s: impl Into<Arc<str>>) -> Self {
        let s: Arc<str> = s.into();
        say(&s);
        self.tooltip(s)
    }
}

/// Upstream's `IconButton`. The label is its name to a reader, and the row's actions are told apart by it.
pub fn icon_btn(key: impl Hash, name: &'static str, tip: impl Into<Arc<str>>) -> E {
    let tip: Arc<str> = tip.into();
    say(&tip);
    icon_button::<App>(name, tip).size(24.0, 24.0).radius(5.0).key(key)
}

/// Says that something failed: over the foot of the window, for a while ([`toast_error`]). No page has room for an error.
pub fn fail(words: impl Into<Arc<str>>) {
    let words: Arc<str> = words.into();
    say(&words);
    toast_error(words);
}

/// A row of a form: its name and its control. Standing advice is in the name's tooltip, and so is what is wrong, the name in red then.
pub fn field_block(title: impl Into<Arc<str>>, control: E, hint: Option<Hint>) -> E {
    let title: Arc<str> = title.into();
    say(&title);
    let wrong = hint.as_ref().is_some_and(|h| h.error);
    let name = row().w(SHEET_NAME_W).min_h(32.0).items_center().shrink0().child(text(title).ty(BODY_SMALL).color(if wrong { theme().critical } else { theme().text_secondary }));
    let name = match hint {
        Some(h) if !h.text.is_empty() => {
            if wrong {
                say(&h.text);
            }
            name.tip(h.text)
        }
        _ => name,
    };
    row().w_full().gap(12.0).items_start().child(name).child(col().flex1().min_w(0.0).min_h(32.0).justify_center().child(control))
}

/// What is said of a field, in the tooltip of its name: standing advice, or a complaint.
#[derive(Clone, Default)]
pub struct Hint {
    pub text: String,
    pub error: bool,
}

impl Hint {
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into(), error: false }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self { text: text.into(), error: true }
    }
}

/// Opens an address in the system browser.
pub fn open_url(app: &mut App, url: String) {
    app.invoke_logged("open_external_url", json!({ "url": url }));
}

/// How high an item is whose control is no higher than a button, and the room over and under what is in it.
const SETTING_ROW_H: f32 = 44.0;
const SETTING_ROW_PAD: f32 = 6.0;
/// How long a row that a search led to stays lit.
const FLASH: std::time::Duration = std::time::Duration::from_millis(1_600);

thread_local! {
    /// The row a search result led to, and until when it is lit. A row knows itself by its key, so whichever page draws it lights it.
    static FLASHING: Cell<Option<(u64, std::time::Instant)>> = const { Cell::new(None) };
}

/// Lights the row keyed `key` for a moment, so the eye lands on what a search result led to.
pub fn flash(app: &mut App, key: impl Hash) {
    flash_id(app, hash_key(key));
}

/// [`flash`] for a key already hashed, as `hash_key` of what the row was keyed with.
pub fn flash_id(app: &mut App, id: u64) {
    FLASHING.with(|f| f.set(Some((id, std::time::Instant::now() + FLASH))));
    app.set_timer(FLASH + std::time::Duration::from_millis(50), |_| repaint());
    repaint();
}

/// Whether the row keyed `key` is the one lit by [`flash`].
pub fn flashing(key: impl Hash) -> bool {
    let id = hash_key(key);
    FLASHING.with(|f| f.get().is_some_and(|(lit, until)| lit == id && std::time::Instant::now() < until))
}

/// One item of a settings page: what it is on the left, its control on the right. Every item has this shape, so a page's
/// items sit alike whatever they control. The title is as high up whether the control is beside it, higher than it, or, where there is no
/// room beside it, on a line of its own below.
pub fn setting_row(key: impl Hash, lead: E, control: E) -> E {
    let lit = flashing(&key);
    // (the title's line in the middle of a row that is one line high)
    let lead = lead.pt((SETTING_ROW_H - SETTING_ROW_PAD * 2.0 - BODY_SMALL.line) * 0.5).self_start().flex_grow(1.0).min_w(0.0);
    row().key(key).wrap().items_center().justify_end().gap_x(9.0).gap_y(6.0).min_h(SETTING_ROW_H).py(SETTING_ROW_PAD).px(4.0).when(lit, |e| e.bg(theme().selection)).child(lead).child(control.min_w(0.0))
}

/// Rows under each other, a hairline that fades between two.
pub fn lined(rows: impl IntoIterator<Item = E>) -> E {
    col().min_w(0.0).children(rows.into_iter().enumerate().map(|(i, r)| if i > 0 { r.border_top_faded(theme().divider) } else { r }))
}

/// A title, for [`setting_row`]; what it does is in its tooltip.
pub fn setting_lead(title: impl Into<Arc<str>>, hint: Hint) -> E {
    let title = if hint.error { name(title).color(theme().critical) } else { name(title) };
    row().items_center().child(if hint.text.is_empty() { title } else { title.tip(hint.text) })
}

/// What a row sets.
pub fn name(title: impl Into<Arc<str>>) -> E {
    let title: Arc<str> = title.into();
    say(&title);
    text(title).ty(BODY_SMALL)
}

/// A title with the lock beside it when the warm cache holds what the row controls.
pub fn titled(title: impl Into<Arc<str>>, tone: Option<LockTone>) -> E {
    row().items_center().gap(6.0).min_w(0.0).child(name(title)).child(lock_mark(tone))
}

/// The small lock a control the warm cache holds carries beside its name, its meaning in the tip. It never stands in for the control's own
/// colours, so on and off read the same whether the cache is warm or cold; what a change costs is said once, in the pane's banner.
pub fn lock_mark(tone: Option<LockTone>) -> Option<E> {
    tone.map(|tone| {
        say("cache-lock");
        icon("Lock", 11.0).color(theme().cache_warm).shrink0().tip(lock_hint(tone))
    })
}

/// What a check box shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    On,
    Off,
    /// Some of a group on.
    Mixed,
}

/// A check box that only shows a state: the row around it takes the click and carries the role.
pub fn check_glyph(state: Check) -> E {
    let t_ = theme();
    say(match state {
        Check::On => "checkbox:on",
        Check::Off => "checkbox:off",
        Check::Mixed => "checkbox:mixed",
    });
    let base = row().center().size(15.0, 15.0).radius(3.5).shrink0().pass_through();
    match state {
        Check::On => base.bg(t_.accent).child(icon("Check", 11.0).color(t_.text_on_accent)),
        Check::Mixed => base.bg(t_.accent).child(icon("Minus", 11.0).color(t_.text_on_accent)),
        Check::Off => base.border(t_.control_strong_stroke),
    }
}

/// A radio dot that only shows a state, for a list where one entry at most is picked.
pub fn radio_glyph(on: bool) -> E {
    let t_ = theme();
    say(if on { "radio:on" } else { "radio:off" });
    row().center().size(15.0, 15.0).radius(7.5).shrink0().pass_through().border(if on { t_.accent } else { t_.control_strong_stroke }).when(on, |e| e.child(div().size(7.0, 7.0).radius(3.5).bg(t_.accent)))
}

/// A heading inside a page, over the rows of one part of it.
pub fn section_heading(text_: &str) -> E {
    say(text_);
    col().px(4.0).pt(18.0).pb(2.0).min_w(0.0).child(text(text_.to_owned()).ty(CAPTION_STRONG).color(theme().text_secondary).role(Role::Heading).aria_level(3))
}

/// One choice of a [`segmented`] group.
pub struct Segment<V> {
    pub id: &'static str,
    pub value: V,
    pub label: &'static str,
    /// What choosing it means, to a reader.
    pub tip: Arc<str>,
}

/// Buttons side by side, exactly one of them chosen. Each is keyed `(key.0, key.1, id)`. A lock tone is said on the group; the lock itself
/// goes beside the row's title.
pub fn segmented<V: Copy + PartialEq + 'static>(key: (&'static str, &str), options: Vec<Segment<V>>, selected: V, tone: Option<LockTone>, on_select: Rc<dyn Fn(&mut App, V)>) -> E {
    let t_ = theme();
    let mut group = row().p(2.0).gap(2.0).radius(CONTROL_RADIUS + 2.0).bg(t_.subtle_hover).role(Role::RadioGroup);
    if let Some(tone) = tone {
        group = group.tip(lock_hint(tone));
    }
    for option in options {
        let active = option.value == selected;
        let (value, f) = (option.value, on_select.clone());
        say(option.label);
        group = group.child(
            row()
                .key((key.0, key.1, option.id))
                .h(24.0)
                .px(9.0)
                .grow()
                .center()
                .radius(CONTROL_RADIUS)
                .slides_in((key.0, key.1, "chosen"))
                .when(active, |e| e.bg(t_.control_fill).border(t_.control_stroke))
                .when(!active, |e| e.hover_bg(t_.subtle_pressed))
                .tip(option.tip)
                .role(Role::RadioButton)
                .aria_checked(active)
                .on_click(move |app: &mut App| {
                    if !active {
                        f(app, value);
                    }
                })
                .child(text(option.label).ty(if active { CAPTION_STRONG } else { CAPTION }).color(if active { t_.text_primary } else { t_.text_secondary }).nowrap()),
        );
    }
    group
}

/// `LockableSwitchRow`: a title and a line saying what the switch does. A switch the warm cache holds carries the lock beside its title. A row held for a reason of its own says that reason under the line.
pub struct SwitchRow {
    pub key: String,
    pub title: String,
    pub description: String,
    pub checked: bool,
    /// The switch's name, which says its state.
    pub label: String,
    pub tone: Option<LockTone>,
    pub disabled: bool,
    pub disabled_note: Option<String>,
    /// Drawn just before the switch, for what the switch turns on.
    pub control: Option<E>,
    pub on_change: Rc<dyn Fn(&mut App, bool)>,
}

impl SwitchRow {
    pub fn view(self) -> E {
        let t_ = theme();
        let shown_tone = if self.disabled { None } else { self.tone };
        let note = if self.disabled { self.disabled_note } else { None };
        let checked = self.checked;
        let on_change = self.on_change;
        say(&self.label);
        let name: Arc<str> = Arc::from(self.label.as_str());
        let toggle = move |app: &mut App| on_change(app, !checked);
        let tip = match shown_tone {
            Some(tone) => format!("{}\n{}", self.label, lock_hint(tone)),
            None => self.label,
        };
        let sw = switch(checked, toggle).key(("switch", self.key.as_str())).tip(tip).aria_label(name).disabled(self.disabled).shrink0();
        let lead = col()
            .gap(1.0)
            .child(row().child(titled(self.title, shown_tone).tip(self.description)))
            .child(note.map(|n| small(n).color(t_.text_secondary)));
        let controls = row().items_center().gap(9.0).child(self.control).child(sw);
        setting_row(("switch-row", self.key.as_str()), lead, controls).when(self.disabled, |e| e.opacity(0.6))
    }
}

/// A trigger with a menu under it, for every select on these pages. It is not the shared `select` because a trigger may say what no row
/// says ("Repair search provider", a dead model binding), carry a lock, read as an error, and a row may open a second step.
pub struct SelectBox {
    pub key: String,
    pub trigger: String,
    /// Said small beside the value: the native tool version.
    pub note: Option<String>,
    pub tone: Option<LockTone>,
    pub error: bool,
    pub disabled: bool,
    pub rows: Vec<SelectRow>,
    pub empty_label: Option<String>,
}

pub struct SelectRow {
    pub id: String,
    pub label: String,
    pub description: Option<String>,
    pub checked: bool,
    pub hint: Option<String>,
    pub on_select: Option<Rc<dyn Fn(&mut App)>>,
    /// The second step this row opens into.
    pub children: Vec<SelectRow>,
}

impl SelectRow {
    pub fn new(id: impl Into<String>, label: impl Into<String>, on_select: impl Fn(&mut App) + 'static) -> Self {
        Self { id: id.into(), label: label.into(), description: None, checked: false, hint: None, on_select: Some(Rc::new(on_select)), children: Vec::new() }
    }

    pub fn checked(mut self, on: bool) -> Self {
        self.checked = on;
        self
    }
}

fn select_rows(key: &str, depth: usize, rows: Vec<SelectRow>, close_all: Rc<dyn Fn(&mut App)>) -> E {
    let t_ = theme();
    let mut panel = flyout_panel::<App>().min_w(180.0).max_w(420.0).p(4.0).max_h(320.0).scroll_y().key(("select-panel", key, depth)).role(Role::Menu);
    let open_sub = use_state(("select-sub", key, depth), || None::<String>);
    for r in rows {
        say(&r.label);
        let row_key = ("select-row", key.to_owned(), r.id.clone());
        let mut el = row().key(row_key.clone()).items_center().gap(8.0).min_h(30.0).px(8.0).radius(CONTROL_RADIUS).shrink0().hover_bg(t_.subtle_hover).press_bg(t_.subtle_pressed);
        el = if r.children.is_empty() { el.role(Role::MenuItemRadio).aria_checked(r.checked) } else { el.role(Role::MenuItem).aria_haspopup(HasPopup::Menu).aria_expanded(open_sub.with(|v| v.as_deref() == Some(r.id.as_str()))) };
        if r.children.is_empty() {
            if let Some(f) = r.on_select.clone() {
                let close = close_all.clone();
                el = el.on_click(move |app: &mut App| {
                    close(app);
                    f(app);
                });
            }
        } else {
            let id = r.id.clone();
            let sub = open_sub.clone();
            el = el.on_click(move |_| sub.update(|v| *v = if v.as_deref() == Some(id.as_str()) { None } else { Some(id.clone()) }));
        }
        el = el.child(
            col()
                .flex1()
                .min_w(0.0)
                .py(4.0)
                .child(text(r.label).ty(BODY_SMALL).color(t_.text_primary).ellipsis())
                .child(r.description.map(|d| {
                    say(&d);
                    text(d).ty(FINE).color(t_.text_tertiary).ellipsis()
                })),
        );
        if let Some(h) = r.hint {
            say(&h);
            el = el.child(text(h).ty(FINE).color(t_.text_tertiary).nowrap().ml(16.0));
        }
        if r.checked {
            el = el.child(icon("Check", 12.0).color(t_.accent));
        }
        if !r.children.is_empty() {
            el = el.child(icon("ChevronRight", 12.0).color(t_.text_tertiary));
            if open_sub.with(|v| v.as_deref() == Some(r.id.as_str())) {
                let sub = open_sub.clone();
                let inner = select_rows(&format!("{key}/{}", r.id), depth + 1, r.children, close_all.clone());
                el = el.child(inner.popover(row_key, Side::Right, Align::Start, 4.0, move |_| sub.set(None)));
            }
        }
        panel = panel.child(el);
    }
    panel
}

impl SelectBox {
    pub fn new(key: impl Into<String>, trigger: impl Into<String>, rows: Vec<SelectRow>) -> Self {
        Self { key: key.into(), trigger: trigger.into(), note: None, tone: None, error: false, disabled: false, rows, empty_label: None }
    }

    pub fn view(self) -> E {
        let t_ = theme();
        let open = use_state(("select-box", self.key.as_str()), || false);
        let is_open = open.get();
        let anchor = ("select-box-anchor", self.key.clone());
        let toggle = open.clone();
        say(&self.trigger);
        if let Some(n) = &self.note {
            say(n);
        }
        // A closed menu still says its rows to the tests' reader, as an option list in the DOM would.
        for r in &self.rows {
            say(&format!("option:{}", r.label));
            for c in &r.children {
                say(&format!("option:{}", c.label));
            }
        }
        let mut trigger = row()
            .key(anchor.clone())
            .items_center()
            .justify_between()
            .gap(8.0)
            .min_h(30.0)
            .min_w(0.0)
            .px(10.0)
            .radius(CONTROL_RADIUS)
            .bg(t_.control_fill)
            .hover_bg(t_.control_fill_hover)
            .choice_box(is_open && !self.disabled)
            .when(self.error, |e| e.hairline(t_.critical))
            .disabled(self.disabled)
            .when(self.disabled, |e| e.opacity(0.6))
            .role(Role::ComboBox)
            .aria_haspopup(HasPopup::Menu)
            .aria_expanded(is_open && !self.disabled)
            .aria_invalid(self.error)
            .on_click(move |_| toggle.update(|v| *v = !*v))
            .child(text(self.trigger).ty(BODY_SMALL).ellipsis().flex1())
            .child(self.note.map(|n| text(n).ty(FINE).color(t_.text_tertiary).nowrap()))
            .child(lock_mark(self.tone))
            .child(icon("ChevronDown", 12.0).color(t_.text_secondary));
        if is_open && !self.disabled {
            let closer = open.clone();
            let close: Rc<dyn Fn(&mut App)> = Rc::new(move |_| closer.set(false));
            let dismiss = open.clone();
            let panel = if self.rows.is_empty() {
                let empty = self.empty_label.unwrap_or_default();
                flyout_panel::<App>().p(8.0).child(small(empty))
            } else {
                select_rows(&self.key, 0, self.rows, close)
            };
            trigger = trigger.child(panel.popover(anchor, Side::Below, Align::Start, 4.0, move |_| dismiss.set(false)));
        }
        trigger
    }
}

/// Two clicks to delete: the first arms it and says so, a press elsewhere or Escape disarms it. Rows that are themselves clickable sit under
/// this button, so arming one is not a request to open what is being deleted.
pub fn confirm_delete_button(key: impl Hash, disabled: bool, label_text: String, confirm_label: String, on_delete: Rc<dyn Fn(&mut App)>) -> E {
    let t_ = theme();
    let key = hash_key(key);
    let armed = use_state(("confirm-delete", key), || false);
    let is_armed = armed.get();
    // What the armed button says it will do, rather than the "Confirm" it shows.
    let current: Arc<str> = Arc::from(if is_armed { confirm_label } else { label_text });
    say(&current);
    let arm = armed.clone();
    let disarm = armed.clone();
    let base = if is_armed {
        let word = t("确认", "Confirm");
        say(word);
        row().items_center().justify_center().h(24.0).px(6.0).radius(5.0).bg(t_.critical_bg).child(text(word).ty(FINE_STRONG).color(t_.critical))
    } else {
        row().center().size(24.0, 24.0).radius(5.0).hover_bg(t_.critical_bg).child(icon("Trash2", 13.0).color(t_.text_secondary))
    };
    let disarm_on_key = armed.clone();
    base.key(key)
        .shrink0()
        .tooltip(current.clone())
        .role(Role::Button)
        .aria_label(current)
        .disabled(disabled)
        .when(disabled, |e| e.opacity(0.5))
        .focusable()
        .on_key(move |_, press| {
            if press.key == Key::Escape && disarm_on_key.get() {
                disarm_on_key.set(false);
                return true;
            }
            false
        })
        .on_hover_change(move |_, hovering| {
            // A pointer that leaves has moved on; the blur upstream relies on has no separate moment here.
            if !hovering {
                disarm.set(false);
            }
        })
        .on_click(move |app: &mut App| {
            if !arm.get() {
                arm.set(true);
                return;
            }
            arm.set(false);
            on_delete(app);
        })
}

/// One entry of a rail: `SettingsNavigationItem`.
pub struct NavItem<V> {
    pub id: V,
    pub icon: &'static str,
    pub label: String,
    /// Trailed after the label. A zero says "nothing selected" as clearly as a number says how many, so only `None` draws nothing.
    pub count: Option<usize>,
    /// The group the entry is listed under. A heading is drawn where the group changes; `None` lists it with no heading.
    pub section: Option<&'static str>,
}

/// Which of the rails a list of pages is drawn as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavStyle {
    /// The side pane's own: 150 px, and it stays a column however narrow the window is.
    Pane,
    /// `SettingsNavigation`, under the window's name: 190 px, 154 at `max-width: 860px`, and a strip across the top at 720.
    Window,
}

/// `.settings-layout` at `max-width: 720px`: a settings window's rail becomes a strip across the top.
pub fn window_strip() -> bool {
    window_size().0 <= 720.0
}

/// The rail down a window's left edge and the side pane's compact one. `header` goes under the title, above the entries: the pane's search.
pub fn settings_nav<V: Copy + PartialEq + std::hash::Hash + 'static>(scope: &str, label: &str, items: Vec<NavItem<V>>, view: Option<V>, style: NavStyle, title: Option<String>, header: Option<E>, on_select: Rc<dyn Fn(&mut App, V)>, footer: Option<E>) -> E {
    let t_ = theme();
    let window = style == NavStyle::Window;
    let strip = window && window_strip();
    let (item_h, icon_size, gap, item_px) = match style {
        NavStyle::Pane => (30.0, 14.0, 6.0, 7.0),
        NavStyle::Window => (36.0, 16.0, 8.0, 9.0),
    };
    let mut rows = Vec::new();
    let mut last_section: Option<&'static str> = None;
    for item in items {
        // A strip has no room for headings: its entries simply run on.
        if !strip && item.section.is_some() && item.section != last_section {
            let heading = item.section.unwrap_or_default();
            say(heading);
            rows.push(text(heading.to_owned()).ty(FINE).color(t_.text_tertiary).pt(if rows.is_empty() { 2.0 } else { 9.0 }).pb(2.0).px(item_px).nowrap().ellipsis().shrink0().aria_hidden(true));
        }
        last_section = item.section;
        let active = Some(item.id) == view;
        let f = on_select.clone();
        let id = item.id;
        say(&item.label);
        if let Some(count) = item.count {
            say(&format!("{} {count}", item.label));
        }
        let name = text(item.label).ty(match (window, active) {
            (true, true) => BODY_SMALL_STRONG,
            (true, false) => BODY_SMALL,
            (false, _) => CAPTION,
        }).color(if active { t_.text_primary } else { t_.text_secondary });
        rows.push(
            row()
                .key(("nav", scope, id))
                .items_center()
                .gap(gap)
                .h(item_h)
                .px(item_px)
                .radius(if window { 7.0 } else { 6.0 })
                .shrink0()
                .at_once()
                .when(active, |e| e.bg(t_.subtle_pressed).aria_current(AriaCurrent::True))
                .hover_bg(t_.subtle_hover)
                .on_click(move |app: &mut App| f(app, id))
                .child(icon(item.icon, icon_size).color(if active { t_.text_primary } else { t_.text_secondary }))
                .child(if strip { name.nowrap() } else { name.ellipsis().flex1() })
                .child(item.count.map(|c| text(c.to_string()).ty(FINE).color(t_.text_tertiary).nowrap())),
        );
    }
    let name = title.map(|ti| {
        say(&ti);
        text(ti).ty(BODY_SMALL_STRONG).role(Role::Heading).aria_level(2)
    });
    if strip {
        // It scrolls sideways and ends short of the close button, with its foot pinned at the end so a long strip does not scroll the save out of reach.
        let strip = row().items_center().gap(2.0).min_h(36.0).role(Role::Navigation).aria_label(label).child(name.map(|n| row().px(9.0).items_center().child(n.nowrap()))).children(rows);
        return row().items_center().min_h(48.0).mr(48.0).py(6.0).px(9.0).child(sideways(("settings-strip", scope), strip)).child(header.map(|h| row().shrink0().pl(9.0).w(180.0).child(h))).child(footer.map(|f| row().ml_auto().shrink0().pl(9.0).gap(6.0).items_center().child(f)));
    }
    let width = match style {
        NavStyle::Pane => 150.0,
        NavStyle::Window if window_size().0 <= 860.0 => 154.0,
        NavStyle::Window => 190.0,
    };
    let list = col().flex1().min_h(0.0).gap(2.0).scroll_y().key(("settings-nav-list", scope)).children(rows);
    let frame = if window { col().pb(11.0).px(9.0).gap(2.0).bg(t_.card_secondary).radii([SHEET_CORNER, 0.0, 0.0, SHEET_CORNER]) } else { col().py(9.0).px(7.0).gap(8.0) };
    frame
        .w(width)
        .shrink0()
        .min_h(0.0)
        .border_right(t_.divider)
        .role(Role::Navigation)
        .aria_label(label)
        .child(name.map(|n| row().h(48.0).px(9.0).items_center().shrink0().child(n.ellipsis().flex1())))
        .child(header.map(|h| col().shrink0().pb(if window { 6.0 } else { 0.0 }).child(h)))
        .child(list)
        .child(footer.map(|f| col().pt(if window { 9.0 } else { 8.0 }).gap(6.0).border_top_faded(t_.divider).shrink0().child(f)))
}

/// `settings-nav__action` and the pane's own text button: what belongs to a whole window, at the foot of its rail.
pub fn nav_action(button: E, window: bool) -> E {
    button.h(if window { 32.0 } else { 28.0 }).when(!(window && window_strip()), |e| e.w_full())
}

/// The page of a settings window, on the right of its rail, which names it: its way in at the top right, beside the
/// window's way out, then what it holds. The whole page scrolls unless it is a timeline, which brings its own scroller and
/// gets the body flush.
pub fn window_page(key: impl Hash, action: Option<E>, body: E, flush: bool) -> E {
    let strip = window_strip();
    // (clear of the window's way out, which is in that corner)
    let head = (!strip || action.is_some()).then(|| row().h(48.0).pr(if strip { 0.0 } else { 34.0 }).items_center().justify_end().shrink0().child(action.map(|a| a.shrink0())));
    let page = col().flex1().min_h(0.0).min_w(0.0).pt(if strip { 12.0 } else { 0.0 }).px(22.0).child(head);
    if flush {
        page.child(col().flex1().min_h(0.0).min_w(0.0).child(body))
    } else {
        page.key(key).scroll_y().pb(30.0).child(body)
    }
}

/// A settings window's frame: `Dialog sidebar`, a rail on the left, the page on the right, the close button at its corner. `stacked` lays a strip of a rail over the page instead.
pub fn settings_window(key: impl Hash, title: &str, width: f32, dismissible: bool, stacked: bool, on_close: Rc<dyn Fn(&mut App)>, nav: E, page: E) -> E {
    let t_ = theme();
    let (w, h) = window_size();
    let key = hash_key(key);
    // `.modal-backdrop`'s padding, 8 px at `max-width: 720px`.
    let width = width.min(w - if window_strip() { 16.0 } else { 48.0 }).max(320.0);
    let height = (h - 48.0).clamp(240.0, 760.0);
    let backdrop: Option<Handler<App>> = if dismissible {
        let f = on_close.clone();
        Some(Rc::new(move |app: &mut App| f(app)))
    } else {
        None
    };
    let close = on_close;
    let frame = if stacked { col() } else { row() };
    let body = frame
        .key(("settings-window", key))
        .h(height)
        .min_w(0.0)
        .child(nav)
        .child(col().flex1().min_w(0.0).min_h(0.0).when(stacked, |e| e.border_top(t_.divider)).child(page))
        .child(
            icon_button::<App>("X", t("关闭", "Close"))
                .key(("settings-window-close", key))
                .absolute()
                .top(8.0)
                .right(12.0)
                .on_click(move |app: &mut App| close(app)),
        );
    dialog(width, body, backdrop).aria_label(title)
}

/// A dialog of this crate's: the page's own, what it says in words tests can read.
pub fn conv_sheet(key: impl Hash, width: f32, title: impl Into<Arc<str>>, on_close: Rc<dyn Fn(&mut App)>) -> Sheet<App> {
    let title: Arc<str> = title.into();
    say(&title);
    agent_ui_common::sheet::sheet(key, width, title, move |app: &mut App| on_close(app))
}

/// A button whose label tests can read.
pub fn btn(key: impl Hash, look: Look, label_text: impl Into<Arc<str>>) -> E {
    let s: Arc<str> = label_text.into();
    say(&s);
    let el: E = match look {
        Look::Standard => button(s),
        Look::Accent => accent_button(s),
        Look::Subtle => subtle_button(s),
        Look::Danger => danger_button(s),
    };
    el.key(key)
}

#[derive(Clone, Copy)]
pub enum Look {
    Standard,
    Accent,
    Subtle,
    Danger,
}

/// A labelled checkbox row: `.confirm-check`. The label takes the click as well, as a `<label>` does.
pub fn check_row(key: impl Hash, on: bool, label_text: &str, on_toggle: impl Fn(&mut App) + 'static) -> E {
    say(label_text);
    say(if on { "checkbox:on" } else { "checkbox:off" });
    // The row is the control, a `<label>` and its box being one stop: the box only shows its state.
    row()
        .key(key)
        .items_center()
        .gap(8.0)
        .role(Role::CheckBox)
        .aria_checked(on)
        .on_click(on_toggle)
        .child(checkbox(on, |_: &mut App| {}).inert().aria_hidden(true))
        .child(text(label_text.to_owned()).ty(BODY_SMALL))
}

/// A one-line search field over a list: every keystroke lands in `query`, and a non-empty one can be cleared with one press.
pub fn search_box<K: Hash + Clone + 'static>(key: K, query: &Local<String>, placeholder: &str) -> E {
    let t_ = theme();
    let clear_key = hash_key(("search-clear", key.clone()));
    let value = query.get();
    let (write, clear) = (query.clone(), query.clone());
    say(placeholder);
    row()
        .items_center()
        .gap(6.0)
        .flex1()
        .min_w(0.0)
        .h(32.0)
        .px(10.0)
        .bg(t_.control_fill)
        .field_box(false)
        .child(icon("Search", 13.0).color(t_.text_tertiary))
        // One line tall rather than a field's own 30, which would sit its text at the top of this box.
        .child(field(key, value.clone()).placeholder(placeholder.to_owned()).bare().on_change(move |_, v| write.set(v)).build().flex1().min_w(0.0).h(18.0).aria_label(placeholder.to_owned()))
        .child((!value.is_empty()).then(|| icon_button::<App>("X", t("清除搜索", "Clear search")).size(18.0, 18.0).radius(4.0).key(clear_key).on_click(move |_| clear.set(String::new()))))
}

/// One entry of a row's ⋯ menu.
pub struct RowAction {
    pub id: &'static str,
    pub label: String,
    pub icon: &'static str,
    pub disabled: bool,
    /// Why it is disabled, or what it does where the label is short.
    pub note: Option<String>,
    pub on_select: Rc<dyn Fn(&mut App)>,
}

impl RowAction {
    pub fn new(id: &'static str, label: impl Into<String>, icon: &'static str, on_select: impl Fn(&mut App) + 'static) -> Self {
        Self { id, label: label.into(), icon, disabled: false, note: None, on_select: Rc::new(on_select) }
    }
}

/// The ⋯ at the end of a row: what can be done to what the row names, behind one button, so the row itself only says what it is and
/// whether it is on. Its rows are `popover_menu::row_key(key, id)`.
pub fn row_menu(key: impl Hash, name: &str, actions: Vec<RowAction>) -> Option<E> {
    use agent_ui_common::popover_menu::{PopoverMenu, PopoverMenuItem, PopoverMenuSection};
    if actions.is_empty() {
        return None;
    }
    let t_ = theme();
    let label_text = tf("{name} 的操作", "Actions for {name}", &[("name", &name)]);
    for action in &actions {
        say(&format!("action:{}", action.label));
        if let Some(note) = &action.note {
            say(note);
        }
    }
    let items: Vec<PopoverMenuItem> = actions
        .into_iter()
        .map(|a| {
            let f = a.on_select.clone();
            PopoverMenuItem::new(a.id, a.label).icon(a.icon).disabled(a.disabled).maybe_title(a.note).on(move |app: &mut App| f(app))
        })
        .collect();
    Some(
        PopoverMenu::new(key, label_text.clone(), move |open| row().center().size(24.0, 24.0).radius(5.0).shrink0().hover_bg(t_.subtle_hover).when(open, |e| e.bg(t_.subtle_pressed)).child(icon("Ellipsis", 14.0).color(t_.text_secondary)))
            .menu_label(label_text)
            .align_end()
            .dense()
            .sections(move || vec![PopoverMenuSection::new("actions").items(items)])
            .build(),
    )
}

/// The question before a file goes: what it is, where it lives, and that every conversation loses it. A press elsewhere is a no.
pub fn delete_dialog(key: impl Hash, name: &str, location: &str, body: &str, on_cancel: Rc<dyn Fn(&mut App)>, on_delete: Rc<dyn Fn(&mut App)>) -> E {
    let key = hash_key(key);
    let (cancel, close) = (on_cancel.clone(), on_cancel);
    let foot = vec![
        btn(("delete-cancel", key), Look::Standard, t("取消", "Cancel")).on_click(move |app: &mut App| cancel(app)),
        btn(("delete-confirm", key), Look::Danger, t("删除", "Delete")).on_click(move |app: &mut App| on_delete(app)),
    ];
    say(body);
    let mut sheet = conv_sheet(("delete-dialog", key), 440.0, tf("删除「{name}」？", "Delete “{name}”?", &[("name", &name)]), close).child([sheet_words(body.to_owned())]);
    if !location.is_empty() {
        sheet = sheet.child([small(location.to_owned())]);
    }
    sheet.foot(foot).build()
}
