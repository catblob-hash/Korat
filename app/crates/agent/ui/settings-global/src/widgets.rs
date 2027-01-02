//! What these pages share: upstream's `Common.tsx`, `DocsLink`, `SettingsLayout`, `SettingsPageHeading`, the cards and
//! rows of Appearance, `SettingsRail`, and the provider pages' `Drawer` and `DialogShell`.

use std::cell::RefCell;
use std::hash::Hash;

use agent_client::prelude::*;

// ---------------------------------------------------------------- links

/// Hands a link to the default browser. Links leave the app, so a failure has nowhere better to go than the log.
pub fn open_url(app: &mut App, url: &str) {
    app.invoke_logged("open_external_url", json!({ "url": url }));
}

/// A clickable link with an arrow out, for anything that leaves the app.
pub fn link(key: impl Hash, label: impl Into<Arc<str>>, url: String) -> E {
    unkeyed_link(label, url).key(key)
}

fn unkeyed_link(label: impl Into<Arc<str>>, url: String) -> E {
    let t_ = theme();
    row()
        .items_center()
        .gap(3.0)
        .shrink0()
        .cursor(CursorKind::Hand)
        .tooltip(url.clone())
        .role(Role::Link)
        .on_click(move |app: &mut App| open_url(app, &url))
        .child(icon("ExternalLink", 10.0).color(t_.accent_text))
        .child(text(label).ty(FINE).color(t_.accent_text).nowrap())
}

/// One short line, grey, wrapping.
pub fn help(s: impl Into<Arc<str>>) -> E {
    text(s).ty(FINE).color(theme().text_tertiary)
}

// ---------------------------------------------------------------- buttons and small things

/// Spins while it is on screen.
pub fn spinner(size: f32) -> E {
    icon("RefreshCw", size).color(theme().text_secondary).spinning()
}

/// A small button with an icon before its label.
pub fn icon_label_button(base: E, name: &'static str, size: f32, color: Color) -> E {
    base.child(icon(name, size).color(color))
}

pub fn small_button(label: impl Into<Arc<str>>) -> E {
    button::<App>(label).h(26.0).px(9.0)
}

pub fn small_accent_button(label: impl Into<Arc<str>>) -> E {
    accent_button::<App>(label).h(26.0).px(9.0)
}

pub fn small_subtle_button(label: impl Into<Arc<str>>) -> E {
    subtle_button::<App>(label).h(26.0).px(9.0)
}

pub fn small_danger_button(label: impl Into<Arc<str>>) -> E {
    danger_button::<App>(label).h(26.0).px(9.0)
}

/// A button with a leading icon: the icon goes first, then the label.
pub fn with_icon(icon_el: E, label: impl Into<Arc<str>>, accent: bool) -> E {
    let t_ = theme();
    let base = if accent { accent_button::<App>("") } else { button::<App>("") };
    let fg = if accent { t_.text_on_accent } else { t_.text_primary };
    base.h(26.0).px(9.0).child(icon_el).child(text(label).ty(CAPTION).color(fg).nowrap())
}

/// A progress bar. `None` is one whose end isn't known.
pub fn progress(percent: Option<f32>) -> E {
    let t_ = theme();
    let fill = percent.unwrap_or(30.0).clamp(0.0, 100.0);
    if percent.is_none() {
        repaint();
    }
    let track = row().h(4.0).flex1().radius(2.0).bg(t_.subtle_pressed).clip().role(Role::ProgressIndicator);
    match percent {
        Some(now) => track.aria_value(f64::from(now), 0.0, 100.0).child(div().h_full().w_pct(fill).radius(2.0).bg(t_.accent).slides()),
        None => {
            let phase = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| (d.as_secs_f32() * 0.7) % 1.0);
            track.child(div().h_full().w_pct(phase * 70.0)).child(div().h_full().w_pct(fill).radius(2.0).bg(t_.accent))
        }
    }
}

/// `ConfirmDeleteButton`: the first press arms it, the second deletes. Leaving it disarms.
pub fn confirm_delete(key: impl Hash + Clone, label: String, confirm_label: String, disabled: bool, on_delete: impl Fn(&mut App) + 'static) -> E {
    let t_ = theme();
    let armed = use_state(("confirm-delete", hash_key(key.clone())), || false);
    let is_armed = armed.get();
    let press = armed.clone();
    let leave = armed.clone();
    // What the armed button says it will do, rather than the "Confirm" it shows.
    let tip: Arc<str> = Arc::from(if is_armed { confirm_label } else { label });
    let base = row().key(("confirm-delete-btn", hash_key(key))).center().h(24.0).radius(CONTROL_RADIUS).shrink0().tooltip(tip.clone()).aria_label(tip).hover_bg(t_.critical_bg);
    let base = if is_armed { base.px(6.0).child(text(t("确认", "Confirm")).ty(FINE_STRONG).color(t_.critical).nowrap()) } else { base.w(24.0).child(icon("Trash2", 13.0).color(t_.text_tertiary)) };
    base.disabled(disabled)
        .on_hover_change(move |_: &mut App, hovered| {
            if !hovered {
                leave.set(false);
            }
        })
        // Rows that are themselves clickable sit under this button, and arming it is not a request to open them.
        .on_click(move |app: &mut App| {
            if !press.get() {
                press.set(true);
                return;
            }
            press.set(false);
            on_delete(app);
        })
}

/// A switch that can be disabled, with a key a test or a tooltip can reach.
pub fn labeled_switch(key: impl Hash, on: bool, disabled: bool, on_toggle: impl Fn(&mut App) + 'static) -> E {
    switch::<App>(on, on_toggle).key(key).disabled(disabled)
}

/// A row of a dialog: its name, its control, what is wrong with it or has to be known of it.
pub fn field_row(label: impl Into<Arc<str>>, control: E) -> E {
    sheet_item(label, control)
}

/// A one-line text input with a change handler.
pub fn input(key: impl Hash, value: impl Into<Arc<str>>, placeholder: impl Into<Arc<str>>, on_change: impl Fn(&mut App, String) + 'static) -> E {
    field::<App>(key, value).placeholder(placeholder).on_change(on_change).build()
}

pub fn code_input(key: impl Hash, value: impl Into<Arc<str>>, placeholder: impl Into<Arc<str>>, on_change: impl Fn(&mut App, String) + 'static) -> E {
    field::<App>(key, value).placeholder(placeholder).ty(MONO_BODY).on_change(on_change).build()
}

pub fn keycap(s: impl Into<Arc<str>>) -> E {
    let t_ = theme();
    row().center().min_w(22.0).h(21.0).px(5.0).radius(5.0).bg(t_.control_fill).border(t_.control_stroke).child(text(s).ty(FINE).color(t_.text_secondary).nowrap())
}

/// Something the page wants on the clipboard. Handlers can't reach the clipboard, which belongs to the frame, so
/// [`clipboard_pump`] hands it over from inside the next paint.
pub fn copy_to_clipboard(s: String) {
    PENDING_COPY.with(|p| *p.borrow_mut() = Some(s));
    repaint();
}

thread_local! {
    static PENDING_COPY: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Paints nothing and does the copy. It sits at the root of the settings window.
pub fn clipboard_pump() -> E {
    custom::<App>(|_, ui, _| {
        if let Some(s) = PENDING_COPY.with(|p| p.borrow_mut().take()) {
            ui.clipboard.set(&s);
        }
    })
    .absolute()
    .size(0.0, 0.0)
    .pass_through()
}

// ---------------------------------------------------------------- pages

/// What was `SettingsPageHeading`: a page has no title or description over it any more (the rail names it, its rows
/// say what they set), only its actions, at its top right. Nothing at all for a page without any.
pub fn page_heading(title: Option<E>, description: E, action: Option<E>) -> E {
    let _ = (title, description);
    match action {
        Some(action) => row().pb(6.0).items_center().justify_end().gap(8.0).child(action),
        None => div(),
    }
}

pub fn page_title(s: impl Into<Arc<str>>) -> E {
    text(s).ty(BODY_STRONG).nowrap().role(Role::Heading).aria_level(3)
}

pub fn page_description(s: impl Into<Arc<str>>) -> E {
    text(s).ty(CAPTION).color(theme().text_secondary)
}

/// `settings-page`: padding 21px 22px 30px, with the top aligned to the dialog's band. On a strip the band is the strip, and the
/// page starts under it with its own top padding.
pub fn page() -> E {
    col().pt(if settings_strip() { 21.0 } else { 14.0 }).px(22.0).pb(30.0)
}

/// `.settings-layout` at `max-width: 720px`: the rail of pages becomes a strip across the top.
pub fn settings_strip() -> bool {
    window_size().0 <= 720.0
}

/// How wide a page's rows are at most, on the app's page the settings are on.
pub const PAGE_W: f32 = 850.0;

/// How wide a provider's side is beside a list of them, with the room at its sides (`SIDE_X`): as the app's own.
pub const SIDE_W: f32 = 720.0;
pub const SIDE_X: f32 = 22.0;

/// The bar along the app's window, which its pages are under.
const APP_BAR: f32 = 36.0;

/// How high the app's page is, for a page of the settings that fills it: `min-height: 100%`.
pub fn settings_body_height() -> f32 {
    window_size().1 - APP_BAR
}

/// What was `settings-card`: a group of rows on the page's own ground, no box around it; its name, when it has one, over
/// them as the group's head. Groups are told apart by the room between them, rows by faded hairlines.
pub fn card(title: Option<&str>) -> E {
    let e = col().mt(18.0);
    match title {
        Some(s) => e.child(row().min_h(30.0).items_center().child(text(s.to_owned()).ty(BODY_SMALL_STRONG).nowrap().role(Role::Heading).aria_level(3))),
        None => e,
    }
}

/// `SettingRow` of Appearance: a title, an optional description, and the control beside or under them.
pub fn setting_row(title: impl Into<Arc<str>>, description: Option<E>, control: E, vertical: bool) -> E {
    let t_ = theme();
    // (the title in the middle of a row that is one line high, and there too when what is beside or under it is higher)
    let copy = col().gap(2.0).min_w(0.0).when(description.is_none(), |e| e.pt((30.0 - BODY_SMALL.line) * 0.5)).child(text(title).ty(BODY_SMALL)).child(description);
    // `max-width: 760px` stacks every row, with the control under its copy at the left.
    let stacked = !vertical && window_size().0 <= 760.0;
    if vertical {
        col().min_h(48.0).py(9.0).gap(9.0).border_top_faded(t_.divider).child(copy).child(col().w_full().child(control))
    } else if stacked {
        col().min_h(48.0).py(9.0).gap(8.0).border_top_faded(t_.divider).child(copy).child(row().items_center().child(control))
    } else {
        row().min_h(48.0).py(9.0).gap(22.0).items_center().justify_between().border_top_faded(t_.divider).child(copy.flex1().self_start()).child(row().shrink0().items_center().child(control))
    }
}

/// A row that opens its card: `:first-child { border-top: 0 }`.
pub fn first_row(row: E) -> E {
    row.border_top(Color::TRANSPARENT)
}

/// `provider-input-group`: a bare input and whatever trails it, in one 34 px box.
pub fn input_group(input_el: E, error: bool) -> E {
    let t_ = theme();
    row().flex1().min_w(0.0).min_h(34.0).pl(10.0).pr(4.0).gap(4.0).items_center().radius(CONTROL_RADIUS + 3.0).bg(t_.control_fill).field_box(error).child(input_el)
}

/// One code input in an input group, the way a provider's address and endpoints are drawn.
pub fn grouped_code_input(key: impl Hash, label: &str, value: impl Into<Arc<str>>, placeholder: impl Into<Arc<str>>, on_change: impl Fn(&mut App, String) + 'static) -> E {
    input_group(field::<App>(key, value).bare().placeholder(placeholder).ty(MONO_BODY).on_change(on_change).build().flex1().h(18.0).aria_label(label), false)
}

/// The eye beside a secret, which spins while it reads one.
pub fn reveal_button(key: impl Hash, label: impl Into<Arc<str>>, revealing: bool, visible: bool, disabled: bool, on_click: impl Fn(&mut App) + 'static) -> E {
    let t_ = theme();
    let glyph = if revealing { spinner(12.0) } else { icon(if visible { "Eye" } else { "EyeOff" }, 12.0).color(t_.text_secondary) };
    row().key(key).center().size(24.0, 24.0).radius(6.0).shrink0().hover_bg(t_.subtle_hover).tooltip(label).keep_focus().disabled(disabled).on_click(on_click).child(glyph)
}

/// A label, then a value, as `<dl>` rows are drawn.
pub fn fact_row(label: impl Into<Arc<str>>, value: E) -> E {
    let t_ = theme();
    row().gap(10.0).items_start().child(text(label).ty(CAPTION).color(t_.text_tertiary).nowrap().w(96.0).shrink0()).child(value.flex1())
}

// ---------------------------------------------------------------- the rail

pub struct RailSearch {
    pub key: &'static str,
    pub value: String,
    pub label: &'static str,
    pub placeholder: &'static str,
    pub on_change: Rc<dyn Fn(&mut App, String)>,
}

pub struct RailFilter {
    pub label: &'static str,
    pub value: usize,
    pub neutral: usize,
    pub options: Vec<&'static str>,
    pub on_change: Rc<dyn Fn(&mut App, usize)>,
}

/// `SettingsRail`: search and filtering, a scrolling list, and a fixed footer.
pub fn settings_rail(scroller_key: &'static str, search: Option<RailSearch>, filter: Option<RailFilter>, rows: Vec<E>, footer: Option<E>) -> E {
    let t_ = theme();
    let search_el = search.map(|s| {
        let RailSearch { key, value, label, placeholder, on_change } = s;
        let has = !value.is_empty();
        let clear = on_change.clone();
        let change = on_change.clone();
        let escape = on_change;
        let filter_el = filter.map(rail_filter);
        col().pt(9.0).px(9.0).child(
            row()
                .key(("rail-search-box", key))
                .h(30.0)
                .items_center()
                .gap(4.0)
                .pl(8.0)
                .pr(3.0)
                .radius(CONTROL_RADIUS)
                .bg(t_.control_fill)
                .field_box(false)
                .child(icon("Search", 13.0).color(t_.text_tertiary))
                .child(
                    field::<App>(("rail-search", key), value)
                        .bare()
                        .placeholder(if placeholder.is_empty() { label } else { placeholder })
                        .on_change(move |a, v| change(a, v))
                        .build()
                        .flex1()
                        .h(18.0)
                        .aria_label(label)
                        // Escape clears the search before anything else hears it.
                        .on_key(move |a: &mut App, k: &KeyPress| {
                            if k.key == Key::Escape && has {
                                escape(a, String::new());
                                return true;
                            }
                            false
                        }),
                )
                .when(has, |e| e.child(icon_button::<App>("X", t("清空搜索", "Clear search")).key(("rail-search-clear", key)).size(20.0, 20.0).on_click(move |a: &mut App| clear(a, String::new()))))
                .child(filter_el),
        )
    });
    col()
        .w(216.0)
        .shrink0()
        .h_full()
        .border_right(t_.divider)
        .child(search_el)
        .child(col().key(("rail-scroller", scroller_key)).flex1().min_h(0.0).scroll_y().pt(8.0).pb(2.0).px(9.0).gap(3.0).children(rows))
        .child(footer.map(|f| col().pt(8.0).px(9.0).pb(9.0).child(f)))
}

fn rail_filter(filter: RailFilter) -> E {
    let t_ = theme();
    let RailFilter { label, value, neutral, options, on_change } = filter;
    let open = use_state(("rail-filter-open", label), || false);
    let is_open = open.get();
    let toggle = open.clone();
    let closer = open.clone();
    let active = value != neutral;
    let mut button = row().key(("rail-filter", label)).center().size(20.0, 20.0).radius(CONTROL_RADIUS).tooltip(label).hover_bg(t_.subtle_hover).when(active, |e| e.bg(t_.subtle_pressed)).aria_haspopup(HasPopup::Menu).aria_expanded(is_open).on_click(move |_: &mut App| toggle.update(|v| *v = !*v)).child(icon("Filter", 12.0).color(if active { t_.text_primary } else { t_.text_tertiary }));
    if is_open {
        let close: Handler<App> = Rc::new(move |_| closer.set(false));
        let rows = options
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let f = on_change.clone();
                MenuItem::new(s, move |a| f(a, i)).checked(i == value).radio()
            })
            .collect();
        let dismiss = close.clone();
        button = button.child(menu_panel(rows, close).min_w(152.0).key(("rail-filter-menu", label)).popover(("rail-filter", label), Side::Below, Align::End, 4.0, move |a| dismiss(a)));
    }
    button
}

/// `ProviderAvatar`: the first character, never a vendor logo.
pub fn avatar(name: &str, round: bool) -> E {
    let t_ = theme();
    let initial: String = name.trim().chars().next().map_or_else(|| "?".to_owned(), |c| c.to_uppercase().collect());
    let (size, radius) = if round { (20.0, 10.0) } else { (22.0, 6.0) };
    row().center().size(size, size).radius(radius).shrink0().bg(t_.subtle_pressed).aria_hidden(true).child(text(initial).ty(FINE).color(t_.text_secondary).nowrap())
}

/// `SettingsRailRow`: a row with an avatar and a status dot.
pub fn rail_row(key: impl Hash, label: &str, selected: bool, active: bool, on_select: impl Fn(&mut App) + 'static) -> E {
    let t_ = theme();
    row()
        .key(key)
        .w_full()
        .min_h(30.0)
        .pl(5.0)
        .pr(6.0)
        .gap(7.0)
        .items_center()
        .radius(CONTROL_RADIUS + 3.0)
        .when(selected, |e| e.bg(t_.card).aria_current(AriaCurrent::True))
        .when(!selected, |e| e.hover_bg(t_.subtle_hover))
        .on_click(on_select)
        .child(avatar(label, false))
        .child(text(label.to_owned()).ty(if selected { CAPTION_STRONG } else { CAPTION }).ellipsis().flex1())
        .child(row().center().size(20.0, 20.0).shrink0().when(active, |e| e.child(status_dot())))
}

pub fn status_dot() -> E {
    div().size(6.0, 6.0).radius(3.0).bg(theme().success)
}

/// `SettingsRailEmpty`.
pub fn rail_empty(icon_name: &'static str, title: &str, description: &str) -> E {
    let t_ = theme();
    col().py(24.0).px(8.0).items_center().gap(4.0).child(icon(icon_name, 18.0).color(t_.text_tertiary)).child(text(title.to_owned()).ty(FINE_STRONG).color(t_.text_secondary).text_center()).child(text(description.to_owned()).ty(FINE).color(t_.text_tertiary).text_center())
}
