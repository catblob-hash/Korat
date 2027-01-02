//! The main area, flat, with no tiles. The column on the left is the top bar over the chat; beside it, the side panel: a
//! strip of tabs over one page at a time. Its bar is on one line with the top bar, and holds, after the tabs, whatever the
//! page on show puts there, the maximize button and the panel's own toggle. With no tab it offers what there is to open. Away, the toggle is the top bar's last button,
//! in the same spot, so it never moves out from under the pointer.

use agent_client::prelude::*;
use agent_client::side_panes::{clamp_flex, CHAT_TILE_FLEX, DEFAULT_SIDE_FLEX};
use agent_ui_common::page_tabs::{page_tabs, PageTab, PageTabs};

use crate::page::{GAP, HEAD};
use crate::menu::{open_menu_at, PopoverMenu};
use crate::side_pane::{side_pane_page, SidePane};
use crate::widgets::tool_button;

pub const MIN_CHAT_WIDTH: f32 = 320.0;
pub const MIN_PANEL_WIDTH: f32 = 300.0;
/// The buttons in the bar.
pub const BUTTON: f32 = 28.0;
/// How wide the divider between the chat and the panel is to the pointer.
const HANDLE: f32 = 8.0;

/// The page's one ground, which all of its parts lie on: a line parts them.
pub fn ground() -> Color {
    theme().mica_base
}

/// The chat's width and the panel's, side by side in `main_w`: by the panel's weight against the chat's, then the
/// minimums win. `None`: there isn't room for both, and the panel takes the whole area. Whole pixels, as the layout
/// places them.
pub fn split_main(main_w: f32, side_flex: f64) -> Option<(f32, f32)> {
    if main_w < MIN_CHAT_WIDTH + MIN_PANEL_WIDTH {
        return None;
    }
    let share = (side_flex / (CHAT_TILE_FLEX + side_flex)) as f32;
    let panel = (main_w * share).round().clamp(MIN_PANEL_WIDTH, main_w - MIN_CHAT_WIDTH);
    Some((main_w - panel, panel))
}

/// The weight that puts the divider at `chat_w`.
pub fn flex_for(main_w: f32, chat_w: f32) -> f64 {
    let chat_w = chat_w.clamp(MIN_CHAT_WIDTH, (main_w - MIN_PANEL_WIDTH).max(MIN_CHAT_WIDTH));
    clamp_flex(f64::from(main_w - chat_w) / f64::from(chat_w) * CHAT_TILE_FLEX)
}

/// One tab of the strip.
pub struct PanelTab {
    pub tab: PageTab,
    /// Something is going on in what it shows: a command running, changes not committed.
    pub activity: bool,
}

pub struct SidePanel {
    pub tabs: Vec<PanelTab>,
    /// The tab on show, by its strip id. `None`: there is no tab, and `launcher` is what the panel shows.
    pub active_tab: Option<String>,
    /// The pages there are to draw. The one on show is `shown_page`; the others keep their place out of sight, so what
    /// they hold (a scroll, a terminal's size) is there when they come back.
    pub pages: Vec<SidePane>,
    pub shown_page: Option<String>,
    pub launcher: Option<E>,
    pub open: bool,
    pub expanded: bool,
    pub side_flex: f64,
    /// The `+` right after the last tab.
    pub add: Option<E>,
    pub on_select: Rc<dyn Fn(&mut App, &str)>,
    pub on_close: Rc<dyn Fn(&mut App, &str)>,
    pub on_reorder: Option<Rc<dyn Fn(&mut App, Vec<String>)>>,
    pub on_double_click: Rc<dyn Fn(&mut App, &str)>,
    pub on_context_menu: Rc<dyn Fn(&mut App, &str, (f32, f32))>,
    /// The field in place of a tab's label while it is being renamed: the tab, and the field.
    pub editor: Option<(String, E)>,
    /// The menu of a tab, open.
    pub menu: Option<E>,
    pub on_toggle: Handler<App>,
    pub on_toggle_expand: Handler<App>,
    pub on_side_flex: Rc<dyn Fn(&mut App, f64)>,
    /// The cursor of the drag that began, or `None` when it ended.
    pub on_resize_state: Rc<dyn Fn(&mut App, Option<CursorKind>)>,
}

pub struct MainArea {
    /// What the panel stands beside: the top bar over the chat.
    pub center: E,
    pub panel: Option<SidePanel>,
    pub size: (f32, f32),
}

fn activity_dot() -> E {
    let t_ = theme();
    div().absolute().top(4.0).right(4.0).size(6.0, 6.0).radius(3.0).bg(t_.accent).pass_through()
}

/// The panel's toggle: the top bar's last button while the panel is away, its bar's last while it is out. `activity`
/// marks it while the panel is away and one of its tabs has something going on.
pub fn panel_toggle(open: bool, activity: bool, on_toggle: Handler<App>) -> E {
    let label = if open { t("收起侧边栏", "Hide the side panel") } else { t("打开侧边栏", "Show the side panel") };
    let mut button = tool_button("side-panel-toggle", "PanelRight", label, BUTTON, 16.0).aria_label(label).aria_expanded(open).on_click(move |app: &mut App| on_toggle(app));
    if activity && !open {
        button = button.child(activity_dot());
    }
    button
}

/// An icon with the dot that says something is going on in what it stands for.
pub fn icon_with_dot(name: &'static str, size: f32) -> E {
    let t_ = theme();
    div().size(14.0, 14.0).shrink0().center().child(icon(name, size).color(t_.text_tertiary)).child(div().absolute().top(0.0).right(-1.0).size(5.0, 5.0).radius(2.5).bg(t_.accent).pass_through())
}

#[derive(Clone, Copy)]
struct Drag {
    main_w: f32,
    chat_w: f32,
    start_flex: f64,
}

/// The divider between the chat and the panel: dragged, or moved with the arrow keys, it sets the panel's width.
fn resize_handle(main_w: f32, chat_w: f32, height: f32, side_flex: f64, on_side_flex: Rc<dyn Fn(&mut App, f64)>, on_resize_state: Rc<dyn Fn(&mut App, Option<CursorKind>)>) -> E {
    let t_ = theme();
    let session = use_state("side-panel-resize", || None::<Drag>);
    let dragging = session.with(Option::is_some);
    let line: E = div().w(2.0).h_full().bg(if dragging { t_.accent } else { t_.accent.with_alpha(0.55) }).pass_through();
    let line = if dragging { line } else { line.reveal_on_parent_hover() };
    let (press, change, state) = (session.clone(), on_side_flex.clone(), on_resize_state.clone());
    let mut handle: E = row()
        .key("side-panel-handle")
        .role(Role::Splitter)
        .aria_label(t("调整侧边栏宽度", "Resize the side panel"))
        .aria_orientation(Orientation::Vertical)
        .aria_value((100.0 * side_flex / (CHAT_TILE_FLEX + side_flex)).round(), 0.0, 100.0)
        .absolute()
        .left(chat_w - HANDLE / 2.0)
        .top(0.0)
        .size(HANDLE, height)
        .center()
        .cursor(CursorKind::ColResize)
        .focusable()
        .child(line)
        .on_pointer(move |app: &mut App, e| match e.phase {
            Phase::Down => {
                press.set(Some(Drag { main_w, chat_w, start_flex: side_flex }));
                state(app, Some(CursorKind::ColResize));
            }
            Phase::Move => {
                if let Some(drag) = *press.borrow() {
                    change(app, flex_for(drag.main_w, drag.chat_w + e.dx));
                }
            }
            Phase::Up => {
                if press.update(Option::take).is_some() {
                    state(app, None);
                }
            }
        });
    let reset = on_side_flex.clone();
    handle = handle.on_double_click(move |app: &mut App| reset(app, DEFAULT_SIDE_FLEX));
    // The value reported is the panel's share, which grows as the divider moves left, so Home and End run that way.
    let (keyed, key_session) = (on_side_flex.clone(), session.clone());
    handle = handle.on_key(move |app: &mut App, press: &KeyPress| {
        if key_session.with(Option::is_some) {
            return false;
        }
        let step = if press.shift { 48.0 } else { 24.0 };
        let target = match press.key {
            Key::Left => chat_w - step,
            Key::Right => chat_w + step,
            Key::Home => main_w,
            Key::End => 0.0,
            _ => return false,
        };
        keyed(app, flex_for(main_w, target));
        true
    });
    if dragging {
        // Escape puts the width back where the drag found it.
        let (cancel, restore) = (session.clone(), on_side_flex);
        handle = handle.on_key_global(move |app: &mut App, press| {
            if press.key != Key::Escape {
                return false;
            }
            if let Some(drag) = cancel.update(Option::take) {
                restore(app, drag.start_flex);
                on_resize_state(app, None);
            }
            true
        });
    }
    handle
}

/// The pages, stacked in one box: the one on show drawn, the others kept out of sight in the same place.
fn pages_view(pages: Vec<SidePane>, shown: Option<&str>) -> (E, Option<E>, Vec<crate::menu::MenuSection>, String) {
    let mut body: E = div().key("side-panel-body").flex1().min_h(0.0).min_w(0.0).clip();
    let (mut trailing, mut menu, mut menu_title) = (None, Vec::new(), String::new());
    for page in pages {
        let on_show = shown == Some(page.id.as_str());
        if on_show {
            trailing = page.trailing;
            menu = page.menu_sections;
            menu_title = page.title.clone();
        }
        let drawn = side_pane_page(&page.id, &page.title, page.header, page.body);
        let place: E = div().key(("side-panel-page", page.id.as_str())).absolute().inset(0.0).child(drawn);
        body = body.child(if on_show { place } else { place.invisible() });
    }
    (body, trailing, menu, menu_title)
}

fn panel_view(p: SidePanel, width: f32, height: f32, covers: bool) -> E {
    let t_ = theme();
    let SidePanel { tabs, active_tab, pages, shown_page, launcher, open: _, expanded, side_flex: _, add, on_select, on_close, on_reorder, on_double_click, on_context_menu, editor, menu, on_toggle, on_toggle_expand, on_side_flex: _, on_resize_state: _ } = p;
    let (body, trailing, menu_sections, page_title) = pages_view(pages, shown_page.as_deref());
    let strip_tabs: Vec<PageTab> = tabs
        .into_iter()
        .map(|PanelTab { mut tab, activity }| {
            if activity && let Some(IconRef::Named(name)) = tab.icon {
                tab.leading = Some(icon_with_dot(name, 12.0));
            }
            tab
        })
        .collect();
    let has_add = add.is_some();
    let strip = (!strip_tabs.is_empty()).then(|| page_tabs(PageTabs {
        key: "side-panel-tabs".to_owned(),
        tabs: strip_tabs,
        active_id: active_tab,
        aria_label: Arc::from(t("侧边栏标签页", "Side panel tabs")),
        more_label: Arc::from(t("更多标签页", "More tabs")),
        on_select,
        on_close: Some(on_close),
        close_label: None,
        close_on_delete_key: false,
        on_reorder,
        max_tab_width: 180.0,
        on_tab_context_menu: Some(on_context_menu),
        on_tab_double_click: Some(on_double_click),
        editor,
        trailing: add,
        trailing_width: if has_add { 24.0 } else { 0.0 },
    }));

    let mut actions: E = row().key("side-panel-actions").shrink0().items_center().gap(2.0).child(trailing);
    let has_menu = !menu_sections.is_empty();
    if has_menu {
        let label = tf("{name} 选项", "{name} options", &[("name", &page_title)]);
        let trigger_label = label.clone();
        actions = actions.child(PopoverMenu::new("side-panel-menu", label.clone(), move |_| tool_button("side-panel-menu-trigger", "MoreVertical", trigger_label, BUTTON, 15.0)).menu_label(label).sections(move || menu_sections).align_end().dense().build());
    }
    // With no room beside the chat the panel takes the whole area anyway, so there is nothing to maximize.
    if expanded || !covers {
        let label = if expanded { t("还原", "Restore") } else { t("放大", "Maximize") };
        actions = actions.child(tool_button("side-panel-expand", if expanded { "Minimize2" } else { "Maximize2" }, label, BUTTON, 14.0).aria_label(label).aria_pressed(expanded).on_click(move |app: &mut App| on_toggle_expand(app)));
    }
    actions = actions.child(panel_toggle(true, false, on_toggle));

    toast_place("side-panel", None);
    let header: E = row().key("side-panel-header").h(HEAD).shrink0().pl(8.0).pr(GAP).items_center().gap(6.0).child(row().flex1().min_w(0.0).items_center().child(strip)).child(actions).when(has_menu, |e| e.on_context_menu(|_: &mut App, at: PointerEvent| open_menu_at("side-panel-menu", at.x, at.y)));
    col()
        .key("side-panel")
        .role(Role::Complementary)
        .aria_label(t("侧边栏", "Side panel"))
        .w(width)
        .h(height)
        .shrink0()
        .bg(ground())
        // (what a page draws, and a native one above all, begins beside the line and not on it)
        .when(!covers, |panel| panel.border_left(t_.divider).pl(1.0))
        .clip()
        .child(header)
        .child(body.child(launcher))
        .child(menu)
}

/// The main area: the column with the top bar and the chat, and the panel beside it, over it, or away.
pub fn main_area(p: MainArea) -> E {
    let MainArea { center, panel, size: (width, height) } = p;
    // (over the box a message is written in, which stands at the foot of it)
    toast_place("main-column", Some(hash_key("composer-wrap")));
    let column: E = col().key("main-column").role(Role::Main).flex1().min_w(0.0).h_full().bg(ground()).child(center);
    let mut area: E = row().key("main-pane").flex1().min_w(0.0).h_full();
    let Some(panel) = panel else {
        return area.child(column);
    };
    let split = split_main(width, panel.side_flex);
    if !panel.open {
        area = area.child(column);
        // What its tabs hold stays as it is while the panel is away, in a box of the size it comes back at.
        if !panel.pages.is_empty() {
            let panel_w = split.map_or(width, |(_, panel_w)| panel_w);
            let (body, ..) = pages_view(panel.pages, panel.shown_page.as_deref());
            area = area.child(col().key("side-panel-away").absolute().right(0.0).top(HEAD).size(panel_w, height - HEAD).invisible().child(body));
        }
        return area;
    }
    match split {
        Some((chat_w, panel_w)) if !panel.expanded => {
            let handle = resize_handle(width, chat_w, height, panel.side_flex, panel.on_side_flex.clone(), panel.on_resize_state.clone());
            area.child(column).child(panel_view(panel, panel_w, height, false)).child(handle)
        }
        // Maximized, or no room beside the chat: the panel takes it all, and the column keeps its box out of sight.
        _ => {
            area.child(column.invisible()).child(panel_view(panel, width, height, true).absolute().left(0.0).top(0.0))
        }
    }
}
