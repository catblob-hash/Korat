//! The page itself: its three parts, and what lies over them.

use agent_client::prelude::*;
use agent_client::side_panes::{shown_tab, SidePanesAction};

use crate::effects;
use crate::launcher;
use crate::panes::{fork_tray_view, keep_terminal_mounted, only_in_sight, render_pane, PaneContext};
use crate::side_pane::SidePane;
use crate::side_panel::{main_area, panel_toggle, MainArea, SidePanel};
use crate::state::shell;
use crate::strip;
use crate::topbar::topbar;

pub fn init(app: &mut App) {
    effects::init(app);
}

/// Whether the keyboard is with a terminal, where Option is Meta rather than a way to type accents, and where a plain letter
/// is the shell's text alone. A panel's widget id is `hash_key(("terminal-panel", session key))`.
pub fn is_terminal_focus(app: &mut App, id: u64) -> bool {
    id != 0 && agent_pane_terminal::store(app).controller.current().keys().any(|key| hash_key(("terminal-panel", key.as_str())) == id)
}

thread_local! {
    static CLIPBOARD: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// A text the next frame hands the clipboard, since only the frame holds it.
pub fn set_clipboard(_app: &mut App, text: String) {
    CLIPBOARD.with(|slot| *slot.borrow_mut() = Some(text));
    repaint();
}

fn clipboard_leaf() -> E {
    custom::<App>(|_, ui: &mut Ui<'_>, _| {
        if let Some(text) = CLIPBOARD.with(|slot| slot.borrow_mut().take()) {
            ui.clipboard.set(&text);
        }
    })
    .size(0.0, 0.0)
    .absolute()
    .pass_through()
}

/// Where there is no room for the list of conversations beside the conversation: it then lies over it.
pub const SIDEBAR_FLOATS_AT: f32 = 860.0;

/// The page, `size` large.
pub fn page(app: &mut App, size: (f32, f32)) -> E {
    effects::frame(app);
    agent_ui_common::markdown::begin_frame(app);
    let (w, h) = size;
    let floating = w <= SIDEBAR_FLOATS_AT;
    let list_open = crate::page::list_shown(app, floating);
    let list_w = app.sidebar_width() as f32;
    let beside = list_open && !floating;
    let main_w = if beside { w - list_w } else { w };
    let main = main_pane(app, list_open, (main_w, h));
    let mut shell_row: E = row().key("app-shell").absolute().inset(0.0);
    if beside {
        shell_row = shell_row.child(crate::sidebar::list_panel(app, list_w));
    } else if !list_open {
        crate::sidebar::keep_state_while_closed();
    }
    shell_row = shell_row.child(main);
    if list_open && floating {
        let away = div().key("list-away").absolute().inset(0.0).on_click(crate::page::toggle_list).role(Role::GenericContainer).cursor(CursorKind::Default);
        shell_row = shell_row.child(away).child(crate::sidebar::list_panel(app, list_w).absolute().left(0.0).top(0.0).bottom(0.0));
    }
    let frame: E = div().key("window-frame").w_full().h_full().bg(crate::side_panel::ground()).child(shell_row).child(fork_tray_view(app)).child(crate::dialogs::path_choice::path_choice_menu(app)).children(crate::dialogs::windows(app));
    finish(app, frame, list_open)
}

/// What lies over everything: the cursor of a drag, the clipboard, the shortcuts.
fn finish(app: &mut App, mut frame: E, sidebar_open: bool) -> E {
    // `is-resizing` on the body: a drag keeps its cursor wherever the pointer strays. The handle holds the capture, so this
    // covering the window takes nothing from it.
    let dragging = if shell(app).sidebar_resizing {
        Some(CursorKind::ColResize)
    } else if sidebar_open && crate::sidebar::sort_drag_active() {
        Some(CursorKind::Grabbing)
    } else {
        shell(app).pane_resizing
    };
    if let Some(cursor) = dragging {
        frame = frame.child(div().key("resize-cursor").absolute().inset(0.0).cursor(cursor));
    }
    frame = frame.child(clipboard_leaf());
    // `shouldSuppressForFocus`: a field or a terminal is typed into, so unmodified combinations yield to it. A focused row is not.
    frame.on_key_global(|app: &mut App, press| {
        let typing = text_input_focused() || is_terminal_focus(app, focused_id());
        crate::shortcuts::handle_key(app, press, typing)
    })
}

/// `main-pane`: the column of the top bar over the chat, and the side panel beside it.
fn main_pane(app: &mut App, sidebar_open: bool, size: (f32, f32)) -> E {
    // A workspace is optional for entering a draft; sending uses the temporary workspace. Tabs that need a real workspace
    // remain individually guarded.
    let cx = PaneContext::of(app).filter(|_| app.with_active_conversation(|_, conversation| conversation.is_some()));
    let Some(cx) = cx else {
        let center = col().flex1().min_h(0.0).child(topbar(app, sidebar_open, None));
        return main_area(MainArea { center, panel: None, size });
    };
    let mut terminal = keep_terminal_mounted(app, &cx);
    // Out of sight a page stays drawn, so it comes back as it was left, unless there is nothing of it to keep.
    let mut pages: Vec<SidePane> = Vec::new();
    for pane in cx.layout.panes.clone() {
        if only_in_sight(&pane) && !cx.is_visible(&pane) {
            continue;
        }
        if let Some(page) = render_pane(app, &cx, &pane, &mut terminal) {
            pages.push(page);
        }
    }
    let (_, _, agents) = crate::effects::active_subagents(app, &cx.conversation_id);
    let sources = crate::panes::task_sources_of(app, &cx, agents);
    let running_tasks = crate::chat::running_tasks(&sources);
    let tabs = strip::tabs(app, &cx, running_tasks > 0);
    // (what the tasks have to say is said whether they have a tab or not)
    let activity = running_tasks > 0 || tabs.iter().any(|tab| tab.activity);
    let shown = shown_tab(&cx.layout).map(str::to_owned);
    let active_tab = strip::shown(app, &cx);
    let open = cx.layout.open;
    let toggle: Handler<App> = Rc::new(crate::actions::toggle_panel);
    let chat = crate::chat::chat_view(app, &cx.conversation_id, running_tasks);
    let top = topbar(app, sidebar_open, (!open).then(|| panel_toggle(false, activity, toggle.clone())));
    let center = col().flex1().min_h(0.0).child(top).child(col().key("chat-surface").flex1().min_h(0.0).min_w(0.0).clip().child(chat));
    let openings = if open { launcher::rows(app, &cx, running_tasks > 0) } else { Vec::new() };
    let (add, launcher) = if shown.is_some() { (Some(launcher::add_menu(&cx.conversation_id, openings)), None) } else { (None, Some(launcher::page(openings))) };
    let panel = SidePanel {
        tabs,
        active_tab,
        pages,
        shown_page: shown,
        launcher,
        open,
        expanded: cx.layout.expanded,
        side_flex: app.side_panes().side_flex,
        add,
        on_select: Rc::new(strip::select),
        on_close: Rc::new(strip::close),
        on_reorder: Some(Rc::new(strip::arrange)),
        on_double_click: Rc::new(strip::double_click),
        on_context_menu: Rc::new(strip::open_menu),
        editor: strip::rename_field(app, &cx),
        menu: strip::menu(app),
        on_toggle: toggle,
        on_toggle_expand: Rc::new(crate::actions::toggle_panel_expand),
        on_side_flex: {
            let conversation_id = cx.conversation_id.clone();
            Rc::new(move |app: &mut App, side_flex| {
                app.dispatch_side_panes(SidePanesAction::SetSideFlex { conversation_id: conversation_id.clone(), side_flex });
                repaint();
            })
        },
        on_resize_state: Rc::new(|app: &mut App, cursor| {
            shell(app).pane_resizing = cursor;
            repaint();
        }),
    };
    main_area(MainArea { center, panel: Some(panel), size })
}
