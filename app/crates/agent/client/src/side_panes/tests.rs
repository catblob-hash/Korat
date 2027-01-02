use super::*;
use std::ptr;

const CONVERSATION_ID: &str = "conversation-1";
const DRAFT: &str = "__draft__";

fn cid() -> String {
    CONVERSATION_ID.to_owned()
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn apply(state: &SidePanesState, action: SidePanesAction) -> SidePanesState {
    side_panes_reducer(state, action).unwrap_or_else(|| state.clone())
}

/// Upstream's `expect(apply(state, action)).toBe(state)`.
#[track_caller]
fn assert_unchanged(state: &SidePanesState, action: SidePanesAction) {
    let description = format!("{action:?}");
    assert_eq!(side_panes_reducer(state, action), None, "{description}");
}

/// A review is of a workspace, so it opens on the first.
fn open_in(state: &SidePanesState, pane: &str, id: &str) -> SidePanesState {
    if pane == "review" {
        return apply(state, SidePanesAction::OpenReview { conversation_id: id.to_owned(), member: 1 });
    }
    apply(state, SidePanesAction::Open { conversation_id: id.to_owned(), pane: pane.to_owned() })
}

fn open_pane(state: &SidePanesState, pane: &str) -> SidePanesState {
    open_in(state, pane, CONVERSATION_ID)
}

fn open_action(pane: &str) -> SidePanesAction {
    SidePanesAction::Open { conversation_id: cid(), pane: pane.to_owned() }
}

fn toggle_action(pane: &str) -> SidePanesAction {
    SidePanesAction::Toggle { conversation_id: cid(), pane: pane.to_owned() }
}

fn close_action(pane: &str) -> SidePanesAction {
    SidePanesAction::Close { conversation_id: cid(), pane: pane.to_owned() }
}

fn close_last_action() -> SidePanesAction {
    SidePanesAction::CloseLast { conversation_id: cid() }
}

fn select_action(pane: &str) -> SidePanesAction {
    SidePanesAction::Select { conversation_id: cid(), pane: pane.to_owned() }
}

fn set_open_action(open: bool) -> SidePanesAction {
    SidePanesAction::SetOpen { conversation_id: cid(), open }
}

fn toggle_expand_action() -> SidePanesAction {
    SidePanesAction::ToggleExpand { conversation_id: cid() }
}

fn side_flex_action(side_flex: f64) -> SidePanesAction {
    SidePanesAction::SetSideFlex { conversation_id: cid(), side_flex }
}

fn set_strip_action(tabs: &[&str], shown: Option<&str>) -> SidePanesAction {
    SidePanesAction::SetStrip { conversation_id: cid(), tabs: strs(tabs), shown: shown.map(str::to_owned) }
}

fn open_review_action(member: usize) -> SidePanesAction {
    SidePanesAction::OpenReview { conversation_id: cid(), member }
}

fn close_review_action(member: usize) -> SidePanesAction {
    SidePanesAction::CloseReview { conversation_id: cid(), member }
}

fn close_subagent_action(subagent_id: &str) -> SidePanesAction {
    SidePanesAction::CloseSubagent { conversation_id: cid(), subagent_id: subagent_id.to_owned() }
}

fn retarget_action(from: &str, to: &str) -> SidePanesAction {
    SidePanesAction::RetargetSubagent { conversation_id: cid(), from: from.to_owned(), to: to.to_owned() }
}

fn register_action(session_id: &str, workspace: Option<u32>) -> SidePanesAction {
    SidePanesAction::RegisterPreview { conversation_id: cid(), session_id: session_id.to_owned(), workspace }
}

fn forget_action(session_id: &str) -> SidePanesAction {
    SidePanesAction::ForgetPreview { conversation_id: cid(), session_id: session_id.to_owned() }
}

fn set_workspace_action(session_id: &str, workspace: u32) -> SidePanesAction {
    SidePanesAction::SetPreviewWorkspace { conversation_id: cid(), session_id: session_id.to_owned(), workspace }
}

fn adopt_action(from: &str) -> SidePanesAction {
    SidePanesAction::AdoptConversation { conversation_id: cid(), from: from.to_owned() }
}

fn remove_action() -> SidePanesAction {
    SidePanesAction::RemoveConversation { conversation_id: cid() }
}

fn layout(state: &SidePanesState) -> &SidePaneLayout {
    side_pane_layout_for(state, Some(CONVERSATION_ID))
}

fn roster(state: &SidePanesState) -> &[String] {
    preview_sessions_for(state, Some(CONVERSATION_ID))
}

fn initial() -> SidePanesState {
    initial_side_panes_state()
}

fn stack(panes: &[&str]) -> SidePanesState {
    panes.iter().fold(initial(), |state, pane| open_pane(&state, pane))
}

fn open_agent(state: &SidePanesState, subagent_id: &str) -> SidePanesState {
    apply(state, SidePanesAction::OpenSubagent { conversation_id: cid(), subagent_id: subagent_id.to_owned() })
}

fn agents(state: SidePanesState, ids: &[&str]) -> SidePanesState {
    ids.iter().fold(state, |state, id| open_agent(&state, id))
}

/// No tab twice, something real on show while there is any, and the agents' tabs agreeing with theirs.
#[track_caller]
fn expect_well_formed(pane: &SidePaneLayout) {
    let mut open = pane.panes.clone();
    open.sort();
    open.dedup();
    assert_eq!(open.len(), pane.panes.len(), "{:?}", pane.panes);
    assert!(pane.panes.iter().all(|id| pane_kind(id) != SidePaneKind::Unknown), "{:?}", pane.panes);
    assert!(pane.panes.iter().filter(|id| pane_kind(id) == SidePaneKind::Preview).count() <= 1);
    assert_eq!(shown_tab(pane).is_none(), pane.panes.is_empty());
    assert!(shown_tab(pane).is_none_or(|shown| pane_is_open(pane, shown)));
    if let Some(active) = &pane.active {
        assert!(pane_is_open(pane, active), "{active} is on show but not in the strip");
    }
    assert!(pane.open || !pane.expanded);
    // The review is open exactly while a workspace is under it, and none is twice.
    assert_eq!(!pane.review_tabs.is_empty(), pane_is_open(pane, "review"));
    let mut reviewed = pane.review_tabs.clone();
    reviewed.sort();
    reviewed.dedup();
    assert_eq!(reviewed.len(), pane.review_tabs.len());
    // The subagent tab is open exactly while it has an agent, and it shows one of them.
    assert_eq!(!pane.subagent_tabs.is_empty(), pane_is_open(pane, "subagent"));
    let mut tabs = pane.subagent_tabs.clone();
    tabs.sort();
    tabs.dedup();
    assert_eq!(tabs.len(), pane.subagent_tabs.len());
    if pane.subagent_tabs.is_empty() {
        assert_eq!(pane.active_subagent, None);
    } else {
        assert!(pane.subagent_tabs.contains(pane.active_subagent.as_ref().unwrap()));
    }
}

// helpers

#[test]
fn shares_a_deeply_frozen_absent_layout_across_conversations_and_null() {
    let state = initial();
    let empty = layout(&state);
    assert!(ptr::eq(empty, side_pane_layout_for(&state, Some("other"))));
    assert!(ptr::eq(empty, side_pane_layout_for(&state, None)));
    assert!(empty.panes.is_empty());
    assert!(!empty.open);
}

#[test]
fn shares_a_frozen_empty_roster_but_returns_an_existing_roster_verbatim() {
    let empty = initial();
    assert!(roster(&empty).is_empty());
    assert!(preview_sessions_for(&empty, None).is_empty());
    assert!(preview_sessions_for(&empty, Some("other")).is_empty());
    let state = stack(&["preview:a"]);
    assert!(ptr::eq(roster(&state), state.preview_sessions[CONVERSATION_ID].as_slice()));
    assert!(ptr::eq(layout(&state), &state.layout_by_conversation[CONVERSATION_ID]));
}

#[test]
fn does_not_resolve_prototype_properties_as_layouts_or_rosters() {
    let state = initial();
    assert!(ptr::eq(side_pane_layout_for(&state, Some("constructor")), layout(&state)));
    assert!(preview_sessions_for(&state, Some("__proto__")).is_empty());
}

#[test]
fn constructs_and_splits_resource_ids_without_dropping_colons_in_the_target() {
    assert_eq!(preview_pane_id("a:b"), "preview:a:b");
    assert_eq!(pane_kind("preview:a:b"), SidePaneKind::Preview);
    assert_eq!(pane_target("preview:a:b"), Some("a:b"));
    assert_eq!(pane_target("preview:"), Some(""));
    assert_eq!(pane_kind("terminal"), SidePaneKind::Terminal);
    assert_eq!(pane_target("terminal"), None);
    assert_eq!(tab_id(SidePaneKind::Subagent, "a:b"), "subagent:a:b");
    assert_eq!(tab_id(SidePaneKind::Review, 2), "review:2");
    assert_eq!(pane_kind(&tab_id(SidePaneKind::Terminal, "a")), SidePaneKind::Terminal);
    assert_eq!(pane_kind("tasks"), SidePaneKind::Tasks);
    assert_eq!(pane_kind("history"), SidePaneKind::History);
    assert_eq!(pane_kind(&subagent_history_pane_id("a:b")), SidePaneKind::History);
    assert_eq!(pane_target(&subagent_history_pane_id("a:b")), Some("a:b"));
    assert_eq!(pane_kind("nonsense"), SidePaneKind::Unknown);
}

#[test]
fn starts_away_with_no_tab_at_all() {
    let nothing = initial();
    let empty = layout(&nothing);
    for pane in ["tasks", "settings", "history"] {
        assert!(!pane_is_open(empty, pane), "{pane} is a tab like any other");
    }
    assert_eq!(shown_tab(empty), None);
    assert_eq!(visible_pane(empty), None);
    let out = apply(&nothing, set_open_action(true));
    assert_eq!((layout(&out).open, visible_pane(layout(&out))), (true, None), "out, with nothing on it");
}

#[test]
fn reports_open_tabs_the_one_on_screen_and_the_current_native_preview_session() {
    let state = stack(&["terminal", "preview:a:b", "files"]);
    let value = layout(&state);
    assert!(pane_is_open(value, "terminal"));
    assert!(!pane_is_open(value, "review"));
    assert_eq!(open_preview_session(value), Some("a:b"));
    assert_eq!(visible_preview_session(value), None, "the page is open but another tab is on show");
    assert!(pane_is_visible(value, "files"));
    let page = apply(&state, select_action("preview:a:b"));
    assert_eq!(visible_preview_session(layout(&page)), Some("a:b"));
    assert_eq!(visible_preview_session(layout(&apply(&page, set_open_action(false)))), None, "nor while the panel is away");
    assert_eq!(open_preview_session(layout(&stack(&["terminal"]))), None);
}

#[test]
fn falls_back_from_missing_or_stale_selection_to_the_last_tab() {
    let value = layout(&stack(&["terminal", "files"])).clone();
    assert_eq!(shown_tab(&SidePaneLayout { active: Some("terminal".to_owned()), ..value.clone() }), Some("terminal"));
    assert_eq!(shown_tab(&SidePaneLayout { active: Some("review".to_owned()), ..value.clone() }), Some("files"));
    assert_eq!(shown_tab(&SidePaneLayout { active: None, ..value }), Some("files"));
}

#[test]
fn preserves_preview_tab_ownership_and_primary_session_semantics() {
    assert_eq!(preview_tab_session_id("c", "a"), "c#a");
    assert!(preview_session_belongs_to_conversation("c", "c"));
    assert!(preview_session_belongs_to_conversation("c#a", "c"));
    assert!(!preview_session_belongs_to_conversation("cc#a", "c"));
    assert!(!preview_session_belongs_to_conversation("d#a", "c"));
    assert!(is_primary_preview_session("c", "c"));
    assert!(!is_primary_preview_session("c#a", "c"));
}

#[test]
fn encodes_dom_ids_by_base_36_unicode_code_points_with_an_unambiguous_prefix() {
    assert_eq!(side_pane_dom_id("preview:A😀"), "side-pane-34-36-2t-3a-2x-2t-3b-1m-1t-2r5s");
    assert_ne!(side_pane_dom_id("preview:a-b"), side_pane_dom_id("preview:a:b"));
    assert_eq!(side_pane_dom_id("terminal"), side_pane_dom_id("terminal"));
    let id = side_pane_dom_id("preview: /#中");
    let encoded = id.strip_prefix("side-pane-").unwrap();
    assert!(!encoded.is_empty() && encoded.chars().all(|c| matches!(c, '0'..='9' | 'a'..='z' | '-')));
}

// opening, closing and showing tabs

#[test]
fn opens_a_tab_after_the_others_shows_it_and_brings_the_panel_out() {
    let state = stack(&["terminal", "review"]);
    assert_eq!(
        *layout(&state),
        SidePaneLayout { panes: strs(&["terminal", "review"]), active: Some("review".to_owned()), open: true, review_tabs: vec![1], ..SidePaneLayout::default() }
    );
    assert!(initial().layout_by_conversation.is_empty());
    expect_well_formed(layout(&state));
}

#[test]
fn opens_the_conversations_own_pages_once_each_like_any_other_tab() {
    let state = stack(&["tasks", "terminal", "settings", "history", "tasks"]);
    assert_eq!(layout(&state).panes, ["tasks", "terminal", "settings", "history"], "asked for again, it is gone to");
    assert_eq!(visible_pane(layout(&state)), Some("tasks"));
    assert_eq!(visible_pane(layout(&apply(&state, set_open_action(false)))), None, "nothing is on screen while the panel is away");
    let agent = open_pane(&state, &subagent_history_pane_id("a"));
    assert_eq!(layout(&agent).panes, ["tasks", "terminal", "settings", "history", "history:a"], "an agent's history is beside the conversation's");
}

#[test]
fn keeps_conversations_independent_with_structural_sharing() {
    let first = stack(&["review"]);
    let next = open_in(&first, "terminal", "other");
    assert_eq!(layout(&next), layout(&first));
    assert_eq!(side_pane_layout_for(&next, Some("other")).panes, ["terminal"]);
    assert_eq!(next.preview_sessions, first.preview_sessions);
}

#[test]
fn opening_the_tab_on_screen_changes_nothing_and_opening_another_open_one_only_shows_it() {
    let state = stack(&["terminal", "files"]);
    assert_unchanged(&state, open_action("files"));
    let next = open_pane(&state, "terminal");
    assert_eq!(layout(&next).panes, layout(&state).panes);
    assert_eq!(visible_pane(layout(&next)), Some("terminal"));
    // Away, asking for the tab on show is asking to see it.
    let away = apply(&next, set_open_action(false));
    assert_eq!(visible_pane(layout(&open_pane(&away, "terminal"))), Some("terminal"));
}

#[test]
fn refuses_an_unknown_tab_a_subagent_tab_without_an_agent_and_a_review_of_no_workspace() {
    assert_unchanged(&initial(), open_action("nonsense"));
    assert_unchanged(&initial(), open_action("review"));
    assert_unchanged(&initial(), open_action("subagent"));
}

#[test]
fn toggles_a_tab_off_screen_on_and_the_one_on_screen_off() {
    let state = apply(&initial(), toggle_action("preview:a"));
    assert_eq!(layout(&state).panes, ["preview:a"]);
    assert!(pane_is_visible(layout(&state), "preview:a"));
    let closed = apply(&state, toggle_action("preview:a"));
    assert!(layout(&closed).panes.is_empty());
    assert!(layout(&closed).open, "closing the last tab leaves the panel out");
    assert_eq!(roster(&closed), ["a"]);
    // A tab that is open but not on screen comes forward rather than closing.
    let hidden = apply(&stack(&["terminal", "files"]), toggle_action("terminal"));
    assert!(pane_is_visible(layout(&hidden), "terminal"));
}

#[test]
fn closing_the_tab_on_show_passes_to_its_right_then_off_the_end_to_its_left() {
    let state = apply(&stack(&["terminal", "review", "files"]), select_action("review"));
    let next = apply(&state, close_action("review"));
    assert_eq!(layout(&next).panes, ["terminal", "files"]);
    assert_eq!(shown_tab(layout(&next)), Some("files"));
    let end = apply(&next, close_action("files"));
    assert_eq!(shown_tab(layout(&end)), Some("terminal"));
    let last = apply(&end, close_action("terminal"));
    assert_eq!(shown_tab(layout(&last)), None);
    assert!(layout(&last).open);
    expect_well_formed(layout(&last));
}

#[test]
fn closing_a_tab_not_on_show_leaves_the_one_that_is() {
    let state = stack(&["terminal", "review", "files"]);
    let next = apply(&state, close_action("terminal"));
    assert_eq!(layout(&next).panes, ["review", "files"]);
    assert_eq!(shown_tab(layout(&next)), Some("files"));
}

#[test]
fn closes_only_a_tab_that_is_open() {
    let state = stack(&["terminal", "settings"]);
    assert_unchanged(&state, close_action("review"));
    assert_unchanged(&state, close_action("tasks"));
    assert_eq!(layout(&apply(&state, close_action("settings"))).panes, ["terminal"]);
}

#[test]
fn close_last_closes_the_tab_on_screen_or_puts_the_panel_away_when_it_has_none() {
    let state = apply(&stack(&["terminal", "review", "files"]), select_action("terminal"));
    let next = apply(&state, close_last_action());
    assert_eq!(layout(&next).panes, ["review", "files"]);
    assert_eq!(shown_tab(layout(&next)), Some("review"));
    let none = apply(&apply(&next, close_last_action()), close_last_action());
    assert!(layout(&none).panes.is_empty() && layout(&none).open);
    let away = apply(&none, close_last_action());
    assert!(!layout(&away).open);
    assert_unchanged(&away, close_last_action());
}

#[test]
fn selects_only_a_tab_that_is_there_and_leaves_the_panel_where_it_is() {
    let state = stack(&["terminal", "review"]);
    assert_unchanged(&state, select_action("files"));
    assert_unchanged(&state, select_action("review"));
    let next = apply(&state, select_action("terminal"));
    assert_eq!(shown_tab(layout(&next)), Some("terminal"));
    assert_eq!(layout(&next).panes, layout(&state).panes);
    let away = apply(&state, set_open_action(false));
    let selected = apply(&away, select_action("terminal"));
    assert!(!layout(&selected).open);
    assert_eq!(shown_tab(layout(&selected)), Some("terminal"));
    assert_unchanged(&initial(), select_action("tasks"));
}

#[test]
fn puts_the_panel_away_and_back_with_its_tabs_as_they_were() {
    let state = apply(&stack(&["terminal", "review"]), toggle_expand_action());
    let away = apply(&state, set_open_action(false));
    assert_eq!(layout(&away).panes, layout(&state).panes);
    assert_eq!(visible_pane(layout(&away)), None);
    assert!(!layout(&away).expanded, "away is not maximized");
    let back = apply(&away, set_open_action(true));
    assert_eq!(visible_pane(layout(&back)), Some("review"));
    assert!(!layout(&back).expanded);
    assert_unchanged(&back, set_open_action(true));
    assert_unchanged(&initial(), set_open_action(false));
}

#[test]
fn maximizes_the_panel_bringing_it_out_and_keeps_it_maximized_across_tabs() {
    let state = apply(&initial(), toggle_expand_action());
    assert!(layout(&state).open && layout(&state).expanded);
    let next = open_pane(&open_pane(&state, "terminal"), "settings");
    assert!(layout(&next).expanded, "another tab shows in the same room");
    let back = apply(&next, toggle_expand_action());
    assert!(layout(&back).open && !layout(&back).expanded);
    expect_well_formed(layout(&back));
}

#[test]
fn keeps_one_width_for_every_conversation_clamped_and_without_nan() {
    assert_eq!(initial().side_flex, DEFAULT_SIDE_FLEX);
    let state = apply(&stack(&["terminal"]), side_flex_action(5.0));
    assert_eq!(state.side_flex, 5.0);
    assert_eq!(state.layout_by_conversation, stack(&["terminal"]).layout_by_conversation, "the width is no conversation's own");
    assert_unchanged(&state, side_flex_action(5.0));
    assert_eq!(apply(&state, side_flex_action(100.0)).side_flex, MAX_SIDE_FLEX);
    assert_eq!(apply(&state, side_flex_action(-1.0)).side_flex, MIN_SIDE_FLEX);
    assert_eq!(apply(&state, side_flex_action(f64::NAN)).side_flex, MIN_SIDE_FLEX);
    assert_eq!(CHAT_TILE_FLEX, 2.0);
}

// the strip

#[test]
fn keeps_the_order_of_every_tab_whatever_pane_it_is_of() {
    let state = agents(stack(&["terminal", "files"]), &["a"]);
    let order = ["files:page-1", "terminal:terminal-1", "subagent:a", "files:page-2"];
    let next = apply(&state, set_strip_action(&order, Some("files:page-2")));
    assert_eq!(layout(&next).strip, order);
    assert_eq!(layout(&next).shown.as_deref(), Some("files:page-2"));
    assert_eq!(layout(&next).panes, layout(&state).panes, "what is open is no matter of the order");
    assert_unchanged(&next, set_strip_action(&order, Some("files:page-2")));
}

#[test]
fn forgets_which_tab_it_showed_once_something_is_opened_or_selected() {
    let state = apply(&agents(stack(&["terminal", "files"]), &["a"]), set_strip_action(&["terminal:1", "files:1", "subagent:a"], Some("subagent:a")));
    for action in [open_action("files"), select_action("terminal"), open_review_action(2), SidePanesAction::OpenSubagent { conversation_id: cid(), subagent_id: "a".to_owned() }] {
        assert_eq!(layout(&apply(&state, action)).shown, None);
    }
    // Closing it is not opening another: that is for its neighbour to do.
    assert_eq!(layout(&apply(&state, close_subagent_action("a"))).shown.as_deref(), Some("subagent:a"));
}

#[test]
fn a_gone_tab_hands_over_to_the_next_one_along_then_back_then_to_none() {
    let strip = strs(&["a", "b", "c", "d"]);
    let after = |gone: &str, there: &[&str]| tab_after(&strip, gone, |tab| there.contains(&tab)).unwrap_or("-").to_owned();
    assert_eq!(after("b", &["a", "c", "d"]), "c");
    assert_eq!(after("b", &["a", "d"]), "d", "past another that went with it");
    assert_eq!(after("d", &["a", "b", "c"]), "c", "back from the end");
    assert_eq!(after("c", &["a"]), "a");
    assert_eq!(after("a", &[]), "-");
    assert_eq!(after("unknown", &["a", "b"]), "b", "one the strip never held goes back from its end");
}

// reviews

#[test]
fn gives_every_workspace_under_review_a_tab_and_goes_with_the_last() {
    let state = apply(&apply(&initial(), open_review_action(2)), open_review_action(1));
    assert_eq!(layout(&state).review_tabs, [2, 1]);
    assert_eq!(layout(&state).panes, ["review"]);
    assert!(pane_is_visible(layout(&state), "review"));
    assert_unchanged(&state, open_review_action(1));
    assert_unchanged(&state, close_review_action(3));
    let one = apply(&state, close_review_action(2));
    assert_eq!(layout(&one).review_tabs, [1]);
    expect_well_formed(layout(&one));
    let none = apply(&one, close_review_action(1));
    assert!(!pane_is_open(layout(&none), "review"));
    expect_well_formed(layout(&none));
    // Closing the pane takes them all.
    expect_well_formed(layout(&apply(&state, close_action("review"))));
}

// any order of things

#[test]
fn stays_well_formed_through_any_mix_of_opening_and_closing() {
    let pool = strs(&["plan", "preview:a", "preview:b", "terminal", "review", "files", "tasks", "settings", "history", "history:a", "subagent"]);
    let agent_ids = ["a", "b", "c"];
    // Doubles, as upstream's generator is: the product overflows 2^53 and rounds, and integers would walk elsewhere.
    let mut seed = 7.0_f64;
    let mut next = move || {
        seed = (seed * 1103515245.0 + 12345.0) % 2147483648.0;
        seed / 2147483648.0
    };
    let mut state = initial();
    for _ in 0..3000 {
        let pane = &pool[(next() * pool.len() as f64).floor() as usize];
        let agent = agent_ids[(next() * agent_ids.len() as f64).floor() as usize];
        let roll = next();
        state = if roll < 0.3 {
            open_pane(&state, pane)
        } else if roll < 0.4 {
            open_agent(&state, agent)
        } else if roll < 0.55 {
            apply(&state, close_action(pane))
        } else if roll < 0.6 {
            apply(&state, close_subagent_action(agent))
        } else if roll < 0.65 {
            apply(&state, retarget_action(agent, agent_ids[(next() * agent_ids.len() as f64).floor() as usize]))
        } else if roll < 0.7 {
            apply(&state, select_action(pane))
        } else if roll < 0.75 {
            apply(&state, toggle_action(pane))
        } else if roll < 0.8 {
            apply(&state, set_open_action(next() < 0.5))
        } else if roll < 0.85 {
            apply(&state, toggle_expand_action())
        } else {
            apply(&state, close_last_action())
        };
        expect_well_formed(layout(&state));
    }
}

// agents' tabs

#[test]
fn opens_one_subagent_tab_for_every_agent_each_shown_as_a_tab_of_its_own() {
    let first = open_agent(&stack(&["files"]), "a");
    assert_eq!(layout(&first).panes, ["files", "subagent"]);
    assert!(pane_is_visible(layout(&first), "subagent"));
    assert_eq!(shown_subagent(layout(&first)), Some("a"));
    let second = open_agent(&apply(&first, select_action("files")), "b");
    assert_eq!(layout(&second).panes, ["files", "subagent"]);
    assert_eq!(layout(&second).subagent_tabs, ["a", "b"]);
    assert_eq!(shown_subagent(layout(&second)), Some("b"));
    // Asking for an agent is asking to see it.
    assert!(pane_is_visible(layout(&second), "subagent"));
    expect_well_formed(layout(&second));
}

#[test]
fn selects_an_agents_tab_where_it_is_rather_than_adding_another() {
    let state = agents(initial(), &["a", "b", "c"]);
    let back = open_agent(&state, "a");
    assert_eq!(layout(&back).subagent_tabs, ["a", "b", "c"]);
    assert_eq!(shown_subagent(layout(&back)), Some("a"));
    assert_unchanged(&back, SidePanesAction::OpenSubagent { conversation_id: cid(), subagent_id: "a".to_owned() });
}

#[test]
fn shows_the_agent_to_the_right_of_a_closed_one_to_the_left_off_the_end_and_closes_the_tab_with_the_last() {
    let mut state = agents(stack(&["files"]), &["a", "b", "c"]);
    state = open_agent(&state, "b");
    state = apply(&state, close_subagent_action("b"));
    assert_eq!(layout(&state).subagent_tabs, ["a", "c"]);
    assert_eq!(shown_subagent(layout(&state)), Some("c"));
    state = apply(&state, close_subagent_action("c"));
    assert_eq!(shown_subagent(layout(&state)), Some("a"));
    expect_well_formed(layout(&state));
    state = apply(&state, close_subagent_action("a"));
    assert_eq!(layout(&state).panes, ["files"]);
    assert_eq!(shown_subagent(layout(&state)), None);
    assert_eq!(shown_tab(layout(&state)), Some("files"));
    expect_well_formed(layout(&state));
    assert_unchanged(&state, close_subagent_action("a"));
}

#[test]
fn leaves_the_shown_agent_alone_when_another_one_closes() {
    let state = agents(initial(), &["a", "b", "c"]);
    let next = apply(&state, close_subagent_action("a"));
    assert_eq!(layout(&next).subagent_tabs, ["b", "c"]);
    assert_eq!(shown_subagent(layout(&next)), Some("c"));
}

#[test]
fn drops_the_agents_with_the_tab_so_opening_it_again_starts_from_the_agent_asked_for() {
    let state = agents(stack(&["files"]), &["a", "b"]);
    let closed = apply(&state, close_action("subagent"));
    assert!(layout(&closed).subagent_tabs.is_empty());
    assert_eq!(shown_subagent(layout(&closed)), None);
    expect_well_formed(layout(&closed));
    let reopened = open_agent(&closed, "c");
    assert_eq!(layout(&reopened).subagent_tabs, ["c"]);
}

#[test]
fn points_a_tab_at_the_id_its_agent_settled_into_in_place_and_merges_it_into_a_tab_that_id_already_has() {
    let state = agents(initial(), &["call-a", "b", "call-a"]);
    let moved = apply(&state, retarget_action("call-a", "a"));
    assert_eq!(layout(&moved).subagent_tabs, ["a", "b"]);
    assert_eq!(shown_subagent(layout(&moved)), Some("a"));
    assert_eq!(layout(&moved).panes, layout(&state).panes);
    let merged = apply(&open_agent(&moved, "call-b"), retarget_action("call-b", "b"));
    assert_eq!(layout(&merged).subagent_tabs, ["a", "b"]);
    assert_eq!(shown_subagent(layout(&merged)), Some("b"));
    expect_well_formed(layout(&merged));
    assert_unchanged(&merged, retarget_action("gone", "a"));
    // So does its history.
    let history = open_pane(&apply(&state, set_strip_action(&["subagent:call-a", "history:call-a"], Some("history:call-a"))), "history:call-a");
    let moved = apply(&history, retarget_action("call-a", "a"));
    assert_eq!((layout(&moved).panes.clone(), shown_tab(layout(&moved))), (strs(&["subagent", "history:a"]), Some("history:a")));
    assert_eq!(layout(&moved).strip, ["subagent:a", "history:a"]);
    // Its place in the strip goes over with it, and so does being on show.
    let shown = apply(&state, set_strip_action(&["files:1", "subagent:call-a", "subagent:b"], Some("subagent:call-a")));
    let moved = apply(&shown, retarget_action("call-a", "a"));
    assert_eq!((layout(&moved).strip.clone(), layout(&moved).shown.as_deref()), (strs(&["files:1", "subagent:a", "subagent:b"]), Some("subagent:a")));
    let merged = apply(&shown, retarget_action("call-a", "b"));
    assert_eq!((layout(&merged).strip.clone(), layout(&merged).shown.as_deref()), (strs(&["files:1", "subagent:b"]), Some("subagent:b")));
}

#[test]
fn carries_a_drafts_agents_onto_the_conversation_it_becomes() {
    let open_draft_agent = |state: &SidePanesState, id: &str| apply(state, SidePanesAction::OpenSubagent { conversation_id: DRAFT.to_owned(), subagent_id: id.to_owned() });
    let draft = open_draft_agent(&open_draft_agent(&initial(), "a"), "b");
    let next = apply(&draft, adopt_action(DRAFT));
    assert_eq!(layout(&next).subagent_tabs, ["a", "b"]);
    assert_eq!(shown_subagent(layout(&next)), Some("b"));
}

// preview pages

#[test]
fn registers_previews_in_arrival_order_without_changing_any_layout() {
    let first = apply(&stack(&["terminal"]), register_action("b", None));
    let second = apply(&first, register_action("a", None));
    assert_eq!(second.layout_by_conversation, first.layout_by_conversation);
    assert_eq!(roster(&second), ["b", "a"]);
    assert_unchanged(&second, register_action("a", None));
    assert_eq!(roster(&open_pane(&second, "preview:a")), roster(&second));
}

#[test]
fn shows_one_page_at_a_time_in_the_one_preview_tab() {
    let state = stack(&["preview:a", "files", "preview:b"]);
    assert_eq!(layout(&state).panes, ["preview:b", "files"]);
    assert_eq!(shown_tab(layout(&state)), Some("preview:b"));
    assert_eq!(roster(&state), ["a", "b"], "both pages stay the conversation's");
}

#[test]
fn forgets_an_open_preview_deletes_an_empty_roster_and_shows_a_neighbour() {
    let next = apply(&stack(&["files", "preview:a"]), forget_action("a"));
    assert_eq!(layout(&next).panes, ["files"]);
    assert_eq!(shown_tab(layout(&next)), Some("files"));
    assert!(!next.preview_sessions.contains_key(CONVERSATION_ID));
}

#[test]
fn forgetting_a_hidden_preview_leaves_the_current_layout_alone() {
    let state = stack(&["preview:a", "preview:b"]);
    let next = apply(&state, forget_action("a"));
    assert_eq!(layout(&next), layout(&state));
    assert_eq!(roster(&next), ["b"]);
    assert_unchanged(&next, forget_action("unknown"));
}

#[test]
fn forgetting_an_unregistered_but_referenced_preview_still_closes_its_tab() {
    let state = SidePanesState { preview_sessions: BTreeMap::new(), ..stack(&["preview:a"]) };
    let next = apply(&state, forget_action("a"));
    assert!(layout(&next).panes.is_empty());
    assert_eq!(next.preview_sessions, state.preview_sessions);
}

#[test]
fn removes_a_conversation_layout_and_roster_but_retains_others_and_the_width() {
    let state = apply(&open_in(&stack(&["preview:a"]), "review", "other"), side_flex_action(5.0));
    let next = apply(&state, remove_action());
    assert!(!next.layout_by_conversation.contains_key(CONVERSATION_ID));
    assert!(!next.preview_sessions.contains_key(CONVERSATION_ID));
    assert_eq!(side_pane_layout_for(&next, Some("other")), side_pane_layout_for(&state, Some("other")));
    assert_eq!(next.side_flex, 5.0);
    assert_unchanged(&next, remove_action());
}

#[test]
fn removes_a_roster_only_conversation() {
    let state = apply(&initial(), register_action("a", None));
    assert_eq!(apply(&state, remove_action()), initial());
}

#[test]
fn carries_a_drafts_panel_onto_the_conversation_it_becomes_leaving_nothing_behind() {
    // A tab opened in a draft must follow the draft into the real conversation, and must not reappear in the next
    // brand-new one.
    let state = apply(&open_in(&open_in(&initial(), "files", DRAFT), "settings", DRAFT), SidePanesAction::ToggleExpand { conversation_id: DRAFT.to_owned() });
    let next = apply(&state, adopt_action(DRAFT));
    assert!(!next.layout_by_conversation.contains_key(DRAFT));
    assert_eq!(layout(&next).panes, ["files", "settings"]);
    assert_eq!(visible_pane(layout(&next)), Some("settings"));
    assert!(!layout(&next).expanded, "the chat it was sent from comes back into view");
}

#[test]
fn adopts_nothing_when_the_draft_never_opened_the_panel_and_never_adopts_onto_itself() {
    assert_unchanged(&initial(), adopt_action(DRAFT));
    let state = open_in(&initial(), "settings", DRAFT);
    assert_unchanged(&state, SidePanesAction::AdoptConversation { conversation_id: DRAFT.to_owned(), from: DRAFT.to_owned() });
}

#[test]
fn drops_a_preview_tab_while_adopting_so_a_draft_minted_session_id_cannot_follow() {
    // A page named after the placeholder id belongs to no conversation, so carrying its tab would leave it pointing at a
    // session nothing owns.
    let state = open_in(&open_in(&initial(), "files", DRAFT), "preview:__draft__#1", DRAFT);
    let next = apply(&state, adopt_action(DRAFT));
    assert_eq!(layout(&next).panes, ["files"]);
    assert_eq!(shown_tab(layout(&next)), Some("files"));
    assert!(next.preview_sessions.is_empty());
}

#[test]
fn carries_the_drafts_own_preview_page_which_is_already_named_after_the_conversation() {
    // The draft opens its page under the id it will materialize as, so the page and its roster entry are the
    // conversation's the moment it is real.
    let state = open_in(&initial(), &preview_pane_id(CONVERSATION_ID), DRAFT);
    assert_eq!(preview_sessions_for(&state, Some(DRAFT)), [CONVERSATION_ID]);
    let next = apply(&state, adopt_action(DRAFT));
    assert_eq!(layout(&next).panes, [preview_pane_id(CONVERSATION_ID)]);
    assert_eq!(roster(&next), [CONVERSATION_ID]);
    assert!(!next.preview_sessions.contains_key(DRAFT));
}

#[test]
fn files_each_page_under_the_workspace_it_was_opened_for_and_forgets_it_with_the_page() {
    let tab = format!("{CONVERSATION_ID}#tab_a");
    let mut state = apply(&initial(), register_action(CONVERSATION_ID, Some(2)));
    state = apply(&state, register_action(&tab, Some(3)));
    assert_eq!(roster(&state), [CONVERSATION_ID, tab.as_str()]);
    assert_eq!(preview_workspace_of(&state, CONVERSATION_ID), 2);
    assert_eq!(preview_workspace_of(&state, &tab), 3);
    // A page nobody placed is workspace 1's, and re-registering without a workspace keeps the one it has.
    assert_eq!(preview_workspace_of(&state, "unknown"), 1);
    assert_unchanged(&state, register_action(CONVERSATION_ID, None));

    state = apply(&state, forget_action(CONVERSATION_ID));
    assert_eq!(roster(&state), [tab.as_str()]);
    assert_eq!(preview_workspace_of(&state, CONVERSATION_ID), 1);
    assert_eq!(state.preview_workspaces.keys().collect::<Vec<_>>(), [&tab]);
}

#[test]
fn moves_a_page_to_another_workspace_and_refuses_a_number_that_names_none() {
    let state = apply(&initial(), register_action(CONVERSATION_ID, Some(1)));
    let moved = apply(&state, set_workspace_action(CONVERSATION_ID, 2));
    assert_eq!(preview_workspace_of(&moved, CONVERSATION_ID), 2);
    assert_unchanged(&moved, set_workspace_action(CONVERSATION_ID, 2));
    assert_unchanged(&moved, set_workspace_action(CONVERSATION_ID, 0));
}

#[test]
fn drops_a_removed_conversations_page_placements_with_its_roster() {
    let mut state = apply(&initial(), register_action(CONVERSATION_ID, Some(2)));
    state = apply(&state, SidePanesAction::RegisterPreview { conversation_id: "other".to_owned(), session_id: "other".to_owned(), workspace: Some(3) });
    state = apply(&state, remove_action());
    assert_eq!(state.preview_workspaces, BTreeMap::from([("other".to_owned(), 3)]));
}

#[test]
fn fills_the_conversations_own_page_first_and_opens_every_further_page_as_a_tab() {
    assert_eq!(new_preview_page_session_id(&[], "conv", "tab_x"), "conv");
    assert_eq!(new_preview_page_session_id(&strs(&["conv#tab_a"]), "conv", "tab_x"), "conv");
    assert_eq!(new_preview_page_session_id(&strs(&["conv"]), "conv", "tab_x"), "conv#tab_x");
}

// persistence

fn storage(raw: Option<&str>) -> UiStore {
    let mut store = UiStore::default();
    if let Some(raw) = raw {
        store.set(STORAGE_KEY, raw);
    }
    store
}

#[test]
fn round_trips_only_the_width_through_the_exact_storage_key() {
    assert_eq!(STORAGE_KEY, "korat.sidePanes.sideFlex");
    let mut store = storage(None);
    let state = apply(&stack(&["preview:a", "files"]), side_flex_action(4.5));
    persist_side_panes_state(&mut store, &state);
    assert_eq!(store.get(STORAGE_KEY), Some("4.5"));
    assert_eq!(load_side_panes_state(&store), SidePanesState { side_flex: 4.5, ..initial() });
}

#[test]
fn clamps_a_stored_width_and_ignores_what_is_not_one() {
    assert_eq!(load_side_panes_state(&storage(Some("100"))).side_flex, MAX_SIDE_FLEX);
    assert_eq!(load_side_panes_state(&storage(Some("-2"))).side_flex, MIN_SIDE_FLEX);
    for raw in [None, Some("{broken"), Some("null"), Some("[]"), Some(r#"{"review":3}"#), Some("\"3\""), Some("true")] {
        assert_eq!(load_side_panes_state(&storage(raw)), initial(), "{raw:?}");
    }
}

#[test]
fn sanitizes_the_width_on_write_as_well() {
    for (width, stored) in [(-3.0, MIN_SIDE_FLEX), (100.0, MAX_SIDE_FLEX), (f64::NAN, DEFAULT_SIDE_FLEX)] {
        let mut store = storage(None);
        persist_side_panes_state(&mut store, &SidePanesState { side_flex: width, ..initial() });
        assert_eq!(store.get_json::<f64>(STORAGE_KEY), Some(stored));
    }
}

#[test]
fn works_when_localstorage_does_not_exist() {
    // A store with no file behind it, which is what a data folder that can't be found gets.
    let mut store = UiStore::default();
    assert_eq!(load_side_panes_state(&store), initial());
    persist_side_panes_state(&mut store, &initial());
    assert!(store.flush().is_ok());
}

// Not upstream's: `dispatchSidePanes` lived in App.tsx, untested.

#[test]
fn keeps_the_state_for_the_apps_lifetime_and_persists_only_when_the_width_changes() {
    use std::sync::Arc;
    let dir = std::env::temp_dir().join(format!("korat-side-panes-test-{}", std::process::id()));
    let mut app = App::start(crate::StartOptions {
        identifier: "korat.test".to_owned(),
        version: "0.0.0".to_owned(),
        data_dir: dir.clone(),
        resource_dir: None,
        wake: Arc::new(|| {}),
        exit: Arc::new(|_| {}),
        show_window: Arc::new(|| {}),
    })
    .map_err(|error| format!("{error:?}"))
    .unwrap();

    // The first read loads the store; later ones don't go back to it.
    app.ui_store().set(STORAGE_KEY, "5");
    assert_eq!(app.side_panes().side_flex, 5.0);
    app.ui_store().set(STORAGE_KEY, "sentinel");
    assert_eq!(app.side_panes().side_flex, 5.0);

    // Opening, selecting and the like leave the store alone, and each dispatch sees the last.
    app.dispatch_side_panes(open_review_action(1));
    app.dispatch_side_panes(open_action("terminal"));
    app.dispatch_side_panes(set_open_action(false));
    assert_eq!(layout(app.side_panes()).panes, ["review", "terminal"]);
    assert!(!layout(app.side_panes()).open);
    assert_eq!(app.ui_store().get(STORAGE_KEY), Some("sentinel"));

    // A new width is stored, and the same one again isn't.
    app.dispatch_side_panes(side_flex_action(6.0));
    assert_eq!(app.ui_store().get(STORAGE_KEY), Some("6.0"));
    app.ui_store().set(STORAGE_KEY, "sentinel");
    app.dispatch_side_panes(side_flex_action(6.0));
    assert_eq!(app.ui_store().get(STORAGE_KEY), Some("sentinel"));

    drop(app);
    let _ = std::fs::remove_dir_all(dir);
}
