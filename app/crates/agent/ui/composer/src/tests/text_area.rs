//! The text area: the send and newline shortcuts of `App.tsx`, pastes, and the input method's paths, which no real
//! IME has been through on this stack, so they are pinned here as far as a script can.

use super::rig::{Rig, CONV};
use crate::attach::ClipboardContents;
use crate::editor::textarea_key;
use agent_client::prelude::*;

fn long() -> String {
    (0..30).map(|index| format!("line {index} {}", "x".repeat(40))).collect::<Vec<_>>().join("\n")
}

fn paste(rig: &mut Rig, text: &str) {
    rig.clipboard.0 = Some(text.to_owned());
    rig.press_with(Key::Char('v'), false, true);
}

fn ready() -> Rig {
    let mut rig = Rig::new();
    rig.frame();
    rig.focus_text_area();
    rig
}

#[test]
fn typing_writes_the_draft_and_enter_sends_it() {
    let mut rig = ready();
    rig.type_text("hello");
    assert_eq!(rig.draft(), "hello");
    rig.press(Key::Enter);
    rig.until("the run to start", |rig| rig.host.count("run_model") == 1);
    let request = rig.host.last("run_model").unwrap();
    let contexts = request["request"]["contexts"].as_array().unwrap();
    assert_eq!(contexts.last().unwrap()["content"], "hello");
    assert_eq!(rig.draft(), "", "sending clears the box");
    rig.host.release_runs();
}

#[test]
fn shift_enter_breaks_the_line_and_the_bindings_can_change_places() {
    let mut rig = ready();
    rig.type_text("a");
    rig.press_with(Key::Enter, true, false);
    rig.type_text("b");
    assert_eq!(rig.draft(), "a\nb");
    assert_eq!(rig.host.count("run_model"), 0);

    rig.app.doc.global_settings.appearance.send_shortcut = vec!["Shift".to_owned(), "Enter".to_owned()];
    rig.app.doc.global_settings.appearance.newline_shortcut = vec!["Enter".to_owned()];
    rig.frame();
    rig.press(Key::Enter);
    assert_eq!(rig.draft(), "a\nb\n");
    assert_eq!(rig.host.count("run_model"), 0);
    rig.press_with(Key::Enter, true, false);
    rig.until("the run to start", |rig| rig.host.count("run_model") == 1);
    rig.host.release_runs();
}

#[test]
fn the_command_chord_only_does_something_when_it_is_bound() {
    let mut rig = ready();
    rig.type_text("a");
    rig.press_with(Key::Enter, false, true);
    assert_eq!(rig.draft(), "a");
    assert_eq!(rig.host.count("run_model"), 0);
}

#[test]
fn composition_is_not_text_until_it_is_committed_and_its_enter_sends_nothing() {
    let mut rig = ready();
    rig.input.ime_preedit = Some("ni'hao".to_owned());
    rig.frame();
    rig.frame();
    assert_eq!(rig.draft(), "", "what is being composed is only shown");
    // A key that reaches the window mid-composition is the input method's.
    rig.press(Key::Enter);
    rig.press(Key::Backspace);
    assert_eq!(rig.host.count("run_model"), 0);

    // The commit and the Enter that confirmed it can land together.
    rig.input.ime_preedit = None;
    rig.input.ime_commit = Some("你好".to_owned());
    rig.input.keys.push(fluent::ui::KeyPress { key: Key::Enter, shift: false, cmd: false, alt: false, ctrl: false });
    rig.frame();
    rig.frame();
    assert_eq!(rig.draft(), "你好", "committed once, and not sent");
    assert_eq!(rig.host.count("run_model"), 0);
    rig.frame();
    assert_eq!(rig.draft(), "你好", "a commit applies exactly once");
    rig.press(Key::Enter);
    rig.until("the run to start", |rig| rig.host.count("run_model") == 1);
    rig.host.release_runs();
}

#[test]
fn composition_replaces_a_selection_as_it_starts_and_ends_with_the_focus() {
    let mut rig = ready();
    rig.type_text("abc");
    rig.press_with(Key::Char('a'), false, true);
    rig.input.ime_preedit = Some("x".to_owned());
    rig.frame();
    rig.frame();
    assert_eq!(rig.draft(), "");
    // Focus moves away mid-composition: nothing was committed, and nothing of it stays.
    rig.input.ime_preedit = None;
    rig.click_at(5.0, 5.0);
    rig.frame();
    rig.focus_text_area();
    rig.type_text("ok");
    assert_eq!(rig.draft(), "ok");
}

#[test]
fn the_box_grows_with_its_text_up_to_where_it_scrolls() {
    let mut rig = ready();
    let one = rig.rect(textarea_key()).h;
    assert_eq!(one, 29.0);
    for _ in 0..3 {
        rig.press_with(Key::Enter, true, false);
    }
    rig.settle(10);
    let four = rig.rect(textarea_key()).h;
    assert!(four > one, "{four}");
    for _ in 0..30 {
        rig.input.keys.push(fluent::ui::KeyPress { key: Key::Enter, shift: true, cmd: false, alt: false, ctrl: false });
    }
    rig.frame();
    rig.settle(10);
    assert_eq!(rig.rect(textarea_key()).h, 180.0);
}

#[test]
fn each_conversation_keeps_its_own_draft_and_the_box_follows_one_changed_from_outside() {
    let mut rig = ready();
    rig.type_text("mine");
    rig.app.set_composer_draft("elsewhere", "theirs");
    rig.frame();
    assert_eq!(rig.draft(), "mine");
    rig.app.set_composer_draft(CONV, "put back from a message");
    rig.frame();
    rig.frame();
    rig.type_text("!");
    assert_eq!(rig.draft(), "put back from a message!", "the caret ends up after what came in");
}

#[test]
fn undo_takes_back_typing_as_one_step_and_a_paste_as_another() {
    let mut rig = ready();
    rig.type_text("one");
    rig.type_text(" two");
    paste(&mut rig, &long());
    let all = format!("one two{}", long());
    assert_eq!(rig.draft(), all);
    rig.press_with(Key::Char('z'), false, true);
    assert_eq!(rig.draft(), "one two");
    rig.press_with(Key::Char('z'), true, true);
    assert_eq!(rig.draft(), all);
    rig.press_with(Key::Char('z'), false, true);
    rig.press_with(Key::Char('z'), false, true);
    assert_eq!(rig.draft(), "");
}

#[test]
fn a_paste_goes_in_as_it_is_however_long() {
    let mut rig = ready();
    rig.type_text("ab");
    rig.press(Key::Left);
    // CRLF becomes the LF a text box would have held.
    paste(&mut rig, &long().replace('\n', "\r\n"));
    assert_eq!(rig.draft(), format!("a{}b", long()));
    rig.type_text("!");
    assert_eq!(rig.draft(), format!("a{}!b", long()), "the caret was left after what was pasted");
    // What is copied is what is there.
    rig.press_with(Key::Char('a'), false, true);
    rig.press_with(Key::Char('c'), false, true);
    assert_eq!(rig.clipboard.0.as_deref(), Some(format!("a{}!b", long()).as_str()));
    rig.press(Key::Enter);
    rig.until("the run to start", |rig| rig.host.count("run_model") == 1);
    let request = rig.host.last("run_model").unwrap();
    assert_eq!(request["request"]["contexts"].as_array().unwrap().last().unwrap()["content"], format!("a{}!b", long()));
    rig.host.release_runs();
}

#[test]
fn a_clipboard_picture_is_attached_and_a_clipboard_with_both_keeps_its_text() {
    let mut rig = ready();
    // Only a picture: nothing lands in the box.
    *rig.system_clipboard.borrow_mut() = ClipboardContents { image: Some((vec![200; 16], 2, 2)), paths: Vec::new() };
    rig.clipboard.0 = None;
    rig.press_with(Key::Char('v'), false, true);
    rig.until("the picture to arrive", |rig| rig.app.composer().image_drafts.get(CONV).is_some_and(|images| images.len() == 1));
    assert_eq!(rig.draft(), "");
    let image = rig.app.composer().image_drafts[CONV][0].clone();
    assert_eq!(image.name, "image.png");

    // Both: the text keeps going where text goes, and the file rides along.
    let file = rig.repo.join("notes.md");
    std::fs::write(&file, "# notes").unwrap();
    *rig.system_clipboard.borrow_mut() = ClipboardContents { image: None, paths: vec![file] };
    paste(&mut rig, "notes.md");
    assert_eq!(rig.draft(), "notes.md");
    rig.until("the file to arrive", |rig| rig.app.composer().file_drafts.get(CONV).is_some_and(|files| files.len() == 1));
}

#[test]
fn a_held_composer_takes_no_input() {
    let mut rig = ready();
    rig.type_text("before");
    agent_pane_git::git_controller(&mut rig.app).acquire_mutation_lease(CONV, &[CONV.to_owned()]);
    rig.frame();
    rig.frame();
    rig.type_text(" after");
    assert_eq!(rig.draft(), "before");
    agent_pane_git::git_controller(&mut rig.app).release_mutation_lease(CONV);
}

#[test]
fn pressing_the_send_button_leaves_the_focus_in_the_box() {
    let mut rig = ready();
    rig.type_text("first");
    rig.click(crate::send_button_key());
    rig.until("the run to start", |rig| rig.host.count("run_model") == 1);
    rig.type_text("next");
    assert_eq!(rig.draft(), "next");
    rig.host.release_runs();
}

#[test]
fn clicking_elsewhere_takes_the_focus_and_the_mention_brings_it_back_with_the_caret_after_it() {
    let mut rig = ready();
    rig.type_text("look");
    rig.click_at(5.0, 5.0);
    rig.type_text("lost");
    assert_eq!(rig.draft(), "look");
    crate::put_mention_in_composer(&mut rig.app, CONV, "@src/main.rs:12");
    rig.frame();
    rig.frame();
    rig.type_text(" here");
    assert_eq!(rig.draft(), "look\n@src/main.rs:12 here");
}
