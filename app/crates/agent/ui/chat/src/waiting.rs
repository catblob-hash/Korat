//! The stable end-of-timeline activity surface for a live model round. Its light stays the
//! same one while the run is active; the calls in flight are layered onto it as one line each, for as long as each one lasts, and
//! the tasks still running beside the round as one more, which opens the tasks pane.

use std::collections::HashMap;
use std::hash::Hash;
use std::time::Instant;

use fluent::{CursorKind, TypeStyle, Weight};
use agent_client::model::ToolDescriptor;
use agent_client::prelude::*;
use agent_client::runs::util::{now_ms, parse_iso};
use agent_client::runs::{format_compact_token_count, LiveReasoningView, ModelRunRetryState};
use agent_pane_tasks::util::format_elapsed;
use agent_pane_files::links::elide_path;
use agent_ui_common::popover_menu::probe::say;

use crate::easing::{cubic_bezier, ease_in_out};
use crate::item::Item;
use crate::reveal::{advance, paint_characters, quantized};
use crate::rolling_number::rolling_number;
use crate::tool_view::{get_tool_presentation, is_hoisted_tool_call};

/// A light that breathes while the round goes on.
fn breathing_light(color: Color) -> E {
    const SECONDS: f32 = 1.6;
    const LIGHT: f32 = 7.0;
    custom(move |_: &mut App, ui: &mut Ui<'_>, r: Rect| {
        let still = fluent::reduced_motion();
        let phase = if still { 0.0 } else { (ui.time / SECONDS).rem_euclid(1.0) };
        let lift = ease_in_out(1.0 - (2.0 * phase - 1.0).abs());
        ui.fill(rect(r.x + (r.w - LIGHT) * 0.5, r.y + (r.h - LIGHT) * 0.5, LIGHT, LIGHT), LIGHT * 0.5, color.fade(1.0 - 0.6 * lift));
        if !still {
            ui.repaint_after(1.0 / 30.0);
        }
    })
    .size(14.0, LINE)
    .shrink0()
    .pass_through()
}

/// The light is drawn one text line tall, so the line height is pinned.
const LINE: f32 = 16.0;
/// `.stream-waiting__activity`.
const ACTIVITY: TypeStyle = TypeStyle { size: 11.5, line: LINE, weight: Weight::Semibold, mono: false, italic: false, serif: false };
/// `.stream-waiting__activity-target` and `-count`.
const FIGURE: TypeStyle = TypeStyle { size: 10.5, line: 15.75, weight: Weight::Regular, mono: true, italic: false, serif: false };
/// `.stream-waiting__retry-message`.
const RETRY_MESSAGE: TypeStyle = TypeStyle { size: 10.0, line: 14.0, weight: Weight::Regular, mono: false, italic: false, serif: false };

/// One in-flight call, reduced to the line the indicator narrates it with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolActivity {
    pub id: String,
    pub tool_name: String,
    pub title: String,
    pub target: Option<String>,
    /// The target is a path, drawn so that it gives way in the middle.
    pub target_is_path: bool,
}

/// Every call the timeline hoisted onto this indicator, in timeline order.
///
/// Usually there is exactly one: the host runs a round's calls one after the other. Async tools are the exception that makes this a list:
/// `web_search` and `web_fetch` are dispatched and only collected at the round's settlement point, so a later call really can be running
/// beside them. Narrating only the newest would leave the others with no surface at all, since their blocks are hoisted too.
pub fn tool_activities(contexts: &[Item<'_>], tools: &[ToolDescriptor], explanations: &HashMap<String, String>) -> Vec<ToolActivity> {
    contexts
        .iter()
        .filter_map(|context| {
            let tool = context.tool().filter(is_hoisted_tool_call)?;
            let descriptor = tools.iter().find(|candidate| candidate.name == tool.tool_name);
            let presentation = get_tool_presentation(&tool, descriptor, explanations.get(tool.id).map(String::as_str), None);
            Some(ToolActivity { id: tool.id.to_owned(), tool_name: tool.tool_name.to_owned(), title: presentation.title, target: presentation.target, target_is_path: presentation.target_is_path })
        })
        .collect()
}

fn activity_label(activity: &ToolActivity) -> String {
    match &activity.target {
        Some(target) => format!("{} {target}", activity.title),
        None => activity.title.clone(),
    }
}

/// The line that opens the tasks pane; drawn only when there is a pane to open.
pub fn tasks_label(running_task_count: usize, can_open: bool) -> Option<String> {
    if running_task_count == 0 || !can_open {
        return None;
    }
    Some(if running_task_count == 1 { t("1 个任务正在运行", "1 task running").to_owned() } else { tf("{count} 个任务正在运行", "{count} tasks running", &[("count", &running_task_count)]) })
}

pub fn retry_label(notice: &ModelRunRetryState) -> String {
    tf("连接中断，正在第 {attempt}/{max} 次重试", "Connection interrupted; retrying {attempt}/{max}", &[("attempt", &notice.attempt), ("max", &notice.max_attempts)])
}

/// What a screen reader was told. Fluent has no accessibility tree yet, so this is what a test reads, and what one will say.
pub fn announced_label(thinking: bool, activities: &[ToolActivity], tasks: Option<&str>) -> String {
    let mut parts: Vec<String> = Vec::new();
    if thinking {
        parts.push(t("正在思考", "Thinking").to_owned());
    }
    parts.extend(activities.iter().map(activity_label));
    if parts.is_empty() {
        parts.push(t("模型正在生成", "Model is generating").to_owned());
    }
    if let Some(tasks) = tasks {
        parts.push(tasks.to_owned());
    }
    parts.join(t("；", "; "))
}

/// Both figures are there whatever the provider: how long the round has been thinking, on a clock of its own, and how many tokens it has
/// thought, which is an estimate when the provider reports nothing until the round ends.
pub fn thinking_figures(thinking: &LiveReasoningView, now: i64) -> (Option<String>, String) {
    let elapsed = parse_iso(&thinking.started_at).map(|started| format_elapsed(now - started));
    (elapsed, tf("{tokens} token", "{tokens} tokens", &[("tokens", &format_compact_token_count(thinking.tokens))]))
}

pub struct WaitingProps {
    pub tools: Rc<Vec<ToolDescriptor>>,
    /// Reasoning the live round is doing right now. Encrypted reasoning with no summary never reaches the timeline as a card, so this line
    /// is the only place it is visible while it happens; plaintext reasoning is narrated here too, so the two read the same from outside.
    pub thinking: Option<LiveReasoningView>,
    /// Transient "request failed, retrying" hint for the live round.
    pub retry_notice: Option<ModelRunRetryState>,
    /// Rows the tasks pane lists as running. Narrated as one more line, which opens that pane; drawn only when there is a pane to open.
    pub running_task_count: usize,
    pub on_open_tasks: Option<Handler<App>>,
}

/// `stream-waiting-activity-in`: a line slides and fades in once, when it appears.
fn activity_in(line: E, key: impl Hash) -> E {
    const SECONDS: f32 = 0.22;
    let born = use_state(("stream-waiting-in", hash_key(key)), Instant::now).get();
    let t = born.elapsed().as_secs_f32() / SECONDS;
    if t >= 1.0 {
        return line;
    }
    repaint();
    let eased = cubic_bezier(0.2, 0.75, 0.25, 1.0, t);
    line.opacity(eased).left(-4.0 * (1.0 - eased))
}

/// The dots that say it has not finished. `stream-waiting-dot`, with each dot a little behind the last.
fn dots(color: Color) -> E {
    custom(move |_: &mut App, ui: &mut Ui<'_>, r: Rect| {
        const SECONDS: f32 = 1.2;
        const DOT: f32 = 2.5;
        let still = fluent::reduced_motion();
        for index in 0..3 {
            let phase = if still { 0.3 } else { ((ui.time - index as f32 * 0.14) / SECONDS).rem_euclid(1.0) };
            // 0%, 60%, 100% at rest and 30% at the top, eased over each stretch.
            let lift = if phase < 0.3 { ease_in_out(phase / 0.3) } else if phase < 0.6 { 1.0 - ease_in_out((phase - 0.3) / 0.3) } else { 0.0 };
            let x = r.x + index as f32 * (DOT + 2.0);
            let y = r.y + (r.h - DOT) * 0.5 - 2.0 * lift;
            ui.fill(rect(x, y, DOT, DOT), DOT * 0.5, color.fade(0.28 + 0.72 * lift));
        }
        if !still {
            ui.repaint_after(1.0 / 30.0);
        }
    })
    .size(3.0 * 2.5 + 2.0 * 2.0, 5.0)
    .shrink0()
    .pass_through()
}

const PULSE_SECONDS: f32 = 1.9;

/// How much of its colour `.pulse-text` gives a point `x` px into a line `width` wide at `time`: half strength but for a highlight in the
/// middle of a gradient 3.2 boxes wide, whose position runs across the box every 1.9 seconds.
pub fn pulse_alpha(x: f32, width: f32, time: f32) -> f32 {
    let position = 1.0 - ease_in_out((time / PULSE_SECONDS).rem_euclid(1.0));
    let centre = 1.6 * width - 2.2 * width * position;
    0.5 + 0.5 * (1.0 - (x - centre).abs() / (0.448 * width.max(1.0))).clamp(0.0, 1.0)
}

/// The verb, which is the only thing on a waiting line that pulses. It never gives way (`flex: 0 0 auto`); what the line has no room for is
/// the target's to lose.
fn pulse_label(value: &str, color: Color) -> E {
    let (painted, measured) = (value.to_owned(), value.to_owned());
    custom(move |_: &mut App, ui: &mut Ui<'_>, r: Rect| {
        let width = advance(ui, &painted, &ACTIVITY);
        let time = ui.time;
        if fluent::reduced_motion() {
            ui.label(r.x, r.y + (r.h - ACTIVITY.line) * 0.5, &painted, &ACTIVITY, color);
            return;
        }
        paint_characters(ui, r.x, r.y + (r.h - ACTIVITY.line) * 0.5, &painted, 0, &ACTIVITY, |centre| color.fade(quantized(pulse_alpha(centre, width, time))));
        ui.repaint_after(1.0 / 30.0);
    })
    .measure_key(value)
    .measure(move |_: &mut App, ui: &mut Ui<'_>, _, _| (advance(ui, &measured, &ACTIVITY), ACTIVITY.line))
    .shrink0()
    .pass_through()
}

/// `PathText`, sized to the path itself. `agent_ui_common::path_text` fits a path to half a pixel less than its box, and sizes the box to the
/// path's width rounded up, so a path that has the room still loses a directory whenever that rounding is under half a pixel.
fn path_target(key: impl Hash, path: &str, color: Color) -> E {
    let (painted, measured) = (path.to_owned(), path.to_owned());
    let leaf = custom(move |_: &mut App, ui: &mut Ui<'_>, r: Rect| {
        let shown = if ui.measure(&painted, &FIGURE) <= r.w + 0.5 {
            painted.clone()
        } else {
            ui.line_was_cut(r, &painted);
            elide_path(&painted, &mut |candidate| ui.measure(candidate, &FIGURE) <= r.w - 0.5)
        };
        ui.label_ellipsis(r.x, r.y + (r.h - FIGURE.line) * 0.5, r.w, &shown, &FIGURE, color);
    })
    .measure_key(path)
    .measure(move |_: &mut App, ui: &mut Ui<'_>, known, avail: f32| (known.unwrap_or_else(|| ui.measure(&measured, &FIGURE).ceil().min(avail)), FIGURE.line))
    .min_w(0.0)
    .pass_through();
    div().key(key).min_w(0.0).with_style(|s| s.flex_shrink = 1.0).tooltip(path.to_owned()).child(leaf)
}

/// The waiting line for one call: what it is doing, what it is doing it to, and the dots. Only the verb pulses: the target and the dots keep
/// painting in their own colour.
fn tool_activity_line(k: u64, activity: &ToolActivity, pulse: Color, dot: Color) -> E {
    let t_ = theme();
    say(&activity.title);
    let target = activity.target.as_ref().map(|target| {
        say(target);
        if activity.target_is_path {
            path_target(("stream-waiting-target", k, activity.id.as_str()), target, t_.text_tertiary)
        } else {
            text(target.clone()).ty(FIGURE).color(t_.text_tertiary).ellipsis().tooltip(target.clone()).with_style(|s| s.flex_shrink = 1.0)
        }
    });
    let line = row().items_center().gap(5.0).min_w(0.0).clip().child(pulse_label(&activity.title, pulse)).child(target).child(dots(dot));
    activity_in(line, ("activity", k, activity.id.as_str()))
}

/// The waiting line for reasoning. Same shape as a call's line (pulsing verb, then the figures it has to report, then the dots) because from
/// the outside thinking and calling a tool are the same kind of wait.
fn thinking_activity_line(k: u64, thinking: &LiveReasoningView, label: &str, pulse: Color, dot: Color) -> E {
    let t_ = theme();
    let (elapsed, tokens) = thinking_figures(thinking, now_ms());
    say(label);
    if let Some(elapsed) = &elapsed {
        say(elapsed);
    }
    say(&tokens);
    let line = row()
        .items_center()
        .gap(5.0)
        .min_w(0.0)
        .clip()
        .child(pulse_label(label, pulse))
        .child(elapsed.map(|elapsed| row().shrink0().child(rolling_number(("stream-waiting-clock", k), &elapsed, FIGURE, t_.text_tertiary))))
        .child(row().shrink0().child(rolling_number(("stream-waiting-tokens", k), &tokens, FIGURE, t_.text_tertiary)))
        .child(dots(dot));
    activity_in(line, ("thinking", k))
}

/// The tasks line's key, for a test and for nothing else.
pub fn tasks_line_key(key: u64) -> (&'static str, u64) {
    ("stream-waiting-tasks", key)
}

pub fn stream_waiting_indicator(key: impl Hash, contexts: &[Item<'_>], props: WaitingProps) -> E {
    let t_ = theme();
    let k = hash_key(key);
    let WaitingProps { tools, thinking, retry_notice, running_task_count, on_open_tasks } = props;
    // `useSyncExternalStore` for the explanations: a view has no `App` to read them from, so a leaf copies this frame's into state, and the
    // next frame's view reads them. Keyed by the indicator, so they go when it does.
    let explanations = use_state(("stream-waiting-explanations", k), HashMap::<String, String>::new);
    let activities = explanations.with(|known| tool_activities(contexts, &tools, known));
    let ids: Vec<String> = activities.iter().map(|activity| activity.id.clone()).collect();
    let reader = (!ids.is_empty()).then(|| {
        let known = explanations.clone();
        custom(move |app: &mut App, _: &mut Ui<'_>, _| {
            for id in &ids {
                if let Some(explanation) = app.tool_explanation(id, None, None)
                    && known.with(|known| known.get(id) != Some(&explanation))
                {
                    known.update(|known| known.insert(id.clone(), explanation));
                }
            }
        })
        .size(1.0, 1.0)
        .absolute()
        .pass_through()
    });

    let (muted, pulse_color) = (t_.text_secondary, t_.text_primary);
    let frame = |retrying: bool| row().key(("stream-waiting", k)).mt(12.0).py(2.0).px(3.0).items_center().gap(6.0).min_w(0.0).role(Role::Status).aria_live(Live::Polite).child(breathing_light(if retrying { t_.caution } else { t_.success }));

    if let Some(notice) = retry_notice {
        let label = retry_label(&notice);
        say(&label);
        say(&notice.message);
        let (pulse, tone) = (t_.caution, t_.caution);
        let line = row().items_center().gap(5.0).min_w(0.0).clip().child(pulse_label(&label, pulse)).child(dots(tone));
        return frame(true)
            .aria_label(label.as_str())
            .child(reader)
            .child(activity_in(line, ("retry", k)))
            .child(text(notice.message.clone()).ty(RETRY_MESSAGE).color(t_.caution.fade(0.8)).ellipsis().tooltip(notice.message.clone()).with_style(|s| s.flex_shrink = 1.0));
    }

    let tasks = tasks_label(running_task_count, on_open_tasks.is_some());
    let narrating = thinking.is_some() || !activities.is_empty();
    let lines = (narrating || tasks.is_some()).then(|| {
        let thinking_line = thinking.as_ref().map(|thinking| thinking_activity_line(k, thinking, t("正在思考", "Thinking"), pulse_color, muted));
        // A running shell call is its line alone; what it prints is on the task page.
        let tool_lines = activities.iter().map(|activity| tool_activity_line(k, activity, pulse_color, muted));
        let tasks_line = tasks.as_ref().zip(on_open_tasks.clone()).map(|(label, open)| {
            say(label);
            let line = row().key(tasks_line_key(k)).self_start().min_w(0.0).max_w_full().cursor(CursorKind::Hand).on_click(move |app: &mut App| open(app)).child(text(label.clone()).ty(ACTIVITY).color(t_.accent).ellipsis());
            activity_in(line, ("tasks", k))
        });
        col().min_w(0.0).gap(3.0).child(thinking_line).children(tool_lines).child(tasks_line)
    });
    let announced = announced_label(thinking.is_some(), &activities, tasks.as_deref());
    say(&announced);
    frame(false).aria_label(announced).child(reader).child(lines)
}

trait MaxFull {
    fn max_w_full(self) -> Self;
}

impl MaxFull for E {
    fn max_w_full(self) -> Self {
        self.with_style(|s| s.max_size.width = taffy::style::Dimension::percent(1.0))
    }
}
