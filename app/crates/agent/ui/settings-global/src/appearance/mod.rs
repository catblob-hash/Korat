//! The Appearance page: the whole app's theme and language, and how the Agent's messages and code look.

mod local_model;

use std::sync::Arc as StdArc;

use agent_client::appearance::*;
use agent_client::i18n::Lang;
use agent_client::model::{AppearancePreferences, ThemePreference};
use agent_client::prelude::*;
use agent_client::shortcuts::{bindings_conflict, shortcut_key_caps};
use agent_client::look::{self, Look};

pub use local_model::{local_model_settings, local_model_status, unmount as local_model_unmount, LocalModelPage};

use crate::effects::palette_of;
use crate::logic::store;
use crate::widgets::*;

#[derive(Default)]
pub struct AppearancePage {
    pub font_size_draft: Option<u32>,
}

fn page_state(app: &mut App) -> &mut AppearancePage {
    app.local::<AppearancePage>()
}

pub fn unmount(app: &mut App) {
    *page_state(app) = AppearancePage::default();
}

fn set(app: &mut App, f: impl FnOnce(&mut AppearancePreferences)) {
    store::change(app, move |doc| f(&mut doc.global_settings.appearance));
}

/// `nextNonCollidingShortcut`.
pub fn next_non_colliding_shortcut(binding: &[String]) -> Vec<String> {
    composer_shortcut_choices().into_iter().find(|c| !bindings_conflict(c, binding)).unwrap_or_else(|| vec!["Enter".to_owned()])
}

pub fn set_send_shortcut(app: &mut App, send: Vec<String>) {
    set(app, move |a| {
        if bindings_conflict(&send, &a.newline_shortcut) {
            a.newline_shortcut = next_non_colliding_shortcut(&send);
        }
        a.send_shortcut = send;
    });
}

pub fn set_newline_shortcut(app: &mut App, candidate: Vec<String>) {
    set(app, move |a| {
        a.newline_shortcut = if bindings_conflict(&candidate, &a.send_shortcut) { next_non_colliding_shortcut(&a.send_shortcut) } else { candidate };
    });
}

/// The review pane's sample in miniature: a few lines with one rewritten, so syntax colours, the bands for a removed and an
/// added line and the mark for what changed are all in view at once. Every sample is the same five lines tall, and a line too
/// long for the block is cut short.
fn code_theme_preview(theme_data: &CodeTheme) -> E {
    let p = palette_of(theme_data);
    let (line, word) = match theme_data.scheme {
        CodeThemeScheme::Day => (0.13, 0.28),
        CodeThemeScheme::Night => (0.17, 0.36),
    };
    let fg = p.foreground;
    type Run = (&'static str, Color, bool);
    let lines: [(&str, Option<bool>, Vec<Run>); 5] = [
        ("1", None, vec![("// Greets a visitor by name.", p.comment, false)]),
        ("2", None, vec![("function ", p.keyword, false), ("greet", p.function, false), ("(name: ", fg, false), ("string", p.type_, false), (", times = ", fg, false), ("1", p.number, false), (") {", fg, false)]),
        ("3", Some(false), vec![("  return ", p.keyword, false), ("\"", p.string, true), ("Hello, ", p.string, false), ("\"", p.string, true), (" + ", fg, true), ("name;", fg, false)]),
        ("3", Some(true), vec![("  return ", p.keyword, false), ("`", p.string, true), ("Hello, ", p.string, false), ("${", p.string, true), ("name", p.string, false), ("}!`", p.string, true), (".repeat(times)", fg, true), (";", fg, false)]),
        ("4", None, vec![("}", fg, false)]),
    ];
    // A theme with no ground of its own is seen on the app's.
    let ground = if p.adaptive { look::get().code[usize::from(theme_data.scheme == CodeThemeScheme::Night)] } else { p.background };
    let mut block = col().py(8.0).radius(8.0).border(fg.with_alpha(0.14)).bg(ground).clip().pass_through().aria_hidden(true);
    for (number, added, runs) in lines {
        let hue = added.map(|a| if a { p.added } else { p.removed });
        let sign = added.map_or(" ", |a| if a { "+" } else { "-" });
        // Layout trims the spaces a line ends in, and a run's are part of the sample: a word joiner after them keeps them inside the line.
        let body = row().flex1().min_w(0.0).clip().child(text(sign).ty(MONO_SMALL).color(hue.unwrap_or(fg)).w(14.0).nowrap()).children(runs.into_iter().map(|(run, color, marked)| text(format!("{run}\u{2060}")).ty(MONO_SMALL).color(color).nowrap().shrink0().when(marked, |e| e.radius(3.0).bg(hue.unwrap_or(fg).with_alpha(word)))));
        block = block.child(row().h(19.0).items_center().map(|e| match hue {
            Some(h) => e.bg(h.with_alpha(line)),
            None => e,
        }).child(row().pl(14.0).pr(10.0).shrink0().child(text(number).ty(MONO_SMALL).color(hue.unwrap_or(p.line_number)).nowrap())).child(body));
    }
    block
}

fn code_theme_column(scheme: CodeThemeScheme, stored: &str, label: &str) -> E {
    let themes = code_themes_for(scheme);
    let selected = code_theme_for(stored, scheme);
    let index = themes.iter().position(|t| t.id == selected.id).unwrap_or(0);
    let names: Vec<Arc<str>> = themes.iter().map(|t| Arc::from(t.name)).collect();
    let ids: Vec<&'static str> = themes.iter().map(|t| t.id).collect();
    col().flex1().min_w(280.0).gap(8.0).child(select::<App>(("code-theme", scheme as u8), names, index, move |app, i| {
        let id = ids[i].to_owned();
        set(app, move |a| match scheme {
            CodeThemeScheme::Day => a.code_theme_day = id,
            CodeThemeScheme::Night => a.code_theme_night = id,
        });
    }).aria_label(label)).child(code_theme_preview(selected))
}

fn shortcut_select(key: &'static str, label: &str, value: &[String], choices: Vec<Vec<String>>, on_change: impl Fn(&mut App, Vec<String>) + 'static) -> E {
    let names: Vec<Arc<str>> = choices.iter().map(|c| Arc::from(shortcut_key_caps(c, None).join(" + "))).collect();
    let selected = choices.iter().position(|c| c.join("+") == value.join("+")).unwrap_or(0);
    let on_change = StdArc::new(on_change);
    row().gap(9.0).items_center().justify_end().child(select::<App>(("composer-shortcut", key), names, selected, move |app, i| on_change(app, choices[i].clone())).w(142.0).aria_label(label)).child(row().gap(4.0).aria_hidden(true).children(shortcut_key_caps(value, None).into_iter().map(|cap| keycap(cap).min_w(24.0).h(22.0).px(6.0))))
}

/// The slider of the message size. It commits on release, as persisting every pixel of a drag would be wasteful.
fn font_size_slider(value: u32, committed: u32) -> E {
    let t_ = theme();
    let span = (MAX_MESSAGE_FONT_SIZE - MIN_MESSAGE_FONT_SIZE) as f32;
    let fraction = (value - MIN_MESSAGE_FONT_SIZE) as f32 / span;
    let from_x = move |e: &PointerEvent| clamp_message_font_size((MIN_MESSAGE_FONT_SIZE as f32 + ((e.x - e.rect.x) / e.rect.w.max(1.0)).clamp(0.0, 1.0) * span) as f64);
    let track = row()
        .key("font-size-slider")
        .h(22.0)
        .w_full()
        .items_center()
        .cursor(CursorKind::Hand)
        .aria_label(t("消息字号", "Message font size"))
        .aria_value(f64::from(value), f64::from(MIN_MESSAGE_FONT_SIZE), f64::from(MAX_MESSAGE_FONT_SIZE))
        .on_pointer(move |app: &mut App, e: PointerEvent| {
            let next = from_x(&e);
            page_state(app).font_size_draft = Some(next);
            repaint();
            if e.phase == Phase::Up {
                page_state(app).font_size_draft = None;
                if next != committed {
                    set(app, move |a| a.message_font_size = next);
                }
            }
        })
        .on_key(move |app: &mut App, k: &KeyPress| {
            let delta: i64 = match k.key {
                Key::Left | Key::Down => -1,
                Key::Right | Key::Up => 1,
                _ => return false,
            };
            let next = clamp_message_font_size((committed as i64 + delta) as f64);
            set(app, move |a| a.message_font_size = next);
            true
        })
        .child(div().h(4.0).flex1().radius(2.0).bg(t_.subtle_pressed).child(div().h_full().w_pct(fraction * 100.0).radius(2.0).bg(t_.accent).slides()))
        .child(div().absolute().left(0.0).right(0.0).h(22.0).top(0.0).pass_through().child(div().absolute().left_pct(fraction).size(14.0, 14.0).top(4.0).ml(-7.0).radius(7.0).bg(t_.accent)));
    let ticks = row().justify_between().aria_hidden(true).child(text("A").ty(FINE).color(t_.text_tertiary).nowrap()).child(text(t("默认", "Default")).ty(FINE).color(t_.text_tertiary).nowrap()).child(text("A").ty(BODY_SMALL).color(t_.text_tertiary).nowrap());
    col().gap(3.0).w_full().child(track).child(ticks)
}

/// The page.
pub fn appearance_settings(app: &mut App) -> E {
    let appearance = app.doc.global_settings.appearance.clone();
    let look = look::get();
    let font_draft = page_state(app).font_size_draft;

    let toggle = |key: &'static str, label: &'static str, on: bool, write: fn(&mut AppearancePreferences, bool)| labeled_switch(("appearance", key), on, false, move |app| set(app, move |a| write(a, !on))).aria_label(label);

    let code_row = row().gap(12.0).wrap().w_full().child(code_theme_column(CodeThemeScheme::Day, &appearance.code_theme_day, t("浅色主题下的代码外观", "Code appearance in the light theme"))).child(code_theme_column(CodeThemeScheme::Night, &appearance.code_theme_night, t("深色主题下的代码外观", "Code appearance in the dark theme")));
    let code_card = card(None).role(Role::Region).aria_label(t("代码外观", "Code appearance")).child(first_row(setting_row(t("代码外观", "Code appearance"), Some(help(t("代码与差异的配色：左浅色，右深色。", "Code and diff colors: light on the left, dark on the right."))), code_row, true)));

    let themes = [ThemePreference::System, ThemePreference::Day, ThemePreference::Night];
    let theme_select = select::<App>("app-theme", vec![Arc::from(t("跟随系统", "Follow system")), Arc::from(t("浅色", "Light")), Arc::from(t("深色", "Dark"))], themes.iter().position(|v| *v == look.theme).unwrap_or(0), move |_, i| look::choose(Look { theme: themes[i], ..look })).w(200.0).aria_label(t("主题", "Theme"));
    let languages: Vec<Option<Lang>> = std::iter::once(None).chain(Lang::all().map(Some)).collect();
    let automatic = tf("自动（{resolved}）", "Automatic ({resolved})", &[("resolved", &agent_client::i18n::system().name())]);
    let names = languages.iter().map(|l| l.map_or_else(|| Arc::from(automatic.as_str()), |l| Arc::from(l.name()))).collect();
    let language_select = select::<App>("app-language", names, languages.iter().position(|l| *l == look.language).unwrap_or(0), move |_, i| look::choose(Look { language: languages[i], ..look })).w(200.0).aria_label(t("应用语言", "Application language"));
    let look_card = card(None).role(Role::Region).aria_label(t("主题与语言", "Theme and language")).child(first_row(setting_row(t("主题", "Theme"), None, theme_select, false))).child(setting_row(t("应用语言", "Application language"), None, language_select, false));

    let display_card = card(Some(t("显示", "Display"))).child(first_row(setting_row(t("宽屏消息布局", "Wide message layout"), None, toggle("wide", t("宽屏消息布局", "Wide message layout"), appearance.wide_messages, |a, v| a.wide_messages = v), false)));
    let fonts_card = card(Some(t("字体", "Fonts")))
        .child(first_row(setting_row(t("消息字号", "Message font size"), None, font_size_slider(font_draft.unwrap_or(clamp_message_font_size(f64::from(appearance.message_font_size))), appearance.message_font_size), true)))
        .child(setting_row(t("使用衬线字体", "Use serif font"), None, toggle("serif", t("使用衬线字体", "Use serif font"), appearance.serif_messages, |a, v| a.serif_messages = v), false));

    let newline_choices: Vec<Vec<String>> = composer_shortcut_choices().into_iter().filter(|c| !bindings_conflict(c, &appearance.send_shortcut)).collect();
    let input_card = card(Some(t("输入", "Input")))
        .child(first_row(setting_row(t("发送快捷键", "Send shortcut"), None, shortcut_select("send", t("发送快捷键", "Send shortcut"), &appearance.send_shortcut, composer_shortcut_choices().to_vec(), set_send_shortcut), false)))
        .child(setting_row(t("换行快捷键", "Newline shortcut"), None, shortcut_select("newline", t("换行快捷键", "Newline shortcut"), &appearance.newline_shortcut, newline_choices, set_newline_shortcut), false))
        .child(setting_row(t("拼写检查", "Spell check"), None, toggle("spell", t("拼写检查", "Spell check"), appearance.spell_check, |a, v| a.spell_check = v), false))
        .child(setting_row(t("用 Markdown 渲染用户消息", "Render user messages with Markdown"), None, toggle("user-md", t("用 Markdown 渲染用户消息", "Render user messages with Markdown"), appearance.render_user_markdown, |a, v| a.render_user_markdown = v), false))
        .child(setting_row(t("删除消息前确认", "Confirm before deleting messages"), None, toggle("confirm-delete", t("删除消息前确认", "Confirm before deleting messages"), appearance.confirm_message_delete, |a, v| a.confirm_message_delete = v), false));

    let messages_card = card(Some(t("消息", "Messages")))
        .child(first_row(setting_row(t("折叠思维链", "Collapse reasoning"), None, toggle("collapse-reasoning", t("折叠思维链", "Collapse reasoning"), appearance.collapse_reasoning, |a, v| a.collapse_reasoning = v), false)))
        .child(setting_row(t("代码块可折叠", "Collapsible code blocks"), None, toggle("code-collapse", t("代码块可折叠", "Collapsible code blocks"), appearance.code_block_collapsible, |a, v| a.code_block_collapsible = v), false))
        .child(setting_row(t("代码块自动换行", "Wrap code blocks"), None, toggle("code-wrap", t("代码块自动换行", "Wrap code blocks"), appearance.code_block_wrappable, |a, v| a.code_block_wrappable = v), false));

    let math_card = card(Some(t("数学", "Math"))).child(first_row(setting_row(t("启用 $...$ 行内公式", "Enable $...$ inline math"), Some(help(t("关闭后只渲染 $$…$$ 公式。", "When off, only $$…$$ formulas are rendered."))), toggle("math", t("启用 $...$ 行内公式", "Enable $...$ inline math"), appearance.single_dollar_math, |a, v| a.single_dollar_math = v), false)));
    page()
        .child(page_heading(Some(page_title(t("外观", "Appearance"))), page_description(t("主题、语言、代码、字体与消息渲染。", "Theme, language, code, fonts, and message rendering.")), None))
        .child(look_card)
        .child(code_card)
        .child(display_card)
        .child(fonts_card)
        .child(input_card)
        .child(messages_card)
        .child(math_card)
}

/// The local helper model's page (a part of Appearance before): its uses, the build it runs, its prompts.
pub fn local_model_page(app: &mut App) -> E {
    page()
        .child(page_heading(Some(page_title(t("本地小模型", "Local model"))), page_description(t("在这台电脑上运行的小模型：给会话起标题，解释 Shell 命令和错误。", "A small model that runs on this computer: it names conversations and explains shell commands and errors.")), None))
        .child(local_model_settings(app))
}

#[cfg(test)]
mod tests {
    use super::*;

    // AppearanceSettings.test.tsx
    #[test]
    fn a_colliding_newline_moves_to_the_next_free_choice() {
        let enter = vec!["Enter".to_owned()];
        assert_eq!(next_non_colliding_shortcut(&enter), vec!["Shift".to_owned(), "Enter".to_owned()]);
        let shift_enter = vec!["Shift".to_owned(), "Enter".to_owned()];
        assert_eq!(next_non_colliding_shortcut(&shift_enter), enter);
    }

}
