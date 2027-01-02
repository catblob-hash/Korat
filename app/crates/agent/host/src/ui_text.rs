//! The language the host words text for people in.
//!
//! Errors the renderer shows verbatim, native dialogs, menu and tray labels and
//! approval cards are all host text, and all of it is in the app's language,
//! which is one for the whole process (`korat_lang::current`).
//!
//! It is not threaded through every call: a message is worded where it is made,
//! often far from anything that holds the document, and a switch takes effect
//! for the next message. Text meant for the model is not host UI text; it
//! follows the prompt profile instead. An internal error or a log is for
//! whoever works on the code, and is a plain English literal.
//!
//! Write a message as `ui_text!("中文 {name}", "English {name}")`, or with
//! [`pick`] when nothing is formatted. A third language has its words for it in
//! its file (`app/lang`), under the Chinese.

pub(crate) use korat_lang::Lang;

/// Has Git's messages, which `git-core` words for itself, follow the app's language.
pub(crate) fn follow() {
    git_core::set_wording(|| match current() {
        Lang::ZH => git_core::Wording::Chinese,
        Lang::EN => git_core::Wording::English,
        _ => git_core::Wording::Other(git_core::Translator {
            phrase: |zh, en| current().t(zh, en),
            made: |zh, en, said| current().made(zh, en, said),
        }),
    });
}

/// The language host messages are worded in right now.
pub(crate) fn current() -> Lang {
    // Tests word messages in Chinese unless they ask otherwise.
    #[cfg(test)]
    return TEST_LANGUAGE.with(std::cell::Cell::get).unwrap_or(Lang::ZH);
    #[cfg(not(test))]
    korat_lang::current()
}

#[cfg(test)]
thread_local! {
    static TEST_LANGUAGE: std::cell::Cell<Option<Lang>> =
        const { std::cell::Cell::new(None) };
}

/// Runs `body` with this thread's host messages worded in `language`. Each
/// test runs on a thread of its own, so this never leaks into another test the
/// way [`set`] would.
#[cfg(test)]
pub(crate) fn with_language<R>(language: Lang, body: impl FnOnce() -> R) -> R {
    let previous = TEST_LANGUAGE.with(|cell| cell.replace(Some(language)));
    let result = body();
    TEST_LANGUAGE.with(|cell| cell.set(previous));
    result
}

/// The text in the language [`current`] picks.
pub(crate) fn pick(zh: &'static str, en: &'static str) -> &'static str {
    current().t(zh, en)
}

/// The text in an explicit language, for one worded for a language other than
/// the current one (a card raised for a run, a test of both wordings).
pub(crate) fn pick_for<'a>(language: Lang, zh: &'a str, en: &'a str) -> &'a str {
    language.t(zh, en)
}

/// Formats the message in the language [`current`] picks. Both are format
/// strings over the same arguments.
macro_rules! ui_text {
    ($zh:literal, $en:literal $(, $($argument:tt)*)?) => {
        $crate::ui_text::ui_text_in!($crate::ui_text::current(), $zh, $en $(, $($argument)*)?)
    };
}

/// The same in an explicit language.
macro_rules! ui_text_in {
    ($language:expr, $zh:literal, $en:literal $(, $($argument:tt)*)?) => {
        match $language {
            $crate::ui_text::Lang::ZH => ::std::format!($zh $(, $($argument)*)?),
            $crate::ui_text::Lang::EN => ::std::format!($en $(, $($argument)*)?),
            language => language
                .made($zh, $en, &::std::format!($zh $(, $($argument)*)?))
                .unwrap_or_else(|| ::std::format!($en $(, $($argument)*)?)),
        }
    };
}
pub(crate) use {ui_text, ui_text_in};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_follows_the_language_it_is_worded_in() {
        let name = "x";
        assert_eq!(ui_text!("缺少 {name}", "Missing {name}"), "缺少 x");
        with_language(Lang::EN, || {
            assert_eq!(ui_text!("缺少 {name}", "Missing {name}"), "Missing x");
            assert_eq!(ui_text!("缺少 {}", "Missing {}", 3), "Missing 3");
            assert_eq!(pick("中", "en"), "en");
        });
    }

    #[test]
    fn a_message_is_worded_in_the_explicit_language() {
        assert_eq!(pick_for(Lang::EN, "中", "en"), "en");
        assert_eq!(pick_for(Lang::ZH, "中", "en"), "中");
    }
}
