//! What the Appearance page changes in how things are drawn: the code theme and the message size.

use fluent::theme::{CodePalette, Color, Theme, TypeStyle, Weight};
use agent_client::appearance::{clamp_message_font_size, code_theme_for, CodeTheme, CodeThemeScheme};
use agent_client::model::AppearancePreferences;
use agent_client::prelude::*;

/// `#rrggbb` as a colour. The tables only hold valid ones, and anything else reads as black rather than failing a frame.
pub fn hex(color: &str) -> Color {
    let digits = color.strip_prefix('#').unwrap_or(color);
    Color::rgb(u32::from_str_radix(digits, 16).unwrap_or(0))
}

/// A code theme as what fluent's code surfaces read.
pub fn palette_of(theme: &CodeTheme) -> CodePalette {
    CodePalette {
        adaptive: theme.adaptive,
        background: hex(theme.background),
        foreground: hex(theme.foreground),
        line_number: hex(theme.line_number),
        comment: hex(theme.comment),
        comment_italic: theme.comment_italic,
        string: hex(theme.string),
        number: hex(theme.number),
        keyword: hex(theme.keyword),
        function: hex(theme.function),
        type_: hex(theme.type_),
        meta: hex(theme.meta),
        tag: hex(theme.tag),
        attribute: hex(theme.attribute),
        property: hex(theme.property),
        variable: hex(theme.variable),
        added: hex(theme.added),
        removed: hex(theme.removed),
    }
}

/// The app's tokens with the user's code theme on them.
pub fn with_code_theme(mut base: Theme, appearance: &AppearancePreferences) -> Theme {
    let scheme = if base.dark { CodeThemeScheme::Night } else { CodeThemeScheme::Day };
    let id = if base.dark { &appearance.code_theme_night } else { &appearance.code_theme_day };
    base.code = palette_of(code_theme_for(id, scheme));
    base
}

/// The base style of a message's text, for the markdown stream: size from Appearance, leading in proportion.
pub fn message_type(app: &App) -> TypeStyle {
    let size = clamp_message_font_size(f64::from(app.doc.global_settings.appearance.message_font_size)) as f32;
    TypeStyle { size, line: (size * 1.43).round(), weight: Weight::Regular, mono: false, italic: false, serif: false }
}

/// The window came back into focus: the panels that read something a terminal may have changed. Call it on the first
/// focus after a blur.
pub fn window_refocused(app: &mut App) {
    if crate::shell::current_view(app) == Some(crate::shell::SettingsView::Providers) {
        crate::providers::window_refocused(app);
    }
    crate::permissions_page::window_refocused(app);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_scheme_reads_its_own_code_theme() {
        let mut appearance = AppearancePreferences::default();
        appearance.code_theme_day = "github-light".into();
        appearance.code_theme_night = "nope".into();
        assert_eq!(with_code_theme(Theme::light(), &appearance).code.keyword, Color::rgb(0xCF222E));
        assert_eq!(with_code_theme(Theme::dark(), &appearance).code, CodePalette::korat(true));
        assert_eq!(with_code_theme(Theme::light(), &AppearancePreferences::default()).code, CodePalette::korat(false));
    }
}
