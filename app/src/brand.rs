//! Korat's colours: graphite and silver in their own shades, and one green, the eye of the cat in the mark. The green
//! is for what is alive (an instance open, a node at work, how far it is) and nothing else. The window's parts lie on one
//! ground, a hairline between them; what lies on a part is told apart by its shade, not by an outline.

use fluent::Theme;
use fluent::theme::Color;

use crate::graph::Ty;

/// The shades of one ground, dark or light.
pub struct Palette {
    /// Under everything: the canvas, the pages, the bars and sidebars beside them.
    pub ground: Color,
    pub grid: Color,
    /// A surface at rest on the ground.
    pub card: Color,
    /// A surface in use: a node, the open instance, a panel.
    pub tile: Color,
    /// What is cut out of a tile (a widget, a field), and out of a card.
    pub well: Color,
    pub well2: Color,
    /// What stands out of a tile: a button.
    pub raise: Color,
    pub text: Color,
    pub sub: Color,
    pub dim: Color,
    /// The primary button, a choice made, and the words on it.
    pub solid: Color,
    pub on_solid: Color,
    pub eye: Color,
    pub amber: Color,
    pub red: Color,
    /// The chosen one of a row of choices, on their well.
    pub pick: Color,
    /// A node in a workflow's thumbnail.
    pub block: Color,
    /// A switch that is off, a slider's track.
    pub track: Color,
    /// Under the pointer, and pressed or chosen, over any of the surfaces.
    pub hover: Color,
    pub press: Color,
    /// Over everything behind a dialog.
    pub scrim: Color,
}

const fn hex(v: u32) -> Color {
    Color::rgb(v)
}

pub static DARK: Palette = Palette {
    ground: hex(0x171C23),
    grid: hex(0x1E252D),
    card: hex(0x252C35),
    tile: hex(0x343D47),
    well: hex(0x262D36),
    well2: hex(0x1C222A),
    raise: hex(0x46515D),
    text: hex(0xE9EDF1),
    sub: hex(0xB3BDC7),
    dim: hex(0x8E99A5),
    solid: hex(0xE9EDF1),
    on_solid: hex(0x262D36),
    eye: hex(0xA9D46A),
    amber: hex(0xE2B45C),
    red: hex(0xF0938C),
    pick: hex(0x46515D),
    block: hex(0x5F6C7A),
    track: hex(0x4A5562),
    hover: Color::argb(0x12E9EDF1),
    press: Color::argb(0x1FE9EDF1),
    scrim: Color::argb(0x990D1116),
};

pub static LIGHT: Palette = Palette {
    ground: hex(0xE9EDF1),
    grid: hex(0xE1E6EB),
    card: hex(0xF4F6F8),
    tile: hex(0xFFFFFF),
    well: hex(0xEDF0F4),
    well2: hex(0xE6EAEE),
    raise: hex(0xDDE3E9),
    text: hex(0x2B333D),
    sub: hex(0x56616D),
    dim: hex(0x5C6773),
    solid: hex(0x343D47),
    on_solid: hex(0xF4F6F8),
    eye: hex(0x4C7A12),
    amber: hex(0x93610A),
    red: hex(0xB3372F),
    pick: hex(0xFFFFFF),
    block: hex(0xB4BEC8),
    track: hex(0xC3CBD3),
    hover: Color::argb(0x0F343D47),
    press: Color::argb(0x1A343D47),
    scrim: Color::argb(0x59343D47),
};

pub fn of(dark: bool) -> &'static Palette {
    if dark { &DARK } else { &LIGHT }
}

/// The palette of the theme the frame is drawn in.
pub fn palette() -> &'static Palette {
    of(fluent::el::theme().dark)
}

/// The corners of buttons, fields and wells.
pub const CORNER: f32 = 7.0;

/// The thin line around everything with round corners.
fn line(p: &Palette, dark: bool) -> Color {
    p.text.with_alpha(if dark { 0.17 } else { 0.2 })
}

/// The toolkit's theme in these colours: its controls lose their outlines and the accent is silver (graphite on light).
pub fn theme(dark: bool) -> Theme {
    let p = of(dark);
    let base = if dark { Theme::dark() } else { Theme::light() };
    Theme {
        mica_base: p.ground,
        mica_tint_a: Color::TRANSPARENT,
        mica_tint_b: Color::TRANSPARENT,
        noise_alpha: 0.0,

        text_primary: p.text,
        text_secondary: p.sub,
        text_tertiary: p.dim,
        text_disabled: p.dim.with_alpha(0.6),
        text_on_accent: p.on_solid,
        // (dark on the dark theme's light red)
        text_on_critical: if dark { p.on_solid } else { Color::WHITE },

        accent: p.solid,
        accent_hover: p.solid.mix(p.on_solid, 0.08),
        accent_pressed: p.solid.mix(p.on_solid, 0.16),
        accent_text: p.text,

        control_fill: p.well,
        control_fill_hover: p.well.over(p.hover),
        control_fill_pressed: p.well.over(p.press),
        control_fill_disabled: p.well.with_alpha(0.6),
        control_stroke: Color::TRANSPARENT,
        button_fill: p.raise,
        button_fill_hover: p.raise.over(p.hover),
        button_fill_pressed: p.raise.over(p.press),
        corner: CORNER,
        control_stroke_bottom: Color::TRANSPARENT,
        // (a field's bottom edge, an empty tick box, a switch that is off)
        control_strong_stroke: p.track,
        // (around everything with round corners: one pixel of the screen, hardly there)
        field_stroke: line(p, dark),

        subtle_hover: p.hover,
        subtle_pressed: p.press,

        layer: p.ground,
        card: p.card,
        card_secondary: p.well,
        card_stroke: Color::TRANSPARENT,
        divider: p.text.with_alpha(0.09),

        flyout: p.tile,
        flyout_stroke: line(p, dark),
        scrim: p.scrim,

        success: p.eye,
        caution: p.amber,
        critical: p.red,
        attention: p.sub,
        success_bg: p.well.over(p.eye.with_alpha(0.12)),
        caution_bg: p.well.over(p.amber.with_alpha(0.14)),
        critical_bg: p.well.over(p.red.with_alpha(0.14)),
        attention_bg: p.well,

        selection: p.dim.with_alpha(0.4),
        code_bg: p.well,
        ..base
    }
}

/// The colour of a type of wire and socket.
pub fn wire(ty: Ty) -> Color {
    let (night, day) = match ty {
        Ty::Image => (0x82B8F0, 0x2F77C4),
        Ty::Mask => (0x6CC9BD, 0x1C8A7C),
        Ty::Text => (0xD3D27A, 0x7E7A12),
        Ty::Video => (0xD9A0E8, 0x9A4BB0),
        Ty::Audio => (0x7FD0E6, 0x1B7F9B),
        Ty::Number => (0xC9AE98, 0x85664E),
        Ty::Bool => (0x9DB4C6, 0x527084),
        Ty::Any => (0xA5AFB9, 0x66717D),
        // (the cat's eye is green for alive only: a gateway is the brand's silver)
        Ty::Gateway => (0xE8ECEF, 0x3B444D),
        Ty::Mesh => (0xF0A9C8, 0xB4457A),
        Ty::Rig => (0xD9A5EC, 0x8A3FB0),
        Ty::Splat => (0xF2B89A, 0xB9552A),
        Ty::Motion => (0xB9C6F2, 0x5367B8),
        Ty::Midi => (0x93DDE0, 0x17787C),
        Ty::File => (0xC9C3B4, 0x716A58),
        // (the library's own types say theirs)
        Ty::Held(k) => crate::graph::library::active().types.get(k).and_then(|t| t.color).unwrap_or((0xB4BCC4, 0x5D6873)),
    };
    hex(if fluent::el::theme().dark { night } else { day })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luminance(c: Color) -> f64 {
        let f = |v: u8| {
            let v = v as f64 / 255.0;
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b)
    }

    fn contrast(a: Color, b: Color) -> f64 {
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// Words are read on the surfaces they are set on (WCAG AA), in both themes.
    #[test]
    fn words_stand_out_from_their_grounds() {
        for p in [&DARK, &LIGHT] {
            for (words, on) in [
                (p.text, p.tile),
                (p.text, p.raise),
                (p.text, p.well),
                (p.sub, p.tile),
                (p.sub, p.well),
                (p.sub, p.well2),
                (p.sub, p.ground),
                (p.dim, p.well),
                (p.dim, p.card),
                (p.dim, p.ground),
                (p.eye, p.tile),
                (p.red, p.tile),
                (p.amber, p.tile),
                (p.on_solid, p.solid),
            ] {
                assert!(contrast(words, on) >= 4.5, "{words:?} on {on:?}: {:.2}", contrast(words, on));
            }
        }
    }

    /// A wire is seen on the canvas, whatever it carries.
    #[test]
    fn wires_stand_out_from_the_canvas() {
        for dark in [true, false] {
            fluent::el::set_theme(theme(dark));
            for ty in [Ty::Model, Ty::Clip, Ty::Cond, Ty::Vae, Ty::Latent, Ty::Image, Ty::Mask, Ty::Text, Ty::Video, Ty::Audio, Ty::Number, Ty::Bool, Ty::Any, Ty::Mesh, Ty::Rig, Ty::Splat, Ty::Motion, Ty::Midi, Ty::File, Ty::Vision, Ty::Speech] {
                assert!(contrast(wire(ty), of(dark).ground) >= 3.0, "{ty:?} dark={dark}");
            }
        }
        fluent::el::set_theme(Theme::dark());
    }
}
