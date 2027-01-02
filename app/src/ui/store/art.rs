//! Both the grid and the inspector reserve the same space while a catalog asset loads.
use super::{App, E, Line, custom, palette, theme};
use crate::store::Preview;
use fluent::theme::{BODY_STRONG, CAPTION, FINE, TypeStyle};

pub(super) fn cover(line: &Line, height: f32) -> E {
    let preview = line.media.preview.clone();
    custom::<App>(move |app, ui, bounds| {
        let visible = bounds.intersect(&ui.clip);
        if visible.w < 1. || visible.h < 1. {
            return;
        }
        match &preview {
            Preview::Unavailable => {}
            Preview::Readme { image, dark } => {
                let hash = if theme().dark { dark.as_ref().unwrap_or(image) } else { image };
                if let Some(id) = app.store.assets.photo(app, hash) {
                    ui.image_cover(id, bounds, (600, 210), 7., 1.);
                }
            }
            Preview::Owner {
                avatar,
                repo,
                platform,
                version,
                stars,
                forks,
            } => {
                let Some((owner, name)) = repo.split_once('/') else { return };
                let Some(id) = app.store.assets.avatar(app, avatar) else { return };
                let host = match platform.as_str() {
                    "github" => "GitHub",
                    "gitlab" => "GitLab",
                    "codeberg" => "Codeberg",
                    _ => return,
                };
                let p = palette();
                let size = (bounds.h * 0.62).min(66.);
                let cy = bounds.y + bounds.h / 2.;
                let left = bounds.x + 11.;
                ui.image_cover(id, fluent::rect(left, cy - size / 2., size, size), (128, 128), size * 0.5, 1.);
                let x = left + size + 11.;
                let width = (bounds.x + bounds.w - x - 8.).max(1.);
                let mut title = TypeStyle {
                    size: (bounds.w * 0.06).clamp(13., 17.),
                    ..BODY_STRONG
                };
                while title.size > 12. && ui.measure(name, &title) > width {
                    title.size -= 1.;
                }
                title.line = title.size + 3.;
                let room = bounds.h - CAPTION.line - FINE.line - 4.;
                let split = if room >= 2. * title.line && ui.measure(name, &title) > width {
                    name.match_indices(['-', '_', '.'])
                        .map(|(i, _)| i + 1)
                        .filter(|&i| i < name.len() && ui.measure(&name[..i], &title) <= width)
                        .min_by_key(|&i| i.abs_diff(name.len() / 2))
                } else {
                    None
                };
                let mut y = cy - (title.line + CAPTION.line + FINE.line + 4.) / 2.;
                let mut last = name;
                if let Some(i) = split {
                    y += title.line / 2.;
                    ui.label(x, y - title.line, &name[..i], &title, p.text);
                    last = &name[i..];
                }
                ui.label_ellipsis(x, y, width, last, &title, p.text);
                ui.label_ellipsis(x, y + title.line + 1., width, &format!("@{owner}"), &CAPTION, p.sub);
                let y = y + title.line + CAPTION.line + 4.;
                let mut at = x + ui.label(x, y, host, &FINE, p.dim);
                if stars.is_none() && forks.is_none() && !version.is_empty() {
                    ui.label_ellipsis(at, y, (x + width - at).max(0.), &format!(" · v{version}"), &FINE, p.dim);
                }
                for (icon, count) in [("Star", stars), ("GitFork", forks)] {
                    let Some(n) = count else { continue };
                    let value = if *n >= 1000 { format!("{}k", n / 1000) } else { n.to_string() };
                    if at + 22. + ui.measure(&value, &FINE) > x + width {
                        break;
                    }
                    ui.named_icon(icon, at + 13., y + FINE.line / 2., 11., p.dim, 0.);
                    at += 22. + ui.label(at + 22., y, &value, &FINE, p.dim);
                }
            }
        }
    })
    .w_full()
    .h(height)
    .pass_through()
    .shrink0()
}
