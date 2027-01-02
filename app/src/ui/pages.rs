//! A text or a table (`page`) as it is shown: painted into a node or a tile, as much as fits; in the viewer all that is
//! kept of it, its words selectable.

use std::sync::Arc;

use super::el::*;
use super::flow::wrap_rows;
use fluent::theme::*;
use fluent::{Color, Rect, Ui, rect};

use super::widgets::E;
use crate::page::Page;

/// About how wide a text is, before it is laid out.
fn about(s: &str) -> f32 {
    s.chars().take(60).map(|c| if fluent::text::is_cjk(c) { 1.0 } else { 0.58 }).sum()
}

/// How wide a table's columns are, in letters: as their cells would have it, within limits.
fn columns(p: &Page) -> Vec<f32> {
    let wide = p.rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut v = vec![3.0f32; wide];
    for r in p.rows.iter().take(200) {
        for (w, c) in v.iter_mut().zip(r) {
            *w = w.max(about(c).min(24.0));
        }
    }
    v
}

/// As much of a page as `r` has room for, `z` times its size.
pub fn paint(ui: &mut Ui<'_>, p: &Page, r: Rect, z: f32, ink: Color, dim: Color) {
    let ty = TypeStyle { mono: p.code, size: 10.0 * z, line: 14.0 * z, ..FINE };
    let pad = 8.0 * z;
    let (x, room) = (r.x + pad, r.w - pad * 2.0);
    let lines = ((r.h - pad * 2.0) / ty.line).max(1.0) as usize;
    let mut y = r.y + pad;
    if p.table {
        let gap = 10.0 * z;
        let line = 17.0 * z;
        let want: Vec<f32> = columns(p).into_iter().map(|w| w * ty.size + gap).collect();
        let k = (room / want.iter().sum::<f32>().max(1.0)).clamp(0.4, 1.0);
        for (i, cells) in p.rows.iter().take(((r.h - pad * 2.0) / line).max(1.0) as usize).enumerate() {
            let (head, mut at) = (i == 0 && p.head, x);
            for (w, c) in want.iter().zip(cells) {
                let w = (w * k).min(x + room - at);
                if w < 12.0 * z {
                    break;
                }
                ui.label_ellipsis(at, y + (line - ty.line) * 0.5, w - gap, c, &ty, if head { ink } else { dim });
                at += w;
            }
            y += line;
            if head {
                ui.fill(rect(x, y - 0.5, room, 1.0), 0.0, dim.with_alpha(0.25));
            }
        }
        return;
    }
    let mut left = lines;
    for row in p.rows.iter().take(lines) {
        let row = row.first().map_or("", String::as_str);
        if left == 0 {
            break;
        }
        if p.code || row.is_empty() {
            ui.label_ellipsis(x, y, room, row, &ty, dim);
            (y, left) = (y + ty.line, left - 1);
            continue;
        }
        for l in wrap_rows(ui, row, &ty, room, left).0 {
            ui.label(x, y, l, &ty, dim);
            (y, left) = (y + ty.line, left - 1);
        }
    }
}

/// A page over the viewer's room.
pub fn view(p: &Arc<Page>) -> E {
    let white = Color::rgb(0xFFFFFF);
    if !p.table {
        let ty = if p.code { MONO_SMALL } else { BODY_SMALL };
        let words = raw_text(p.text()).ty(ty).color(white.with_alpha(0.86)).selectable();
        return div().key("korat-page").w_full().h_full().scroll_y().child(row().w_full().justify_center().px(72.0).py(16.0).child(div().w_full().max_w(if p.code { 1100.0 } else { 760.0 }).child(words)));
    }
    const LINE: f32 = 26.0;
    let widths: Vec<f32> = columns(p).into_iter().map(|w| w * CAPTION.size + 24.0).collect();
    let all: f32 = widths.iter().sum();
    let k = ((window_size().0 - 144.0) / all.max(1.0)).clamp(0.4, 1.0);
    let line = |i: usize| -> E {
        let head = i == 0 && p.head;
        let mut r = row().key(("korat-page-row", i)).h(LINE).w(all * k).shrink0().border_bottom(white.with_alpha(0.1));
        for (w, c) in widths.iter().zip(&p.rows[i]) {
            r = r.child(row().w(w * k).h(LINE).px(8.0).items_center().shrink0().child(raw_text(c.clone()).ty(if head { CAPTION_STRONG } else { CAPTION }).color(white.with_alpha(if head { 0.95 } else { 0.8 })).ellipsis().selectable()));
        }
        r
    };
    let range = visible_rows("korat-page", p.rows.len(), LINE, 8);
    let mut list = col().shrink0().child(div().h(range.start as f32 * LINE).shrink0());
    for i in range.clone() {
        list = list.child(line(i));
    }
    let list = list.child(div().h((p.rows.len() - range.end) as f32 * LINE).shrink0());
    div().key("korat-page").w_full().h_full().scroll_y().child(row().w_full().justify_center().px(72.0).child(list))
}
