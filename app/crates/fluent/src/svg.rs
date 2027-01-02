//! A drawing (SVG) as pixels, for pictures that are one. Words and pictures in it are not drawn: what draws them is not
//! built in.

use resvg::{tiny_skia, usvg};

fn tree(svg: &str) -> Option<usvg::Tree> {
    usvg::Tree::from_str(svg, &usvg::Options::default()).ok()
}

/// The size it says it has.
pub fn svg_size(svg: &str) -> Option<(f32, f32)> {
    tree(svg).map(|t| (t.size().width(), t.size().height()))
}

/// Straight-alpha RGBA at the largest size of its shape within `w` x `h`, and that size.
pub fn svg_image(svg: &str, w: u32, h: u32) -> Option<(Vec<u8>, u32, u32)> {
    let tree = tree(svg)?;
    let (tw, th) = (tree.size().width(), tree.size().height());
    let k = (w as f32 / tw).min(h as f32 / th);
    let (w, h) = (((tw * k).round() as u32).max(1), ((th * k).round() as u32).max(1));
    let mut pixmap = tiny_skia::Pixmap::new(w, h)?;
    resvg::render(&tree, tiny_skia::Transform::from_scale(w as f32 / tw, h as f32 / th), &mut pixmap.as_mut());
    let px = pixmap.pixels().iter().flat_map(|p| {
        let c = p.demultiply();
        [c.red(), c.green(), c.blue(), c.alpha()]
    });
    Some((px.collect(), w, h))
}
