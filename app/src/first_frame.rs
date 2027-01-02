//! What opens is first shown where it stays: a frame laid out before the size of its parts is known is not shown ([`View::frame`]).

use super::*;
use fluent::el::{set_a11y_active, take_a11y_update};
use std::collections::BTreeMap;

/// Where every letter and box on screen is, and how many of a kind are there.
fn places(scene: &Scene) -> BTreeMap<[i32; 6], i32> {
    let mut at = BTreeMap::new();
    for layer in scene.layers.iter() {
        let glyphs = layer.glyphs.iter().filter(|g| g.color.a > 12).map(|g| [g.pos[0].round() as i32, g.pos[1].round() as i32, g.uv[0] as i32, g.uv[1] as i32, g.size[0] as i32, g.size[1] as i32]);
        let boxes = layer.rects.iter().filter(|r| r.fill.a > 5 || r.border.a > 5).map(|r| [r.rect[0].round() as i32, r.rect[1].round() as i32, r.rect[2].round() as i32, r.rect[3].round() as i32, -1, -1]);
        for place in glyphs.chain(boxes) {
            *at.entry(place).or_insert(0) += 1;
        }
    }
    at
}

struct Page {
    view: View,
    text: TextCtx,
    /// (last: the app is gone by the time its folder goes)
    _dir: Folder,
}

struct Folder(std::path::PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Page {
    fn chat(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("korat-first-frame-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = App::new(dir.clone(), Arc::new(|| {}));
        app.demo = true;
        demo::load(&mut app, "graph").unwrap();
        app.agent.scene = Some("chat".to_owned());
        (app.home, app.place) = (true, crate::app::Place::Agent);
        let mut page = Self { view: View::new(app, 1.0, (1440, 920)), text: TextCtx::new(1.0), _dir: Folder(dir) };
        for _ in 0..8 {
            page.frame();
        }
        page
    }

    fn frame(&mut self) -> BTreeMap<[i32; 6], i32> {
        self.view.pace.hidden();
        self.view.frame(&mut self.text, &mut NoClipboard);
        places(&self.view.scene)
    }

    /// The middle of what opens something and is named so.
    fn opener(&mut self, name: &str) -> (f32, f32) {
        set_a11y_active(true);
        self.frame();
        let nodes = take_a11y_update().map(|tree| tree.nodes).unwrap_or_default();
        set_a11y_active(false);
        let found = nodes.iter().find(|(_, n)| (n.has_popup().is_some() || n.is_expanded().is_some()) && n.label().is_some_and(|label| label.starts_with(name)));
        let b = found.and_then(|(_, n)| n.bounds()).unwrap_or_else(|| panic!("nothing opens as {name}"));
        ((b.x0 + b.x1) as f32 * 0.5, (b.y0 + b.y1) as f32 * 0.5)
    }

    fn press(&mut self, at: (f32, f32)) {
        self.view.input.pointer = Some(at);
        self.frame();
        (self.view.input.down, self.view.input.pressed) = (true, true);
        self.frame();
        (self.view.input.down, self.view.input.released) = (false, true);
        self.frame();
    }
}

#[test]
fn a_menu_and_the_side_panel_are_first_shown_where_they_stay() {
    // (where they are laid out: a menu fades in and slides there, which `fluent`'s tests of motion are about)
    fluent::set_reduced_motion(true);
    for name in ["附加工作区", "安全层级", "上下文用量", "打开侧边栏"] {
        let mut page = Page::chat(name);
        let before = page.frame();
        let at = page.opener(name);
        page.press(at);
        let first = page.frame();
        assert!(first != before, "{name} opened");
        for frame in 2..=4 {
            let next = page.frame();
            let moved = first.iter().filter(|(place, n)| next.get(*place) != Some(n)).count() + next.keys().filter(|place| !first.contains_key(*place)).count();
            assert!(moved <= 2, "{name}: {moved} things stand elsewhere {frame} frames on");
        }
    }
}
