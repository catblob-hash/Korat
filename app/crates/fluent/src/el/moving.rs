//! What moves by itself: dialogs, menus and popovers coming and going, a dialog that has got more or less to hold, a switch's knob, a
//! tick, the fill of what was chosen. All of it is in how things are painted: a rectangle, a press and the views have everything where
//! it ends up from the first frame on. (A dialog's height is the one thing that is laid out on its way.) With "reduce motion" on,
//! everything is where it ends up at once.
//!
//! Each kind of movement starts from what was on screen, never from what a view thinks was there: a menu closed while it was still
//! opening goes from as far as it had come, and what is changed back halfway turns round where it is. What nobody has seen yet has
//! nothing to come from, and is just there.

use super::*;
use crate::gpu::Layer;

/// The longest step in one frame. The first one after a rest has all of the rest behind it, and would be over in one jump.
const STEP: f32 = 1.0 / 30.0;
/// How far along something is in the first frame it is seen in: shown at its very start, a menu would come up a frame late.
const FIRST: f32 = 1.0 / 60.0;

/// How long something that floats takes to be solid, to get to its place, and to be gone.
const ENTER_FADE: f32 = 0.12;
const ENTER_SLIDE: f32 = 0.22;
const LEAVE_FADE: f32 = 0.10;
/// How far from its place it starts.
const SLIDE: f32 = 8.0;
/// How long the dimming under a dialog takes.
const SCRIM_FADE: f32 = 0.16;
/// How long a dialog takes to get to another height.
const HEIGHT_OVER: f32 = 0.22;
/// How long a change of colour takes, and what arrives on a page that was there before it.
const TINT_OVER: f32 = 0.14;
const ARRIVE_OVER: f32 = 0.18;
/// How long one page takes to give way to another.
const TURN_OVER: f32 = 0.12;
/// An icon turns in steps of this many degrees, each a drawing of its own in the glyph atlas.
const TURN_STEP: f32 = 7.5;

/// Some numbers on their way from what they were to what they are.
#[derive(Clone, Copy)]
struct Glide {
    from: [f32; 4],
    to: [f32; 4],
    shown: [f32; 4],
    age: f32,
}

impl Glide {
    fn at(to: [f32; 4]) -> Self {
        Self { from: to, to, shown: to, age: f32::INFINITY }
    }

    /// On to the next frame, wherever it is to go by now. Answers whether it is still on its way.
    fn step(&mut self, to: [f32; 4], over: f32, dt: f32) -> bool {
        if self.to != to {
            (self.from, self.to, self.age) = (self.shown, to, 0.0);
        }
        self.age += dt.min(STEP);
        let far = motion::glide(self.age / over);
        let moving = self.age < over;
        self.shown = if moving { std::array::from_fn(|i| self.from[i] + (self.to[i] - self.from[i]) * far) } else { self.to };
        moving
    }
}

/// The colours a box is painted in, on their way.
struct Tint {
    /// What says that they changed: the box's own fill and line, not what the pointer over it does to them.
    says: (Option<Color>, Option<Color>),
    from: Paint,
    shown: Paint,
    age: f32,
}

/// A box's fill (at its top and its bottom) and the line around it, and whether that is the thin one.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Paint {
    pub fill: Color,
    pub bottom: Color,
    pub line: Option<(Color, bool)>,
}

impl Paint {
    fn mix(self, to: Self, far: f32) -> Self {
        let line = match (self.line, to.line) {
            (Some((a, _)), Some((b, thin))) => Some((a.mix(b, far), thin)),
            (Some((a, thin)), None) => Some((a.fade(1.0 - far), thin)),
            (None, Some((b, thin))) => Some((b.fade(far), thin)),
            (None, None) => None,
        };
        Self { fill: self.fill.mix(to.fill, far), bottom: self.bottom.mix(to.bottom, far), line }
    }
}

/// Something kept for as long as it is painted in every frame.
struct Kept<T> {
    it: T,
    /// The last frame it was in.
    seen: u64,
    /// It came up in a frame that another took the place of: nobody has seen it yet.
    fresh: bool,
}

/// What floats over the page: a dialog, a menu, a popover, a tray.
struct Overlay {
    id: u64,
    /// The how-manieth dialog it is, from the bottom, if it is one.
    dialog: Option<usize>,
    age: f32,
    seen: u64,
    /// It neither comes nor goes ([`El::still`]).
    still: bool,
    /// How high its box is, on the way to how high what is in it wants it.
    height: Glide,
    /// What it drew last, by the layer (of its own band, from its first), for when it is gone.
    drawn: Vec<(usize, Layer)>,
    /// How solid that was.
    solid: f32,
}

/// An overlay that is gone and still fading.
struct Leaving {
    dialog: Option<usize>,
    drawn: Vec<(usize, Layer)>,
    solid: f32,
    age: f32,
}

/// What holds one page at a time ([`El::turns`]), and what it held before that.
struct Turning {
    page: u64,
    age: f32,
    /// By the layer, from the lowest one that had something there.
    drawn: Vec<Layer>,
}

/// What is behind a dialog, dimmed.
struct Scrim {
    color: Color,
    shown: f32,
}

/// What a window's frames keep about what moves in them.
#[derive(Default)]
pub(crate) struct Motions {
    /// Frames painted.
    painted: u64,
    glides: FxMap<u64, Kept<Glide>>,
    tints: FxMap<u64, Kept<Tint>>,
    arrivals: FxMap<u64, Kept<f32>>,
    turns: FxMap<u64, Kept<Turning>>,
    overlays: Vec<Overlay>,
    leaving: Vec<Leaving>,
    scrims: Vec<Scrim>,
    /// What the drawings of those that are gone were made for: the window's size, its scale, the glyph atlas. And the colours of the theme
    /// everything was in, which all change together.
    made_for: Option<((f32, f32), f32, u32)>,
    theme: Option<Theme>,
}

/// The state of `id`, or `first` where the last frame did without it, and whether that is what it is. `again`: this frame takes the place
/// of one nobody saw.
fn kept<T>(map: &mut FxMap<u64, Kept<T>>, id: u64, now: u64, again: bool, first: impl FnOnce() -> T) -> (&mut T, bool) {
    let known = map.get(&id).is_some_and(|k| k.seen + 1 >= now && !(again && k.fresh));
    if !known {
        map.insert(id, Kept { it: first(), seen: now, fresh: true });
    }
    let k = map.get_mut(&id).expect("it is there");
    k.seen = now;
    k.fresh &= !known;
    (&mut k.it, !known)
}

fn again() -> bool {
    with_rt(|rt| rt.again)
}

impl Ui<'_> {
    /// `to`, or on the way there from where it was, for what a leaf paints: the first time, and when the last frame did without it, it is just
    /// there. It asks for the frames it needs, which only paint.
    pub fn glide(&mut self, id: u64, to: f32, over: f32) -> f32 {
        self.glide4(id, [to, 0.0, 0.0, 0.0], over)[0]
    }

    fn glide4(&mut self, id: u64, to: [f32; 4], over: f32) -> [f32; 4] {
        if crate::reduced_motion() {
            return to;
        }
        let m = &mut self.mem.motion;
        let (glide, new) = kept(&mut m.glides, id, m.painted, again(), || Glide::at(to));
        if !new && glide.step(to, over, self.dt) {
            self.animating = true;
        }
        glide.shown
    }

    /// How a box is painted, on its way from how it was since `says` changed.
    pub(super) fn tint(&mut self, id: u64, says: (Option<Color>, Option<Color>), to: Paint) -> Paint {
        if crate::reduced_motion() {
            return to;
        }
        let m = &mut self.mem.motion;
        let (tint, new) = kept(&mut m.tints, id, m.painted, again(), || Tint { says, from: to, shown: to, age: f32::INFINITY });
        if new {
            return to;
        }
        if tint.says != says {
            (tint.says, tint.from, tint.age) = (says, tint.shown, 0.0);
        }
        tint.age += self.dt.min(STEP);
        tint.shown = if tint.age < TINT_OVER {
            self.animating = true;
            tint.from.mix(to, motion::ease(tint.age / TINT_OVER))
        } else {
            to
        };
        tint.shown
    }

    /// Where a box is painted that is at `at` in its parent: on its way there from where the one of `group` was.
    pub(super) fn slide(&mut self, group: u64, at: Rect) -> Rect {
        let [x, y, w, h] = self.glide4(group ^ 0x51DE, [at.x, at.y, at.w, at.h], motion::FAST);
        rect(x, y, w, h)
    }

    /// How far an icon is turned, on its way to `to` degrees.
    pub(super) fn turned(&mut self, id: u64, to: f32) -> f32 {
        let now = self.glide(id ^ 0x7012, to, motion::FAST);
        if now == to { to } else { (now / TURN_STEP).round() * TURN_STEP }
    }

    /// The mark of what folds, for what a leaf paints: a chevron that points right, turned down once `open`.
    pub fn fold_mark(&mut self, id: u64, open: bool, (cx, cy): (f32, f32), size: f32, color: Color) {
        let turn = self.turned(id ^ 0xF01D, if open { 90.0 } else { 0.0 });
        self.named_icon("ChevronRight", cx, cy, size, color, turn);
    }

    /// How much of something shows that is there or not.
    pub(super) fn showing(&mut self, id: u64, on: bool) -> f32 {
        self.glide(id ^ 0x5403, on as u8 as f32, motion::FAST)
    }

    /// Paints what `id` held before `page` over it, for as long as that is fading, from the layer after `layer` on. Answers the last layer
    /// it took.
    pub(super) fn turn(&mut self, id: u64, page: u64, area: Rect, layer: usize) -> usize {
        if crate::reduced_motion() {
            return layer;
        }
        let m = &mut self.mem.motion;
        let (t, new) = kept(&mut m.turns, id, m.painted, again(), || Turning { page, age: f32::INFINITY, drawn: Vec::new() });
        if new {
            return layer;
        }
        if t.page != page {
            let scale = self.scale;
            let area = [area.x, area.y, area.right(), area.bottom()].map(|at| (at * scale).round());
            let band = layer >> crate::gpu::BAND_SHIFT;
            *t = Turning { page, age: 0.0, drawn: self.was.map_or_else(Vec::new, |was| was.cut(band, area)) };
            t.age = if self.dt > 0.0 { self.dt.min(FIRST) } else { FIRST };
        } else {
            t.age += self.dt.min(STEP);
        }
        if t.age >= TURN_OVER {
            t.drawn = Vec::new();
        }
        if t.drawn.is_empty() {
            return layer;
        }
        let solid = 1.0 - motion::ease(t.age / TURN_OVER);
        for (i, drawn) in t.drawn.iter().enumerate() {
            let to = &mut self.scene.layers[layer + 1 + i];
            let (r, g, i) = (to.rects.len(), to.glyphs.len(), to.images.len());
            to.rects.extend_from_slice(&drawn.rects);
            to.glyphs.extend_from_slice(&drawn.glyphs);
            to.images.extend_from_slice(&drawn.images);
            crate::ui::fade_drawn(&mut to.rects[r..], &mut to.glyphs[g..], &mut to.images[i..], solid);
        }
        self.animating = true;
        layer + t.drawn.len()
    }

    /// How solid what arrived ([`El::arrives`]) is by now.
    pub(super) fn arrived(&self, id: u64) -> f32 {
        match self.mem.motion.arrivals.get(&id) {
            Some(k) if k.it < ARRIVE_OVER => motion::ease(k.it / ARRIVE_OVER),
            _ => 1.0,
        }
    }
}

/// A frame is about to be painted.
pub(super) fn begin(frame: &Frame, ui: &mut Ui<'_>) {
    let made_for = Some((ui.size, ui.scale, ui.text.epoch));
    let theme = ui.theme;
    let m = &mut ui.mem.motion;
    m.painted += 1;
    if m.theme != Some(theme) {
        m.theme = Some(theme);
        m.tints.clear();
    }
    if m.made_for != made_for {
        m.made_for = made_for;
        m.leaving.clear();
        m.overlays.iter_mut().for_each(|o| o.drawn.clear());
        m.turns.values_mut().for_each(|t| t.it.drawn.clear());
    }
    let now = m.painted;
    if now.is_multiple_of(512) {
        m.glides.retain(|_, k| k.seen + 1 >= now);
        m.tints.retain(|_, k| k.seen + 1 >= now);
        m.arrivals.retain(|_, k| k.seen + 1 >= now);
        m.turns.retain(|_, k| k.seen + 1 >= now);
    }
    if crate::reduced_motion() {
        m.arrivals.clear();
        return;
    }
    // Counted here, for all of the tree: painting passes by what is scrolled out of view, which has not gone.
    let again = again();
    for (i, n) in frame.nodes.iter().enumerate() {
        if n.arrives {
            let (age, new) = kept(&mut m.arrivals, n.id, now, again, || if again || !page_was_there(frame, i) { f32::INFINITY } else { FIRST });
            if !new {
                *age += ui.dt.min(STEP);
            }
            ui.animating |= *age < ARRIVE_OVER;
        }
    }
}

/// Whether what `idx` is in was there in the last frame. (What came up along with the page around it has not arrived on it.)
fn page_was_there(frame: &Frame, idx: usize) -> bool {
    let mut at = frame.nodes[idx].parent;
    while at != NONE {
        if frame.nodes[at].keyed {
            return with_rt(|rt| rt.rects.contains_key(&frame.nodes[at].id));
        }
        at = frame.nodes[at].parent;
    }
    true
}

/// What a dialog or a popover goes by: a dialog's box is not named, what is in it is.
fn overlay_id(frame: &Frame, root: usize) -> u64 {
    let mut at = root;
    loop {
        if frame.nodes[at].keyed {
            return frame.nodes[at].id;
        }
        match frame.kids(at).first() {
            Some(&child) => at = child,
            None => return frame.nodes[root].id,
        }
    }
}

/// The node of what floats that goes from height to height ([`El::eases_height`]): it, or a dialog's box.
pub(super) fn eased_box(frame: &Frame, root: usize) -> Option<usize> {
    std::iter::once(root).chain(frame.kids(root).first().copied()).find(|&at| frame.nodes[at].eases_height)
}

/// How high the box of the overlay at `root` is in this frame, if that is not `natural`, how high what is in it wants it.
pub(super) fn height_on_the_way(frame: &Frame, root: usize, natural: f32, ui: &mut Ui<'_>) -> Option<f32> {
    if crate::reduced_motion() {
        return None;
    }
    let id = overlay_id(frame, root);
    let made_for = Some((ui.size, ui.scale, ui.text.epoch));
    let m = &mut ui.mem.motion;
    // (another window's height is another room for it, and it keeps up with that)
    let resized = m.made_for.is_some_and(|was| Some((was.0, was.1)) != made_for.map(|now| (now.0, now.1)));
    let again = again();
    let overlay = m.overlays.iter_mut().find(|o| o.id == id)?;
    let to = [natural, 0.0, 0.0, 0.0];
    let new = resized || again && overlay.age <= FIRST;
    let glide = &mut overlay.height;
    if new || glide.to[0] <= 0.0 {
        *glide = Glide::at(to);
    }
    if !glide.step(to, HEIGHT_OVER, ui.dt) {
        return None;
    }
    // What is on the way is laid out, so the frames it takes are whole ones.
    repaint();
    // (in whole pixels, as everything is laid out: what is at its foot keeps to it)
    Some(glide.shown[0].round()).filter(|shown| *shown != natural)
}

/// Which way from its place something floating comes in, for how it lies to what it belongs to.
fn comes_from(frame: &Frame, portal: &PortalRoot) -> (f32, f32) {
    let r = frame.nodes[portal.root].rect;
    let anchor = portal.portal.anchor.and_then(|id| frame.nodes.iter().find(|n| n.keyed && n.id == id).map(|n| n.rect));
    match (anchor, portal.portal.at) {
        (Some(a), _) if r.y >= a.bottom() - 1.0 => (0.0, -SLIDE),
        (Some(a), _) if r.bottom() <= a.y + 1.0 => (0.0, SLIDE),
        (Some(a), _) if r.x >= a.right() - 8.0 => (-SLIDE, 0.0),
        (Some(a), _) if r.right() <= a.x + 8.0 => (SLIDE, 0.0),
        (None, Some((_, y))) if r.bottom() <= y + 1.0 => (0.0, SLIDE),
        _ => (0.0, -SLIDE),
    }
}

/// How the overlays of this frame are painted.
pub(super) struct Showing {
    /// For each of the frame's portals, where in [`Motions::overlays`] it is. None of them with "reduce motion" on.
    at: Vec<usize>,
}

/// Finds out what came and what is gone since the last frame.
pub(super) fn overlays(frame: &Frame, ui: &mut Ui<'_>) -> Showing {
    let m = &mut ui.mem.motion;
    if crate::reduced_motion() {
        m.overlays.clear();
        m.leaving.clear();
        m.scrims.clear();
        return Showing { at: Vec::new() };
    }
    let (now, dt, again) = (m.painted, ui.dt.min(STEP), again());
    let mut dialogs = 0;
    let mut ids = Vec::with_capacity(frame.portals.len());
    for portal in &frame.portals {
        let id = overlay_id(frame, portal.root);
        let dialog = portal.portal.modal.then_some(dialogs);
        dialogs += portal.portal.modal as usize;
        ids.push(id);
        let still = portal.portal.still;
        match m.overlays.iter_mut().find(|o| o.id == id && o.seen != now) {
            Some(o) => {
                // (in a frame that takes the place of one nobody saw, it is as new as it was in that)
                o.age += dt;
                (o.seen, o.dialog, o.still) = (now, dialog, still);
            }
            None => m.overlays.push(Overlay { id, dialog, age: FIRST, seen: now, still, height: Glide::at([height(frame, portal.root), 0.0, 0.0, 0.0]), drawn: Vec::new(), solid: 0.0 }),
        }
    }
    let leaving = &mut m.leaving;
    leaving.iter_mut().for_each(|l| l.age += dt);
    leaving.retain(|l| l.age < LEAVE_FADE);
    let mut at = 0;
    while at < m.overlays.len() {
        if m.overlays[at].seen == now {
            at += 1;
            continue;
        }
        let gone = m.overlays.remove(at);
        if !gone.still && !gone.drawn.is_empty() && gone.solid > 0.0 {
            leaving.push(Leaving { dialog: gone.dialog, drawn: gone.drawn, solid: gone.solid, age: if again { 0.0 } else { dt.min(FIRST) } });
        }
    }
    ui.animating |= !leaving.is_empty();
    // (each once, in the order it was found: two of one name are two)
    let mut taken = vec![false; m.overlays.len()];
    let at = ids.into_iter().map(|id| {
        let at = (0..m.overlays.len()).find(|&i| m.overlays[i].id == id && !taken[i]).expect("each is known by now");
        taken[at] = true;
        at
    });
    Showing { at: at.collect() }
}

/// How high the box is that goes from height to height.
fn height(frame: &Frame, root: usize) -> f32 {
    eased_box(frame, root).map_or(0.0, |at| frame.nodes[at].rect.h)
}

impl Showing {
    /// How strong the dimming under the `at`th dialog is, there or gone. One that takes another's place leaves it as it is.
    pub fn scrim(&self, at: usize, there: Option<Color>, ui: &mut Ui<'_>) -> Option<(Color, f32)> {
        if crate::reduced_motion() {
            return there.map(|c| (c, 1.0));
        }
        let m = &mut ui.mem.motion;
        if m.scrims.len() <= at {
            m.scrims.push(Scrim { color: there?, shown: 0.0 });
        }
        let scrim = &mut m.scrims[at];
        let step = if scrim.shown == 0.0 { FIRST } else { ui.dt.min(STEP) } / SCRIM_FADE;
        match there {
            Some(color) => (scrim.color, scrim.shown) = (color, (scrim.shown + step).min(1.0)),
            None => scrim.shown = (scrim.shown - step).max(0.0),
        }
        ui.animating |= scrim.shown > 0.0 && scrim.shown < 1.0;
        Some((scrim.color, scrim.shown))
    }

    /// Dialogs, those still going among them.
    pub fn dialogs(&self, there: usize, ui: &Ui<'_>) -> usize {
        there.max(ui.mem.motion.scrims.len())
    }

    /// The dimming of those that are gone altogether is forgotten.
    pub fn forget_scrims(&self, ui: &mut Ui<'_>) {
        while ui.mem.motion.scrims.last().is_some_and(|s| s.shown <= 0.0) {
            ui.mem.motion.scrims.pop();
        }
    }

    /// Paints what is still going of the `dialog`th dialog, or of all that is no dialog, from `layer` on. Answers the last layer it took.
    pub fn paint_leaving(&self, dialog: Option<usize>, layer: usize, ui: &mut Ui<'_>) -> Option<usize> {
        let leaving = std::mem::take(&mut ui.mem.motion.leaving);
        let mut top = None;
        for l in leaving.iter().filter(|l| l.dialog == dialog) {
            let from = top.map_or(layer, |t: usize| t + 1);
            let mark = ui.paint_mark();
            for (slot, drawn) in &l.drawn {
                let to = &mut ui.scene.layers[from + slot];
                to.rects.extend_from_slice(&drawn.rects);
                to.glyphs.extend_from_slice(&drawn.glyphs);
                to.images.extend_from_slice(&drawn.images);
                top = top.max(Some(from + slot));
            }
            ui.fade_since(mark, l.solid * (1.0 - motion::ease(l.age / LEAVE_FADE)));
        }
        ui.mem.motion.leaving = leaving;
        top
    }

    /// The `at`th of the frame's portals has just been painted, from `layer` on, since `mark`: it is kept for when it is gone, and put where
    /// it is by now on its way in.
    pub fn painted(&self, at: usize, frame: &Frame, mark: usize, layer: usize, ui: &mut Ui<'_>) {
        let Some(&at_overlay) = self.at.get(at) else {
            ui.scene.close_mark(mark, |_, _, _| {});
            return;
        };
        let portal = &frame.portals[at];
        let window = ui.size;
        let overlay = &mut ui.mem.motion.overlays[at_overlay];
        if overlay.still {
            ui.scene.close_mark(mark, |_, _, _| {});
            return;
        }
        let solid = motion::ease(overlay.age / ENTER_FADE);
        let left = 1.0 - motion::decelerate(overlay.age / ENTER_SLIDE);
        // (what fills the window has nowhere to come from)
        let of = if portal.portal.modal { frame.kids(portal.root).first().map(|&at| frame.nodes[at].rect) } else { Some(frame.nodes[portal.root].rect) };
        let fills = of.is_none_or(|r| r.w >= window.0 * 0.9 && r.h >= window.1 * 0.9);
        let (dx, dy) = match portal.portal.modal {
            _ if fills => (0.0, 0.0),
            true => (0.0, SLIDE),
            false => comes_from(frame, portal),
        };
        let by = ((dx * left * ui.scale).round(), (dy * left * ui.scale).round());
        overlay.solid = solid;
        let drawn = &mut overlay.drawn;
        let mut kept = 0;
        ui.scene.close_mark(mark, |slot, layer_now, (r, g, i)| {
            if slot < layer || slot >> crate::gpu::BAND_SHIFT != layer >> crate::gpu::BAND_SHIFT {
                return;
            }
            let (rects, glyphs, images) = (&mut layer_now.rects[r..], &mut layer_now.glyphs[g..], &mut layer_now.images[i..]);
            if rects.is_empty() && glyphs.is_empty() && images.is_empty() {
                return;
            }
            if by != (0.0, 0.0) {
                shift(rects, glyphs, images, by);
            }
            // As it is on screen, but solid: how solid it was is said apart.
            if drawn.len() <= kept {
                drawn.push((0, Layer::default()));
            }
            let (at, copy) = &mut drawn[kept];
            kept += 1;
            *at = slot - layer;
            copy.rects.clear();
            copy.rects.extend_from_slice(rects);
            copy.glyphs.clear();
            copy.glyphs.extend_from_slice(glyphs);
            copy.images.clear();
            copy.images.extend_from_slice(images);
            if solid < 1.0 {
                crate::ui::fade_drawn(rects, glyphs, images, solid);
            }
        });
        drawn.truncate(kept);
        ui.animating |= overlay.age < ENTER_SLIDE;
    }
}

/// Moves what was drawn, with what it is cut to, by whole pixels.
fn shift(rects: &mut [crate::gpu::RectInst], glyphs: &mut [crate::gpu::GlyphInst], images: &mut [crate::gpu::ImageDraw], (dx, dy): (f32, f32)) {
    let clip = |c: &mut [f32; 4]| {
        c[0] += dx;
        c[1] += dy;
        c[2] += dx;
        c[3] += dy;
    };
    for r in rects {
        r.rect[0] += dx;
        r.rect[1] += dy;
        clip(&mut r.clip);
    }
    for g in glyphs {
        g.pos[0] += dx;
        g.pos[1] += dy;
        for (at, by) in g.clip.iter_mut().zip([dx, dy, dx, dy]) {
            *at = at.saturating_add(by as i16);
        }
    }
    for i in images {
        i.inst.rect[0] += dx;
        i.inst.rect[1] += dy;
        clip(&mut i.inst.clip);
    }
}
