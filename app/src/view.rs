//! One window's app and its frames: what the shell around it (the desktop's window, a page in a browser) hands it is input, and what it
//! hands back is a scene, when one is due and what the pointer looks like.

use std::time::{Duration, Instant};

use fluent::ui::{Clipboard, CursorKind, Input, Ui, UiMemory};
use fluent::{Renderer, Scene, TextCtx};

use crate::app::App;
use crate::pace::{Asked, Pace};
use crate::{agent, pics, services, ui, workflow_tools};

/// One window's app and what its frames keep (the text and the renderer are every window's).
pub struct View {
    pub app: App,
    pub scene: Scene,
    /// The scene on screen, and what else it was drawn from (none: whatever is there has to be drawn over).
    pub shown: Scene,
    pub looks: Option<Looks>,
    /// What `shown` was drawn from, whether or not it has to be drawn over.
    pub drawn: Option<Looks>,
    /// When the colours last changed: what was on screen then fades out over them ([`View::fade`]).
    pub changed: Option<Instant>,
    pub mem: UiMemory,
    pub input: Input,
    pub started: Instant,
    pub last_frame: Instant,
    pub scale: f32,
    pub size_px: (u32, u32),
    /// When the next frame is due, and whether it runs the views.
    pub pace: Pace,
}

/// What a frame looks like besides its scene.
#[derive(Clone, Copy, PartialEq)]
pub struct Looks {
    pub theme: fluent::Theme,
    /// It is the Agent's theme: this app's with its own colours for code.
    pub agent: bool,
    pub size_px: (u32, u32),
    pub scale: f32,
    /// The glyph atlas was started over, pixels went into pictures (see `TextCtx::epoch`, `pics::handed`).
    pub atlas: u32,
    pub pixels: u64,
}

/// What moves only for show does so unless the system is set to have less of it.
pub fn follow_motion() {
    #[cfg(all(target_os = "macos", feature = "desktop"))]
    fluent::set_reduced_motion(crate::mac::reduces_motion());
    #[cfg(all(windows, feature = "desktop"))]
    fluent::set_reduced_motion(crate::win::reduces_motion());
}

/// Whether the wheel event under way is a trackpad's own, sent after the fingers left it.
pub fn coasting() -> bool {
    #[cfg(all(target_os = "macos", feature = "desktop"))]
    return crate::mac::coasting();
    #[cfg(not(all(target_os = "macos", feature = "desktop")))]
    false
}

/// Whether two scenes draw the same.
pub fn same_scene(a: &Scene, b: &Scene) -> bool {
    use bytemuck::{bytes_of, cast_slice};
    let drawn = |l: &&fluent::gpu::Layer| !(l.rects.is_empty() && l.images.is_empty() && l.glyphs.is_empty());
    let same = |a: &fluent::gpu::Layer, b: &fluent::gpu::Layer| {
        cast_slice::<_, u8>(&a.rects) == cast_slice::<_, u8>(&b.rects)
            && cast_slice::<_, u8>(&a.glyphs) == cast_slice::<_, u8>(&b.glyphs)
            && a.images.len() == b.images.len()
            && a.images.iter().zip(&b.images).all(|(a, b)| a.image == b.image && bytes_of(&a.inst) == bytes_of(&b.inst))
    };
    let (mut a_layers, mut b_layers) = (a.layers.iter().filter(drawn), b.layers.iter().filter(drawn));
    a.ground_covered == b.ground_covered
        && loop {
            match (a_layers.next(), b_layers.next()) {
                (None, None) => break true,
                (Some(a), Some(b)) if same(a, b) => {}
                _ => break false,
            }
        }
}

pub struct FrameOutcome {
    pub cursor: CursorKind,
    /// A resize cursor the canvas asked for (edges as `graph::L` … bits; 0: none).
    pub resize: u8,
    pub ime_area: Option<fluent::ui::Rect>,
    /// The field with focus takes Latin letters only: the input method types them (`mac::roman_only`).
    pub ime_roman: bool,
    /// It is not what is on screen already.
    pub new: Option<Looks>,
}

/// How many frames in a row may be left out for not being settled ([`fluent::el::unsettled`]).
const UNSEEN_FRAMES: u32 = 4;
/// How long the window takes to go from one theme's colours to another's.
pub const THEME_FADE: f32 = 0.26;
/// How long a frame waits for what the page it opens shows ([`agent::await_page`]): less than is seen as a delay.
const PAGE_WAIT: Duration = Duration::from_millis(50);

impl View {
    /// The pointer is at `p`. Answers whether that takes a frame: not from one spot of the canvas to another that looks
    /// the same with the pointer on it.
    /// Whether the Agent's page is showing.
    pub fn on_agent(&self) -> bool {
        ui::on_agent(&self.app)
    }

    pub fn pointer_moved(&mut self, p: (f32, f32)) -> bool {
        self.input.pointer = Some(p);
        // (the Agent's page: its views read no pointer, so a move only paints, unless a button is down)
        if self.on_agent() && !self.input.down {
            self.pace.pointer();
            return true;
        }
        let draws = self.input.down || ui::pointer_shows(&self.app, p);
        if draws {
            self.pace.input();
        }
        draws
    }

    pub fn new(app: App, scale: f32, size_px: (u32, u32)) -> Self {
        let now = Instant::now();
        Self { app, scene: Scene::default(), shown: Scene::default(), looks: None, drawn: None, changed: None, mem: UiMemory::default(), input: Input::default(), started: now, last_frame: now, scale, size_px, pace: Pace::default() }
    }

    /// What a frame does besides being drawn, for a window that is not seen: the Agent and the runs go on without one.
    pub fn unseen(&mut self) {
        self.app.sync();
        agent::tick(&mut self.app);
        self.app.tick();
        services::look(&mut self.app);
        workflow_tools::look(&mut self.app);
    }

    /// Makes the next frame's scene, which [`View::draw`] then draws.
    pub fn frame(&mut self, text: &mut TextCtx, clipboard: &mut dyn Clipboard) -> FrameOutcome {
        let t0 = Instant::now();
        let dt = t0.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = t0;
        let time = t0.duration_since(self.started).as_secs_f32();
        let mut views = self.pace.begin(t0);
        // (what another `App` of the data folder changed in the settings, before anything here reads them)
        views |= self.app.sync();
        // (the Agent's host: what its threads left, before its views look)
        views |= agent::tick(&mut self.app);
        let on_agent = self.on_agent();
        agent::shown(&mut self.app, on_agent);
        let agents = on_agent || ui::settings::on_agent(&self.app);
        let theme = if agents { agent::theme(&self.app) } else { self.app.theme() };
        let size = (self.size_px.0 as f32 / self.scale, self.size_px.1 as f32 / self.scale);
        text.set_scale(self.scale);
        views |= self.app.tick();
        if views {
            // (a phone offers no services to other programs)
            if !cfg!(feature = "phone") {
                services::look(&mut self.app);
            }
            workflow_tools::look(&mut self.app);
        }
        let epoch = text.epoch;
        self.scene.clear();
        // (drags and the wheel move the canvas before the frame is built: drawn where the pointer is, not a frame late)
        if !on_agent {
            ui::pre_frame(&mut self.app, &mut self.input);
        }
        // (what asked for a frame up to here is in this one; only a popover, placed by the last frame's layout, needs
        // one more to follow what moved)
        let asked = fluent::el::take_repaint_request();
        let follow = asked && fluent::el::overlay_open();
        views |= asked;
        fluent::el::set_theme(theme);
        fluent::el::set_window_size(size.0, size.1);
        fluent::el::set_window_scale(self.scale);
        let held = self.input.down;
        let (mut run, mut wait) = (0, None);
        let (painted, again, animating, wake_in, paint_wake_in, cursor, ime_area, ime_roman, resize) = loop {
            ui::take_resize_cursor();
            let mut ui = Ui::new(&mut self.scene, text, theme, &self.input, &mut self.mem, clipboard, self.scale, size, if run == 0 { dt } else { 0.0 }, time);
            ui.was = self.looks.filter(|was| was.size_px == self.size_px && was.scale == self.scale && was.atlas == epoch).map(|_| &self.shown);
            // Nothing but the clock or something easing since the last frame: its tree painted again, if it can be.
            let painted = if views || run > 0 { None } else { fluent::el::render_scrolled(&mut self.app, &mut ui) };
            let again = match painted {
                Some(p) => p.again,
                None => {
                    fluent::el::begin_views(run > 0);
                    // (a phone's interface is its own: only the canvas is drawn here)
                    #[cfg(feature = "phone")]
                    let view = ui::flow::touch::alone(&mut self.app);
                    #[cfg(not(feature = "phone"))]
                    let view = ui::root(&mut self.app);
                    fluent::el::render(view, &mut self.app, &mut ui)
                }
            };
            let made = (painted, again, ui.animating, ui.wake_in, ui.paint_wake_in, ui.cursor, ui.ime_area, ui.ime_roman, ui::take_resize_cursor());
            // (a page just opened, laid out before it is known how big its parts are, or while what it shows is still being
            // read: the frame after this one, which has it all in its place, is the one to show)
            if painted.is_some() || run == UNSEEN_FRAMES {
                break made;
            }
            let answered = agent::await_page(&mut self.app, *wait.get_or_insert_with(|| Instant::now() + PAGE_WAIT));
            if !answered && !fluent::el::unsettled() {
                break made;
            }
            run += 1;
            self.input.end_frame();
            self.scene.clear();
        };
        pics::sweep();
        // (the atlas started over midway: what was drawn before that is stale)
        let stale = text.epoch != epoch;
        self.input.end_frame();
        // (what solid surfaces cover is not drawn: the grounds under the canvas, the canvas under the nodes)
        self.scene.cull_occluded(self.size_px);
        let looks = Looks { theme, agent: agents, size_px: self.size_px, scale: self.scale, atlas: text.epoch, pixels: pics::handed() };
        let fading = self.changed.is_some() || self.recolours(&looks);
        let new = (fading || self.looks != Some(looks) || !same_scene(&self.scene, &self.shown)).then_some(looks);
        let again = again || follow || stale || fluent::el::take_repaint_request();
        let held = held || self.mem.holds_other_button();
        self.pace.end(Asked { animating: animating || fading || painted.is_some_and(|p| p.moving), again, wake_in, paint_wake_in, views_ran: painted.is_none() }, held);
        self.pace.showed(new.is_some());
        FrameOutcome { cursor, resize, ime_area, ime_roman, new }
    }

    /// Whether `looks` are what is on screen in other colours: light for dark, or other colours for code. Not the Agent's page after
    /// one that isn't, which is another page.
    pub fn recolours(&self, looks: &Looks) -> bool {
        self.drawn.is_some_and(|was| was.theme != looks.theme && (was.size_px, was.scale) == (looks.size_px, looks.scale) && (was.theme.dark != looks.theme.dark || was.agent == looks.agent)) && !fluent::reduced_motion()
    }

    /// Goes from one theme to another by degrees: a picture of the window as it was, over the window as it is, less of it with every
    /// frame. Nothing is where it wasn't, so all that is seen to change is the colours, a picture's or a terminal's as much as the
    /// text's.
    pub fn fade(&mut self, renderer: &mut Renderer, looks: &Looks) {
        // (glyphs placed anew are not where the scene before them has them)
        if let Some(was) = self.drawn.filter(|was| self.recolours(looks) && was.atlas == looks.atlas) {
            renderer.keep_still(&self.shown, &was.theme, was.size_px);
            self.changed = Some(Instant::now());
        }
        let gone = |since: Instant| (since.elapsed().as_secs_f32() / THEME_FADE).min(1.0);
        self.changed = self.changed.filter(|since| gone(*since) < 1.0 && self.drawn.is_some_and(|was| was.size_px == looks.size_px));
        renderer.fade_still(self.changed.map_or(0.0, |since| {
            let t = gone(since);
            1.0 - t * t * (3.0 - 2.0 * t)
        }));
    }

    /// Draws the scene made last.
    pub fn draw(&mut self, text: &mut TextCtx, renderer: &mut Renderer, target: &fluent::gpu::Target, looks: Looks) -> fluent::gpu::Sent {
        text.flush_atlases(renderer);
        self.fade(renderer, &looks);
        let submission = renderer.render(&self.scene, &looks.theme, target, looks.size_px);
        std::mem::swap(&mut self.scene, &mut self.shown);
        (self.looks, self.drawn) = (Some(looks), Some(looks));
        submission
    }
}
