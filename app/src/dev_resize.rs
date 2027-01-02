//! `KORAT_DEV_RESIZE` (debug builds, macOS): the window and the side panel's divider moved by a script with a page in the
//! panel, and how far the page's view was from its place in every frame. Run it with a page on show:
//!
//! ```text
//! KORAT_SCENE_URL=http://localhost:8000 KORAT_DEV_RESIZE=5 korat --demo graph --agent-scene page
//! ```
//!
//! `5`: the seconds to wait for the page first.

use std::time::{Duration, Instant};

use winit::window::Window;

use crate::app::App;

#[derive(Clone, Copy, Debug)]
pub enum Step {
    /// The window's size, `0..=1` of the way from the large one to the small one.
    Window(f64),
    /// The divider, `0..=1` of the way from a narrow panel to a wide one.
    Divider(f64),
    /// The part that ran is over: what it measured.
    Report(&'static str),
    Done,
}

/// The steps, a display's refresh apart.
pub fn script(wait: Duration, mut send: impl FnMut(Step)) {
    let mut run = |name: &'static str, step: fn(f64) -> Step| {
        for n in 0..240 {
            // (there and back twice, slow at the ends as a hand is)
            let t = f64::from(n) / 239.0 * 2.0;
            send(step(0.5 - 0.5 * (t * std::f64::consts::TAU).cos()));
            std::thread::sleep(Duration::from_millis(16));
        }
        std::thread::sleep(Duration::from_millis(1500));
        send(Step::Report(name));
    };
    std::thread::sleep(wait);
    run("window", Step::Window);
    run("divider", Step::Divider);
    send(Step::Done);
}

#[derive(Default)]
pub struct Probe {
    frames: u32,
    off: u32,
    worst: f64,
    /// When the view was last in its place, while it is not.
    since: Option<Instant>,
    longest: Duration,
    /// A frame's time on this thread, all of them and the longest.
    spent: Duration,
    slowest: Duration,
}

impl Probe {
    pub fn step(&mut self, step: Step, window: &Window, app: &mut App) {
        match step {
            Step::Window(t) => {
                // (from the run loop, as an edge being dragged does it, not from within a handler of winit's: the frame for the
                // new size is then drawn before the size is on screen)
                if let Some(view) = crate::ns_view(window) {
                    crate::mac::resize_soon(view, (1440.0 - 460.0 * t, 920.0 - 300.0 * t));
                }
            }
            Step::Divider(t) => {
                if let Some(m) = app.agent.app.as_deref_mut() {
                    agent_page::page::set_side_flex(m, 0.9 + 2.0 * t);
                }
            }
            Step::Report(name) => {
                eprintln!(
                    "dev-resize: {name}: {} frames, the page out of place in {} of them, by {:.0} pt at most, for {} ms at the longest; a frame {:.1} ms, {:.1} at most",
                    self.frames,
                    self.off,
                    self.worst,
                    self.longest.as_millis(),
                    self.spent.as_secs_f64() * 1e3 / f64::from(self.frames.max(1)),
                    self.slowest.as_secs_f64() * 1e3,
                );
                *self = Self::default();
            }
            Step::Done => {}
        }
    }

    /// A frame is on its way to the display, begun at `began`.
    pub fn frame(&mut self, app: &mut App, began: Instant) {
        let Some((want, at)) = app.agent.app.as_deref_mut().and_then(agent_page::page::page_placed) else { return };
        let spent = began.elapsed();
        self.frames += 1;
        self.spent += spent;
        self.slowest = self.slowest.max(spent);
        let off = at.map_or(f64::INFINITY, |at| [want.0 - at.0, want.1 - at.1, want.2 - at.2, want.3 - at.3].into_iter().fold(0.0, |most: f64, d| most.max(d.abs())));
        // (whole points are what WebKit lays a page out in)
        if off <= 1.0 {
            self.since = None;
            return;
        }
        self.off += 1;
        if off.is_finite() {
            self.worst = self.worst.max(off);
        }
        self.longest = self.longest.max(self.since.get_or_insert(began).elapsed());
    }
}
