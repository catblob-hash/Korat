//! When the next frame is drawn, and what it has to do. A frame that runs the views builds the whole element tree, lays
//! it out and paints it; one for something that only paints itself differently (the spinner, a hover fading, the wheel's
//! easing) paints the last tree again ([`fluent::el::render_scrolled`]). Nothing due: nothing is drawn.

use std::time::{Duration, Instant};

/// The least time between two frames that only work from other threads drives (a token, a step): about 60 a second, a
/// little under a 60 Hz display's interval so as never to miss one of its refreshes.
const CONTENT: Duration = Duration::from_millis(13);
/// The least time after a frame that showed nothing new: the display did not hold that one, so nothing holds the next.
const REFRESH: Duration = Duration::from_millis(8);
/// The time between frames while the mouse is held still: its element hears of it every frame, which asks for another.
const HELD: Duration = Duration::from_millis(50);

/// What a frame asks for next.
#[derive(Clone, Copy, Debug, Default)]
pub struct Asked {
    /// Something painted is still moving: the next refresh, painted again.
    pub animating: bool,
    /// What handlers changed is not on screen yet: the views again.
    pub again: bool,
    /// The views again in so many seconds (a caret's blink, a hover text's delay).
    pub wake_in: Option<f32>,
    /// The last tree painted again in so many seconds (the spinner's next position).
    pub paint_wake_in: Option<f32>,
    /// Whether the frame ran the views: one that did not heard nothing from them, so what they asked for stands.
    pub views_ran: bool,
}

#[derive(Debug, Default)]
pub struct Pace {
    /// A frame is wanted at the next refresh.
    now: bool,
    /// The next frame runs the views.
    views: bool,
    views_at: Option<Instant>,
    paint_at: Option<Instant>,
    /// Input came since the last frame.
    input: bool,
    last: Option<Instant>,
    /// The last frame showed nothing new.
    same: bool,
}

impl Pace {
    /// Input: the views run at the next refresh.
    pub fn input(&mut self) {
        self.input = true;
        match self.last.filter(|_| self.same).map(|l| l + REFRESH).filter(|at| *at > Instant::now()) {
            Some(at) => self.views_by(at),
            None => (self.now, self.views) = (true, true),
        }
    }

    /// The pointer moved over what only paints its hover: the last tree painted again at the next refresh, which runs the
    /// views itself if it finds something that hears the pointer arrive ([`fluent::el::render_scrolled`]).
    pub fn pointer(&mut self) {
        self.now = true;
    }

    /// Work came from another thread: the views run, at once or when the last frame is old enough.
    pub fn work(&mut self, now: Instant) {
        match self.last.map(|l| l + CONTENT).filter(|at| *at > now) {
            Some(at) => self.views_by(at),
            None => (self.now, self.views) = (true, true),
        }
    }

    fn views_by(&mut self, at: Instant) {
        self.views_at = Some(self.views_at.map_or(at, |v| v.min(at)));
    }

    /// Whether a frame is wanted at the next refresh, by now.
    pub fn due(&mut self, now: Instant) -> bool {
        if self.views_at.is_some_and(|t| t <= now) {
            self.views_at = None;
            (self.now, self.views) = (true, true);
        }
        if self.paint_at.is_some_and(|t| t <= now) {
            self.paint_at = None;
            self.now = true;
        }
        self.now
    }

    /// When to look again with nothing happening before then.
    pub fn next(&self) -> Option<Instant> {
        [self.views_at, self.paint_at].into_iter().flatten().min()
    }

    /// A frame begins: whether it has to run the views.
    pub fn begin(&mut self, now: Instant) -> bool {
        self.last = Some(now);
        self.now = false;
        std::mem::take(&mut self.views)
    }

    /// The frame is drawn, and asks for this. `held`: a mouse button is down.
    pub fn end(&mut self, a: Asked, held: bool) {
        let now = Instant::now();
        let after = |s: f32| now + Duration::from_secs_f32(s.max(0.001));
        if a.views_ran {
            self.views_at = None;
        }
        if let Some(s) = a.wake_in {
            self.views_by(after(s));
        }
        self.paint_at = a.paint_wake_in.map(after);
        if a.animating {
            self.now = true;
        }
        if a.again {
            if held && !std::mem::take(&mut self.input) {
                self.views_by(now + HELD);
            } else {
                (self.now, self.views) = (true, true);
            }
        }
        self.input = false;
    }

    /// The frame that ended showed something `new`, or was not worth drawing.
    pub fn showed(&mut self, new: bool) {
        self.same = !new;
        if self.same && std::mem::take(&mut self.now) {
            let at = self.last.unwrap_or_else(Instant::now) + REFRESH;
            if std::mem::take(&mut self.views) {
                self.views_by(at);
            } else {
                self.paint_at = Some(self.paint_at.map_or(at, |p| p.min(at)));
            }
        }
    }

    /// Another frame by `at`, whatever the last one asked for.
    pub fn by(&mut self, at: Instant) {
        self.paint_at = Some(self.paint_at.map_or(at, |p| p.min(at)));
    }

    /// Whether the last frame showed nothing new: the next may not either.
    pub fn same(&self) -> bool {
        self.same
    }

    /// Nothing can be shown (the window is covered or minimised): nothing is due until it can, then all of it is.
    pub fn hidden(&mut self) {
        *self = Self { views: true, ..Self::default() };
    }

    /// A frame that could not be shown, tried again at `at`.
    pub fn retry(&mut self, at: Instant) {
        self.hidden();
        self.views_at = Some(at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUIET: Asked = Asked { animating: false, again: false, wake_in: None, paint_wake_in: None, views_ran: true };

    #[test]
    fn nothing_due_draws_nothing() {
        let mut p = Pace::default();
        p.input();
        let t = Instant::now();
        assert!(p.due(t) && p.begin(t));
        p.end(QUIET, false);
        assert!(!p.due(t + Duration::from_secs(60)) && p.next().is_none());
    }

    #[test]
    fn the_spinner_only_paints() {
        let mut p = Pace::default();
        let t = Instant::now();
        p.begin(t);
        p.end(Asked { paint_wake_in: Some(0.125), ..QUIET }, false);
        assert!(!p.due(t));
        let later = t + Duration::from_millis(400);
        assert!(p.due(later) && !p.begin(later), "no views");
        // (what the views asked for still stands after a frame without them)
        p.end(Asked { wake_in: Some(0.5), ..QUIET }, false);
        p.begin(later);
        p.end(Asked { paint_wake_in: Some(0.125), views_ran: false, ..QUIET }, false);
        let blink = Instant::now() + Duration::from_millis(600);
        assert!(p.due(blink) && p.begin(blink), "the views' own wake is kept");
    }

    #[test]
    fn work_is_held_to_the_content_rate() {
        let mut p = Pace::default();
        let t = Instant::now();
        p.begin(t);
        p.end(QUIET, false);
        p.work(t + Duration::from_millis(2));
        assert!(!p.due(t + Duration::from_millis(5)));
        assert!(p.due(t + CONTENT) && p.begin(t + CONTENT));
        // (input is not)
        p.end(QUIET, false);
        p.input();
        assert!(p.due(t + CONTENT));
    }

    #[test]
    fn frames_that_show_nothing_new_keep_to_a_rate() {
        let mut p = Pace::default();
        let t = Instant::now();
        p.input();
        assert!(p.begin(t));
        p.end(Asked { animating: true, ..QUIET }, false);
        p.showed(false);
        p.input();
        assert!(!p.due(t) && p.due(t + REFRESH) && p.begin(t + REFRESH), "input after one: the views, a refresh later");
        p.end(Asked { animating: true, ..QUIET }, false);
        p.showed(true);
        assert!(p.due(t), "after one that did, the display sets the pace");
    }

    #[test]
    fn a_still_press_slows_down() {
        let mut p = Pace::default();
        let t = Instant::now();
        p.input();
        p.begin(t);
        p.end(Asked { again: true, ..QUIET }, true);
        assert!(p.due(t), "what the press changed, at once");
        p.begin(t);
        p.end(Asked { again: true, ..QUIET }, true);
        assert!(!p.due(Instant::now()) && p.due(Instant::now() + HELD));
    }
}
