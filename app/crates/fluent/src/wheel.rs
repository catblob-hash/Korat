//! One wheel for everything that scrolls: which of them a turn of it goes to, and how what it moves gets there.
//!
//! An element with a scroller ([`crate::el::El::scroll_y`]), a leaf that scrolls what it paints ([`crate::ui::Scroll`], a text field,
//! a terminal) and a box that scrolls sideways all take the wheel here, so a notch is the same everywhere.
//!
//! A turn of the wheel belongs to one of them from its first notch to its last: the innermost under the pointer with somewhere to go
//! that way. Notches closer together than [`TURN_ENDS`] are one turn, whichever way they go: begun inside, it never leaks to what is
//! around, and begun outside, it never slips into what comes under the pointer. At its end it stays there, and what is left of the turn
//! goes nowhere. Turned again, once the wheel has rested or the fingers have come down anew, it goes to whoever then has room.

use std::collections::HashMap;

use crate::text::FxBuild;
use crate::ui::{Input, Rect, Ui};

/// Which way a scroller moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WheelAxis {
    Down,
    Across,
}

/// The wheel at rest for this long, in seconds, has ended its turn: longer than between the notches of one, or the strokes of a finger
/// that goes on, and no longer than it takes to mean another.
const TURN_ENDS: f32 = 0.25;
/// The pointer taken further than this off what a turn moves has ended it as well: the hand went elsewhere, not the page.
const TURN_LEFT: f32 = 10.0;
/// Less room than this is none.
const ROOM: f32 = 0.5;
/// How long what the wheel (or a request) has left to go takes to fall to a third: a notch is all but there in four frames.
const EASE: f32 = 0.025;

/// One frame on from `at` towards `to`: where that is, and whether there is more to go.
pub(crate) fn ease(at: f32, to: f32, dt: f32) -> (f32, bool) {
    let left = (to - at) * (-dt / EASE).exp();
    if left.abs() <= 0.5 { (to, false) } else { (to - left, true) }
}

/// Something that takes the wheel: how far it can go back and on.
#[derive(Clone, Copy, Debug)]
struct Taker {
    id: u64,
    axis: WheelAxis,
    back: f32,
    on: f32,
}

/// One that is painted by a leaf, as of the last frame.
#[derive(Clone, Copy, Debug)]
struct Leaf {
    taker: Taker,
    /// The element that paints it, 0 where there are none.
    node: u64,
    rect: Rect,
    layer: usize,
}

/// A turn of the wheel under way.
#[derive(Clone, Copy, Debug, Default)]
struct Turn {
    owner: u64,
    /// When it last moved.
    at: f32,
    /// Where the pointer was when it was last over the owner.
    pointer: (f32, f32),
}

/// An offset on its way where the wheel sent it.
#[derive(Clone, Copy, Debug)]
struct Glide {
    to: f32,
    /// Where it was left. Found elsewhere, something else has moved it, and it goes no further.
    left_at: f32,
    seen: bool,
}

#[derive(Default)]
pub(crate) struct Wheel {
    /// Those of the last frame, what lies inside another later, and this frame's as they are painted.
    leaves: Vec<Leaf>,
    next: Vec<Leaf>,
    /// Down and across.
    turns: [Turn; 2],
    /// Whose this frame's wheel is.
    given: [u64; 2],
    routed: bool,
    /// Something was painted since the last frame began. One given up before that (`el::render_scrolled`) says nothing of the leaves.
    pub(crate) painted: bool,
    /// The element whose leaf is being painted.
    pub(crate) painting: u64,
    glides: HashMap<u64, Glide, FxBuild>,
}

/// How far the wheel turned, back being positive. With Shift held a plain wheel goes across, as in a browser.
fn turned(input: &Input, axis: WheelAxis) -> f32 {
    let across = input.shift && input.scroll_x == 0.0;
    match axis {
        WheelAxis::Down => if across { 0.0 } else { input.scroll },
        WheelAxis::Across => if across { input.scroll } else { input.scroll_x },
    }
}

impl Wheel {
    pub(crate) fn begin_frame(&mut self, input: &Input) {
        (self.given, self.routed, self.painting) = ([0; 2], false, 0);
        if input.scroll_began {
            self.turns = [Turn::default(); 2];
        }
        if std::mem::take(&mut self.painted) {
            std::mem::swap(&mut self.leaves, &mut self.next);
            self.next.clear();
            self.glides.retain(|_, glide| std::mem::take(&mut glide.seen));
        }
    }
}

impl Ui<'_> {
    /// Says whose this frame's wheel is. `path` is what the pointer is over, from the innermost element out, each with how far it can
    /// go back and on if it scrolls, and `there` whether an element that scrolls is in the tree at all. Leaves are known from the last frame.
    pub(crate) fn route_wheel(&mut self, path: &[(u64, Option<(f32, f32)>)], there: impl Fn(u64) -> bool) {
        self.mem.wheel.routed = true;
        let Some((x, y)) = self.input.pointer.filter(|_| !self.mem.block_pointer) else { return };
        for (which, axis) in [WheelAxis::Down, WheelAxis::Across].into_iter().enumerate() {
            let turned = turned(self.input, axis);
            if turned == 0.0 {
                continue;
            }
            let mut takers: Vec<(usize, Taker)> = Vec::new();
            for leaf in self.mem.wheel.leaves.iter().rev() {
                let depth = if leaf.node == 0 { Some(0) } else { path.iter().position(|(id, _)| *id == leaf.node) };
                if leaf.taker.axis == axis
                    && leaf.rect.contains(x, y)
                    && !self.popup_over(leaf.layer, x, y)
                    && let Some(depth) = depth
                {
                    takers.push((depth, leaf.taker));
                }
            }
            if axis == WheelAxis::Down {
                takers.extend(path.iter().enumerate().filter_map(|(depth, (id, room))| room.map(|(back, on)| (depth, Taker { id: *id, axis, back, on }))));
            }
            // (a leaf before the element it lies in)
            takers.sort_by_key(|(depth, _)| *depth);
            let mut turn = self.mem.wheel.turns[which];
            let over = |owner: u64| takers.iter().any(|(_, taker)| taker.id == owner);
            let known = |owner: u64| owner != 0 && (there(owner) || self.mem.wheel.leaves.iter().any(|leaf| leaf.taker.id == owner));
            let near = (x - turn.pointer.0).hypot(y - turn.pointer.1) <= TURN_LEFT;
            if self.time - turn.at > TURN_ENDS || !(over(turn.owner) || near && known(turn.owner)) {
                turn.owner = takers.iter().find(|(_, taker)| (if turned > 0.0 { taker.back } else { taker.on }) > ROOM).map_or(0, |(_, taker)| taker.id);
            }
            if over(turn.owner) {
                turn.pointer = (x, y);
            }
            turn.at = self.time;
            self.mem.wheel.turns[which] = turn;
            self.mem.wheel.given[which] = turn.owner;
        }
    }

    /// Whose this frame's wheel is, if it is `id`'s: how far it turned.
    pub(crate) fn wheel_given(&self, id: u64, axis: WheelAxis) -> f32 {
        if id != 0 && self.mem.wheel.given[axis as usize] == id { turned(self.input, axis) } else { 0.0 }
    }

    /// For a leaf that scrolls something in `r`, asked every frame: how far this frame's wheel is to move it, back being positive.
    /// `back` and `on` are how far it can go either way, by which the next turn of the wheel finds out whose it is.
    pub fn wheel_share(&mut self, id: u64, r: &Rect, axis: WheelAxis, back: f32, on: f32) -> f32 {
        self.mem.wheel.painted = true;
        if back <= ROOM && on <= ROOM && !self.mem.wheel.turns.iter().any(|turn| turn.owner == id) {
            return 0.0;
        }
        let mut leaf = Leaf { taker: Taker { id, axis, back, on }, node: self.mem.wheel.painting, rect: r.intersect(&self.clip), layer: self.layer };
        // With no elements around, the first leaf to ask finds it out, for all of them there were.
        if turned(self.input, axis) != 0.0 && !self.mem.wheel.routed {
            match self.mem.wheel.leaves.iter_mut().find(|known| known.taker.id == id) {
                Some(known) => *known = leaf,
                None => self.mem.wheel.leaves.push(leaf),
            }
            self.route_wheel(&[], |_| false);
        }
        let share = self.wheel_given(id, axis).clamp(-on.max(0.0), back.max(0.0));
        // (what it has left from here: there may be no frame before the wheel turns again)
        (leaf.taker.back, leaf.taker.on) = (back - share, on + share);
        self.mem.wheel.next.push(leaf);
        share
    }

    /// The offset, now `at` and between 0 and `max`, of something a leaf scrolls in `r`: where the wheel has it this frame. Asked every
    /// frame, it brings it there as every scroller goes. Moved by anything else meanwhile, it stays where that put it.
    pub fn wheel(&mut self, id: u64, r: &Rect, axis: WheelAxis, at: f32, max: f32) -> f32 {
        let (max, held) = (max.max(0.0), self.mem.wheel.glides.remove(&id).filter(|glide| (glide.left_at - at).abs() < 0.01));
        let at = at.clamp(0.0, max);
        let to = held.map_or(at, |glide| glide.to.clamp(0.0, max));
        let turned = self.wheel_share(id, r, axis, to, max - to);
        let to = (to - turned).clamp(0.0, max);
        // (a trackpad's comes smooth as it is: see `Scroll::advance_by`)
        let (now, more) = if turned != 0.0 && self.input.scroll_is_pixels { (to, false) } else { ease(at, to, self.dt) };
        if more {
            self.animating = true;
            self.mem.wheel.glides.insert(id, Glide { to, left_at: now, seen: true });
        }
        now
    }
}
