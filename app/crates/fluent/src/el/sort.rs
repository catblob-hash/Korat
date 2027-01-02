//! Rows put in another order by dragging them, the same in every list: the row held follows the pointer, no further than
//! the first and the last place of its list, and the others make room for it as it passes them. Let go, everything
//! settles into its new place; Escape puts it back.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use super::*;

/// How far a press has to move to be a drag and not a click.
const THRESHOLD: f32 = 5.0;
/// How near the edge of a list that scrolls the pointer makes it scroll, and how fast it does (a second).
const EDGE: f32 = 26.0;
const SCROLL: f32 = 420.0;
/// How long a row takes to make room, about.
const SETTLE: f32 = 0.16;
/// How long the click that ends a drag is watched for. A drag let go over something else produces no click, and the next
/// real one must not pay for it.
const CLICK_BLOCK: Duration = Duration::from_millis(350);

/// A row as it lay when the drag began: its id, its top (in its list's content) and its height.
type Slot = (String, f32, f32);

struct Held {
    id: String,
    /// The rows it can go among, itself too, in order (none yet while the press is not a drag).
    rows: Vec<Slot>,
    from: usize,
    /// Where the press was, in the list's content, and where the pointer is, in the window.
    down: f32,
    y: f32,
    /// What scrolls the list.
    scroller: u64,
}

#[derive(Default)]
struct State {
    held: Option<Held>,
    /// How far rows are drawn from their places: on their way there.
    off: HashMap<String, f32>,
    stepped: Option<Instant>,
    swallow: Option<Instant>,
}

/// How far a row can go, asked to go `by`, and the place it has there: that of the last row whose middle its leading edge
/// passed.
fn landing(rows: &[Slot], from: usize, by: f32) -> (f32, usize) {
    let (_, top, h) = rows[from];
    let (first, last) = (&rows[0], &rows[rows.len() - 1]);
    let by = by.clamp(first.1 - top, (last.1 + last.2 - h - top).max(first.1 - top));
    let middle = |r: &Slot| r.1 + r.2 / 2.0;
    let to = if by >= 0.0 { rows[from..].iter().rposition(|r| top + h + by > middle(r)).map_or(from, |i| from + i) } else { rows[..from].iter().position(|r| top + by < middle(r)).unwrap_or(from) };
    (by, to)
}

/// How far each row is moved from its place to make room for the one that goes from `from` to `to` (that one: to its new
/// place).
fn room(rows: &[Slot], from: usize, to: usize) -> Vec<f32> {
    let (_, top, h) = rows[from];
    let gap = match (rows.get(from + 1), from.checked_sub(1).map(|i| &rows[i])) {
        (Some(next), _) => next.1 - top - h,
        (None, Some(before)) => top - before.1 - before.2,
        _ => 0.0,
    };
    let mut off = vec![0.0; rows.len()];
    for (i, off) in off.iter_mut().enumerate() {
        if i > from && i <= to {
            *off = -(h + gap);
        } else if i < from && i >= to {
            *off = h + gap;
        }
    }
    off[from] = if to > from { rows[to].1 + rows[to].2 - h - top } else { rows[to].1 - top };
    off
}

/// A list whose rows are dragged: made once a frame by the view that draws it.
#[derive(Clone)]
pub struct Sort(Local<State>);

/// The dragging of the list with this key.
pub fn sort(key: impl Hash) -> Sort {
    Sort(use_state(("sort-list", hash_key(key)), State::default))
}

impl Sort {
    /// Whether a row is being dragged.
    pub fn dragging(&self) -> bool {
        self.0.with(|s| s.held.as_ref().is_some_and(|h| !h.rows.is_empty()))
    }

    /// Whether this one is.
    pub fn lifted(&self, id: &str) -> bool {
        self.0.with(|s| s.held.as_ref().is_some_and(|h| !h.rows.is_empty() && h.id == id))
    }

    /// Whether a click is the end of a drag and not one on the row.
    pub fn swallows_click(&self) -> bool {
        self.0.borrow_mut().swallow.take().is_some_and(|until| Instant::now() <= until)
    }

    /// Before the rows are built: moves them on their way, and scrolls the list while the row held is at its edge.
    pub fn step(&self) {
        let mut scroll = None;
        // (a list at rest asks for nothing: this runs in every frame of a view with one, and asking here for the next frame
        // would never let the window rest)
        if self.0.with(|s| s.held.is_none() && s.off.is_empty() && s.stepped.is_none()) {
            return;
        }
        let going = {
            let s = &mut *self.0.borrow_mut();
            let now = Instant::now();
            let dt = s.stepped.map_or(1.0 / 60.0, |at| (now - at).as_secs_f32()).min(0.05);
            let mut to: HashMap<String, f32> = HashMap::new();
            if let Some(h) = s.held.as_ref().filter(|h| !h.rows.is_empty()) {
                let (by, place) = landing(&h.rows, h.from, h.y + scrolled(h.scroller) - h.down);
                for (i, off) in room(&h.rows, h.from, place).into_iter().enumerate() {
                    to.insert(h.rows[i].0.clone(), if i == h.from { by } else { off });
                }
                // (it is under the pointer, not on its way there)
                s.off.insert(h.id.clone(), by);
                if let Some(view) = rect_by_id(h.scroller) {
                    let way = if h.y < view.y + EDGE { -1.0 } else if h.y > view.bottom() - EDGE { 1.0 } else { 0.0 };
                    let (first, last) = (&h.rows[0], &h.rows[h.rows.len() - 1]);
                    let (top, height) = (h.rows[h.from].1 + by, h.rows[h.from].2);
                    if (way < 0.0 && top > first.1) || (way > 0.0 && top + height < last.1 + last.2) {
                        scroll = Some((h.scroller, way * SCROLL * dt));
                    }
                }
            }
            for id in to.keys() {
                s.off.entry(id.clone()).or_insert(0.0);
            }
            let k = if crate::reduced_motion() { 1.0 } else { 1.0 - (-dt / (SETTLE * 0.35)).exp() };
            let mut moving = false;
            s.off.retain(|id, off| {
                let target = to.get(id).copied().unwrap_or(0.0);
                *off += (target - *off) * k;
                if (target - *off).abs() < 0.25 {
                    *off = target;
                } else {
                    moving = true;
                }
                *off != 0.0 || to.contains_key(id)
            });
            s.stepped = moving.then_some(now);
            moving || scroll.is_some()
        };
        if let Some((id, by)) = scroll {
            with_rt(|rt| rt.scroll_requests.push((id, ScrollRequest::Shift(by))));
        }
        if going {
            repaint();
        }
    }

    /// A row where the drag has it: the one held above the others.
    pub fn place<A>(&self, id: &str, row: El<A>) -> El<A> {
        let off = self.0.with(|s| s.off.get(id).copied().unwrap_or(0.0));
        let row = row.shifted(off);
        if self.lifted(id) { row.raised() } else { row }
    }

    /// What a row (or the part of it that is taken hold of) does with the pointer. `rows`: those of the list it can go
    /// among, itself too, in order, as they lie. `scroller`: the key of what scrolls them. Let go in another place, `put`
    /// hears which row it is now next to, and whether after it.
    pub fn handle<A: 'static>(&self, id: &str, scroller: impl Hash, rows: impl Fn(&A) -> Vec<(String, Rect)> + 'static, put: impl Fn(&mut A, &str, bool) + 'static) -> impl Fn(&mut A, PointerEvent) + 'static {
        let (state, id, scroller) = (self.0.clone(), id.to_owned(), hash_key(scroller));
        move |app: &mut A, e: PointerEvent| match e.phase {
            Phase::Down => state.update(|s| {
                s.swallow = None;
                s.held = Some(Held { id: id.clone(), rows: Vec::new(), from: 0, down: e.y + scrolled(scroller), y: e.y, scroller });
            }),
            Phase::Move => {
                let far = (e.dx * e.dx + e.dy * e.dy).sqrt() >= THRESHOLD;
                let begins = state.with(|s| s.held.as_ref().is_some_and(|h| h.id == id && h.rows.is_empty() && far));
                let slots: Vec<Slot> = if begins { rows(app).into_iter().map(|(id, r)| (id, r.y + scrolled(scroller), r.h)).collect() } else { Vec::new() };
                state.update(|s| {
                    let Some(h) = s.held.as_mut().filter(|h| h.id == id) else { return };
                    h.y = e.y;
                    if begins && let Some(from) = slots.iter().position(|r| r.0 == id) {
                        (h.rows, h.from) = (slots, from);
                    }
                    if !h.rows.is_empty() {
                        repaint();
                    }
                });
            }
            Phase::Up => {
                let landed = state.update(|s| {
                    let h = s.held.take()?;
                    if h.rows.is_empty() {
                        return None;
                    }
                    s.swallow = Some(Instant::now() + CLICK_BLOCK);
                    let (by, to) = landing(&h.rows, h.from, e.y + scrolled(h.scroller) - h.down);
                    s.off.insert(h.id.clone(), by);
                    if to == h.from {
                        return None;
                    }
                    // (each is where it is drawn, now that its place is another)
                    for (r, moved) in h.rows.iter().zip(room(&h.rows, h.from, to)) {
                        *s.off.entry(r.0.clone()).or_insert(0.0) -= moved;
                    }
                    Some((h.rows[to].0.clone(), to > h.from))
                });
                if let Some((next, after)) = landed {
                    put(app, &next, after);
                }
                repaint();
            }
        }
    }

    /// Whatever holds the list: Escape puts the row held back where it was.
    pub fn escapes<A: 'static>(&self, holder: El<A>) -> El<A> {
        if !self.dragging() {
            return holder;
        }
        let state = self.0.clone();
        holder.on_key_global(move |_: &mut A, press| {
            if press.key != Key::Escape {
                return false;
            }
            state.update(|s| {
                s.held = None;
                s.swallow = Some(Instant::now() + CLICK_BLOCK);
            });
            repaint();
            true
        })
    }
}

/// How far the list with this id is scrolled.
fn scrolled(id: u64) -> f32 {
    with_rt(|rt| rt.scrolls.get(&id).map_or(0.0, |s| s.offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<Slot> {
        // (of two heights, four apart)
        vec![("a".into(), 0.0, 20.0), ("b".into(), 24.0, 40.0), ("c".into(), 68.0, 20.0)]
    }

    #[test]
    fn a_row_stays_within_its_list() {
        assert_eq!(landing(&rows(), 0, -500.0), (0.0, 0));
        assert_eq!(landing(&rows(), 0, 500.0), (68.0, 2));
        assert_eq!(landing(&rows(), 2, -500.0), (-68.0, 0));
        assert_eq!(landing(&rows()[..1], 0, 9.0), (0.0, 0), "alone, it does not move");
    }

    #[test]
    fn it_takes_a_place_once_it_passes_the_middle_of_who_has_it() {
        assert_eq!(landing(&rows(), 0, 23.0).1, 0);
        assert_eq!(landing(&rows(), 0, 25.0).1, 1);
        assert_eq!(landing(&rows(), 2, -23.0).1, 2);
        assert_eq!(landing(&rows(), 2, -25.0).1, 1);
    }

    #[test]
    fn the_others_make_room_of_its_height() {
        assert_eq!(room(&rows(), 0, 2), [68.0, -24.0, -24.0]);
        assert_eq!(room(&rows(), 2, 0), [24.0, 24.0, -68.0]);
        assert_eq!(room(&rows(), 1, 0), [44.0, -24.0, 0.0]);
        assert_eq!(room(&rows(), 1, 1), [0.0, 0.0, 0.0]);
    }
}
