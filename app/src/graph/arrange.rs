//! What is selected put in order, as ComfyUI's selection tools do (its `arrange.ts` and `selectionGridLayout.ts`): lined up at an edge
//! or a middle, spread evenly, made as wide or as high as one another, or tidied into the rows and columns it already nearly is in.

use super::*;

/// The gap a mess is tidied to, and the widest one can be asked for (canvas).
const TIDY_GAP: f32 = 40.0;
pub const TIDY_MOST: f32 = 120.0;

/// Boxes this near are in one lane when they are spread (canvas).
const LANE: f32 = 20.0;

/// What was selected as it was tidied, the gap it was tidied to, and where it was then: its slider stays over that, not to slip away
/// from under the pointer as things move apart.
pub struct Tidied {
    pub sel: Vec<u64>,
    pub gap: f32,
    pub over: Rect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arrange {
    Left,
    Center,
    Right,
    Top,
    Middle,
    Bottom,
    SpreadX,
    SpreadY,
    Width,
    Height,
}

/// What is moved: the nodes and packs selected (a group is a frame around them, and stays).
fn boxes(g: &Graph) -> Vec<(u64, Rect)> {
    g.sel.iter().filter(|id| g.node(**id).is_some() || g.pack(**id).is_some()).filter_map(|id| Some((*id, g.item_rect(*id)?))).collect()
}

/// Those that can have another size: a node that is open; a pack only gets wider.
fn sizable(g: &Graph, how: Arrange) -> Vec<(u64, Rect)> {
    boxes(g).into_iter().filter(|(id, _)| g.node(*id).map_or(how == Arrange::Width, |n| !n.collapsed)).collect()
}

/// Whether there is enough selected for it.
pub fn can_align(g: &Graph, how: Arrange) -> bool {
    match how {
        Arrange::Width | Arrange::Height => sizable(g, how).len() >= 2,
        Arrange::SpreadX | Arrange::SpreadY => boxes(g).len() >= 3,
        _ => boxes(g).len() >= 2,
    }
}

/// Lines up, spreads or sizes what is selected.
pub fn align_sel(app: &mut App, how: Arrange) {
    let g = &mut app.graph;
    if !can_align(g, how) {
        return;
    }
    if matches!(how, Arrange::Width | Arrange::Height) {
        let all = sizable(g, how);
        let (w, h) = all.iter().fold((0.0f32, 0.0f32), |m, (_, r)| (m.0.max(r.w), m.1.max(r.h)));
        for (id, _) in all {
            if let Some(n) = g.node_mut(id) {
                *(if how == Arrange::Width { &mut n.w } else { &mut n.h }) = if how == Arrange::Width { w } else { h };
            } else if let Some(p) = g.pack_mut(id) {
                p.w = w;
            }
        }
    } else {
        for (id, (x, y)) in aligned(&boxes(g), how) {
            g.set_item_pos(id, x, y);
        }
    }
    save(app);
    repaint();
}

fn aligned(all: &[(u64, Rect)], how: Arrange) -> Vec<(u64, (f32, f32))> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for (_, r) in all {
        (x0, y0, x1, y1) = (x0.min(r.x), y0.min(r.y), x1.max(r.right()), y1.max(r.bottom()));
    }
    let to = |r: &Rect| match how {
        Arrange::Left => (x0, r.y),
        Arrange::Center => ((x0 + x1 - r.w) * 0.5, r.y),
        Arrange::Right => (x1 - r.w, r.y),
        Arrange::Top => (r.x, y0),
        Arrange::Middle => (r.x, (y0 + y1 - r.h) * 0.5),
        Arrange::Bottom => (r.x, y1 - r.h),
        _ => (r.x, r.y),
    };
    match how {
        Arrange::SpreadX | Arrange::SpreadY => spread(all, how == Arrange::SpreadX),
        _ => all.iter().map(|(id, r)| (*id, to(r))).collect(),
    }
}

/// Where a box starts and how long it is, across (`x`) or down.
fn span(r: &Rect, x: bool) -> (f32, f32) {
    if x { (r.x, r.w) } else { (r.y, r.h) }
}

/// The same gap between one and the next, the first and the last where they are. What lines up already is one lane and stays so.
fn spread(all: &[(u64, Rect)], x: bool) -> Vec<(u64, (f32, f32))> {
    let still = || all.iter().map(|(id, r)| (*id, (r.x, r.y))).collect();
    let same = |a: &Rect, b: &Rect| {
        let ((p0, pl), (q0, ql)) = (span(a, x), span(b, x));
        let (p1, q1) = (p0 + pl, q0 + ql);
        let near = |a: f32, b: f32| (a - b).abs() <= LANE;
        near(p0, q0) || near(p1, q1) || near((p0 + p1) * 0.5, (q0 + q1) * 0.5) || (p0 >= q0 && p1 <= q1) || (q0 >= p0 && q1 <= p1)
    };
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by(|a, b| span(&all[*a].1, x).0.total_cmp(&span(&all[*b].1, x).0));
    let mut lanes: Vec<Vec<usize>> = Vec::new();
    for i in order {
        let (joined, rest): (Vec<Vec<usize>>, Vec<Vec<usize>>) = lanes.into_iter().partition(|l| l.iter().any(|k| same(&all[i].1, &all[*k].1)));
        lanes = rest;
        lanes.push(joined.into_iter().flatten().chain([i]).collect());
    }
    // (each lane from its first start to its last end)
    let mut lanes: Vec<(Vec<usize>, f32, f32)> = lanes
        .into_iter()
        .map(|l| {
            let ends = l.iter().map(|k| span(&all[*k].1, x)).fold((f32::MAX, f32::MIN), |m, (s, len)| (m.0.min(s), m.1.max(s + len)));
            (l, ends.0, ends.1)
        })
        .collect();
    lanes.sort_by(|a, b| a.1.total_cmp(&b.1));
    if lanes.len() < 3 {
        return still();
    }
    let room = lanes[lanes.len() - 1].2 - lanes[0].1 - lanes.iter().map(|l| l.2 - l.1).sum::<f32>();
    let gap = room / (lanes.len() - 1) as f32;
    if gap < 0.0 {
        return still();
    }
    let mut at = lanes[0].1;
    let mut out = Vec::new();
    for (l, start, end) in &lanes {
        for k in l {
            let (id, r) = &all[*k];
            let by = at - start;
            out.push((*id, if x { (r.x + by, r.y) } else { (r.x, r.y + by) }));
        }
        at += end - start + gap;
    }
    out
}

// ---------------------------------------------------------------- tidied

/// What is selected as rows and columns: each box with its row and its column.
struct Cells {
    cells: Vec<(u64, Rect, usize, usize)>,
    rows: usize,
    columns: usize,
}

fn overlap(a: (f32, f32), b: (f32, f32)) -> bool {
    a.0 < b.0 + b.1 - 0.5 && b.0 < a.0 + a.1 - 0.5
}

/// Whether a box goes with those of a band (a row, or with `x` a column): it overlaps the ones it is stacked with, and its middle is in
/// the longest of them or it starts near it.
fn joins(band: &[usize], i: usize, all: &[(u64, Rect)], x: bool) -> bool {
    let of = |k: usize| span(&all[k].1, x);
    let across = |k: usize| span(&all[k].1, !x);
    let stacked: Vec<usize> = band
        .iter()
        .copied()
        .filter(|k| {
            let (a, b) = (across(*k), across(i));
            (a.0 + a.1).min(b.0 + b.1) - a.0.max(b.0) >= a.1.min(b.1) * 0.5
        })
        .collect();
    let (start, size) = of(i);
    let by = if stacked.is_empty() { band } else { &stacked };
    let long = by.iter().map(|k| of(*k)).fold((0.0, f32::MIN), |m, s| if s.1 > m.1 { s } else { m });
    let middle = start + size * 0.5;
    stacked.iter().all(|k| overlap(of(i), of(*k))) && ((middle >= long.0 && middle <= long.0 + long.1) || (start - long.0).abs() <= long.1.min(size) * 0.5)
}

fn bands(all: &[(u64, Rect)], x: bool) -> Vec<Vec<usize>> {
    let start = |k: usize| span(&all[k].1, x).0;
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by(|a, b| start(*a).total_cmp(&start(*b)).then(span(&all[*a].1, !x).0.total_cmp(&span(&all[*b].1, !x).0)));
    let mut bands: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match bands.last_mut() {
            Some(b) if joins(b, i, all, x) => b.push(i),
            _ => bands.push(vec![i]),
        }
    }
    // (one nearer to a later band goes there)
    for at in 0..bands.len() {
        for i in bands[at].clone() {
            if bands[at].len() < 2 {
                break;
            }
            let far = |b: &[usize]| b.iter().filter(|k| **k != i).map(|k| (start(*k) - start(i)).abs()).fold(f32::MAX, f32::min);
            let mut best = at;
            for k in at + 1..bands.len() {
                if joins(&bands[k], i, all, x) && far(&bands[k]) < far(&bands[best]) {
                    best = k;
                }
            }
            if best != at {
                bands[at].retain(|k| *k != i);
                bands[best].push(i);
            }
        }
    }
    bands
}

fn cells(all: &[(u64, Rect)]) -> Cells {
    let (rows, cols) = (bands(all, false), bands(all, true));
    let mut column = vec![0; all.len()];
    for (c, band) in cols.iter().enumerate() {
        band.iter().for_each(|k| column[*k] = c);
    }
    let mut columns = cols.len();
    let mut out = Vec::new();
    for (row, band) in rows.iter().enumerate() {
        let mut band = band.clone();
        band.sort_by(|a, b| column[*a].cmp(&column[*b]).then(all[*a].1.x.total_cmp(&all[*b].1.x)));
        let mut next = 0;
        for k in band {
            let c = column[k].max(next);
            next = c + 1;
            columns = columns.max(next);
            out.push((all[k].0, all[k].1, row, c));
        }
    }
    Cells { cells: out, rows: rows.len(), columns }
}

impl Cells {
    /// How long each column (`x`) or row is: as its longest box.
    fn sizes(&self, x: bool) -> Vec<f32> {
        let mut v = vec![0.0f32; if x { self.columns } else { self.rows }];
        for (_, r, row, col) in &self.cells {
            let k = if x { *col } else { *row };
            v[k] = v[k].max(span(r, x).1);
        }
        v
    }

    /// The gaps there are between one column (row) and the next, as each starts at its first box.
    fn gaps(&self, x: bool) -> Vec<f32> {
        let sizes = self.sizes(x);
        let mut starts = vec![f32::MAX; sizes.len()];
        for (_, r, row, col) in &self.cells {
            let k = if x { *col } else { *row };
            starts[k] = starts[k].min(span(r, x).0);
        }
        (1..sizes.len()).filter(|k| starts[*k] < f32::MAX && starts[k - 1] < f32::MAX).map(|k| starts[k] - starts[k - 1] - sizes[k - 1]).collect()
    }

    /// Every box at the start of its row and its column, `gap` between them, the first where it is.
    fn placed(&self, gap: f32) -> Vec<(u64, (f32, f32))> {
        let along = |x: bool| {
            let mut at = 0.0;
            self.sizes(x).into_iter().map(|s| {
                let start = at;
                at += s + gap;
                start
            }).collect::<Vec<f32>>()
        };
        let (xs, ys) = (along(true), along(false));
        let Some((_, r, row, col)) = self.cells.iter().min_by_key(|c| (c.2, c.3)) else { return Vec::new() };
        let (dx, dy) = (r.x - xs[*col], r.y - ys[*row]);
        self.cells.iter().map(|(id, _, row, col)| (*id, ((xs[*col] + dx).round(), (ys[*row] + dy).round()))).collect()
    }
}

/// The gap tidying starts at: the middle one of those there are, one of its own where they lie over each other. (`None`: less than two
/// are selected.)
pub fn tidy_gap(g: &Graph) -> Option<f32> {
    let all = boxes(g);
    if all.len() < 2 {
        return None;
    }
    let c = cells(&all);
    let mut gaps: Vec<f32> = [true, false].into_iter().flat_map(|x| c.gaps(x)).collect();
    gaps.sort_by(f32::total_cmp);
    let middle = gaps.get(gaps.len() / 2).copied().unwrap_or(TIDY_GAP).round();
    Some(if middle < 0.0 { TIDY_GAP } else { middle.min(TIDY_MOST) })
}

/// Puts what is selected into rows and columns, `gap` apart.
pub fn tidy(app: &mut App, gap: f32) {
    let g = &mut app.graph;
    let all = boxes(g);
    if all.len() < 2 {
        return;
    }
    for (id, (x, y)) in cells(&all).placed(gap.clamp(0.0, TIDY_MOST)) {
        g.set_item_pos(id, x, y);
    }
    save(app);
    repaint();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(all: &[(u64, (f32, f32))], id: u64) -> (f32, f32) {
        all.iter().find(|x| x.0 == id).unwrap().1
    }

    #[test]
    fn boxes_line_up_and_spread_evenly() {
        let all = [(1, rect(0.0, 10.0, 100.0, 50.0)), (2, rect(150.0, 0.0, 60.0, 80.0)), (3, rect(400.0, 30.0, 100.0, 40.0))];
        let left = aligned(&all, Arrange::Left);
        assert_eq!((at(&left, 1), at(&left, 2), at(&left, 3)), ((0.0, 10.0), (0.0, 0.0), (0.0, 30.0)));
        assert_eq!(at(&aligned(&all, Arrange::Right), 2), (440.0, 0.0));
        assert_eq!(at(&aligned(&all, Arrange::Bottom), 1), (0.0, 30.0));
        assert_eq!(at(&aligned(&all, Arrange::Middle), 3), (400.0, 20.0));
        // (500 across less 260 of boxes: 120 between)
        let even = aligned(&all, Arrange::SpreadX);
        assert_eq!((at(&even, 1), at(&even, 2), at(&even, 3)), ((0.0, 10.0), (220.0, 0.0), (400.0, 30.0)));
        // (down they all share a lane: nothing to spread)
        assert_eq!(at(&aligned(&all, Arrange::SpreadY), 2), (150.0, 0.0));
    }

    #[test]
    fn a_rough_grid_is_tidied_and_stays_when_tidied_again() {
        let all = [(1, rect(3.0, 5.0, 200.0, 100.0)), (2, rect(260.0, 0.0, 180.0, 140.0)), (3, rect(-6.0, 190.0, 200.0, 80.0)), (4, rect(255.0, 204.0, 220.0, 60.0))];
        let c = cells(&all);
        assert_eq!((c.rows, c.columns), (2, 2));
        let to = c.placed(40.0);
        assert_eq!((at(&to, 1), at(&to, 2)), ((3.0, 5.0), (243.0, 5.0)));
        assert_eq!((at(&to, 3), at(&to, 4)), ((3.0, 185.0), (243.0, 185.0)));
        let again: Vec<(u64, Rect)> = all.iter().map(|(id, r)| (*id, rect(at(&to, *id).0, at(&to, *id).1, r.w, r.h))).collect();
        let c = cells(&again);
        assert_eq!((c.placed(40.0).len(), at(&c.placed(40.0), 4)), (4, (243.0, 185.0)));
        assert_eq!((c.gaps(true), c.gaps(false)), (vec![40.0], vec![40.0]));
        // a heap: out of each other's way
        let heap: Vec<(u64, Rect)> = (0..4).map(|k| (k, rect(k as f32 * 10.0, k as f32 * 8.0, 100.0, 60.0))).collect();
        let to = cells(&heap).placed(20.0);
        let r: Vec<Rect> = to.iter().map(|(_, (x, y))| rect(*x, *y, 100.0, 60.0)).collect();
        assert!((0..4).all(|a| (0..a).all(|b| !r[a].intersects(&r[b]))), "{r:?}");
    }
}
