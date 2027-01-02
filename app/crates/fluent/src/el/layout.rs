//! The tree the interface is laid out in: taffy's algorithms over a tree of our own, kept from frame to frame.
//!
//! A frame builds all of its elements again, but nearly all of them come out as they were. Each is matched with the node that stood
//! for it last frame, by its id among its parent's children, and only where something differs (a style, a leaf, a child come or
//! gone) is what was worked out for the node and everything around it forgotten. The rest is not laid out again.
//!
//! The layout comes out as one worked out from nothing would. That takes some care, because taffy lets an answer it has serve for a
//! question that is not quite the same (a known width that is the width it came out at), so which answers it has decides what comes
//! out. An answer from an earlier frame therefore serves only for the very same question, and from then on counts as given in this
//! frame, in the place it would have had.
//!
//! Within a frame there is one more difference from taffy's own tree, which keeps one answer for each kind of size question. A flex row asks
//! its children two of the same kind: how big they are with room to spare, then how big at the row's own height. Each answer pushes the
//! other out, so the next time the row is asked about, everything under it is worked out again, and so on for every row above it. A tool
//! row's icon sixteen levels down was measured 29 times a frame for 9 different questions. So an answer pushed out is kept, and given
//! again for the very same question.
//!
//! A node's final layout keeps one answer, as taffy's does: laying a node out places its children as a side effect, so an older one
//! would leave them where a later one put them.

use taffy::prelude::{auto, length, AvailableSpace, Display, Layout, NodeId, Size, Style};
use taffy::style::CompactLength;
use taffy::tree::{LayoutInput, LayoutOutput, RunMode, SizingMode};
use taffy::{compute_block_layout, compute_flexbox_layout, compute_grid_layout, compute_hidden_layout, compute_leaf_layout, compute_root_layout};
use taffy::{CacheTree, LayoutBlockContainer, LayoutFlexboxContainer, LayoutGridContainer, LayoutPartialTree, TraversePartialTree, TraverseTree};

use super::style::LayoutStyle;

/// How many answers a node keeps. A node deep in rows of rows is asked a dozen questions a frame.
const ANSWERS: usize = 25;

/// What a node was asked. Sizes are bits, so that telling two questions apart is a few integer comparisons: no size and the two
/// kinds of room that are not lengths are numbers no length is.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Question {
    known: [u32; 2],
    room: [u32; 2],
    /// The size percentages are of, where the node has any, and whether the node's own size counts. Taffy's tree does not look at these,
    /// and within a frame neither does this one.
    parent: [u32; 2],
    content: bool,
}

const NO_SIZE: u32 = 0x7FC0_0001;
const MIN_CONTENT: u32 = 0x7FC0_0002;
const MAX_CONTENT: u32 = 0x7FC0_0003;

impl Question {
    #[inline]
    fn of(inputs: &LayoutInput, minds: Minds) -> Self {
        let size = |v: Option<f32>| v.map_or(NO_SIZE, f32::to_bits);
        // Where the size is known, how much room there is says nothing.
        let room = |known: Option<f32>, v: AvailableSpace| match v {
            _ if known.is_some() && !minds.room => NO_SIZE,
            AvailableSpace::Definite(v) => v.to_bits(),
            AvailableSpace::MinContent => MIN_CONTENT,
            AvailableSpace::MaxContent => MAX_CONTENT,
        };
        let (known, offered, parent) = (inputs.known_dimensions, inputs.available_space, inputs.parent_size);
        Self {
            known: [size(known.width), size(known.height)],
            room: [room(known.width, offered.width), room(known.height, offered.height)],
            parent: [size(parent.width.filter(|_| minds.parent[0])), size(parent.height.filter(|_| minds.parent[1]))],
            content: inputs.sizing_mode == SizingMode::ContentSize,
        }
    }

    /// The same question as far as taffy's own tree looks.
    #[inline]
    fn asks(&self, other: &Self) -> bool {
        self.known == other.known && self.room == other.room
    }

    /// Taffy's test for whether the answer to `other`, which was `size`, holds for this too: the same known sizes, or ones the
    /// answer came out at, and room that is the same where no size is known.
    #[inline]
    fn answered_by(&self, other: &Self, size: Size<f32>) -> bool {
        let known = |at: usize, came_out: f32| self.known[at] == other.known[at] || (self.known[at] != NO_SIZE && f32::from_bits(self.known[at]) == came_out);
        let roomy = |at: usize| self.known[at] != NO_SIZE || self.room[at] == other.room[at] || (f32::from_bits(self.room[at]) - f32::from_bits(other.room[at])).abs() < f32::EPSILON;
        known(0, size.width) && known(1, size.height) && roomy(0) && roomy(1)
    }

    /// Taffy's `Cache::compute_cache_slot`: which of the nine kinds of question this is.
    #[inline]
    fn slot(&self) -> u8 {
        let min = |at: usize| (self.room[at] == MIN_CONTENT) as u8;
        match (self.known[0] != NO_SIZE, self.known[1] != NO_SIZE) {
            (true, true) => 0,
            (true, false) => 1 + min(1),
            (false, true) => 3 + min(0),
            (false, false) => 5 + 2 * min(0) + min(1),
        }
    }
}

/// What of a question a node's answer depends on besides the sizes that are known, and the room where none is. Mostly nothing, and then a
/// column that grows by a line leaves the others in it as they are.
#[derive(Clone, Copy)]
struct Minds {
    /// It has something in percent of its parent's width, or of its height. (What a parent resolves for its children, `inset` and
    /// `flex_basis`, is not asked of them.)
    parent: [bool; 2],
    /// A grid looks at the room even where the size is known.
    room: bool,
}

impl Minds {
    fn of(style: &LayoutStyle) -> Self {
        if matches!(style.display, Display::Grid | Display::Block) {
            return Self { parent: [true; 2], room: true };
        }
        let percent = |tag: usize| tag != CompactLength::LENGTH_TAG && tag != CompactLength::AUTO_TAG;
        let sizes = [style.size, style.min_size, style.max_size];
        let (margin, padding) = (&style.margin, &style.padding);
        let around = [margin.left, margin.right, margin.top, margin.bottom].iter().any(|v| percent(v.into_raw().tag())) || [padding.left, padding.right, padding.top, padding.bottom].iter().any(|v| percent(v.into_raw().tag()));
        let width = around || sizes.iter().any(|size| percent(size.width.into_raw().tag()));
        let height = sizes.iter().any(|size| percent(size.height.into_raw().tag()));
        // One side may come from the other.
        let parent = if style.aspect_ratio.is_some() { [width || height; 2] } else { [width, height] };
        Self { parent, room: false }
    }
}

/// How big a node said it was.
#[derive(Clone, Copy)]
struct Answer {
    question: Question,
    size: Size<f32>,
    /// The frame that last asked.
    asked: u32,
    /// The kind of question, and whether this is what taffy would have in the place for that kind: it serves for near questions as
    /// well, where one pushed out of it only serves for the very same.
    slot: u8,
    current: bool,
    /// Worked out while a width limit held under the node ([`LayoutTree::lay_out`]).
    limited: bool,
}

/// How a node was last laid out: its children are where this put them.
#[derive(Clone, Copy)]
struct Placement {
    question: Question,
    output: LayoutOutput,
    asked: u32,
    limited: bool,
}

/// A node's rectangle in its parent, and the size of what is in it, in whole pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Placed {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub content_w: f32,
    pub content_h: f32,
}

struct Node {
    /// The element's.
    id: u64,
    style: LayoutStyle,
    /// The style as taffy has it, for a grid and what lies in one.
    whole: Option<Box<Style>>,
    children: Vec<NodeId>,
    parent: Option<NodeId>,
    /// What the measure function is handed for a leaf: this frame's.
    context: Option<usize>,
    /// Everything the measure function's answers depend on besides the question, or `None` when nobody can say.
    leaf_key: Option<u64>,
    minds: Minds,
    /// The frame it was last built in.
    built: u32,
    /// The run of the layout with limits it was last part of, holding one or being around one.
    around_limit: u32,
    /// It hit its limit when it was last laid out.
    limited: bool,
    /// It was worked out, or something in it, since its children were last set to whole pixels.
    touched: bool,
    answers: Vec<Answer>,
    placement: Option<Placement>,
    unrounded: Layout,
    /// Where it was in the root when its children were last set to whole pixels.
    rounded_at: (f32, f32),
    placed: Placed,
}

/// What is laid out on its own: the window's tree, and everything lifted out of it.
struct Root {
    id: u64,
    node: NodeId,
    /// Nodes whose width only `max_w` limits.
    capped: Vec<NodeId>,
    available: Option<Size<AvailableSpace>>,
    built: u32,
    changed: bool,
}

#[derive(Default)]
pub(super) struct LayoutTree {
    nodes: Vec<Node>,
    free: Vec<NodeId>,
    roots: Vec<Root>,
    frame: u32,
    /// Counts the runs of the layout, for `around_limit`.
    run: u32,
    /// How many nodes this frame worked out something for.
    pub worked_out: u32,
}

impl LayoutTree {
    fn node(&self, id: NodeId) -> &Node {
        &self.nodes[usize::from(id)]
    }

    fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[usize::from(id)]
    }

    // ------------------------------------------------------------ building

    /// A new frame: every node built from here on is told from those only the last frame had. Roots the last one did without go.
    pub fn begin(&mut self) {
        let last = self.frame;
        let gone: Vec<NodeId> = self.roots.iter().filter(|root| root.built != last).map(|root| root.node).collect();
        if !gone.is_empty() {
            self.roots.retain(|root| root.built == last);
            for node in gone {
                self.release(node);
            }
        }
        self.frame += 1;
        self.worked_out = 0;
    }

    /// The root for the element `id`, and the node that stood for it last frame.
    pub fn enter_root(&mut self, id: u64) -> (usize, Option<NodeId>) {
        let frame = self.frame;
        if let Some(at) = self.roots.iter().position(|root| root.id == id && root.built != frame) {
            let root = &mut self.roots[at];
            root.built = frame;
            root.capped.clear();
            return (at, Some(root.node));
        }
        self.roots.push(Root { id, node: NodeId::from(usize::MAX), capped: Vec::new(), available: None, built: frame, changed: true });
        (self.roots.len() - 1, None)
    }

    pub fn leave_root(&mut self, root: usize, node: NodeId, changed: bool) {
        let root = &mut self.roots[root];
        root.node = node;
        root.changed |= changed;
    }

    /// The node that stood last frame for the child `id` of what `parent` stands for. Children mostly come in the order they had, so the
    /// search starts at `hint`, after the one found before.
    pub fn child_was(&self, parent: NodeId, hint: &mut usize, id: u64) -> Option<NodeId> {
        let children = &self.node(parent).children;
        let count = children.len();
        for step in 0..count {
            let at = if *hint + step < count { *hint + step } else { *hint + step - count };
            let node = self.node(children[at]);
            if node.id == id && node.built != self.frame {
                *hint = at + 1;
                return Some(children[at]);
            }
        }
        None
    }

    /// The node for an element, which is `was` where there was one, and whether it differs from that. `leaf_key` says what the measure function's
    /// answers for it depend on besides the question; with none, it counts as different every frame. `context` is what that function gets, and
    /// without one it is not asked.
    pub fn enter(&mut self, root: usize, was: Option<NodeId>, id: u64, style: &LayoutStyle, context: Option<usize>, leaf_key: Option<u64>) -> (NodeId, bool) {
        let frame = self.frame;
        let (at, changed) = match was {
            Some(at) => {
                let node = self.node_mut(at);
                node.built = frame;
                node.context = context;
                let same_style = node.style == *style;
                let changed = !same_style || leaf_key.is_none() || node.leaf_key != leaf_key;
                node.leaf_key = leaf_key;
                if !same_style {
                    node.style.clone_from(style);
                    node.minds = Minds::of(style);
                    node.whole = None;
                    node.limited = false;
                }
                (at, changed)
            }
            None => {
                let node = Node {
                    id,
                    style: style.clone(),
                    whole: None,
                    children: Vec::new(),
                    parent: None,
                    context,
                    leaf_key,
                    minds: Minds::of(style),
                    built: frame,
                    around_limit: 0,
                    limited: false,
                    touched: false,
                    answers: Vec::new(),
                    placement: None,
                    unrounded: Layout::new(),
                    rounded_at: (f32::NAN, f32::NAN),
                    placed: Placed::default(),
                };
                let at = match self.free.pop() {
                    Some(at) => {
                        *self.node_mut(at) = node;
                        at
                    }
                    None => {
                        self.nodes.push(node);
                        NodeId::from(self.nodes.len() - 1)
                    }
                };
                (at, true)
            }
        };
        if style.size.width == auto() && style.max_size.width.into_raw().tag() == CompactLength::LENGTH_TAG {
            self.roots[root].capped.push(at);
        }
        (at, changed)
    }

    /// Once everything in it is built: its children, and whether it or one of them differs from last frame, in which case what was
    /// worked out for it is forgotten. Answers whether it does.
    pub fn leave(&mut self, id: NodeId, children: &[NodeId], mut changed: bool) -> bool {
        if self.node(id).children != children {
            changed = true;
            let before = std::mem::replace(&mut self.node_mut(id).children, children.to_vec());
            for &child in children {
                self.node_mut(child).parent = Some(id);
            }
            for child in before {
                if self.node(child).built != self.frame {
                    self.release(child);
                }
            }
        }
        if changed {
            if self.node(id).style.display == Display::Grid {
                self.write_whole(id);
                for &child in children {
                    self.write_whole(child);
                }
            }
            self.node_mut(id).forget();
        }
        changed
    }

    fn write_whole(&mut self, id: NodeId) {
        let node = self.node_mut(id);
        if node.whole.is_none() {
            node.whole = Some(Box::new(node.style.whole()));
        }
    }

    fn release(&mut self, id: NodeId) {
        for child in std::mem::take(&mut self.node_mut(id).children) {
            self.release(child);
        }
        let node = self.node_mut(id);
        node.answers = Vec::new();
        node.whole = None;
        self.free.push(id);
    }

    // ------------------------------------------------------------ reading

    pub fn placed(&self, id: NodeId) -> &Placed {
        &self.node(id).placed
    }

    /// The node's width before it was set to whole pixels: what its leaf was measured at.
    pub fn unrounded_width(&self, id: NodeId) -> f32 {
        self.node(id).unrounded.size.width
    }

    // ------------------------------------------------------------ laying out

    /// Lays out what is under a root in `available`, asking `measure` the size of each leaf that has a context. Where nothing differs
    /// from last frame, everything stays where it is.
    ///
    /// Taffy takes a column's height from its children before `max_w` limits its width, so text that wraps at the limit is measured as one
    /// line and the column comes out too short. A node that hit its limit is laid out again at that width. What is around such nodes comes
    /// out twice a frame, once without the limits and once with them, and keeps its answers for each apart.
    pub fn lay_out<M>(&mut self, root: usize, available: Size<AvailableSpace>, mut measure: M)
    where
        M: FnMut(Size<Option<f32>>, Size<AvailableSpace>, usize) -> Size<f32>,
    {
        if !self.roots[root].changed && self.roots[root].available == Some(available) {
            return;
        }
        let node = self.roots[root].node;
        let capped = std::mem::take(&mut self.roots[root].capped);
        self.run += 1;
        compute_root_layout(&mut View { tree: self, measure: &mut measure, with_limits: false }, node, available);
        let mut any = false;
        for &at in &capped {
            let hit = self.rounded_width(at) >= limit(&self.node(at).style) - 0.5;
            any |= hit;
            if self.node(at).limited != hit {
                self.node_mut(at).limited = hit;
                self.forget_limited(at);
            }
        }
        if any {
            self.run += 1;
            for &at in &capped {
                if self.node(at).limited {
                    let cap = limit(&self.node(at).style);
                    self.set_width(at, length(cap));
                    self.mark_around(at);
                }
            }
            compute_root_layout(&mut View { tree: self, measure: &mut measure, with_limits: true }, node, available);
            for &at in &capped {
                if self.node(at).limited {
                    self.set_width(at, auto());
                }
            }
        }
        self.round(node, 0.0, 0.0);
        let root = &mut self.roots[root];
        root.capped = capped;
        root.available = Some(available);
        root.changed = false;
    }

    /// Lays out what is under a root once more, with `id` as high as this instead of as high as it is by its style. The next frame starts
    /// from its style again.
    pub fn lay_out_at_height<M>(&mut self, root: usize, id: NodeId, height: f32, available: Size<AvailableSpace>, measure: M)
    where
        M: FnMut(Size<Option<f32>>, Size<AvailableSpace>, usize) -> Size<f32>,
    {
        let own = self.node(id).style.size.height;
        self.set_height(root, id, length(height));
        self.lay_out(root, available, measure);
        self.set_height(root, id, own);
    }

    fn set_height(&mut self, root: usize, id: NodeId, height: taffy::style::Dimension) {
        let node = self.node_mut(id);
        node.style.size.height = height;
        if let Some(whole) = &mut node.whole {
            whole.size.height = height;
        }
        let mut at = Some(id);
        while let Some(id) = at {
            let node = self.node_mut(id);
            node.forget();
            at = node.parent;
        }
        self.roots[root].changed = true;
    }

    fn set_width(&mut self, id: NodeId, width: taffy::style::Dimension) {
        let node = self.node_mut(id);
        node.style.size.width = width;
        if let Some(whole) = &mut node.whole {
            whole.size.width = width;
        }
    }

    fn mark_around(&mut self, id: NodeId) {
        let run = self.run;
        let mut at = Some(id);
        while let Some(id) = at {
            let node = self.node_mut(id);
            if node.around_limit == run {
                break;
            }
            node.around_limit = run;
            at = node.parent;
        }
    }

    /// What was worked out around a node while other limits held than now do.
    fn forget_limited(&mut self, id: NodeId) {
        let mut at = Some(id);
        while let Some(id) = at {
            let node = self.node_mut(id);
            node.answers.retain(|answer| !answer.limited);
            node.placement = node.placement.filter(|placement| !placement.limited);
            at = node.parent;
        }
    }

    /// The width a node would be given in whole pixels, as [`Self::round`] would have it.
    fn rounded_width(&self, id: NodeId) -> f32 {
        fn left(tree: &LayoutTree, id: NodeId) -> f32 {
            let node = tree.node(id);
            node.parent.map_or(0.0, |parent| left(tree, parent)) + node.unrounded.location.x
        }
        let left = left(self, id);
        (left + self.node(id).unrounded.size.width).round() - left.round()
    }

    /// Taffy's `round_layout`: whole pixels, by where a node's edges are in the root so that neighbours meet. What stayed as it was and
    /// where it was keeps its own.
    fn round(&mut self, id: NodeId, x: f32, y: f32) {
        let node = self.node_mut(id);
        let layout = &node.unrounded;
        let (x, y) = (x + layout.location.x, y + layout.location.y);
        let (left, top) = (x.round(), y.round());
        node.placed = Placed {
            x: layout.location.x.round(),
            y: layout.location.y.round(),
            w: (x + layout.size.width).round() - left,
            h: (y + layout.size.height).round() - top,
            content_w: (x + layout.content_size.width).round() - left,
            content_h: (y + layout.content_size.height).round() - top,
        };
        if !node.touched && node.rounded_at == (x, y) {
            return;
        }
        node.touched = false;
        node.rounded_at = (x, y);
        for at in 0..node.children.len() {
            let child = self.node(id).children[at];
            self.round(child, x, y);
        }
    }
}

/// The width a node's `max_w` holds it to.
fn limit(style: &LayoutStyle) -> f32 {
    style.max_size.width.into_raw().value()
}

impl Node {
    fn forget(&mut self) {
        self.answers.clear();
        self.placement = None;
    }

    fn answer(&mut self, question: &Question, frame: u32, limited: bool) -> Option<Size<f32>> {
        let (mut near, mut same, mut earlier) = (None::<usize>, None, None);
        for (at, answer) in self.answers.iter().enumerate() {
            if answer.limited != limited {
                continue;
            }
            if answer.asked != frame {
                if answer.question == *question {
                    earlier = Some(at);
                }
            } else if answer.current {
                if question.answered_by(&answer.question, answer.size) && near.is_none_or(|best| self.answers[best].slot > answer.slot) {
                    near = Some(at);
                }
            } else if question.asks(&answer.question) {
                same = Some(at);
            }
        }
        if let Some(at) = near.or(same) {
            return Some(self.answers[at].size);
        }
        // Given in this frame from here on, as if it had been worked out now.
        let at = earlier?;
        self.push_out(self.answers[at].slot, frame, limited);
        let answer = &mut self.answers[at];
        answer.asked = frame;
        answer.current = true;
        Some(answer.size)
    }

    fn push_out(&mut self, slot: u8, frame: u32, limited: bool) {
        for answer in &mut self.answers {
            if answer.asked == frame && answer.current && answer.slot == slot && answer.limited == limited {
                answer.current = false;
            }
        }
    }

    fn keep_answer(&mut self, question: Question, size: Size<f32>, frame: u32, limited: bool) {
        let slot = question.slot();
        self.push_out(slot, frame, limited);
        let answer = Answer { question, size, asked: frame, slot, current: true, limited };
        if let Some(same) = self.answers.iter_mut().find(|held| held.limited == limited && held.question.asks(&question)) {
            *same = answer;
        } else if self.answers.len() < ANSWERS {
            self.answers.push(answer);
        } else {
            // The one asked for longest ago, of those that are not in their place.
            let at = (0..ANSWERS).min_by_key(|&at| (self.answers[at].asked, self.answers[at].current)).expect("not empty");
            self.answers.remove(at);
            self.answers.push(answer);
        }
    }

    fn answer_layout(&mut self, question: &Question, frame: u32, limited: bool) -> Option<LayoutOutput> {
        let held = self.placement.as_mut()?;
        let holds = held.limited == limited && if held.asked == frame { question.answered_by(&held.question, held.output.size) } else { held.question == *question };
        if !holds {
            return None;
        }
        held.asked = frame;
        Some(held.output)
    }
}

/// The tree with the measure function the algorithms reach leaves through.
struct View<'t, M> {
    tree: &'t mut LayoutTree,
    measure: M,
    with_limits: bool,
}

impl<M> TraversePartialTree for View<'_, M> {
    type ChildIter<'a>
        = std::iter::Copied<std::slice::Iter<'a, NodeId>>
    where
        Self: 'a;

    fn child_ids(&self, parent: NodeId) -> Self::ChildIter<'_> {
        self.tree.node(parent).children.iter().copied()
    }

    fn child_count(&self, parent: NodeId) -> usize {
        self.tree.node(parent).children.len()
    }

    fn get_child_id(&self, parent: NodeId, index: usize) -> NodeId {
        self.tree.node(parent).children[index]
    }
}

impl<M> TraverseTree for View<'_, M> {}

impl<M> LayoutPartialTree for View<'_, M>
where
    M: FnMut(Size<Option<f32>>, Size<AvailableSpace>, usize) -> Size<f32>,
{
    type CoreContainerStyle<'a>
        = &'a LayoutStyle
    where
        Self: 'a;

    type CustomIdent = String;

    fn get_core_container_style(&self, id: NodeId) -> Self::CoreContainerStyle<'_> {
        &self.tree.node(id).style
    }

    fn set_unrounded_layout(&mut self, id: NodeId, layout: &Layout) {
        self.tree.node_mut(id).unrounded = *layout;
    }

    /// As taffy's own tree has it: what the node's display asks for, unless there is an answer already.
    fn compute_child_layout(&mut self, id: NodeId, inputs: LayoutInput) -> LayoutOutput {
        let (frame, run) = (self.tree.frame, self.tree.run);
        let node = self.tree.node_mut(id);
        // Under something with `display: none`, whatever this one's own display.
        if inputs.run_mode == RunMode::PerformHiddenLayout {
            node.touched = true;
            return compute_hidden_layout(self, id);
        }
        let question = Question::of(&inputs, node.minds);
        let limited = self.with_limits && node.around_limit == run;
        let sizing = inputs.run_mode == RunMode::ComputeSize;
        let held = if sizing { node.answer(&question, frame, limited).map(LayoutOutput::from_outer_size) } else { node.answer_layout(&question, frame, limited) };
        if let Some(output) = held {
            return output;
        }
        node.touched = true;
        // Working out a size may lay children out on the way (for a baseline), so where an earlier frame put them no longer stands.
        if node.placement.is_some_and(|placement| placement.asked != frame) {
            node.placement = None;
        }
        let (display, leaf) = (node.style.display, node.children.is_empty());
        self.tree.worked_out += 1;
        let output = match (display, leaf) {
            (Display::None, _) => compute_hidden_layout(self, id),
            (Display::Block, false) => compute_block_layout(self, id, inputs),
            (Display::Flex, false) => compute_flexbox_layout(self, id, inputs),
            (Display::Grid, false) => compute_grid_layout(self, id, inputs),
            (_, true) => {
                let View { tree, measure, .. } = self;
                let node = &tree.nodes[usize::from(id)];
                compute_leaf_layout(inputs, &node.style, |_, _| 0.0, |known, available| node.context.map_or(Size::ZERO, |context| measure(known, available, context)))
            }
        };
        let node = self.tree.node_mut(id);
        if sizing {
            node.keep_answer(question, output.size, frame, limited);
        } else {
            node.placement = Some(Placement { question, output, asked: frame, limited });
        }
        output
    }
}

/// Only for `compute_hidden_layout`: answers are kept in [`LayoutPartialTree::compute_child_layout`], which sees all of a question.
impl<M> CacheTree for View<'_, M> {
    fn cache_get(&self, _: NodeId, _: Size<Option<f32>>, _: Size<AvailableSpace>, _: RunMode) -> Option<LayoutOutput> {
        None
    }

    fn cache_store(&mut self, _: NodeId, _: Size<Option<f32>>, _: Size<AvailableSpace>, _: RunMode, _: LayoutOutput) {}

    fn cache_clear(&mut self, id: NodeId) {
        self.tree.node_mut(id).forget();
    }
}

impl<M> LayoutFlexboxContainer for View<'_, M>
where
    M: FnMut(Size<Option<f32>>, Size<AvailableSpace>, usize) -> Size<f32>,
{
    type FlexboxContainerStyle<'a>
        = &'a LayoutStyle
    where
        Self: 'a;
    type FlexboxItemStyle<'a>
        = &'a LayoutStyle
    where
        Self: 'a;

    fn get_flexbox_container_style(&self, id: NodeId) -> Self::FlexboxContainerStyle<'_> {
        &self.tree.node(id).style
    }

    fn get_flexbox_child_style(&self, id: NodeId) -> Self::FlexboxItemStyle<'_> {
        &self.tree.node(id).style
    }
}

impl<M> LayoutGridContainer for View<'_, M>
where
    M: FnMut(Size<Option<f32>>, Size<AvailableSpace>, usize) -> Size<f32>,
{
    type GridContainerStyle<'a>
        = &'a Style
    where
        Self: 'a;
    type GridItemStyle<'a>
        = &'a Style
    where
        Self: 'a;

    fn get_grid_container_style(&self, id: NodeId) -> Self::GridContainerStyle<'_> {
        self.tree.node(id).whole.as_deref().expect("written with the children")
    }

    fn get_grid_child_style(&self, id: NodeId) -> Self::GridItemStyle<'_> {
        self.tree.node(id).whole.as_deref().expect("written with the grid's own")
    }
}

impl<M> LayoutBlockContainer for View<'_, M>
where
    M: FnMut(Size<Option<f32>>, Size<AvailableSpace>, usize) -> Size<f32>,
{
    type BlockContainerStyle<'a>
        = &'a LayoutStyle
    where
        Self: 'a;
    type BlockItemStyle<'a>
        = &'a LayoutStyle
    where
        Self: 'a;

    fn get_block_container_style(&self, id: NodeId) -> Self::BlockContainerStyle<'_> {
        &self.tree.node(id).style
    }

    fn get_block_child_style(&self, id: NodeId) -> Self::BlockItemStyle<'_> {
        &self.tree.node(id).style
    }
}

#[cfg(test)]
mod tests {
    use taffy::prelude::{percent, AlignItems, FlexDirection, JustifyContent, TaffyTree};
    use taffy::style::Dimension;

    use super::*;

    /// A few random numbers, the same every run.
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self, sides: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) % sides
        }
    }

    /// A leaf as the interface has them: a fixed icon, a line of text, or a line that gives way to an ellipsis.
    #[derive(Clone, Copy)]
    enum Leaf {
        Icon(f32),
        Line(f32),
        Ellipsis(f32),
    }

    fn leaf_size(leaf: Leaf, known: Size<Option<f32>>, available: Size<AvailableSpace>) -> Size<f32> {
        let (width, height) = match leaf {
            Leaf::Icon(side) => (side, side),
            Leaf::Line(width) => (width, 20.0),
            Leaf::Ellipsis(width) => (if available.width == AvailableSpace::MinContent { 0.0 } else { width }, 20.0),
        };
        Size { width: known.width.unwrap_or(width), height: known.height.unwrap_or(height) }
    }

    fn random_style(dice: &mut Dice, container: bool) -> LayoutStyle {
        let mut style = LayoutStyle::COLUMN;
        if container {
            style.flex_direction = if dice.roll(2) == 0 { FlexDirection::Row } else { FlexDirection::Column };
            style.align_items = Some([AlignItems::Stretch, AlignItems::Center, AlignItems::Start][dice.roll(3) as usize]);
            style.justify_content = Some([JustifyContent::Start, JustifyContent::SpaceBetween, JustifyContent::Center][dice.roll(3) as usize]);
            style.gap = Size { width: length(dice.roll(3) as f32 * 4.0), height: length(dice.roll(3) as f32 * 4.0) };
            let pad = dice.roll(3) as f32 * 3.0;
            style.padding = taffy::geometry::Rect { left: length(pad), right: length(pad), top: length(pad * 0.5), bottom: length(pad * 0.5) };
        }
        match dice.roll(5) {
            0 => style.size.width = percent(1.0f32),
            1 => style.size.width = length(40.0 + dice.roll(200) as f32),
            2 => style.flex_grow = 1.0,
            _ => {}
        }
        if dice.roll(3) == 0 {
            style.min_size.width = length(0.0f32);
        }
        if dice.roll(5) == 0 {
            style.max_size.width = length(60.0 + dice.roll(300) as f32);
        }
        if dice.roll(4) == 0 {
            style.min_size.height = length(10.0 + dice.roll(30) as f32);
        }
        if dice.roll(5) == 0 {
            style.flex_shrink = 0.0;
        }
        style
    }

    /// An element tree to lay out, as a frame builds one.
    #[derive(Clone)]
    struct Spec {
        key: u64,
        style: LayoutStyle,
        leaf: Option<Leaf>,
        children: Vec<Spec>,
    }

    fn random_leaf(dice: &mut Dice) -> Leaf {
        let width = 8.0 * (1 + dice.roll(40)) as f32;
        match dice.roll(3) {
            0 => Leaf::Icon(12.0 + dice.roll(3) as f32 * 2.0),
            1 => Leaf::Line(width),
            _ => Leaf::Ellipsis(width),
        }
    }

    fn random_spec(dice: &mut Dice, depth: usize) -> Spec {
        let container = depth < 8 && dice.roll(4) != 0;
        let style = random_style(dice, container);
        let key = dice.roll(u32::MAX as u64);
        if container {
            let children = (0..1 + dice.roll(4)).map(|_| random_spec(dice, depth + 1)).collect();
            Spec { key, style, leaf: None, children }
        } else {
            Spec { key, style, leaf: Some(random_leaf(dice)), children: Vec::new() }
        }
    }

    fn random_root(dice: &mut Dice) -> Spec {
        let mut root = random_spec(dice, 0);
        root.style.size = Size { width: length(700.0f32), height: Dimension::auto() };
        root
    }

    /// Something about the tree changes, as from one frame to the next: a leaf, a style, a child come or gone, two that trade places.
    fn change(dice: &mut Dice, spec: &mut Spec) {
        if !spec.children.is_empty() && dice.roll(4) != 0 {
            let at = dice.roll(spec.children.len() as u64) as usize;
            return change(dice, &mut spec.children[at]);
        }
        match (spec.leaf, dice.roll(4)) {
            (Some(_), 0) => spec.style = random_style(dice, false),
            (Some(_), _) => spec.leaf = Some(random_leaf(dice)),
            (None, 0) => spec.children.insert(dice.roll(spec.children.len() as u64 + 1) as usize, random_spec(dice, 6)),
            (None, 1) => drop(spec.children.pop()),
            (None, 2) => spec.children.reverse(),
            (None, _) => {
                let size = spec.style.size;
                spec.style = random_style(dice, true);
                spec.style.size = size;
            }
        }
    }

    /// A frame's tree, and what each node of it comes from, the root last.
    fn build(tree: &mut LayoutTree, spec: &Spec, leaves: &mut Vec<Leaf>) -> (usize, Vec<NodeId>) {
        fn add(tree: &mut LayoutTree, root: usize, was: Option<NodeId>, spec: &Spec, leaves: &mut Vec<Leaf>, built: &mut Vec<NodeId>) -> (NodeId, bool) {
            let (context, key) = match spec.leaf {
                Some(leaf) => {
                    leaves.push(leaf);
                    let (kind, width) = match leaf {
                        Leaf::Icon(side) => (1, side),
                        Leaf::Line(width) => (2, width),
                        Leaf::Ellipsis(width) => (3, width),
                    };
                    (Some(leaves.len() - 1), kind << 32 | width.to_bits() as u64)
                }
                None => (None, 0),
            };
            let (at, mut changed) = tree.enter(root, was, spec.key, &spec.style, context, Some(key));
            let (mut hint, mut children) = (0, Vec::new());
            for child in &spec.children {
                let was = tree.child_was(at, &mut hint, child.key);
                let (child, differs) = add(tree, root, was, child, leaves, built);
                children.push(child);
                changed |= differs;
            }
            changed = tree.leave(at, &children, changed);
            built.push(at);
            (at, changed)
        }
        tree.begin();
        let (root, was) = tree.enter_root(spec.key);
        let mut built = Vec::new();
        let (at, changed) = add(tree, root, was, spec, leaves, &mut built);
        tree.leave_root(root, at, changed);
        (root, built)
    }

    const ROOM: Size<AvailableSpace> = Size { width: AvailableSpace::Definite(700.0), height: AvailableSpace::MaxContent };

    fn frame(tree: &mut LayoutTree, spec: &Spec) -> Vec<Placed> {
        let mut leaves = Vec::new();
        let (root, built) = build(tree, spec, &mut leaves);
        tree.lay_out(root, ROOM, |known, available, at| leaf_size(leaves[at], known, available));
        built.iter().map(|&at| *tree.placed(at)).collect()
    }

    /// Where text wraps to the width it is asked about, taffy answers some questions from whatever its slots happen to hold, so its
    /// layout depends on the order the questions came in, and no other cache can promise to match it (nor does it match itself laid
    /// out with no cache at all). With leaves whose size does not follow the width offered, this tree has to match taffy's exactly.
    /// (A width limit is this tree's own business, so there is none here.)
    #[test]
    fn lays_out_as_taffys_own_tree_does() {
        fn unlimited(spec: &mut Spec) {
            spec.style.max_size.width = auto();
            spec.children.iter_mut().for_each(unlimited);
        }
        fn theirs(spec: &Spec, tree: &mut TaffyTree<Leaf>, built: &mut Vec<NodeId>) -> NodeId {
            let children: Vec<NodeId> = spec.children.iter().map(|child| theirs(child, tree, built)).collect();
            let at = match spec.leaf {
                Some(leaf) => tree.new_leaf_with_context(spec.style.whole(), leaf).unwrap(),
                None => tree.new_leaf(spec.style.whole()).unwrap(),
            };
            tree.set_children(at, &children).unwrap();
            built.push(at);
            at
        }
        for seed in 0..500u64 {
            let mut spec = random_root(&mut Dice(seed));
            unlimited(&mut spec);
            let mine = frame(&mut LayoutTree::default(), &spec);
            let (mut tree, mut built) = (TaffyTree::new(), Vec::new());
            let root = theirs(&spec, &mut tree, &mut built);
            tree.compute_layout_with_measure(root, ROOM, |known, available, _, context, _| context.map_or(Size::ZERO, |leaf| leaf_size(*leaf, known, available))).unwrap();
            for (at, (mine, theirs)) in mine.iter().zip(&built).enumerate() {
                let theirs = tree.layout(*theirs).unwrap();
                let theirs = Placed { x: theirs.location.x, y: theirs.location.y, w: theirs.size.width, h: theirs.size.height, content_w: theirs.content_size.width, content_h: theirs.content_size.height };
                assert_eq!(*mine, theirs, "seed {seed}, node {at}");
            }
        }
    }

    #[test]
    fn a_tree_kept_over_many_frames_comes_out_as_one_laid_out_from_nothing() {
        let (mut kept_work, mut fresh_work) = (0u64, 0u64);
        for seed in 0..100u64 {
            let mut dice = Dice(seed);
            let mut spec = random_root(&mut dice);
            let mut kept = LayoutTree::default();
            for step in 0..12 {
                let mut fresh = LayoutTree::default();
                let (mine, theirs) = (frame(&mut kept, &spec), frame(&mut fresh, &spec));
                assert_eq!(mine, theirs, "seed {seed}, frame {step}");
                kept_work += kept.worked_out as u64;
                fresh_work += fresh.worked_out as u64;
                for _ in 0..dice.roll(3) {
                    change(&mut dice, &mut spec);
                }
            }
        }
        assert!(kept_work * 3 < fresh_work, "{kept_work} against {fresh_work}");
    }

    #[test]
    fn a_frame_like_the_last_lays_nothing_out_and_one_changed_leaf_only_what_is_around_it() {
        let style = |direction| LayoutStyle { flex_direction: direction, ..LayoutStyle::COLUMN };
        let leaf = |key, width| Spec { key, style: LayoutStyle::COLUMN, leaf: Some(Leaf::Line(width)), children: Vec::new() };
        let row = |key: u64| Spec { key, style: style(FlexDirection::Row), leaf: None, children: (0..5).map(|at| leaf(key * 100 + at, 40.0)).collect() };
        let mut spec = Spec { key: 1, style: style(FlexDirection::Column), leaf: None, children: (10..60).map(row).collect() };
        spec.style.size.width = length(500.0f32);
        let mut tree = LayoutTree::default();
        frame(&mut tree, &spec);
        assert!(tree.worked_out > 300, "{}", tree.worked_out);
        frame(&mut tree, &spec);
        assert_eq!(tree.worked_out, 0);
        spec.children[7].children[2].leaf = Some(Leaf::Line(64.0));
        frame(&mut tree, &spec);
        assert!((1..30).contains(&tree.worked_out), "{}", tree.worked_out);
        // A row more at the top: the others are found further down.
        spec.children.insert(0, row(99));
        frame(&mut tree, &spec);
        assert!((1..60).contains(&tree.worked_out), "{}", tree.worked_out);
        assert_eq!(tree.nodes.len(), 1 + 51 * 6);
        spec.children.truncate(10);
        frame(&mut tree, &spec);
        assert_eq!(tree.nodes.len() - tree.free.len(), 1 + 10 * 6, "what went is given back");
    }

    #[test]
    fn a_leaf_nobody_can_key_is_asked_every_frame() {
        let mut tree = LayoutTree::default();
        for _ in 0..3 {
            tree.begin();
            let (root, was) = tree.enter_root(1);
            let (at, _) = tree.enter(root, was, 1, &LayoutStyle::COLUMN, None, Some(0));
            let was = tree.child_was(at, &mut 0, 2);
            let (leaf, differs) = tree.enter(root, was, 2, &LayoutStyle::COLUMN, Some(0), None);
            assert!(differs);
            tree.leave(leaf, &[], true);
            let changed = tree.leave(at, &[leaf], true);
            tree.leave_root(root, at, changed);
            let mut asked = 0;
            tree.lay_out(root, ROOM, |_, _, _| {
                asked += 1;
                Size { width: 10.0, height: 10.0 }
            });
            assert!(asked > 0);
        }
    }

    #[test]
    fn asks_a_leaf_deep_in_rows_each_question_once() {
        // Rows in columns in rows, as a tool row sits in a timeline: each level asks what is under it two questions of one kind.
        let mut spec = Spec { key: 0, style: LayoutStyle { min_size: Size { width: length(0.0f32), height: auto() }, ..LayoutStyle::COLUMN }, leaf: Some(Leaf::Line(240.0)), children: Vec::new() };
        for depth in 0..12 {
            let flex_direction = if depth % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column };
            let padding = taffy::geometry::Rect { left: length(2.0f32), right: length(2.0f32), top: length(1.0f32), bottom: length(1.0f32) };
            let style = LayoutStyle { flex_direction, min_size: Size { width: length(0.0f32), height: length(30.0f32) }, padding, ..LayoutStyle::COLUMN };
            spec = Spec { key: depth + 1, style, leaf: None, children: vec![spec] };
        }
        let (mut tree, mut leaves, mut asked) = (LayoutTree::default(), Vec::new(), Vec::new());
        let (root, _) = build(&mut tree, &spec, &mut leaves);
        tree.lay_out(root, Size { width: AvailableSpace::Definite(500.0), height: AvailableSpace::Definite(400.0) }, |known, available, at| {
            asked.push(format!("{known:?} {available:?}"));
            leaf_size(leaves[at], known, available)
        });
        let distinct: std::collections::HashSet<&String> = asked.iter().collect();
        assert_eq!(asked.len(), distinct.len(), "asked {} times for {} questions: {asked:#?}", asked.len(), distinct.len());
    }
}
