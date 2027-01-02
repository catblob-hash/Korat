//! What an element says about its layout: taffy's style with what the interface never sets left out, and a grid's part, which
//! hardly any element has, behind a pointer. An element is made, filled in and compared with last frame's every frame, and
//! taffy's own style is three times as long.

use taffy::geometry::{Line, Point, Rect, Size};
use taffy::style::{
    AlignContent, AlignItems, AlignSelf, BlockContainerStyle, BlockItemStyle, BoxGenerationMode, CoreStyle, Dimension, Display, FlexDirection, FlexWrap, FlexboxContainerStyle, FlexboxItemStyle, GridPlacement, GridTemplateComponent, JustifyContent, LengthPercentage, LengthPercentageAuto, Overflow, Position, Style,
};

#[derive(Clone, Debug, PartialEq)]
pub struct LayoutStyle {
    pub inset: Rect<LengthPercentageAuto>,
    pub size: Size<Dimension>,
    pub min_size: Size<Dimension>,
    pub max_size: Size<Dimension>,
    pub margin: Rect<LengthPercentageAuto>,
    pub padding: Rect<LengthPercentage>,
    pub gap: Size<LengthPercentage>,
    pub flex_basis: Dimension,
    /// [`Self::grid`].
    pub(super) grid: Option<Box<GridStyle>>,
    pub flex_grow: f32,
    pub flex_shrink: f32,
    pub aspect_ratio: Option<f32>,
    pub scrollbar_width: f32,
    pub display: Display,
    pub position: Position,
    pub overflow: Point<Overflow>,
    pub flex_direction: FlexDirection,
    pub flex_wrap: FlexWrap,
    pub align_items: Option<AlignItems>,
    pub align_self: Option<AlignSelf>,
    pub align_content: Option<AlignContent>,
    pub justify_content: Option<JustifyContent>,
}

/// The tracks of a grid (`display: grid`), and where one of its items lies.
#[derive(Clone, Debug, PartialEq)]
pub struct GridStyle {
    pub template_columns: Vec<GridTemplateComponent<String>>,
    pub column: Line<GridPlacement>,
}

impl LayoutStyle {
    /// `display: flex; flex-direction: column`, which is what a `div` does here.
    pub(super) const COLUMN: Self = Self {
        inset: Rect::auto(),
        size: Size::auto(),
        min_size: Size::auto(),
        max_size: Size::auto(),
        margin: Rect::zero(),
        padding: Rect::zero(),
        gap: Size::zero(),
        flex_basis: Dimension::auto(),
        grid: None,
        flex_grow: 0.0,
        flex_shrink: 1.0,
        aspect_ratio: None,
        scrollbar_width: 0.0,
        display: Display::Flex,
        position: Position::Relative,
        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
        flex_direction: FlexDirection::Column,
        flex_wrap: FlexWrap::NoWrap,
        align_items: None,
        align_self: None,
        align_content: None,
        justify_content: None,
    };

    /// The grid's part, for an element that is a grid or lies in one.
    pub fn grid(&mut self) -> &mut GridStyle {
        self.grid.get_or_insert_with(|| Box::new(GridStyle { template_columns: Vec::new(), column: Line { start: GridPlacement::Auto, end: GridPlacement::Auto } }))
    }

    /// The same for taffy's grid algorithm, which reads more of it than is worth writing out here.
    pub(super) fn whole(&self) -> Style {
        let mut whole = Style {
            display: self.display,
            overflow: self.overflow,
            scrollbar_width: self.scrollbar_width,
            position: self.position,
            inset: self.inset,
            size: self.size,
            min_size: self.min_size,
            max_size: self.max_size,
            aspect_ratio: self.aspect_ratio,
            margin: self.margin,
            padding: self.padding,
            align_items: self.align_items,
            align_self: self.align_self,
            align_content: self.align_content,
            justify_content: self.justify_content,
            gap: self.gap,
            flex_direction: self.flex_direction,
            flex_wrap: self.flex_wrap,
            flex_basis: self.flex_basis,
            flex_grow: self.flex_grow,
            flex_shrink: self.flex_shrink,
            ..Style::DEFAULT
        };
        if let Some(grid) = &self.grid {
            whole.grid_template_columns = grid.template_columns.clone();
            whole.grid_column = grid.column.clone();
        }
        whole
    }
}

impl CoreStyle for LayoutStyle {
    type CustomIdent = String;

    #[inline(always)]
    fn box_generation_mode(&self) -> BoxGenerationMode {
        if self.display == Display::None { BoxGenerationMode::None } else { BoxGenerationMode::Normal }
    }
    #[inline(always)]
    fn is_block(&self) -> bool {
        self.display == Display::Block
    }
    #[inline(always)]
    fn overflow(&self) -> Point<Overflow> {
        self.overflow
    }
    #[inline(always)]
    fn scrollbar_width(&self) -> f32 {
        self.scrollbar_width
    }
    #[inline(always)]
    fn position(&self) -> Position {
        self.position
    }
    #[inline(always)]
    fn inset(&self) -> Rect<LengthPercentageAuto> {
        self.inset
    }
    #[inline(always)]
    fn size(&self) -> Size<Dimension> {
        self.size
    }
    #[inline(always)]
    fn min_size(&self) -> Size<Dimension> {
        self.min_size
    }
    #[inline(always)]
    fn max_size(&self) -> Size<Dimension> {
        self.max_size
    }
    #[inline(always)]
    fn aspect_ratio(&self) -> Option<f32> {
        self.aspect_ratio
    }
    #[inline(always)]
    fn margin(&self) -> Rect<LengthPercentageAuto> {
        self.margin
    }
    #[inline(always)]
    fn padding(&self) -> Rect<LengthPercentage> {
        self.padding
    }
}

impl FlexboxContainerStyle for LayoutStyle {
    #[inline(always)]
    fn flex_direction(&self) -> FlexDirection {
        self.flex_direction
    }
    #[inline(always)]
    fn flex_wrap(&self) -> FlexWrap {
        self.flex_wrap
    }
    #[inline(always)]
    fn gap(&self) -> Size<LengthPercentage> {
        self.gap
    }
    #[inline(always)]
    fn align_content(&self) -> Option<AlignContent> {
        self.align_content
    }
    #[inline(always)]
    fn align_items(&self) -> Option<AlignItems> {
        self.align_items
    }
    #[inline(always)]
    fn justify_content(&self) -> Option<JustifyContent> {
        self.justify_content
    }
}

impl FlexboxItemStyle for LayoutStyle {
    #[inline(always)]
    fn flex_basis(&self) -> Dimension {
        self.flex_basis
    }
    #[inline(always)]
    fn flex_grow(&self) -> f32 {
        self.flex_grow
    }
    #[inline(always)]
    fn flex_shrink(&self) -> f32 {
        self.flex_shrink
    }
    #[inline(always)]
    fn align_self(&self) -> Option<AlignSelf> {
        self.align_self
    }
}

impl BlockContainerStyle for LayoutStyle {}
impl BlockItemStyle for LayoutStyle {}
