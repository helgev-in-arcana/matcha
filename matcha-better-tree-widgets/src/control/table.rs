//! Non-virtual interactive data table control ([`Table`], [`TableColumn`], [`TableRow`],
//! [`SortDirection`], and [`TableStyle`]).
//!
//! `Table` is a leaf [`View`] backed by a private retained `Widget` designed for tens to hundreds
//! of rows, either standalone or composed inside a [`ScrollArea`](super::ScrollArea). Row
//! selection and active sort state are controlled by the caller (single source of truth), while
//! interactive column resizing works smoothly out of the box in retained local state and also
//! notifies callers via [`Table::on_column_resize`].

use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, Mask, MeasureChildren, MouseRay, Paint, PointerCapture, Presence,
    Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::Vertex;

use crate::function::SharedCallback;
use crate::metrics::{sanitize_finite, sanitize_measured, sanitize_non_negative};
use crate::model::resources::{has_positive_xy, mesh_from_triangles, solid_mask_source, solid_texture};
use crate::model::text::{TextContent, build_text_paint};
use crate::model::{
    Color, CornerRadius, ShapeStyle, TextAlign, TextEngine, TextStyle, TextWrap, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, control_text_style, label_text_style, paint_visual_at,
};

const DEFAULT_COLUMN_WIDTH: f32 = 120.0;
const DEFAULT_COLUMN_MIN_WIDTH: f32 = 48.0;
const RESIZE_HANDLE_HALF_WIDTH: f32 = 4.0;
const RESIZE_HANDLE_VISUAL_WIDTH: f32 = 2.0;
const SORT_INDICATOR_RESERVE: f32 = 14.0;
const SORT_TRIANGLE_HALF_W: f32 = 4.0;
const SORT_TRIANGLE_HALF_H: f32 = 3.0;
const GRID_LINE_WIDTH: f32 = 1.0;

/// Column sort order rendered on sortable [`Table`] headers and emitted by [`Table::on_sort`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SortDirection {
    /// Smallest-to-largest order (`▲`).
    Ascending,
    /// Largest-to-smallest order (`▼`).
    Descending,
}

impl SortDirection {
    /// Returns the opposite sort direction (`Ascending` <-> `Descending`).
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Ascending => Self::Descending,
            Self::Descending => Self::Ascending,
        }
    }
}

/// Column schema and interaction configuration for [`Table`].
#[derive(Debug, Clone, PartialEq)]
pub struct TableColumn {
    /// Text displayed in the column header cell.
    pub header: String,
    /// Initial/default column width in logical pixels (default `120.0`).
    pub width: f32,
    /// Minimum column width enforced during layout and interactive resize (default `48.0`).
    pub min_width: f32,
    /// Whether clicking the column header emits [`Table::on_sort`] (default `false`).
    pub sortable: bool,
    /// Whether dragging the column's right border resizes it (default `true`).
    pub resizable: bool,
    /// Horizontal text alignment applied to this column's header and body cells.
    pub align: TextAlign,
}

impl TableColumn {
    /// Creates a [`TableColumn`] with the given header label, width `120.0`, min width `48.0`,
    /// non-sortable, resizable, and start-aligned.
    #[must_use]
    pub fn new(header: impl Into<String>) -> Self {
        Self {
            header: header.into(),
            width: DEFAULT_COLUMN_WIDTH,
            min_width: DEFAULT_COLUMN_MIN_WIDTH,
            sortable: false,
            resizable: true,
            align: TextAlign::Start,
        }
    }

    /// Sets the initial/default column width in logical pixels.
    #[must_use]
    pub fn width(mut self, width: f32) -> Self {
        self.width = sanitize_non_negative(width);
        self
    }

    /// Sets the minimum column width in logical pixels.
    #[must_use]
    pub fn min_width(mut self, min_width: f32) -> Self {
        self.min_width = sanitize_non_negative(min_width);
        self
    }

    /// Enables or disables header-click sorting for this column.
    #[must_use]
    pub const fn sortable(mut self, sortable: bool) -> Self {
        self.sortable = sortable;
        self
    }

    /// Enables or disables interactive right-border column resizing.
    #[must_use]
    pub const fn resizable(mut self, resizable: bool) -> Self {
        self.resizable = resizable;
        self
    }

    /// Sets horizontal [`TextAlign`] for this column's header and body cells.
    #[must_use]
    pub const fn align(mut self, align: TextAlign) -> Self {
        self.align = align;
        self
    }

    #[inline]
    #[must_use]
    fn sanitized_min_width(&self) -> f32 {
        sanitize_non_negative(self.min_width)
    }

    #[inline]
    #[must_use]
    fn resolved_initial_width(&self) -> f32 {
        sanitize_non_negative(self.width).max(self.sanitized_min_width())
    }
}

/// Single data row rendered in a [`Table`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableRow {
    /// Optional caller-supplied stable row identifier (defaults to `0`).
    pub id: u64,
    /// Ordered cell text strings corresponding to the table's columns.
    pub cells: Vec<String>,
}

impl TableRow {
    /// Creates a [`TableRow`] from its ordered cell strings with `id = 0`.
    #[must_use]
    pub fn new(cells: impl Into<Vec<String>>) -> Self {
        Self {
            id: 0,
            cells: cells.into(),
        }
    }

    /// Creates a [`TableRow`] with an explicit stable `id` and ordered cell strings.
    #[must_use]
    pub fn with_id(id: u64, cells: impl Into<Vec<String>>) -> Self {
        Self {
            id,
            cells: cells.into(),
        }
    }

    /// Sets the stable row identifier.
    #[must_use]
    pub const fn id(mut self, id: u64) -> Self {
        self.id = id;
        self
    }
}

/// Visual and dimensional styling descriptor for [`Table`].
#[derive(Debug, Clone, PartialEq)]
pub struct TableStyle {
    /// Base table body surface background color.
    pub background: Color,
    /// Header bar background color at rest.
    pub header_bg: Color,
    /// Header cell background color while hovered.
    pub header_hover_bg: Color,
    /// Subtle alternating background color for odd rows when striping is enabled.
    pub row_alt_bg: Color,
    /// Body row background color while hovered.
    pub row_hover_bg: Color,
    /// Body row background color when selected.
    pub row_selected_bg: Color,
    /// Outer table border stroke width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Outer table border and header separator color.
    pub border_color: Color,
    /// Subtle interior grid divider color between rows and columns.
    pub grid_color: Color,
    /// Highlight color for the active or hovered column resize handle.
    pub resize_handle_color: Color,
    /// Outer container corner radii (default `8.0` uniform).
    pub radius: CornerRadius,
    /// Height of the column header row in logical pixels (default `34.0`).
    pub header_height: f32,
    /// Height of each data row in logical pixels (default `32.0`).
    pub row_height: f32,
    /// Horizontal inner padding on both sides of each header and body cell (default `10.0`).
    pub cell_padding_x: f32,
    /// Typography used for column header labels.
    pub header_text_style: TextStyle,
    /// Typography used for body cell text.
    pub cell_text_style: TextStyle,
    /// Fill color for the active sort triangle (`▲` / `▼`).
    pub sort_indicator_color: Color,
    /// Keyboard focus-visible outer ring color.
    pub focus_ring_color: Color,
}

impl TableStyle {
    /// Derives a [`TableStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface,
            header_bg: palette.surface_subtle,
            header_hover_bg: palette.surface_hover,
            row_alt_bg: palette.surface.lerp(palette.surface_subtle, 0.55),
            row_hover_bg: palette.surface_hover,
            row_selected_bg: palette.surface.lerp(palette.accent, 0.24),
            border_width: 1.0,
            border_color: palette.border,
            grid_color: palette.border.with_alpha(0.6),
            resize_handle_color: palette.accent,
            radius: CornerRadius::all(8.0),
            header_height: 34.0,
            row_height: 32.0,
            cell_padding_x: 10.0,
            header_text_style: label_text_style(palette.text),
            cell_text_style: control_text_style(palette.text),
            sort_indicator_color: palette.accent,
            focus_ring_color: palette.focus_ring,
        }
    }
}

impl Default for TableStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

/// Interactive non-virtual data table leaf [`View`].
///
/// Reports the natural height of its header plus all data rows so it composes cleanly inside a
/// [`ScrollArea`](super::ScrollArea) without clamping or expanding vertically to fill viewport
/// height.
#[derive(Clone)]
pub struct Table {
    columns: Vec<TableColumn>,
    rows: Vec<TableRow>,
    selected_row: Option<usize>,
    sort: Option<(usize, SortDirection)>,
    striped: bool,
    style: Option<TableStyle>,
    on_select_row: Option<SharedCallback<usize>>,
    on_sort: Option<SharedCallback<(usize, SortDirection)>>,
    on_column_resize: Option<SharedCallback<(usize, f32)>>,
    key: Option<u64>,
    label: Option<String>,
}

impl fmt::Debug for Table {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Table")
            .field("columns", &self.columns)
            .field("row_count", &self.rows.len())
            .field("selected_row", &self.selected_row)
            .field("sort", &self.sort)
            .field("striped", &self.striped)
            .field("style", &self.style)
            .field("has_on_select_row", &self.on_select_row.is_some())
            .field("has_on_sort", &self.on_sort.is_some())
            .field("has_on_column_resize", &self.on_column_resize.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl Table {
    /// Creates a `Table` with the given `columns` and `rows`.
    ///
    /// Defaults to `striped = true`, no selected row, no active sort indicator, and
    /// [`TableStyle::default`].
    #[must_use]
    pub fn new(columns: impl Into<Vec<TableColumn>>, rows: impl Into<Vec<TableRow>>) -> Self {
        Self {
            columns: columns.into(),
            rows: rows.into(),
            selected_row: None,
            sort: None,
            striped: true,
            style: None,
            on_select_row: None,
            on_sort: None,
            on_column_resize: None,
            key: None,
            label: None,
        }
    }

    /// Sets the controlled selected row index.
    #[must_use]
    pub const fn selected_row(mut self, selected: Option<usize>) -> Self {
        self.selected_row = selected;
        self
    }

    /// Sets the controlled active sort column index and [`SortDirection`].
    #[must_use]
    pub const fn sort(mut self, sort: Option<(usize, SortDirection)>) -> Self {
        self.sort = sort;
        self
    }

    /// Enables or disables alternating zebra row shading (default `true`).
    #[must_use]
    pub const fn striped(mut self, striped: bool) -> Self {
        self.striped = striped;
        self
    }

    /// Replaces the [`TableStyle`].
    #[must_use]
    pub fn style(mut self, style: TableStyle) -> Self {
        self.style = Some(style);
        self
    }

    /// Derives the [`TableStyle`] from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(TableStyle::from_palette(palette))
    }

    /// Registers a callback invoked with the row index when a row is clicked or selected via
    /// keyboard navigation.
    #[must_use]
    pub fn on_select_row(
        mut self,
        callback: impl Fn(usize) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_select_row = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked with `(column_index, next_direction)` when a sortable
    /// column header is clicked.
    #[must_use]
    pub fn on_sort(
        mut self,
        callback: impl Fn(usize, SortDirection) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_sort = Some(Arc::new(move |(col, dir)| callback(col, dir)));
        self
    }

    /// Registers an optional callback invoked with `(column_index, new_width)` while a
    /// resizable column border is dragged.
    #[must_use]
    pub fn on_column_resize(
        mut self,
        callback: impl Fn(usize, f32) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_column_resize = Some(Arc::new(move |(col, width)| callback(col, width)));
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl View for Table {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let column_widths = self
            .columns
            .iter()
            .map(TableColumn::resolved_initial_width)
            .collect();
        TableWidget {
            columns: self.columns.clone(),
            column_widths,
            rows: self.rows.clone(),
            selected_row: self.selected_row,
            sort: self.sort,
            striped: self.striped,
            style: self.style.clone(),
            on_select_row: self.on_select_row.clone(),
            on_sort: self.on_sort.clone(),
            on_column_resize: self.on_column_resize.clone(),
            hover: TableHover::None,
            interaction: TableInteraction::Idle,
            focus_presence: Presence::None,
            focus_reason: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableHover {
    None,
    ResizeHandle(usize),
    Header(usize),
    Row(usize),
}

#[derive(Debug, Clone, Copy)]
enum TableInteraction {
    Idle,
    HeaderPress { col: usize },
    ResizeDrag {
        col: usize,
        start_x: f32,
        start_width: f32,
    },
}

struct TableWidget {
    columns: Vec<TableColumn>,
    column_widths: Vec<f32>,
    rows: Vec<TableRow>,
    selected_row: Option<usize>,
    sort: Option<(usize, SortDirection)>,
    striped: bool,
    style: Option<TableStyle>,
    on_select_row: Option<SharedCallback<usize>>,
    on_sort: Option<SharedCallback<(usize, SortDirection)>>,
    on_column_resize: Option<SharedCallback<(usize, f32)>>,
    hover: TableHover,
    interaction: TableInteraction,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
}

const DEFAULT_BORDER_WIDTH: f32 = 1.0;
const DEFAULT_HEADER_HEIGHT: f32 = 34.0;
const DEFAULT_ROW_HEIGHT: f32 = 32.0;
const DEFAULT_CELL_PADDING_X: f32 = 10.0;

#[inline]
#[must_use]
fn style_border_width(style: Option<&TableStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_BORDER_WIDTH, |s| s.border_width))
}

#[inline]
#[must_use]
fn style_header_height(style: Option<&TableStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_HEADER_HEIGHT, |s| s.header_height))
}

#[inline]
#[must_use]
fn style_row_height(style: Option<&TableStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_ROW_HEIGHT, |s| s.row_height))
}

#[inline]
#[must_use]
fn style_cell_padding_x(style: Option<&TableStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_CELL_PADDING_X, |s| s.cell_padding_x))
}

impl TableWidget {
    #[inline]
    #[must_use]
    fn border_width(&self) -> f32 {
        style_border_width(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn header_height(&self) -> f32 {
        if self.columns.is_empty() {
            0.0
        } else {
            style_header_height(self.style.as_ref())
        }
    }

    #[inline]
    #[must_use]
    fn row_height(&self) -> f32 {
        style_row_height(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn cell_padding_x(&self) -> f32 {
        style_cell_padding_x(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn focus_visible(&self) -> bool {
        self.focus_presence.is_direct() && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    #[inline]
    #[must_use]
    fn current_capture(&self) -> PointerCapture {
        match self.interaction {
            TableInteraction::Idle => PointerCapture::None,
            TableInteraction::HeaderPress { .. } => PointerCapture::Shared,
            TableInteraction::ResizeDrag { .. } => PointerCapture::Exclusive,
        }
    }

    #[must_use]
    fn hit_target(&self, bounds: Bounds, point: [f32; 2]) -> TableHover {
        if !has_positive_xy(bounds) {
            return TableHover::None;
        }
        let [x, y] = point;
        if !x.is_finite() || !y.is_finite() || !(0.0..=bounds.x).contains(&x) || !(0.0..=bounds.y).contains(&y) {
            return TableHover::None;
        }

        let border = self.border_width();
        let header_h = self.header_height();
        let body_top = border + header_h;

        // 1. Check header band (resize handles take priority over sortable header clicks).
        if header_h > 0.0 && y >= border && y < body_top {
            let mut cursor_x = border;
            let mut best_resize: Option<(usize, f32)> = None;
            let mut header_hit: Option<usize> = None;

            for (idx, (col, &width)) in self.columns.iter().zip(&self.column_widths).enumerate() {
                let left = cursor_x;
                let right = left + width;
                if col.resizable {
                    let dist = (x - right).abs();
                    if dist <= RESIZE_HANDLE_HALF_WIDTH
                        && best_resize.is_none_or(|(_, best_d)| dist < best_d)
                    {
                        best_resize = Some((idx, dist));
                    }
                }
                if x >= left && x < right {
                    header_hit = Some(idx);
                }
                cursor_x = right;
            }

            if let Some((col_idx, _)) = best_resize {
                return TableHover::ResizeHandle(col_idx);
            }
            if let Some(col_idx) = header_hit {
                return TableHover::Header(col_idx);
            }
            return TableHover::None;
        }

        // 2. Check body rows.
        let row_h = self.row_height();
        if row_h > 0.0 && y >= body_top {
            let rel_y = y - body_top;
            let row_idx = (rel_y / row_h).floor() as usize;
            if row_idx < self.rows.len() {
                return TableHover::Row(row_idx);
            }
        }

        TableHover::None
    }

    fn emit_sort_for_column(&self, col_idx: usize) {
        let Some(col) = self.columns.get(col_idx) else {
            return;
        };
        if !col.sortable {
            return;
        }
        let next_dir = match self.sort {
            Some((active_col, dir)) if active_col == col_idx => dir.toggled(),
            _ => SortDirection::Ascending,
        };
        if let Some(cb) = &self.on_sort {
            cb((col_idx, next_dir));
        }
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        if matches!(
            mouse_event,
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
        ) {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: self.current_capture(),
            };
        }

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(pos) = event.mouse_position() else {
                    return InputEffect::default();
                };
                let target = self.hit_target(bounds, pos);
                let hover_dirty = if self.hover != target {
                    self.hover = target;
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                };

                match target {
                    TableHover::ResizeHandle(col) => {
                        let start_width = self
                            .column_widths
                            .get(col)
                            .copied()
                            .unwrap_or(DEFAULT_COLUMN_WIDTH);
                        self.interaction = TableInteraction::ResizeDrag {
                            col,
                            start_x: sanitize_finite(pos[0], 0.0),
                            start_width,
                        };
                        InputEffect {
                            dirty: Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture: PointerCapture::Exclusive,
                        }
                    }
                    TableHover::Header(col) => {
                        if self.columns.get(col).is_some_and(|c| c.sortable) {
                            self.interaction = TableInteraction::HeaderPress { col };
                            InputEffect {
                                dirty: hover_dirty,
                                propagation: Propagation::Stop,
                                capture: PointerCapture::Shared,
                            }
                        } else {
                            self.interaction = TableInteraction::Idle;
                            InputEffect {
                                dirty: hover_dirty,
                                propagation: Propagation::Stop,
                                capture: PointerCapture::None,
                            }
                        }
                    }
                    TableHover::Row(row_idx) => {
                        self.interaction = TableInteraction::Idle;
                        if let Some(cb) = &self.on_select_row {
                            cb(row_idx);
                        }
                        InputEffect {
                            dirty: hover_dirty,
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        }
                    }
                    TableHover::None => InputEffect {
                        dirty: hover_dirty,
                        propagation: Propagation::Continue,
                        capture: PointerCapture::None,
                    },
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => match std::mem::replace(&mut self.interaction, TableInteraction::Idle) {
                TableInteraction::Idle => InputEffect::default(),
                TableInteraction::ResizeDrag {
                    col,
                    start_x,
                    start_width,
                } => {
                    let mut dirty = Dirty::RENDER;
                    if let Some([x, _]) = event.mouse_position()
                        && self.apply_column_resize(col, start_x, start_width, x)
                    {
                        dirty |= Dirty::LAYOUT;
                    }
                    if let Some(pos) = event.mouse_position() {
                        self.hover = self.hit_target(bounds, pos);
                    }
                    InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    }
                }
                TableInteraction::HeaderPress { col } => {
                    let released_on_same = event
                        .mouse_position()
                        .is_some_and(|pos| self.hit_target(bounds, pos) == TableHover::Header(col));
                    if released_on_same {
                        self.emit_sort_for_column(col);
                    }
                    InputEffect {
                        dirty: Dirty::RENDER,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    }
                }
            },
            None | Some(MouseInput::Moved { .. }) => match self.interaction {
                TableInteraction::ResizeDrag {
                    col,
                    start_x,
                    start_width,
                } => {
                    let mut dirty = Dirty::empty();
                    if let Some([x, _]) = event.mouse_position()
                        && self.apply_column_resize(col, start_x, start_width, x)
                    {
                        dirty |= Dirty::LAYOUT | Dirty::RENDER;
                    }
                    InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::Exclusive,
                    }
                }
                TableInteraction::HeaderPress { .. } => {
                    let next_hover = event
                        .mouse_position()
                        .map_or(TableHover::None, |pos| self.hit_target(bounds, pos));
                    let dirty = if self.hover != next_hover {
                        self.hover = next_hover;
                        Dirty::RENDER
                    } else {
                        Dirty::empty()
                    };
                    InputEffect {
                        dirty,
                        propagation: Propagation::Continue,
                        capture: PointerCapture::Shared,
                    }
                }
                TableInteraction::Idle => {
                    let next_hover = event
                        .mouse_position()
                        .map_or(TableHover::None, |pos| self.hit_target(bounds, pos));
                    let dirty = if self.hover != next_hover {
                        self.hover = next_hover;
                        Dirty::RENDER
                    } else {
                        Dirty::empty()
                    };
                    InputEffect {
                        dirty,
                        propagation: Propagation::Continue,
                        capture: PointerCapture::None,
                    }
                }
            },
            _ => match self.interaction {
                TableInteraction::ResizeDrag { .. } => InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Exclusive,
                },
                TableInteraction::HeaderPress { .. } => InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                },
                TableInteraction::Idle => InputEffect::default(),
            },
        }
    }

    fn apply_column_resize(
        &mut self,
        col: usize,
        start_x: f32,
        start_width: f32,
        current_x: f32,
    ) -> bool {
        let Some(column) = self.columns.get(col) else {
            return false;
        };
        let Some(slot) = self.column_widths.get_mut(col) else {
            return false;
        };
        let min_w = column.sanitized_min_width();
        let delta = sanitize_finite(current_x - start_x, 0.0);
        let next_w = sanitize_non_negative(start_width + delta).max(min_w);
        if (next_w - *slot).abs() <= 1e-4 {
            return false;
        }
        *slot = next_w;
        if let Some(cb) = &self.on_column_resize {
            cb((col, next_w));
        }
        true
    }

    fn handle_keyboard(&self, key: &KeyInput) -> InputEffect {
        if !self.focus_presence.is_direct() || !matches!(key.state(), ElementState::Pressed(_)) {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: self.current_capture(),
            };
        }

        let row_count = self.rows.len();
        let next_row = match key.logical_key() {
            Key::Named(NamedKey::ArrowDown) => {
                if row_count == 0 {
                    None
                } else {
                    Some(match self.selected_row {
                        Some(idx) if idx < row_count => (idx + 1).min(row_count - 1),
                        _ => 0,
                    })
                }
            }
            Key::Named(NamedKey::ArrowUp) => {
                if row_count == 0 {
                    None
                } else {
                    Some(match self.selected_row {
                        Some(idx) if idx < row_count => idx.saturating_sub(1),
                        _ => row_count - 1,
                    })
                }
            }
            Key::Named(NamedKey::Home) => (row_count > 0).then_some(0),
            Key::Named(NamedKey::End) => row_count.checked_sub(1),
            _ => {
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Continue,
                    capture: self.current_capture(),
                };
            }
        };

        if let Some(target) = next_row
            && self.selected_row != Some(target)
            && let Some(cb) = &self.on_select_row
        {
            cb(target);
        }

        InputEffect {
            dirty: Dirty::empty(),
            propagation: Propagation::Stop,
            capture: self.current_capture(),
        }
    }
}

impl Widget for TableWidget {
    type V = Table;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.on_select_row = view.on_select_row.clone();
        self.on_sort = view.on_sort.clone();
        self.on_column_resize = view.on_column_resize.clone();

        let prev_widths = self.column_widths.clone();
        let mut next_widths = Vec::with_capacity(view.columns.len());
        let same_column_count = self.columns.len() == view.columns.len();
        for (idx, col) in view.columns.iter().enumerate() {
            let min_w = col.sanitized_min_width();
            let resolved = if same_column_count
                && let (Some(prev_col), Some(&prev_w)) = (self.columns.get(idx), prev_widths.get(idx))
                && prev_col.width == col.width
            {
                prev_w.max(min_w)
            } else {
                col.resolved_initial_width()
            };
            next_widths.push(resolved);
        }

        let layout_changed = self.columns.len() != view.columns.len()
            || self.rows.len() != view.rows.len()
            || self.column_widths != next_widths
            || self.columns.iter().zip(&view.columns).any(|(a, b)| {
                a.sanitized_min_width() != b.sanitized_min_width()
            })
            || style_header_height(self.style.as_ref())
                != style_header_height(view.style.as_ref())
            || style_row_height(self.style.as_ref()) != style_row_height(view.style.as_ref())
            || style_border_width(self.style.as_ref()) != style_border_width(view.style.as_ref());

        let render_changed = layout_changed
            || self.columns != view.columns
            || self.rows != view.rows
            || self.selected_row != view.selected_row
            || self.sort != view.sort
            || self.striped != view.striped
            || self.style != view.style;

        self.columns = view.columns.clone();
        self.column_widths = next_widths;
        self.rows = view.rows.clone();
        self.selected_row = view.selected_row;
        self.sort = view.sort;
        self.striped = view.striped;
        self.style = view.style.clone();

        // Clamp retained interaction/hover targets if schema or row count shrank.
        match self.interaction {
            TableInteraction::Idle => {}
            TableInteraction::HeaderPress { col } if col >= self.columns.len() => {
                self.interaction = TableInteraction::Idle;
            }
            TableInteraction::ResizeDrag { col, .. } if col >= self.columns.len() => {
                self.interaction = TableInteraction::Idle;
            }
            _ => {}
        }
        match self.hover {
            TableHover::None => {}
            TableHover::Header(col) | TableHover::ResizeHandle(col)
                if col >= self.columns.len() =>
            {
                self.hover = TableHover::None;
            }
            TableHover::Row(row) if row >= self.rows.len() => {
                self.hover = TableHover::None;
            }
            _ => {}
        }

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        } else if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::TabStop
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if matches!(self.interaction, TableInteraction::ResizeDrag { .. }) {
            return Some(CursorIcon::ResizeHorizontal);
        }
        let pos = ray.intersect_xy()?;
        match self.hit_target(bounds, pos) {
            TableHover::ResizeHandle(_) => Some(CursorIcon::ResizeHorizontal),
            TableHover::Header(col) => self
                .columns
                .get(col)
                .is_some_and(|c| c.sortable)
                .then_some(CursorIcon::Pointer),
            TableHover::Row(_) => Some(CursorIcon::Pointer),
            TableHover::None => None,
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray.intersect_xy().is_some_and(|[x, y]| {
                (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y)
            })
    }

    fn input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(bounds, event, *mouse_event),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_within() && self.hover != TableHover::None {
                    self.hover = TableHover::None;
                    return Dirty::RENDER;
                }
                Dirty::empty()
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                let prev = self.focus_visible();
                self.focus_presence = presence;
                self.focus_reason = if presence.is_within() {
                    Some(reason)
                } else {
                    None
                };
                if self.focus_visible() != prev {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::CaptureLost => {
                if !matches!(self.interaction, TableInteraction::Idle) {
                    self.interaction = TableInteraction::Idle;
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::ActiveChanged(_) => Dirty::empty(),
        }
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let border = self.border_width();
        let min_cols_w: f32 = self
            .columns
            .iter()
            .map(TableColumn::sanitized_min_width)
            .sum();
        let active_cols_w: f32 = self.column_widths.iter().copied().sum();
        let min_w = border * 2.0 + min_cols_w;
        let pref_w = (border * 2.0 + active_cols_w).max(min_w);

        let header_h = self.header_height();
        let body_h = (self.rows.len() as f32) * self.row_height();
        let total_h = border * 2.0 + header_h + body_h;

        sanitize_measured(
            Bounds::xy(min_w, total_h),
            Bounds::xy(pref_w, total_h),
            Bounds::xy(Constraints::UNBOUNDED, total_h),
        )
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let inherited_style;
        let style = match &self.style {
            Some(style) => style,
            None => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                inherited_style = TableStyle::from_palette(&palette);
                &inherited_style
            }
        };

        let border = self.border_width();
        let inner_w = (bounds.x - border * 2.0).max(0.0);
        let header_h = self.header_height();
        let row_h = self.row_height();
        let pad_x = self.cell_padding_x();

        // Clip interior fills, grid lines, and cells cleanly to the rounded outer container.
        draw.mask = ShapeStyle::rounded_corners(style.radius).clip_mask(bounds, ctx);

        // 1. Base table background.
        let bg_shape = ShapeStyle::rounded_corners(style.radius).fill(style.background);
        paint_visual_at(&bg_shape, bounds, [0.0, 0.0], ctx, &mut draw);

        // 2. Header bar background, hover highlight, labels, sort indicator, and column dividers.
        if header_h > 0.0 && inner_w > 0.0 {
            let header_fill = ShapeStyle::rect().fill(style.header_bg);
            paint_visual_at(
                &header_fill,
                Bounds::xy(inner_w, header_h),
                [border, border],
                ctx,
                &mut draw,
            );

            let mut col_x = border;
            for (col_idx, (col, &col_w)) in self.columns.iter().zip(&self.column_widths).enumerate()
            {
                if col_x >= bounds.x - border {
                    break;
                }
                let visible_w = col_w.min((bounds.x - border - col_x).max(0.0));
                if visible_w > 0.0 {
                    let is_hovered =
                        col.sortable && self.hover == TableHover::Header(col_idx);
                    if is_hovered {
                        let hover_rect = ShapeStyle::rect().fill(style.header_hover_bg);
                        paint_visual_at(
                            &hover_rect,
                            Bounds::xy(visible_w, header_h),
                            [col_x, border],
                            ctx,
                            &mut draw,
                        );
                    }

                    let active_sort_dir = self
                        .sort
                        .and_then(|(s_col, dir)| (s_col == col_idx).then_some(dir));
                    let sort_reserve = if active_sort_dir.is_some() {
                        SORT_INDICATOR_RESERVE
                    } else {
                        0.0
                    };
                    let text_x = col_x + pad_x;
                    let text_w = (col_w - 2.0 * pad_x - sort_reserve).max(0.0);
                    if text_w > 0.0 {
                        paint_clipped_single_line_text(
                            &col.header,
                            &style.header_text_style,
                            col.align,
                            [text_x, border, text_w, header_h],
                            ctx,
                            &mut draw,
                        );
                    }

                    if let Some(dir) = active_sort_dir {
                        let tri_cx = col_x + col_w - pad_x - SORT_TRIANGLE_HALF_W;
                        let tri_cy = border + header_h * 0.5;
                        if tri_cx - SORT_TRIANGLE_HALF_W >= col_x
                            && tri_cx + SORT_TRIANGLE_HALF_W <= bounds.x - border
                            && let Some(paint) = build_sort_triangle_paint(
                                [tri_cx, tri_cy],
                                dir,
                                style.sort_indicator_color,
                                ctx,
                            )
                        {
                            draw.color.push(paint);
                        }
                    }
                }

                // Vertical divider at column right border.
                let right_x = col_x + col_w;
                if right_x < bounds.x - border && !style.grid_color.is_transparent() {
                    let vline = ShapeStyle::rect().fill(style.grid_color);
                    paint_visual_at(
                        &vline,
                        Bounds::xy(GRID_LINE_WIDTH, header_h),
                        [right_x - GRID_LINE_WIDTH * 0.5, border],
                        ctx,
                        &mut draw,
                    );
                }

                col_x = right_x;
            }

            // Header bottom separator line.
            if !style.border_color.is_transparent() {
                let hline = ShapeStyle::rect().fill(style.border_color);
                paint_visual_at(
                    &hline,
                    Bounds::xy(inner_w, GRID_LINE_WIDTH),
                    [border, border + header_h - GRID_LINE_WIDTH],
                    ctx,
                    &mut draw,
                );
            }
        }

        // 3. Body rows: alternating stripe, hover/selected fills, grid dividers, and clipped cells.
        let body_top = border + header_h;
        if row_h > 0.0 && inner_w > 0.0 {
            for (row_idx, row) in self.rows.iter().enumerate() {
                let row_y = body_top + (row_idx as f32) * row_h;
                if row_y >= bounds.y - border {
                    break;
                }

                let row_bg = if self.selected_row == Some(row_idx) {
                    Some(style.row_selected_bg)
                } else if self.hover == TableHover::Row(row_idx) {
                    Some(style.row_hover_bg)
                } else if self.striped && row_idx % 2 == 1 {
                    Some(style.row_alt_bg)
                } else {
                    None
                };

                if let Some(bg) = row_bg
                    && !bg.is_transparent()
                {
                    let rect = ShapeStyle::rect().fill(bg);
                    paint_visual_at(
                        &rect,
                        Bounds::xy(inner_w, row_h),
                        [border, row_y],
                        ctx,
                        &mut draw,
                    );
                }

                let mut col_x = border;
                for (col_idx, (col, &col_w)) in
                    self.columns.iter().zip(&self.column_widths).enumerate()
                {
                    if col_x >= bounds.x - border {
                        break;
                    }
                    if let Some(cell_text) = row.cells.get(col_idx) {
                        let text_x = col_x + pad_x;
                        let text_w = (col_w - 2.0 * pad_x).max(0.0);
                        if text_w > 0.0 {
                            paint_clipped_single_line_text(
                                cell_text,
                                &style.cell_text_style,
                                col.align,
                                [text_x, row_y, text_w, row_h],
                                ctx,
                                &mut draw,
                            );
                        }
                    }

                    let right_x = col_x + col_w;
                    if right_x < bounds.x - border && !style.grid_color.is_transparent() {
                        let vline = ShapeStyle::rect().fill(style.grid_color);
                        paint_visual_at(
                            &vline,
                            Bounds::xy(GRID_LINE_WIDTH, row_h),
                            [right_x - GRID_LINE_WIDTH * 0.5, row_y],
                            ctx,
                            &mut draw,
                        );
                    }
                    col_x = right_x;
                }

                // Row bottom divider (except after last row where outer border sits).
                if row_idx + 1 < self.rows.len() && !style.grid_color.is_transparent() {
                    let hline = ShapeStyle::rect().fill(style.grid_color);
                    paint_visual_at(
                        &hline,
                        Bounds::xy(inner_w, GRID_LINE_WIDTH),
                        [border, row_y + row_h - GRID_LINE_WIDTH],
                        ctx,
                        &mut draw,
                    );
                }
            }
        }

        // 4. Active or hovered column resize handle highlight bar.
        let active_resize_col = match self.interaction {
            TableInteraction::ResizeDrag { col, .. } => Some((col, true)),
            _ => match self.hover {
                TableHover::ResizeHandle(col) => Some((col, false)),
                _ => None,
            },
        };
        if let Some((col_idx, is_dragging)) = active_resize_col
            && !style.resize_handle_color.is_transparent()
        {
            let handle_x = border
                + self
                    .column_widths
                    .iter()
                    .take(col_idx + 1)
                    .copied()
                    .sum::<f32>();
            let handle_h = if is_dragging {
                (bounds.y - border * 2.0).max(0.0)
            } else {
                header_h
            };
            if handle_h > 0.0 {
                let handle = ShapeStyle::rect().fill(style.resize_handle_color);
                paint_visual_at(
                    &handle,
                    Bounds::xy(RESIZE_HANDLE_VISUAL_WIDTH, handle_h),
                    [handle_x - RESIZE_HANDLE_VISUAL_WIDTH * 0.5, border],
                    ctx,
                    &mut draw,
                );
            }
        }

        // 5. Outer border / keyboard focus-visible ring drawn on top.
        if self.focus_visible() {
            let focus_border = ShapeStyle::rounded_corners(style.radius)
                .stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
            paint_visual_at(&focus_border, bounds, [0.0, 0.0], ctx, &mut draw);
        } else if border > 0.0 && !style.border_color.is_transparent() {
            let outer_border = ShapeStyle::rounded_corners(style.radius)
                .stroke(border, style.border_color);
            paint_visual_at(&outer_border, bounds, [0.0, 0.0], ctx, &mut draw);
        }

        draw
    }
}

/// Shapes, ellipsizes, vertically centers, and clips a single line of text to `rect` (`[x, y, w, h]`).
fn paint_clipped_single_line_text(
    text: &str,
    style: &TextStyle,
    align: TextAlign,
    rect: [f32; 4],
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let [x, y, w, h] = rect;
    if text.is_empty() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return;
    }

    let engine = ctx.get_or_init_resource(TextEngine::new);
    let content = TextContent::Plain(text.to_owned());
    let layout = if let Some(ellipsized) = engine.shape_ellipsized(
        &content,
        style,
        w,
        TextWrap::NoWrap,
        align,
        Some(1),
        Some(h),
    ) {
        ellipsized
    } else {
        let mut layout = engine.shape_content(&content, style, TextWrap::NoWrap);
        layout.break_lines(Some(w), align, Some(1));
        layout
    };

    let Some(mut paint) = build_text_paint(&layout, 1.0, ctx) else {
        return;
    };
    let text_h = layout.size()[1];
    let offset_y = y + ((h - text_h) * 0.5).max(0.0);
    let translation = Matrix4::new_translation(&Vector3::new(x, offset_y, 0.0));
    paint.transform = translation * paint.transform;
    paint.mask = Some(Mask {
        mesh: render_interface::unit_quad(),
        mask: solid_mask_source(),
        transform: Matrix4::new_translation(&Vector3::new(x, y, 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0)),
    });
    out.color.push(paint);
}

/// Tessellates a crisp clockwise triangle (`▲` for `Ascending`, `▼` for `Descending`) centered at `center`.
fn build_sort_triangle_paint(
    center: [f32; 2],
    direction: SortDirection,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if color.is_transparent() || !center[0].is_finite() || !center[1].is_finite() {
        return None;
    }
    let [cx, cy] = center;
    let hw = SORT_TRIANGLE_HALF_W;
    let hh = SORT_TRIANGLE_HALF_H;
    // Strictly clockwise in Y-down screen space.
    let pts = match direction {
        SortDirection::Ascending => [
            [cx, cy - hh],
            [cx + hw, cy + hh],
            [cx - hw, cy + hh],
        ],
        SortDirection::Descending => [
            [cx - hw, cy - hh],
            [cx + hw, cy - hh],
            [cx, cy + hh],
        ],
    };
    let vertices: Vec<Vertex> = pts
        .into_iter()
        .map(|[x, y]| Vertex {
            position: [x, y, 0.0],
            uv: [0.5, 0.5],
        })
        .collect();
    let mesh = mesh_from_triangles(
        vertices,
        vec![0, 1, 2],
        Some([[cx - hw, cy - hh, 0.0], [cx + hw, cy + hh, 0.0]]),
        true,
    )?;
    Some(Paint {
        mesh,
        texture: solid_texture(color, ctx),
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState,
        Location, Modifiers, MouseInput, NamedKey,
    };

    use crate::function::KeyArea;

    fn sample_columns() -> Vec<TableColumn> {
        vec![
            TableColumn::new("Name")
                .width(120.0)
                .min_width(60.0)
                .sortable(true)
                .resizable(true),
            TableColumn::new("Role")
                .width(100.0)
                .min_width(50.0)
                .sortable(true)
                .resizable(true),
            TableColumn::new("Score")
                .width(80.0)
                .min_width(48.0)
                .sortable(false)
                .resizable(false)
                .align(TextAlign::End),
        ]
    }

    fn sample_rows() -> Vec<TableRow> {
        vec![
            TableRow::with_id(1, vec!["Alice".into(), "Engineer".into(), "98".into()]),
            TableRow::with_id(2, vec!["Bob".into(), "Designer".into(), "91".into()]),
            TableRow::with_id(3, vec!["Charlie".into(), "Manager".into(), "87".into()]),
        ]
    }

    fn setup_tree<V: View>(view: &V, bounds: Bounds) -> (Tree, Services, FrameEnv) {
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        (tree, services, env)
    }

    fn send_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        ev_data: DeviceEventData,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(ev_data))
            .expect("mouse event");
        let _ = input::input(tree, &ev, env, services);
    }

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        for ev_data in [
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            },
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            },
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            },
        ] {
            send_mouse(device, tree, ev_data, env, services);
        }
    }

    fn key_event(logical_key: Key, state: ElementState, modifiers: Modifiers) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(modifiers);
        DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: Code::Unidentified,
            logical_key,
            text: None,
            location: Location::Standard,
            state,
            repeat: false,
            snapshot,
        }))
    }

    #[test]
    fn table_sorting_toggles_and_switches_columns_and_ignores_non_sortable() {
        let sorts = Arc::new(Mutex::new(Vec::new()));
        let make = |sort: Option<(usize, SortDirection)>| {
            let sorts_c = Arc::clone(&sorts);
            Table::new(sample_columns(), sample_rows())
                .sort(sort)
                .key(7)
                .label("users-table")
                .on_sort(move |col, dir| sorts_c.lock().expect("lock").push((col, dir)))
        };

        let initial = make(None);
        assert_eq!(View::key(&initial), Some(7));
        assert_eq!(View::label(&initial), Some("users-table"));

        let bounds = Bounds::xy(320.0, 140.0);
        let (mut tree, mut services, env) = setup_tree(&initial, bounds);
        let mut device = DeviceEventState::default();

        // Click sortable column 0 header -> (0, Ascending).
        click_at(&mut device, &mut tree, [40.0, 16.0], env, &mut services);
        assert_eq!(
            *sorts.lock().expect("lock"),
            vec![(0, SortDirection::Ascending)]
        );

        // Update controlled sort to (0, Ascending), click col 0 again -> (0, Descending).
        tree.update(&make(Some((0, SortDirection::Ascending))), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        click_at(&mut device, &mut tree, [40.0, 16.0], env, &mut services);
        assert_eq!(
            *sorts.lock().expect("lock"),
            vec![
                (0, SortDirection::Ascending),
                (0, SortDirection::Descending),
            ]
        );

        // Update controlled sort to (0, Descending), click col 1 -> switches to (1, Ascending).
        tree.update(&make(Some((0, SortDirection::Descending))), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        click_at(&mut device, &mut tree, [160.0, 16.0], env, &mut services);
        assert_eq!(
            *sorts.lock().expect("lock"),
            vec![
                (0, SortDirection::Ascending),
                (0, SortDirection::Descending),
                (1, SortDirection::Ascending),
            ]
        );

        // Click non-sortable column 2 -> no event emitted.
        click_at(&mut device, &mut tree, [260.0, 16.0], env, &mut services);
        assert_eq!(sorts.lock().expect("lock").len(), 3);
    }

    #[test]
    fn table_column_resize_drag_clamps_to_min_width_and_updates_cursor() {
        let resized = Arc::new(Mutex::new(Vec::new()));
        let resized_c = Arc::clone(&resized);
        let view = Table::new(sample_columns(), sample_rows())
            .on_column_resize(move |col, w| resized_c.lock().expect("lock").push((col, w)));

        let bounds = Bounds::xy(400.0, 140.0);
        let (mut tree, mut services, env) = setup_tree(&view, bounds);
        let mut device = DeviceEventState::default();

        // Column 0 starts at x = 1.0 (border=1.0), width = 120.0 -> right edge at x = 121.0.
        // Move onto resize handle and verify ResizeHorizontal cursor.
        send_mouse(
            &mut device,
            &mut tree,
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [121.0, 16.0],
                }),
            },
            env,
            &mut services,
        );
        assert_eq!(services.cursor_icon(), CursorIcon::ResizeHorizontal);
        send_mouse(
            &mut device,
            &mut tree,
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            },
            env,
            &mut services,
        );
        assert_eq!(services.cursor_icon(), CursorIcon::ResizeHorizontal);

        // Drag right by +40px -> width 160.0.
        send_mouse(
            &mut device,
            &mut tree,
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [161.0, 16.0],
                }),
            },
            env,
            &mut services,
        );

        // Drag far left -> clamps to min_width 60.0.
        send_mouse(
            &mut device,
            &mut tree,
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [10.0, 16.0],
                }),
            },
            env,
            &mut services,
        );

        // Release.
        send_mouse(
            &mut device,
            &mut tree,
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            },
            env,
            &mut services,
        );

        let log = resized.lock().expect("lock").clone();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].0, 0);
        assert!((log[0].1 - 160.0).abs() < 1e-3);
        assert_eq!(log[1].0, 0);
        assert!((log[1].1 - 60.0).abs() < 1e-3);

        // Uncontrolled local width persists across rebuild with same declared column widths.
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render resized table");
        assert!(!scene.phases[0].objects.is_empty());
    }

    #[test]
    fn table_row_selection_keyboard_nav_and_modifier_passthrough() {
        let selected_log = Arc::new(Mutex::new(Vec::new()));
        let parent_keys = Arc::new(Mutex::new(Vec::new()));

        let make = |selected: Option<usize>| {
            let sel_c = Arc::clone(&selected_log);
            let pk_c = Arc::clone(&parent_keys);
            let table = Table::new(sample_columns(), sample_rows())
                .selected_row(selected)
                .palette(&ControlPalette::light())
                .on_select_row(move |idx| sel_c.lock().expect("lock").push(idx));
            KeyArea::new(table)
                .focus_policy(FocusPolicy::None)
                .on_key_down(move |k| {
                    pk_c.lock().expect("lock").push(k.logical_key().clone());
                    Propagation::Continue
                })
        };

        let bounds = Bounds::xy(320.0, 140.0);
        let (mut tree, mut services, env) = setup_tree(&make(None), bounds);
        let mut device = DeviceEventState::default();

        // Click row 1 (border=1, header=34 -> row 0: [35,67), row 1: [67,99)).
        click_at(&mut device, &mut tree, [50.0, 80.0], env, &mut services);
        assert_eq!(*selected_log.lock().expect("lock"), vec![1]);

        // Focus table via Tab and update controlled selection to row 1.
        tree.update(&make(Some(1)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &tab, env, &mut services);
        parent_keys.lock().expect("lock").clear();

        // ArrowDown -> row 2 (consumed, parent KeyArea does NOT see it).
        let down = key_event(Key::Named(NamedKey::ArrowDown), ElementState::Pressed(1), Modifiers::empty());
        let eff_down = input::input(&mut tree, &down, env, &mut services);
        assert_eq!(eff_down.propagation, Propagation::Stop);
        assert_eq!(*selected_log.lock().expect("lock"), vec![1, 2]);
        assert!(parent_keys.lock().expect("lock").is_empty());

        // Home -> row 0.
        tree.update(&make(Some(2)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let home = key_event(Key::Named(NamedKey::Home), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &home, env, &mut services);
        assert_eq!(*selected_log.lock().expect("lock"), vec![1, 2, 0]);

        // End -> row 2.
        tree.update(&make(Some(0)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let end = key_event(Key::Named(NamedKey::End), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &end, env, &mut services);
        assert_eq!(*selected_log.lock().expect("lock"), vec![1, 2, 0, 2]);

        // ArrowUp -> row 1.
        tree.update(&make(Some(2)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let up = key_event(Key::Named(NamedKey::ArrowUp), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &up, env, &mut services);
        assert_eq!(*selected_log.lock().expect("lock"), vec![1, 2, 0, 2, 1]);

        // Modifier guard: Alt+Home and Ctrl+ArrowDown must propagate to parent KeyArea without changing selection.
        let prev_sel_len = selected_log.lock().expect("lock").len();
        let alt_home = key_event(Key::Named(NamedKey::Home), ElementState::Pressed(1), Modifiers::ALT);
        let _ = input::input(&mut tree, &alt_home, env, &mut services);
        let ctrl_down = key_event(
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(1),
            Modifiers::CONTROL,
        );
        let _ = input::input(&mut tree, &ctrl_down, env, &mut services);

        assert_eq!(selected_log.lock().expect("lock").len(), prev_sel_len);
        assert_eq!(
            *parent_keys.lock().expect("lock"),
            vec![Key::Named(NamedKey::Home), Key::Named(NamedKey::ArrowDown)]
        );
    }

    #[test]
    fn table_measures_natural_height_without_clamping_to_viewport() {
        use matcha_better_tree::metrics::Position;
        use matcha_better_tree::tree::reconcile::DeclContext;

        struct MeasureProbe<V: View> {
            child: V,
            constraints: Constraints,
            out: Arc<Mutex<Option<Measured>>>,
        }
        struct MeasureProbeWidget<V: View> {
            constraints: Constraints,
            out: Arc<Mutex<Option<Measured>>>,
            _marker: std::marker::PhantomData<fn() -> V>,
        }
        impl<V: View> View for MeasureProbe<V> {
            type ChildData = ();
            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                MeasureProbeWidget {
                    constraints: self.constraints,
                    out: Arc::clone(&self.out),
                    _marker: std::marker::PhantomData,
                }
            }
            fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
                children.child(&self.child);
            }
        }
        impl<V: View> Widget for MeasureProbeWidget<V> {
            type V = MeasureProbe<V>;
            fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
                self.constraints = view.constraints;
                Dirty::LAYOUT
            }
            fn measure(
                &self,
                constraints: Constraints,
                mut children: MeasureChildren<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> Measured {
                let mut res = Measured::default();
                children.for_each(|_, mut c| {
                    res = c.measure(constraints, ctx);
                });
                res
            }
            fn layout(
                &mut self,
                bounds: Bounds,
                mut children: Children<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> LayoutEffect {
                children.for_each(|_, mut c| {
                    let m = c.measure(self.constraints, ctx);
                    *self.out.lock().expect("lock") = Some(m);
                    c.layout(
                        Position {
                            bounds,
                            affine: Matrix4::identity(),
                        },
                        ctx,
                    );
                });
                LayoutEffect::Unchanged
            }
            fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
                Draw::default()
            }
        }

        let rows: Vec<TableRow> = (0..20)
            .map(|i| TableRow::with_id(i, vec![format!("Row {i}"), "Value".into(), "42".into()]))
            .collect();
        let style = TableStyle::default();
        let expected_h = style.border_width * 2.0 + style.header_height + 20.0 * style.row_height;

        let out = Arc::new(Mutex::new(None));
        let probe = MeasureProbe {
            child: Table::new(sample_columns(), rows).style(style),
            constraints: Constraints::new([0.0, 400.0], [0.0, 200.0], [0.0, 0.0]),
            out: Arc::clone(&out),
        };
        let (_tree, _services, _env) = setup_tree(&probe, Bounds::xy(400.0, 200.0));

        let measured = out.lock().expect("lock").expect("measured table");
        assert!((measured.min.y - expected_h).abs() < 1e-3);
        assert!((measured.preferred.y - expected_h).abs() < 1e-3);
        assert!((measured.max.y - expected_h).abs() < 1e-3);
    }

    #[test]
    fn table_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(360.0, 140.0);
        let rows = vec![
            TableRow::with_id(1, vec!["Alpha".into(), "Active".into(), "10".into()]),
            TableRow::with_id(2, vec!["Beta".into(), "Idle".into(), "20".into()]),
        ];

        let mut gridless = ControlPalette::light();
        gridless.border = Color::TRANSPARENT;

        let table = Table::new(sample_columns(), rows.clone()).selected_row(Some(0));
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), table.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        let dark_count = dark_scene.phases[0].objects.len();

        tree.update(&Provide::new(ControlPalette::light(), table.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );
        assert_ne!(
            dark_scene.phases[0].objects[1].texture,
            light_scene.phases[0].objects[1].texture
        );

        tree.update(&Provide::new(gridless, table), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let gridless_scene = render::render(&mut tree, env, &mut services).expect("gridless");
        assert!(gridless_scene.phases[0].objects.len() < dark_count);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_table = Table::new(sample_columns(), rows.clone()).selected_row(Some(0));
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(gridless, shadow_table.clone()),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        layout::layout(&mut shadow_tree, bounds, env, &mut services);
        let shadow_1 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 1");
        assert!(shadow_1.phases[0].objects.len() < dark_count);

        shadow_tree.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(gridless, shadow_table),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        let shadow_2 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 2");
        assert_eq!(
            shadow_1.phases[0].objects[0].texture,
            shadow_2.phases[0].objects[0].texture
        );

        // Explicit .palette(&dark) ignores ancestor Provide switches.
        let explicit = Table::new(sample_columns(), rows)
            .selected_row(Some(0))
            .palette(&ControlPalette::dark());
        let mut exp_tree = Tree::new();
        exp_tree.update(
            &Provide::new(ControlPalette::dark(), explicit.clone()),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        layout::layout(&mut exp_tree, bounds, env, &mut services);
        let exp_dark = render::render(&mut exp_tree, env, &mut services).expect("exp dark");
        exp_tree.update(&Provide::new(gridless, explicit), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), dark_count);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
