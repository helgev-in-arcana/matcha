//! 2D track-based multi-child container (`Grid`) with explicit column/row tracks,
//! spanning auto-placement, and proposal-based measurement.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    AnyView, Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    AxisMeasured, CrossAlign, sanitize_limit, sanitize_measured, sanitize_non_negative,
};

const EPSILON: f32 = 1e-4;

/// Sizing specification for a single column or row track in [`Grid`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrackSize {
    /// Fixed logical-pixel track size (sanitized to finite non-negative).
    Fixed(f32),
    /// Proportional share of remaining space (sanitized to finite non-negative).
    Fraction(f32),
    /// Shrink-wraps the intrinsic size of items occupying this track.
    Auto,
}

impl TrackSize {
    /// Fixed logical-pixel track size, sanitized to finite non-negative.
    #[must_use]
    pub fn px(px: f32) -> Self {
        Self::Fixed(sanitize_non_negative(px))
    }

    /// Fractional track weight, sanitized to finite non-negative.
    #[must_use]
    pub fn fr(weight: f32) -> Self {
        Self::Fraction(sanitize_non_negative(weight))
    }

    #[must_use]
    fn sanitized(self) -> Self {
        match self {
            Self::Fixed(px) => Self::Fixed(sanitize_non_negative(px)),
            Self::Fraction(weight) => Self::Fraction(sanitize_non_negative(weight)),
            Self::Auto => Self::Auto,
        }
    }
}

/// Per-child placement and alignment metadata stored by [`Grid`] on each child link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridItem {
    /// Number of columns spanned by this child (clamped to `>= 1` and column count).
    pub col_span: usize,
    /// Number of rows spanned by this child (clamped to `>= 1`).
    pub row_span: usize,
    /// Horizontal alignment override inside the spanned cell area (`None` inherits `Grid::align_x`).
    pub align_x: Option<CrossAlign>,
    /// Vertical alignment override inside the spanned cell area (`None` inherits `Grid::align_y`).
    pub align_y: Option<CrossAlign>,
}

impl Default for GridItem {
    fn default() -> Self {
        Self {
            col_span: 1,
            row_span: 1,
            align_x: None,
            align_y: None,
        }
    }
}

impl GridItem {
    /// Sets the number of columns spanned by this child (minimum `1`).
    #[must_use]
    pub fn col_span(mut self, span: usize) -> Self {
        self.col_span = span.max(1);
        self
    }

    /// Sets the number of rows spanned by this child (minimum `1`).
    #[must_use]
    pub fn row_span(mut self, span: usize) -> Self {
        self.row_span = span.max(1);
        self
    }

    /// Overrides the container's default horizontal cell alignment for this child.
    #[must_use]
    pub fn align_x(mut self, align: CrossAlign) -> Self {
        self.align_x = Some(align);
        self
    }

    /// Overrides the container's default vertical cell alignment for this child.
    #[must_use]
    pub fn align_y(mut self, align: CrossAlign) -> Self {
        self.align_y = Some(align);
        self
    }
}

struct GridChild {
    view: Box<dyn AnyView>,
    item: GridItem,
    z_index: i32,
}

/// Declarative 2D grid container placing children into column and row tracks.
///
/// Children are auto-placed left-to-right, top-to-bottom while skipping cells occupied by
/// earlier spanning items. Any overflow beyond explicitly declared [`Self::rows`]
/// automatically appends [`TrackSize::Auto`] rows.
pub struct Grid {
    columns: Vec<TrackSize>,
    rows: Vec<TrackSize>,
    col_gap: f32,
    row_gap: f32,
    align_x: CrossAlign,
    align_y: CrossAlign,
    children: Vec<GridChild>,
    key: Option<u64>,
    label: Option<String>,
}

impl Default for Grid {
    fn default() -> Self {
        Self::new()
    }
}

impl Grid {
    /// Creates an empty [`Grid`] defaulting to [`CrossAlign::Stretch`] on both axes.
    #[must_use]
    pub fn new() -> Self {
        Self {
            columns: Vec::new(),
            rows: Vec::new(),
            col_gap: 0.0,
            row_gap: 0.0,
            align_x: CrossAlign::Stretch,
            align_y: CrossAlign::Stretch,
            children: Vec::new(),
            key: None,
            label: None,
        }
    }

    /// Creates an empty [`Grid`] with explicit column tracks.
    #[must_use]
    pub fn with_columns(cols: impl Into<Vec<TrackSize>>) -> Self {
        Self::new().columns(cols)
    }

    /// Creates an empty [`Grid`] with `count` equal `TrackSize::Fraction(1.0)` columns.
    #[must_use]
    pub fn fixed_columns(count: usize) -> Self {
        Self::with_columns(vec![TrackSize::Fraction(1.0); count])
    }

    /// Sets the column track template (each [`TrackSize`] is sanitized).
    #[must_use]
    pub fn columns(mut self, cols: impl Into<Vec<TrackSize>>) -> Self {
        self.columns = cols.into().into_iter().map(TrackSize::sanitized).collect();
        self
    }

    /// Sets the explicit row track template; overflow children append [`TrackSize::Auto`] rows.
    #[must_use]
    pub fn rows(mut self, rows: impl Into<Vec<TrackSize>>) -> Self {
        self.rows = rows.into().into_iter().map(TrackSize::sanitized).collect();
        self
    }

    /// Sets the horizontal gap between adjacent columns (sanitized non-negative).
    #[must_use]
    pub fn col_gap(mut self, gap: f32) -> Self {
        self.col_gap = sanitize_non_negative(gap);
        self
    }

    /// Sets the vertical gap between adjacent rows (sanitized non-negative).
    #[must_use]
    pub fn row_gap(mut self, gap: f32) -> Self {
        self.row_gap = sanitize_non_negative(gap);
        self
    }

    /// Sets both column and row gaps uniformly (sanitized non-negative).
    #[must_use]
    pub fn gap(mut self, gap: f32) -> Self {
        let g = sanitize_non_negative(gap);
        self.col_gap = g;
        self.row_gap = g;
        self
    }

    /// Sets default horizontal cell alignment (default [`CrossAlign::Stretch`]).
    #[must_use]
    pub fn align_x(mut self, align: CrossAlign) -> Self {
        self.align_x = align;
        self
    }

    /// Sets default vertical cell alignment (default [`CrossAlign::Stretch`]).
    #[must_use]
    pub fn align_y(mut self, align: CrossAlign) -> Self {
        self.align_y = align;
        self
    }

    /// Appends a child with default [`GridItem`] (`1x1`, inheriting container alignment).
    #[must_use]
    pub fn child(self, view: impl View) -> Self {
        self.child_with(view, GridItem::default())
    }

    /// Appends a child with explicit [`GridItem`] metadata.
    #[must_use]
    pub fn child_with(self, view: impl View, item: GridItem) -> Self {
        self.child_with_z(view, item, 0)
    }

    /// Appends a child with explicit [`GridItem`] metadata and stacking `z_index`.
    #[must_use]
    pub fn child_with_z(mut self, view: impl View, item: GridItem, z_index: i32) -> Self {
        self.children.push(GridChild {
            view: Box::new(view),
            item,
            z_index,
        });
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a debug/inspection label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl View for Grid {
    type W = GridWidget;
    type ChildData = GridItem;

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, GridItem>,
    ) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let changed = widget.columns != self.columns
                || widget.rows != self.rows
                || widget.col_gap != self.col_gap
                || widget.row_gap != self.row_gap
                || widget.align_x != self.align_x
                || widget.align_y != self.align_y;
            widget.columns.clone_from(&self.columns);
            widget.rows.clone_from(&self.rows);
            widget.col_gap = self.col_gap;
            widget.row_gap = self.row_gap;
            widget.align_x = self.align_x;
            widget.align_y = self.align_y;
            let dirty = if changed {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            (widget, dirty)
        } else {
            (
                Box::new(GridWidget {
                    columns: self.columns.clone(),
                    rows: self.rows.clone(),
                    col_gap: self.col_gap,
                    row_gap: self.row_gap,
                    align_x: self.align_x,
                    align_y: self.align_y,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| {
            for child in &self.children {
                children.child_with_z_index(&*child.view, child.item, child.z_index);
            }
        });
        (widget, dirty)
    }
}

pub struct GridWidget {
    columns: Vec<TrackSize>,
    rows: Vec<TrackSize>,
    col_gap: f32,
    row_gap: f32,
    align_x: CrossAlign,
    align_y: CrossAlign,
}

#[derive(Clone, Copy)]
struct Placement {
    col: usize,
    row: usize,
    col_span: usize,
    row_span: usize,
    eff_align_x: CrossAlign,
    eff_align_y: CrossAlign,
}

#[derive(Clone, Copy)]
struct SpanReq {
    start: usize,
    span: usize,
    size: f32,
}

#[derive(Clone, Copy)]
struct MeasuredItem {
    placement: Placement,
    measured: Measured,
    last_x_constraint: [f32; 2],
    last_y_constraint: [f32; 2],
}

fn effective_col_tracks(columns: &[TrackSize]) -> Vec<TrackSize> {
    if columns.is_empty() {
        vec![TrackSize::Auto]
    } else {
        columns.iter().copied().map(TrackSize::sanitized).collect()
    }
}

fn effective_row_tracks(rows: &[TrackSize], row_count: usize) -> Vec<TrackSize> {
    let mut out = Vec::with_capacity(row_count);
    for r in 0..row_count {
        out.push(rows.get(r).copied().map_or(TrackSize::Auto, TrackSize::sanitized));
    }
    out
}

/// Auto-places children left-to-right, top-to-bottom skipping occupied cells.
///
/// Returns `(placements, total_row_count)`.
fn place_items(
    items: &[GridItem],
    col_count: usize,
    explicit_rows: usize,
    default_align_x: CrossAlign,
    default_align_y: CrossAlign,
) -> (Vec<Placement>, usize) {
    let mut occupied: Vec<Vec<bool>> = Vec::new();
    let mut placements = Vec::with_capacity(items.len());
    let mut cursor_row = 0usize;
    let mut cursor_col = 0usize;
    let mut max_end_row = explicit_rows;

    for &item in items {
        let col_span = item.col_span.max(1).min(col_count);
        let row_span = item.row_span.max(1);

        let mut r = cursor_row;
        let mut c = cursor_col;

        let (placed_row, placed_col) = loop {
            if c + col_span > col_count {
                r += 1;
                c = 0;
                continue;
            }
            while occupied.len() < r + row_span {
                occupied.push(vec![false; col_count]);
            }
            let mut fits = true;
            'check: for row_slice in &occupied[r..r + row_span] {
                for &cell in &row_slice[c..c + col_span] {
                    if cell {
                        fits = false;
                        break 'check;
                    }
                }
            }
            if fits {
                break (r, c);
            }
            c += 1;
            if c >= col_count {
                r += 1;
                c = 0;
            }
        };

        for row_slice in &mut occupied[placed_row..placed_row + row_span] {
            for cell in &mut row_slice[placed_col..placed_col + col_span] {
                *cell = true;
            }
        }

        max_end_row = max_end_row.max(placed_row + row_span);
        placements.push(Placement {
            col: placed_col,
            row: placed_row,
            col_span,
            row_span,
            eff_align_x: item.align_x.unwrap_or(default_align_x),
            eff_align_y: item.align_y.unwrap_or(default_align_y),
        });

        let next_col = placed_col + col_span;
        if next_col >= col_count {
            cursor_row = placed_row + 1;
            cursor_col = 0;
        } else {
            cursor_row = placed_row;
            cursor_col = next_col;
        }
    }

    (placements, max_end_row)
}

fn span_size(sizes: &[f32], start: usize, span: usize, gap: f32) -> f32 {
    let end = (start + span).min(sizes.len());
    let actual_span = end.saturating_sub(start);
    let tracks_sum: f32 = sizes[start..end].iter().sum();
    tracks_sum + gap * actual_span.saturating_sub(1) as f32
}

fn track_offsets(sizes: &[f32], gap: f32) -> Vec<f32> {
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut acc = 0.0_f32;
    for &size in sizes {
        offsets.push(acc);
        acc += size + gap;
    }
    offsets
}

fn span_fixed_size(tracks: &[TrackSize], start: usize, span: usize, gap: f32) -> Option<f32> {
    let end = (start + span).min(tracks.len());
    let mut sum = 0.0_f32;
    for &track in &tracks[start..end] {
        match track {
            TrackSize::Fixed(px) => sum += px,
            TrackSize::Auto | TrackSize::Fraction(_) => return None,
        }
    }
    let actual_span = end.saturating_sub(start);
    Some(sum + gap * actual_span.saturating_sub(1) as f32)
}

fn span_has_positive_fraction(tracks: &[TrackSize], start: usize, span: usize) -> bool {
    let end = (start + span).min(tracks.len());
    tracks[start..end]
        .iter()
        .any(|t| matches!(*t, TrackSize::Fraction(w) if w > 0.0))
}

fn needs_pass1_for_columns(col_tracks: &[TrackSize], x_limit: f32) -> bool {
    col_tracks.iter().any(|t| match *t {
        TrackSize::Auto => true,
        TrackSize::Fraction(w) => w > 0.0 && !x_limit.is_finite(),
        TrackSize::Fixed(_) => false,
    })
}

/// Resolves track sizes for a single axis (`Fixed`, `Auto`, and `Fraction`).
fn resolve_tracks(tracks: &[TrackSize], gap: f32, limit: f32, reqs: &[SpanReq]) -> Vec<f32> {
    let n = tracks.len();
    let mut sizes: Vec<f32> = tracks
        .iter()
        .map(|t| match *t {
            TrackSize::Fixed(px) => px,
            TrackSize::Auto | TrackSize::Fraction(_) => 0.0,
        })
        .collect();

    // Pass A: single-span items on `Auto` tracks.
    for &req in reqs {
        if req.span == 1 && req.start < n && matches!(tracks[req.start], TrackSize::Auto) {
            sizes[req.start] = sizes[req.start].max(sanitize_non_negative(req.size));
        }
    }

    // Pass B: multi-span items touching `Auto` tracks (ordered by span length).
    let mut multi: Vec<SpanReq> = reqs.iter().copied().filter(|r| r.span > 1).collect();
    multi.sort_by_key(|r| r.span);
    for req in multi {
        let end = (req.start + req.span).min(n);
        if req.start >= end {
            continue;
        }
        if span_has_positive_fraction(tracks, req.start, req.span) {
            continue;
        }
        let auto_count = tracks[req.start..end]
            .iter()
            .filter(|t| matches!(t, TrackSize::Auto))
            .count();
        if auto_count == 0 {
            continue;
        }
        let current = span_size(&sizes, req.start, end - req.start, gap);
        let extra = (sanitize_non_negative(req.size) - current).max(0.0);
        if extra > 0.0 {
            let add = extra / auto_count as f32;
            for i in req.start..end {
                if matches!(tracks[i], TrackSize::Auto) {
                    sizes[i] += add;
                }
            }
        }
    }

    // Pass C: `Fraction` tracks.
    let total_fr: f32 = tracks
        .iter()
        .map(|t| match *t {
            TrackSize::Fraction(w) => w,
            TrackSize::Fixed(_) | TrackSize::Auto => 0.0,
        })
        .sum();
    if total_fr > 0.0 {
        let total_gap = gap * n.saturating_sub(1) as f32;
        if limit.is_finite() {
            let used: f32 = sizes.iter().sum();
            let remaining = (limit - total_gap - used).max(0.0);
            let unit = remaining / total_fr;
            for (i, &track) in tracks.iter().enumerate() {
                if let TrackSize::Fraction(w) = track {
                    sizes[i] = unit * w;
                }
            }
        } else {
            let mut fr_unit = 0.0_f32;
            for &req in reqs {
                let end = (req.start + req.span).min(n);
                if req.start >= end {
                    continue;
                }
                let mut fr_in_span = 0.0_f32;
                let mut non_fr_in_span = gap * (end - req.start).saturating_sub(1) as f32;
                for i in req.start..end {
                    match tracks[i] {
                        TrackSize::Fraction(w) => fr_in_span += w,
                        TrackSize::Fixed(_) | TrackSize::Auto => non_fr_in_span += sizes[i],
                    }
                }
                if fr_in_span > 0.0 {
                    let needed = (sanitize_non_negative(req.size) - non_fr_in_span).max(0.0);
                    fr_unit = fr_unit.max(needed / fr_in_span);
                }
            }
            for (i, &track) in tracks.iter().enumerate() {
                if let TrackSize::Fraction(w) = track {
                    sizes[i] = fr_unit * w;
                }
            }
        }
    }

    sizes
}

/// Resolves minimum total axis size (`Fixed` + `Auto` min sizes + gaps; `Fraction` contributes `0`).
fn resolve_axis_min(tracks: &[TrackSize], gap: f32, min_reqs: &[SpanReq]) -> f32 {
    let sizes = resolve_tracks(tracks, gap, 0.0, min_reqs);
    sizes.iter().sum::<f32>() + gap * tracks.len().saturating_sub(1) as f32
}

/// Resolves maximum total axis size (`UNBOUNDED` if any positive `Fraction` or unbounded `Auto`).
fn resolve_axis_max(tracks: &[TrackSize], gap: f32, max_reqs: &[SpanReq]) -> f32 {
    if tracks
        .iter()
        .any(|t| matches!(*t, TrackSize::Fraction(w) if w > 0.0))
    {
        return Constraints::UNBOUNDED;
    }
    let n = tracks.len();
    for &req in max_reqs {
        let end = (req.start + req.span).min(n);
        if !req.size.is_finite()
            && tracks[req.start..end]
                .iter()
                .any(|t| matches!(t, TrackSize::Auto))
        {
            return Constraints::UNBOUNDED;
        }
    }
    let sizes = resolve_tracks(tracks, gap, Constraints::UNBOUNDED, max_reqs);
    sizes.iter().sum::<f32>() + gap * n.saturating_sub(1) as f32
}

fn cell_axis_constraint(size: f32, align: CrossAlign) -> [f32; 2] {
    if align == CrossAlign::Stretch {
        [size, size]
    } else {
        [0.0, size]
    }
}

fn initial_row_constraint(
    row_tracks: &[TrackSize],
    placement: Placement,
    row_gap: f32,
    y_limit: f32,
    total_row_gap: f32,
) -> [f32; 2] {
    if let Some(fixed_h) = span_fixed_size(row_tracks, placement.row, placement.row_span, row_gap) {
        return cell_axis_constraint(fixed_h, placement.eff_align_y);
    }
    if span_has_positive_fraction(row_tracks, placement.row, placement.row_span)
        && y_limit.is_finite()
    {
        return [0.0, (y_limit - total_row_gap).max(0.0)];
    }
    // `Auto` rows must keep natural content height even when a parent passes finite `constraints.y[1]`.
    [0.0, Constraints::UNBOUNDED]
}

fn ranges_approx_eq(a: [f32; 2], b: [f32; 2]) -> bool {
    let eq = |u: f32, v: f32| {
        if u.is_infinite() && v.is_infinite() {
            u.is_sign_positive() == v.is_sign_positive()
        } else {
            (u - v).abs() <= EPSILON
        }
    };
    eq(a[0], b[0]) && eq(a[1], b[1])
}

fn align_offset(align: CrossAlign, cell: f32, child: f32) -> f32 {
    match align {
        CrossAlign::Start | CrossAlign::Stretch => 0.0,
        CrossAlign::Center => (cell - child) * 0.5,
        CrossAlign::End => cell - child,
    }
}

impl Widget for GridWidget {
    type V = Grid;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, GridItem>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let count = children.len();
        if count == 0 {
            return Measured::exact(Bounds::default());
        }

        let x_limit = sanitize_limit(constraints.x[1]);
        let y_limit = sanitize_limit(constraints.y[1]);
        let col_tracks = effective_col_tracks(&self.columns);
        let col_count = col_tracks.len();

        let mut raw_items = Vec::with_capacity(count);
        children.for_each(|&item, _| raw_items.push(item));
        let (placements, row_count) = place_items(
            &raw_items,
            col_count,
            self.rows.len(),
            self.align_x,
            self.align_y,
        );
        let row_tracks = effective_row_tracks(&self.rows, row_count);
        let total_col_gap = self.col_gap * col_count.saturating_sub(1) as f32;
        let total_row_gap = self.row_gap * row_count.saturating_sub(1) as f32;

        let mut measured_items: Vec<MeasuredItem> = Vec::with_capacity(count);
        let col_widths: Vec<f32>;

        if needs_pass1_for_columns(&col_tracks, x_limit) {
            let pass1_x_max = if x_limit.is_finite() {
                (x_limit - total_col_gap).max(0.0)
            } else {
                Constraints::UNBOUNDED
            };
            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let p = placements[idx];
                idx += 1;
                let x_range = match span_fixed_size(&col_tracks, p.col, p.col_span, self.col_gap) {
                    Some(w) => cell_axis_constraint(w, p.eff_align_x),
                    None => [0.0, pass1_x_max],
                };
                let y_range =
                    initial_row_constraint(&row_tracks, p, self.row_gap, y_limit, total_row_gap);
                let raw = child.measure(Constraints::new(x_range, y_range, constraints.z), ctx);
                let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                measured_items.push(MeasuredItem {
                    placement: p,
                    measured: m,
                    last_x_constraint: x_range,
                    last_y_constraint: y_range,
                });
            });

            let col_pref_reqs: Vec<SpanReq> = measured_items
                .iter()
                .map(|it| SpanReq {
                    start: it.placement.col,
                    span: it.placement.col_span,
                    size: it.measured.preferred.x,
                })
                .collect();
            col_widths = resolve_tracks(&col_tracks, self.col_gap, x_limit, &col_pref_reqs);

            // Refine children whose resolved column width differs from pass 1 so wrapped
            // text and aspect-ratio children report accurate row heights.
            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let it = &mut measured_items[idx];
                idx += 1;
                let cell_w = span_size(
                    &col_widths,
                    it.placement.col,
                    it.placement.col_span,
                    self.col_gap,
                );
                let next_x = cell_axis_constraint(cell_w, it.placement.eff_align_x);
                if !ranges_approx_eq(next_x, it.last_x_constraint) {
                    let raw = child.measure(
                        Constraints::new(next_x, it.last_y_constraint, constraints.z),
                        ctx,
                    );
                    it.measured = sanitize_measured(raw.min, raw.preferred, raw.max);
                    it.last_x_constraint = next_x;
                }
            });
        } else {
            col_widths = resolve_tracks(&col_tracks, self.col_gap, x_limit, &[]);
            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let p = placements[idx];
                idx += 1;
                let cell_w = span_size(&col_widths, p.col, p.col_span, self.col_gap);
                let x_range = cell_axis_constraint(cell_w, p.eff_align_x);
                let y_range =
                    initial_row_constraint(&row_tracks, p, self.row_gap, y_limit, total_row_gap);
                let raw = child.measure(Constraints::new(x_range, y_range, constraints.z), ctx);
                let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                measured_items.push(MeasuredItem {
                    placement: p,
                    measured: m,
                    last_x_constraint: x_range,
                    last_y_constraint: y_range,
                });
            });
        }

        let col_min_reqs: Vec<SpanReq> = measured_items
            .iter()
            .map(|it| SpanReq {
                start: it.placement.col,
                span: it.placement.col_span,
                size: it.measured.min.x,
            })
            .collect();
        let col_max_reqs: Vec<SpanReq> = measured_items
            .iter()
            .map(|it| SpanReq {
                start: it.placement.col,
                span: it.placement.col_span,
                size: it.measured.max.x,
            })
            .collect();

        let row_min_reqs: Vec<SpanReq> = measured_items
            .iter()
            .map(|it| SpanReq {
                start: it.placement.row,
                span: it.placement.row_span,
                size: it.measured.min.y,
            })
            .collect();
        let row_pref_reqs: Vec<SpanReq> = measured_items
            .iter()
            .map(|it| SpanReq {
                start: it.placement.row,
                span: it.placement.row_span,
                size: it.measured.preferred.y,
            })
            .collect();
        let row_max_reqs: Vec<SpanReq> = measured_items
            .iter()
            .map(|it| SpanReq {
                start: it.placement.row,
                span: it.placement.row_span,
                size: it.measured.max.y,
            })
            .collect();

        let row_heights = resolve_tracks(&row_tracks, self.row_gap, y_limit, &row_pref_reqs);

        let x_min = resolve_axis_min(&col_tracks, self.col_gap, &col_min_reqs);
        let x_pref = col_widths.iter().sum::<f32>() + total_col_gap;
        let x_max = resolve_axis_max(&col_tracks, self.col_gap, &col_max_reqs);

        let y_min = resolve_axis_min(&row_tracks, self.row_gap, &row_min_reqs);
        let y_pref = row_heights.iter().sum::<f32>() + total_row_gap;
        let y_max = resolve_axis_max(&row_tracks, self.row_gap, &row_max_reqs);

        let mut z_min = 0.0_f32;
        let mut z_pref = 0.0_f32;
        let mut z_max = 0.0_f32;
        for it in &measured_items {
            z_min = z_min.max(it.measured.min.z);
            z_pref = z_pref.max(it.measured.preferred.z);
            z_max = z_max.max(it.measured.max.z);
        }

        let x = AxisMeasured::sanitized(x_min, x_pref, x_max);
        let y = AxisMeasured::sanitized(y_min, y_pref, y_max);
        let z = AxisMeasured::sanitized(z_min, z_pref, z_max);
        sanitize_measured(
            Bounds::new(x.min, y.min, z.min),
            Bounds::new(x.preferred, y.preferred, z.preferred),
            Bounds::new(x.max, y.max, z.max),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, GridItem>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let count = children.len();
        if count == 0 {
            return LayoutEffect::Unchanged;
        }

        let bound_w = sanitize_non_negative(bounds.x);
        let bound_h = sanitize_non_negative(bounds.y);
        let bound_z = sanitize_non_negative(bounds.z);
        let z_range = [0.0, bound_z];

        let col_tracks = effective_col_tracks(&self.columns);
        let col_count = col_tracks.len();

        let mut raw_items = Vec::with_capacity(count);
        children.for_each(|&item, _| raw_items.push(item));
        let (placements, row_count) = place_items(
            &raw_items,
            col_count,
            self.rows.len(),
            self.align_x,
            self.align_y,
        );
        let row_tracks = effective_row_tracks(&self.rows, row_count);
        let total_col_gap = self.col_gap * col_count.saturating_sub(1) as f32;
        let total_row_gap = self.row_gap * row_count.saturating_sub(1) as f32;

        let mut measured_items: Vec<MeasuredItem> = Vec::with_capacity(count);
        let col_widths: Vec<f32>;

        if needs_pass1_for_columns(&col_tracks, bound_w) {
            let pass1_x_max = (bound_w - total_col_gap).max(0.0);
            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let p = placements[idx];
                idx += 1;
                let x_range = match span_fixed_size(&col_tracks, p.col, p.col_span, self.col_gap) {
                    Some(w) => cell_axis_constraint(w, p.eff_align_x),
                    None => [0.0, pass1_x_max],
                };
                let y_range =
                    initial_row_constraint(&row_tracks, p, self.row_gap, bound_h, total_row_gap);
                let raw = child.measure(Constraints::new(x_range, y_range, z_range), ctx);
                let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                measured_items.push(MeasuredItem {
                    placement: p,
                    measured: m,
                    last_x_constraint: x_range,
                    last_y_constraint: y_range,
                });
            });

            let col_pref_reqs: Vec<SpanReq> = measured_items
                .iter()
                .map(|it| SpanReq {
                    start: it.placement.col,
                    span: it.placement.col_span,
                    size: it.measured.preferred.x,
                })
                .collect();
            col_widths = resolve_tracks(&col_tracks, self.col_gap, bound_w, &col_pref_reqs);

            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let it = &mut measured_items[idx];
                idx += 1;
                let cell_w = span_size(
                    &col_widths,
                    it.placement.col,
                    it.placement.col_span,
                    self.col_gap,
                );
                let next_x = cell_axis_constraint(cell_w, it.placement.eff_align_x);
                if !ranges_approx_eq(next_x, it.last_x_constraint) {
                    let raw = child.measure(
                        Constraints::new(next_x, it.last_y_constraint, z_range),
                        ctx,
                    );
                    it.measured = sanitize_measured(raw.min, raw.preferred, raw.max);
                    it.last_x_constraint = next_x;
                }
            });
        } else {
            col_widths = resolve_tracks(&col_tracks, self.col_gap, bound_w, &[]);
            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let p = placements[idx];
                idx += 1;
                let cell_w = span_size(&col_widths, p.col, p.col_span, self.col_gap);
                let x_range = cell_axis_constraint(cell_w, p.eff_align_x);
                let y_range =
                    initial_row_constraint(&row_tracks, p, self.row_gap, bound_h, total_row_gap);
                let raw = child.measure(Constraints::new(x_range, y_range, z_range), ctx);
                let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                measured_items.push(MeasuredItem {
                    placement: p,
                    measured: m,
                    last_x_constraint: x_range,
                    last_y_constraint: y_range,
                });
            });
        }

        let row_pref_reqs: Vec<SpanReq> = measured_items
            .iter()
            .map(|it| SpanReq {
                start: it.placement.row,
                span: it.placement.row_span,
                size: it.measured.preferred.y,
            })
            .collect();
        let row_heights = resolve_tracks(&row_tracks, self.row_gap, bound_h, &row_pref_reqs);

        let col_offsets = track_offsets(&col_widths, self.col_gap);
        let row_offsets = track_offsets(&row_heights, self.row_gap);

        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            let it = &measured_items[idx];
            idx += 1;
            let p = it.placement;
            let cell_w = span_size(&col_widths, p.col, p.col_span, self.col_gap);
            let cell_h = span_size(&row_heights, p.row, p.row_span, self.row_gap);

            // If a non-stretched child sits inside a fractional row whose resolved height
            // differs from its measurement pass, refine once so it can fit within the cell.
            let final_m = if p.eff_align_y != CrossAlign::Stretch
                && span_has_positive_fraction(&row_tracks, p.row, p.row_span)
            {
                let next_x = cell_axis_constraint(cell_w, p.eff_align_x);
                let next_y = [0.0, cell_h];
                if !ranges_approx_eq(next_y, it.last_y_constraint) {
                    let raw = child.measure(Constraints::new(next_x, next_y, z_range), ctx);
                    sanitize_measured(raw.min, raw.preferred, raw.max)
                } else {
                    it.measured
                }
            } else {
                it.measured
            };

            let child_w = if p.eff_align_x == CrossAlign::Stretch {
                cell_w
            } else {
                final_m.preferred.x
            };
            let child_h = if p.eff_align_y == CrossAlign::Stretch {
                cell_h
            } else {
                final_m.preferred.y
            };
            let child_z = final_m.preferred.z;

            let ox = col_offsets[p.col] + align_offset(p.eff_align_x, cell_w, child_w);
            let oy = row_offsets[p.row] + align_offset(p.eff_align_y, cell_h, child_h);

            child.layout(
                Position {
                    bounds: Bounds::new(child_w, child_h, child_z),
                    affine: Matrix4::new_translation(&Vector3::new(ox, oy, 0.0)),
                },
                ctx,
            );
        });

        LayoutEffect::Unchanged
    }
}

impl WidgetInput for GridWidget {}

impl WidgetRender for GridWidget {}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::context::Context;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
    use matcha_better_tree::widget::{
        Children, Dirty, Draw, LayoutEffect, MeasureChildren, Paint, TreeContext, View, Widget,
    };
    use nalgebra::Matrix4;
    use render_interface::{
        MeshDescriptor, MeshSource, TextureDescriptor, TextureExtent, TextureSource,
    };

    use super::*;
    use crate::function::ScrollView;
    use crate::layout::column;

    #[derive(Clone, Default)]
    struct ProbeLog {
        measures: Vec<Constraints>,
        layouts: Vec<Bounds>,
    }

    #[derive(Clone)]
    struct BoxLeaf {
        key: u64,
        min: Bounds,
        preferred: Bounds,
        max: Bounds,
        height_for_width: bool,
        log: Arc<Mutex<ProbeLog>>,
    }

    impl BoxLeaf {
        fn fixed(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<ProbeLog>>) {
            let log = Arc::new(Mutex::new(ProbeLog::default()));
            (
                Self {
                    key,
                    min: Bounds::xy(w, h),
                    preferred: Bounds::xy(w, h),
                    max: Bounds::xy(w, h),
                    height_for_width: false,
                    log: Arc::clone(&log),
                },
                log,
            )
        }

        fn wrapping(key: u64) -> (Self, Arc<Mutex<ProbeLog>>) {
            let log = Arc::new(Mutex::new(ProbeLog::default()));
            (
                Self {
                    key,
                    min: Bounds::xy(20.0, 20.0),
                    preferred: Bounds::xy(200.0, 20.0),
                    max: Bounds::xy(400.0, 20.0),
                    height_for_width: true,
                    log: Arc::clone(&log),
                },
                log,
            )
        }
    }

    struct BoxLeafWidget {
        view: BoxLeaf,
    }

    impl View for BoxLeaf {
        type W = BoxLeafWidget;
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                let changed = widget.view.min != self.min
                    || widget.view.preferred != self.preferred
                    || widget.view.max != self.max
                    || widget.view.height_for_width != self.height_for_width;
                widget.view = self.clone();
                let dirty = if changed {
                    Dirty::LAYOUT | Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (
                    Box::new(BoxLeafWidget { view: self.clone() }),
                    Dirty::empty(),
                )
            }
        }
    }

    impl Widget for BoxLeafWidget {
        type V = BoxLeaf;

        fn measure(
            &self,
            c: Constraints,
            _children: MeasureChildren<'_>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            self.view.log.lock().expect("lock").measures.push(c);
            if self.view.height_for_width {
                let width = if c.x[1].is_finite() {
                    c.x[1].max(20.0)
                } else {
                    200.0
                };
                let height = (4000.0 / width).ceil();
                return Measured::new(
                    Bounds::xy(20.0, height),
                    Bounds::xy(width, height),
                    Bounds::xy(width.max(400.0), height),
                );
            }
            Measured::new(self.view.min, self.view.preferred, self.view.max)
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _children: Children<'_>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            self.view.log.lock().expect("lock").layouts.push(bounds);
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for BoxLeafWidget {}

    impl WidgetRender for BoxLeafWidget {
        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            let tag = u32::try_from(self.view.key).expect("small test key").max(1);
            Draw {
                color: [Paint {
                    mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
                    texture: TextureSource::new(
                        TextureDescriptor::fixed([tag, 1], wgpu::TextureFormat::Rgba8Unorm),
                        |_| Ok(()),
                    ),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: None,
                    reads_backdrop: false,
                }]
                .into_iter()
                .collect(),
                mask: None,
            }
        }
    }

    struct MeasureProbe<V: View> {
        constraints: Constraints,
        child: V,
        measured_out: Arc<Mutex<Option<Measured>>>,
    }

    struct MeasureProbeWidget<V: View> {
        constraints: Constraints,
        measured_out: Arc<Mutex<Option<Measured>>>,
        _marker: std::marker::PhantomData<fn() -> V>,
    }

    impl<V: View> View for MeasureProbe<V> {
        type W = MeasureProbeWidget<V>;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let (widget, dirty) = if let Some(mut widget) = widget {
                widget.constraints = self.constraints;
                widget.measured_out = Arc::clone(&self.measured_out);
                (widget, Dirty::LAYOUT)
            } else {
                (
                    Box::new(MeasureProbeWidget::<V> {
                        constraints: self.constraints,
                        measured_out: Arc::clone(&self.measured_out),
                        _marker: std::marker::PhantomData,
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.child));
            (widget, dirty)
        }
    }

    impl<V: View> Widget for MeasureProbeWidget<V> {
        type V = MeasureProbe<V>;

        fn measure(
            &self,
            _c: Constraints,
            mut children: MeasureChildren<'_>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut result = None;
            children.for_each(|_, mut child| {
                result = Some(child.measure(self.constraints, ctx));
            });
            let measured = result.unwrap_or_default();
            *self.measured_out.lock().expect("lock") = Some(measured);
            measured
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let measured = child.measure(self.constraints, ctx);
                *self.measured_out.lock().expect("lock") = Some(measured);
                child.layout(
                    Position {
                        bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
            LayoutEffect::Unchanged
        }
    }

    impl<V: View> WidgetInput for MeasureProbeWidget<V> {}

    impl<V: View> WidgetRender for MeasureProbeWidget<V> {}

    fn run_layout_and_render(view: &impl View, bounds: Bounds) -> render_interface::Scene {
        let mut ui = StandaloneUi::new();
        let env = FrameEnv::default().with_viewport_size([bounds.x, bounds.y]);
        ui.update(view, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        ui.render(env).expect("render succeeds")
    }

    fn object_xy(scene: &render_interface::Scene, index: usize) -> (f32, f32, u64) {
        let obj = &scene.phases[0].objects[index];
        let TextureExtent::Fixed([tag, _]) = scene
            .resources
            .texture(obj.texture)
            .expect("texture registered in scene")
            .descriptor()
            .size
        else {
            panic!("expected fixed texture extent");
        };
        (obj.transform[(0, 3)], obj.transform[(1, 3)], u64::from(tag))
    }

    #[test]
    fn empty_grid_measures_zero_and_sanitizes_builders() {
        assert_eq!(TrackSize::px(-5.0), TrackSize::Fixed(0.0));
        assert_eq!(TrackSize::px(f32::NAN), TrackSize::Fixed(0.0));
        assert_eq!(TrackSize::fr(f32::INFINITY), TrackSize::Fraction(0.0));
        assert_eq!(GridItem::default().col_span, 1);
        assert_eq!(GridItem::default().row_span, 1);
        assert_eq!(GridItem::default().col_span(0).row_span(0), GridItem::default());

        let grid = Grid::fixed_columns(3).gap(-8.0).key(7).label("empty-grid");
        assert_eq!(View::key(&grid), Some(7));
        assert_eq!(View::label(&grid), Some("empty-grid"));

        let out = Arc::new(Mutex::new(None));
        let probe = MeasureProbe {
            constraints: Constraints::from_max_size([300.0, 200.0]),
            child: grid,
            measured_out: Arc::clone(&out),
        };
        let scene = run_layout_and_render(&probe, Bounds::xy(300.0, 200.0));
        assert_eq!(
            *out.lock().expect("lock"),
            Some(Measured::exact(Bounds::default()))
        );
        assert!(scene.phases[0].objects.is_empty());
    }

    #[test]
    fn fixed_columns_and_auto_overflow_rows_distribute_with_gaps() {
        let (a, log_a) = BoxLeaf::fixed(1, 20.0, 30.0);
        let (b, log_b) = BoxLeaf::fixed(2, 20.0, 50.0);
        let (c, log_c) = BoxLeaf::fixed(3, 20.0, 40.0);

        let grid = Grid::fixed_columns(2)
            .col_gap(10.0)
            .row_gap(8.0)
            .child(a)
            .child(b)
            .child(c);

        let out = Arc::new(Mutex::new(None));
        let probe = MeasureProbe {
            constraints: Constraints::new([0.0, 210.0], [0.0, 500.0], [0.0, 0.0]),
            child: grid,
            measured_out: Arc::clone(&out),
        };
        let scene = run_layout_and_render(&probe, Bounds::xy(210.0, 98.0));

        // Columns: (210 - 10) / 2 = 100 each.
        // Rows (Auto): row 0 = max(30, 50) = 50, row 1 = 40; total height = 50 + 8 + 40 = 98.
        // CRITICAL: preferred.y MUST stay 98.0, never inflate to incoming 500.0!
        let m = out.lock().expect("lock").expect("measured");
        assert_eq!(m.preferred, Bounds::xy(210.0, 98.0));
        assert_eq!(m.max.x, Constraints::UNBOUNDED);
        assert_eq!(m.max.y, 98.0);

        assert_eq!(log_a.lock().expect("lock").layouts, vec![Bounds::xy(100.0, 50.0)]);
        assert_eq!(log_b.lock().expect("lock").layouts, vec![Bounds::xy(100.0, 50.0)]);
        assert_eq!(log_c.lock().expect("lock").layouts, vec![Bounds::xy(100.0, 40.0)]);

        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 1), (110.0, 0.0, 2));
        assert_eq!(object_xy(&scene, 2), (0.0, 58.0, 3));
    }

    #[test]
    fn mixed_fixed_auto_fraction_under_finite_and_unbounded_constraints() {
        let (a, log_a) = BoxLeaf::fixed(1, 30.0, 20.0);
        let (b, log_b) = BoxLeaf::fixed(2, 60.0, 20.0);
        let (c, log_c) = BoxLeaf::fixed(3, 50.0, 20.0);
        let (d, log_d) = BoxLeaf::fixed(4, 120.0, 20.0);

        // Finite width 430, col_gap 10 (3 gaps = 30):
        // Fixed(80) + Auto(60) = 140 -> remaining 430 - 30 - 140 = 260 split 1fr:3fr -> 65, 195.
        let grid_fin = Grid::with_columns([
            TrackSize::px(80.0),
            TrackSize::Auto,
            TrackSize::fr(1.0),
            TrackSize::fr(3.0),
        ])
        .col_gap(10.0)
        .child(a.clone())
        .child(b.clone())
        .child(c.clone())
        .child(d.clone());

        let out_fin = Arc::new(Mutex::new(None));
        let _scene = run_layout_and_render(
            &MeasureProbe {
                constraints: Constraints::new([0.0, 430.0], [0.0, 200.0], [0.0, 0.0]),
                child: grid_fin,
                measured_out: Arc::clone(&out_fin),
            },
            Bounds::xy(430.0, 20.0),
        );
        let m_fin = out_fin.lock().expect("lock").expect("measured");
        assert_eq!(m_fin.preferred, Bounds::xy(430.0, 20.0));
        assert_eq!(log_a.lock().expect("lock").layouts, vec![Bounds::xy(80.0, 20.0)]);
        assert_eq!(log_b.lock().expect("lock").layouts, vec![Bounds::xy(60.0, 20.0)]);
        assert_eq!(log_c.lock().expect("lock").layouts, vec![Bounds::xy(65.0, 20.0)]);
        assert_eq!(log_d.lock().expect("lock").layouts, vec![Bounds::xy(195.0, 20.0)]);

        // Unbounded width: fr_unit = max(50/1, 120/3) = 50 -> fr tracks = 50, 150.
        // Total preferred width = 80 + 60 + 50 + 150 + 30 = 370.
        let grid_unb = Grid::with_columns([
            TrackSize::px(80.0),
            TrackSize::Auto,
            TrackSize::fr(1.0),
            TrackSize::fr(3.0),
        ])
        .col_gap(10.0)
        .child(a)
        .child(b)
        .child(c)
        .child(d);

        let out_unb = Arc::new(Mutex::new(None));
        let _ = run_layout_and_render(
            &MeasureProbe {
                constraints: Constraints::unbounded(),
                child: grid_unb,
                measured_out: Arc::clone(&out_unb),
            },
            Bounds::xy(370.0, 20.0),
        );
        let m_unb = out_unb.lock().expect("lock").expect("measured");
        assert_eq!(m_unb.preferred, Bounds::xy(370.0, 20.0));
    }

    #[test]
    fn auto_placement_skips_spanned_cells_and_clamps_col_span() {
        let (a, log_a) = BoxLeaf::fixed(1, 20.0, 20.0); // (0,0) row_span=2
        let (b, log_b) = BoxLeaf::fixed(2, 20.0, 30.0); // (0,1) 1x1
        let (c, log_c) = BoxLeaf::fixed(3, 20.0, 30.0); // (0,2) 1x1
        let (d, log_d) = BoxLeaf::fixed(4, 20.0, 40.0); // skips (1,0) -> (1,1) col_span=2
        let (e, log_e) = BoxLeaf::fixed(5, 20.0, 25.0); // col_span=99 clamped to 3 -> (2,0)

        let grid = Grid::fixed_columns(3)
            .col_gap(10.0)
            .row_gap(5.0)
            .child_with(a, GridItem::default().row_span(2))
            .child(b)
            .child(c)
            .child_with(d, GridItem::default().col_span(2))
            .child_with(e, GridItem::default().col_span(99));

        // Width = 320 -> 3 equal columns of 100 with 10px gaps.
        // Row 0 = 30, Row 1 = 40 (a spans 30 + 5 + 40 = 75), Row 2 = 25; total = 105.
        let scene = run_layout_and_render(&grid, Bounds::xy(320.0, 105.0));

        assert_eq!(log_a.lock().expect("lock").layouts, vec![Bounds::xy(100.0, 75.0)]);
        assert_eq!(log_b.lock().expect("lock").layouts, vec![Bounds::xy(100.0, 30.0)]);
        assert_eq!(log_c.lock().expect("lock").layouts, vec![Bounds::xy(100.0, 30.0)]);
        assert_eq!(log_d.lock().expect("lock").layouts, vec![Bounds::xy(210.0, 40.0)]);
        assert_eq!(log_e.lock().expect("lock").layouts, vec![Bounds::xy(320.0, 25.0)]);

        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 1), (110.0, 0.0, 2));
        assert_eq!(object_xy(&scene, 2), (220.0, 0.0, 3));
        assert_eq!(object_xy(&scene, 3), (110.0, 35.0, 4));
        assert_eq!(object_xy(&scene, 4), (0.0, 80.0, 5));
    }

    #[test]
    fn wrapped_text_child_gets_accurate_row_height_from_resolved_column_width() {
        let (wrap_leaf, log_w) = BoxLeaf::wrapping(1);
        let (fixed_leaf, _) = BoxLeaf::fixed(2, 50.0, 10.0);

        // 2 columns: [Auto(50 -> wait, wrap_leaf is in col 0 1fr, fixed_leaf in col 1 Fixed(100))]
        // Total width 210, gap 10 -> col 0 = 100 -> wrap_leaf area 4000 / 100 = 40px tall!
        let grid = Grid::with_columns([TrackSize::fr(1.0), TrackSize::px(100.0)])
            .col_gap(10.0)
            .child(wrap_leaf)
            .child(fixed_leaf);

        let out = Arc::new(Mutex::new(None));
        let _ = run_layout_and_render(
            &MeasureProbe {
                constraints: Constraints::new([0.0, 210.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
                child: grid,
                measured_out: Arc::clone(&out),
            },
            Bounds::xy(210.0, 40.0),
        );
        let m = out.lock().expect("lock").expect("measured");
        assert_eq!(m.preferred, Bounds::xy(210.0, 40.0));
        let log = log_w.lock().expect("lock");
        assert!(
            log.measures
                .iter()
                .any(|c| (c.x[0] - 100.0).abs() < 1e-3 && (c.x[1] - 100.0).abs() < 1e-3)
        );
        assert_eq!(log.layouts, vec![Bounds::xy(100.0, 40.0)]);
    }

    #[test]
    fn grid_inside_column_under_scroll_view_does_not_inflate_auto_row_heights() {
        let (a, log_a) = BoxLeaf::fixed(1, 50.0, 40.0);
        let (b, log_b) = BoxLeaf::fixed(2, 50.0, 60.0);
        let (footer, log_footer) = BoxLeaf::fixed(3, 100.0, 200.0);

        let grid = Grid::fixed_columns(2).gap(10.0).child(a).child(b);
        let scroll = ScrollView::new(
            column()
                .cross_align(CrossAlign::Stretch)
                .gap(12.0)
                .child(grid)
                .child(footer),
        );

        let scene = run_layout_and_render(&scroll, Bounds::xy(310.0, 150.0));

        // Grid row height is max(40, 60) = 60, NOT inflated to column's 272px available_main!
        assert_eq!(log_a.lock().expect("lock").layouts, vec![Bounds::xy(150.0, 60.0)]);
        assert_eq!(log_b.lock().expect("lock").layouts, vec![Bounds::xy(150.0, 60.0)]);
        assert_eq!(log_footer.lock().expect("lock").layouts, vec![Bounds::xy(310.0, 200.0)]);

        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 1), (160.0, 0.0, 2));
        assert_eq!(object_xy(&scene, 2), (0.0, 72.0, 3));
    }

    #[test]
    fn alignment_overrides_and_fractional_rows_position_children_accurately() {
        let (a, log_a) = BoxLeaf::fixed(1, 40.0, 20.0);
        let (b, log_b) = BoxLeaf::fixed(2, 40.0, 20.0);

        let grid = Grid::with_columns([TrackSize::px(100.0)])
            .rows([TrackSize::fr(1.0), TrackSize::fr(2.0)])
            .row_gap(10.0)
            .align_x(CrossAlign::Center)
            .align_y(CrossAlign::End)
            .child(a)
            .child_with(
                b,
                GridItem::default()
                    .align_x(CrossAlign::End)
                    .align_y(CrossAlign::Center),
            );

        // Height = 160, row_gap = 10 -> rows = 50, 100.
        // a (40x20) in 100x50 with Center/End -> x=30, y=30.
        // b (40x20) in 100x100 at y=60 with End/Center -> x=60, y=60+40=100.
        let scene = run_layout_and_render(&grid, Bounds::xy(100.0, 160.0));

        assert_eq!(log_a.lock().expect("lock").layouts, vec![Bounds::xy(40.0, 20.0)]);
        assert_eq!(log_b.lock().expect("lock").layouts, vec![Bounds::xy(40.0, 20.0)]);
        assert_eq!(object_xy(&scene, 0), (30.0, 30.0, 1));
        assert_eq!(object_xy(&scene, 1), (60.0, 100.0, 2));
    }
}
