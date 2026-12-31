//! Grid with shared column, row and optional depth tracks. Auto-placement
//! advances X, then Y, then Z. Paint order remains independent of depth.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use super::{LayoutChild, declare_children};
use crate::metrics::{
    AxisMeasured, ItemAlign, sanitize_limit, sanitize_measured, sanitize_non_negative,
};

const EPSILON: f32 = 1e-4;

/// Sizing specification for a track on any axis in [`Grid`].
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
    /// Number of depth tracks occupied by this child.
    pub depth_span: usize,
    /// Overrides the container's depth alignment.
    pub align_z: Option<ItemAlign>,
    /// Horizontal alignment override inside the spanned cell area (`None` inherits `Grid::align_x`).
    pub align_x: Option<ItemAlign>,
    /// Vertical alignment override inside the spanned cell area (`None` inherits `Grid::align_y`).
    pub align_y: Option<ItemAlign>,
}

impl Default for GridItem {
    fn default() -> Self {
        Self {
            col_span: 1,
            row_span: 1,
            depth_span: 1,
            align_z: None,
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

    /// Occupies consecutive depth tracks, adding implicit tracks if necessary.
    #[must_use]
    pub fn depth_span(mut self, span: usize) -> Self {
        self.depth_span = span.max(1);
        self
    }

    /// Overrides depth alignment within the spanned tracks.
    #[must_use]
    pub fn align_z(mut self, align: ItemAlign) -> Self {
        self.align_z = Some(align);
        self
    }

    /// Overrides the container's default horizontal cell alignment for this child.
    #[must_use]
    pub fn align_x(mut self, align: ItemAlign) -> Self {
        self.align_x = Some(align);
        self
    }

    /// Overrides the container's default vertical cell alignment for this child.
    #[must_use]
    pub fn align_y(mut self, align: ItemAlign) -> Self {
        self.align_y = Some(align);
        self
    }
}

/// Auto-places children across columns, skipping occupied cells. The default
/// grid adds Auto rows indefinitely and gives each cell the full available depth.
/// Use [`Self::depths`] to wrap rows onto additional planes.
pub struct Grid {
    settings: GridWidget,
    children: Vec<LayoutChild<GridItem>>,
    key: Option<u64>,
    label: Option<String>,
}

impl Default for Grid {
    fn default() -> Self {
        Self::new()
    }
}

impl Grid {
    /// Creates an empty [`Grid`] stretching X and Y and aligning Z to the front.
    #[must_use]
    pub fn new() -> Self {
        Self {
            settings: GridWidget {
                columns: Vec::new(),
                rows: Vec::new(),
                depths: None,
                depth_gap: 0.,
                align_z: ItemAlign::Start,
                col_gap: 0.0,
                row_gap: 0.0,
                align_x: ItemAlign::Stretch,
                align_y: ItemAlign::Stretch,
            },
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
        self.settings.columns = cols.into().into_iter().map(TrackSize::sanitized).collect();
        self
    }

    /// Sets the explicit row track template; overflow children append [`TrackSize::Auto`] rows.
    #[must_use]
    pub fn rows(mut self, rows: impl Into<Vec<TrackSize>>) -> Self {
        self.settings.rows = rows.into().into_iter().map(TrackSize::sanitized).collect();
        self
    }

    /// Enables depth wrapping. An empty template uses Auto tracks.
    /// Explicit rows are retained. Additional rows wrap when their natural
    /// heights exceed the available height. Unbounded height never wraps.
    /// At finite layout height, positive fractional rows consume the remaining
    /// height, so extra rows can move to another plane after unbounded measurement.
    #[must_use]
    pub fn depths(mut self, tracks: impl Into<Vec<TrackSize>>) -> Self {
        self.settings.depths = Some(
            tracks
                .into()
                .into_iter()
                .map(TrackSize::sanitized)
                .collect(),
        );
        self
    }

    /// Sets the gap between consecutive depth tracks.
    #[must_use]
    pub fn depth_gap(mut self, gap: f32) -> Self {
        self.settings.depth_gap = sanitize_non_negative(gap);
        self
    }

    /// Aligns children inside the depth of their cell. Defaults to Start.
    #[must_use]
    pub fn align_z(mut self, align: ItemAlign) -> Self {
        self.settings.align_z = align;
        self
    }

    /// Sets the horizontal gap between adjacent columns (sanitized non-negative).
    #[must_use]
    pub fn col_gap(mut self, gap: f32) -> Self {
        self.settings.col_gap = sanitize_non_negative(gap);
        self
    }

    /// Sets the vertical gap between adjacent rows (sanitized non-negative).
    #[must_use]
    pub fn row_gap(mut self, gap: f32) -> Self {
        self.settings.row_gap = sanitize_non_negative(gap);
        self
    }

    /// Sets column, row and depth gaps uniformly (sanitized non-negative).
    #[must_use]
    pub fn gap(mut self, gap: f32) -> Self {
        let g = sanitize_non_negative(gap);
        self.settings.col_gap = g;
        self.settings.row_gap = g;
        self.settings.depth_gap = g;
        self
    }

    /// Sets default horizontal cell alignment (default [`ItemAlign::Stretch`]).
    #[must_use]
    pub fn align_x(mut self, align: ItemAlign) -> Self {
        self.settings.align_x = align;
        self
    }

    /// Sets default vertical cell alignment (default [`ItemAlign::Stretch`]).
    #[must_use]
    pub fn align_y(mut self, align: ItemAlign) -> Self {
        self.settings.align_y = align;
        self
    }

    /// Appends a child with default [`GridItem`] (`1x1x1`, inheriting container alignment).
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
        self.children.push(LayoutChild::new(view, item, z_index));
        self
    }

    view_builders!(key, label);
}

impl View for Grid {
    type W = GridWidget;
    type ChildData = GridItem;

    view_metadata!();

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, GridItem>,
    ) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = match widget {
            None => (Box::new(self.settings.clone()), Dirty::empty()),
            Some(w) if *w == self.settings => (w, Dirty::empty()),
            Some(mut w) => {
                w.as_mut().clone_from(&self.settings);
                (w, Dirty::LAYOUT)
            }
        };
        declare_children(ctx, &self.children);
        (widget, dirty)
    }
}

#[derive(Clone, PartialEq)]
pub struct GridWidget {
    columns: Vec<TrackSize>,
    rows: Vec<TrackSize>,
    depths: Option<Vec<TrackSize>>,
    depth_gap: f32,
    align_z: ItemAlign,
    col_gap: f32,
    row_gap: f32,
    align_x: ItemAlign,
    align_y: ItemAlign,
}

#[derive(Clone, Copy)]
struct Placement {
    col: usize,
    row: usize,
    col_span: usize,
    row_span: usize,
    eff_align_x: ItemAlign,
    eff_align_y: ItemAlign,
    depth: usize,
    depth_span: usize,
    eff_align_z: ItemAlign,
}

#[derive(Clone, Copy)]
struct SpanReq {
    start: usize,
    span: usize,
    size: f32,
}

struct GridCell {
    placement: Placement,
    constraints: Constraints,
    measured: Option<Measured>,
}

impl GridCell {
    fn measure(&mut self, measure: impl FnOnce(Constraints) -> Measured) {
        self.measured.get_or_insert_with(|| {
            let raw = measure(self.constraints);
            sanitize_measured(raw.min, raw.preferred, raw.max)
        });
    }

    fn size(&self) -> Measured {
        self.measured.expect("all grid cells measured")
    }
}

struct ResolvedGrid {
    cells: Vec<GridCell>,
    col_tracks: Vec<TrackSize>,
    row_tracks: Vec<TrackSize>,
    col_widths: Vec<f32>,
    row_heights: Vec<f32>,
    depth_tracks: Vec<TrackSize>,
    thicknesses: Vec<f32>,
}

fn column_requests(cells: &[GridCell], size: impl Fn(Measured) -> f32) -> Vec<SpanReq> {
    cells
        .iter()
        .map(|cell| SpanReq {
            start: cell.placement.col,
            span: cell.placement.col_span,
            size: size(cell.size()),
        })
        .collect()
}

fn row_requests(cells: &[GridCell], size: impl Fn(Measured) -> f32) -> Vec<SpanReq> {
    cells
        .iter()
        .map(|cell| SpanReq {
            start: cell.placement.row,
            span: cell.placement.row_span,
            size: size(cell.size()),
        })
        .collect()
}

fn depth_requests(cells: &[GridCell], size: impl Fn(Measured) -> f32) -> Vec<SpanReq> {
    cells
        .iter()
        .map(|cell| SpanReq {
            start: cell.placement.depth,
            span: cell.placement.depth_span,
            size: size(cell.size()),
        })
        .collect()
}

fn effective_col_tracks(columns: &[TrackSize]) -> Vec<TrackSize> {
    if columns.is_empty() {
        vec![TrackSize::Auto]
    } else {
        columns.iter().copied().map(TrackSize::sanitized).collect()
    }
}

fn effective_tracks(template: &[TrackSize], count: usize) -> Vec<TrackSize> {
    let mut tracks = template.to_vec();
    tracks.resize(count, TrackSize::Auto);
    tracks
}

// A single forward cursor skips occupied volumes without backfilling holes.
// Allocate rows only as visited, even for an unbounded plane.
fn place_items(
    items: &[GridItem],
    cols: usize,
    grid: &GridWidget,
    row_limit: usize,
) -> (Vec<Placement>, usize, usize) {
    let mut occupied: Vec<Vec<Vec<bool>>> = Vec::new();
    let mut placements = Vec::with_capacity(items.len());
    let (mut x, mut y, mut z) = (0, 0, 0);
    let mut row_count = grid.rows.len();
    for item in items {
        let w = item.col_span.clamp(1, cols);
        let h = item.row_span.max(1);
        let d = item.depth_span.max(1);
        debug_assert!(h <= row_limit);
        loop {
            if x + w > cols {
                x = 0;
                y += 1;
            }
            if y + h > row_limit {
                x = 0;
                y = 0;
                z += 1;
            }
            while occupied.len() < z + d {
                occupied.push(Vec::new());
            }
            let planes = &mut occupied[z..z + d];
            let free = planes.iter().all(|plane| {
                plane
                    .iter()
                    .skip(y)
                    .take(h)
                    .all(|row| !row[x..x + w].contains(&true))
            });
            if free {
                for plane in planes {
                    while plane.len() < y + h {
                        plane.push(vec![false; cols]);
                    }
                    for row in &mut plane[y..y + h] {
                        row[x..x + w].fill(true);
                    }
                }
                break;
            }
            x += 1;
        }
        row_count = row_count.max(y + h);
        placements.push(Placement {
            col: x,
            row: y,
            depth: z,
            col_span: w,
            row_span: h,
            depth_span: d,
            eff_align_x: item.align_x.unwrap_or(grid.align_x),
            eff_align_y: item.align_y.unwrap_or(grid.align_y),
            eff_align_z: item.align_z.unwrap_or(grid.align_z),
        });
        x += w;
    }
    (placements, row_count, occupied.len())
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

fn cell_axis_constraint(size: f32, align: ItemAlign) -> [f32; 2] {
    if align == ItemAlign::Stretch {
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

fn align_offset(align: ItemAlign, cell: f32, child: f32) -> f32 {
    match align {
        ItemAlign::Start | ItemAlign::Stretch => 0.0,
        ItemAlign::Center => (cell - child) * 0.5,
        ItemAlign::End => cell - child,
    }
}

impl GridWidget {
    // A probe with unrestricted rows gives the natural row heights after
    // resolving width. Freeze the break once; later planes share all XY tracks.
    fn resolve(
        &self,
        children: &mut MeasureChildren<'_, GridItem>,
        x_limit: f32,
        y_limit: f32,
        z: [f32; 2],
        ctx: &mut Context<'_>,
    ) -> Option<ResolvedGrid> {
        let count = children.len();
        if count == 0 {
            return None;
        }
        let mut items = Vec::with_capacity(count);
        children.for_each(|&item, _| items.push(item));
        let c = Constraints::new([0., x_limit], [0., y_limit], z);
        let mut grid = self.resolve_xy(children, &items, c, usize::MAX, ctx);
        if !grid.depth_tracks.is_empty() && y_limit.is_finite() {
            let capacity = self.rows_per_plane(&items, &grid.row_heights, y_limit);
            if capacity < grid.row_heights.len() {
                grid = self.resolve_xy(children, &items, c, capacity, ctx);
            }
        }
        // Even an undivided depth can depend on the resolved fractional row
        // height (for example, a child with a YZ aspect ratio).
        if !grid.depth_tracks.is_empty()
            || (z[1] > 0. && span_has_positive_fraction(&self.rows, 0, self.rows.len()))
        {
            self.resolve_depth(&mut grid, children, sanitize_limit(c.max_z()), ctx);
        }
        Some(grid)
    }

    fn rows_per_plane(&self, items: &[GridItem], heights: &[f32], y_limit: f32) -> usize {
        // Declared rows must fit as a set, even if they overflow. Positive
        // fractions already claim all remaining room in a finite plane.
        let mut capacity = self.rows.len().max(1);
        if !self
            .rows
            .iter()
            .any(|t| matches!(t, TrackSize::Fraction(w) if *w > 0.))
        {
            let mut used = 0.;
            for (i, &h) in heights.iter().enumerate() {
                used += h + if i == 0 { 0. } else { self.row_gap };
                if used > y_limit + EPSILON {
                    break;
                }
                capacity = capacity.max(i + 1);
            }
        }
        // Never split a spanning cell over a plane boundary.
        capacity.max(items.iter().map(|item| item.row_span).max().unwrap_or(1))
    }

    fn resolve_xy(
        &self,
        children: &mut MeasureChildren<'_, GridItem>,
        items: &[GridItem],
        c: Constraints,
        row_limit: usize,
        ctx: &mut Context,
    ) -> ResolvedGrid {
        let x_limit = c.max_x();
        let y_limit = c.max_y();
        let col_tracks = effective_col_tracks(&self.columns);
        let (placements, row_count, planes) = place_items(items, col_tracks.len(), self, row_limit);
        let row_tracks = effective_tracks(&self.rows, row_count);
        let depth_tracks = match &self.depths {
            None if planes == 1 => Vec::new(),
            tracks => {
                let template = tracks.as_deref().unwrap_or_default();
                effective_tracks(template, planes.max(template.len()))
            }
        };
        let depth_limit = sanitize_limit(c.max_z());
        let total_col_gap = self.col_gap * col_tracks.len().saturating_sub(1) as f32;
        let total_row_gap = self.row_gap * row_count.saturating_sub(1) as f32;

        // Fixed columns and bounded fractional columns need no intrinsic pass.
        let known_widths = (!needs_pass1_for_columns(&col_tracks, x_limit))
            .then(|| resolve_tracks(&col_tracks, self.col_gap, x_limit, &[]));
        let intrinsic_limit = if x_limit.is_finite() {
            (x_limit - total_col_gap).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let mut cells: Vec<_> = placements
            .into_iter()
            .map(|p| {
                let width = match &known_widths {
                    Some(widths) => Some(span_size(widths, p.col, p.col_span, self.col_gap)),
                    None => span_fixed_size(&col_tracks, p.col, p.col_span, self.col_gap),
                };
                let x = width.map_or([0.0, intrinsic_limit], |w| {
                    cell_axis_constraint(w, p.eff_align_x)
                });
                let y =
                    initial_row_constraint(&row_tracks, p, self.row_gap, y_limit, total_row_gap);
                let z = if depth_tracks.is_empty() {
                    c.z
                } else if let Some(d) =
                    span_fixed_size(&depth_tracks, p.depth, p.depth_span, self.depth_gap)
                {
                    cell_axis_constraint(d, p.eff_align_z)
                } else if span_has_positive_fraction(&depth_tracks, p.depth, p.depth_span) {
                    [0., depth_limit]
                } else {
                    [0., Constraints::UNBOUNDED]
                };
                GridCell {
                    placement: p,
                    constraints: Constraints::new(x, y, z),
                    measured: None,
                }
            })
            .collect();
        let mut measure = |cells: &mut [GridCell]| {
            let mut cells = cells.iter_mut();
            children.for_each(|_, mut child| {
                cells
                    .next()
                    .expect("one cell per child")
                    .measure(|c| child.measure(c, ctx));
            });
        };
        measure(&mut cells);

        let col_widths = known_widths.unwrap_or_else(|| {
            let requests = column_requests(&cells, |m| m.preferred.x);
            let widths = resolve_tracks(&col_tracks, self.col_gap, x_limit, &requests);
            // Wrapping and aspect ratios can change the row height. Remeasure
            // only the cells whose resolved width changed.
            for cell in &mut cells {
                let p = cell.placement;
                let width = span_size(&widths, p.col, p.col_span, self.col_gap);
                let x = cell_axis_constraint(width, p.eff_align_x);
                if !ranges_approx_eq(x, cell.constraints.x) {
                    cell.constraints.x = x;
                    cell.measured = None;
                }
            }
            measure(&mut cells);
            widths
        });
        let row_heights = resolve_tracks(
            &row_tracks,
            self.row_gap,
            y_limit,
            &row_requests(&cells, |m| m.preferred.y),
        );
        ResolvedGrid {
            cells,
            depth_tracks,
            thicknesses: Vec::new(),
            col_tracks,
            row_tracks,
            col_widths,
            row_heights,
        }
    }

    // Refine changed row constraints only after the final placement. Depth
    // never triggers another placement pass, even for coupled aspect ratios.
    fn resolve_depth(
        &self,
        grid: &mut ResolvedGrid,
        children: &mut MeasureChildren<'_, GridItem>,
        limit: f32,
        ctx: &mut Context,
    ) {
        let mut cells = grid.cells.iter_mut();
        children.for_each(|_, mut child| {
            let cell = cells.next().expect("one cell per child");
            let p = cell.placement;
            let h = span_size(&grid.row_heights, p.row, p.row_span, self.row_gap);
            let y = cell_axis_constraint(h, p.eff_align_y);
            if !ranges_approx_eq(y, cell.constraints.y) {
                cell.constraints.y = y;
                let raw = child.measure(cell.constraints, ctx);
                cell.measured = Some(sanitize_measured(raw.min, raw.preferred, raw.max));
            }
        });
        if !grid.depth_tracks.is_empty() {
            grid.thicknesses = resolve_tracks(
                &grid.depth_tracks,
                self.depth_gap,
                limit,
                &depth_requests(&grid.cells, |m| m.preferred.z),
            );
        }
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
        let x_limit = sanitize_limit(constraints.x[1]);
        let y_limit = sanitize_limit(constraints.y[1]);
        let Some(ResolvedGrid {
            cells,
            col_tracks,
            row_tracks,
            col_widths,
            row_heights,
            depth_tracks,
            thicknesses,
        }) = self.resolve(&mut children, x_limit, y_limit, constraints.z, ctx)
        else {
            return Measured::exact(Bounds::default());
        };

        let x_min = resolve_axis_min(
            &col_tracks,
            self.col_gap,
            &column_requests(&cells, |m| m.min.x),
        );
        let x_pref = col_widths.iter().sum::<f32>()
            + self.col_gap * col_tracks.len().saturating_sub(1) as f32;
        let x_max = resolve_axis_max(
            &col_tracks,
            self.col_gap,
            &column_requests(&cells, |m| m.max.x),
        );
        let y_min = resolve_axis_min(
            &row_tracks,
            self.row_gap,
            &row_requests(&cells, |m| m.min.y),
        );
        let y_pref = row_heights.iter().sum::<f32>()
            + self.row_gap * row_tracks.len().saturating_sub(1) as f32;
        let y_max = resolve_axis_max(
            &row_tracks,
            self.row_gap,
            &row_requests(&cells, |m| m.max.y),
        );

        let x = AxisMeasured::sanitized(x_min, x_pref, x_max);
        let y = AxisMeasured::sanitized(y_min, y_pref, y_max);
        let z = if depth_tracks.is_empty() {
            // An implicit, undivided depth reports natural thickness, even
            // though the assigned depth is entirely available to each child.
            let mut m = Measured::default();
            for cell in &cells {
                m = m.overlay(cell.size());
            }
            AxisMeasured::sanitized(m.min.z, m.preferred.z, m.max.z)
        } else {
            AxisMeasured::sanitized(
                resolve_axis_min(
                    &depth_tracks,
                    self.depth_gap,
                    &depth_requests(&cells, |m| m.min.z),
                ),
                thicknesses.iter().sum::<f32>() + self.depth_gap * (thicknesses.len() - 1) as f32,
                resolve_axis_max(
                    &depth_tracks,
                    self.depth_gap,
                    &depth_requests(&cells, |m| m.max.z),
                ),
            )
        };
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
        let bound_w = sanitize_non_negative(bounds.x);
        let bound_h = sanitize_non_negative(bounds.y);
        let bound_z = sanitize_non_negative(bounds.z);
        let z_range = [0.0, bound_z];

        let Some(ResolvedGrid {
            cells,
            row_tracks,
            col_widths,
            row_heights,
            thicknesses,
            ..
        }) = self.resolve(children.as_measure(), bound_w, bound_h, z_range, ctx)
        else {
            return LayoutEffect::Unchanged;
        };

        let col_offsets = track_offsets(&col_widths, self.col_gap);
        let row_offsets = track_offsets(&row_heights, self.row_gap);
        let depth_offsets = track_offsets(&thicknesses, self.depth_gap);

        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            let cell = &cells[idx];
            idx += 1;
            let p = cell.placement;
            let cell_w = span_size(&col_widths, p.col, p.col_span, self.col_gap);
            let cell_h = span_size(&row_heights, p.row, p.row_span, self.row_gap);

            let cell_d = if thicknesses.is_empty() {
                bound_z
            } else {
                span_size(&thicknesses, p.depth, p.depth_span, self.depth_gap)
            };
            let next_z = cell_axis_constraint(cell_d, p.eff_align_z);
            let mut offer = cell.constraints;
            if p.eff_align_y != ItemAlign::Stretch
                && span_has_positive_fraction(&row_tracks, p.row, p.row_span)
            {
                offer.y = [0., cell_h];
            }
            offer.z = next_z;
            let final_m = if !ranges_approx_eq(offer.y, cell.constraints.y)
                || !ranges_approx_eq(offer.z, cell.constraints.z)
            {
                let raw = child.measure(offer, ctx);
                sanitize_measured(raw.min, raw.preferred, raw.max)
            } else {
                cell.size()
            };

            let child_w = if p.eff_align_x == ItemAlign::Stretch {
                cell_w
            } else {
                final_m.preferred.x
            };
            let child_h = if p.eff_align_y == ItemAlign::Stretch {
                cell_h
            } else {
                final_m.preferred.y
            };
            let child_z = if p.eff_align_z == ItemAlign::Stretch {
                cell_d
            } else {
                final_m.preferred.z
            };
            let oz = depth_offsets.get(p.depth).copied().unwrap_or_default()
                + align_offset(p.eff_align_z, cell_d, child_z);

            let ox = col_offsets[p.col] + align_offset(p.eff_align_x, cell_w, child_w);
            let oy = row_offsets[p.row] + align_offset(p.eff_align_y, cell_h, child_h);

            child.layout(
                Position {
                    bounds: Bounds::new(child_w, child_h, child_z),
                    affine: Matrix4::new_translation(&Vector3::new(ox, oy, oz)),
                },
                ctx,
            );
        });

        LayoutEffect::Unchanged
    }
}

impl WidgetInput for GridWidget {}

impl WidgetRender for GridWidget {
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }
}

#[cfg(test)]
mod tests {
    use crate::test_support::{BoxLeaf, measure_and_render, object_xy, run_layout_and_render};

    use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
    use matcha_better_tree::widget::View;

    use super::*;
    use crate::function::ScrollView;
    use crate::layout::column;
    use crate::metrics::CrossAlign;

    fn solid(id: u64, w: f32, h: f32, d: f32) -> BoxLeaf {
        let s = Bounds::new(w, h, d);
        BoxLeaf::ranged(id, s, s, s).0
    }

    #[test]
    fn auto_rows_wrap_at_finite_height_and_share_tracks_between_planes() {
        let make = || Grid::with_columns([TrackSize::Auto; 2])
            .depths([]).depth_gap(3.).row_gap(2.)
            .child(solid(1, 10., 10., 2.)).child(solid(2, 10., 10., 4.))
            .child(solid(3, 10., 10., 2.)).child(solid(4, 10., 10., 2.))
            .child(solid(5, 20., 10., 7.)).child(solid(6, 10., 10., 3.));
        let bounds = Bounds::new(30., 22., 14.);
        let (m, s) = measure_and_render(make(), Constraints::from_max_bounds(bounds), bounds);
        assert_eq!(m.preferred, bounds);
        assert_eq!(object_xy(&s, 1), (20., 0., 2));
        assert_eq!(object_xy(&s, 3), (20., 12., 4));
        assert_eq!(object_xy(&s, 5), (20., 0., 6));
        assert_eq!(s.phases[0].objects[5].transform[(2, 3)], 7.);
        let (m, s) = measure_and_render(make(), Constraints::unbounded(), Bounds::new(30., 34., 30.));
        assert_eq!(m.preferred, Bounds::new(30., 34., 7.));
        assert_eq!(object_xy(&s, 5), (20., 24., 6));
        assert_eq!(s.phases[0].objects[5].transform[(2, 3)], 0.);
    }

    #[test]
    fn depth_span_reserves_cells_and_includes_gaps_in_stretch() {
        let (a, log) = BoxLeaf::fixed(1, 10., 10.);
        let view = Grid::fixed_columns(2)
            .rows([TrackSize::fr(1.)])
            .depths([TrackSize::px(8.), TrackSize::fr(1.)])
            .depth_gap(2.)
            .align_z(CrossAlign::Center)
            .child_with(a, GridItem::default().depth_span(2).align_z(CrossAlign::Stretch))
            .child(solid(2, 10., 10., 4.))
            .child_with(solid(3, 10., 10., 6.), GridItem::default().align_z(CrossAlign::End));
        let bounds = Bounds::new(80., 30., 24.);
        let (m, s) = measure_and_render(view, Constraints::from_max_bounds(bounds), bounds);
        assert_eq!(m.preferred, bounds);
        assert_eq!(log.lock().unwrap().layouts[0].z, 24.);
        assert_eq!(s.phases[0].objects[1].transform[(2, 3)], 2.);
        assert_eq!(object_xy(&s, 2), (40., 0., 3));
        assert_eq!(s.phases[0].objects[2].transform[(2, 3)], 18.);
    }

    #[test]
    fn undivided_depth_uses_resolved_fractional_row_heights() {
        let view = Grid::fixed_columns(1)
            .rows([TrackSize::fr(1.); 2])
            .child(crate::layout::AspectRatio::yz(1., 1., solid(1, 10., 10., 10.)));
        let bounds = Bounds::new(10., 100., 100.);
        let (m, scene) = measure_and_render(view, Constraints::from_max_bounds(bounds), bounds);
        assert_eq!(m.preferred.z, 50.);
        assert_eq!(scene.phases[0].objects[0].transform[(2, 3)], 0.);
    }

    #[test]
    fn undivided_depth_preserves_intrinsic_size_and_does_not_wrap() {
        let size = Bounds::new(10., 10., 5.);
        let (a, log) = BoxLeaf::ranged(1, size, size, size);
        let view = Grid::fixed_columns(1).child(a).child(solid(2, 10., 10., 2.));
        let bounds = Bounds::new(10., 10., 40.);
        let (m, s) = measure_and_render(view, Constraints::from_max_bounds(bounds), bounds);
        assert_eq!(m.preferred, Bounds::new(10., 20., 5.));
        assert_eq!(log.lock().unwrap().layouts[0], size);
        assert_eq!(object_xy(&s, 1), (0., 10., 2));
        assert_eq!(s.phases[0].objects[1].transform[(2, 3)], 0.);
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

        let (measured, scene) = measure_and_render(
            grid,
            Constraints::from_max_size([300.0, 200.0]),
            Bounds::xy(300.0, 200.0),
        );
        assert_eq!(measured, Measured::exact(Bounds::default()));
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

        let (m, scene) = measure_and_render(
            grid,
            Constraints::new([0.0, 210.0], [0.0, 500.0], [0.0, 0.0]),
            Bounds::xy(210.0, 98.0),
        );

        // Columns: (210 - 10) / 2 = 100 each.
        // Rows (Auto): row 0 = max(30, 50) = 50, row 1 = 40; total height = 50 + 8 + 40 = 98.
        // CRITICAL: preferred.y MUST stay 98.0, never inflate to incoming 500.0!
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

        let (m_fin, _) = measure_and_render(
            grid_fin,
            Constraints::new([0.0, 430.0], [0.0, 200.0], [0.0, 0.0]),
            Bounds::xy(430.0, 20.0),
        );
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

        let (m_unb, _) =
            measure_and_render(grid_unb, Constraints::unbounded(), Bounds::xy(370.0, 20.0));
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
        let (wrap_leaf, log_w) = BoxLeaf::wrapping_with_expanding_max(1, 200.0);
        let (fixed_leaf, _) = BoxLeaf::fixed(2, 50.0, 10.0);

        // 2 columns: [Auto(50 -> wait, wrap_leaf is in col 0 1fr, fixed_leaf in col 1 Fixed(100))]
        // Total width 210, gap 10 -> col 0 = 100 -> wrap_leaf area 4000 / 100 = 40px tall!
        let grid = Grid::with_columns([TrackSize::fr(1.0), TrackSize::px(100.0)])
            .col_gap(10.0)
            .child(wrap_leaf)
            .child(fixed_leaf);

        let (m, _) = measure_and_render(
            grid,
            Constraints::new([0.0, 210.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
            Bounds::xy(210.0, 40.0),
        );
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
