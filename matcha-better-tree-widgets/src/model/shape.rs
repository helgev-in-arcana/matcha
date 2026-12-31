//! Two-dimensional geometric shapes, pure CPU triangle tessellation, and
//! [`ShapeStyle`] visual definitions.
//!
//! All shapes tessellate directly to non-overlapping triangle meshes on the CPU
//! (`non_overlapping = true`) and reuse [`render_interface::unit_quad`] for
//! solid-filled rectangles, avoiding custom WGSL shaders and per-frame shader
//! coupling while keeping hit-testing and clipping mathematically aligned with
//! rendered geometry.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Extent};
use matcha_better_tree::widget::{Mask, MouseRay, Paint};
use nalgebra::{Matrix4, Vector3};
use render_interface::{MeshSource, Vertex, unit_quad};

use crate::metrics::has_positive_xy;
use crate::metrics::sanitize_non_negative;

use super::color::{Color, sanitize_unit};
use super::paint::{Border, Brush, LinearGradient};
use super::resources::{
    gradient_lut_texture, mesh_from_triangles, rect_mask, solid_mask_source, solid_texture,
};
use super::visual::{PaintSink, Visual};

/// Per-corner radii for a rounded rectangle, stored in clockwise order starting
/// from the top-left corner.
///
/// Every stored radius is sanitized to a finite non-negative value.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CornerRadius {
    top_left: f32,
    top_right: f32,
    bottom_right: f32,
    bottom_left: f32,
}

impl CornerRadius {
    /// Zero radius on all four corners.
    pub const ZERO: Self = Self {
        top_left: 0.0,
        top_right: 0.0,
        bottom_right: 0.0,
        bottom_left: 0.0,
    };

    /// Creates a [`CornerRadius`] with the same sanitized radius on all four corners.
    #[must_use]
    pub fn all(radius: f32) -> Self {
        let r = sanitize_non_negative(radius);
        Self {
            top_left: r,
            top_right: r,
            bottom_right: r,
            bottom_left: r,
        }
    }

    /// Creates a [`CornerRadius`] with individual corner radii in clockwise order.
    #[must_use]
    pub fn new(top_left: f32, top_right: f32, bottom_right: f32, bottom_left: f32) -> Self {
        Self {
            top_left: sanitize_non_negative(top_left),
            top_right: sanitize_non_negative(top_right),
            bottom_right: sanitize_non_negative(bottom_right),
            bottom_left: sanitize_non_negative(bottom_left),
        }
    }

    /// Returns the top-left corner radius.
    #[must_use]
    pub const fn top_left(self) -> f32 {
        self.top_left
    }

    /// Returns the top-right corner radius.
    #[must_use]
    pub const fn top_right(self) -> f32 {
        self.top_right
    }

    /// Returns the bottom-right corner radius.
    #[must_use]
    pub const fn bottom_right(self) -> f32 {
        self.bottom_right
    }

    /// Returns the bottom-left corner radius.
    #[must_use]
    pub const fn bottom_left(self) -> f32 {
        self.bottom_left
    }

    /// Returns `true` when all four corners have zero radius.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.top_left <= 0.0
            && self.top_right <= 0.0
            && self.bottom_right <= 0.0
            && self.bottom_left <= 0.0
    }

    /// Scales all four radii proportionally so adjacent corners never overlap,
    /// following CSS Backgrounds and Borders Level 3 §5.5.
    ///
    /// Returns [`CornerRadius::ZERO`] if `width` or `height` is non-positive or
    /// non-finite.
    #[must_use]
    pub fn clamped(self, width: f32, height: f32) -> Self {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Self::ZERO;
        }

        let w = f64::from(width);
        let h = f64::from(height);
        let tl = f64::from(sanitize_non_negative(self.top_left));
        let tr = f64::from(sanitize_non_negative(self.top_right));
        let br = f64::from(sanitize_non_negative(self.bottom_right));
        let bl = f64::from(sanitize_non_negative(self.bottom_left));

        let mut factor = 1.0_f64;
        if tl + tr > 0.0 {
            factor = factor.min(w / (tl + tr));
        }
        if bl + br > 0.0 {
            factor = factor.min(w / (bl + br));
        }
        if tl + bl > 0.0 {
            factor = factor.min(h / (tl + bl));
        }
        if tr + br > 0.0 {
            factor = factor.min(h / (tr + br));
        }

        let mut top_left = sanitize_non_negative((tl * factor) as f32);
        let mut top_right = sanitize_non_negative((tr * factor) as f32);
        let mut bottom_right = sanitize_non_negative((br * factor) as f32);
        let mut bottom_left = sanitize_non_negative((bl * factor) as f32);

        // Guard against f64 -> f32 rounding overshooting an edge sum by 1-2 ULPs,
        // which would reverse straight edge segments and break non-overlapping fans.
        clamp_edge_pair(&mut top_left, &mut top_right, width);
        clamp_edge_pair(&mut bottom_left, &mut bottom_right, width);
        clamp_edge_pair(&mut top_left, &mut bottom_left, height);
        clamp_edge_pair(&mut top_right, &mut bottom_right, height);

        Self {
            top_left,
            top_right,
            bottom_right,
            bottom_left,
        }
    }
}

fn clamp_edge_pair(a: &mut f32, b: &mut f32, edge: f32) {
    while (*a > edge - *b || *b > edge - *a) && (*a > 0.0 || *b > 0.0) {
        if *a >= *b {
            *a = a.next_down().max(0.0);
        } else {
            *b = b.next_down().max(0.0);
        }
    }
}

/// Parametric 2D shape evaluated within a widget's local `[0, bounds.x] x [0, bounds.y]`
/// bounding box.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Shape2D {
    /// Axis-aligned rectangle filling the full bounding box.
    #[default]
    Rect,
    /// Axis-aligned rectangle with per-corner circular arcs.
    RoundedRect(CornerRadius),
    /// Circle inscribed inside the bounding box, centered at `(w / 2, h / 2)`
    /// with radius `min(w, h) / 2`.
    Circle,
    /// Axis-aligned ellipse inscribed inside the bounding box.
    Ellipse,
}

impl Shape2D {
    /// Convenience constructor for [`Shape2D::RoundedRect`] with uniform corner radius.
    #[must_use]
    pub fn rounded(radius: f32) -> Self {
        Self::RoundedRect(CornerRadius::all(radius))
    }

    /// Tests whether a widget-local 2D `point` lies inside or on the boundary
    /// of this shape within `bounds`.
    #[must_use]
    pub fn contains_point(&self, bounds: Bounds, point: [f32; 2]) -> bool {
        if !has_positive_xy(bounds) {
            return false;
        }
        let [x, y] = point;
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        let (w, h) = (bounds.x, bounds.y);
        if !(0.0..=w).contains(&x) || !(0.0..=h).contains(&y) {
            return false;
        }

        match *self {
            Self::Rect => true,
            Self::RoundedRect(radii) => {
                let r = radii.clamped(w, h);
                let tl = r.top_left();
                if tl > 0.0 && x < tl && y < tl {
                    let dx = x - tl;
                    let dy = y - tl;
                    if dx * dx + dy * dy > tl * tl {
                        return false;
                    }
                }
                let tr = r.top_right();
                if tr > 0.0 && x > w - tr && y < tr {
                    let dx = x - (w - tr);
                    let dy = y - tr;
                    if dx * dx + dy * dy > tr * tr {
                        return false;
                    }
                }
                let br = r.bottom_right();
                if br > 0.0 && x > w - br && y > h - br {
                    let dx = x - (w - br);
                    let dy = y - (h - br);
                    if dx * dx + dy * dy > br * br {
                        return false;
                    }
                }
                let bl = r.bottom_left();
                if bl > 0.0 && x < bl && y > h - bl {
                    let dx = x - bl;
                    let dy = y - (h - bl);
                    if dx * dx + dy * dy > bl * bl {
                        return false;
                    }
                }
                true
            }
            Self::Circle => {
                let cx = w * 0.5;
                let cy = h * 0.5;
                let r = 0.5 * w.min(h);
                let dx = x - cx;
                let dy = y - cy;
                dx * dx + dy * dy <= r * r
            }
            Self::Ellipse => {
                let rx = w * 0.5;
                let ry = h * 0.5;
                if rx <= 0.0 || ry <= 0.0 {
                    return false;
                }
                let nx = (x - rx) / rx;
                let ny = (y - ry) / ry;
                nx * nx + ny * ny <= 1.0
            }
        }
    }

    /// Builds a clip [`Mask`] matching this shape inside `bounds`, or `None`
    /// when `bounds` has non-positive or non-finite XY extent.
    pub(crate) fn clip_mask(&self, bounds: Bounds) -> Option<Mask> {
        if !has_positive_xy(bounds) {
            return None;
        }
        match *self {
            Self::Rect => rect_mask(bounds),
            Self::RoundedRect(r) if r.clamped(bounds.x, bounds.y).is_zero() => rect_mask(bounds),
            Self::RoundedRect(_) | Self::Circle | Self::Ellipse => {
                let tess = self.tessellate_fill(bounds, &UvMapper::Solid)?;
                let mesh = mesh_from_triangles(tess.vertices, tess.indices, Some(tess.bounds), true)?;
                Some(Mask {
                    mesh,
                    mask: solid_mask_source(),
                    transform: Matrix4::identity(),
                })
            }
        }
    }

    fn fill_mesh_and_transform(
        &self,
        bounds: Bounds,
        uv: &UvMapper,
    ) -> Option<(MeshSource, Matrix4<f32>)> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let is_plain_rect = match *self {
            Self::Rect => true,
            Self::RoundedRect(r) => r.clamped(bounds.x, bounds.y).is_zero(),
            Self::Circle | Self::Ellipse => false,
        };
        if is_plain_rect && matches!(uv, UvMapper::Solid) {
            let transform = Matrix4::new_nonuniform_scaling(&Vector3::new(bounds.x, bounds.y, 1.0));
            return Some((unit_quad(), transform));
        }

        let tess = self.tessellate_fill(bounds, uv)?;
        let mesh = mesh_from_triangles(tess.vertices, tess.indices, Some(tess.bounds), true)?;
        Some((mesh, Matrix4::identity()))
    }

    fn border_mesh_and_transform(
        &self,
        bounds: Bounds,
        border_width: f32,
    ) -> Option<(MeshSource, Matrix4<f32>)> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let (w, h) = (bounds.x, bounds.y);
        let half_min = 0.5 * w.min(h);
        let bw = sanitize_non_negative(border_width).min(half_min);
        if bw <= 0.0 {
            return None;
        }
        if bw >= half_min || w - 2.0 * bw <= 0.0 || h - 2.0 * bw <= 0.0 {
            return self.fill_mesh_and_transform(bounds, &UvMapper::Solid);
        }

        let tess = self.tessellate_border(bounds, bw)?;
        let mesh = mesh_from_triangles(tess.vertices, tess.indices, Some(tess.bounds), true)?;
        Some((mesh, Matrix4::identity()))
    }

    fn tessellate_fill(&self, bounds: Bounds, uv: &UvMapper) -> Option<TessellatedMesh> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let (w, h) = (bounds.x, bounds.y);
        match *self {
            Self::Rect => Some(tessellate_rect_fill(w, h, uv)),
            Self::RoundedRect(radii) => {
                let clamped = radii.clamped(w, h);
                if clamped.is_zero() {
                    Some(tessellate_rect_fill(w, h, uv))
                } else {
                    tessellate_rounded_rect_fill(w, h, clamped, uv)
                }
            }
            Self::Circle => tessellate_circle_fill(w, h, uv),
            Self::Ellipse => tessellate_ellipse_fill(w, h, uv),
        }
    }

    fn tessellate_border(&self, bounds: Bounds, border_width: f32) -> Option<TessellatedMesh> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let (w, h) = (bounds.x, bounds.y);
        let half_min = 0.5 * w.min(h);
        let bw = sanitize_non_negative(border_width).min(half_min);
        if bw <= 0.0 {
            return None;
        }
        if bw >= half_min || w - 2.0 * bw <= 0.0 || h - 2.0 * bw <= 0.0 {
            return self.tessellate_fill(bounds, &UvMapper::Solid);
        }

        match *self {
            Self::Rect => Some(tessellate_rect_border(w, h, bw)),
            Self::RoundedRect(radii) => {
                let clamped = radii.clamped(w, h);
                if clamped.is_zero() {
                    Some(tessellate_rect_border(w, h, bw))
                } else {
                    tessellate_rounded_rect_border(w, h, clamped, bw)
                }
            }
            Self::Circle => tessellate_circle_border(w, h, bw),
            Self::Ellipse => tessellate_ellipse_border(w, h, bw),
        }
    }
}

/// Visual styling descriptor combining a [`Shape2D`] with an optional fill
/// [`Brush`], an optional inner [`Border`], and an overall opacity.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeStyle {
    shape: Shape2D,
    fill: Option<Brush>,
    border: Option<Border>,
    opacity: f32,
}

impl Default for ShapeStyle {
    fn default() -> Self {
        Self::rect()
    }
}

impl ShapeStyle {
    /// Creates an unstyled [`ShapeStyle`] for the given `shape` with opacity `1.0`.
    #[must_use]
    pub const fn new(shape: Shape2D) -> Self {
        Self {
            shape,
            fill: None,
            border: None,
            opacity: 1.0,
        }
    }

    /// Creates a rectangular [`ShapeStyle`].
    #[must_use]
    pub const fn rect() -> Self {
        Self::new(Shape2D::Rect)
    }

    /// Creates a rounded-rectangle [`ShapeStyle`] with uniform corner `radius`.
    #[must_use]
    pub fn rounded(radius: f32) -> Self {
        Self::new(Shape2D::rounded(radius))
    }

    /// Creates a rounded-rectangle [`ShapeStyle`] with per-corner `radii`.
    #[must_use]
    pub const fn rounded_corners(radii: CornerRadius) -> Self {
        Self::new(Shape2D::RoundedRect(radii))
    }

    /// Creates an inscribed-circle [`ShapeStyle`].
    #[must_use]
    pub const fn circle() -> Self {
        Self::new(Shape2D::Circle)
    }

    /// Creates an inscribed-ellipse [`ShapeStyle`].
    #[must_use]
    pub const fn ellipse() -> Self {
        Self::new(Shape2D::Ellipse)
    }

    /// Sets the fill [`Brush`] (accepting [`Color`] or [`LinearGradient`]).
    #[must_use]
    pub fn fill(mut self, brush: impl Into<Brush>) -> Self {
        self.fill = Some(brush.into());
        self
    }

    /// Sets the inner [`Border`].
    #[must_use]
    pub const fn border(mut self, border: Border) -> Self {
        self.border = Some(border);
        self
    }

    /// Shorthand for setting an inner [`Border`] with `width` and `color`.
    #[must_use]
    pub fn stroke(mut self, width: f32, color: Color) -> Self {
        self.border = Some(Border::new(width, color));
        self
    }

    /// Sets the per-paint opacity multiplier applied to emitted fill and border draws,
    /// clamped to `[0.0, 1.0]`.
    ///
    /// Matches [`render_interface::Object::opacity`]: this scales each emitted paint
    /// independently rather than compositing fill and border as an isolated offscreen group.
    #[must_use]
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = sanitize_unit(opacity);
        self
    }

    /// Returns the underlying [`Shape2D`].
    #[must_use]
    pub const fn shape(&self) -> Shape2D {
        self.shape
    }

    /// Returns the configured fill [`Brush`], if any.
    #[must_use]
    pub fn fill_brush(&self) -> Option<&Brush> {
        self.fill.as_ref()
    }

    /// Returns the configured inner [`Border`], if any.
    #[must_use]
    pub const fn border_style(&self) -> Option<Border> {
        self.border
    }

    /// Returns the sanitized opacity in `[0.0, 1.0]`.
    #[must_use]
    pub const fn opacity_value(&self) -> f32 {
        self.opacity
    }
}

impl Visual for ShapeStyle {
    fn hit_bounds(&self, bounds: Bounds) -> Extent {
        Extent::xy(bounds)
    }

    fn paint_bounds(&self, bounds: Bounds) -> Extent {
        Extent::xy(bounds)
    }

    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
        if !has_positive_xy(bounds) || self.opacity <= 0.0 {
            return;
        }

        if let Some(brush) = &self.fill
            && !brush.is_transparent()
        {
            let fill_draw = match brush {
                Brush::Solid(color) => self
                    .shape
                    .fill_mesh_and_transform(bounds, &UvMapper::Solid)
                    .map(|(mesh, transform)| (mesh, transform, solid_texture(*color, ctx))),
                Brush::LinearGradient(gradient) => {
                    let uv = UvMapper::linear_gradient(gradient, bounds);
                    self.shape
                        .fill_mesh_and_transform(bounds, &uv)
                        .map(|(mesh, transform)| {
                            (mesh, transform, gradient_lut_texture(gradient, ctx))
                        })
                }
            };

            if let Some((mesh, transform, texture)) = fill_draw {
                sink.push(Paint {
                    mesh,
                    texture,
                    transform,
                    opacity: self.opacity,
                    mask: None,
                    render_mode: Default::default(),
                    reads_backdrop: false,
                });
            }
        }

        if let Some(border) = self.border
            && border.is_visible()
            && let Some((mesh, transform)) = self
                .shape
                .border_mesh_and_transform(bounds, border.width())
        {
            sink.push(Paint {
                mesh,
                texture: solid_texture(border.color(), ctx),
                transform,
                opacity: self.opacity,
                mask: None,
                render_mode: Default::default(),
                reads_backdrop: false,
            });
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<f32> {
        if bounds.z.is_nan() || bounds.z < 0.0 {
            return None;
        }
        ray.hit_xy(|pt| self.shape.contains_point(bounds, pt))
    }

    fn clip_mask(&self, bounds: Bounds, _ctx: &mut Context<'_>) -> Option<Mask> {
        self.shape.clip_mask(bounds)
    }
}

// ---------------------------------------------------------------------------
// Pure CPU triangle tessellation helpers
// ---------------------------------------------------------------------------

struct TessellatedMesh {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    bounds: [[f32; 3]; 2],
}

enum UvMapper {
    Solid,
    LinearGradient {
        p0: [f32; 2],
        dir: [f32; 2],
        len_sq: f32,
    },
}

impl UvMapper {
    fn linear_gradient(gradient: &LinearGradient, bounds: Bounds) -> Self {
        let start = gradient.start();
        let end = gradient.end();
        let p0 = [start[0] * bounds.x, start[1] * bounds.y];
        let p1 = [end[0] * bounds.x, end[1] * bounds.y];
        let dir = [p1[0] - p0[0], p1[1] - p0[1]];
        let len_sq = dir[0] * dir[0] + dir[1] * dir[1];
        Self::LinearGradient { p0, dir, len_sq }
    }

    fn uv(&self, point: [f32; 2]) -> [f32; 2] {
        match *self {
            Self::Solid => [0.5, 0.5],
            Self::LinearGradient { p0, dir, len_sq } => {
                let t = if len_sq <= 1e-12 || !len_sq.is_finite() {
                    0.0
                } else {
                    ((point[0] - p0[0]) * dir[0] + (point[1] - p0[1]) * dir[1]) / len_sq
                };
                let t = if t.is_finite() { t } else { 0.0 };
                // Unclamped texel-center mapping for the 256x1 LUT; fragment
                // sampling clamps to the LUT extent while linear vertex
                // interpolation preserves exact diagonal gradients.
                [(0.5 + 255.0 * t) / 256.0, 0.5]
            }
        }
    }
}

fn make_vertex(point: [f32; 2], uv: &UvMapper) -> Vertex {
    Vertex {
        position: [point[0], point[1], 0.0],
        uv: uv.uv(point),
    }
}

fn arc_segments(radius: f32) -> usize {
    let r = sanitize_non_negative(radius);
    ((r * 0.5).sqrt().ceil() as usize).clamp(4, 32)
}

fn dedup_eps_sq(w: f32, h: f32) -> f32 {
    let eps = 1e-5_f32.min(w.min(h) * 1e-4);
    eps * eps
}

fn points_distinct(a: [f32; 2], b: [f32; 2], eps_sq: f32) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy > eps_sq
}

/// Twice the signed area of triangle `(a, b, c)` in Y-down coordinates
/// (positive for clockwise winding).
fn signed_area2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn tessellate_rect_fill(w: f32, h: f32, uv: &UvMapper) -> TessellatedMesh {
    let vertices = vec![
        make_vertex([0.0, 0.0], uv),
        make_vertex([w, 0.0], uv),
        make_vertex([w, h], uv),
        make_vertex([0.0, h], uv),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    TessellatedMesh {
        vertices,
        indices,
        bounds: [[0.0, 0.0, 0.0], [w, h, 0.0]],
    }
}

fn push_quarter_arc(
    out: &mut Vec<[f32; 2]>,
    center: [f32; 2],
    radius: f32,
    start_angle: f32,
    start_pt: [f32; 2],
    end_pt: [f32; 2],
    corner_pt: [f32; 2],
) {
    if radius <= 0.0 {
        out.push(corner_pt);
        return;
    }
    let seg = arc_segments(radius);
    for i in 0..=seg {
        let pt = if i == 0 {
            start_pt
        } else if i == seg {
            end_pt
        } else {
            let angle = start_angle + FRAC_PI_2 * (i as f32 / seg as f32);
            let (sin, cos) = angle.sin_cos();
            [center[0] + radius * cos, center[1] + radius * sin]
        };
        out.push(pt);
    }
}

fn tessellate_rounded_rect_fill(
    w: f32,
    h: f32,
    radii: CornerRadius,
    uv: &UvMapper,
) -> Option<TessellatedMesh> {
    let tl = radii.top_left();
    let tr = radii.top_right();
    let br = radii.bottom_right();
    let bl = radii.bottom_left();

    let mut raw = Vec::with_capacity(64);
    push_quarter_arc(&mut raw, [tl, tl], tl, PI, [0.0, tl], [tl, 0.0], [0.0, 0.0]);
    push_quarter_arc(
        &mut raw,
        [w - tr, tr],
        tr,
        1.5 * PI,
        [w - tr, 0.0],
        [w, tr],
        [w, 0.0],
    );
    push_quarter_arc(
        &mut raw,
        [w - br, h - br],
        br,
        0.0,
        [w, h - br],
        [w - br, h],
        [w, h],
    );
    push_quarter_arc(
        &mut raw,
        [bl, h - bl],
        bl,
        FRAC_PI_2,
        [bl, h],
        [0.0, h - bl],
        [0.0, h],
    );

    let eps_sq = dedup_eps_sq(w, h);
    let mut perimeter: Vec<[f32; 2]> = Vec::with_capacity(raw.len());
    for pt in raw {
        if perimeter
            .last()
            .is_none_or(|&prev| points_distinct(prev, pt, eps_sq))
        {
            perimeter.push(pt);
        }
    }
    while perimeter.len() > 1 {
        let first = perimeter[0];
        if let Some(&last) = perimeter.last()
            && !points_distinct(first, last, eps_sq)
        {
            perimeter.pop();
        } else {
            break;
        }
    }

    tessellate_convex_fan([w * 0.5, h * 0.5], &perimeter, [[0.0, 0.0, 0.0], [w, h, 0.0]], uv)
}

fn tessellate_circle_fill(w: f32, h: f32, uv: &UvMapper) -> Option<TessellatedMesh> {
    let cx = w * 0.5;
    let cy = h * 0.5;
    let r = 0.5 * w.min(h);
    if r <= 0.0 {
        return None;
    }
    let count = arc_segments(r) * 4;
    let mut perimeter = Vec::with_capacity(count);
    for i in 0..count {
        let angle = TAU * (i as f32 / count as f32);
        let (sin, cos) = angle.sin_cos();
        perimeter.push([cx + r * cos, cy + r * sin]);
    }
    tessellate_convex_fan(
        [cx, cy],
        &perimeter,
        [[cx - r, cy - r, 0.0], [cx + r, cy + r, 0.0]],
        uv,
    )
}

fn tessellate_ellipse_fill(w: f32, h: f32, uv: &UvMapper) -> Option<TessellatedMesh> {
    let cx = w * 0.5;
    let cy = h * 0.5;
    let rx = w * 0.5;
    let ry = h * 0.5;
    if rx <= 0.0 || ry <= 0.0 {
        return None;
    }
    let count = arc_segments(rx.max(ry)) * 4;
    let mut perimeter = Vec::with_capacity(count);
    for i in 0..count {
        let angle = TAU * (i as f32 / count as f32);
        let (sin, cos) = angle.sin_cos();
        perimeter.push([cx + rx * cos, cy + ry * sin]);
    }
    tessellate_convex_fan([cx, cy], &perimeter, [[0.0, 0.0, 0.0], [w, h, 0.0]], uv)
}

fn tessellate_convex_fan(
    center: [f32; 2],
    perimeter: &[[f32; 2]],
    bounds: [[f32; 3]; 2],
    uv: &UvMapper,
) -> Option<TessellatedMesh> {
    let n = perimeter.len();
    if n < 3 {
        return None;
    }
    let mut vertices = Vec::with_capacity(n + 1);
    vertices.push(make_vertex(center, uv));
    for &pt in perimeter {
        vertices.push(make_vertex(pt, uv));
    }

    let mut indices = Vec::with_capacity(n * 3);
    for i in 0..n {
        let next = (i + 1) % n;
        let a = perimeter[i];
        let b = perimeter[next];
        if signed_area2(center, a, b) > 0.0 {
            let Ok(v1) = u32::try_from(i + 1) else {
                return None;
            };
            let Ok(v2) = u32::try_from(next + 1) else {
                return None;
            };
            indices.extend_from_slice(&[0, v1, v2]);
        }
    }

    if indices.is_empty() {
        return None;
    }
    Some(TessellatedMesh {
        vertices,
        indices,
        bounds,
    })
}

fn tessellate_rect_border(w: f32, h: f32, bw: f32) -> TessellatedMesh {
    let uv = UvMapper::Solid;
    let vertices = vec![
        make_vertex([0.0, 0.0], &uv),
        make_vertex([w, 0.0], &uv),
        make_vertex([w, h], &uv),
        make_vertex([0.0, h], &uv),
        make_vertex([bw, bw], &uv),
        make_vertex([w - bw, bw], &uv),
        make_vertex([w - bw, h - bw], &uv),
        make_vertex([bw, h - bw], &uv),
    ];
    let indices = vec![
        0, 1, 5, 0, 5, 4, // top
        1, 2, 6, 1, 6, 5, // right
        2, 3, 7, 2, 7, 6, // bottom
        3, 0, 4, 3, 4, 7, // left
    ];
    TessellatedMesh {
        vertices,
        indices,
        bounds: [[0.0, 0.0, 0.0], [w, h, 0.0]],
    }
}

#[derive(Clone, Copy)]
struct CornerRingSpec {
    outer_r: f32,
    inner_r: f32,
    outer_center: [f32; 2],
    inner_center: [f32; 2],
    start_angle: f32,
    outer_start: [f32; 2],
    outer_end: [f32; 2],
    outer_corner: [f32; 2],
    inner_start: [f32; 2],
    inner_end: [f32; 2],
    inner_corner: [f32; 2],
}

fn push_corner_border_pairs(out: &mut Vec<([f32; 2], [f32; 2])>, spec: CornerRingSpec) {
    if spec.outer_r <= 0.0 {
        out.push((spec.outer_corner, spec.inner_corner));
        return;
    }

    let seg = arc_segments(spec.outer_r);
    for i in 0..=seg {
        let outer_pt = if i == 0 {
            spec.outer_start
        } else if i == seg {
            spec.outer_end
        } else {
            let angle = spec.start_angle + FRAC_PI_2 * (i as f32 / seg as f32);
            let (sin, cos) = angle.sin_cos();
            [
                spec.outer_center[0] + spec.outer_r * cos,
                spec.outer_center[1] + spec.outer_r * sin,
            ]
        };

        let inner_pt = if spec.inner_r <= 0.0 {
            spec.inner_corner
        } else if i == 0 {
            spec.inner_start
        } else if i == seg {
            spec.inner_end
        } else {
            let angle = spec.start_angle + FRAC_PI_2 * (i as f32 / seg as f32);
            let (sin, cos) = angle.sin_cos();
            [
                spec.inner_center[0] + spec.inner_r * cos,
                spec.inner_center[1] + spec.inner_r * sin,
            ]
        };

        out.push((outer_pt, inner_pt));
    }
}

fn tessellate_rounded_rect_border(
    w: f32,
    h: f32,
    outer_radii: CornerRadius,
    bw: f32,
) -> Option<TessellatedMesh> {
    let iw = w - 2.0 * bw;
    let ih = h - 2.0 * bw;
    if iw <= 0.0 || ih <= 0.0 {
        return tessellate_rounded_rect_fill(w, h, outer_radii, &UvMapper::Solid);
    }

    let inner_radii = CornerRadius::new(
        outer_radii.top_left() - bw,
        outer_radii.top_right() - bw,
        outer_radii.bottom_right() - bw,
        outer_radii.bottom_left() - bw,
    )
    .clamped(iw, ih);

    let (tl, tr, br, bl) = (
        outer_radii.top_left(),
        outer_radii.top_right(),
        outer_radii.bottom_right(),
        outer_radii.bottom_left(),
    );
    let (itl, itr, ibr, ibl) = (
        inner_radii.top_left(),
        inner_radii.top_right(),
        inner_radii.bottom_right(),
        inner_radii.bottom_left(),
    );

    let corners = [
        CornerRingSpec {
            outer_r: tl,
            inner_r: itl,
            outer_center: [tl, tl],
            inner_center: [bw + itl, bw + itl],
            start_angle: PI,
            outer_start: [0.0, tl],
            outer_end: [tl, 0.0],
            outer_corner: [0.0, 0.0],
            inner_start: [bw, bw + itl],
            inner_end: [bw + itl, bw],
            inner_corner: [bw, bw],
        },
        CornerRingSpec {
            outer_r: tr,
            inner_r: itr,
            outer_center: [w - tr, tr],
            inner_center: [w - bw - itr, bw + itr],
            start_angle: 1.5 * PI,
            outer_start: [w - tr, 0.0],
            outer_end: [w, tr],
            outer_corner: [w, 0.0],
            inner_start: [w - bw - itr, bw],
            inner_end: [w - bw, bw + itr],
            inner_corner: [w - bw, bw],
        },
        CornerRingSpec {
            outer_r: br,
            inner_r: ibr,
            outer_center: [w - br, h - br],
            inner_center: [w - bw - ibr, h - bw - ibr],
            start_angle: 0.0,
            outer_start: [w, h - br],
            outer_end: [w - br, h],
            outer_corner: [w, h],
            inner_start: [w - bw, h - bw - ibr],
            inner_end: [w - bw - ibr, h - bw],
            inner_corner: [w - bw, h - bw],
        },
        CornerRingSpec {
            outer_r: bl,
            inner_r: ibl,
            outer_center: [bl, h - bl],
            inner_center: [bw + ibl, h - bw - ibl],
            start_angle: FRAC_PI_2,
            outer_start: [bl, h],
            outer_end: [0.0, h - bl],
            outer_corner: [0.0, h],
            inner_start: [bw + ibl, h - bw],
            inner_end: [bw, h - bw - ibl],
            inner_corner: [bw, h - bw],
        },
    ];

    let mut pairs = Vec::with_capacity(64);
    for spec in corners {
        push_corner_border_pairs(&mut pairs, spec);
    }

    let eps_sq = dedup_eps_sq(w, h);
    let uv = UvMapper::Solid;
    let mut vertices: Vec<Vertex> = Vec::with_capacity(pairs.len() * 2);
    let mut outer_indices: Vec<u32> = Vec::with_capacity(pairs.len());
    let mut inner_indices: Vec<u32> = Vec::with_capacity(pairs.len());

    for (outer_pt, inner_pt) in pairs {
        let o_idx = push_ring_vertex(&mut vertices, &outer_indices, outer_pt, eps_sq, &uv)?;
        let i_idx = push_ring_vertex(&mut vertices, &inner_indices, inner_pt, eps_sq, &uv)?;
        if let (Some(&prev_o), Some(&prev_i)) = (outer_indices.last(), inner_indices.last())
            && prev_o == o_idx
            && prev_i == i_idx
        {
            continue;
        }
        outer_indices.push(o_idx);
        inner_indices.push(i_idx);
    }

    let count = outer_indices.len();
    if count < 2 {
        return None;
    }

    let mut indices = Vec::with_capacity(count * 6);
    for i in 0..count {
        let next = (i + 1) % count;
        let o0 = outer_indices[i];
        let o1 = outer_indices[next];
        let i0 = inner_indices[i];
        let i1 = inner_indices[next];

        push_valid_triangle(&mut indices, &vertices, o0, o1, i1, eps_sq);
        push_valid_triangle(&mut indices, &vertices, o0, i1, i0, eps_sq);
    }

    if indices.is_empty() {
        return None;
    }
    Some(TessellatedMesh {
        vertices,
        indices,
        bounds: [[0.0, 0.0, 0.0], [w, h, 0.0]],
    })
}

fn push_ring_vertex(
    vertices: &mut Vec<Vertex>,
    ring: &[u32],
    pt: [f32; 2],
    eps_sq: f32,
    uv: &UvMapper,
) -> Option<u32> {
    if let Some(&prev_idx) = ring.last() {
        let pos = vertices[prev_idx as usize].position;
        if !points_distinct([pos[0], pos[1]], pt, eps_sq) {
            return Some(prev_idx);
        }
    }
    if let Some(&first_idx) = ring.first() {
        let pos = vertices[first_idx as usize].position;
        if !points_distinct([pos[0], pos[1]], pt, eps_sq) {
            return Some(first_idx);
        }
    }
    let idx = u32::try_from(vertices.len()).ok()?;
    vertices.push(make_vertex(pt, uv));
    Some(idx)
}

fn push_valid_triangle(
    indices: &mut Vec<u32>,
    vertices: &[Vertex],
    a: u32,
    b: u32,
    c: u32,
    eps_sq: f32,
) {
    if a == b || b == c || a == c {
        return;
    }
    let pa = vertices[a as usize].position;
    let pb = vertices[b as usize].position;
    let pc = vertices[c as usize].position;
    let p0 = [pa[0], pa[1]];
    let p1 = [pb[0], pb[1]];
    let p2 = [pc[0], pc[1]];
    if points_distinct(p0, p1, eps_sq)
        && points_distinct(p1, p2, eps_sq)
        && points_distinct(p2, p0, eps_sq)
        && signed_area2(p0, p1, p2) > 0.0
    {
        indices.extend_from_slice(&[a, b, c]);
    }
}

fn tessellate_circle_border(w: f32, h: f32, bw: f32) -> Option<TessellatedMesh> {
    let cx = w * 0.5;
    let cy = h * 0.5;
    let r_outer = 0.5 * w.min(h);
    let r_inner = r_outer - bw;
    if r_outer <= 0.0 || r_inner <= 0.0 {
        return tessellate_circle_fill(w, h, &UvMapper::Solid);
    }
    let count = arc_segments(r_outer) * 4;
    tessellate_concentric_ring(
        [cx, cy],
        [r_outer, r_outer],
        [r_inner, r_inner],
        count,
        [[cx - r_outer, cy - r_outer, 0.0], [cx + r_outer, cy + r_outer, 0.0]],
    )
}

fn tessellate_ellipse_border(w: f32, h: f32, bw: f32) -> Option<TessellatedMesh> {
    let cx = w * 0.5;
    let cy = h * 0.5;
    let rx = w * 0.5;
    let ry = h * 0.5;
    let irx = rx - bw;
    let iry = ry - bw;
    if rx <= 0.0 || ry <= 0.0 || irx <= 0.0 || iry <= 0.0 {
        return tessellate_ellipse_fill(w, h, &UvMapper::Solid);
    }
    let count = arc_segments(rx.max(ry)) * 4;
    tessellate_concentric_ring(
        [cx, cy],
        [rx, ry],
        [irx, iry],
        count,
        [[0.0, 0.0, 0.0], [w, h, 0.0]],
    )
}

fn tessellate_concentric_ring(
    center: [f32; 2],
    outer_radii: [f32; 2],
    inner_radii: [f32; 2],
    count: usize,
    bounds: [[f32; 3]; 2],
) -> Option<TessellatedMesh> {
    if count < 3 {
        return None;
    }
    let uv = UvMapper::Solid;
    let mut vertices = Vec::with_capacity(count * 2);
    for i in 0..count {
        let angle = TAU * (i as f32 / count as f32);
        let (sin, cos) = angle.sin_cos();
        vertices.push(make_vertex(
            [center[0] + outer_radii[0] * cos, center[1] + outer_radii[1] * sin],
            &uv,
        ));
        vertices.push(make_vertex(
            [center[0] + inner_radii[0] * cos, center[1] + inner_radii[1] * sin],
            &uv,
        ));
    }

    let mut indices = Vec::with_capacity(count * 6);
    for i in 0..count {
        let next = (i + 1) % count;
        let o0 = u32::try_from(i * 2).ok()?;
        let i0 = u32::try_from(i * 2 + 1).ok()?;
        let o1 = u32::try_from(next * 2).ok()?;
        let i1 = u32::try_from(next * 2 + 1).ok()?;
        indices.extend_from_slice(&[o0, o1, i1, o0, i1, i0]);
    }

    Some(TessellatedMesh {
        vertices,
        indices,
        bounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::paint::ColorStop;

    fn assert_valid_tessellation(mesh: &TessellatedMesh, label: &str) {
        assert!(!mesh.vertices.is_empty(), "{label}: empty vertices");
        assert!(!mesh.indices.is_empty(), "{label}: empty indices");
        assert_eq!(
            mesh.indices.len() % 3,
            0,
            "{label}: index count not multiple of 3"
        );
        let v_count = u32::try_from(mesh.vertices.len()).expect("vertex count fits u32");
        for (idx, v) in mesh.vertices.iter().enumerate() {
            assert!(
                v.position.iter().all(|c| c.is_finite()),
                "{label}: non-finite position at vertex {idx}: {:?}",
                v.position
            );
            assert!(
                v.uv.iter().all(|c| c.is_finite()),
                "{label}: non-finite uv at vertex {idx}: {:?}",
                v.uv
            );
        }
        for (tri_i, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            for &vi in tri {
                assert!(
                    vi < v_count,
                    "{label}: out-of-bounds index {vi} >= {v_count} in triangle {tri_i}"
                );
            }
            let p0 = mesh.vertices[tri[0] as usize].position;
            let p1 = mesh.vertices[tri[1] as usize].position;
            let p2 = mesh.vertices[tri[2] as usize].position;
            let area2 = signed_area2([p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]);
            assert!(
                area2 > 0.0,
                "{label}: degenerate or inverted triangle {tri_i} (area2={area2}) [{p0:?}, {p1:?}, {p2:?}]"
            );
        }
    }

    fn assert_approx(actual: f32, expected: f32, tol: f32) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected} (+/- {tol}), got {actual}"
        );
    }

    #[test]
    fn corner_radius_clamped_follows_css_proportional_scaling_and_sanitizes() {
        // Non-overflowing radii stay unchanged.
        let fit = CornerRadius::new(10.0, 20.0, 15.0, 5.0);
        assert_eq!(fit.clamped(100.0, 80.0), fit);

        // Horizontal sum overflow: top = 60 + 40 = 100 > width 50 -> factor = 0.5.
        let horiz = CornerRadius::new(60.0, 40.0, 20.0, 10.0).clamped(50.0, 200.0);
        assert_approx(horiz.top_left(), 30.0, 1e-5);
        assert_approx(horiz.top_right(), 20.0, 1e-5);
        assert_approx(horiz.bottom_right(), 10.0, 1e-5);
        assert_approx(horiz.bottom_left(), 5.0, 1e-5);

        // Vertical sum constrains tighter than horizontal: left = 80 + 20 = 100, h = 25 -> factor = 0.25.
        let vert = CornerRadius::new(80.0, 10.0, 10.0, 20.0).clamped(100.0, 25.0);
        assert_approx(vert.top_left(), 20.0, 1e-5);
        assert_approx(vert.top_right(), 2.5, 1e-5);
        assert_approx(vert.bottom_right(), 2.5, 1e-5);
        assert_approx(vert.bottom_left(), 5.0, 1e-5);

        // Uniform huge radius becomes a capsule/circle.
        let pill = CornerRadius::all(999.0).clamped(100.0, 40.0);
        assert_approx(pill.top_left(), 20.0, 1e-5);
        assert_approx(pill.top_right(), 20.0, 1e-5);
        assert_approx(pill.bottom_right(), 20.0, 1e-5);
        assert_approx(pill.bottom_left(), 20.0, 1e-5);

        // Extreme f32::MAX radii clamp cleanly without NaN or Inf.
        let extreme = CornerRadius::all(f32::MAX).clamped(100.0, 40.0);
        assert_approx(extreme.top_left(), 20.0, 1e-4);

        // Invalid dimensions return all zeros.
        let r = CornerRadius::all(12.0);
        assert_eq!(r.clamped(0.0, 50.0), CornerRadius::ZERO);
        assert_eq!(r.clamped(50.0, 0.0), CornerRadius::ZERO);
        assert_eq!(r.clamped(-10.0, 50.0), CornerRadius::ZERO);
        assert_eq!(r.clamped(f32::NAN, 50.0), CornerRadius::ZERO);
        assert_eq!(r.clamped(50.0, f32::INFINITY), CornerRadius::ZERO);
        assert_eq!(r.clamped(f32::NEG_INFINITY, 50.0), CornerRadius::ZERO);

        // Negative / NaN / Inf corner radii sanitize to 0.
        let bad = CornerRadius::new(-5.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        assert!(bad.is_zero());
        assert_eq!(bad, CornerRadius::ZERO);
    }

    #[test]
    fn contains_point_covers_all_four_shapes_and_edge_cases() {
        let bounds = Bounds::xy(100.0, 60.0);

        // Rect
        assert!(Shape2D::Rect.contains_point(bounds, [0.0, 0.0]));
        assert!(Shape2D::Rect.contains_point(bounds, [100.0, 60.0]));
        assert!(Shape2D::Rect.contains_point(bounds, [50.0, 30.0]));
        assert!(!Shape2D::Rect.contains_point(bounds, [-0.1, 30.0]));
        assert!(!Shape2D::Rect.contains_point(bounds, [100.1, 30.0]));
        assert!(!Shape2D::Rect.contains_point(bounds, [50.0, -0.1]));
        assert!(!Shape2D::Rect.contains_point(bounds, [50.0, 60.1]));

        // RoundedRect with asymmetric corners
        let rr = Shape2D::RoundedRect(CornerRadius::new(20.0, 0.0, 10.0, 15.0));
        assert!(!rr.contains_point(bounds, [0.0, 0.0])); // cut by top-left arc
        assert!(rr.contains_point(bounds, [20.0, 0.0])); // tangent on top edge
        assert!(rr.contains_point(bounds, [0.0, 20.0])); // tangent on left edge
        assert!(rr.contains_point(bounds, [100.0, 0.0])); // sharp top-right corner
        assert!(!rr.contains_point(bounds, [99.5, 59.5])); // cut by bottom-right arc
        assert!(!rr.contains_point(bounds, [1.0, 59.0])); // cut by bottom-left arc
        assert!(rr.contains_point(bounds, [50.0, 30.0]));

        // Circle inscribed in 100x60 -> center (50, 30), radius 30
        assert!(Shape2D::Circle.contains_point(bounds, [50.0, 30.0]));
        assert!(Shape2D::Circle.contains_point(bounds, [20.0, 30.0])); // left tangent
        assert!(Shape2D::Circle.contains_point(bounds, [80.0, 30.0])); // right tangent
        assert!(Shape2D::Circle.contains_point(bounds, [50.0, 0.0])); // top tangent
        assert!(Shape2D::Circle.contains_point(bounds, [50.0, 60.0])); // bottom tangent
        assert!(!Shape2D::Circle.contains_point(bounds, [10.0, 30.0])); // inside box, outside circle
        assert!(!Shape2D::Circle.contains_point(bounds, [25.0, 5.0])); // corner outside circle

        // Ellipse inscribed in 100x60 -> center (50, 30), rx = 50, ry = 30
        assert!(Shape2D::Ellipse.contains_point(bounds, [0.0, 30.0]));
        assert!(Shape2D::Ellipse.contains_point(bounds, [100.0, 30.0]));
        assert!(Shape2D::Ellipse.contains_point(bounds, [50.0, 0.0]));
        assert!(Shape2D::Ellipse.contains_point(bounds, [50.0, 60.0]));
        assert!(!Shape2D::Ellipse.contains_point(bounds, [0.0, 0.0]));
        assert!(!Shape2D::Ellipse.contains_point(bounds, [10.0, 5.0]));

        // Zero / invalid bounds and non-finite points always return false
        for shape in [
            Shape2D::Rect,
            Shape2D::rounded(10.0),
            Shape2D::Circle,
            Shape2D::Ellipse,
        ] {
            assert!(!shape.contains_point(Bounds::xy(0.0, 10.0), [0.0, 5.0]));
            assert!(!shape.contains_point(Bounds::xy(10.0, 0.0), [5.0, 0.0]));
            assert!(!shape.contains_point(Bounds::xy(-10.0, 10.0), [0.0, 0.0]));
            assert!(!shape.contains_point(Bounds::xy(f32::NAN, 10.0), [5.0, 5.0]));
            assert!(!shape.contains_point(Bounds::xy(f32::INFINITY, 10.0), [5.0, 5.0]));
            assert!(!shape.contains_point(bounds, [f32::NAN, 30.0]));
            assert!(!shape.contains_point(bounds, [50.0, f32::INFINITY]));
        }
    }

    #[test]
    fn fill_tessellation_and_unit_quad_reuse_invariants() {
        let bounds = Bounds::xy(120.0, 80.0);

        // Solid Rect and zero-radius RoundedRect reuse unit_quad() with zero mesh allocation.
        let quad_id = unit_quad().id();
        for shape in [Shape2D::Rect, Shape2D::rounded(0.0)] {
            let (mesh, transform) = shape
                .fill_mesh_and_transform(bounds, &UvMapper::Solid)
                .expect("solid rect fill");
            assert_eq!(mesh.id(), quad_id);
            assert!(mesh.descriptor().non_overlapping);
            assert_eq!(
                transform,
                Matrix4::new_nonuniform_scaling(&Vector3::new(120.0, 80.0, 1.0))
            );
        }

        // Gradient Rect emits a 4-vertex / 6-index mesh with unclamped diagonal LUT UVs.
        let diag = LinearGradient::new(
            [0.0, 0.0],
            [1.0, 1.0],
            vec![
                ColorStop::new(0.0, Color::BLACK),
                ColorStop::new(1.0, Color::WHITE),
            ],
        );
        let grad_uv = UvMapper::linear_gradient(&diag, bounds);
        let rect_grad = Shape2D::Rect
            .tessellate_fill(bounds, &grad_uv)
            .expect("gradient rect");
        assert_valid_tessellation(&rect_grad, "rect_gradient");
        assert_eq!(rect_grad.vertices.len(), 4);
        assert_eq!(rect_grad.indices.len(), 6);
        assert_approx(rect_grad.vertices[0].uv[0], 0.5 / 256.0, 1e-6);
        assert_approx(rect_grad.vertices[2].uv[0], 255.5 / 256.0, 1e-6);
        assert!(rect_grad.vertices.iter().all(|v| v.uv[1] == 0.5));

        // Degenerate zero-length gradient maps cleanly to t = 0 without NaN.
        let degen = LinearGradient::new([0.5, 0.5], [0.5, 0.5], vec![]);
        let degen_uv = UvMapper::linear_gradient(&degen, bounds);
        let rect_degen = Shape2D::Rect
            .tessellate_fill(bounds, &degen_uv)
            .expect("degenerate gradient rect");
        assert_valid_tessellation(&rect_degen, "rect_degen_gradient");
        assert_approx(rect_degen.vertices[0].uv[0], 0.5 / 256.0, 1e-6);

        // RoundedRect (uniform, mixed zero/nonzero, pill), Circle, Ellipse fills.
        let cases = [
            ("rr_uniform", Shape2D::rounded(16.0)),
            (
                "rr_mixed",
                Shape2D::RoundedRect(CornerRadius::new(24.0, 0.0, 12.0, 0.0)),
            ),
            ("rr_pill", Shape2D::rounded(200.0)),
            (
                "rr_single_max",
                Shape2D::RoundedRect(CornerRadius::new(80.0, 0.0, 0.0, 0.0)),
            ),
            ("circle", Shape2D::Circle),
            ("ellipse", Shape2D::Ellipse),
        ];
        for (name, shape) in cases {
            let tess = shape
                .tessellate_fill(bounds, &UvMapper::Solid)
                .expect("shape fill");
            assert_valid_tessellation(&tess, name);
            let (mesh, transform) = shape
                .fill_mesh_and_transform(bounds, &grad_uv)
                .expect("gradient mesh");
            assert!(mesh.descriptor().non_overlapping, "{name}: non_overlapping");
            assert_eq!(transform, Matrix4::identity());
        }
    }

    #[test]
    fn border_tessellation_and_full_fill_collapse_invariants() {
        let bounds = Bounds::xy(100.0, 80.0);

        // Rect mitered inner border: 8 vertices, 24 indices.
        let rect_border = Shape2D::Rect
            .tessellate_border(bounds, 6.0)
            .expect("rect border");
        assert_valid_tessellation(&rect_border, "rect_border");
        assert_eq!(rect_border.vertices.len(), 8);
        assert_eq!(rect_border.indices.len(), 24);

        // RoundedRect inner borders covering inner_r > 0, inner_r == 0, mixed corners,
        // and extreme asymmetric corner clamping (tl=95 with bw=10 on 100x100).
        let border_cases = [
            ("rr_concentric", Shape2D::rounded(20.0), Bounds::xy(100.0, 80.0), 6.0),
            ("rr_sharp_inner", Shape2D::rounded(8.0), Bounds::xy(100.0, 80.0), 15.0),
            (
                "rr_mixed_corners",
                Shape2D::RoundedRect(CornerRadius::new(20.0, 0.0, 8.0, 12.0)),
                Bounds::xy(100.0, 80.0),
                10.0,
            ),
            (
                "rr_extreme_asymmetric",
                Shape2D::RoundedRect(CornerRadius::new(95.0, 0.0, 0.0, 0.0)),
                Bounds::xy(100.0, 100.0),
                10.0,
            ),
            ("rr_pill_border", Shape2D::rounded(100.0), Bounds::xy(120.0, 40.0), 5.0),
            ("circle_border", Shape2D::Circle, Bounds::xy(100.0, 80.0), 8.0),
            ("ellipse_border", Shape2D::Ellipse, Bounds::xy(100.0, 80.0), 8.0),
        ];
        for (name, shape, b, width) in border_cases {
            let tess = shape.tessellate_border(b, width).expect("border mesh");
            assert_valid_tessellation(&tess, name);
            let (mesh, transform) = shape
                .border_mesh_and_transform(b, width)
                .expect("border MeshSource");
            assert!(mesh.descriptor().non_overlapping, "{name}: non_overlapping");
            assert_eq!(transform, Matrix4::identity());
        }

        // Full-fill collapse when border width >= min(w, h) / 2.
        let quad_id = unit_quad().id();
        let (rect_full, rect_xform) = Shape2D::Rect
            .border_mesh_and_transform(bounds, 40.0)
            .expect("full rect border");
        assert_eq!(rect_full.id(), quad_id);
        assert_eq!(
            rect_xform,
            Matrix4::new_nonuniform_scaling(&Vector3::new(100.0, 80.0, 1.0))
        );

        for (name, shape) in [
            ("rr_full", Shape2D::rounded(16.0)),
            ("circle_full", Shape2D::Circle),
            ("ellipse_full", Shape2D::Ellipse),
        ] {
            let border_tess = shape
                .tessellate_border(bounds, 50.0)
                .expect("collapsed full border");
            let fill_tess = shape
                .tessellate_fill(bounds, &UvMapper::Solid)
                .expect("reference fill");
            assert_valid_tessellation(&border_tess, name);
            assert_eq!(border_tess.vertices.len(), fill_tess.vertices.len());
            assert_eq!(border_tess.indices.len(), fill_tess.indices.len());
        }

        // Non-positive border widths emit nothing.
        assert!(Shape2D::Rect.border_mesh_and_transform(bounds, 0.0).is_none());
        assert!(Shape2D::Rect.border_mesh_and_transform(bounds, -4.0).is_none());
        assert!(Shape2D::Rect.border_mesh_and_transform(bounds, f32::NAN).is_none());
    }

    #[test]
    fn zero_bounds_and_clip_masks() {
        let zero = Bounds::xy(0.0, 50.0);
        let valid = Bounds::xy(60.0, 40.0);
        let quad_id = unit_quad().id();

        for shape in [
            Shape2D::Rect,
            Shape2D::rounded(12.0),
            Shape2D::Circle,
            Shape2D::Ellipse,
        ] {
            assert!(shape.fill_mesh_and_transform(zero, &UvMapper::Solid).is_none());
            assert!(shape.border_mesh_and_transform(zero, 2.0).is_none());
            assert!(shape.clip_mask(zero).is_none());
        }

        // Rect & zero-radius RoundedRect clip_mask reuse unit_quad().
        let rect_clip = Shape2D::Rect.clip_mask(valid).expect("rect mask");
        assert_eq!(rect_clip.mesh.id(), quad_id);
        let zero_rr_clip = Shape2D::rounded(0.0)
            .clip_mask(valid)
            .expect("zero rounded mask");
        assert_eq!(zero_rr_clip.mesh.id(), quad_id);

        // Curved shapes generate non-overlapping identity-transform masks.
        for shape in [Shape2D::rounded(10.0), Shape2D::Circle, Shape2D::Ellipse] {
            let mask = shape.clip_mask(valid).expect("curved mask");
            assert_ne!(mask.mesh.id(), quad_id);
            assert!(mask.mesh.descriptor().non_overlapping);
            assert_eq!(mask.transform, Matrix4::identity());
        }
    }

    #[test]
    fn shape_style_builders_getters_and_defaults() {
        let default_style = ShapeStyle::default();
        assert_eq!(default_style.shape(), Shape2D::Rect);
        assert_eq!(default_style.fill_brush(), None);
        assert_eq!(default_style.border_style(), None);
        assert_eq!(default_style.opacity_value(), 1.0);

        let styled = ShapeStyle::rounded(12.0)
            .fill(Color::WHITE)
            .stroke(2.0, Color::BLACK)
            .opacity(0.75);
        assert_eq!(styled.shape(), Shape2D::rounded(12.0));
        assert_eq!(styled.fill_brush(), Some(&Brush::Solid(Color::WHITE)));
        assert_eq!(styled.border_style(), Some(Border::new(2.0, Color::BLACK)));
        assert_eq!(styled.opacity_value(), 0.75);

        // Opacity sanitization
        assert_eq!(ShapeStyle::circle().opacity(-1.0).opacity_value(), 0.0);
        assert_eq!(ShapeStyle::ellipse().opacity(2.5).opacity_value(), 1.0);
        assert_eq!(ShapeStyle::rect().opacity(f32::NAN).opacity_value(), 0.0);

        // Explicit border builder & rounded_corners constructor
        let corners = CornerRadius::new(4.0, 8.0, 12.0, 16.0);
        let border = Border::new(3.0, Color::WHITE);
        let custom = ShapeStyle::rounded_corners(corners).border(border);
        assert_eq!(custom.shape(), Shape2D::RoundedRect(corners));
        assert_eq!(custom.border_style(), Some(border));
    }

    #[test]
    fn diagonal_overlapping_corner_boxes_check_all_corners() {
        let shape = Shape2D::RoundedRect(CornerRadius::new(100.0, 0.0, 100.0, 0.0));
        let bounds = Bounds::xy(100.0, 100.0);
        // Inside top-left arc, outside bottom-right arc.
        assert!(!shape.contains_point(bounds, [95.0, 95.0]));
        // Inside bottom-right arc, outside top-left arc.
        assert!(!shape.contains_point(bounds, [5.0, 5.0]));
        // Center lies inside both arcs.
        assert!(shape.contains_point(bounds, [50.0, 50.0]));
        // Unrounded corners remain inside.
        assert!(shape.contains_point(bounds, [99.0, 1.0]));
        assert!(shape.contains_point(bounds, [1.0, 99.0]));
    }

    #[test]
    fn clamped_radii_never_overshoot_f32_edge_and_keep_fill_non_overlapping() {
        let radii = CornerRadius::new(512.0, 1024.0, 0.0, 0.0);
        let clamped = radii.clamped(512.0, 512.0);
        assert!(clamped.top_left() <= 512.0 - clamped.top_right());
        assert!(clamped.top_right() <= 512.0 - clamped.top_left());

        let tess = Shape2D::RoundedRect(radii)
            .tessellate_fill(Bounds::xy(512.0, 512.0), &UvMapper::Solid)
            .expect("rounded rect fill");
        let probe = [213.333_33_f32, 128.0_f32];
        let mut containing = 0usize;
        for tri in tess.indices.as_chunks::<3>().0 {
            let a = tess.vertices[tri[0] as usize].position;
            let b = tess.vertices[tri[1] as usize].position;
            let c = tess.vertices[tri[2] as usize].position;
            let p0 = [a[0], a[1]];
            let p1 = [b[0], b[1]];
            let p2 = [c[0], c[1]];
            if signed_area2(p0, p1, probe) > 0.0
                && signed_area2(p1, p2, probe) > 0.0
                && signed_area2(p2, p0, probe) > 0.0
            {
                containing += 1;
            }
        }
        assert!(
            containing <= 1,
            "point {probe:?} must not lie strictly inside multiple triangles (found {containing})"
        );
    }
}
