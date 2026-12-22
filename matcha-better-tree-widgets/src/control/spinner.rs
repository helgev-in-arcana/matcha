//! Animated loading ring indicator ([`Spinner`] and [`SpinnerStyle`]).
//!
//! `Spinner` renders a full circular track and a rotating ~270° arc tessellated as
//! non-overlapping annular triangle strips (`MeshSource` + `solid_texture`). While
//! running, [`Widget::poll`] advances the rotation angle from `ctx.frame_time()` and
//! requests [`NextPoll::Poll`]; when paused via `.running(false)`, it freezes in place
//! and returns [`NextPoll::Wait`] so idle frames consume zero CPU.

use std::f32::consts::{PI, TAU};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, NextPoll, Paint, PollEffect,
    PollInfo, View, Widget,
};
use nalgebra::Matrix4;
use render_interface::{MeshSource, Vertex};

use crate::metrics::sanitize_non_negative;
use crate::model::resources::{has_positive_xy, mesh_from_triangles, solid_texture};
use crate::model::Color;

use super::style::ControlPalette;

const DEFAULT_PERIOD_SECS: f32 = 0.9;
const MIN_PERIOD_SECS: f32 = 1e-4;
const TRACK_SEGMENTS: usize = 48;
const ARC_SEGMENTS: usize = 36;
const ARC_SWEEP_RADIANS: f32 = 1.5 * PI; // 270 degrees

/// Visual and timing descriptor for [`Spinner`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinnerStyle {
    /// Outer square diameter in logical pixels (default `20.0`).
    pub size: f32,
    /// Ring stroke thickness in logical pixels (default `2.5`).
    pub stroke_width: f32,
    /// Active rotating arc color.
    pub color: Color,
    /// Background ring track color.
    pub track_color: Color,
    /// Duration of one full 360° revolution in seconds (default `0.9`).
    pub period_secs: f32,
}

impl SpinnerStyle {
    /// Derives a [`SpinnerStyle`] from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            size: 20.0,
            stroke_width: 2.5,
            color: palette.accent,
            track_color: palette.border,
            period_secs: DEFAULT_PERIOD_SECS,
        }
    }
}

impl Default for SpinnerStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SpinnerAppearance {
    Inherited {
        size: f32,
        stroke_width: f32,
        color: Option<Color>,
    },
    Explicit(SpinnerStyle),
}

impl SpinnerAppearance {
    #[inline]
    #[must_use]
    const fn size(&self) -> f32 {
        match self {
            Self::Inherited { size, .. } => *size,
            Self::Explicit(style) => style.size,
        }
    }

    #[inline]
    #[must_use]
    const fn stroke_width(&self) -> f32 {
        match self {
            Self::Inherited { stroke_width, .. } => *stroke_width,
            Self::Explicit(style) => style.stroke_width,
        }
    }

    #[inline]
    #[must_use]
    const fn period_secs(&self) -> f32 {
        match self {
            Self::Inherited { .. } => DEFAULT_PERIOD_SECS,
            Self::Explicit(style) => style.period_secs,
        }
    }

    #[must_use]
    fn resolve_colors(&self, ctx: &mut Context<'_>) -> (Color, Color) {
        match self {
            Self::Explicit(style) => (style.track_color, style.color),
            Self::Inherited { color, .. } => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                (palette.border, color.unwrap_or(palette.accent))
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    fn resolve_with(&self, palette: &ControlPalette) -> SpinnerStyle {
        match self {
            Self::Explicit(style) => *style,
            Self::Inherited {
                size,
                stroke_width,
                color,
            } => SpinnerStyle {
                size: *size,
                stroke_width: *stroke_width,
                color: color.unwrap_or(palette.accent),
                track_color: palette.border,
                period_secs: DEFAULT_PERIOD_SECS,
            },
        }
    }
}

/// Animated circular loading indicator leaf [`View`].
#[derive(Debug, Clone, PartialEq)]
pub struct Spinner {
    appearance: SpinnerAppearance,
    running: bool,
    key: Option<u64>,
    label: Option<String>,
}

impl Spinner {
    /// Creates a running `Spinner` inheriting [`ControlPalette`] from the nearest
    /// ancestor [`Provide`](matcha_better_tree::provide::Provide) or falling back to dark.
    #[must_use]
    pub fn new() -> Self {
        Self {
            appearance: SpinnerAppearance::Inherited {
                size: 20.0,
                stroke_width: 2.5,
                color: None,
            },
            running: true,
            key: None,
            label: None,
        }
    }

    /// Sets the outer diameter in logical pixels (sanitized to finite non-negative).
    #[must_use]
    pub fn size(mut self, size: f32) -> Self {
        let size = sanitize_non_negative(size);
        match &mut self.appearance {
            SpinnerAppearance::Inherited { size: slot, .. } => *slot = size,
            SpinnerAppearance::Explicit(style) => style.size = size,
        }
        self
    }

    /// Sets the ring stroke thickness in logical pixels (sanitized to finite non-negative).
    #[must_use]
    pub fn stroke_width(mut self, stroke_width: f32) -> Self {
        let stroke_width = sanitize_non_negative(stroke_width);
        match &mut self.appearance {
            SpinnerAppearance::Inherited {
                stroke_width: slot, ..
            } => *slot = stroke_width,
            SpinnerAppearance::Explicit(style) => style.stroke_width = stroke_width,
        }
        self
    }

    /// Sets the rotating arc [`Color`].
    #[must_use]
    pub const fn color(mut self, color: Color) -> Self {
        match &mut self.appearance {
            SpinnerAppearance::Inherited { color: slot, .. } => *slot = Some(color),
            SpinnerAppearance::Explicit(style) => style.color = color,
        }
        self
    }

    /// Controls whether the spinner animates (default `true`).
    ///
    /// When set to `false`, the widget freezes at its current angle and returns
    /// [`NextPoll::Wait`] from [`Widget::poll`].
    #[must_use]
    pub const fn running(mut self, running: bool) -> Self {
        self.running = running;
        self
    }

    /// Replaces the full [`SpinnerStyle`].
    #[must_use]
    pub fn style(mut self, style: SpinnerStyle) -> Self {
        self.appearance = SpinnerAppearance::Explicit(style);
        self
    }

    /// Applies a [`SpinnerStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(SpinnerStyle::from_palette(palette))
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

impl Default for Spinner {
    fn default() -> Self {
        Self::new()
    }
}

impl View for Spinner {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SpinnerWidget {
            appearance: self.appearance,
            running: self.running,
            angle: 0.0,
            last_time: NextPoll::Wait,
            cached_meshes: None,
        }
    }
}

struct CachedRingMeshes {
    radii_bits: [u32; 2],
    track: MeshSource,
    arc: MeshSource,
}

struct SpinnerWidget {
    appearance: SpinnerAppearance,
    running: bool,
    angle: f32,
    last_time: NextPoll,
    cached_meshes: Option<CachedRingMeshes>,
}

impl SpinnerWidget {
    #[must_use]
    fn ring_radii(&self, bounds: Bounds) -> Option<(f32, f32)> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let r_outer = bounds.x.min(bounds.y) * 0.5;
        let sw = sanitize_non_negative(self.appearance.stroke_width()).min(r_outer);
        if r_outer <= 0.0 || sw <= 0.0 {
            return None;
        }
        let r_inner = (r_outer - sw).max(0.0);
        Some((r_outer, r_inner))
    }

    fn ensure_meshes(&mut self, bounds: Bounds) {
        let Some((r_outer, r_inner)) = self.ring_radii(bounds) else {
            self.cached_meshes = None;
            return;
        };
        let key = [r_outer.to_bits(), r_inner.to_bits()];
        if self
            .cached_meshes
            .as_ref()
            .is_some_and(|cached| cached.radii_bits == key)
        {
            return;
        }
        self.cached_meshes = build_ring_meshes(r_outer, r_inner, key);
    }

    #[must_use]
    fn period_secs(&self) -> f32 {
        let p = self.appearance.period_secs();
        if p.is_finite() && p >= MIN_PERIOD_SECS {
            p
        } else {
            DEFAULT_PERIOD_SECS
        }
    }
}

impl Widget for SpinnerWidget {
    type V = Spinner;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let size_changed = sanitize_non_negative(self.appearance.size())
            != sanitize_non_negative(view.appearance.size());
        let stroke_changed = sanitize_non_negative(self.appearance.stroke_width())
            != sanitize_non_negative(view.appearance.stroke_width());
        let render_changed = size_changed
            || stroke_changed
            || self.appearance != view.appearance
            || self.running != view.running;

        if stroke_changed || size_changed {
            self.cached_meshes = None;
        }
        if self.running && !view.running {
            self.last_time = NextPoll::Wait;
        }
        self.appearance = view.appearance;
        self.running = view.running;

        let mut dirty = Dirty::empty();
        if size_changed || stroke_changed {
            dirty |= Dirty::LAYOUT;
        }
        if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let (dirty, next_poll) = if self.running {
            let now = ctx.frame_time();
            let delta = match self.last_time {
                NextPoll::WaitUntil(prev) => now.saturating_duration_since(prev).as_secs_f32(),
                NextPoll::Wait | NextPoll::Poll => 0.0,
            };
            self.last_time = NextPoll::WaitUntil(now);
            if delta.is_finite() && delta > 0.0 {
                let period = self.period_secs();
                self.angle = (self.angle + TAU * (delta / period)).rem_euclid(TAU);
            }
            (Dirty::RENDER, NextPoll::Poll)
        } else {
            self.last_time = NextPoll::Wait;
            (Dirty::empty(), NextPoll::Wait)
        };

        merge_poll_effect(info, dirty, next_poll)
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let s = sanitize_non_negative(self.appearance.size());
        Measured::exact(Bounds::xy(s, s))
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        self.ensure_meshes(bounds);
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let Some((r_outer, r_inner)) = self.ring_radii(bounds) else {
            return draw;
        };

        let key = [r_outer.to_bits(), r_inner.to_bits()];
        let (track_mesh, arc_mesh) = match self.cached_meshes.as_ref() {
            Some(cached) if cached.radii_bits == key => (cached.track.clone(), cached.arc.clone()),
            _ => match build_ring_meshes(r_outer, r_inner, key) {
                Some(built) => (built.track, built.arc),
                None => return draw,
            },
        };

        let (track_color, arc_color) = self.appearance.resolve_colors(ctx);
        let cx = bounds.x * 0.5;
        let cy = bounds.y * 0.5;

        if !track_color.is_transparent() {
            draw.color.push(Paint {
                mesh: track_mesh,
                texture: solid_texture(track_color, ctx),
                transform: translation_2d(cx, cy),
                opacity: 1.0,
                mask: None,
                reads_backdrop: false,
            });
        }

        if !arc_color.is_transparent() {
            draw.color.push(Paint {
                mesh: arc_mesh,
                texture: solid_texture(arc_color, ctx),
                transform: translate_rotate_2d(cx, cy, self.angle),
                opacity: 1.0,
                mask: None,
                reads_backdrop: false,
            });
        }

        draw
    }
}

#[inline]
#[must_use]
fn translation_2d(tx: f32, ty: f32) -> Matrix4<f32> {
    Matrix4::new(
        1.0, 0.0, 0.0, tx,
        0.0, 1.0, 0.0, ty,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
}

#[inline]
#[must_use]
fn translate_rotate_2d(tx: f32, ty: f32, angle: f32) -> Matrix4<f32> {
    let (sin, cos) = angle.sin_cos();
    Matrix4::new(
        cos, -sin, 0.0, tx,
        sin, cos, 0.0, ty,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
}

#[inline]
fn merge_poll_effect(info: PollInfo, dirty: Dirty, next_poll: NextPoll) -> PollEffect {
    match info.phase.default_effect() {
        PollEffect::Keep {
            dirty: base_dirty,
            next_poll: base_next,
        } => PollEffect::Keep {
            dirty: base_dirty | dirty,
            next_poll: base_next.merge(next_poll),
        },
        PollEffect::Enter {
            dirty: base_dirty,
            next_poll: base_next,
        } => PollEffect::Enter {
            dirty: base_dirty | dirty,
            next_poll: base_next.merge(next_poll),
        },
        PollEffect::FinishExit => PollEffect::FinishExit,
    }
}

fn build_ring_meshes(
    r_outer: f32,
    r_inner: f32,
    radii_bits: [u32; 2],
) -> Option<CachedRingMeshes> {
    let track = build_annular_mesh(r_outer, r_inner, 0.0, TAU, TRACK_SEGMENTS, true)?;
    let arc = build_annular_mesh(r_outer, r_inner, -PI * 0.5, ARC_SWEEP_RADIANS, ARC_SEGMENTS, false)?;
    Some(CachedRingMeshes {
        radii_bits,
        track,
        arc,
    })
}

/// Tessellates a centered, non-overlapping annular ring (`closed == true`) or open arc
/// (`closed == false`) from `start_angle` sweeping `sweep` radians clockwise in Y-down space.
fn build_annular_mesh(
    r_outer: f32,
    r_inner: f32,
    start_angle: f32,
    sweep: f32,
    segments: usize,
    closed: bool,
) -> Option<MeshSource> {
    if !r_outer.is_finite() || r_outer <= 0.0 || segments < 3 {
        return None;
    }

    let bounds = Some([[-r_outer, -r_outer, 0.0], [r_outer, r_outer, 0.0]]);

    // Solid disk / wedge fallback when stroke covers the full radius (r_inner <= 0).
    if r_inner <= 1e-4 {
        let ring_count = if closed { segments } else { segments + 1 };
        let mut vertices = Vec::with_capacity(ring_count + 1);
        vertices.push(Vertex {
            position: [0.0, 0.0, 0.0],
            uv: [0.5, 0.5],
        });
        for i in 0..ring_count {
            let angle = start_angle + sweep * (i as f32 / segments as f32);
            let (sin, cos) = angle.sin_cos();
            vertices.push(Vertex {
                position: [r_outer * cos, r_outer * sin, 0.0],
                uv: [0.5, 0.5],
            });
        }
        let mut indices = Vec::with_capacity(segments * 3);
        for i in 0..segments {
            let v0 = u32::try_from(i + 1).ok()?;
            let v1 = if closed && i + 1 == segments {
                1
            } else {
                u32::try_from(i + 2).ok()?
            };
            indices.extend_from_slice(&[0, v0, v1]);
        }
        return mesh_from_triangles(vertices, indices, bounds, true);
    }

    let pair_count = if closed { segments } else { segments + 1 };
    let mut vertices = Vec::with_capacity(pair_count * 2);
    for i in 0..pair_count {
        let angle = start_angle + sweep * (i as f32 / segments as f32);
        let (sin, cos) = angle.sin_cos();
        vertices.push(Vertex {
            position: [r_outer * cos, r_outer * sin, 0.0],
            uv: [0.5, 0.5],
        });
        vertices.push(Vertex {
            position: [r_inner * cos, r_inner * sin, 0.0],
            uv: [0.5, 0.5],
        });
    }

    let mut indices = Vec::with_capacity(segments * 6);
    for i in 0..segments {
        let next = if closed { (i + 1) % segments } else { i + 1 };
        let o0 = u32::try_from(i * 2).ok()?;
        let i0 = u32::try_from(i * 2 + 1).ok()?;
        let o1 = u32::try_from(next * 2).ok()?;
        let i1 = u32::try_from(next * 2 + 1).ok()?;
        // Strictly clockwise in Y-down, sharing diagonal (o0, i1) with zero overlap.
        indices.extend_from_slice(&[o0, o1, i1, o0, i1, i0]);
    }

    mesh_from_triangles(vertices, indices, bounds, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::marker::PhantomData;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::tree::reconcile::DeclContext;

    struct MeasureProbe<V: View> {
        constraints: Constraints,
        observed: Arc<Mutex<Option<Measured>>>,
        child: V,
    }

    impl<V: View> View for MeasureProbe<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureProbeWidget::<V> {
                constraints: self.constraints,
                observed: Arc::clone(&self.observed),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureProbeWidget<V: View> {
        constraints: Constraints,
        observed: Arc<Mutex<Option<Measured>>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureProbeWidget<V> {
        type V = MeasureProbe<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.constraints = view.constraints;
            Dirty::LAYOUT
        }

        fn measure(
            &self,
            _: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(self.constraints, ctx);
            });
            out
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(self.constraints, ctx);
                *self.observed.lock().expect("probe lock") = Some(m);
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

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    #[test]
    fn spinner_style_defaults_and_builder_methods() {
        let dark = ControlPalette::dark();
        let light = ControlPalette::light();
        let dark_style = SpinnerStyle::from_palette(&dark);
        let light_style = SpinnerStyle::from_palette(&light);
        assert_eq!(SpinnerStyle::default(), dark_style);
        assert_eq!(dark_style.size, 20.0);
        assert_eq!(dark_style.stroke_width, 2.5);
        assert_eq!(dark_style.color, dark.accent);
        assert_eq!(dark_style.track_color, dark.border);
        assert_eq!(dark_style.period_secs, 0.9);
        assert_ne!(dark_style.track_color, light_style.track_color);

        let sp = Spinner::new()
            .palette(&light)
            .size(32.0)
            .stroke_width(3.5)
            .color(light.success)
            .running(false)
            .key(88)
            .label("loading-spinner");
        let resolved = sp.appearance.resolve_with(&dark);
        assert_eq!(resolved.size, 32.0);
        assert_eq!(resolved.stroke_width, 3.5);
        assert_eq!(resolved.color, light.success);
        assert!(!sp.running);
        assert_eq!(View::key(&sp), Some(88));
        assert_eq!(View::label(&sp), Some("loading-spinner"));
    }

    #[test]
    fn spinner_measures_exact_square_and_is_proposal_safe() {
        let observed = Arc::new(Mutex::new(None));
        let probe = MeasureProbe {
            constraints: Constraints::from_max_bounds(Bounds::xy(500.0, 900.0)),
            observed: Arc::clone(&observed),
            child: Spinner::new().size(28.0),
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&probe, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(28.0, 28.0), env, &mut services);

        let m = observed.lock().expect("probe lock").expect("measured");
        assert_eq!(m, Measured::exact(Bounds::xy(28.0, 28.0)));
    }

    #[test]
    fn spinner_poll_advances_angle_while_running_and_stops_when_paused() {
        let base_env = FrameEnv::default();
        let t0 = base_env.frame_time;
        let mut services = Services::new();
        let mut tree = Tree::new();

        let running = Spinner::new();
        tree.update(&running, base_env, &mut services);
        let s0 = poll::poll(&mut tree, base_env, &mut services);
        assert_eq!(s0.next_poll, NextPoll::Poll);
        assert!(s0.dirty.contains(Dirty::RENDER));
        layout::layout(&mut tree, Bounds::xy(20.0, 20.0), base_env, &mut services);
        let scene0 = render::render(&mut tree, base_env, &mut services).expect("render t0");
        assert_eq!(scene0.phases[0].objects.len(), 2);

        // Advance by 225ms (1/4 of 0.9s period -> ~90° rotation).
        let env1 = base_env.with_frame_time(t0 + Duration::from_millis(225));
        let s1 = poll::poll(&mut tree, env1, &mut services);
        assert_eq!(s1.next_poll, NextPoll::Poll);
        assert!(s1.dirty.contains(Dirty::RENDER));
        let scene1 = render::render(&mut tree, env1, &mut services).expect("render t1");
        assert_eq!(scene1.phases[0].objects.len(), 2);
        // Track stays fixed while the active arc rotates.
        assert_eq!(
            scene0.phases[0].objects[0].transform,
            scene1.phases[0].objects[0].transform
        );
        assert_ne!(
            scene0.phases[0].objects[1].transform,
            scene1.phases[0].objects[1].transform
        );

        // cos(pi/2) ~= 0, sin(pi/2) ~= 1 on the rotated arc transform.
        let m1 = scene1.phases[0].objects[1].transform;
        assert!(m1[(0, 0)].abs() < 1e-3, "expected ~90deg cos ~= 0, got {}", m1[(0, 0)]);
        assert!((m1[(1, 0)] - 1.0).abs() < 1e-3, "expected ~90deg sin ~= 1, got {}", m1[(1, 0)]);

        // Pause spinner -> returns NextPoll::Wait and preserves frozen angle across time.
        let paused = Spinner::new().running(false);
        tree.update(&paused, env1, &mut services);
        let s2 = poll::poll(&mut tree, env1, &mut services);
        assert_eq!(s2.next_poll, NextPoll::Wait);

        let env2 = base_env.with_frame_time(t0 + Duration::from_millis(600));
        let s3 = poll::poll(&mut tree, env2, &mut services);
        assert_eq!(s3.next_poll, NextPoll::Wait);
        assert!(!s3.dirty.contains(Dirty::RENDER));
        let scene2 = render::render(&mut tree, env2, &mut services).expect("render paused");
        assert_eq!(
            scene1.phases[0].objects[1].transform,
            scene2.phases[0].objects[1].transform
        );
    }

    #[test]
    fn spinner_handles_thick_stroke_and_transparent_track_cleanly() {
        let style = SpinnerStyle {
            size: 16.0,
            stroke_width: 16.0, // covers full radius -> solid wedge fallback
            track_color: Color::TRANSPARENT,
            ..SpinnerStyle::default()
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&Spinner::new().style(style).running(false), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(16.0, 16.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert_eq!(scene.phases[0].objects.len(), 1);
    }

    #[test]
    fn spinner_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(24.0, 24.0);

        let mut trackless = ControlPalette::light();
        trackless.border = Color::TRANSPARENT;

        // Inherited Spinner with non-color size/stroke overrides updates track live Dark -> Light.
        let spinner = Spinner::new().size(24.0).stroke_width(3.0).running(false);
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), spinner.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        assert_eq!(dark_scene.phases[0].objects.len(), 2);

        tree.update(&Provide::new(ControlPalette::light(), spinner.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );

        tree.update(&Provide::new(trackless, spinner), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let trackless_scene = render::render(&mut tree, env, &mut services).expect("trackless");
        assert_eq!(trackless_scene.phases[0].objects.len(), 1);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_spinner = Spinner::new().running(false);
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(trackless, shadow_spinner.clone()),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        layout::layout(&mut shadow_tree, bounds, env, &mut services);
        let shadow_1 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 1");
        assert_eq!(shadow_1.phases[0].objects.len(), 1);

        shadow_tree.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(trackless, shadow_spinner),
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
        let explicit = Spinner::new()
            .palette(&ControlPalette::dark())
            .running(false);
        let mut exp_tree = Tree::new();
        exp_tree.update(
            &Provide::new(ControlPalette::dark(), explicit.clone()),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        layout::layout(&mut exp_tree, bounds, env, &mut services);
        let exp_dark = render::render(&mut exp_tree, env, &mut services).expect("exp dark");
        exp_tree.update(&Provide::new(trackless, explicit), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), 2);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
