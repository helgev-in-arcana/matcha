//! Animated loading ring indicator ([`Spinner`] and [`SpinnerStyle`]).
//!
//! `Spinner` renders a full circular track and a rotating ~270° arc tessellated as
//! non-overlapping annular triangle strips (`MeshSource` + `solid_texture`). While
//! visible the arc rotates using cached resources. Pausing freezes its angle.

use std::f32::consts::{PI, TAU};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, LayoutEffect, MeasureChildren, NextPoll, Paint, PaintParams,
    TreeContext, View, Widget, WidgetInput, WidgetRender, apply_widget,
};
use nalgebra::Matrix4;
use render_interface::{MeshSource, Vertex};
use web_time::Instant;

use crate::metrics::has_positive_xy;
use crate::metrics::sanitize_non_negative;
use crate::model::Color;
use crate::model::resources::{mesh_from_triangles, solid_texture};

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
                let palette = ControlPalette::inherited(ctx);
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
    frame_interval: std::time::Duration,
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
            frame_interval: super::DEFAULT_FRAME_INTERVAL,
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
    /// When paused, the current angle is retained without requesting frames.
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

    /// Interval between requested animation frames (default approximately 60 Hz).
    /// Zero requests continuous frames. Other redraws can sample the animation sooner.
    #[must_use]
    pub const fn frame_interval(mut self, interval: std::time::Duration) -> Self {
        self.frame_interval = interval;
        self
    }

    view_builders!(key, label);
}

impl Default for Spinner {
    fn default() -> Self {
        Self::new()
    }
}

impl View for Spinner {
    type W = SpinnerWidget;
    type ChildData = ();

    view_metadata!();

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        let now = ctx.context().frame_time();
        apply_widget(
            widget,
            || SpinnerWidget {
                appearance: self.appearance,
                running: self.running,
                angle: 0.0,
                anchor: now,
                frame_interval: self.frame_interval,
                cached_meshes: None,
            },
            |widget| widget.update(self, now),
        )
    }
}

struct CachedRingMeshes {
    radii_bits: [u32; 2],
    track: MeshSource,
    arc: MeshSource,
}

pub struct SpinnerWidget {
    appearance: SpinnerAppearance,
    running: bool,
    angle: f32,
    anchor: Instant,
    frame_interval: std::time::Duration,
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

impl SpinnerWidget {
    fn angle_at(&self, now: Instant) -> f32 {
        if !self.running {
            return self.angle;
        }
        let turns = now.saturating_duration_since(self.anchor).as_secs_f64()
            / f64::from(self.period_secs());
        (self.angle + TAU * turns.fract() as f32).rem_euclid(TAU)
    }

    fn update(&mut self, view: &Spinner, now: Instant) -> Dirty {
        let size_changed = sanitize_non_negative(self.appearance.size())
            != sanitize_non_negative(view.appearance.size());
        let stroke_changed = sanitize_non_negative(self.appearance.stroke_width())
            != sanitize_non_negative(view.appearance.stroke_width());
        let render_changed = size_changed || stroke_changed || self.appearance != view.appearance;

        if stroke_changed || size_changed {
            self.cached_meshes = None;
        }
        if self.running != view.running
            || self.appearance.period_secs() != view.appearance.period_secs()
        {
            self.angle = self.angle_at(now);
            self.anchor = now;
        }
        self.frame_interval = view.frame_interval;
        self.appearance = view.appearance;
        self.running = view.running;

        super::dirty_flags(size_changed || stroke_changed, render_changed)
    }
}

impl Widget for SpinnerWidget {
    type V = Spinner;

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
}

impl WidgetInput for SpinnerWidget {}

impl WidgetRender for SpinnerWidget {
    fn animate(&self, bounds: Bounds, now: Instant, paints: &mut [PaintParams]) -> NextPoll {
        paints[0].transform =
            translate_rotate_2d(bounds.x * 0.5, bounds.y * 0.5, self.angle_at(now));
        if self.running {
            super::animation_deadline(now, self.frame_interval)
        } else {
            NextPoll::Wait
        }
    }

    fn paint_bounds(&self, bounds: Bounds) -> Extent {
        Extent::xy(bounds)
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
                render_mode: Default::default(),
                reads_backdrop: false,
            });
        }

        if !arc_color.is_transparent() {
            draw.animated = draw.color.len()..draw.color.len() + 1;
            draw.color.push(Paint {
                mesh: arc_mesh,
                texture: solid_texture(arc_color, ctx),
                transform: translation_2d(cx, cy),
                opacity: 1.0,
                mask: None,
                render_mode: Default::default(),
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
        1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, ty, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    )
}

#[inline]
#[must_use]
fn translate_rotate_2d(tx: f32, ty: f32, angle: f32) -> Matrix4<f32> {
    let (sin, cos) = angle.sin_cos();
    Matrix4::new(
        cos, -sin, 0.0, tx, sin, cos, 0.0, ty, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    )
}

fn build_ring_meshes(r_outer: f32, r_inner: f32, radii_bits: [u32; 2]) -> Option<CachedRingMeshes> {
    let track = build_annular_mesh(r_outer, r_inner, 0.0, TAU, TRACK_SEGMENTS, true)?;
    let arc = build_annular_mesh(
        r_outer,
        r_inner,
        -PI * 0.5,
        ARC_SWEEP_RADIANS,
        ARC_SEGMENTS,
        false,
    )?;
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
    use crate::test_support::MeasureProbe;
    use std::time::Duration;

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;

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
        let probe = MeasureProbe::new(
            Spinner::new().size(28.0),
            Constraints::from_max_bounds(Bounds::xy(500.0, 900.0)),
        );

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&probe, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(28.0, 28.0), env);

        let m = probe.measured();
        assert_eq!(m, Measured::exact(Bounds::xy(28.0, 28.0)));
    }

    #[test]
    fn spinner_animates_cached_arc_and_preserves_angle_when_paused() {
        let base_env = FrameEnv::default();
        let t0 = base_env.frame_time;
        let mut ui = StandaloneUi::new();

        let running = Spinner::new();
        ui.update(&running, base_env);
        let s0 = ui.poll(base_env);
        assert_eq!(s0.next_poll, NextPoll::Wait);
        assert!(!s0.dirty.contains(Dirty::RENDER));
        ui.layout(Bounds::xy(20.0, 20.0), base_env);
        let first = ui.render_frame(base_env).expect("render t0");
        assert_eq!(
            first.next_animation,
            NextPoll::WaitUntil(t0 + super::super::DEFAULT_FRAME_INTERVAL)
        );
        let scene0 = first.scene;
        assert_eq!(scene0.phases[0].objects.len(), 2);

        // Advance by 225ms (1/4 of 0.9s period -> ~90° rotation).
        let env1 = base_env.with_frame_time(t0 + Duration::from_millis(225));
        let s1 = ui.poll(env1);
        assert_eq!(s1.next_poll, NextPoll::Wait);
        assert!(!s1.dirty.contains(Dirty::RENDER));
        let second = ui.render_frame(env1).expect("render t1");
        assert_eq!(
            second.next_animation,
            NextPoll::WaitUntil(env1.frame_time + super::super::DEFAULT_FRAME_INTERVAL)
        );
        let scene1 = second.scene;
        for (a, b) in scene0.phases[0]
            .objects
            .iter()
            .zip(&scene1.phases[0].objects)
        {
            assert_eq!(a.mesh, b.mesh);
            assert_eq!(a.texture, b.texture);
        }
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
        assert!(
            m1[(0, 0)].abs() < 1e-3,
            "expected ~90deg cos ~= 0, got {}",
            m1[(0, 0)]
        );
        assert!(
            (m1[(1, 0)] - 1.0).abs() < 1e-3,
            "expected ~90deg sin ~= 1, got {}",
            m1[(1, 0)]
        );

        // Pause spinner -> returns NextPoll::Wait and preserves frozen angle across time.
        let paused = Spinner::new().running(false);
        ui.update(&paused, env1);
        let s2 = ui.poll(env1);
        assert_eq!(s2.next_poll, NextPoll::Wait);

        let env2 = base_env.with_frame_time(t0 + Duration::from_millis(600));
        let s3 = ui.poll(env2);
        assert_eq!(s3.next_poll, NextPoll::Wait);
        assert!(!s3.dirty.contains(Dirty::RENDER));
        let paused = ui.render_frame(env2).expect("render paused");
        assert_eq!(paused.next_animation, NextPoll::Wait);
        let scene2 = paused.scene;
        assert_eq!(
            scene1.phases[0].objects[1].transform,
            scene2.phases[0].objects[1].transform
        );
    }

    #[test]
    fn scrolling_away_cancels_the_deadline_and_returning_samples_elapsed_time() {
        use crate::prelude::{Empty, FunctionExt, LayoutExt, ScrollAxis, ScrollState, column};
        let scroll = ScrollState::new();
        let view = column()
            .child(Empty::new().sized_px(100., 250.))
            .child(Spinner::new())
            .scroll_view()
            .axis(ScrollAxis::Vertical)
            .state(scroll.clone());

        let env = FrameEnv::default().with_viewport_size([100.; 2]);
        let mut ui = StandaloneUi::new();
        ui.update(&view, env);
        let mut sample = |ms, delta| {
            scroll.scroll_by(0., delta);
            let frame = env.with_frame_time(env.frame_time + Duration::from_millis(ms));
            assert_eq!(ui.poll(frame).next_poll, NextPoll::Wait);
            ui.layout(Bounds::xy(100., 100.), frame);
            ui.render_frame(frame).unwrap()
        };
        assert_eq!(sample(0, 0.).next_animation, NextPoll::Wait);
        let first = sample(10, 500.);
        assert!(matches!(first.next_animation, NextPoll::WaitUntil(_)));
        assert_eq!(sample(20, -500.).next_animation, NextPoll::Wait);
        let last = sample(235, 500.);
        let before = &first.scene.phases[0].objects[1];
        let after = &last.scene.phases[0].objects[1];
        assert_eq!(before.mesh, after.mesh);
        assert_ne!(before.transform, after.transform);
    }

    #[test]
    fn spinner_interval_and_restart_do_not_require_new_paints() {
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        let spinner = Spinner::new();
        ui.update(&spinner.clone().running(false), env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(20., 20.), env);
        let first = ui.render_frame(env).unwrap();
        for (interval, next) in [
            (Duration::ZERO, NextPoll::Poll),
            (
                Duration::from_millis(40),
                NextPoll::WaitUntil(env.frame_time + Duration::from_millis(40)),
            ),
        ] {
            ui.update(&spinner.clone().frame_interval(interval), env);
            let _ = ui.poll(env);
            let frame = ui.render_frame(env).unwrap();
            assert_eq!(frame.next_animation, next);
            assert_eq!(
                frame.scene.phases[0].objects[1].mesh,
                first.scene.phases[0].objects[1].mesh
            );
        }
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
        let mut ui = StandaloneUi::new();
        ui.update(&Spinner::new().style(style).running(false), env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(16.0, 16.0), env);
        let scene = ui.render(env).expect("render");
        assert_eq!(scene.phases[0].objects.len(), 1);
    }

    #[test]
    fn spinner_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let bounds = Bounds::xy(24.0, 24.0);

        let mut trackless = ControlPalette::light();
        trackless.border = Color::TRANSPARENT;

        // Inherited Spinner with non-color size/stroke overrides updates track live Dark -> Light.
        let spinner = Spinner::new().size(24.0).stroke_width(3.0).running(false);
        let mut ui = StandaloneUi::new();
        ui.update(&Provide::new(ControlPalette::dark(), spinner.clone()), env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let dark_scene = ui.render(env).expect("dark");
        assert_eq!(dark_scene.phases[0].objects.len(), 2);

        ui.update(&Provide::new(ControlPalette::light(), spinner.clone()), env);
        let _ = ui.poll(env);
        let light_scene = ui.render(env).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );

        ui.update(&Provide::new(trackless, spinner), env);
        let _ = ui.poll(env);
        let trackless_scene = ui.render(env).expect("trackless");
        assert_eq!(trackless_scene.phases[0].objects.len(), 1);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_spinner = Spinner::new().running(false);
        let mut shadow_ui = StandaloneUi::new();
        shadow_ui.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(trackless, shadow_spinner.clone()),
            ),
            env,
        );
        let _ = shadow_ui.poll(env);
        shadow_ui.layout(bounds, env);
        let shadow_1 = shadow_ui.render(env).expect("shadow 1");
        assert_eq!(shadow_1.phases[0].objects.len(), 1);

        shadow_ui.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(trackless, shadow_spinner),
            ),
            env,
        );
        let _ = shadow_ui.poll(env);
        let shadow_2 = shadow_ui.render(env).expect("shadow 2");
        assert_eq!(
            shadow_1.phases[0].objects[0].texture,
            shadow_2.phases[0].objects[0].texture
        );

        // Explicit .palette(&dark) ignores ancestor Provide switches.
        let explicit = Spinner::new()
            .palette(&ControlPalette::dark())
            .running(false);
        let mut exp_ui = StandaloneUi::new();
        exp_ui.update(&Provide::new(ControlPalette::dark(), explicit.clone()), env);
        let _ = exp_ui.poll(env);
        exp_ui.layout(bounds, env);
        let exp_dark = exp_ui.render(env).expect("exp dark");
        exp_ui.update(&Provide::new(trackless, explicit), env);
        let _ = exp_ui.poll(env);
        let exp_light = exp_ui.render(env).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), 2);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
