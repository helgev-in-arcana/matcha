//! Ratio bar and determinate/indeterminate progress control ([`Meter`], [`MeterVariant`],
//! and [`MeterStyle`]).
//!
//! `Meter` renders a rounded track framed by an optional hairline border with either a
//! clamped determinate fill bar (`[min..=max]` or `0.0..=1.0`) or a smoothly sliding
//! indeterminate segment driven by [`Widget::poll`] and `ctx.frame_time()`. When
//! determinate, `poll` returns [`NextPoll::Wait`] so idle frames consume zero CPU.

use std::ops::RangeInclusive;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, Mask, MeasureChildren, NextPoll, PollEffect,
    PollInfo, View, Widget,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{sanitize_finite, sanitize_measured, sanitize_non_negative};
use crate::model::resources::has_positive_xy;
use crate::model::{Color, CornerRadius, PaintSink, ShapeStyle, Visual};

use super::style::ControlPalette;

const INDETERMINATE_PERIOD_SECS: f32 = 1.4;
const INDETERMINATE_SEGMENT_RATIO: f32 = 0.35;
const INDETERMINATE_INITIAL_OFFSET: f32 = 0.25;

/// Semantic color variant for [`Meter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MeterVariant {
    /// Primary accent fill (default).
    #[default]
    Accent,
    /// Positive / completion semantic fill.
    Success,
    /// Cautionary semantic fill.
    Warning,
    /// Destructive / error semantic fill.
    Danger,
    /// Informational semantic fill.
    Info,
}

/// Visual and dimensional styling descriptor for [`Meter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeterStyle {
    /// Bar height in logical pixels (default `8.0`).
    pub height: f32,
    /// Minimum negotiated width in logical pixels (default `60.0`).
    pub min_width: f32,
    /// Preferred negotiated width in logical pixels (default `200.0`).
    pub preferred_width: f32,
    /// Track and fill corner radii (default `CornerRadius::all(999.0)`).
    pub radius: CornerRadius,
    /// Track background fill color.
    pub track_color: Color,
    /// Track border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Track border color.
    pub border_color: Color,
    /// Active fill bar color.
    pub fill_color: Color,
}

impl MeterStyle {
    /// Derives a [`MeterStyle`] for `variant` from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette, variant: MeterVariant) -> Self {
        let fill_color = match variant {
            MeterVariant::Accent => palette.accent,
            MeterVariant::Success => palette.success,
            MeterVariant::Warning => palette.warning,
            MeterVariant::Danger => palette.danger,
            MeterVariant::Info => palette.info,
        };
        Self {
            height: 8.0,
            min_width: 60.0,
            preferred_width: 200.0,
            radius: CornerRadius::all(999.0),
            track_color: palette.well,
            border_width: 1.0,
            border_color: palette.border,
            fill_color,
        }
    }
}

impl Default for MeterStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark(), MeterVariant::Accent)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum MeterMode {
    Determinate(f32),
    Indeterminate,
}

/// Ratio bar and determinate/indeterminate progress leaf [`View`].
///
/// Measures `(min_width, height)` / `(preferred_width, height)` / `(UNBOUNDED, height)`
/// so it stretches cleanly across horizontal space while keeping a fixed intrinsic height
/// under proposal-based layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Meter {
    mode: MeterMode,
    palette: ControlPalette,
    variant: MeterVariant,
    custom_style: Option<MeterStyle>,
    height_override: Option<f32>,
    key: Option<u64>,
    label: Option<String>,
}

impl Meter {
    /// Creates a determinate `Meter` showing `value` normalized within `range`.
    ///
    /// Non-finite endpoints fall back cleanly (`0.0..=1.0`), inverted ranges are normalized,
    /// and the resulting fraction is clamped into `[0.0, 1.0]`.
    #[must_use]
    pub fn new(value: f32, range: RangeInclusive<f32>) -> Self {
        Self::from_mode(MeterMode::Determinate(compute_fraction(value, range)))
    }

    /// Creates a determinate `Meter` from a normalized fraction in `0.0..=1.0`.
    #[must_use]
    pub fn fraction(fraction: f32) -> Self {
        Self::new(fraction, 0.0..=1.0)
    }

    /// Creates an animated indeterminate progress `Meter`.
    #[must_use]
    pub fn indeterminate() -> Self {
        Self::from_mode(MeterMode::Indeterminate)
    }

    #[must_use]
    fn from_mode(mode: MeterMode) -> Self {
        Self {
            mode,
            palette: ControlPalette::dark(),
            variant: MeterVariant::Accent,
            custom_style: None,
            height_override: None,
            key: None,
            label: None,
        }
    }

    /// Selects a semantic [`MeterVariant`], preserving any previously chosen palette.
    #[must_use]
    pub fn variant(mut self, variant: MeterVariant) -> Self {
        self.variant = variant;
        self.custom_style = None;
        self
    }

    /// Applies `palette`, preserving any previously chosen [`MeterVariant`].
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        self.palette = *palette;
        self.custom_style = None;
        self
    }

    /// Overrides the full [`MeterStyle`] explicitly.
    #[must_use]
    pub fn style(mut self, style: MeterStyle) -> Self {
        self.custom_style = Some(style);
        self.height_override = None;
        self
    }

    /// Overrides the bar height in logical pixels (sanitized to finite non-negative).
    #[must_use]
    pub fn height(mut self, height: f32) -> Self {
        self.height_override = Some(sanitize_non_negative(height));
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

    #[must_use]
    fn resolved_style(&self) -> MeterStyle {
        let mut style = self
            .custom_style
            .unwrap_or_else(|| MeterStyle::from_palette(&self.palette, self.variant));
        if let Some(height) = self.height_override {
            style.height = height;
        }
        style
    }
}

impl View for Meter {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        MeterWidget {
            mode: self.mode,
            style: self.resolved_style(),
            anim_anchor: NextPoll::Wait,
            phase: 0.0,
        }
    }
}

struct MeterWidget {
    mode: MeterMode,
    style: MeterStyle,
    anim_anchor: NextPoll,
    phase: f32,
}

impl Widget for MeterWidget {
    type V = Meter;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next_style = view.resolved_style();
        let layout_changed = sanitize_non_negative(self.style.height)
            != sanitize_non_negative(next_style.height)
            || sanitize_non_negative(self.style.min_width)
                != sanitize_non_negative(next_style.min_width)
            || sanitize_non_negative(self.style.preferred_width)
                != sanitize_non_negative(next_style.preferred_width);
        let render_changed = layout_changed || self.mode != view.mode || self.style != next_style;

        if matches!(view.mode, MeterMode::Determinate(_)) {
            self.anim_anchor = NextPoll::Wait;
            self.phase = 0.0;
        }
        self.mode = view.mode;
        self.style = next_style;

        let mut dirty = Dirty::empty();
        if layout_changed {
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
        let (dirty, next_poll) = match self.mode {
            MeterMode::Indeterminate => {
                let now = ctx.frame_time();
                let elapsed = match self.anim_anchor {
                    NextPoll::WaitUntil(anchor) => {
                        now.saturating_duration_since(anchor).as_secs_f32()
                    }
                    NextPoll::Wait | NextPoll::Poll => {
                        self.anim_anchor = NextPoll::WaitUntil(now);
                        0.0
                    }
                };
                let next_phase = if elapsed.is_finite() && elapsed >= 0.0 {
                    (elapsed / INDETERMINATE_PERIOD_SECS).rem_euclid(1.0)
                } else {
                    0.0
                };
                self.phase = next_phase;
                (Dirty::RENDER, NextPoll::Poll)
            }
            MeterMode::Determinate(_) => {
                self.anim_anchor = NextPoll::Wait;
                self.phase = 0.0;
                (Dirty::empty(), NextPoll::Wait)
            }
        };

        merge_poll_effect(info, dirty, next_poll)
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let h = sanitize_non_negative(self.style.height);
        let min_w = sanitize_non_negative(self.style.min_width);
        let pref_w = sanitize_non_negative(self.style.preferred_width).max(min_w);
        sanitize_measured(
            Bounds::xy(min_w, h),
            Bounds::xy(pref_w, h),
            Bounds::new(Constraints::UNBOUNDED, h, 0.0),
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

        let track_shape = ShapeStyle::rounded_corners(self.style.radius);
        if !self.style.track_color.is_transparent() {
            track_shape
                .clone()
                .fill(self.style.track_color)
                .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        }

        if !self.style.fill_color.is_transparent() {
            let track_clip = track_shape.clip_mask(bounds, ctx);
            let fill_shape = ShapeStyle::rounded_corners(self.style.radius)
                .fill(self.style.fill_color);

            match self.mode {
                MeterMode::Determinate(fraction) => {
                    let fill_w = (bounds.x * fraction).clamp(0.0, bounds.x);
                    if fill_w > 0.0 {
                        paint_masked_visual_at(
                            &fill_shape,
                            Bounds::xy(fill_w, bounds.y),
                            [0.0, 0.0],
                            track_clip.as_ref(),
                            ctx,
                            &mut draw,
                        );
                    }
                }
                MeterMode::Indeterminate => {
                    let seg_w = (bounds.x * INDETERMINATE_SEGMENT_RATIO)
                        .clamp(bounds.y.min(bounds.x), bounds.x);
                    if seg_w > 0.0 {
                        let t = (self.phase + INDETERMINATE_INITIAL_OFFSET).rem_euclid(1.0);
                        let eased = smoothstep(t);
                        let seg_x = -seg_w + (bounds.x + seg_w) * eased;
                        paint_masked_visual_at(
                            &fill_shape,
                            Bounds::xy(seg_w, bounds.y),
                            [seg_x, 0.0],
                            track_clip.as_ref(),
                            ctx,
                            &mut draw,
                        );
                    }
                }
            }
        }

        let bw = sanitize_non_negative(self.style.border_width);
        if bw > 0.0 && !self.style.border_color.is_transparent() {
            track_shape
                .stroke(bw, self.style.border_color)
                .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        }

        draw
    }
}

#[inline]
#[must_use]
fn compute_fraction(value: f32, range: RangeInclusive<f32>) -> f32 {
    let a = sanitize_finite(*range.start(), 0.0);
    let b = sanitize_finite(*range.end(), 1.0);
    let (min, max) = if a <= b { (a, b) } else { (b, a) };
    if !value.is_finite() {
        return 0.0;
    }
    let span = max - min;
    if !span.is_finite() || span <= 0.0 {
        return if value >= max { 1.0 } else { 0.0 };
    }
    let clamped = value.clamp(min, max);
    let frac = (clamped - min) / span;
    if !frac.is_finite() || frac <= 0.0 {
        0.0
    } else if frac >= 1.0 {
        1.0
    } else {
        frac
    }
}

#[inline]
#[must_use]
fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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

fn paint_masked_visual_at(
    visual: &impl Visual,
    size: Bounds,
    offset: [f32; 2],
    mask: Option<&Mask>,
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let mut sub = Draw::default();
    visual.paint(size, ctx, &mut PaintSink::new(&mut sub));
    let translation = if offset[0] != 0.0 || offset[1] != 0.0 {
        Some(Matrix4::new_translation(&Vector3::new(offset[0], offset[1], 0.0)))
    } else {
        None
    };
    for paint in &mut sub.color {
        if let Some(t) = translation {
            paint.transform = t * paint.transform;
        }
        if let Some(m) = mask {
            paint.mask = Some(m.clone());
        }
    }
    out.color.extend(sub.color);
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
    fn meter_fraction_clamping_and_range_sanitization() {
        assert_eq!(Meter::new(50.0, 0.0..=100.0).mode, MeterMode::Determinate(0.5));
        assert_eq!(Meter::new(-10.0, 0.0..=100.0).mode, MeterMode::Determinate(0.0));
        assert_eq!(Meter::new(150.0, 0.0..=100.0).mode, MeterMode::Determinate(1.0));
        assert_eq!(Meter::new(25.0, 100.0..=0.0).mode, MeterMode::Determinate(0.25));
        assert_eq!(Meter::new(f32::NAN, 0.0..=100.0).mode, MeterMode::Determinate(0.0));
        assert_eq!(Meter::new(5.0, 5.0..=5.0).mode, MeterMode::Determinate(1.0));
        assert_eq!(Meter::new(4.0, 5.0..=5.0).mode, MeterMode::Determinate(0.0));

        assert_eq!(Meter::fraction(0.75).mode, MeterMode::Determinate(0.75));
        assert_eq!(Meter::fraction(-0.5).mode, MeterMode::Determinate(0.0));
        assert_eq!(Meter::fraction(2.0).mode, MeterMode::Determinate(1.0));
        assert_eq!(Meter::indeterminate().mode, MeterMode::Indeterminate);
    }

    #[test]
    fn meter_variant_palette_commutativity_and_height_override() {
        let light = ControlPalette::light();
        let a = Meter::fraction(0.4)
            .palette(&light)
            .variant(MeterVariant::Success);
        let b = Meter::fraction(0.4)
            .variant(MeterVariant::Success)
            .palette(&light);
        assert_eq!(a.resolved_style(), b.resolved_style());
        assert_eq!(a.resolved_style().fill_color, light.success);

        let dark = ControlPalette::dark();
        assert_eq!(
            MeterStyle::from_palette(&dark, MeterVariant::Accent).fill_color,
            dark.accent
        );
        assert_eq!(
            MeterStyle::from_palette(&dark, MeterVariant::Success).fill_color,
            dark.success
        );
        assert_eq!(
            MeterStyle::from_palette(&dark, MeterVariant::Warning).fill_color,
            dark.warning
        );
        assert_eq!(
            MeterStyle::from_palette(&dark, MeterVariant::Danger).fill_color,
            dark.danger
        );
        assert_eq!(
            MeterStyle::from_palette(&dark, MeterVariant::Info).fill_color,
            dark.info
        );

        let tall = Meter::fraction(0.5)
            .height(14.0)
            .palette(&light)
            .key(19)
            .label("upload-progress");
        assert_eq!(tall.resolved_style().height, 14.0);
        assert_eq!(View::key(&tall), Some(19));
        assert_eq!(View::label(&tall), Some("upload-progress"));
    }

    #[test]
    fn meter_measure_is_proposal_safe_and_renders_determinate_layers() {
        use crate::layout::{Empty, LayoutExt, column};
        use crate::metrics::CrossAlign;

        let observed = Arc::new(Mutex::new(None));
        let meter = Meter::fraction(0.5);
        let probe = MeasureProbe {
            constraints: Constraints::from_max_bounds(Bounds::xy(400.0, 1000.0)),
            observed: Arc::clone(&observed),
            child: meter,
        };
        let page = column()
            .cross_align(CrossAlign::Stretch)
            .child(probe)
            .child(Empty::new().sized_px(300.0, 800.0));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&page, env, &mut services);
        let summary = poll::poll(&mut tree, env, &mut services);
        assert_eq!(summary.next_poll, NextPoll::Wait);

        layout::layout(&mut tree, Bounds::xy(300.0, 1000.0), env, &mut services);
        let m = observed.lock().expect("probe lock").expect("measured");
        assert_eq!(m.min, Bounds::xy(60.0, 8.0));
        assert_eq!(m.preferred, Bounds::xy(200.0, 8.0));
        assert_eq!(m.max, Bounds::new(Constraints::UNBOUNDED, 8.0, 0.0));

        // 0% renders track + border (2 objects); 50% renders track + clipped fill + border (3).
        let mut leaf_tree = Tree::new();
        leaf_tree.update(&Meter::fraction(0.0), env, &mut services);
        let _ = poll::poll(&mut leaf_tree, env, &mut services);
        layout::layout(&mut leaf_tree, Bounds::xy(200.0, 8.0), env, &mut services);
        let empty_scene = render::render(&mut leaf_tree, env, &mut services).expect("render 0%");
        assert_eq!(empty_scene.phases[0].objects.len(), 2);

        leaf_tree.update(&Meter::fraction(0.5), env, &mut services);
        let _ = poll::poll(&mut leaf_tree, env, &mut services);
        layout::layout(&mut leaf_tree, Bounds::xy(200.0, 8.0), env, &mut services);
        let half_scene = render::render(&mut leaf_tree, env, &mut services).expect("render 50%");
        assert_eq!(half_scene.phases[0].objects.len(), 3);
        assert!(half_scene.phases[0].objects[1].mask.is_some());
    }

    #[test]
    fn indeterminate_meter_polls_with_frame_time_and_stops_when_determinate() {
        let base_env = FrameEnv::default();
        let t0 = base_env.frame_time;
        let mut services = Services::new();
        let mut tree = Tree::new();

        tree.update(&Meter::indeterminate(), base_env, &mut services);
        let s0 = poll::poll(&mut tree, base_env, &mut services);
        assert_eq!(s0.next_poll, NextPoll::Poll);
        assert!(s0.dirty.contains(Dirty::RENDER));
        layout::layout(&mut tree, Bounds::xy(200.0, 8.0), base_env, &mut services);
        let scene0 = render::render(&mut tree, base_env, &mut services).expect("render t0");
        assert_eq!(scene0.phases[0].objects.len(), 3);
        assert!(scene0.phases[0].objects[1].mask.is_some());

        // Advance frame time by 350ms -> sliding bar transform moves horizontally.
        let env1 = base_env.with_frame_time(t0 + Duration::from_millis(350));
        let s1 = poll::poll(&mut tree, env1, &mut services);
        assert_eq!(s1.next_poll, NextPoll::Poll);
        assert!(s1.dirty.contains(Dirty::RENDER));
        let scene1 = render::render(&mut tree, env1, &mut services).expect("render t1");
        assert_ne!(
            scene0.phases[0].objects[1].transform,
            scene1.phases[0].objects[1].transform
        );

        // Switching to determinate stops polling immediately (zero idle CPU).
        tree.update(&Meter::fraction(1.0), env1, &mut services);
        let s2 = poll::poll(&mut tree, env1, &mut services);
        assert_eq!(s2.next_poll, NextPoll::Wait);
    }
}
