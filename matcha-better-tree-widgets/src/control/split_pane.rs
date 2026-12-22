//! Resizable two-pane split container control ([`SplitPane`] and [`SplitPaneStyle`]).
//!
//! `SplitPane` divides its allocated [`Bounds`] between two child [`View`]s along
//! [`Axis::Horizontal`] (left | right) or [`Axis::Vertical`] (top / bottom) separated by a
//! draggable, keyboard-focusable divider strip. Both uncontrolled
//! ([`SplitPane::initial_ratio`]) and controlled ([`SplitPane::ratio`] +
//! [`SplitPane::on_ratio_change`]) sizing modes are supported cleanly.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, PointerCapture, Presence, Propagation,
    View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::SharedCallback;
use crate::metrics::{
    Axis, AxisMeasured, sanitize_finite, sanitize_limit, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::{Color, ShapeStyle};

use super::style::{ControlPalette, FOCUS_RING_WIDTH, paint_visual_at};

const DEFAULT_RATIO: f32 = 0.5;
const DEFAULT_MIN_PANE: f32 = 48.0;
const KEYBOARD_RATIO_STEP: f32 = 0.05;
const HOVER_STRIP_ALPHA: f32 = 0.18;

/// Visual and dimensional styling descriptor for [`SplitPane`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitPaneStyle {
    /// Interactive divider strip thickness along the split axis in logical pixels (default `6.0`).
    pub divider_thickness: f32,
    /// Center hairline stroke thickness in logical pixels (default `1.0`).
    pub line_thickness: f32,
    /// Length of the centered grip pill along the cross axis in logical pixels (default `28.0`).
    pub grip_length: f32,
    /// Resting hairline divider color.
    pub divider_color: Color,
    /// Divider color while hovered.
    pub divider_hover_color: Color,
    /// Divider color while actively dragged.
    pub divider_dragging_color: Color,
    /// Centered grip pill color at rest and hover.
    pub grip_color: Color,
    /// Keyboard focus-visible outline ring color drawn around the divider strip.
    pub focus_ring_color: Color,
}

impl SplitPaneStyle {
    /// Constructs a [`SplitPaneStyle`] derived from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            divider_thickness: 6.0,
            line_thickness: 1.0,
            grip_length: 28.0,
            divider_color: palette.border,
            divider_hover_color: palette.border_strong,
            divider_dragging_color: palette.accent,
            grip_color: palette.text_muted,
            focus_ring_color: palette.focus_ring,
        }
    }
}

impl Default for SplitPaneStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum RatioMode {
    Initial(f32),
    Controlled(f32),
}

/// Resizable two-child split container [`View`] along [`Axis::Horizontal`] or [`Axis::Vertical`].
///
/// Supports both uncontrolled sizing (default [`Self::initial_ratio`] of `0.5`) and controlled
/// sizing ([`Self::ratio`] paired with [`Self::on_ratio_change`]).
#[derive(Clone)]
pub struct SplitPane<A: View, B: View> {
    axis: Axis,
    first: A,
    second: B,
    ratio: RatioMode,
    min_first: f32,
    min_second: f32,
    style: Option<SplitPaneStyle>,
    on_ratio_change: Option<SharedCallback<f32>>,
    key: Option<u64>,
    label: Option<String>,
}

impl<A: View + fmt::Debug, B: View + fmt::Debug> fmt::Debug for SplitPane<A, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplitPane")
            .field("axis", &self.axis)
            .field("first", &self.first)
            .field("second", &self.second)
            .field("ratio", &self.ratio)
            .field("min_first", &self.min_first)
            .field("min_second", &self.min_second)
            .field("style", &self.style)
            .field("has_on_ratio_change", &self.on_ratio_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl<A: View, B: View> SplitPane<A, B> {
    /// Creates a `SplitPane` dividing `first` and `second` along `axis`.
    ///
    /// Defaults to uncontrolled ratio `0.5`, `min_first = 48.0`, and `min_second = 48.0`.
    #[must_use]
    pub fn new(axis: Axis, first: A, second: B) -> Self {
        Self {
            axis,
            first,
            second,
            ratio: RatioMode::Initial(DEFAULT_RATIO),
            min_first: DEFAULT_MIN_PANE,
            min_second: DEFAULT_MIN_PANE,
            style: None,
            on_ratio_change: None,
            key: None,
            label: None,
        }
    }

    /// Creates a horizontal `SplitPane` arranging `first` (left) and `second` (right).
    #[must_use]
    pub fn horizontal(first: A, second: B) -> Self {
        Self::new(Axis::Horizontal, first, second)
    }

    /// Creates a vertical `SplitPane` arranging `first` (top) and `second` (bottom).
    #[must_use]
    pub fn vertical(first: A, second: B) -> Self {
        Self::new(Axis::Vertical, first, second)
    }

    /// Configures uncontrolled initial split ratio in `0.0..=1.0` (applied on initial build;
    /// subsequent user drags persist across view rebuilds).
    #[must_use]
    pub fn initial_ratio(mut self, ratio: f32) -> Self {
        self.ratio = RatioMode::Initial(sanitize_ratio(ratio));
        self
    }

    /// Configures a controlled split ratio in `0.0..=1.0`.
    ///
    /// External updates drive layout directly; divider drags and keyboard adjustments report
    /// proposed ratios via [`Self::on_ratio_change`] without fighting the caller.
    #[must_use]
    pub fn ratio(mut self, ratio: f32) -> Self {
        self.ratio = RatioMode::Controlled(sanitize_ratio(ratio));
        self
    }

    /// Sets the minimum logical pixel extent of the first pane (default `48.0`).
    #[must_use]
    pub fn min_first(mut self, min: f32) -> Self {
        self.min_first = sanitize_non_negative(min);
        self
    }

    /// Sets the minimum logical pixel extent of the second pane (default `48.0`).
    #[must_use]
    pub fn min_second(mut self, min: f32) -> Self {
        self.min_second = sanitize_non_negative(min);
        self
    }

    /// Replaces the [`SplitPaneStyle`].
    #[must_use]
    pub fn style(mut self, style: SplitPaneStyle) -> Self {
        self.style = Some(style);
        self
    }

    /// Derives the [`SplitPaneStyle`] from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(SplitPaneStyle::from_palette(palette))
    }

    /// Registers a callback invoked whenever pointer dragging or keyboard nudging produces a
    /// new clamped split ratio in `0.0..=1.0`.
    #[must_use]
    pub fn on_ratio_change(
        mut self,
        callback: impl Fn(f32) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_ratio_change = Some(Arc::new(callback));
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

impl<A: View, B: View> View for SplitPane<A, B> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let (ratio, controlled_ratio) = match self.ratio {
            RatioMode::Initial(r) => (r, None),
            RatioMode::Controlled(r) => (r, Some(r)),
        };
        SplitPaneWidget {
            axis: self.axis,
            ratio,
            controlled_ratio,
            min_first: self.min_first,
            min_second: self.min_second,
            style: self.style,
            on_ratio_change: self.on_ratio_change.clone(),
            divider_hovered: false,
            focus_presence: Presence::None,
            focus_reason: None,
            drag: None,
            _views: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.first);
        children.child(&self.second);
    }
}

#[derive(Debug, Clone, Copy)]
struct DividerDrag {
    grab_offset: f32,
    last_emitted: f32,
}

#[derive(Debug, Clone, Copy)]
struct SplitGeometry {
    divider: f32,
    usable: f32,
    first_len: f32,
    divider_start: f32,
    second_start: f32,
    second_len: f32,
    cross: f32,
}

impl SplitGeometry {
    #[must_use]
    fn compute(
        axis: Axis,
        bounds: Bounds,
        ratio: f32,
        divider_thickness: f32,
        min_first: f32,
        min_second: f32,
    ) -> Option<Self> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let total = sanitize_non_negative(axis.main_of(bounds));
        let cross = sanitize_non_negative(axis.cross_of(bounds));
        if total <= 0.0 || cross <= 0.0 {
            return None;
        }
        let divider = sanitize_non_negative(divider_thickness).min(total);
        let usable = (total - divider).max(0.0);
        let min_first = sanitize_non_negative(min_first);
        let min_second = sanitize_non_negative(min_second);

        let first_len = resolve_first_extent(usable, ratio, min_first, min_second);
        let second_len = (usable - first_len).max(0.0);
        let divider_start = first_len;
        let second_start = first_len + divider;

        Some(Self {
            divider,
            usable,
            first_len,
            divider_start,
            second_start,
            second_len,
            cross,
        })
    }

    #[must_use]
    fn contains_divider_point(&self, axis: Axis, pos: [f32; 2]) -> bool {
        let (main, cross) = match axis {
            Axis::Horizontal => (pos[0], pos[1]),
            Axis::Vertical => (pos[1], pos[0]),
        };
        main.is_finite()
            && cross.is_finite()
            && (0.0..=self.cross).contains(&cross)
            && (self.divider_start..=(self.divider_start + self.divider)).contains(&main)
    }

    #[must_use]
    fn clamp_ratio(&self, candidate_ratio: f32, min_first: f32, min_second: f32) -> f32 {
        if self.usable <= 0.0 {
            return sanitize_ratio(candidate_ratio);
        }
        let first_len = resolve_first_extent(self.usable, candidate_ratio, min_first, min_second);
        sanitize_ratio(first_len / self.usable)
    }

    #[must_use]
    fn ratio_from_divider_start(
        &self,
        desired_start: f32,
        min_first: f32,
        min_second: f32,
    ) -> f32 {
        if self.usable <= 0.0 {
            return DEFAULT_RATIO;
        }
        let raw_ratio = sanitize_finite(desired_start, 0.0) / self.usable;
        self.clamp_ratio(raw_ratio, min_first, min_second)
    }
}

struct SplitPaneWidget<A: View, B: View> {
    axis: Axis,
    ratio: f32,
    controlled_ratio: Option<f32>,
    min_first: f32,
    min_second: f32,
    style: Option<SplitPaneStyle>,
    on_ratio_change: Option<SharedCallback<f32>>,
    divider_hovered: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    drag: Option<DividerDrag>,
    _views: PhantomData<fn() -> (A, B)>,
}

impl<A: View, B: View> SplitPaneWidget<A, B> {
    #[inline]
    #[must_use]
    fn layout_style(&self) -> SplitPaneStyle {
        self.style.unwrap_or_default()
    }

    #[must_use]
    fn resolve_render_style(&self, ctx: &mut Context<'_>) -> SplitPaneStyle {
        match self.style {
            Some(style) => style,
            None => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                SplitPaneStyle::from_palette(&palette)
            }
        }
    }
    #[must_use]
    fn effective_ratio(&self) -> f32 {
        self.controlled_ratio.unwrap_or(self.ratio)
    }

    #[must_use]
    fn focus_visible(&self) -> bool {
        self.focus_presence.is_direct()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    #[must_use]
    fn current_capture(&self) -> PointerCapture {
        if self.drag.is_some() {
            PointerCapture::Exclusive
        } else {
            PointerCapture::None
        }
    }

    #[must_use]
    fn resize_cursor(&self) -> CursorIcon {
        match self.axis {
            Axis::Horizontal => CursorIcon::ResizeHorizontal,
            Axis::Vertical => CursorIcon::ResizeVertical,
        }
    }

    #[must_use]
    fn geometry(&self, bounds: Bounds) -> Option<SplitGeometry> {
        SplitGeometry::compute(
            self.axis,
            bounds,
            self.effective_ratio(),
            self.layout_style().divider_thickness,
            self.min_first,
            self.min_second,
        )
    }

    #[must_use]
    fn main_coord(&self, pos: [f32; 2]) -> f32 {
        match self.axis {
            Axis::Horizontal => pos[0],
            Axis::Vertical => pos[1],
        }
    }

    fn apply_proposed_ratio(&mut self, next_ratio: f32, last_emitted: Option<f32>) -> (Dirty, bool) {
        let baseline = last_emitted.unwrap_or_else(|| self.effective_ratio());
        if (next_ratio - baseline).abs() <= 1e-6 {
            return (Dirty::empty(), false);
        }
        let dirty = if self.controlled_ratio.is_none() {
            self.ratio = next_ratio;
            Dirty::LAYOUT | Dirty::RENDER
        } else {
            Dirty::empty()
        };
        if let Some(cb) = &self.on_ratio_change {
            cb(next_ratio);
        }
        (dirty, true)
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        let Some(geom) = self.geometry(bounds) else {
            return InputEffect::default();
        };

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(pos) = event.mouse_position() else {
                    return InputEffect::default();
                };
                if !geom.contains_divider_point(self.axis, pos) {
                    return InputEffect::default();
                }
                let grab_offset = self.main_coord(pos) - geom.divider_start;
                self.drag = Some(DividerDrag {
                    grab_offset,
                    last_emitted: self.effective_ratio(),
                });
                InputEffect {
                    dirty: Dirty::RENDER,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Exclusive,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(drag) = self.drag.take() else {
                    return InputEffect::default();
                };
                let mut dirty = Dirty::RENDER;
                if let Some(pos) = event.mouse_position() {
                    let desired_start = self.main_coord(pos) - drag.grab_offset;
                    let next_ratio = geom.ratio_from_divider_start(
                        desired_start,
                        self.min_first,
                        self.min_second,
                    );
                    let (change_dirty, _) =
                        self.apply_proposed_ratio(next_ratio, Some(drag.last_emitted));
                    dirty |= change_dirty;
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            None | Some(MouseInput::Moved { .. }) => {
                let Some(drag) = self.drag else {
                    return InputEffect::default();
                };
                let mut dirty = Dirty::empty();
                if let Some(pos) = event.mouse_position() {
                    let desired_start = self.main_coord(pos) - drag.grab_offset;
                    let next_ratio = geom.ratio_from_divider_start(
                        desired_start,
                        self.min_first,
                        self.min_second,
                    );
                    let (change_dirty, emitted) =
                        self.apply_proposed_ratio(next_ratio, Some(drag.last_emitted));
                    dirty |= change_dirty;
                    if emitted && let Some(active) = &mut self.drag {
                        active.last_emitted = next_ratio;
                    }
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Exclusive,
                }
            }
            _ if self.drag.is_some() => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::Exclusive,
            },
            _ => InputEffect::default(),
        }
    }

    fn handle_keyboard(&mut self, bounds: Bounds, key: &KeyInput) -> InputEffect {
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

        let current = self.effective_ratio();
        let candidate = match (self.axis, key.logical_key()) {
            (Axis::Horizontal, Key::Named(NamedKey::ArrowLeft))
            | (Axis::Vertical, Key::Named(NamedKey::ArrowUp)) => current - KEYBOARD_RATIO_STEP,
            (Axis::Horizontal, Key::Named(NamedKey::ArrowRight))
            | (Axis::Vertical, Key::Named(NamedKey::ArrowDown)) => current + KEYBOARD_RATIO_STEP,
            (_, Key::Named(NamedKey::Home)) => 0.0,
            (_, Key::Named(NamedKey::End)) => 1.0,
            _ => {
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Continue,
                    capture: self.current_capture(),
                };
            }
        };

        let next_ratio = if let Some(geom) = self.geometry(bounds) {
            geom.clamp_ratio(candidate, self.min_first, self.min_second)
        } else {
            sanitize_ratio(candidate)
        };
        let (dirty, _) = self.apply_proposed_ratio(next_ratio, None);

        InputEffect {
            dirty,
            propagation: Propagation::Stop,
            capture: self.current_capture(),
        }
    }
}

impl<A: View, B: View> Widget for SplitPaneWidget<A, B> {
    type V = SplitPane<A, B>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.on_ratio_change = view.on_ratio_change.clone();

        let prev_divider = self.layout_style().divider_thickness;
        let next_divider = view.style.unwrap_or_default().divider_thickness;
        let mut layout_changed = self.axis != view.axis
            || self.min_first != view.min_first
            || self.min_second != view.min_second
            || prev_divider != next_divider;

        match view.ratio {
            RatioMode::Controlled(r) => {
                if self.controlled_ratio != Some(r) {
                    self.controlled_ratio = Some(r);
                    self.ratio = r;
                    layout_changed = true;
                }
            }
            RatioMode::Initial(_) => {
                self.controlled_ratio = None;
            }
        }

        let render_changed = self.style != view.style;

        self.axis = view.axis;
        self.min_first = view.min_first;
        self.min_second = view.min_second;
        self.style = view.style;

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
        if self.drag.is_some() {
            return Some(self.resize_cursor());
        }
        let geom = self.geometry(bounds)?;
        let pos = ray.intersect_xy()?;
        geom.contains_divider_point(self.axis, pos)
            .then(|| self.resize_cursor())
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        if bounds.z < 0.0 {
            return false;
        }
        let Some(geom) = self.geometry(bounds) else {
            return false;
        };
        ray.intersect_xy()
            .is_some_and(|pos| geom.contains_divider_point(self.axis, pos))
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
            DeviceEventData::Keyboard(key) => self.handle_keyboard(bounds, key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                let hovered = presence.is_direct();
                if self.divider_hovered != hovered {
                    self.divider_hovered = hovered;
                    return Dirty::RENDER;
                }
                Dirty::empty()
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                let prev_ring = self.focus_visible();
                self.focus_presence = presence;
                self.focus_reason = Some(reason);
                if self.focus_visible() != prev_ring {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::CaptureLost => {
                if self.drag.take().is_some() {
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
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let [_, raw_max_main] = sanitize_range(self.axis.main_range(constraints));
        let [_, raw_max_cross] = sanitize_range(self.axis.cross_range(constraints));
        let max_main = sanitize_limit(raw_max_main);
        let max_cross = sanitize_limit(raw_max_cross);
        let divider = sanitize_non_negative(self.layout_style().divider_thickness);

        let (first_main_max, second_main_max) = if max_main.is_finite() {
            let eff_div = divider.min(max_main);
            let usable = (max_main - eff_div).max(0.0);
            let first = resolve_first_extent(
                usable,
                self.effective_ratio(),
                self.min_first,
                self.min_second,
            );
            (first, (usable - first).max(0.0))
        } else {
            (Constraints::UNBOUNDED, Constraints::UNBOUNDED)
        };

        let first_constraints =
            self.axis
                .constraints([0.0, first_main_max], [0.0, max_cross], constraints.z);
        let second_constraints =
            self.axis
                .constraints([0.0, second_main_max], [0.0, max_cross], constraints.z);

        let mut first_m = Measured::default();
        let mut second_m = Measured::default();
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if idx == 0 {
                first_m = child.measure(first_constraints, ctx);
            } else if idx == 1 {
                second_m = child.measure(second_constraints, ctx);
            }
            idx += 1;
        });

        let m0_main = self.axis.main_measured(first_m);
        let m1_main = self.axis.main_measured(second_m);
        let m0_cross = self.axis.cross_measured(first_m);
        let m1_cross = self.axis.cross_measured(second_m);

        let out_main = AxisMeasured::sanitized(
            m0_main.min + m1_main.min + divider,
            m0_main.preferred.max(self.min_first) + m1_main.preferred.max(self.min_second) + divider,
            Constraints::UNBOUNDED,
        );
        let out_cross = AxisMeasured::sanitized(
            m0_cross.min.max(m1_cross.min),
            m0_cross.preferred.max(m1_cross.preferred),
            Constraints::UNBOUNDED,
        );
        let out_z = AxisMeasured::sanitized(
            first_m.min.z.max(second_m.min.z),
            first_m.preferred.z.max(second_m.preferred.z),
            first_m.max.z.max(second_m.max.z),
        );

        self.axis.measured(out_main, out_cross, out_z)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let z = sanitize_non_negative(bounds.z);
        let Some(geom) = self.geometry(bounds) else {
            children.for_each(|_, mut child| {
                child.layout(Position::default(), ctx);
            });
            return LayoutEffect::Unchanged;
        };

        let first_bounds = self.axis.bounds(geom.first_len, geom.cross, z);
        let second_bounds = self.axis.bounds(geom.second_len, geom.cross, z);
        let second_offset = match self.axis {
            Axis::Horizontal => Vector3::new(geom.second_start, 0.0, 0.0),
            Axis::Vertical => Vector3::new(0.0, geom.second_start, 0.0),
        };

        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if idx == 0 {
                child.layout(
                    Position {
                        bounds: first_bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            } else if idx == 1 {
                child.layout(
                    Position {
                        bounds: second_bounds,
                        affine: Matrix4::new_translation(&second_offset),
                    },
                    ctx,
                );
            }
            idx += 1;
        });

        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let Some(geom) = self.geometry(bounds) else {
            return Draw::default();
        };

        let style = self.resolve_render_style(ctx);
        let mut draw = Draw::default();
        let dragging = self.drag.is_some();
        let line_color = if dragging {
            style.divider_dragging_color
        } else if self.divider_hovered {
            style.divider_hover_color
        } else {
            style.divider_color
        };

        // 1. Subtle hit-strip highlight while hovered or actively dragging.
        if dragging || self.divider_hovered {
            let strip_shape = ShapeStyle::rect().fill(line_color.with_alpha(HOVER_STRIP_ALPHA));
            let (strip_size, strip_offset) = match self.axis {
                Axis::Horizontal => (
                    Bounds::xy(geom.divider, geom.cross),
                    [geom.divider_start, 0.0],
                ),
                Axis::Vertical => (
                    Bounds::xy(geom.cross, geom.divider),
                    [0.0, geom.divider_start],
                ),
            };
            paint_visual_at(&strip_shape, strip_size, strip_offset, ctx, &mut draw);
        }

        // 2. Center hairline rule spanning the full cross extent.
        let line_t = sanitize_non_negative(style.line_thickness).min(geom.divider);
        if line_t > 0.0 {
            let line_shape = ShapeStyle::rect().fill(line_color);
            let line_main = geom.divider_start + (geom.divider - line_t) * 0.5;
            let (line_size, line_offset) = match self.axis {
                Axis::Horizontal => (Bounds::xy(line_t, geom.cross), [line_main, 0.0]),
                Axis::Vertical => (Bounds::xy(geom.cross, line_t), [0.0, line_main]),
            };
            paint_visual_at(&line_shape, line_size, line_offset, ctx, &mut draw);
        }

        // 3. Centered grip pill.
        let grip_len = sanitize_non_negative(style.grip_length).min(geom.cross);
        let grip_t = (geom.divider * 0.5).clamp(2.0, 4.0).min(geom.divider);
        if grip_len > 0.0 && grip_t > 0.0 {
            let grip_color = if dragging {
                style.divider_dragging_color
            } else {
                style.grip_color
            };
            let grip_shape = ShapeStyle::rounded(grip_t * 0.5).fill(grip_color);
            let grip_main = geom.divider_start + (geom.divider - grip_t) * 0.5;
            let grip_cross = (geom.cross - grip_len) * 0.5;
            let (grip_size, grip_offset) = match self.axis {
                Axis::Horizontal => (Bounds::xy(grip_t, grip_len), [grip_main, grip_cross]),
                Axis::Vertical => (Bounds::xy(grip_len, grip_t), [grip_cross, grip_main]),
            };
            paint_visual_at(&grip_shape, grip_size, grip_offset, ctx, &mut draw);
        }

        // 4. Keyboard focus-visible ring around the divider strip.
        if self.focus_visible() && geom.divider > 0.0 {
            let ring_shape = ShapeStyle::rounded(2.0)
                .stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
            let (ring_size, ring_offset) = match self.axis {
                Axis::Horizontal => (
                    Bounds::xy(geom.divider, geom.cross),
                    [geom.divider_start, 0.0],
                ),
                Axis::Vertical => (
                    Bounds::xy(geom.cross, geom.divider),
                    [0.0, geom.divider_start],
                ),
            };
            paint_visual_at(&ring_shape, ring_size, ring_offset, ctx, &mut draw);
        }

        draw
    }
}

fn sanitize_ratio(ratio: f32) -> f32 {
    sanitize_finite(ratio, DEFAULT_RATIO).clamp(0.0, 1.0)
}

fn resolve_first_extent(usable: f32, ratio: f32, min_first: f32, min_second: f32) -> f32 {
    if usable <= 0.0 {
        return 0.0;
    }
    let ratio = sanitize_ratio(ratio);
    let min_first = sanitize_non_negative(min_first);
    let min_second = sanitize_non_negative(min_second);
    let min_sum = min_first + min_second;
    if min_sum <= usable {
        let hi = (usable - min_second).max(min_first);
        (ratio * usable).clamp(min_first, hi)
    } else if min_sum > 0.0 {
        (usable * (min_first / min_sum)).clamp(0.0, usable)
    } else {
        (ratio * usable).clamp(0.0, usable)
    }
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
        Code, DeviceEventState, KeyboardState, Location, Modifiers,
    };

    use crate::layout::{Empty, SizedBox};
    use crate::metrics::Length;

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

    fn move_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = input::input(tree, &ev, env, services);
    }

    fn press_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("press");
        let _ = input::input(tree, &ev, env, services);
    }

    fn release_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("release");
        let _ = input::input(tree, &ev, env, services);
    }

    fn press_key(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        code: Code,
        logical_key: Key,
        env: FrameEnv,
        services: &mut Services,
    ) -> InputEffect {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key,
                text: None,
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("key");
        input::input(tree, &ev, env, services)
    }

    #[test]
    fn geometry_clamps_mins_and_falls_back_proportionally_when_narrow() {
        // total = 206, divider = 6 -> usable = 200. min_first = 40, min_second = 60.
        let g_lo =
            SplitGeometry::compute(Axis::Horizontal, Bounds::xy(206.0, 100.0), 0.0, 6.0, 40.0, 60.0)
                .expect("geom");
        assert_eq!(g_lo.first_len, 40.0);
        assert_eq!(g_lo.second_len, 160.0);

        let g_hi =
            SplitGeometry::compute(Axis::Horizontal, Bounds::xy(206.0, 100.0), 1.0, 6.0, 40.0, 60.0)
                .expect("geom");
        assert_eq!(g_hi.first_len, 140.0);
        assert_eq!(g_hi.second_len, 60.0);

        // Narrow total = 56, divider = 6 -> usable = 50 < 40 + 60 -> proportional 20 / 30!
        let g_narrow =
            SplitGeometry::compute(Axis::Horizontal, Bounds::xy(56.0, 100.0), 0.8, 6.0, 40.0, 60.0)
                .expect("geom");
        assert!((g_narrow.first_len - 20.0).abs() < 1e-4);
        assert!((g_narrow.second_len - 30.0).abs() < 1e-4);
    }

    #[test]
    fn uncontrolled_drag_updates_ratio_persists_across_rebuild_and_sets_resize_cursor() {
        let ratios = Arc::new(Mutex::new(Vec::<f32>::new()));
        let ratios_c = Arc::clone(&ratios);

        // Width = 206.0, default divider_thickness = 6.0 -> usable = 200.0.
        // initial_ratio = 0.5 -> divider spans [100.0, 106.0].
        let pane = SplitPane::horizontal(Empty::new(), Empty::new())
            .initial_ratio(0.5)
            .min_first(40.0)
            .min_second(40.0)
            .on_ratio_change(move |r| ratios_c.lock().expect("ratios").push(r))
            .key(9)
            .label("main-split");

        assert_eq!(View::key(&pane), Some(9));
        assert_eq!(View::label(&pane), Some("main-split"));
        assert!(format!("{pane:?}").contains("SplitPane"));

        let (mut tree, mut services, env) = setup_tree(&pane, Bounds::xy(206.0, 120.0));
        let mut device = DeviceEventState::default();

        // Hover inside pane 1 (x = 40) should NOT hit the divider or show resize cursor.
        move_mouse(&mut device, &mut tree, [40.0, 60.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);

        // Hover over divider strip (x = 103) sets ResizeHorizontal cursor.
        move_mouse(&mut device, &mut tree, [103.0, 60.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::ResizeHorizontal);

        // Drag +40px -> divider moves from 100 to 140 -> ratio = 140 / 200 = 0.7.
        press_mouse(&mut device, &mut tree, env, &mut services);
        move_mouse(&mut device, &mut tree, [143.0, 60.0], env, &mut services);
        release_mouse(&mut device, &mut tree, env, &mut services);

        let recorded = ratios.lock().expect("ratios").clone();
        assert_eq!(recorded.len(), 1);
        assert!((recorded[0] - 0.7).abs() < 1e-4);

        // Rebuilding with initial_ratio(0.5) preserves the uncontrolled dragged ratio (0.7).
        layout::layout(&mut tree, Bounds::xy(206.0, 120.0), env, &mut services);
        tree.update(&pane, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(206.0, 120.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        // Divider is now at [140, 146] -> hovering x = 143 shows ResizeHorizontal!
        move_mouse(&mut device, &mut tree, [143.0, 60.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::ResizeHorizontal);
    }

    #[test]
    fn controlled_mode_vertical_keyboard_nudging_and_modifier_guard() {
        let light = ControlPalette::light();
        let ratios = Arc::new(Mutex::new(Vec::<f32>::new()));
        let ratios_c = Arc::clone(&ratios);

        // Height = 206.0, divider = 6.0 -> usable = 200.0, controlled ratio = 0.5.
        let pane = SplitPane::vertical(Empty::new(), Empty::new())
            .ratio(0.5)
            .min_first(40.0)
            .min_second(40.0)
            .palette(&light)
            .on_ratio_change(move |r| ratios_c.lock().expect("ratios").push(r));
        assert_eq!(pane.style, Some(SplitPaneStyle::from_palette(&light)));

        let (mut tree, mut services, env) = setup_tree(&pane, Bounds::xy(160.0, 206.0));
        let mut device = DeviceEventState::default();

        // Vertical divider shows ResizeVertical cursor.
        move_mouse(&mut device, &mut tree, [80.0, 103.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::ResizeVertical);

        // Tab focuses the divider (triggers focus-visible ring in render).
        let scene_unfocused = render::render(&mut tree, env, &mut services).expect("render");
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            env,
            &mut services,
        );
        let scene_focused = render::render(&mut tree, env, &mut services).expect("render");
        assert!(
            scene_focused.phases[0].objects.len() > scene_unfocused.phases[0].objects.len(),
            "keyboard focus should render divider focus-visible ring"
        );

        // ArrowDown nudges vertical ratio 0.5 -> 0.55.
        let down_eff = press_key(
            &mut device,
            &mut tree,
            Code::ArrowDown,
            Key::Named(NamedKey::ArrowDown),
            env,
            &mut services,
        );
        assert_eq!(down_eff.propagation, Propagation::Stop);

        // Alt+ArrowDown must pass through with Propagation::Continue.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::ALT,
        )));
        let alt_eff = press_key(
            &mut device,
            &mut tree,
            Code::ArrowDown,
            Key::Named(NamedKey::ArrowDown),
            env,
            &mut services,
        );
        assert_eq!(alt_eff.propagation, Propagation::Continue);

        let recorded = ratios.lock().expect("ratios").clone();
        assert_eq!(recorded.len(), 1);
        assert!((recorded[0] - 0.55).abs() < 1e-4);
    }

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
            self.observed = Arc::clone(&view.observed);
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
    fn measure_does_not_inflate_to_finite_incoming_constraints() {
        let make_pane = || {
            SplitPane::horizontal(
                SizedBox::new(Empty::new())
                    .width(Length::px(100.0))
                    .height(Length::px(80.0)),
                SizedBox::new(Empty::new())
                    .width(Length::px(120.0))
                    .height(Length::px(60.0)),
            )
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let observed_unbounded = Arc::new(Mutex::new(None));
        let probe_unbounded = MeasureProbe {
            constraints: Constraints::new(
                [0.0, Constraints::UNBOUNDED],
                [0.0, Constraints::UNBOUNDED],
                [0.0, Constraints::UNBOUNDED],
            ),
            observed: Arc::clone(&observed_unbounded),
            child: make_pane(),
        };
        tree.update(&probe_unbounded, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(400.0, 200.0), env, &mut services);
        let m_unbounded = observed_unbounded
            .lock()
            .expect("probe")
            .expect("unbounded measured");

        let observed_finite = Arc::new(Mutex::new(None));
        let probe_finite = MeasureProbe {
            constraints: Constraints::new([0.0, 1000.0], [0.0, 800.0], [0.0, 100.0]),
            observed: Arc::clone(&observed_finite),
            child: make_pane(),
        };
        tree.update(&probe_finite, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(1000.0, 800.0), env, &mut services);
        let m_finite = observed_finite
            .lock()
            .expect("probe")
            .expect("finite measured");

        // Natural size = (100 + 120 + 6 = 226) x max(80, 60) = 80; must NEVER inflate to 1000x800!
        assert_eq!(m_unbounded.preferred.x, 226.0);
        assert_eq!(m_unbounded.preferred.y, 80.0);
        assert_eq!(m_finite.preferred.x, 226.0);
        assert_eq!(m_finite.preferred.y, 80.0);
    }

    #[test]
    fn split_pane_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(300.0, 120.0);

        let mut hidden_line = ControlPalette::light();
        hidden_line.border = Color::TRANSPARENT;

        let pane = SplitPane::horizontal(Empty::new(), Empty::new());
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), pane.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        assert_eq!(dark_scene.phases[0].objects.len(), 2);

        tree.update(&Provide::new(ControlPalette::light(), pane.clone()), env, &mut services);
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

        tree.update(&Provide::new(hidden_line, pane), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let hidden_scene = render::render(&mut tree, env, &mut services).expect("hidden");
        assert_eq!(hidden_scene.phases[0].objects.len(), 1);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_pane = SplitPane::horizontal(Empty::new(), Empty::new());
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(hidden_line, shadow_pane.clone()),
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
                Provide::new(hidden_line, shadow_pane),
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
        let explicit =
            SplitPane::horizontal(Empty::new(), Empty::new()).palette(&ControlPalette::dark());
        let mut exp_tree = Tree::new();
        exp_tree.update(
            &Provide::new(ControlPalette::dark(), explicit.clone()),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        layout::layout(&mut exp_tree, bounds, env, &mut services);
        let exp_dark = render::render(&mut exp_tree, env, &mut services).expect("exp dark");
        exp_tree.update(&Provide::new(hidden_line, explicit), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), 2);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
