//! Horizontal value slider control ([`Slider`] and [`SliderStyle`]).
//!
//! `Slider` is a leaf [`View`] backed by a private retained `Widget` so track hit-testing,
//! pointer-to-value mapping, and thumb rendering derive directly from the widget's laid-out
//! [`Bounds`] at any responsive width. Value state is strictly controlled by the caller
//! (single source of truth), proposing changes through [`Slider::on_change`] and finalizing
//! them through [`Slider::on_commit`].

use std::fmt;
use std::ops::RangeInclusive;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, PointerCapture, Presence, Propagation,
    View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};

use crate::function::SharedCallback;
use crate::metrics::{sanitize_finite, sanitize_measured, sanitize_non_negative};
use crate::model::resources::has_positive_xy;
use crate::model::{Color, ShapeStyle};

use super::style::{ControlPalette, FOCUS_RING_WIDTH, paint_visual_at};

const THUMB_BORDER_WIDTH: f32 = 2.0;
const FOCUS_RING_OUTSET: f32 = 3.0;
const KEYBOARD_PAGE_MULTIPLIER: f32 = 10.0;
const DEFAULT_KEYBOARD_DIVISIONS: f32 = 100.0;

/// Visual and dimensional styling descriptor for [`Slider`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliderStyle {
    /// Fixed control height in logical pixels (also the pointer hit height).
    pub height: f32,
    /// Minimum negotiated width in logical pixels.
    pub min_width: f32,
    /// Preferred negotiated width in logical pixels.
    pub preferred_width: f32,
    /// Thickness of the horizontal track bar in logical pixels.
    pub track_height: f32,
    /// Diameter of the circular thumb handle in logical pixels.
    pub thumb_size: f32,
    /// Background color of the unfilled track.
    pub track_color: Color,
    /// Color of the active filled portion of the track when enabled.
    pub fill_color: Color,
    /// Fill color of the thumb at rest.
    pub thumb_color: Color,
    /// Fill color of the thumb when hovered.
    pub thumb_hover_color: Color,
    /// Fill color of the thumb while actively dragged.
    pub thumb_active_color: Color,
    /// Stroke color of the circular thumb border when enabled.
    pub thumb_border_color: Color,
    /// Stroke color of the keyboard focus-visible ring drawn around the thumb.
    pub focus_ring_color: Color,
    /// Color of the active filled portion of the track when disabled.
    pub disabled_fill_color: Color,
    /// Fill color of the thumb when disabled.
    pub disabled_thumb_color: Color,
}

impl SliderStyle {
    /// Constructs a [`SliderStyle`] derived from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            height: 28.0,
            min_width: 80.0,
            preferred_width: 200.0,
            track_height: 6.0,
            thumb_size: 18.0,
            track_color: palette.well,
            fill_color: palette.accent,
            thumb_color: palette.text_on_accent,
            thumb_hover_color: palette.accent_hover,
            thumb_active_color: palette.accent_pressed,
            thumb_border_color: palette.accent,
            focus_ring_color: palette.focus_ring,
            disabled_fill_color: palette.disabled_fg,
            disabled_thumb_color: palette.disabled_bg,
        }
    }
}

impl Default for SliderStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

/// Controlled horizontal slider leaf [`View`].
///
/// The caller owns the authoritative value; pointer drags and keyboard adjustments emit
/// sanitized values via [`Self::on_change`] and [`Self::on_commit`].
#[derive(Clone)]
pub struct Slider {
    value: f32,
    min: f32,
    max: f32,
    step: Option<f32>,
    disabled: bool,
    style: Option<SliderStyle>,
    on_change: Option<SharedCallback<f32>>,
    on_commit: Option<SharedCallback<f32>>,
    key: Option<u64>,
    label: Option<String>,
}

impl fmt::Debug for Slider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Slider")
            .field("value", &self.value)
            .field("min", &self.min)
            .field("max", &self.max)
            .field("step", &self.step)
            .field("disabled", &self.disabled)
            .field("style", &self.style)
            .field("has_on_change", &self.on_change.is_some())
            .field("has_on_commit", &self.on_commit.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl Slider {
    /// Creates a controlled `Slider` displaying `value` within `range`.
    ///
    /// Non-finite endpoints default cleanly to `0.0`, inverted ranges (`start > end`) are
    /// normalized so `min <= max`, and `value` is clamped into `[min, max]`.
    #[must_use]
    pub fn new(value: f32, range: RangeInclusive<f32>) -> Self {
        let (min, max) = sanitize_slider_range(range);
        let value = clamp_slider_value(value, min, max);
        Self {
            value,
            min,
            max,
            step: None,
            disabled: false,
            style: None,
            on_change: None,
            on_commit: None,
            key: None,
            label: None,
        }
    }

    /// Configures optional discrete step snapping for pointer and keyboard interactions.
    ///
    /// Non-finite or non-positive values disable discrete snapping.
    #[must_use]
    pub fn step(mut self, step: f32) -> Self {
        self.step = (step.is_finite() && step > 0.0).then_some(step);
        self
    }

    /// Disables pointer dragging, keyboard adjustments, cursor overrides, and focusability.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Replaces the [`SliderStyle`].
    #[must_use]
    pub fn style(mut self, style: SliderStyle) -> Self {
        self.style = Some(style);
        self
    }

    /// Derives the [`SliderStyle`] from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(SliderStyle::from_palette(palette))
    }

    /// Registers a callback invoked whenever pointer or keyboard input produces a new value.
    #[must_use]
    pub fn on_change(mut self, callback: impl Fn(f32) + utils::MaybeSendSync + 'static) -> Self {
        self.on_change = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked when a value-changing drag finishes on pointer release
    /// or when a keyboard interaction changes the value.
    #[must_use]
    pub fn on_commit(mut self, callback: impl Fn(f32) + utils::MaybeSendSync + 'static) -> Self {
        self.on_commit = Some(Arc::new(callback));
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

impl View for Slider {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SliderWidget {
            value: self.value,
            min: self.min,
            max: self.max,
            step: self.step,
            disabled: self.disabled,
            style: self.style,
            on_change: self.on_change.clone(),
            on_commit: self.on_commit.clone(),
            hovered: false,
            focus_presence: Presence::None,
            focus_reason: None,
            drag: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SliderDrag {
    last_emitted: f32,
    changed: bool,
}

#[derive(Debug, Clone, Copy)]
struct SliderGeometry {
    thumb_diameter: f32,
    thumb_radius: f32,
    travel: f32,
    track_x: f32,
    track_w: f32,
    track_y: f32,
    track_h: f32,
}

impl SliderGeometry {
    #[must_use]
    fn compute(bounds: Bounds, style: &SliderStyle) -> Option<Self> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let thumb_diameter = sanitize_non_negative(style.thumb_size)
            .min(bounds.y)
            .min(bounds.x);
        let thumb_radius = thumb_diameter * 0.5;
        let travel = (bounds.x - thumb_diameter).max(0.0);
        let track_h = sanitize_non_negative(style.track_height).min(bounds.y);
        let track_y = (bounds.y - track_h) * 0.5;
        let track_x = (thumb_radius - track_h * 0.5).max(0.0);
        let track_w = (bounds.x - 2.0 * track_x).max(0.0);
        Some(Self {
            thumb_diameter,
            thumb_radius,
            travel,
            track_x,
            track_w,
            track_y,
            track_h,
        })
    }
}

struct SliderWidget {
    value: f32,
    min: f32,
    max: f32,
    step: Option<f32>,
    disabled: bool,
    style: Option<SliderStyle>,
    on_change: Option<SharedCallback<f32>>,
    on_commit: Option<SharedCallback<f32>>,
    hovered: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    drag: Option<SliderDrag>,
}

impl SliderWidget {
    #[inline]
    #[must_use]
    fn layout_style(&self) -> SliderStyle {
        self.style.unwrap_or_default()
    }

    #[must_use]
    fn resolve_render_style(&self, ctx: &mut Context<'_>) -> SliderStyle {
        match self.style {
            Some(style) => style,
            None => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                SliderStyle::from_palette(&palette)
            }
        }
    }
    #[must_use]
    fn focus_visible(&self) -> bool {
        !self.disabled
            && self.focus_presence.is_direct()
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
    fn normalized_fraction(&self) -> f32 {
        let span = self.max - self.min;
        if span > 0.0 && span.is_finite() {
            ((self.value - self.min) / span).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    #[must_use]
    fn value_from_local_x(&self, bounds: Bounds, local_x: f32) -> f32 {
        let span = self.max - self.min;
        if !span.is_finite() || span <= 0.0 {
            return self.min;
        }
        let style = self.layout_style();
        let Some(geom) = SliderGeometry::compute(bounds, &style) else {
            return self.value;
        };
        let x = sanitize_finite(local_x, geom.thumb_radius);
        let t = if geom.travel > 0.0 {
            ((x - geom.thumb_radius) / geom.travel).clamp(0.0, 1.0)
        } else if x >= bounds.x * 0.5 {
            1.0
        } else {
            0.0
        };
        let raw = self.min + t * span;
        snap_and_clamp(raw, self.min, self.max, self.step)
    }

    #[must_use]
    fn keyboard_increment(&self) -> f32 {
        if let Some(step) = self.step {
            return step;
        }
        let span = self.max - self.min;
        if span > 0.0 && span.is_finite() {
            span / DEFAULT_KEYBOARD_DIVISIONS
        } else {
            1.0
        }
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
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
                if !event
                    .mouse_ray()
                    .is_some_and(|ray| self.hit_test(bounds, ray, ctx))
                {
                    return InputEffect::default();
                }
                let Some([local_x, _]) = event.mouse_position() else {
                    return InputEffect::default();
                };
                let next = self.value_from_local_x(bounds, local_x);
                let changed = next != self.value;
                self.drag = Some(SliderDrag {
                    last_emitted: next,
                    changed,
                });
                if changed && let Some(cb) = &self.on_change {
                    cb(next);
                }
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
                let Some(mut drag) = self.drag.take() else {
                    return InputEffect::default();
                };
                if let Some([local_x, _]) = event.mouse_position() {
                    let next = self.value_from_local_x(bounds, local_x);
                    if next != drag.last_emitted {
                        drag.last_emitted = next;
                        drag.changed = true;
                        if let Some(cb) = &self.on_change {
                            cb(next);
                        }
                    }
                }
                if drag.changed
                    && let Some(cb) = &self.on_commit
                {
                    cb(drag.last_emitted);
                }
                InputEffect {
                    dirty: Dirty::RENDER,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            None | Some(MouseInput::Moved { .. }) => {
                if self.drag.is_none() {
                    return InputEffect::default();
                }
                if let Some([local_x, _]) = event.mouse_position() {
                    let next = self.value_from_local_x(bounds, local_x);
                    let changed = if let Some(drag) = &mut self.drag
                        && next != drag.last_emitted
                    {
                        drag.last_emitted = next;
                        drag.changed = true;
                        true
                    } else {
                        false
                    };
                    if changed && let Some(cb) = &self.on_change {
                        cb(next);
                    }
                }
                InputEffect {
                    dirty: Dirty::empty(),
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

    fn handle_keyboard(&mut self, key: &KeyInput) -> InputEffect {
        if self.disabled || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        if !matches!(key.state(), ElementState::Pressed(_)) {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: self.current_capture(),
            };
        }

        let inc = self.keyboard_increment();
        let next = match key.logical_key() {
            Key::Named(NamedKey::ArrowLeft | NamedKey::ArrowDown) => {
                snap_and_clamp(self.value - inc, self.min, self.max, self.step)
            }
            Key::Named(NamedKey::ArrowRight | NamedKey::ArrowUp) => {
                snap_and_clamp(self.value + inc, self.min, self.max, self.step)
            }
            Key::Named(NamedKey::PageDown) => snap_and_clamp(
                self.value - inc * KEYBOARD_PAGE_MULTIPLIER,
                self.min,
                self.max,
                self.step,
            ),
            Key::Named(NamedKey::PageUp) => snap_and_clamp(
                self.value + inc * KEYBOARD_PAGE_MULTIPLIER,
                self.min,
                self.max,
                self.step,
            ),
            Key::Named(NamedKey::Home) => self.min,
            Key::Named(NamedKey::End) => self.max,
            _ => {
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Continue,
                    capture: self.current_capture(),
                };
            }
        };

        if next != self.value {
            if let Some(cb) = &self.on_change {
                cb(next);
            }
            if let Some(cb) = &self.on_commit {
                cb(next);
            }
        }

        InputEffect {
            dirty: Dirty::empty(),
            propagation: Propagation::Stop,
            capture: self.current_capture(),
        }
    }
}

impl Widget for SliderWidget {
    type V = Slider;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.step = view.step;
        self.on_change = view.on_change.clone();
        self.on_commit = view.on_commit.clone();

        let prev_layout = self.layout_style();
        let next_layout = view.style.unwrap_or_default();
        let layout_changed = prev_layout.height != next_layout.height
            || prev_layout.min_width != next_layout.min_width
            || prev_layout.preferred_width != next_layout.preferred_width;

        let render_changed = self.value != view.value
            || self.min != view.min
            || self.max != view.max
            || self.disabled != view.disabled
            || self.style != view.style;

        if !self.disabled && view.disabled {
            self.drag = None;
        }

        self.value = view.value;
        self.min = view.min;
        self.max = view.max;
        self.disabled = view.disabled;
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
        if self.disabled {
            FocusPolicy::None
        } else {
            FocusPolicy::TabStop
        }
    }

    fn cursor(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.disabled {
            None
        } else if self.drag.is_some() {
            Some(CursorIcon::Grabbing)
        } else {
            Some(CursorIcon::Pointer)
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
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(bounds, event, *mouse_event, ctx),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                let hovered = presence.is_within();
                if self.hovered != hovered {
                    self.hovered = hovered;
                    if !self.disabled {
                        return Dirty::RENDER;
                    }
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
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let style = self.layout_style();
        let height = sanitize_non_negative(style.height);
        let min_w = sanitize_non_negative(style.min_width);
        let pref_w = sanitize_non_negative(style.preferred_width).max(min_w);
        sanitize_measured(
            Bounds::xy(min_w, height),
            Bounds::xy(pref_w, height),
            Bounds::xy(Constraints::UNBOUNDED, height),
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
        let style = self.resolve_render_style(ctx);
        let Some(geom) = SliderGeometry::compute(bounds, &style) else {
            return Draw::default();
        };

        let mut draw = Draw::default();
        let t = self.normalized_fraction();
        let thumb_cx = geom.thumb_radius + t * geom.travel;
        let thumb_cy = bounds.y * 0.5;
        let track_radius = geom.track_h * 0.5;

        // 1. Unfilled track background.
        let track_shape = ShapeStyle::rounded(track_radius).fill(style.track_color);
        paint_visual_at(
            &track_shape,
            Bounds::xy(geom.track_w, geom.track_h),
            [geom.track_x, geom.track_y],
            ctx,
            &mut draw,
        );

        // 2. Active filled track bar.
        if t > 0.0 {
            let fill_color = if self.disabled {
                style.disabled_fill_color
            } else {
                style.fill_color
            };
            let fill_w = (thumb_cx - geom.track_x).clamp(0.0, geom.track_w);
            let fill_shape = ShapeStyle::rounded(track_radius).fill(fill_color);
            paint_visual_at(
                &fill_shape,
                Bounds::xy(fill_w, geom.track_h),
                [geom.track_x, geom.track_y],
                ctx,
                &mut draw,
            );
        }

        // 3. Keyboard focus-visible ring around the thumb.
        if self.focus_visible() && geom.thumb_diameter > 0.0 {
            let ring_d = geom.thumb_diameter + 2.0 * FOCUS_RING_OUTSET;
            let ring_shape =
                ShapeStyle::circle().stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
            paint_visual_at(
                &ring_shape,
                Bounds::xy(ring_d, ring_d),
                [thumb_cx - ring_d * 0.5, thumb_cy - ring_d * 0.5],
                ctx,
                &mut draw,
            );
        }

        // 4. Circular thumb handle with border.
        if geom.thumb_diameter > 0.0 {
            let (thumb_fill, thumb_border) = if self.disabled {
                (style.disabled_thumb_color, style.disabled_fill_color)
            } else if self.drag.is_some() {
                (style.thumb_active_color, style.thumb_border_color)
            } else if self.hovered {
                (style.thumb_hover_color, style.thumb_border_color)
            } else {
                (style.thumb_color, style.thumb_border_color)
            };
            let thumb_shape = ShapeStyle::circle()
                .fill(thumb_fill)
                .stroke(THUMB_BORDER_WIDTH, thumb_border);
            paint_visual_at(
                &thumb_shape,
                Bounds::xy(geom.thumb_diameter, geom.thumb_diameter),
                [thumb_cx - geom.thumb_radius, thumb_cy - geom.thumb_radius],
                ctx,
                &mut draw,
            );
        }

        draw
    }
}

fn sanitize_slider_range(range: RangeInclusive<f32>) -> (f32, f32) {
    let start = sanitize_finite(*range.start(), 0.0);
    let end = sanitize_finite(*range.end(), start);
    if start <= end {
        (start, end)
    } else {
        (end, start)
    }
}

fn clamp_slider_value(value: f32, min: f32, max: f32) -> f32 {
    sanitize_finite(value, min).clamp(min, max)
}

fn snap_and_clamp(raw: f32, min: f32, max: f32, step: Option<f32>) -> f32 {
    let clamped = clamp_slider_value(raw, min, max);
    let snapped = match step {
        Some(s) if s.is_finite() && s > 0.0 => {
            let steps = ((clamped - min) / s).round();
            (min + steps * s).clamp(min, max)
        }
        _ => clamped,
    };
    sanitize_finite(snapped, min).clamp(min, max)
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
    use matcha_window::event::device_event::{Code, DeviceEventState, KeyboardState, Location};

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
    ) {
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
        let _ = input::input(tree, &ev, env, services);
    }

    #[test]
    fn sanitizes_inverted_range_nan_value_and_invalid_step() {
        let inverted = Slider::new(15.0, 10.0..=0.0)
            .step(-2.0)
            .key(7)
            .label("volume");
        assert_eq!(inverted.min, 0.0);
        assert_eq!(inverted.max, 10.0);
        assert_eq!(inverted.value, 10.0);
        assert_eq!(inverted.step, None);
        assert_eq!(View::key(&inverted), Some(7));
        assert_eq!(View::label(&inverted), Some("volume"));

        let nan_val = Slider::new(f32::NAN, 5.0..=20.0).step(f32::NAN);
        assert_eq!(nan_val.value, 5.0);
        assert_eq!(nan_val.step, None);
        assert!(format!("{nan_val:?}").contains("Slider"));
    }

    #[test]
    fn pointer_press_drag_and_release_map_bounds_and_emit_change_and_commit() {
        let changes = Arc::new(Mutex::new(Vec::<f32>::new()));
        let commits = Arc::new(Mutex::new(Vec::<f32>::new()));
        let changes_c = Arc::clone(&changes);
        let commits_c = Arc::clone(&commits);

        // Default thumb_size = 18.0 -> thumb_radius = 9.0.
        // With width = 218.0, travel = 200.0 over local x in [9.0, 209.0].
        let slider = Slider::new(0.0, 0.0..=100.0)
            .on_change(move |v| changes_c.lock().expect("changes").push(v))
            .on_commit(move |v| commits_c.lock().expect("commits").push(v));

        let (mut tree, mut services, env) = setup_tree(&slider, Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        // Hover sets Pointer cursor.
        move_mouse(&mut device, &mut tree, [109.0, 14.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);

        // Press at midpoint x = 109.0 -> value = 50.0, cursor becomes Grabbing.
        press_mouse(&mut device, &mut tree, env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);
        assert_eq!(*changes.lock().expect("changes"), vec![50.0]);
        assert!(commits.lock().expect("commits").is_empty());

        // Drag to x = 159.0 -> value = 75.0.
        move_mouse(&mut device, &mut tree, [159.0, 14.0], env, &mut services);
        assert_eq!(*changes.lock().expect("changes"), vec![50.0, 75.0]);
        assert!(commits.lock().expect("commits").is_empty());

        // Drag past right edge clamps to max = 100.0.
        move_mouse(&mut device, &mut tree, [300.0, 14.0], env, &mut services);
        assert_eq!(*changes.lock().expect("changes"), vec![50.0, 75.0, 100.0]);

        // Release emits on_commit once with final value and restores Pointer cursor.
        release_mouse(&mut device, &mut tree, env, &mut services);
        assert_eq!(*commits.lock().expect("commits"), vec![100.0]);
    }

    #[test]
    fn step_snapping_and_keyboard_navigation_work_after_tab_focus() {
        let changes = Arc::new(Mutex::new(Vec::<f32>::new()));
        let commits = Arc::new(Mutex::new(Vec::<f32>::new()));

        let make_slider = |value: f32| {
            let changes_c = Arc::clone(&changes);
            let commits_c = Arc::clone(&commits);
            Slider::new(value, 0.0..=100.0)
                .step(5.0)
                .on_change(move |v| changes_c.lock().expect("changes").push(v))
                .on_commit(move |v| commits_c.lock().expect("commits").push(v))
        };

        let (mut tree, mut services, env) = setup_tree(&make_slider(20.0), Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        // Tab focuses the slider with FocusReason::Keyboard (triggers focus ring in render).
        let scene_unfocused = render::render(&mut tree, env, &mut services).expect("render");
        press_key(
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
            "keyboard focus should render the focus-visible ring"
        );

        // ArrowRight -> 25.0
        press_key(
            &mut device,
            &mut tree,
            Code::ArrowRight,
            Key::Named(NamedKey::ArrowRight),
            env,
            &mut services,
        );
        // Sync controlled value to 25.0 before PageUp -> 75.0
        tree.update(&make_slider(25.0), env, &mut services);
        press_key(
            &mut device,
            &mut tree,
            Code::PageUp,
            Key::Named(NamedKey::PageUp),
            env,
            &mut services,
        );
        // Sync to 75.0 before Home -> 0.0 and End -> 100.0
        tree.update(&make_slider(75.0), env, &mut services);
        press_key(
            &mut device,
            &mut tree,
            Code::Home,
            Key::Named(NamedKey::Home),
            env,
            &mut services,
        );
        tree.update(&make_slider(0.0), env, &mut services);
        press_key(
            &mut device,
            &mut tree,
            Code::End,
            Key::Named(NamedKey::End),
            env,
            &mut services,
        );

        assert_eq!(*changes.lock().expect("changes"), vec![25.0, 75.0, 0.0, 100.0]);
        assert_eq!(*commits.lock().expect("commits"), vec![25.0, 75.0, 0.0, 100.0]);
    }

    #[test]
    fn disabled_slider_ignores_pointer_keyboard_and_cursor() {
        let changes = Arc::new(Mutex::new(Vec::<f32>::new()));
        let changes_c = Arc::clone(&changes);

        let slider = Slider::new(50.0, 0.0..=100.0)
            .disabled(true)
            .on_change(move |v| changes_c.lock().expect("changes").push(v));

        let (mut tree, mut services, env) = setup_tree(&slider, Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut tree, [159.0, 14.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);
        press_mouse(&mut device, &mut tree, env, &mut services);
        release_mouse(&mut device, &mut tree, env, &mut services);
        press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::ArrowRight,
            Key::Named(NamedKey::ArrowRight),
            env,
            &mut services,
        );

        assert!(changes.lock().expect("changes").is_empty());
    }

    #[test]
    fn command_modifiers_pass_through_and_palette_builder_derives_style() {
        use matcha_window::event::device_event::Modifiers;

        let light = ControlPalette::light();
        let themed = Slider::new(50.0, 0.0..=100.0).palette(&light);
        assert_eq!(themed.style, Some(SliderStyle::from_palette(&light)));

        let changes = Arc::new(Mutex::new(Vec::<f32>::new()));
        let changes_c = Arc::clone(&changes);
        let slider = Slider::new(50.0, 0.0..=100.0)
            .step(10.0)
            .on_change(move |v| changes_c.lock().expect("changes").push(v));

        let (mut tree, mut services, env) = setup_tree(&slider, Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        // Focus slider via Tab.
        press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            env,
            &mut services,
        );

        // Alt+Home must not jump to min and must continue propagating for global shortcuts.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::ALT,
        )));
        let alt_home = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: Code::Home,
                logical_key: Key::Named(NamedKey::Home),
                text: None,
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("alt+home");
        let eff_alt = input::input(&mut tree, &alt_home, env, &mut services);
        assert_eq!(eff_alt.propagation, Propagation::Continue);

        // Ctrl+ArrowRight must also pass through.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::CONTROL,
        )));
        let ctrl_right = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: Code::ArrowRight,
                logical_key: Key::Named(NamedKey::ArrowRight),
                text: None,
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("ctrl+right");
        let eff_ctrl = input::input(&mut tree, &ctrl_right, env, &mut services);
        assert_eq!(eff_ctrl.propagation, Propagation::Continue);

        assert!(changes.lock().expect("changes").is_empty());
    }

    #[test]
    fn slider_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(218.0, 28.0);

        let mut trackless = ControlPalette::light();
        trackless.well = Color::TRANSPARENT;

        let slider = Slider::new(50.0, 0.0..=100.0);
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), slider.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        let dark_count = dark_scene.phases[0].objects.len();

        tree.update(&Provide::new(ControlPalette::light(), slider.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );

        tree.update(&Provide::new(trackless, slider), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let trackless_scene = render::render(&mut tree, env, &mut services).expect("trackless");
        assert_eq!(trackless_scene.phases[0].objects.len(), dark_count - 1);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_slider = Slider::new(50.0, 0.0..=100.0);
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(trackless, shadow_slider.clone()),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        layout::layout(&mut shadow_tree, bounds, env, &mut services);
        let shadow_1 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 1");
        assert_eq!(shadow_1.phases[0].objects.len(), dark_count - 1);

        shadow_tree.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(trackless, shadow_slider),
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
        let explicit = Slider::new(50.0, 0.0..=100.0).palette(&ControlPalette::dark());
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
        assert_eq!(exp_light.phases[0].objects.len(), dark_count);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
