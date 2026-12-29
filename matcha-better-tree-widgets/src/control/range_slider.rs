//! Horizontal dual-thumb range slider control ([`RangeSlider`] and [`SliderStyle`]).
//!
//! `RangeSlider` is a leaf [`View`] backed by a retained `Widget` so track hit-testing,
//! nearer-thumb selection, pointer-to-value mapping, and dual-thumb rendering derive directly
//! from the widget's laid-out [`Bounds`] at any responsive width. Both endpoint values are
//! strictly controlled by the caller (single source of truth), proposing changes through
//! [`RangeSlider::on_change`] and finalizing them through [`RangeSlider::on_commit`].

use std::fmt;
use std::ops::RangeInclusive;
use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy, InputEffect,
    InputPolicy, MeasureChildren, MouseRay, PointerCapture, Presence, Propagation, TreeContext,
    View, Widget, WidgetEvent, WidgetInput, WidgetRender,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};

use crate::metrics::{rect_hit_test, sanitize_finite, sanitize_non_negative};

use super::slider_track::{SliderStyle, SliderTrack, Thumb, TrackFill};
use super::style::ControlPalette;

const KEYBOARD_PAGE_MULTIPLIER: f32 = 10.0;
const DEFAULT_KEYBOARD_DIVISIONS: f32 = 100.0;
const TIE_EPSILON: f32 = 1e-4;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
type RangeCallback = Arc<dyn Fn(f32, f32) + Send + Sync + 'static>;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
type RangeCallback = Arc<dyn Fn(f32, f32) + 'static>;

/// Controlled horizontal dual-thumb range slider leaf [`View`].
///
/// The caller owns the authoritative `(low, high)` endpoints; pointer drags and keyboard
/// adjustments emit sanitized pairs via [`Self::on_change`] and [`Self::on_commit`].
/// While keyboard-focused, `Space` toggles the active thumb between the low and high handles,
/// and arrow / `PageUp` / `PageDown` / `Home` / `End` keys adjust the active thumb.
#[derive(Clone)]
pub struct RangeSlider {
    low: f32,
    high: f32,
    min: f32,
    max: f32,
    step: Option<f32>,
    min_gap: f32,
    disabled: bool,
    style: Option<SliderStyle>,
    on_change: Option<RangeCallback>,
    on_commit: Option<RangeCallback>,
    key: Option<u64>,
    label: Option<String>,
}

impl fmt::Debug for RangeSlider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RangeSlider")
            .field("low", &self.low)
            .field("high", &self.high)
            .field("min", &self.min)
            .field("max", &self.max)
            .field("step", &self.step)
            .field("min_gap", &self.min_gap)
            .field("disabled", &self.disabled)
            .field("style", &self.style)
            .field("has_on_change", &self.on_change.is_some())
            .field("has_on_commit", &self.on_commit.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl RangeSlider {
    /// Creates a controlled `RangeSlider` displaying `(low, high)` within `range`.
    ///
    /// Non-finite endpoints default cleanly to `0.0`, inverted ranges (`start > end`) are
    /// normalized so `min <= max`, and `(low, high)` are sanitized, clamped into `[min, max]`,
    /// and ordered so `low <= high`.
    #[must_use]
    pub fn new(low: f32, high: f32, range: RangeInclusive<f32>) -> Self {
        let (min, max) = sanitize_slider_range(range);
        let (low, high) = normalize_endpoints(low, high, min, max, 0.0);
        Self {
            low,
            high,
            min,
            max,
            step: None,
            min_gap: 0.0,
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

    /// Enforces a minimum separation `high - low >= gap` (default `0.0`).
    ///
    /// Non-finite or negative values sanitize to `0.0`, and values exceeding the range span
    /// clamp to `max - min`. Existing endpoints are re-normalized to satisfy the gap.
    #[must_use]
    pub fn min_gap(mut self, gap: f32) -> Self {
        let span = (self.max - self.min).max(0.0);
        self.min_gap = sanitize_non_negative(gap).min(span);
        let (low, high) = normalize_endpoints(self.low, self.high, self.min, self.max, self.min_gap);
        self.low = low;
        self.high = high;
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

    /// Registers a callback invoked whenever pointer or keyboard input produces a new `(low, high)`.
    #[must_use]
    pub fn on_change(
        mut self,
        callback: impl Fn(f32, f32) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_change = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked when a value-changing drag finishes on pointer release
    /// or when a keyboard interaction changes `(low, high)`.
    #[must_use]
    pub fn on_commit(
        mut self,
        callback: impl Fn(f32, f32) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_commit = Some(Arc::new(callback));
        self
    }

    view_builders!(key, label);
}

impl View for RangeSlider {
    type W = RangeSliderWidget;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        if let Some(mut widget) = widget {
            let dirty = widget.update(self);
            (widget, dirty)
        } else {
            (
                Box::new(RangeSliderWidget {
                    low: self.low,
                    high: self.high,
                    min: self.min,
                    max: self.max,
                    step: self.step,
                    min_gap: self.min_gap,
                    disabled: self.disabled,
                    style: self.style,
                    on_change: self.on_change.clone(),
                    on_commit: self.on_commit.clone(),
                    active_thumb: ActiveThumb::Low,
                    hovered_thumb: None,
                    hovered: false,
                    focus_presence: Presence::None,
                    focus_reason: None,
                    drag: None,
                }),
                Dirty::empty(),
            )
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveThumb {
    Low,
    High,
}

impl ActiveThumb {
    #[must_use]
    const fn toggled(self) -> Self {
        match self {
            Self::Low => Self::High,
            Self::High => Self::Low,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RangeDrag {
    thumb: ActiveThumb,
    last_low: f32,
    last_high: f32,
    changed: bool,
}

pub struct RangeSliderWidget {
    low: f32,
    high: f32,
    min: f32,
    max: f32,
    step: Option<f32>,
    min_gap: f32,
    disabled: bool,
    style: Option<SliderStyle>,
    on_change: Option<RangeCallback>,
    on_commit: Option<RangeCallback>,
    active_thumb: ActiveThumb,
    hovered_thumb: Option<ActiveThumb>,
    hovered: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    drag: Option<RangeDrag>,
}

impl RangeSliderWidget {
    #[inline]
    #[must_use]
    fn layout_style(&self) -> SliderStyle {
        self.style.unwrap_or_default()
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
    fn fraction_of(&self, value: f32) -> f32 {
        let span = self.max - self.min;
        if span > 0.0 && span.is_finite() {
            ((value - self.min) / span).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    #[must_use]
    fn pick_thumb(&self, bounds: Bounds, local_x: f32) -> ActiveThumb {
        let style = self.layout_style();
        let Some(geom) = SliderTrack::new(bounds, &style) else {
            return self.active_thumb;
        };
        let x = geom.local_x(local_x);
        let low_cx = geom.thumb_x(self.fraction_of(self.low));
        let high_cx = geom.thumb_x(self.fraction_of(self.high));
        let dist_low = (x - low_cx).abs();
        let dist_high = (x - high_cx).abs();

        if (dist_low - dist_high).abs() <= TIE_EPSILON {
            let mid = (low_cx + high_cx) * 0.5;
            if (x - mid).abs() <= TIE_EPSILON {
                // Coincident thumbs at max can only move Low leftward; otherwise prefer High.
                if (self.high - self.max).abs() <= TIE_EPSILON && self.low > self.min {
                    ActiveThumb::Low
                } else {
                    ActiveThumb::High
                }
            } else if x > mid {
                ActiveThumb::High
            } else {
                ActiveThumb::Low
            }
        } else if dist_low < dist_high {
            ActiveThumb::Low
        } else {
            ActiveThumb::High
        }
    }

    #[must_use]
    fn raw_value_from_local_x(&self, bounds: Bounds, local_x: f32) -> f32 {
        let span = self.max - self.min;
        if !span.is_finite() || span <= 0.0 {
            return self.min;
        }
        let style = self.layout_style();
        let Some(geom) = SliderTrack::new(bounds, &style) else {
            return self.min;
        };
        let t = geom.fraction_at(local_x);
        self.min + t * span
    }

    #[must_use]
    fn propose_for_thumb(&self, thumb: ActiveThumb, raw: f32) -> (f32, f32) {
        match thumb {
            ActiveThumb::Low => {
                let upper = (self.high - self.min_gap).clamp(self.min, self.max);
                let next_low = snap_within(raw, self.min, self.min, upper, self.step);
                (next_low, self.high)
            }
            ActiveThumb::High => {
                let lower = (self.low + self.min_gap).clamp(self.min, self.max);
                let next_high = snap_within(raw, self.min, lower, self.max, self.step);
                (self.low, next_high)
            }
        }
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
                let thumb = self.pick_thumb(bounds, local_x);
                self.active_thumb = thumb;
                self.hovered_thumb = Some(thumb);
                let raw = self.raw_value_from_local_x(bounds, local_x);
                let (next_low, next_high) = self.propose_for_thumb(thumb, raw);
                let changed = next_low != self.low || next_high != self.high;
                self.drag = Some(RangeDrag {
                    thumb,
                    last_low: next_low,
                    last_high: next_high,
                    changed,
                });
                if changed && let Some(cb) = &self.on_change {
                    cb(next_low, next_high);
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
                    let raw = self.raw_value_from_local_x(bounds, local_x);
                    let (next_low, next_high) = self.propose_for_thumb(drag.thumb, raw);
                    if next_low != drag.last_low || next_high != drag.last_high {
                        drag.last_low = next_low;
                        drag.last_high = next_high;
                        drag.changed = true;
                        if let Some(cb) = &self.on_change {
                            cb(next_low, next_high);
                        }
                    }
                }
                if drag.changed
                    && let Some(cb) = &self.on_commit
                {
                    cb(drag.last_low, drag.last_high);
                }
                InputEffect {
                    dirty: Dirty::RENDER,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            None | Some(MouseInput::Moved { .. }) => {
                if let Some(drag) = self.drag {
                    if let Some([local_x, _]) = event.mouse_position() {
                        let raw = self.raw_value_from_local_x(bounds, local_x);
                        let (next_low, next_high) = self.propose_for_thumb(drag.thumb, raw);
                        let changed = if let Some(active_drag) = &mut self.drag
                            && (next_low != active_drag.last_low
                                || next_high != active_drag.last_high)
                        {
                            active_drag.last_low = next_low;
                            active_drag.last_high = next_high;
                            active_drag.changed = true;
                            true
                        } else {
                            false
                        };
                        if changed && let Some(cb) = &self.on_change {
                            cb(next_low, next_high);
                        }
                    }
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::Exclusive,
                    };
                }
                let next_hover = if self.hovered
                    && let Some([local_x, _]) = event.mouse_position()
                {
                    Some(self.pick_thumb(bounds, local_x))
                } else {
                    None
                };
                let dirty = if self.hovered_thumb != next_hover {
                    self.hovered_thumb = next_hover;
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

        if let Key::Character(text) = key.logical_key()
            && text == " "
        {
            let dirty = if !key.is_repeat() {
                self.active_thumb = self.active_thumb.toggled();
                Dirty::RENDER
            } else {
                Dirty::empty()
            };
            return InputEffect {
                dirty,
                propagation: Propagation::Stop,
                capture: self.current_capture(),
            };
        }

        let current = match self.active_thumb {
            ActiveThumb::Low => self.low,
            ActiveThumb::High => self.high,
        };
        let inc = self.keyboard_increment();
        let raw = match key.logical_key() {
            Key::Named(NamedKey::ArrowLeft | NamedKey::ArrowDown) => current - inc,
            Key::Named(NamedKey::ArrowRight | NamedKey::ArrowUp) => current + inc,
            Key::Named(NamedKey::PageDown) => current - inc * KEYBOARD_PAGE_MULTIPLIER,
            Key::Named(NamedKey::PageUp) => current + inc * KEYBOARD_PAGE_MULTIPLIER,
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

        let (next_low, next_high) = self.propose_for_thumb(self.active_thumb, raw);
        if next_low != self.low || next_high != self.high {
            if let Some(cb) = &self.on_change {
                cb(next_low, next_high);
            }
            if let Some(cb) = &self.on_commit {
                cb(next_low, next_high);
            }
        }

        InputEffect {
            dirty: Dirty::empty(),
            propagation: Propagation::Stop,
            capture: self.current_capture(),
        }
    }
}

impl RangeSliderWidget {
    fn update(&mut self, view: &RangeSlider) -> Dirty {
        self.step = view.step;
        self.on_change = view.on_change.clone();
        self.on_commit = view.on_commit.clone();

        let prev_layout = self.layout_style();
        let next_layout = view.style.unwrap_or_default();
        let layout_changed = !prev_layout.same_layout(&next_layout);

        let render_changed = self.low != view.low
            || self.high != view.high
            || self.min != view.min
            || self.max != view.max
            || self.min_gap != view.min_gap
            || self.disabled != view.disabled
            || self.style != view.style;

        if !self.disabled && view.disabled {
            self.drag = None;
            self.hovered_thumb = None;
        }

        self.low = view.low;
        self.high = view.high;
        self.min = view.min;
        self.max = view.max;
        self.min_gap = view.min_gap;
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
}

impl Widget for RangeSliderWidget {
    type V = RangeSlider;

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        self.layout_style().measure()
    }
}

impl WidgetInput for RangeSliderWidget {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            focus: if self.disabled {
                FocusPolicy::None
            } else {
                FocusPolicy::TabStop
            },
            ..Default::default()
        }
    }

    fn cursor(
        &self,
        _bounds: Bounds,
        _ray: MouseRay,
        _ctx: &mut Context<'_>,
    ) -> Option<CursorIcon> {
        if self.disabled {
            None
        } else if self.drag.is_some() {
            Some(CursorIcon::Grabbing)
        } else {
            Some(CursorIcon::Pointer)
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        rect_hit_test(bounds, ray)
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
            WidgetEvent::AppLifecycle(_) => Dirty::empty(),
            WidgetEvent::HoverChanged(presence) => {
                let hovered = presence.is_within();
                if self.hovered != hovered {
                    self.hovered = hovered;
                    if !hovered {
                        self.hovered_thumb = None;
                    }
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
            WidgetEvent::PressedChanged(_) => Dirty::empty(),
        }
    }
}

impl WidgetRender for RangeSliderWidget {
    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let style = SliderStyle::resolve(self.style, ctx);
        let Some(track) = SliderTrack::new(bounds, &style) else {
            return Draw::default();
        };
        let low = track.thumb_x(self.fraction_of(self.low));
        let high = track.thumb_x(self.fraction_of(self.high));
        let thumb = |id| Thumb {
            x: match id {
                ActiveThumb::Low => low,
                ActiveThumb::High => high,
            },
            dragged: self.drag.is_some_and(|drag| drag.thumb == id),
            hovered: self.hovered && self.hovered_thumb == Some(id),
        };
        // The active thumb is painted last when the two overlap.
        let active = thumb(self.active_thumb);
        track.paint(
            TrackFill::Range { low, high },
            self.disabled,
            self.focus_visible().then_some(active.x),
            &[thumb(self.active_thumb.toggled()), active],
            ctx,
        )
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

fn normalize_endpoints(low: f32, high: f32, min: f32, max: f32, min_gap: f32) -> (f32, f32) {
    let low = sanitize_finite(low, min).clamp(min, max);
    let high = sanitize_finite(high, max).clamp(min, max);
    let (mut lo, mut hi) = if low <= high {
        (low, high)
    } else {
        (high, low)
    };
    let gap = sanitize_non_negative(min_gap).min((max - min).max(0.0));
    if hi - lo < gap {
        hi = (lo + gap).min(max);
        lo = (hi - gap).max(min);
    }
    (lo, hi)
}

fn snap_within(raw: f32, grid_origin: f32, lo: f32, hi: f32, step: Option<f32>) -> f32 {
    let lo = lo.min(hi);
    let clamped = sanitize_finite(raw, lo).clamp(lo, hi);
    match step {
        Some(s) if s.is_finite() && s > 0.0 => {
            let steps = ((clamped - grid_origin) / s).round();
            let mut candidate = grid_origin + steps * s;
            if candidate > hi {
                let floor_steps = ((hi - grid_origin) / s).floor();
                candidate = (grid_origin + floor_steps * s).max(lo);
            } else if candidate < lo {
                let ceil_steps = ((lo - grid_origin) / s).ceil();
                candidate = (grid_origin + ceil_steps * s).min(hi);
            }
            sanitize_finite(candidate, lo).clamp(lo, hi)
        }
        _ => clamped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::RangeSliderStyle;
    use crate::model::Color;
    use std::sync::Mutex;

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventState, KeyboardState, Location, Modifiers,
    };

    fn setup_ui<V: View>(view: &V, bounds: Bounds) -> (StandaloneUi, FrameEnv) {
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(view, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let _ = ui.sync_input_state(env);
        (ui, env)
    }

    fn move_mouse(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        pos: [f32; 2],
        env: FrameEnv,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = ui.input(&ev, env);
    }

    fn press_mouse(device: &mut DeviceEventState, ui: &mut StandaloneUi, env: FrameEnv) {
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
        let _ = ui.input(&ev, env);
    }

    fn release_mouse(device: &mut DeviceEventState, ui: &mut StandaloneUi, env: FrameEnv) {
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
        let _ = ui.input(&ev, env);
    }

    fn press_key(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        code: Code,
        logical_key: Key,
        env: FrameEnv,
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
        ui.input(&ev, env)
    }

    #[test]
    fn sanitizes_inverted_range_reversed_endpoints_nan_and_min_gap() {
        let slider = RangeSlider::new(80.0, 20.0, 100.0..=0.0)
            .step(-5.0)
            .key(12)
            .label("price-range");
        assert_eq!(slider.min, 0.0);
        assert_eq!(slider.max, 100.0);
        assert_eq!(slider.low, 20.0);
        assert_eq!(slider.high, 80.0);
        assert_eq!(slider.step, None);
        assert_eq!(View::key(&slider), Some(12));
        assert_eq!(View::label(&slider), Some("price-range"));
        assert!(format!("{slider:?}").contains("RangeSlider"));

        let gapped = RangeSlider::new(45.0, 50.0, 0.0..=100.0).min_gap(20.0);
        assert_eq!(gapped.low, 45.0);
        assert_eq!(gapped.high, 65.0);

        let nan_slider = RangeSlider::new(f32::NAN, f32::INFINITY, 10.0..=50.0).min_gap(f32::NAN);
        assert_eq!(nan_slider.low, 10.0);
        assert_eq!(nan_slider.high, 50.0);
        assert_eq!(nan_slider.min_gap, 0.0);
    }

    #[test]
    fn pointer_picks_nearer_thumb_enforces_min_gap_and_commits_on_release() {
        let changes = Arc::new(Mutex::new(Vec::<(f32, f32)>::new()));
        let commits = Arc::new(Mutex::new(Vec::<(f32, f32)>::new()));
        let changes_c = Arc::clone(&changes);
        let commits_c = Arc::clone(&commits);

        // Default thumb_size = 18.0 -> thumb_radius = 9.0.
        // Width = 218.0 -> travel = 200.0 over local x in [9.0, 209.0] (2px per unit).
        let slider = RangeSlider::new(20.0, 80.0, 0.0..=100.0)
            .min_gap(10.0)
            .on_change(move |lo, hi| changes_c.lock().expect("changes").push((lo, hi)))
            .on_commit(move |lo, hi| commits_c.lock().expect("commits").push((lo, hi)));

        let (mut ui, env) = setup_ui(&slider, Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        // Click at x = 29.0 (value = 10.0) -> nearer to low (20.0 at x=49) than high (80.0 at x=169).
        move_mouse(&mut device, &mut ui, [29.0, 14.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Pointer);
        press_mouse(&mut device, &mut ui, env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Grabbing);
        assert_eq!(*changes.lock().expect("changes"), vec![(10.0, 80.0)]);
        assert!(commits.lock().expect("commits").is_empty());

        // Drag low past high - min_gap (70.0) -> clamps to 70.0.
        move_mouse(&mut device, &mut ui, [189.0, 14.0], env);
        assert_eq!(
            *changes.lock().expect("changes"),
            vec![(10.0, 80.0), (70.0, 80.0)]
        );

        release_mouse(&mut device, &mut ui, env);
        assert_eq!(*commits.lock().expect("commits"), vec![(70.0, 80.0)]);

        // Now press at x = 189.0 (value = 90.0) -> nearer to high (80.0) -> drags high to 90.0.
        move_mouse(&mut device, &mut ui, [189.0, 14.0], env);
        press_mouse(&mut device, &mut ui, env);
        release_mouse(&mut device, &mut ui, env);
        assert_eq!(
            *commits.lock().expect("commits"),
            vec![(70.0, 80.0), (20.0, 90.0)]
        );
    }

    #[test]
    fn tie_breaking_prefers_high_on_right_and_low_on_left() {
        let changes = Arc::new(Mutex::new(Vec::<(f32, f32)>::new()));
        let changes_c = Arc::clone(&changes);

        // Coincident thumbs at 50.0 (x = 109.0 on width 218.0).
        let slider = RangeSlider::new(50.0, 50.0, 0.0..=100.0)
            .on_change(move |lo, hi| changes_c.lock().expect("changes").push((lo, hi)));
        let (mut ui, env) = setup_ui(&slider, Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        // Click right of midpoint (x = 129.0 -> value 60.0) moves High.
        move_mouse(&mut device, &mut ui, [129.0, 14.0], env);
        press_mouse(&mut device, &mut ui, env);
        release_mouse(&mut device, &mut ui, env);

        // Click left of midpoint (x = 89.0 -> value 40.0) moves Low.
        move_mouse(&mut device, &mut ui, [89.0, 14.0], env);
        press_mouse(&mut device, &mut ui, env);
        release_mouse(&mut device, &mut ui, env);

        let recorded = changes.lock().expect("changes").clone();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, 50.0);
        assert!((recorded[0].1 - 60.0).abs() < 1e-4);
        assert!((recorded[1].0 - 40.0).abs() < 1e-4);
        assert_eq!(recorded[1].1, 50.0);
    }

    #[test]
    fn keyboard_navigation_space_toggles_active_thumb_and_modifiers_pass_through() {
        let changes = Arc::new(Mutex::new(Vec::<(f32, f32)>::new()));
        let commits = Arc::new(Mutex::new(Vec::<(f32, f32)>::new()));

        let make = |lo: f32, hi: f32| {
            let changes_c = Arc::clone(&changes);
            let commits_c = Arc::clone(&commits);
            RangeSlider::new(lo, hi, 0.0..=100.0)
                .step(5.0)
                .min_gap(10.0)
                .on_change(move |l, h| changes_c.lock().expect("changes").push((l, h)))
                .on_commit(move |l, h| commits_c.lock().expect("commits").push((l, h)))
        };

        let (mut ui, env) = setup_ui(&make(20.0, 80.0), Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        // Focus via Tab -> focus-visible ring renders.
        let scene_unfocused = ui.render(env).expect("render");
        let _ = press_key(
            &mut device,
            &mut ui,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            env,
        );
        let scene_focused = ui.render(env).expect("render");
        assert!(
            scene_focused.phases[0].objects.len() > scene_unfocused.phases[0].objects.len(),
            "keyboard focus should render focus-visible ring around active thumb"
        );

        // Default active thumb is Low: ArrowRight -> (25.0, 80.0).
        let _ = press_key(
            &mut device,
            &mut ui,
            Code::ArrowRight,
            Key::Named(NamedKey::ArrowRight),
            env,
        );
        ui.update(&make(25.0, 80.0), env);

        // Space toggles active thumb to High: ArrowLeft -> (25.0, 75.0).
        let space_eff = press_key(
            &mut device,
            &mut ui,
            Code::Space,
            Key::Character(" ".into()),
            env,
        );
        assert_eq!(space_eff.propagation, Propagation::Stop);

        let _ = press_key(
            &mut device,
            &mut ui,
            Code::ArrowLeft,
            Key::Named(NamedKey::ArrowLeft),
            env,
        );
        ui.update(&make(25.0, 75.0), env);

        // Home on High clamps to low + min_gap = 35.0.
        let _ = press_key(
            &mut device,
            &mut ui,
            Code::Home,
            Key::Named(NamedKey::Home),
            env,
        );

        // Alt+Home must pass through with Propagation::Continue.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::ALT,
        )));
        let alt_eff = press_key(
            &mut device,
            &mut ui,
            Code::Home,
            Key::Named(NamedKey::Home),
            env,
        );
        assert_eq!(alt_eff.propagation, Propagation::Continue);

        assert_eq!(
            *changes.lock().expect("changes"),
            vec![(25.0, 80.0), (25.0, 75.0), (25.0, 35.0)]
        );
        assert_eq!(
            *commits.lock().expect("commits"),
            vec![(25.0, 80.0), (25.0, 75.0), (25.0, 35.0)]
        );
    }

    #[test]
    fn disabled_ignores_input_and_palette_derives_style() {
        let light = ControlPalette::light();
        let themed = RangeSlider::new(10.0, 90.0, 0.0..=100.0).palette(&light);
        assert_eq!(themed.style, Some(RangeSliderStyle::from_palette(&light)));

        let changes = Arc::new(Mutex::new(Vec::<(f32, f32)>::new()));
        let changes_c = Arc::clone(&changes);
        let slider = RangeSlider::new(25.0, 75.0, 0.0..=100.0)
            .disabled(true)
            .on_change(move |l, h| changes_c.lock().expect("changes").push((l, h)));

        let (mut ui, env) = setup_ui(&slider, Bounds::xy(218.0, 28.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut ui, [60.0, 14.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Default);
        press_mouse(&mut device, &mut ui, env);
        release_mouse(&mut device, &mut ui, env);
        let _ = press_key(
            &mut device,
            &mut ui,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            env,
        );
        let _ = press_key(
            &mut device,
            &mut ui,
            Code::ArrowRight,
            Key::Named(NamedKey::ArrowRight),
            env,
        );
        assert!(changes.lock().expect("changes").is_empty());
    }

    #[test]
    fn range_slider_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let bounds = Bounds::xy(218.0, 28.0);

        let mut trackless = ControlPalette::light();
        trackless.well = Color::TRANSPARENT;

        let slider = RangeSlider::new(20.0, 80.0, 0.0..=100.0);
        let mut ui = StandaloneUi::new();
        ui.update(&Provide::new(ControlPalette::dark(), slider.clone()), env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let dark_scene = ui.render(env).expect("dark");
        let dark_count = dark_scene.phases[0].objects.len();

        ui.update(&Provide::new(ControlPalette::light(), slider.clone()), env);
        let _ = ui.poll(env);
        let light_scene = ui.render(env).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );

        ui.update(&Provide::new(trackless, slider), env);
        let _ = ui.poll(env);
        let trackless_scene = ui.render(env).expect("trackless");
        assert_eq!(trackless_scene.phases[0].objects.len(), dark_count - 1);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_slider = RangeSlider::new(20.0, 80.0, 0.0..=100.0);
        let mut shadow_ui = StandaloneUi::new();
        shadow_ui.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(trackless, shadow_slider.clone()),
            ),
            env,
        );
        let _ = shadow_ui.poll(env);
        shadow_ui.layout(bounds, env);
        let shadow_1 = shadow_ui.render(env).expect("shadow 1");
        assert_eq!(shadow_1.phases[0].objects.len(), dark_count - 1);

        shadow_ui.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(trackless, shadow_slider),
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
        let explicit = RangeSlider::new(20.0, 80.0, 0.0..=100.0).palette(&ControlPalette::dark());
        let mut exp_ui = StandaloneUi::new();
        exp_ui.update(&Provide::new(ControlPalette::dark(), explicit.clone()), env);
        let _ = exp_ui.poll(env);
        exp_ui.layout(bounds, env);
        let exp_dark = exp_ui.render(env).expect("exp dark");
        exp_ui.update(&Provide::new(trackless, explicit), env);
        let _ = exp_ui.poll(env);
        let exp_light = exp_ui.render(env).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), dark_count);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
