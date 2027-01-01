//! Reusable wheel-input and exponential-decay smooth scrolling driver.
//!
//! [`SmoothScroller`] does **not** own the scroll offset or content/viewport bounds; each
//! widget remains the single source of truth for its own offset and passes `(current, max)`
//! into [`SmoothScroller::handle_wheel`], [`SmoothScroller::poll_step`], and
//! [`SmoothScroller::clamp_target`].
//!
//! When no per-widget override is configured, [`SmoothScroller`] resolves its effective
//! [`SmoothScroll`] configuration lazily from [`Context::inherited`] (via
//! [`Provide`](matcha_better_tree::provide::Provide)), falling back to
//! [`SmoothScroll::default`].

use std::time::Duration;

use matcha_better_tree::context::Context;
use matcha_better_tree::widget::{DeviceEvent, NextPoll};
use matcha_window::event::device_event::mouse_input::ScrollDelta;
use matcha_window::event::device_event::{DeviceEventData, MouseInput, ScrollUnit};
use web_time::Instant;

use crate::metrics::{sanitize_finite, sanitize_non_negative};

use super::{ScrollAxis, ScrollOffset};

pub(super) const PIXELS_PER_LINE_FALLBACK: f32 = 40.0;
pub(super) const SCROLL_EPSILON: f32 = 1e-4;
const DEFAULT_SMOOTH_TIME_CONSTANT: Duration = Duration::from_millis(60);
const DEFAULT_SMOOTH_SNAP_EPSILON: f32 = 0.5;

/// Parameters for smooth exponential-decay scrolling on discrete mouse-wheel input.
///
/// Can be provided to a subtree via [`Provide<SmoothScroll, _>`](matcha_better_tree::provide::Provide)
/// or overridden per widget with `.smooth_scroll(...)` / `.smooth_scroll_config(...)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothScroll {
    /// Exponential decay time constant. After one `time_constant`, the scroll offset
    /// covers `1 - 1/e` (~63.2%) of the remaining distance to the target.
    /// `Duration::ZERO` disables smoothing. Defaults to `60ms`.
    pub time_constant: Duration,
    /// Remaining-distance threshold in logical pixels at or below which the offset
    /// snaps to the exact target and stops polling. Defaults to `0.5`.
    pub snap_epsilon: f32,
}

impl SmoothScroll {
    /// Configuration that disables smooth scrolling (`time_constant == Duration::ZERO`).
    pub const DISABLED: Self = Self {
        time_constant: Duration::ZERO,
        snap_epsilon: DEFAULT_SMOOTH_SNAP_EPSILON,
    };

    /// Returns a configuration that disables smooth scrolling.
    #[must_use]
    pub const fn disabled() -> Self {
        Self::DISABLED
    }

    /// Returns `true` when smooth interpolation is enabled (`time_constant > 0`).
    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !self.time_constant.is_zero()
    }

    /// Resolves the effective configuration lazily: explicit overrides never read
    /// [`Context::inherited`], avoiding unnecessary subscriptions to `Provide<SmoothScroll, _>`.
    #[must_use]
    pub fn resolve(explicit: Option<Self>, ctx: &mut Context<'_>) -> Self {
        match explicit {
            Some(config) => config,
            None => ctx.inherited::<Self>().copied().unwrap_or_default(),
        }
    }

    #[inline]
    #[must_use]
    fn effective_snap_epsilon(self) -> f32 {
        sanitize_non_negative(self.snap_epsilon).max(SCROLL_EPSILON)
    }
}

impl Default for SmoothScroll {
    fn default() -> Self {
        Self {
            time_constant: DEFAULT_SMOOTH_TIME_CONSTANT,
            snap_epsilon: DEFAULT_SMOOTH_SNAP_EPSILON,
        }
    }
}

/// Applies a `.smooth_scroll(enabled)` toggle to an optional per-widget override.
#[must_use]
pub(crate) fn apply_smooth_scroll_toggle(
    current: Option<SmoothScroll>,
    enabled: bool,
) -> Option<SmoothScroll> {
    if enabled {
        Some(match current {
            Some(cfg) if cfg.is_enabled() => cfg,
            _ => SmoothScroll::default(),
        })
    } else {
        Some(SmoothScroll::DISABLED)
    }
}

/// Result of passing a [`DeviceEvent`] to [`SmoothScroller::handle_wheel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WheelOutcome {
    /// The event was not a scroll input.
    Ignored,
    /// The scroll target is already clamped at the edge along the enabled axis/axes.
    AtEdge,
    /// Apply the returned offset immediately (e.g. `PixelDelta` or smoothing disabled).
    Immediate(ScrollOffset),
    /// Discrete wheel input started or updated a smooth animation target.
    ///
    /// Stop event propagation and request a redraw/frame so [`SmoothScroller::poll_step`]
    /// advances the offset.
    SmoothActive,
    /// Discrete wheel input reversed back onto the current offset and cancelled animation.
    SmoothCancelled,
}

#[derive(Debug, Clone, Copy)]
struct SmoothAnim {
    target: ScrollOffset,
    last_time: Instant,
}

/// Stateless-offset wheel and exponential-decay smooth scrolling driver.
///
/// Embed this inside a widget alongside its own authoritative scroll offset, and call
/// [`Self::handle_wheel`] during input, [`Self::poll_step`] during poll, and
/// [`Self::clamp_target`] / [`Self::cancel`] when layout or external actions change the offset.
#[derive(Debug, Clone, Copy, Default)]
pub struct SmoothScroller {
    config_override: Option<SmoothScroll>,
    anim: Option<SmoothAnim>,
}

impl SmoothScroller {
    /// Creates a `SmoothScroller` that inherits [`SmoothScroll`] from the context (or defaults).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config_override: None,
            anim: None,
        }
    }

    /// Creates a `SmoothScroller` initialized with an optional per-widget override.
    #[must_use]
    pub const fn with_override(config_override: Option<SmoothScroll>) -> Self {
        Self {
            config_override,
            anim: None,
        }
    }

    /// Updates the optional per-widget override. Disabling smoothing cancels any active animation.
    pub fn set_override(&mut self, config_override: Option<SmoothScroll>) {
        self.config_override = config_override;
        if matches!(config_override, Some(c) if !c.is_enabled()) {
            self.anim = None;
        }
    }

    /// Returns `true` when a smooth scroll animation is currently in progress.
    #[inline]
    #[must_use]
    pub const fn is_animating(&self) -> bool {
        self.anim.is_some()
    }

    /// Cancels any active smooth scroll animation without changing the caller's offset.
    pub fn cancel(&mut self) {
        self.anim = None;
    }

    /// Clamps an active animation target to `[0, max]` after layout metrics change,
    /// cancelling the animation if the clamped target no longer differs from `current`.
    ///
    /// Deliberately does not read [`Context::inherited`] so `layout()` never subscribes to
    /// `Provide<SmoothScroll, _>`.
    pub fn clamp_target(&mut self, current: ScrollOffset, max: ScrollOffset, axis: ScrollAxis) {
        if let Some(anim) = &mut self.anim {
            let clamped = clamp_offset(anim.target, max, axis);
            if !offset_moved(current, clamped) {
                self.anim = None;
            } else {
                anim.target = clamped;
            }
        }
    }

    /// Processes a wheel event against `(current, max)` along `axis`.
    ///
    /// Discrete wheel notches ([`ScrollUnit::Line`]) animate smoothly when smoothing is
    /// enabled; continuous pixel deltas ([`ScrollUnit::Pixel`]) or disabled smoothing cancel
    /// any active animation and return [`WheelOutcome::Immediate`].
    pub fn handle_wheel(
        &mut self,
        current: ScrollOffset,
        max: ScrollOffset,
        axis: ScrollAxis,
        event: &DeviceEvent,
        wheel_swap_for_horizontal: bool,
        ctx: &mut Context<'_>,
    ) -> WheelOutcome {
        let Some((raw_delta, unit)) = extract_scroll_input(event) else {
            return WheelOutcome::Ignored;
        };

        let mut dx = sanitize_finite(raw_delta[0], 0.0);
        let mut dy = sanitize_finite(raw_delta[1], 0.0);
        if wheel_swap_for_horizontal
            && axis == ScrollAxis::Horizontal
            && dx == 0.0
            && dy != 0.0
        {
            dx = dy;
            dy = 0.0;
        }

        let effective = SmoothScroll::resolve(self.config_override, ctx);
        let use_smooth = unit == ScrollUnit::Line && effective.is_enabled();
        let current = clamp_offset(current, max, axis);

        if use_smooth {
            let prev_target = self
                .anim
                .map_or(current, |a| clamp_offset(a.target, max, axis));
            let base = ScrollOffset {
                x: smooth_wheel_base_axis(current.x, prev_target.x, dx),
                y: smooth_wheel_base_axis(current.y, prev_target.y, dy),
            };
            let next_target = apply_wheel_delta(base, dx, dy, max, axis);
            if !offset_moved(prev_target, next_target) {
                return WheelOutcome::AtEdge;
            }
            if !offset_moved(current, next_target) {
                self.anim = None;
                return WheelOutcome::SmoothCancelled;
            }
            let last_time = self.anim.map_or_else(|| ctx.frame_time(), |a| a.last_time);
            self.anim = Some(SmoothAnim {
                target: next_target,
                last_time,
            });
            WheelOutcome::SmoothActive
        } else {
            self.anim = None;
            let next = apply_wheel_delta(current, dx, dy, max, axis);
            if offset_moved(current, next) {
                WheelOutcome::Immediate(next)
            } else {
                WheelOutcome::AtEdge
            }
        }
    }

    /// Advances an active smooth scroll animation toward its target using `ctx.frame_time()`.
    ///
    /// Returns `(Some(next_offset), next_poll)` when the caller should commit a new offset,
    /// and `(None, NextPoll::Wait)` immediately on the idle fast path without reading
    /// `ctx.frame_time()` or `ctx.inherited()`.
    pub fn poll_step(
        &mut self,
        current: ScrollOffset,
        max: ScrollOffset,
        axis: ScrollAxis,
        ctx: &mut Context<'_>,
    ) -> (Option<ScrollOffset>, NextPoll) {
        let Some(anim) = self.anim else {
            return (None, NextPoll::Wait);
        };
        let config = SmoothScroll::resolve(self.config_override, ctx);
        if !config.is_enabled() {
            self.anim = None;
            return (None, NextPoll::Wait);
        }
        let now = ctx.frame_time();
        let (next_offset, next_anim, next_poll) = advance_smooth(
            current,
            max,
            anim,
            axis,
            config.effective_snap_epsilon(),
            config.time_constant.as_secs_f32(),
            now,
        );
        self.anim = next_anim;
        (next_offset, next_poll)
    }
}

#[inline]
#[must_use]
pub(super) fn clamp_offset(offset: ScrollOffset, max: ScrollOffset, axis: ScrollAxis) -> ScrollOffset {
    ScrollOffset {
        x: if axis.allows_x() {
            sanitize_non_negative(offset.x).min(max.x)
        } else {
            0.0
        },
        y: if axis.allows_y() {
            sanitize_non_negative(offset.y).min(max.y)
        } else {
            0.0
        },
    }
}

#[inline]
#[must_use]
pub(super) fn apply_wheel_delta(
    current: ScrollOffset,
    dx: f32,
    dy: f32,
    max: ScrollOffset,
    axis: ScrollAxis,
) -> ScrollOffset {
    ScrollOffset {
        x: if axis.allows_x() {
            sanitize_non_negative(current.x - dx).min(max.x)
        } else {
            0.0
        },
        y: if axis.allows_y() {
            sanitize_non_negative(current.y - dy).min(max.y)
        } else {
            0.0
        },
    }
}

#[inline]
#[must_use]
pub(super) fn offset_moved(a: ScrollOffset, b: ScrollOffset) -> bool {
    (b.x - a.x).abs() > SCROLL_EPSILON || (b.y - a.y).abs() > SCROLL_EPSILON
}

#[inline]
#[must_use]
fn smooth_wheel_base_axis(current: f32, target: f32, delta: f32) -> f32 {
    let shift = -delta;
    let remaining = target - current;
    if shift != 0.0 && remaining != 0.0 && shift.signum() != remaining.signum() {
        current
    } else {
        target
    }
}

#[must_use]
fn advance_smooth(
    current: ScrollOffset,
    max: ScrollOffset,
    anim: SmoothAnim,
    axis: ScrollAxis,
    eps: f32,
    tau: f32,
    now: Instant,
) -> (Option<ScrollOffset>, Option<SmoothAnim>, NextPoll) {
    let current = clamp_offset(current, max, axis);
    let target = clamp_offset(anim.target, max, axis);

    if (target.x - current.x).abs() <= eps && (target.y - current.y).abs() <= eps {
        let snap = offset_moved(current, target).then_some(target);
        return (snap, None, NextPoll::Wait);
    }

    let dt = now.saturating_duration_since(anim.last_time).as_secs_f32();
    if dt <= 0.0 {
        return (
            None,
            Some(SmoothAnim {
                target,
                last_time: anim.last_time,
            }),
            NextPoll::Poll,
        );
    }

    let factor = (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0);
    let next_raw = clamp_offset(
        ScrollOffset::new(
            current.x + (target.x - current.x) * factor,
            current.y + (target.y - current.y) * factor,
        ),
        max,
        axis,
    );
    let finished = (target.x - next_raw.x).abs() <= eps && (target.y - next_raw.y).abs() <= eps;
    let next = if finished { target } else { next_raw };

    if !finished && !offset_moved(current, next) {
        return (
            None,
            Some(SmoothAnim {
                target,
                last_time: anim.last_time,
            }),
            NextPoll::Poll,
        );
    }

    if finished {
        (Some(next), None, NextPoll::Wait)
    } else {
        (
            Some(next),
            Some(SmoothAnim {
                target,
                last_time: now,
            }),
            NextPoll::Poll,
        )
    }
}

pub(super) fn extract_scroll_input(event: &DeviceEvent) -> Option<([f32; 2], ScrollUnit)> {
    match event.event() {
        DeviceEventData::MouseInput {
            event: Some(MouseInput::Scroll { delta, unit }),
            ..
        } => Some((*delta, *unit)),
        DeviceEventData::MouseInput {
            event: Some(MouseInput::ScrollRaw { delta }),
            ..
        } => Some(match *delta {
            ScrollDelta::PixelDelta(d) => (d, ScrollUnit::Pixel),
            ScrollDelta::LineDelta(lx, ly) => (
                [lx * PIXELS_PER_LINE_FALLBACK, ly * PIXELS_PER_LINE_FALLBACK],
                ScrollUnit::Line,
            ),
        }),
        _ => None,
    }
}
