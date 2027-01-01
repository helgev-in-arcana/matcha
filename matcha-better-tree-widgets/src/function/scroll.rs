//! Headless scrollable viewport (`ScrollView`) and shared scroll handle (`ScrollState`).
//!
//! `ScrollView` clips its child subtree visually (via a rectangular [`Draw::mask`]) and
//! spatially for pointer hit-testing ([`HitPolicy::CLIP_OPAQUE`]), translates its child by
//! `-offset`, and handles mouse-wheel scrolling without prescribing scrollbar chrome.
//!
//! Three offset synchronization modes are supported:
//! - **Uncontrolled** (`ScrollView::new` / [`ScrollView::initial_offset`]): the retained
//!   widget owns the scroll offset; later view updates do not overwrite it.
//! - **Controlled** ([`ScrollView::offset`]): every view update synchronizes the requested
//!   offset; wheel input proposes the clamped next offset to [`ScrollView::on_scroll`]
//!   without mutating local state directly.
//! - **Shared SSoT** ([`ScrollView::state`]): an external [`ScrollState`] owns the offset
//!   and layout metrics; `apply` and `poll` check its revision counter in O(1) to trigger
//!   relayout when mutated externally.

use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured, Position};
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, Draw, HitPolicy, InputEffect, InputPolicy, LayoutEffect,
    MeasureChildren, MouseRay, NextPoll, PointerCapture, PollEffect, TreeContext, View, Widget,
    WidgetInput, WidgetRender, WidgetState, apply_widget,
};
use matcha_window::event::device_event::mouse_input::ScrollDelta;
use matcha_window::event::device_event::{DeviceEventData, MouseInput, ScrollUnit};
use nalgebra::{Matrix4, Vector3};
use web_time::Instant;

use crate::metrics::{
    AxisMeasured, rect_hit_test, sanitize_finite, sanitize_measured, sanitize_non_negative,
    sanitize_range,
};
use crate::model::resources::empty_clip_mask;
use crate::model::{ShapeStyle, Visual};

use super::SharedCallback;

const PIXELS_PER_LINE_FALLBACK: f32 = 40.0;
const SCROLL_EPSILON: f32 = 1e-4;
const DEFAULT_SMOOTH_TIME_CONSTANT: Duration = Duration::from_millis(60);
const DEFAULT_SMOOTH_SNAP_EPSILON: f32 = 0.5;

type ScrollCallback = SharedCallback<ScrollMetrics>;

/// Parameters for smooth exponential-decay scrolling on discrete mouse-wheel input.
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

impl Default for SmoothScroll {
    fn default() -> Self {
        Self {
            time_constant: DEFAULT_SMOOTH_TIME_CONSTANT,
            snap_epsilon: DEFAULT_SMOOTH_SNAP_EPSILON,
        }
    }
}

impl SmoothScroll {
    #[inline]
    #[must_use]
    fn is_enabled(self) -> bool {
        !self.time_constant.is_zero()
    }

    #[inline]
    #[must_use]
    fn effective_snap_epsilon(self) -> f32 {
        sanitize_non_negative(self.snap_epsilon).max(SCROLL_EPSILON)
    }
}

#[derive(Debug, Clone, Copy)]
struct SmoothAnim {
    target: ScrollOffset,
    last_time: Instant,
}

/// Axes along which a [`ScrollView`] allows scrolling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ScrollAxis {
    /// Scroll vertically along Y; constrain child width to the viewport width.
    #[default]
    Vertical,
    /// Scroll horizontally along X; constrain child height to the viewport height.
    Horizontal,
    /// Scroll freely along both X and Y.
    Both,
}

impl ScrollAxis {
    /// Returns `true` when horizontal scrolling along X is enabled.
    #[must_use]
    pub const fn allows_x(self) -> bool {
        matches!(self, Self::Horizontal | Self::Both)
    }

    /// Returns `true` when vertical scrolling along Y is enabled.
    #[must_use]
    pub const fn allows_y(self) -> bool {
        matches!(self, Self::Vertical | Self::Both)
    }
}

/// Two-dimensional non-negative scroll offset in logical pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScrollOffset {
    pub x: f32,
    pub y: f32,
}

impl ScrollOffset {
    /// Zero scroll offset at the origin.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Creates a `ScrollOffset`, sanitizing `x` and `y` to finite non-negative values.
    #[must_use]
    pub fn new(x: f32, y: f32) -> Self {
        Self {
            x: sanitize_non_negative(x),
            y: sanitize_non_negative(y),
        }
    }
}

/// Snapshot of a [`ScrollView`]'s offset, content extent, and viewport extent.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScrollMetrics {
    pub offset: ScrollOffset,
    pub content_size: [f32; 2],
    pub viewport_size: [f32; 2],
}

impl ScrollMetrics {
    /// Maximum valid scroll offset `max(content_size - viewport_size, 0)` per axis.
    #[must_use]
    pub fn max_offset(self) -> ScrollOffset {
        let cw = sanitize_non_negative(self.content_size[0]);
        let ch = sanitize_non_negative(self.content_size[1]);
        let vw = sanitize_non_negative(self.viewport_size[0]);
        let vh = sanitize_non_negative(self.viewport_size[1]);
        ScrollOffset::new((cw - vw).max(0.0), (ch - vh).max(0.0))
    }
}

#[derive(Debug, Default)]
struct ScrollStateInner {
    offset: ScrollOffset,
    content_size: [f32; 2],
    viewport_size: [f32; 2],
    revision: u64,
}

impl ScrollStateInner {
    fn metrics(&self) -> ScrollMetrics {
        ScrollMetrics {
            offset: self.offset,
            content_size: self.content_size,
            viewport_size: self.viewport_size,
        }
    }
}

/// Shared, thread-safe handle holding scroll offset and layout metrics as a single source
/// of truth for a [`ScrollView`].
///
/// Mutating a `ScrollState` externally increments an internal revision counter that the
/// bound [`ScrollView`] observes in O(1) during `apply` and `poll`. External mutations
/// performed from background tasks require waking the host window/event loop (e.g. a
/// view rebuild or poll wake) if the window is currently idle.
///
/// Bind each `ScrollState` instance to a single [`ScrollView`]; binding the same handle to
/// multiple viewports causes them to overwrite each other's layout metrics and clamping.
#[derive(Clone, Debug)]
pub struct ScrollState {
    inner: Arc<Mutex<ScrollStateInner>>,
}

impl Default for ScrollState {
    fn default() -> Self {
        Self::new()
    }
}

impl ScrollState {
    /// Creates a `ScrollState` starting at [`ScrollOffset::ZERO`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_offset(ScrollOffset::ZERO)
    }

    /// Creates a `ScrollState` initialized to `offset` (sanitized non-negative).
    #[must_use]
    pub fn with_offset(offset: ScrollOffset) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ScrollStateInner {
                offset: sanitize_offset(offset),
                content_size: [0.0, 0.0],
                viewport_size: [0.0, 0.0],
                revision: 0,
            })),
        }
    }

    /// Returns the current scroll offset.
    #[must_use]
    pub fn offset(&self) -> ScrollOffset {
        self.lock_inner().offset
    }

    /// Returns a snapshot of the current offset, content size, and viewport size.
    #[must_use]
    pub fn metrics(&self) -> ScrollMetrics {
        self.lock_inner().metrics()
    }

    /// Sets the scroll offset (sanitized non-negative) and bumps the revision if changed.
    ///
    /// Clamping against the viewport's maximum offset is applied during layout.
    pub fn set_offset(&self, offset: ScrollOffset) {
        let sanitized = sanitize_offset(offset);
        let mut inner = self.lock_inner();
        if inner.offset != sanitized {
            inner.offset = sanitized;
            inner.revision = inner.revision.wrapping_add(1);
        }
    }

    /// Adds finite `(dx, dy)` deltas to the current offset, clamping each axis to `>= 0.0`,
    /// and bumps the revision if changed.
    pub fn scroll_by(&self, dx: f32, dy: f32) {
        let dx = sanitize_finite(dx, 0.0);
        let dy = sanitize_finite(dy, 0.0);
        let mut inner = self.lock_inner();
        let next = ScrollOffset::new(inner.offset.x + dx, inner.offset.y + dy);
        if inner.offset != next {
            inner.offset = next;
            inner.revision = inner.revision.wrapping_add(1);
        }
    }

    fn lock_inner(&self) -> MutexGuard<'_, ScrollStateInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn revision(&self) -> u64 {
        self.lock_inner().revision
    }
}

#[derive(Debug, Clone)]
enum ScrollSource {
    Init(ScrollOffset),
    Always(ScrollOffset),
    Shared(ScrollState),
}

/// Headless scrollable viewport wrapper around a single child [`View`].
///
/// Discrete mouse-wheel input ([`ScrollUnit::Line`]) is smoothly interpolated with
/// exponential decay by default in uncontrolled and shared-[`ScrollState`] modes.
/// Continuous pixel/trackpad input ([`ScrollUnit::Pixel`]), controlled mode
/// ([`ScrollView::offset`]), and external [`ScrollState`] mutations (such as scrollbar
/// dragging, [`ScrollState::set_offset`], or [`ScrollState::scroll_by`]) apply
/// immediately and cancel any active smooth animation.
pub struct ScrollView<V: View> {
    child: V,
    axis: ScrollAxis,
    source: ScrollSource,
    wheel_swap_for_horizontal: bool,
    smooth_scroll: Option<SmoothScroll>,
    on_scroll: Option<ScrollCallback>,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View + fmt::Debug> fmt::Debug for ScrollView<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScrollView")
            .field("child", &self.child)
            .field("axis", &self.axis)
            .field("source", &self.source)
            .field("wheel_swap_for_horizontal", &self.wheel_swap_for_horizontal)
            .field("smooth_scroll", &self.smooth_scroll)
            .field("has_on_scroll", &self.on_scroll.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl<V: View> ScrollView<V> {
    /// Creates an uncontrolled vertical `ScrollView` starting at [`ScrollOffset::ZERO`]
    /// with horizontal wheel-axis swapping and smooth wheel scrolling enabled.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            child,
            axis: ScrollAxis::Vertical,
            source: ScrollSource::Init(ScrollOffset::ZERO),
            wheel_swap_for_horizontal: true,
            smooth_scroll: Some(SmoothScroll::default()),
            on_scroll: None,
            key: None,
            label: None,
        }
    }

    /// Selects which axes can scroll.
    #[must_use]
    pub fn axis(mut self, axis: ScrollAxis) -> Self {
        self.axis = axis;
        self
    }

    /// Configures uncontrolled scrolling starting at `offset` when the widget is first built.
    #[must_use]
    pub fn initial_offset(mut self, offset: ScrollOffset) -> Self {
        self.source = ScrollSource::Init(sanitize_offset(offset));
        self
    }

    /// Configures controlled scrolling synchronized to `offset` on every view update.
    ///
    /// Mouse-wheel events emit the clamped proposed [`ScrollMetrics`] to [`Self::on_scroll`]
    /// without mutating the widget's retained offset directly.
    #[must_use]
    pub fn offset(mut self, offset: ScrollOffset) -> Self {
        self.source = ScrollSource::Always(sanitize_offset(offset));
        self
    }

    /// Binds this `ScrollView` to a shared [`ScrollState`] single source of truth.
    #[must_use]
    pub fn state(mut self, state: ScrollState) -> Self {
        self.source = ScrollSource::Shared(state);
        self
    }

    /// Controls whether vertical-only wheel deltas (`dx == 0 && dy != 0`) are mapped to
    /// horizontal scrolling when `axis == ScrollAxis::Horizontal`. Defaults to `true`.
    #[must_use]
    pub fn wheel_swap_for_horizontal(mut self, swap: bool) -> Self {
        self.wheel_swap_for_horizontal = swap;
        self
    }

    /// Enables or disables smooth scrolling for discrete mouse-wheel input
    /// ([`ScrollUnit::Line`]). Enabled by default.
    ///
    /// Passing `true` preserves any previously configured [`SmoothScroll`] parameters or
    /// falls back to [`SmoothScroll::default`]. Passing `false` applies all wheel deltas
    /// immediately.
    #[must_use]
    pub fn smooth_scroll(mut self, enabled: bool) -> Self {
        self.smooth_scroll = if enabled {
            Some(self.smooth_scroll.unwrap_or_default())
        } else {
            None
        };
        self
    }

    /// Configures smooth scrolling parameters for discrete mouse-wheel input
    /// ([`ScrollUnit::Line`]).
    ///
    /// Setting `config.time_constant` to [`Duration::ZERO`] disables smoothing.
    #[must_use]
    pub fn smooth_scroll_config(mut self, config: SmoothScroll) -> Self {
        self.smooth_scroll = Some(config);
        self
    }

    /// Registers a callback invoked whenever wheel input changes (or in controlled mode,
    /// proposes changing) the scroll offset.
    ///
    /// When smooth scrolling is active, this fires from `poll` on each animation step as
    /// the live offset advances, ensuring [`ScrollState::offset`] matches the reported
    /// [`ScrollMetrics::offset`].
    #[must_use]
    pub fn on_scroll(
        mut self,
        callback: impl Fn(ScrollMetrics) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_scroll = Some(Arc::new(callback));
        self
    }

    view_builders!(key, label);
}

impl<V: View> View for ScrollView<V> {
    type W = ScrollViewWidget<V>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let result = apply_widget(
            widget,
            || {
                let scroll = match &self.source {
                    ScrollSource::Init(offset) => RetainedScroll::Uncontrolled(ScrollMetrics {
                        offset: sanitize_offset(*offset),
                        content_size: [0.0, 0.0],
                        viewport_size: [0.0, 0.0],
                    }),
                    ScrollSource::Always(offset) => {
                        let requested = sanitize_offset(*offset);
                        RetainedScroll::Controlled {
                            requested,
                            metrics: ScrollMetrics {
                                offset: requested,
                                content_size: [0.0, 0.0],
                                viewport_size: [0.0, 0.0],
                            },
                        }
                    }
                    ScrollSource::Shared(state) => {
                        let seen_revision = state.revision();
                        RetainedScroll::Shared {
                            state: state.clone(),
                            seen_revision,
                        }
                    }
                };

                ScrollViewWidget::<V> {
                    axis: self.axis,
                    scroll,
                    wheel_swap_for_horizontal: self.wheel_swap_for_horizontal,
                    smooth_scroll: self.smooth_scroll,
                    smooth_anim: None,
                    on_scroll: self.on_scroll.clone(),
                    _marker: PhantomData,
                }
            },
            |widget| widget.update(self),
        );
        ctx.children(|children| children.child(&self.child));
        result
    }
}

enum RetainedScroll {
    Uncontrolled(ScrollMetrics),
    Controlled {
        requested: ScrollOffset,
        metrics: ScrollMetrics,
    },
    Shared {
        state: ScrollState,
        seen_revision: u64,
    },
}

impl RetainedScroll {
    fn metrics_snapshot(&self) -> ScrollMetrics {
        match self {
            Self::Uncontrolled(m) | Self::Controlled { metrics: m, .. } => *m,
            Self::Shared { state, .. } => state.metrics(),
        }
    }
}

pub struct ScrollViewWidget<V: View> {
    axis: ScrollAxis,
    scroll: RetainedScroll,
    wheel_swap_for_horizontal: bool,
    smooth_scroll: Option<SmoothScroll>,
    smooth_anim: Option<SmoothAnim>,
    on_scroll: Option<ScrollCallback>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> ScrollViewWidget<V> {
    #[inline]
    #[must_use]
    fn active_smooth_config(&self) -> Option<SmoothScroll> {
        self.smooth_scroll.filter(|c| c.is_enabled())
    }

    fn check_shared_revision(&mut self) -> bool {
        if let RetainedScroll::Shared {
            state,
            seen_revision,
        } = &mut self.scroll
        {
            let rev = state.revision();
            if rev != *seen_revision {
                *seen_revision = rev;
                return true;
            }
        }
        false
    }

    fn step_smooth_scroll(&mut self, now: Instant) -> (Option<ScrollMetrics>, NextPoll) {
        let Some(anim) = self.smooth_anim else {
            return (None, NextPoll::Wait);
        };
        let Some(config) = self.active_smooth_config() else {
            self.smooth_anim = None;
            return (None, NextPoll::Wait);
        };
        if matches!(self.scroll, RetainedScroll::Controlled { .. }) {
            self.smooth_anim = None;
            return (None, NextPoll::Wait);
        }

        let axis = self.axis;
        let eps = config.effective_snap_epsilon();
        let tau = config.time_constant.as_secs_f32();
        let dt = now.saturating_duration_since(anim.last_time).as_secs_f32();

        let (commit_metrics, next_anim, next_poll) = match &mut self.scroll {
            RetainedScroll::Uncontrolled(metrics) => {
                let (next_offset, next_anim, next_poll) =
                    advance_smooth(*metrics, anim, axis, eps, tau, dt, now);
                let committed = next_offset.map(|offset| {
                    metrics.offset = offset;
                    *metrics
                });
                (committed, next_anim, next_poll)
            }
            RetainedScroll::Shared {
                state,
                seen_revision,
            } => {
                // Keep lock scope minimal and release before invoking `on_scroll`.
                let mut inner = state.lock_inner();
                if inner.revision != *seen_revision {
                    *seen_revision = inner.revision;
                    (None, None, NextPoll::Wait)
                } else {
                    let (next_offset, next_anim, next_poll) =
                        advance_smooth(inner.metrics(), anim, axis, eps, tau, dt, now);
                    let committed = next_offset.map(|offset| {
                        inner.offset = offset;
                        inner.revision = inner.revision.wrapping_add(1);
                        *seen_revision = inner.revision;
                        inner.metrics()
                    });
                    (committed, next_anim, next_poll)
                }
            }
            RetainedScroll::Controlled { .. } => unreachable!("handled above"),
        };

        self.smooth_anim = next_anim;
        (commit_metrics, next_poll)
    }

    fn resolve_child_xy(&self, child_m: Measured, viewport: [f32; 2]) -> [f32; 2] {
        let child_w = if self.axis.allows_x() {
            let x = AxisMeasured::sanitized(child_m.min.x, child_m.preferred.x, child_m.max.x);
            sanitize_non_negative(x.preferred.max(viewport[0].clamp(x.min, x.max)))
        } else {
            viewport[0]
        };
        let child_h = if self.axis.allows_y() {
            let y = AxisMeasured::sanitized(child_m.min.y, child_m.preferred.y, child_m.max.y);
            sanitize_non_negative(y.preferred.max(viewport[1].clamp(y.min, y.max)))
        } else {
            viewport[1]
        };
        [child_w, child_h]
    }

    fn sync_layout_metrics(
        &mut self,
        content_size: [f32; 2],
        viewport_size: [f32; 2],
    ) -> ScrollOffset {
        let (offset, max) = match &mut self.scroll {
            RetainedScroll::Uncontrolled(metrics) => {
                metrics.content_size = content_size;
                metrics.viewport_size = viewport_size;
                let max = metrics.max_offset();
                metrics.offset = clamp_offset(metrics.offset, max, self.axis);
                (metrics.offset, max)
            }
            RetainedScroll::Controlled { requested, metrics } => {
                metrics.content_size = content_size;
                metrics.viewport_size = viewport_size;
                let max = metrics.max_offset();
                metrics.offset = clamp_offset(*requested, max, self.axis);
                (metrics.offset, max)
            }
            RetainedScroll::Shared {
                state,
                seen_revision,
            } => {
                let mut inner = state.lock_inner();
                if inner.revision != *seen_revision {
                    *seen_revision = inner.revision;
                    self.smooth_anim = None;
                }
                inner.content_size = content_size;
                inner.viewport_size = viewport_size;
                let max = inner.metrics().max_offset();
                inner.offset = clamp_offset(inner.offset, max, self.axis);
                (inner.offset, max)
            }
        };

        let eps = self
            .active_smooth_config()
            .map_or(SCROLL_EPSILON, SmoothScroll::effective_snap_epsilon);
        if let Some(anim) = &mut self.smooth_anim {
            let clamped_target = clamp_offset(anim.target, max, self.axis);
            if (clamped_target.x - offset.x).abs() <= eps
                && (clamped_target.y - offset.y).abs() <= eps
            {
                self.smooth_anim = None;
            } else {
                anim.target = clamped_target;
            }
        }

        offset
    }
}

impl<V: View> ScrollViewWidget<V> {
    fn update(&mut self, view: &ScrollView<V>) -> Dirty {
        self.on_scroll = view.on_scroll.clone();
        self.wheel_swap_for_horizontal = view.wheel_swap_for_horizontal;
        self.smooth_scroll = view.smooth_scroll;
        if self.active_smooth_config().is_none() {
            self.smooth_anim = None;
        }

        let mut dirty = Dirty::empty();
        if self.axis != view.axis {
            self.axis = view.axis;
            self.smooth_anim = None;
            dirty |= Dirty::LAYOUT;
        }

        match (&mut self.scroll, &view.source) {
            (RetainedScroll::Uncontrolled(_), ScrollSource::Init(_)) => {}
            (
                RetainedScroll::Controlled { requested, .. },
                ScrollSource::Always(new_offset),
            ) => {
                self.smooth_anim = None;
                let sanitized = sanitize_offset(*new_offset);
                if *requested != sanitized {
                    *requested = sanitized;
                    dirty |= Dirty::LAYOUT;
                }
            }
            (
                RetainedScroll::Shared {
                    state,
                    seen_revision,
                },
                ScrollSource::Shared(new_state),
            ) => {
                if state.ptr_eq(new_state) {
                    let rev = state.revision();
                    if rev != *seen_revision {
                        *seen_revision = rev;
                        self.smooth_anim = None;
                        dirty |= Dirty::LAYOUT;
                    }
                } else {
                    *seen_revision = new_state.revision();
                    *state = new_state.clone();
                    self.smooth_anim = None;
                    dirty |= Dirty::LAYOUT;
                }
            }
            (current, next_source) => {
                self.smooth_anim = None;
                let snapshot = current.metrics_snapshot();
                let (content_size, viewport_size) = (snapshot.content_size, snapshot.viewport_size);
                *current = match next_source {
                    ScrollSource::Init(_) => RetainedScroll::Uncontrolled(ScrollMetrics {
                        offset: sanitize_offset(snapshot.offset),
                        content_size,
                        viewport_size,
                    }),
                    ScrollSource::Always(offset) => {
                        let requested = sanitize_offset(*offset);
                        RetainedScroll::Controlled {
                            requested,
                            metrics: ScrollMetrics {
                                offset: requested,
                                content_size,
                                viewport_size,
                            },
                        }
                    }
                    ScrollSource::Shared(state) => RetainedScroll::Shared {
                        seen_revision: state.revision(),
                        state: state.clone(),
                    },
                };
                dirty |= Dirty::LAYOUT;
            }
        }

        dirty
    }
}

impl<V: View> Widget for ScrollViewWidget<V> {
    type V = ScrollView<V>;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        if !state.declared {
            self.smooth_anim = None;
            return state.default_effect();
        }
        if self.check_shared_revision() {
            self.smooth_anim = None;
            return state.effect(Dirty::LAYOUT, NextPoll::Wait);
        }
        if self.smooth_anim.is_none() {
            return state.default_effect();
        }

        let now = pass.context().frame_time();
        let (commit_metrics, mut next_poll) = self.step_smooth_scroll(now);
        let mut dirty = Dirty::empty();
        if let Some(metrics) = commit_metrics {
            dirty |= Dirty::LAYOUT;
            if let Some(cb) = &self.on_scroll {
                cb(metrics);
            }
            if self.check_shared_revision() {
                self.smooth_anim = None;
                next_poll = NextPoll::Wait;
            }
        }
        state.effect(dirty, next_poll)
    }

    fn measure(
        &self,
        constraints: Constraints,
        children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let child_constraints = Constraints::new(
            if self.axis.allows_x() {
                [0.0, Constraints::UNBOUNDED]
            } else {
                constraints.x
            },
            if self.axis.allows_y() {
                [0.0, Constraints::UNBOUNDED]
            } else {
                constraints.y
            },
            constraints.z,
        );

        if children.is_empty() {
            return Measured::default();
        }
        let child_m = children.measure_passthrough(child_constraints, ctx);

        let (min_x, pref_x, max_x) = if self.axis.allows_x() {
            (
                0.0,
                clamp_scroll_preferred(child_m.preferred.x, constraints.x),
                Constraints::UNBOUNDED,
            )
        } else {
            (child_m.min.x, child_m.preferred.x, child_m.max.x)
        };
        let (min_y, pref_y, max_y) = if self.axis.allows_y() {
            (
                0.0,
                clamp_scroll_preferred(child_m.preferred.y, constraints.y),
                Constraints::UNBOUNDED,
            )
        } else {
            (child_m.min.y, child_m.preferred.y, child_m.max.y)
        };

        sanitize_measured(
            Bounds::new(min_x, min_y, child_m.min.z),
            Bounds::new(pref_x, pref_y, child_m.preferred.z),
            Bounds::new(max_x, max_y, child_m.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let viewport_w = sanitize_non_negative(bounds.x);
        let viewport_h = sanitize_non_negative(bounds.y);
        let viewport_z = sanitize_non_negative(bounds.z);
        let viewport_size = [viewport_w, viewport_h];

        let child_constraints = Constraints::new(
            if self.axis.allows_x() {
                [0.0, Constraints::UNBOUNDED]
            } else {
                [viewport_w, viewport_w]
            },
            if self.axis.allows_y() {
                [0.0, Constraints::UNBOUNDED]
            } else {
                [viewport_h, viewport_h]
            },
            [0.0, viewport_z],
        );

        let mut content_size = [0.0_f32; 2];
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            let [w, h] = self.resolve_child_xy(m, viewport_size);
            content_size[0] = content_size[0].max(w);
            content_size[1] = content_size[1].max(h);
        });

        let offset = self.sync_layout_metrics(content_size, viewport_size);
        let affine = Matrix4::new_translation(&Vector3::new(-offset.x, -offset.y, 0.0));

        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            let [child_w, child_h] = self.resolve_child_xy(m, viewport_size);
            child.layout(
                Position {
                    bounds: Bounds::new(child_w, child_h, viewport_z),
                    affine,
                },
                ctx,
            );
        });

        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for ScrollViewWidget<V> {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::CLIP_OPAQUE,
            ..Default::default()
        }
    }

    fn hit_bounds(&self, bounds: Bounds) -> Extent {
        Extent::xy(bounds)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<f32> {
        rect_hit_test(bounds, ray)
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        let Some((raw_delta, unit)) = extract_scroll_input(event) else {
            return InputEffect::default();
        };

        let mut dx = sanitize_finite(raw_delta[0], 0.0);
        let mut dy = sanitize_finite(raw_delta[1], 0.0);
        if self.wheel_swap_for_horizontal
            && self.axis == ScrollAxis::Horizontal
            && dx == 0.0
            && dy != 0.0
        {
            dx = dy;
            dy = 0.0;
        }

        let axis = self.axis;
        let use_smooth = unit == ScrollUnit::Line && self.active_smooth_config().is_some();

        if use_smooth && !matches!(self.scroll, RetainedScroll::Controlled { .. }) {
            let (current, max) = match &mut self.scroll {
                RetainedScroll::Uncontrolled(metrics) => {
                    let max = metrics.max_offset();
                    (clamp_offset(metrics.offset, max, axis), max)
                }
                RetainedScroll::Shared {
                    state,
                    seen_revision,
                } => {
                    let inner = state.lock_inner();
                    if inner.revision != *seen_revision {
                        *seen_revision = inner.revision;
                        self.smooth_anim = None;
                    }
                    let max = inner.metrics().max_offset();
                    (clamp_offset(inner.offset, max, axis), max)
                }
                RetainedScroll::Controlled { .. } => unreachable!("excluded above"),
            };

            let prev_target = self
                .smooth_anim
                .map_or(current, |a| clamp_offset(a.target, max, axis));
            let base = ScrollOffset {
                x: smooth_wheel_base_axis(current.x, prev_target.x, dx),
                y: smooth_wheel_base_axis(current.y, prev_target.y, dy),
            };
            let next_target = apply_wheel_delta(base, dx, dy, max, axis);
            if !offset_moved(prev_target, next_target) {
                return InputEffect::default();
            }
            if !offset_moved(current, next_target) {
                self.smooth_anim = None;
                return InputEffect::stop(Dirty::empty(), PointerCapture::None);
            }
            let last_time = self
                .smooth_anim
                .map_or_else(|| ctx.frame_time(), |a| a.last_time);
            self.smooth_anim = Some(SmoothAnim {
                target: next_target,
                last_time,
            });
            return InputEffect::stop(Dirty::LAYOUT, PointerCapture::None);
        }

        let outcome = match &mut self.scroll {
            RetainedScroll::Uncontrolled(metrics) => {
                self.smooth_anim = None;
                let max = metrics.max_offset();
                let current = clamp_offset(metrics.offset, max, axis);
                let next = apply_wheel_delta(current, dx, dy, max, axis);
                if offset_moved(current, next) {
                    metrics.offset = next;
                    Some((*metrics, Dirty::LAYOUT))
                } else {
                    None
                }
            }
            RetainedScroll::Controlled { metrics, .. } => {
                if self.on_scroll.is_none() {
                    None
                } else {
                    let max = metrics.max_offset();
                    let current = clamp_offset(metrics.offset, max, axis);
                    let next = apply_wheel_delta(current, dx, dy, max, axis);
                    if offset_moved(current, next) {
                        let proposed = ScrollMetrics {
                            offset: next,
                            content_size: metrics.content_size,
                            viewport_size: metrics.viewport_size,
                        };
                        Some((proposed, Dirty::empty()))
                    } else {
                        None
                    }
                }
            }
            RetainedScroll::Shared {
                state,
                seen_revision,
            } => {
                self.smooth_anim = None;
                // Keep lock scope minimal and release before invoking `on_scroll`.
                let updated = {
                    let mut inner = state.lock_inner();
                    if inner.revision != *seen_revision {
                        *seen_revision = inner.revision;
                    }
                    let max = inner.metrics().max_offset();
                    let current = clamp_offset(inner.offset, max, axis);
                    let next = apply_wheel_delta(current, dx, dy, max, axis);
                    if offset_moved(current, next) {
                        inner.offset = next;
                        inner.revision = inner.revision.wrapping_add(1);
                        Some((inner.metrics(), inner.revision))
                    } else {
                        None
                    }
                };
                updated.map(|(metrics, rev)| {
                    *seen_revision = rev;
                    (metrics, Dirty::LAYOUT)
                })
            }
        };

        if let Some((metrics, dirty)) = outcome {
            if let Some(cb) = &self.on_scroll {
                cb(metrics);
            }
            InputEffect::stop(dirty, PointerCapture::None)
        } else {
            InputEffect::default()
        }
    }
}

impl<V: View> WidgetRender for ScrollViewWidget<V> {
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        Draw {
            mask: Some(
                ShapeStyle::rect()
                    .clip_mask(bounds, ctx)
                    .unwrap_or_else(empty_clip_mask),
            ),
            ..Draw::default()
        }
    }
}

#[inline]
#[must_use]
fn sanitize_offset(offset: ScrollOffset) -> ScrollOffset {
    ScrollOffset::new(offset.x, offset.y)
}

#[inline]
#[must_use]
fn clamp_scroll_preferred(child_preferred: f32, incoming_range: [f32; 2]) -> f32 {
    let [lo, hi] = sanitize_range(incoming_range);
    let pref = sanitize_non_negative(child_preferred);
    if hi.is_finite() {
        pref.clamp(lo, hi)
    } else {
        pref.max(lo)
    }
}

#[inline]
#[must_use]
fn clamp_offset(offset: ScrollOffset, max: ScrollOffset, axis: ScrollAxis) -> ScrollOffset {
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
fn apply_wheel_delta(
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
    metrics: ScrollMetrics,
    anim: SmoothAnim,
    axis: ScrollAxis,
    eps: f32,
    tau: f32,
    dt: f32,
    now: Instant,
) -> (Option<ScrollOffset>, Option<SmoothAnim>, NextPoll) {
    let max = metrics.max_offset();
    let current = clamp_offset(metrics.offset, max, axis);
    let target = clamp_offset(anim.target, max, axis);

    if (target.x - current.x).abs() <= eps && (target.y - current.y).abs() <= eps {
        let snap = offset_moved(current, target).then_some(target);
        return (snap, None, NextPoll::Wait);
    }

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

#[inline]
#[must_use]
fn offset_moved(a: ScrollOffset, b: ScrollOffset) -> bool {
    (b.x - a.x).abs() > SCROLL_EPSILON || (b.y - a.y).abs() > SCROLL_EPSILON
}

fn extract_scroll_input(event: &DeviceEvent) -> Option<([f32; 2], ScrollUnit)> {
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

pub(crate) fn extract_scroll_delta(event: &DeviceEvent) -> Option<[f32; 2]> {
    extract_scroll_input(event).map(|(delta, _)| delta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{MeasureLog, MeasureProbe};
    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::widget::Propagation;
    use matcha_window::event::device_event::DeviceEventState;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct ProbeData {
        measured_constraints: Vec<Constraints>,
        layout_bounds: Vec<Bounds>,
        parent_measured: Vec<Measured>,
        last_pointer: Option<[f32; 2]>,
    }

    impl MeasureLog for ProbeData {
        fn record(&mut self, measured: Measured) {
            self.parent_measured.push(measured);
        }
    }

    #[derive(Clone)]
    struct ProbeLeaf {
        reported: Measured,
        data: Arc<Mutex<ProbeData>>,
    }

    impl View for ProbeLeaf {
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                let changed = widget.reported != self.reported;
                widget.reported = self.reported;
                widget.data = Arc::clone(&self.data);
                let dirty = if changed {
                    Dirty::LAYOUT
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (Box::new(self.clone()), Dirty::empty())
            }
        }
    }

    impl Widget for ProbeLeaf {
        type V = Self;

        fn measure(
            &self,
            constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            self.data
                .lock()
                .expect("probe lock")
                .measured_constraints
                .push(constraints);
            self.reported
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            self.data
                .lock()
                .expect("probe lock")
                .layout_bounds
                .push(bounds);
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for ProbeLeaf {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: HitPolicy::OPAQUE,
                ..Default::default()
            }
        }

        fn input(
            &mut self,
            _bounds: Bounds,
            event: &DeviceEvent,
            _ctx: &mut Context<'_>,
        ) -> InputEffect {
            if let Some(pos) = event.mouse_position() {
                self.data.lock().expect("probe lock").last_pointer = Some(pos);
            }
            InputEffect::default()
        }
    }

    impl WidgetRender for ProbeLeaf {}

    struct FixedBox<V: View> {
        size: Bounds,
        child: V,
    }

    impl<V: View> View for FixedBox<V> {
        type W = FixedBoxWidget<V>;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let (widget, dirty) = if let Some(mut widget) = widget {
                let dirty = if widget.size != self.size {
                    widget.size = self.size;
                    Dirty::LAYOUT
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (
                    Box::new(FixedBoxWidget::<V> {
                        size: self.size,
                        _marker: PhantomData,
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.child));
            (widget, dirty)
        }
    }

    struct FixedBoxWidget<V: View> {
        size: Bounds,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for FixedBoxWidget<V> {
        type V = FixedBox<V>;

        fn measure(
            &self,
            _: Constraints,
            _: MeasureChildren<'_, ()>,
            _: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(self.size)
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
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

    impl<V: View> WidgetInput for FixedBoxWidget<V> {}

    impl<V: View> WidgetRender for FixedBoxWidget<V> {}

    fn dispatch_wheel(
        ui: &mut StandaloneUi,
        position: [f32; 2],
        delta: ScrollDelta,
        env: FrameEnv,
    ) -> InputEffect {
        let mut device = DeviceEventState::default();
        let moved = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position }),
            }))
            .expect("move event");
        let _ = ui.input(&moved, env);

        let scrolled = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ScrollRaw { delta }),
            }))
            .expect("scroll event");
        ui.input(&scrolled, env)
    }

    fn dispatch_move(ui: &mut StandaloneUi, position: [f32; 2], env: FrameEnv) {
        let mut device = DeviceEventState::default();
        let moved = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position }),
            }))
            .expect("move event");
        let _ = ui.input(&moved, env);
    }

    #[test]
    fn value_types_and_scroll_state_sanitize_inputs() {
        assert!(!ScrollAxis::Vertical.allows_x());
        assert!(ScrollAxis::Vertical.allows_y());
        assert!(ScrollAxis::Horizontal.allows_x());
        assert!(!ScrollAxis::Horizontal.allows_y());
        assert!(ScrollAxis::Both.allows_x());
        assert!(ScrollAxis::Both.allows_y());
        assert_eq!(ScrollAxis::default(), ScrollAxis::Vertical);

        assert_eq!(ScrollOffset::ZERO, ScrollOffset { x: 0.0, y: 0.0 });
        assert_eq!(
            ScrollOffset::new(-10.0, f32::NAN),
            ScrollOffset { x: 0.0, y: 0.0 }
        );
        assert_eq!(
            ScrollOffset::new(f32::INFINITY, 25.0),
            ScrollOffset { x: 0.0, y: 25.0 }
        );

        let metrics = ScrollMetrics {
            offset: ScrollOffset::new(10.0, 20.0),
            content_size: [150.0, 400.0],
            viewport_size: [200.0, 100.0],
        };
        assert_eq!(metrics.max_offset(), ScrollOffset::new(0.0, 300.0));

        let bad_metrics = ScrollMetrics {
            offset: ScrollOffset::ZERO,
            content_size: [f32::NAN, -50.0],
            viewport_size: [10.0, f32::INFINITY],
        };
        assert_eq!(bad_metrics.max_offset(), ScrollOffset::ZERO);

        let state = ScrollState::with_offset(ScrollOffset::new(-5.0, 40.0));
        assert_eq!(state.offset(), ScrollOffset::new(0.0, 40.0));
        assert_eq!(state.revision(), 0);

        // No-op set_offset does not bump revision.
        state.set_offset(ScrollOffset::new(0.0, 40.0));
        assert_eq!(state.revision(), 0);

        state.set_offset(ScrollOffset::new(12.0, 80.0));
        assert_eq!(state.offset(), ScrollOffset::new(12.0, 80.0));
        assert_eq!(state.revision(), 1);

        state.scroll_by(-20.0, 15.0);
        assert_eq!(state.offset(), ScrollOffset::new(0.0, 95.0));
        assert_eq!(state.revision(), 2);

        // Non-finite deltas are ignored without bumping revision.
        state.scroll_by(f32::NAN, f32::INFINITY);
        assert_eq!(state.offset(), ScrollOffset::new(0.0, 95.0));
        assert_eq!(state.revision(), 2);
    }

    #[test]
    fn measure_layout_and_render_clip_preserve_z_and_non_scrollable_axis() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let child_m = Measured::new(
            Bounds::new(30.0, 50.0, 1.0),
            Bounds::new(80.0, 500.0, 2.0),
            Bounds::new(120.0, 800.0, 3.0),
        );
        let view = ScrollView::new(ProbeLeaf {
            reported: child_m,
            data: Arc::clone(&data),
        })
        .key(7)
        .label("main-scroll");

        assert_eq!(View::key(&view), Some(7));
        assert_eq!(View::label(&view), Some("main-scroll"));

        let incoming = Constraints::new([10.0, 200.0], [20.0, 150.0], [1.0, 9.0]);
        let driver = MeasureProbe {
            constraints: incoming,
            observed: Arc::clone(&data),
            child: view,
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(100.0, 150.0, 4.0), env);
        let scene = ui.render(env).expect("render succeeds");

        let guard = data.lock().expect("probe lock");
        // Measure passed X=[10, 200], Y=[0, UNBOUNDED], Z=[1, 9] to child.
        assert_eq!(
            guard.measured_constraints[0],
            Constraints::new([10.0, 200.0], [0.0, Constraints::UNBOUNDED], [1.0, 9.0])
        );
        // Reported Measured: X preserved, Y=[0, 150 (clamped to incoming max 150), UNBOUNDED], Z preserved.
        assert_eq!(
            guard.parent_measured[0],
            Measured::new(
                Bounds::new(30.0, 0.0, 1.0),
                Bounds::new(80.0, 150.0, 2.0),
                Bounds::new(120.0, Constraints::UNBOUNDED, 3.0),
            )
        );
        // Layout gave child tight non-scrollable width=100, content height=500, z=4.
        assert_eq!(guard.layout_bounds, vec![Bounds::new(100.0, 500.0, 4.0)]);
        // Headless: no color objects, rectangular clip mask attached.
        assert!(scene.phases[0].objects.is_empty());
        assert!(!scene.pixel_masks.is_empty());
    }

    #[test]
    fn uncontrolled_scroll_moves_clamps_and_persists_across_updates() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let events = Arc::new(Mutex::new(Vec::<ScrollMetrics>::new()));
        let events_cb = Arc::clone(&events);

        let make_view = |cb: Arc<Mutex<Vec<ScrollMetrics>>>| {
            ScrollView::new(ProbeLeaf {
                reported: Measured::exact(Bounds::xy(100.0, 400.0)),
                data: Arc::clone(&data),
            })
            .initial_offset(ScrollOffset::new(0.0, 50.0))
            .on_scroll(move |m| cb.lock().expect("events lock").push(m))
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&make_view(Arc::clone(&events_cb)), env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        // Initial offset 50 translates child by -50, so pointer at y=20 hits child at y=70.
        dispatch_move(&mut ui, [10.0, 20.0], env);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 70.0]));

        // Wheel down (negative dy = -120) increases offset from 50 -> 170.
        let eff = dispatch_wheel(
            &mut ui,
            [10.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -120.0]),
            env,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        assert!(eff.dirty.contains(Dirty::LAYOUT));

        ui.layout(Bounds::xy(100.0, 100.0), env);
        dispatch_move(&mut ui, [10.0, 20.0], env);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 190.0]));

        // Re-updating with Init(50) and a new callback must NOT reset retained offset 170
        // and must return Dirty::empty() (no redundant relayout).
        let layouts_before = data.lock().expect("probe lock").layout_bounds.len();
        ui.update(&make_view(Arc::clone(&events_cb)), env);
        ui.layout(Bounds::xy(100.0, 100.0), env);
        assert_eq!(
            data.lock().expect("probe lock").layout_bounds.len(),
            layouts_before
        );
        dispatch_move(&mut ui, [10.0, 20.0], env);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 190.0]));

        // Wheel way past bottom clamps to max_offset = 400 - 100 = 300.
        let eff = dispatch_wheel(
            &mut ui,
            [10.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -500.0]),
            env,
        );
        assert_eq!(eff.propagation, Propagation::Stop);

        // Already at bottom edge -> returns Continue and emits no callback.
        let eff_edge = dispatch_wheel(
            &mut ui,
            [10.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -40.0]),
            env,
        );
        assert_eq!(eff_edge.propagation, Propagation::Continue);
        assert_eq!(eff_edge.dirty, Dirty::empty());

        let recorded = events.lock().expect("events lock");
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].offset, ScrollOffset::new(0.0, 170.0));
        assert_eq!(recorded[1].offset, ScrollOffset::new(0.0, 300.0));
    }

    #[test]
    fn scroll_raw_line_delta_uses_fallback_pixels_per_line() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let events = Arc::new(Mutex::new(Vec::<ScrollMetrics>::new()));
        let events_cb = Arc::clone(&events);

        let view = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 400.0)),
            data: Arc::clone(&data),
        })
        .smooth_scroll(false)
        .on_scroll(move |m| events_cb.lock().expect("events lock").push(m));

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&view, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        // Send a raw ScrollRaw::LineDelta directly (bypassing DeviceEventState conversion)
        // to exercise ScrollView's built-in 40 px/line fallback.
        let raw_event = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw {
                delta: ScrollDelta::LineDelta(0.0, -2.0),
            }),
        });
        let eff = ui.input(&raw_event, env);
        assert_eq!(eff.propagation, Propagation::Stop);
        let recorded = events.lock().expect("events lock");
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].offset, ScrollOffset::new(0.0, 80.0));
    }

    #[test]
    fn nested_scroll_view_propagates_to_outer_at_edge() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let inner_events = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let outer_events = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let inner_cb = Arc::clone(&inner_events);
        let outer_cb = Arc::clone(&outer_events);

        let inner = FixedBox {
            size: Bounds::xy(100.0, 200.0),
            child: ScrollView::new(ProbeLeaf {
                reported: Measured::exact(Bounds::xy(100.0, 250.0)),
                data: Arc::clone(&data),
            })
            .on_scroll(move |m| inner_cb.lock().expect("inner lock").push(m.offset)),
        };
        let outer = ScrollView::new(inner)
            .on_scroll(move |m| outer_cb.lock().expect("outer lock").push(m.offset));

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&outer, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        // First scroll down by 50 reaches inner's max_offset (250 - 200 = 50); outer untouched.
        let eff1 = dispatch_wheel(
            &mut ui,
            [20.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -50.0]),
            env,
        );
        assert_eq!(eff1.propagation, Propagation::Stop);
        assert_eq!(
            *inner_events.lock().expect("inner lock"),
            vec![ScrollOffset::new(0.0, 50.0)]
        );
        assert!(outer_events.lock().expect("outer lock").is_empty());

        ui.layout(Bounds::xy(100.0, 100.0), env);

        // Second scroll down: inner is at bottom edge -> Continue -> outer scrolls by 30!
        let eff2 = dispatch_wheel(
            &mut ui,
            [20.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -30.0]),
            env,
        );
        assert_eq!(eff2.propagation, Propagation::Stop);
        assert_eq!(inner_events.lock().expect("inner lock").len(), 1);
        assert_eq!(
            *outer_events.lock().expect("outer lock"),
            vec![ScrollOffset::new(0.0, 30.0)]
        );
    }

    #[test]
    fn shared_scroll_state_detects_external_mutations_in_poll_and_avoids_deadlock() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let state = ScrollState::new();
        let state_in_cb = state.clone();
        let observed = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let observed_cb = Arc::clone(&observed);

        let view = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 500.0)),
            data: Arc::clone(&data),
        })
        .state(state.clone())
        .on_scroll(move |m| {
            // Reading `state` inside `on_scroll` must never deadlock.
            assert_eq!(state_in_cb.offset(), m.offset);
            observed_cb.lock().expect("obs lock").push(m.offset);
        });

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&view, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);
        assert_eq!(
            state.metrics(),
            ScrollMetrics {
                offset: ScrollOffset::ZERO,
                content_size: [100.0, 500.0],
                viewport_size: [100.0, 100.0],
            }
        );

        // External mutation picked up via `poll` without requiring a new `tree.update`.
        state.set_offset(ScrollOffset::new(0.0, 150.0));
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);
        dispatch_move(&mut ui, [10.0, 10.0], env);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 160.0]));

        // Subsequent poll without mutation causes no redundant relayout.
        let layout_count_before = data.lock().expect("probe lock").layout_bounds.len();
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);
        assert_eq!(
            data.lock().expect("probe lock").layout_bounds.len(),
            layout_count_before
        );

        // Wheel updates `ScrollState` directly and fires `on_scroll` safely.
        let eff = dispatch_wheel(
            &mut ui,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -50.0]),
            env,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(state.offset(), ScrollOffset::new(0.0, 200.0));
        assert_eq!(
            *observed.lock().expect("obs lock"),
            vec![ScrollOffset::new(0.0, 200.0)]
        );
    }

    #[test]
    fn controlled_always_offset_emits_proposal_without_mutating_local_offset() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let proposed = Arc::new(Mutex::new(Vec::<ScrollMetrics>::new()));
        let proposed_cb = Arc::clone(&proposed);

        let make_view = |offset: ScrollOffset, cb: Arc<Mutex<Vec<ScrollMetrics>>>| {
            ScrollView::new(ProbeLeaf {
                reported: Measured::exact(Bounds::xy(100.0, 400.0)),
                data: Arc::clone(&data),
            })
            .offset(offset)
            .on_scroll(move |m| cb.lock().expect("proposed lock").push(m))
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(
            &make_view(ScrollOffset::new(0.0, 20.0), Arc::clone(&proposed_cb)),
            env,
        );
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        // Wheel proposes 20 + 60 = 80, returns Stop + Dirty::empty(), does NOT move child.
        let eff = dispatch_wheel(
            &mut ui,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -60.0]),
            env,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(eff.dirty, Dirty::empty());
        assert_eq!(proposed.lock().expect("proposed lock").len(), 1);
        assert_eq!(
            proposed.lock().expect("proposed lock")[0].offset,
            ScrollOffset::new(0.0, 80.0)
        );

        ui.layout(Bounds::xy(100.0, 100.0), env);
        dispatch_move(&mut ui, [10.0, 10.0], env);
        assert_eq!(
            data.lock().expect("probe lock").last_pointer,
            Some([10.0, 30.0]),
            "controlled mode must keep offset=20 until parent updates view"
        );

        // Parent applies the proposed offset -> child moves to 80.
        ui.update(
            &make_view(ScrollOffset::new(0.0, 80.0), Arc::clone(&proposed_cb)),
            env,
        );
        ui.layout(Bounds::xy(100.0, 100.0), env);
        dispatch_move(&mut ui, [10.0, 10.0], env);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 90.0]));

        // Wheel at top edge (offset=0, dy > 0) returns Continue.
        ui.update(
            &make_view(ScrollOffset::ZERO, Arc::clone(&proposed_cb)),
            env,
        );
        ui.layout(Bounds::xy(100.0, 100.0), env);
        let eff_edge = dispatch_wheel(
            &mut ui,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, 40.0]),
            env,
        );
        assert_eq!(eff_edge.propagation, Propagation::Continue);
    }

    #[test]
    fn horizontal_wheel_swap_can_be_enabled_or_disabled() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let hits = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let hits_cb = Arc::clone(&hits);

        let view_swapped = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(500.0, 100.0)),
            data: Arc::clone(&data),
        })
        .axis(ScrollAxis::Horizontal)
        .on_scroll(move |m| hits_cb.lock().expect("hits lock").push(m.offset));

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&view_swapped, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        // Default wheel_swap_for_horizontal(true) maps dy=-45 to dx=-45 -> offset.x = 45.
        let eff = dispatch_wheel(
            &mut ui,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -45.0]),
            env,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(
            *hits.lock().expect("hits lock"),
            vec![ScrollOffset::new(45.0, 0.0)]
        );

        // Disable wheel swap -> pure vertical wheel delta is ignored (Continue).
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let view_no_swap = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(500.0, 100.0)),
            data: Arc::clone(&data),
        })
        .axis(ScrollAxis::Horizontal)
        .wheel_swap_for_horizontal(false)
        .on_scroll(move |_| {
            calls_cb.fetch_add(1, Ordering::Relaxed);
        });
        ui.update(&view_no_swap, env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        let eff_ignored = dispatch_wheel(
            &mut ui,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -45.0]),
            env,
        );
        assert_eq!(eff_ignored.propagation, Propagation::Continue);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn measure_clamps_preferred_to_finite_constraints_and_leaves_unbounded_unclamped() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let child_m = Measured::exact(Bounds::xy(80.0, 500.0));
        let make_driver = |constraints: Constraints, axis: ScrollAxis| MeasureProbe {
            constraints,
            observed: Arc::clone(&data),
            child: ScrollView::new(ProbeLeaf {
                reported: child_m,
                data: Arc::clone(&data),
            })
            .axis(axis),
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();

        // Finite Y constraint [0, 100]: 80x500 child reports preferred.y == 100.0.
        ui.update(
            &make_driver(
                Constraints::new([0.0, 200.0], [0.0, 100.0], [0.0, 0.0]),
                ScrollAxis::Vertical,
            ),
            env,
        );
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(200.0, 100.0), env);
        assert_eq!(
            data.lock().expect("probe lock").parent_measured.last().copied(),
            Some(Measured::new(
                Bounds::xy(80.0, 0.0),
                Bounds::xy(80.0, 100.0),
                Bounds::xy(80.0, Constraints::UNBOUNDED),
            ))
        );

        // Unbounded Y constraint [0, UNBOUNDED]: preferred.y stays unclamped at 500.0.
        ui.update(
            &make_driver(
                Constraints::new([0.0, 200.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
                ScrollAxis::Vertical,
            ),
            env,
        );
        ui.layout(Bounds::xy(200.0, 100.0), env);
        assert_eq!(
            data.lock().expect("probe lock").parent_measured.last().copied(),
            Some(Measured::new(
                Bounds::xy(80.0, 0.0),
                Bounds::xy(80.0, 500.0),
                Bounds::xy(80.0, Constraints::UNBOUNDED),
            ))
        );

        // Both-axis scrolling with finite X=[0, 50], Y=[0, 100] clamps both preferred axes.
        ui.update(
            &make_driver(
                Constraints::new([0.0, 50.0], [0.0, 100.0], [0.0, 0.0]),
                ScrollAxis::Both,
            ),
            env,
        );
        ui.layout(Bounds::xy(50.0, 100.0), env);
        assert_eq!(
            data.lock().expect("probe lock").parent_measured.last().copied(),
            Some(Measured::new(
                Bounds::xy(0.0, 0.0),
                Bounds::xy(50.0, 100.0),
                Bounds::xy(Constraints::UNBOUNDED, Constraints::UNBOUNDED),
            ))
        );
    }

    #[test]
    fn switching_to_uncontrolled_preserves_currently_applied_offset() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let make_leaf = || ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 500.0)),
            data: Arc::clone(&data),
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();

        // 1. Always(120) -> Init(5): applied offset 120 must be preserved (not reset to 5).
        let controlled = ScrollView::new(make_leaf()).offset(ScrollOffset::new(0.0, 120.0));
        ui.update(&controlled, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        let uncontrolled = ScrollView::new(make_leaf()).initial_offset(ScrollOffset::new(0.0, 5.0));
        ui.update(&uncontrolled, env);
        ui.layout(Bounds::xy(100.0, 100.0), env);
        dispatch_move(&mut ui, [10.0, 20.0], env);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 140.0]));

        // 2. Shared(150) -> Init(10): applied offset 150 must be preserved (not reset to 10).
        let state = ScrollState::with_offset(ScrollOffset::new(0.0, 150.0));
        let shared = ScrollView::new(make_leaf()).state(state);
        ui.update(&shared, env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        let uncontrolled2 =
            ScrollView::new(make_leaf()).initial_offset(ScrollOffset::new(0.0, 10.0));
        ui.update(&uncontrolled2, env);
        ui.layout(Bounds::xy(100.0, 100.0), env);
        dispatch_move(&mut ui, [10.0, 20.0], env);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 170.0]));
    }

    #[test]
    fn controlled_without_on_scroll_continues_propagation_to_parent() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let outer_events = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let outer_cb = Arc::clone(&outer_events);

        // Read-only controlled inner viewport (no `on_scroll`) inside a scrollable parent.
        let inner = FixedBox {
            size: Bounds::xy(100.0, 200.0),
            child: ScrollView::new(ProbeLeaf {
                reported: Measured::exact(Bounds::xy(100.0, 400.0)),
                data: Arc::clone(&data),
            })
            .offset(ScrollOffset::ZERO),
        };
        let outer = ScrollView::new(inner)
            .on_scroll(move |m| outer_cb.lock().expect("outer lock").push(m.offset));

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&outer, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(100.0, 100.0), env);

        let eff = dispatch_wheel(
            &mut ui,
            [20.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -35.0]),
            env,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(
            *outer_events.lock().expect("outer lock"),
            vec![ScrollOffset::new(0.0, 35.0)]
        );
    }

    #[test]
    fn zero_area_viewport_rejects_hit_test_and_layout_sanitizes_z() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let scrolls = Arc::new(Mutex::new(0usize));
        let scrolls_cb = Arc::clone(&scrolls);

        let view = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 400.0)),
            data: Arc::clone(&data),
        })
        .on_scroll(move |_| *scrolls_cb.lock().expect("scrolls") += 1);

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&view, env);
        let _ = ui.poll(env);

        // Zero-width viewport with negative Z: child receives sanitized z=0.0, and edge hit [0, 50] is rejected.
        ui.layout(Bounds::new(0.0, 100.0, -5.0), env);
        assert_eq!(
            data.lock().expect("probe lock").layout_bounds.last().copied(),
            Some(Bounds::new(0.0, 400.0, 0.0))
        );

        let eff = dispatch_wheel(
            &mut ui,
            [0.0, 50.0],
            ScrollDelta::PixelDelta([0.0, -40.0]),
            env,
        );
        assert_eq!(eff.propagation, Propagation::Continue);
        assert_eq!(*scrolls.lock().expect("scrolls"), 0);
        assert_eq!(data.lock().expect("probe lock").last_pointer, None);
    }

    #[test]
    fn smooth_scroll_line_delta_interpolates_via_poll_and_snaps() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let state = ScrollState::new();
        let state_cb = state.clone();
        let observed = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let observed_cb = Arc::clone(&observed);

        let view = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 800.0)),
            data: Arc::clone(&data),
        })
        .state(state.clone())
        .on_scroll(move |m| {
            assert_eq!(state_cb.offset(), m.offset);
            observed_cb.lock().expect("observed lock").push(m.offset);
        });

        let t0 = Instant::now();
        let env0 = FrameEnv::default().with_frame_time(t0);
        let mut ui = StandaloneUi::new();
        ui.update(&view, env0);
        let _ = ui.poll(env0);
        ui.layout(Bounds::xy(100.0, 100.0), env0);

        // Processed LineDelta(-3.0) -> 120px target, offset must stay 0 immediately on input.
        let eff = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -3.0), env0);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert!(eff.dirty.contains(Dirty::LAYOUT));
        assert_eq!(state.offset(), ScrollOffset::ZERO);
        assert!(observed.lock().expect("observed lock").is_empty());

        // Same timestamp poll keeps animation alive without advancing offset.
        let s_same = ui.poll(env0);
        assert_eq!(s_same.next_poll, NextPoll::Poll);
        assert_eq!(state.offset(), ScrollOffset::ZERO);

        // After one time constant (60ms), offset should be ~120 * (1 - 1/e) ~= 75.85px.
        let env1 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60));
        let s1 = ui.poll(env1);
        assert_eq!(s1.next_poll, NextPoll::Poll);
        assert!(s1.dirty.contains(Dirty::LAYOUT));
        let expected_1tau = 120.0 * (1.0 - (-1.0_f32).exp());
        assert!(
            (state.offset().y - expected_1tau).abs() < 0.5,
            "expected ~{expected_1tau}, got {}",
            state.offset().y
        );

        // Advance in 16ms steps until settled; offset increases monotonically and snaps to 120.
        let mut prev_y = state.offset().y;
        let mut now = t0 + Duration::from_millis(60);
        let mut settled = false;
        for _ in 0..40 {
            now += Duration::from_millis(16);
            let s = ui.poll(FrameEnv::default().with_frame_time(now));
            let y = state.offset().y;
            assert!(y >= prev_y, "expected monotonic scroll, {prev_y} -> {y}");
            prev_y = y;
            if s.next_poll == NextPoll::Wait {
                settled = true;
                break;
            }
        }
        assert!(settled, "smooth scroll should settle and return NextPoll::Wait");
        assert_eq!(state.offset(), ScrollOffset::new(0.0, 120.0));
        assert_eq!(
            observed.lock().expect("observed lock").last().copied(),
            Some(ScrollOffset::new(0.0, 120.0))
        );

        // Also confirm raw ScrollRaw::LineDelta smooths identically (40 px/line fallback).
        let raw_line = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw {
                delta: ScrollDelta::LineDelta(0.0, -2.0),
            }),
        });
        let eff_raw = ui.input(&raw_line, FrameEnv::default().with_frame_time(now));
        assert_eq!(eff_raw.propagation, Propagation::Stop);
        assert_eq!(state.offset().y, 120.0);
        let s_raw = ui.poll(FrameEnv::default().with_frame_time(now + Duration::from_millis(500)));
        assert_eq!(s_raw.next_poll, NextPoll::Wait);
        assert_eq!(state.offset().y, 200.0);
    }

    #[test]
    fn smooth_scroll_accumulates_notches_without_starving_dt() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let state = ScrollState::new();
        let view = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 1000.0)),
            data,
        })
        .state(state.clone());

        let t0 = Instant::now();
        let env0 = FrameEnv::default().with_frame_time(t0);
        let mut ui = StandaloneUi::new();
        ui.update(&view, env0);
        let _ = ui.poll(env0);
        ui.layout(Bounds::xy(100.0, 100.0), env0);

        // Three rapid notches without intervening polls (last_time must stay at t0).
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -1.0), env0);
        let env_10 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(10));
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -1.0), env_10);
        let env_20 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(20));
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -1.0), env_20);

        // First poll at t0 + 60ms uses full 60ms dt toward 120px target.
        let env_60 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60));
        let s = ui.poll(env_60);
        assert_eq!(s.next_poll, NextPoll::Poll);
        let expected_60 = 120.0 * (1.0 - (-1.0_f32).exp());
        assert!(
            (state.offset().y - expected_60).abs() < 0.5,
            "dt should not be starved: expected ~{expected_60}, got {}",
            state.offset().y
        );

        // Large jump settles directly at exact accumulated total 120px.
        let s_done = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_secs(2)));
        assert_eq!(s_done.next_poll, NextPoll::Wait);
        assert_eq!(state.offset().y, 120.0);
    }

    #[test]
    fn smooth_scroll_reverses_from_current_offset() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let state = ScrollState::new();
        let view = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 1000.0)),
            data,
        })
        .state(state.clone());

        let t0 = Instant::now();
        let env0 = FrameEnv::default().with_frame_time(t0);
        let mut ui = StandaloneUi::new();
        ui.update(&view, env0);
        let _ = ui.poll(env0);
        ui.layout(Bounds::xy(100.0, 100.0), env0);

        // Scroll down 5 notches (target = 200px) and advance partway.
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -5.0), env0);
        let env1 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60));
        let _ = ui.poll(env1);
        let mid_y = state.offset().y;
        assert!(mid_y > 100.0 && mid_y < 160.0);

        // Reverse by 1 notch (+40px): pivots from `mid_y` -> target = mid_y - 40, NOT 200 - 40.
        let eff = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, 1.0), env1);
        assert_eq!(eff.propagation, Propagation::Stop);
        let s_done = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_secs(2)));
        assert_eq!(s_done.next_poll, NextPoll::Wait);
        assert!(
            (state.offset().y - (mid_y - 40.0)).abs() < 0.01,
            "expected reversal target {}, got {}",
            mid_y - 40.0,
            state.offset().y
        );
    }

    #[test]
    fn pixel_delta_and_external_scroll_state_cancel_smooth_animation() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let state = ScrollState::new();
        let view = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 1000.0)),
            data,
        })
        .state(state.clone());

        let t0 = Instant::now();
        let env0 = FrameEnv::default().with_frame_time(t0);
        let mut ui = StandaloneUi::new();
        ui.update(&view, env0);
        let _ = ui.poll(env0);
        ui.layout(Bounds::xy(100.0, 100.0), env0);

        // Start smooth scroll toward 200px, then PixelDelta(-30) applies immediately and cancels it.
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -5.0), env0);
        let eff_px =
            dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::PixelDelta([0.0, -30.0]), env0);
        assert_eq!(eff_px.propagation, Propagation::Stop);
        assert_eq!(state.offset().y, 30.0);
        let s_after_px = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60)));
        assert_eq!(s_after_px.next_poll, NextPoll::Wait);
        assert_eq!(state.offset().y, 30.0);

        // Start another smooth scroll toward 230px, then external set_offset(500) cancels it.
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -5.0), env0);
        state.set_offset(ScrollOffset::new(0.0, 500.0));
        let s_ext = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60)));
        assert_eq!(s_ext.next_poll, NextPoll::Wait);
        assert!(s_ext.dirty.contains(Dirty::LAYOUT));
        assert_eq!(state.offset().y, 500.0);

        // External scroll_by also cancels an active smooth scroll.
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -5.0), env0);
        state.scroll_by(0.0, -100.0);
        let s_by = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_millis(120)));
        assert_eq!(s_by.next_poll, NextPoll::Wait);
        assert_eq!(state.offset().y, 400.0);
    }

    #[test]
    fn nested_smooth_scroll_propagates_once_target_reaches_edge() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let inner_state = ScrollState::new();
        let outer_state = ScrollState::new();

        let inner = FixedBox {
            size: Bounds::xy(100.0, 200.0),
            child: ScrollView::new(ProbeLeaf {
                reported: Measured::exact(Bounds::xy(100.0, 260.0)),
                data,
            })
            .state(inner_state.clone()),
        };
        let outer = ScrollView::new(inner).state(outer_state.clone());

        let t0 = Instant::now();
        let env0 = FrameEnv::default().with_frame_time(t0);
        let mut ui = StandaloneUi::new();
        ui.update(&outer, env0);
        let _ = ui.poll(env0);
        ui.layout(Bounds::xy(100.0, 100.0), env0);

        // Inner max_offset = 60px. Two notches (-80px) clamp inner target to 60px; outer untouched.
        let eff1 = dispatch_wheel(&mut ui, [20.0, 20.0], ScrollDelta::LineDelta(0.0, -2.0), env0);
        assert_eq!(eff1.propagation, Propagation::Stop);
        assert_eq!(outer_state.offset(), ScrollOffset::ZERO);

        // Third notch while inner is still animating toward 60px: inner target is already at max,
        // so wheel bubbles immediately to outer.
        let eff2 = dispatch_wheel(&mut ui, [20.0, 20.0], ScrollDelta::LineDelta(0.0, -1.0), env0);
        assert_eq!(eff2.propagation, Propagation::Stop);

        let s_done = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_secs(2)));
        assert_eq!(s_done.next_poll, NextPoll::Wait);
        assert_eq!(inner_state.offset().y, 60.0);
        assert_eq!(outer_state.offset().y, 40.0);
    }

    #[test]
    fn smooth_scroll_survives_rebuild_and_respects_disable_and_controlled_mode() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let state = ScrollState::new();
        let make_shared = |enabled: bool| {
            ScrollView::new(ProbeLeaf {
                reported: Measured::exact(Bounds::xy(100.0, 1000.0)),
                data: Arc::clone(&data),
            })
            .state(state.clone())
            .smooth_scroll(enabled)
        };

        let t0 = Instant::now();
        let env0 = FrameEnv::default().with_frame_time(t0);
        let mut ui = StandaloneUi::new();
        ui.update(&make_shared(true), env0);
        let _ = ui.poll(env0);
        ui.layout(Bounds::xy(100.0, 100.0), env0);

        // Rebuild with same ScrollState must NOT cancel active smooth animation.
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -3.0), env0);
        ui.update(&make_shared(true), env0);
        let s1 = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60)));
        assert_eq!(s1.next_poll, NextPoll::Poll);
        assert!(state.offset().y > 50.0 && state.offset().y < 100.0);

        // Disabling smooth_scroll cancels active animation and makes LineDelta immediate.
        ui.update(&make_shared(false), env0);
        let s_cancel = ui.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_millis(120)));
        assert_eq!(s_cancel.next_poll, NextPoll::Wait);
        let before = state.offset().y;
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -1.0), env0);
        assert!((state.offset().y - (before + 40.0)).abs() < 1e-3);

        // SmoothScroll with Duration::ZERO also disables smoothing.
        let zero_cfg = SmoothScroll {
            time_constant: Duration::ZERO,
            snap_epsilon: 0.5,
        };
        let view_zero = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 1000.0)),
            data: Arc::clone(&data),
        })
        .state(state.clone())
        .smooth_scroll_config(zero_cfg);
        ui.update(&view_zero, env0);
        let before2 = state.offset().y;
        let _ = dispatch_wheel(&mut ui, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -1.0), env0);
        assert!((state.offset().y - (before2 + 40.0)).abs() < 1e-3);

        // Uncontrolled rebuild with Init does not cancel smooth animation.
        let unctrl_events = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let unctrl_cb = Arc::clone(&unctrl_events);
        let make_unctrl = |cb: Arc<Mutex<Vec<ScrollOffset>>>| {
            ScrollView::new(ProbeLeaf {
                reported: Measured::exact(Bounds::xy(100.0, 1000.0)),
                data: Arc::clone(&data),
            })
            .initial_offset(ScrollOffset::ZERO)
            .on_scroll(move |m| cb.lock().expect("unctrl lock").push(m.offset))
        };
        let mut ui_u = StandaloneUi::new();
        ui_u.update(&make_unctrl(Arc::clone(&unctrl_cb)), env0);
        let _ = ui_u.poll(env0);
        ui_u.layout(Bounds::xy(100.0, 100.0), env0);
        let _ = dispatch_wheel(&mut ui_u, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -2.0), env0);
        ui_u.update(&make_unctrl(Arc::clone(&unctrl_cb)), env0);
        let su = ui_u.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_secs(2)));
        assert_eq!(su.next_poll, NextPoll::Wait);
        assert_eq!(
            unctrl_events.lock().expect("unctrl lock").last().copied(),
            Some(ScrollOffset::new(0.0, 80.0))
        );

        // Controlled mode emits immediate proposal without mutating local offset or polling.
        let proposed = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let proposed_cb = Arc::clone(&proposed);
        let controlled = ScrollView::new(ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 1000.0)),
            data,
        })
        .offset(ScrollOffset::new(0.0, 20.0))
        .on_scroll(move |m| proposed_cb.lock().expect("prop lock").push(m.offset));
        let mut ui_c = StandaloneUi::new();
        ui_c.update(&controlled, env0);
        let _ = ui_c.poll(env0);
        ui_c.layout(Bounds::xy(100.0, 100.0), env0);
        let eff_c =
            dispatch_wheel(&mut ui_c, [10.0, 10.0], ScrollDelta::LineDelta(0.0, -2.0), env0);
        assert_eq!(eff_c.propagation, Propagation::Stop);
        assert_eq!(eff_c.dirty, Dirty::empty());
        assert_eq!(
            *proposed.lock().expect("prop lock"),
            vec![ScrollOffset::new(0.0, 100.0)]
        );
        let sc = ui_c.poll(FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60)));
        assert_eq!(sc.next_poll, NextPoll::Wait);
    }
}
