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
//!   and layout metrics; `update` and `poll` check its revision counter in O(1) to trigger
//!   relayout when mutated externally.

use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, MutexGuard};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, Draw, HitPolicy, InputEffect, LayoutEffect, MeasureChildren,
    MouseRay, PointerCapture, PollEffect, PollInfo, Propagation, View, Widget,
};
use matcha_window::event::device_event::mouse_input::ScrollDelta;
use matcha_window::event::device_event::{DeviceEventData, MouseInput};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    AxisMeasured, sanitize_finite, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::{empty_clip_mask, has_positive_xy};
use crate::model::{ShapeStyle, Visual};

use super::SharedCallback;

const PIXELS_PER_LINE_FALLBACK: f32 = 40.0;
const SCROLL_EPSILON: f32 = 1e-4;

type ScrollCallback = SharedCallback<ScrollMetrics>;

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
/// bound [`ScrollView`] observes in O(1) during `update` and `poll`. External mutations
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
pub struct ScrollView<V: View> {
    child: V,
    axis: ScrollAxis,
    source: ScrollSource,
    wheel_swap_for_horizontal: bool,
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
            .field("has_on_scroll", &self.on_scroll.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl<V: View> ScrollView<V> {
    /// Creates an uncontrolled vertical `ScrollView` starting at [`ScrollOffset::ZERO`]
    /// with horizontal wheel-axis swapping enabled.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            child,
            axis: ScrollAxis::Vertical,
            source: ScrollSource::Init(ScrollOffset::ZERO),
            wheel_swap_for_horizontal: true,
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

    /// Registers a callback invoked whenever wheel input changes (or in controlled mode,
    /// proposes changing) the scroll offset.
    #[must_use]
    pub fn on_scroll(
        mut self,
        callback: impl Fn(ScrollMetrics) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_scroll = Some(Arc::new(callback));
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

impl<V: View> View for ScrollView<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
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
            on_scroll: self.on_scroll.clone(),
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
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

struct ScrollViewWidget<V: View> {
    axis: ScrollAxis,
    scroll: RetainedScroll,
    wheel_swap_for_horizontal: bool,
    on_scroll: Option<ScrollCallback>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> ScrollViewWidget<V> {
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

    fn sync_layout_metrics(&mut self, content_size: [f32; 2], viewport_size: [f32; 2]) -> ScrollOffset {
        match &mut self.scroll {
            RetainedScroll::Uncontrolled(metrics) => {
                metrics.content_size = content_size;
                metrics.viewport_size = viewport_size;
                let max = metrics.max_offset();
                metrics.offset = clamp_offset(metrics.offset, max, self.axis);
                metrics.offset
            }
            RetainedScroll::Controlled { requested, metrics } => {
                metrics.content_size = content_size;
                metrics.viewport_size = viewport_size;
                let max = metrics.max_offset();
                metrics.offset = clamp_offset(*requested, max, self.axis);
                metrics.offset
            }
            RetainedScroll::Shared {
                state,
                seen_revision,
            } => {
                let mut inner = state.lock_inner();
                inner.content_size = content_size;
                inner.viewport_size = viewport_size;
                let max = inner.metrics().max_offset();
                inner.offset = clamp_offset(inner.offset, max, self.axis);
                *seen_revision = inner.revision;
                inner.offset
            }
        }
    }
}

impl<V: View> Widget for ScrollViewWidget<V> {
    type V = ScrollView<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.on_scroll = view.on_scroll.clone();
        self.wheel_swap_for_horizontal = view.wheel_swap_for_horizontal;

        let mut dirty = Dirty::empty();
        if self.axis != view.axis {
            self.axis = view.axis;
            dirty |= Dirty::LAYOUT;
        }

        match (&mut self.scroll, &view.source) {
            (RetainedScroll::Uncontrolled(_), ScrollSource::Init(_)) => {}
            (
                RetainedScroll::Controlled { requested, .. },
                ScrollSource::Always(new_offset),
            ) => {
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
                        dirty |= Dirty::LAYOUT;
                    }
                } else {
                    *seen_revision = new_state.revision();
                    *state = new_state.clone();
                    dirty |= Dirty::LAYOUT;
                }
            }
            (current, next_source) => {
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

    fn poll(&mut self, info: PollInfo, _ctx: &mut Context<'_>) -> PollEffect {
        let state_changed = self.check_shared_revision();
        match info.phase.default_effect() {
            PollEffect::Keep { dirty, next_poll } => PollEffect::Keep {
                dirty: if state_changed {
                    dirty | Dirty::LAYOUT
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::Enter { dirty, next_poll } => PollEffect::Enter {
                dirty: if state_changed {
                    dirty | Dirty::LAYOUT
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::FinishExit => PollEffect::FinishExit,
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::CLIP_OPAQUE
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
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        let Some(raw_delta) = extract_scroll_delta(event) else {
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
        let outcome = match &mut self.scroll {
            RetainedScroll::Uncontrolled(metrics) => {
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
                // Keep lock scope minimal and release before invoking `on_scroll`.
                let updated = {
                    let mut inner = state.lock_inner();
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
            InputEffect {
                dirty,
                propagation: Propagation::Stop,
                capture: PointerCapture::None,
            }
        } else {
            InputEffect::default()
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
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

        let mut active_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if active_m.is_none() {
                active_m = Some(m);
            }
        });

        let Some(child_m) = active_m else {
            return Measured::default();
        };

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
        let mut first_seen = false;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if !first_seen {
                first_seen = true;
                content_size = self.resolve_child_xy(m, viewport_size);
            }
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

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        Draw {
            color: Default::default(),
            mask: Some(
                ShapeStyle::rect()
                    .clip_mask(bounds, ctx)
                    .unwrap_or_else(empty_clip_mask),
            ),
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
fn offset_moved(a: ScrollOffset, b: ScrollOffset) -> bool {
    (b.x - a.x).abs() > SCROLL_EPSILON || (b.y - a.y).abs() > SCROLL_EPSILON
}

fn extract_scroll_delta(event: &DeviceEvent) -> Option<[f32; 2]> {
    match event.event() {
        DeviceEventData::MouseInput {
            event: Some(MouseInput::Scroll { delta }),
            ..
        } => Some(*delta),
        DeviceEventData::MouseInput {
            event: Some(MouseInput::ScrollRaw { delta }),
            ..
        } => Some(match *delta {
            ScrollDelta::PixelDelta(d) => d,
            ScrollDelta::LineDelta(lx, ly) => [
                lx * PIXELS_PER_LINE_FALLBACK,
                ly * PIXELS_PER_LINE_FALLBACK,
            ],
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::DeviceEventState;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct ProbeData {
        measured_constraints: Vec<Constraints>,
        layout_bounds: Vec<Bounds>,
        parent_measured: Vec<Measured>,
        last_pointer: Option<[f32; 2]>,
    }

    #[derive(Clone)]
    struct ProbeLeaf {
        reported: Measured,
        data: Arc<Mutex<ProbeData>>,
    }

    impl View for ProbeLeaf {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.clone()
        }
    }

    impl Widget for ProbeLeaf {
        type V = Self;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            let changed = self.reported != view.reported;
            self.reported = view.reported;
            self.data = Arc::clone(&view.data);
            if changed {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            }
        }

        fn hit_policy(&self) -> HitPolicy {
            HitPolicy::OPAQUE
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

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    struct MeasureDriver<V: View> {
        constraints: Constraints,
        data: Arc<Mutex<ProbeData>>,
        child: V,
    }

    impl<V: View> View for MeasureDriver<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureDriverWidget::<V> {
                constraints: self.constraints,
                data: Arc::clone(&self.data),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureDriverWidget<V: View> {
        constraints: Constraints,
        data: Arc<Mutex<ProbeData>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureDriverWidget<V> {
        type V = MeasureDriver<V>;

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
                self.data.lock().expect("probe lock").parent_measured.push(m);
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

    struct FixedBox<V: View> {
        size: Bounds,
        child: V,
    }

    impl<V: View> View for FixedBox<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            FixedBoxWidget::<V> {
                size: self.size,
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct FixedBoxWidget<V: View> {
        size: Bounds,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for FixedBoxWidget<V> {
        type V = FixedBox<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            if self.size != view.size {
                self.size = view.size;
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            }
        }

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

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    fn dispatch_wheel(
        tree: &mut Tree,
        position: [f32; 2],
        delta: ScrollDelta,
        env: FrameEnv,
        services: &mut Services,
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
        let _ = input::input(tree, &moved, env, services);

        let scrolled = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ScrollRaw { delta }),
            }))
            .expect("scroll event");
        input::input(tree, &scrolled, env, services)
    }

    fn dispatch_move(
        tree: &mut Tree,
        position: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let mut device = DeviceEventState::default();
        let moved = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position }),
            }))
            .expect("move event");
        let _ = input::input(tree, &moved, env, services);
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
        let driver = MeasureDriver {
            constraints: incoming,
            data: Arc::clone(&data),
            child: view,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(100.0, 150.0, 4.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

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
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&make_view(Arc::clone(&events_cb)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        // Initial offset 50 translates child by -50, so pointer at y=20 hits child at y=70.
        dispatch_move(&mut tree, [10.0, 20.0], env, &mut services);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 70.0]));

        // Wheel down (negative dy = -120) increases offset from 50 -> 170.
        let eff = dispatch_wheel(
            &mut tree,
            [10.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -120.0]),
            env,
            &mut services,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        assert!(eff.dirty.contains(Dirty::LAYOUT));

        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        dispatch_move(&mut tree, [10.0, 20.0], env, &mut services);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 190.0]));

        // Re-updating with Init(50) and a new callback must NOT reset retained offset 170
        // and must return Dirty::empty() (no redundant relayout).
        let layouts_before = data.lock().expect("probe lock").layout_bounds.len();
        tree.update(&make_view(Arc::clone(&events_cb)), env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        assert_eq!(
            data.lock().expect("probe lock").layout_bounds.len(),
            layouts_before
        );
        dispatch_move(&mut tree, [10.0, 20.0], env, &mut services);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 190.0]));

        // Wheel way past bottom clamps to max_offset = 400 - 100 = 300.
        let eff = dispatch_wheel(
            &mut tree,
            [10.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -500.0]),
            env,
            &mut services,
        );
        assert_eq!(eff.propagation, Propagation::Stop);

        // Already at bottom edge -> returns Continue and emits no callback.
        let eff_edge = dispatch_wheel(
            &mut tree,
            [10.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -40.0]),
            env,
            &mut services,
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
        .on_scroll(move |m| events_cb.lock().expect("events lock").push(m));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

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
        let eff = input::input(&mut tree, &raw_event, env, &mut services);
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
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&outer, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        // First scroll down by 50 reaches inner's max_offset (250 - 200 = 50); outer untouched.
        let eff1 = dispatch_wheel(
            &mut tree,
            [20.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -50.0]),
            env,
            &mut services,
        );
        assert_eq!(eff1.propagation, Propagation::Stop);
        assert_eq!(
            *inner_events.lock().expect("inner lock"),
            vec![ScrollOffset::new(0.0, 50.0)]
        );
        assert!(outer_events.lock().expect("outer lock").is_empty());

        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        // Second scroll down: inner is at bottom edge -> Continue -> outer scrolls by 30!
        let eff2 = dispatch_wheel(
            &mut tree,
            [20.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -30.0]),
            env,
            &mut services,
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
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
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
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        dispatch_move(&mut tree, [10.0, 10.0], env, &mut services);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 160.0]));

        // Subsequent poll without mutation causes no redundant relayout.
        let layout_count_before = data.lock().expect("probe lock").layout_bounds.len();
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        assert_eq!(
            data.lock().expect("probe lock").layout_bounds.len(),
            layout_count_before
        );

        // Wheel updates `ScrollState` directly and fires `on_scroll` safely.
        let eff = dispatch_wheel(
            &mut tree,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -50.0]),
            env,
            &mut services,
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
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(
            &make_view(ScrollOffset::new(0.0, 20.0), Arc::clone(&proposed_cb)),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        // Wheel proposes 20 + 60 = 80, returns Stop + Dirty::empty(), does NOT move child.
        let eff = dispatch_wheel(
            &mut tree,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -60.0]),
            env,
            &mut services,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(eff.dirty, Dirty::empty());
        assert_eq!(proposed.lock().expect("proposed lock").len(), 1);
        assert_eq!(
            proposed.lock().expect("proposed lock")[0].offset,
            ScrollOffset::new(0.0, 80.0)
        );

        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        dispatch_move(&mut tree, [10.0, 10.0], env, &mut services);
        assert_eq!(
            data.lock().expect("probe lock").last_pointer,
            Some([10.0, 30.0]),
            "controlled mode must keep offset=20 until parent updates view"
        );

        // Parent applies the proposed offset -> child moves to 80.
        tree.update(
            &make_view(ScrollOffset::new(0.0, 80.0), Arc::clone(&proposed_cb)),
            env,
            &mut services,
        );
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        dispatch_move(&mut tree, [10.0, 10.0], env, &mut services);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 90.0]));

        // Wheel at top edge (offset=0, dy > 0) returns Continue.
        tree.update(
            &make_view(ScrollOffset::ZERO, Arc::clone(&proposed_cb)),
            env,
            &mut services,
        );
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        let eff_edge = dispatch_wheel(
            &mut tree,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, 40.0]),
            env,
            &mut services,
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
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view_swapped, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        // Default wheel_swap_for_horizontal(true) maps dy=-45 to dx=-45 -> offset.x = 45.
        let eff = dispatch_wheel(
            &mut tree,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -45.0]),
            env,
            &mut services,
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
        tree.update(&view_no_swap, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        let eff_ignored = dispatch_wheel(
            &mut tree,
            [10.0, 10.0],
            ScrollDelta::PixelDelta([0.0, -45.0]),
            env,
            &mut services,
        );
        assert_eq!(eff_ignored.propagation, Propagation::Continue);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn measure_clamps_preferred_to_finite_constraints_and_leaves_unbounded_unclamped() {
        let data = Arc::new(Mutex::new(ProbeData::default()));
        let child_m = Measured::exact(Bounds::xy(80.0, 500.0));
        let make_driver = |constraints: Constraints, axis: ScrollAxis| MeasureDriver {
            constraints,
            data: Arc::clone(&data),
            child: ScrollView::new(ProbeLeaf {
                reported: child_m,
                data: Arc::clone(&data),
            })
            .axis(axis),
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        // Finite Y constraint [0, 100]: 80x500 child reports preferred.y == 100.0.
        tree.update(
            &make_driver(
                Constraints::new([0.0, 200.0], [0.0, 100.0], [0.0, 0.0]),
                ScrollAxis::Vertical,
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        assert_eq!(
            data.lock().expect("probe lock").parent_measured.last().copied(),
            Some(Measured::new(
                Bounds::xy(80.0, 0.0),
                Bounds::xy(80.0, 100.0),
                Bounds::xy(80.0, Constraints::UNBOUNDED),
            ))
        );

        // Unbounded Y constraint [0, UNBOUNDED]: preferred.y stays unclamped at 500.0.
        tree.update(
            &make_driver(
                Constraints::new([0.0, 200.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
                ScrollAxis::Vertical,
            ),
            env,
            &mut services,
        );
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        assert_eq!(
            data.lock().expect("probe lock").parent_measured.last().copied(),
            Some(Measured::new(
                Bounds::xy(80.0, 0.0),
                Bounds::xy(80.0, 500.0),
                Bounds::xy(80.0, Constraints::UNBOUNDED),
            ))
        );

        // Both-axis scrolling with finite X=[0, 50], Y=[0, 100] clamps both preferred axes.
        tree.update(
            &make_driver(
                Constraints::new([0.0, 50.0], [0.0, 100.0], [0.0, 0.0]),
                ScrollAxis::Both,
            ),
            env,
            &mut services,
        );
        layout::layout(&mut tree, Bounds::xy(50.0, 100.0), env, &mut services);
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
        let mut services = Services::new();
        let mut tree = Tree::new();

        // 1. Always(120) -> Init(5): applied offset 120 must be preserved (not reset to 5).
        let controlled = ScrollView::new(make_leaf()).offset(ScrollOffset::new(0.0, 120.0));
        tree.update(&controlled, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        let uncontrolled = ScrollView::new(make_leaf()).initial_offset(ScrollOffset::new(0.0, 5.0));
        tree.update(&uncontrolled, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        dispatch_move(&mut tree, [10.0, 20.0], env, &mut services);
        assert_eq!(data.lock().expect("probe lock").last_pointer, Some([10.0, 140.0]));

        // 2. Shared(150) -> Init(10): applied offset 150 must be preserved (not reset to 10).
        let state = ScrollState::with_offset(ScrollOffset::new(0.0, 150.0));
        let shared = ScrollView::new(make_leaf()).state(state);
        tree.update(&shared, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        let uncontrolled2 =
            ScrollView::new(make_leaf()).initial_offset(ScrollOffset::new(0.0, 10.0));
        tree.update(&uncontrolled2, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        dispatch_move(&mut tree, [10.0, 20.0], env, &mut services);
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
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&outer, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        let eff = dispatch_wheel(
            &mut tree,
            [20.0, 20.0],
            ScrollDelta::PixelDelta([0.0, -35.0]),
            env,
            &mut services,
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
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);

        // Zero-width viewport with negative Z: child receives sanitized z=0.0, and edge hit [0, 50] is rejected.
        layout::layout(&mut tree, Bounds::new(0.0, 100.0, -5.0), env, &mut services);
        assert_eq!(
            data.lock().expect("probe lock").layout_bounds.last().copied(),
            Some(Bounds::new(0.0, 400.0, 0.0))
        );

        let eff = dispatch_wheel(
            &mut tree,
            [0.0, 50.0],
            ScrollDelta::PixelDelta([0.0, -40.0]),
            env,
            &mut services,
        );
        assert_eq!(eff.propagation, Propagation::Continue);
        assert_eq!(*scrolls.lock().expect("scrolls"), 0);
        assert_eq!(data.lock().expect("probe lock").last_pointer, None);
    }
}
