//! Interactive scrollbar leaf control ([`Scrollbar`], [`ScrollbarStyle`]) and
//! composite scrollable area ([`ScrollArea`]).
//!
//! [`Scrollbar`] binds directly to an existing [`ScrollState`] single source of truth
//! (owned externally and shared with a [`ScrollView`]) with zero idle polling: external
//! scroll or layout metric updates are observed in `update`, `poll` (returning
//! `NextPoll::Wait`), and `layout` (returning [`LayoutEffect::RenderChanged`] so sibling
//! scrollbars stay in sync on the very same frame as [`ScrollView`]).
//!
//! [`ScrollArea`] composes a [`ScrollView`] with right/bottom gutter [`Scrollbar`]s bound
//! to a caller-supplied [`ScrollState`] so scroll position survives declarative `View`
//! rebuilds without hidden state resets.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, HitPolicy, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, PointerCapture, PollEffect, PollInfo, Propagation,
    View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, MouseInput, MouseLogicalButton,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::{ScrollAxis, ScrollMetrics, ScrollOffset, ScrollState, ScrollView, SharedCallback};
use crate::metrics::{
    Axis, sanitize_finite, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::{Color, ShapeStyle};

use super::style::{ControlPalette, paint_visual_at};

const SCROLL_VIEW_SLOT_KEY: u64 = 0;
const VERTICAL_BAR_SLOT_KEY: u64 = 1;
const HORIZONTAL_BAR_SLOT_KEY: u64 = 2;

/// Visual and dimensional styling descriptor for [`Scrollbar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScrollbarStyle {
    /// Cross-axis gutter thickness in logical pixels.
    pub thickness: f32,
    /// Inset between the scrollbar bounds and the thumb/track ends in logical pixels.
    pub padding: f32,
    /// Minimum thumb length along the scroll axis in logical pixels.
    pub min_thumb_length: f32,
    /// Corner radius applied to the thumb pill in logical pixels.
    pub radius: f32,
    /// Background color of the scrollbar track trough.
    pub track_color: Color,
    /// Fill color of the thumb at rest.
    pub thumb_color: Color,
    /// Fill color of the thumb when hovered.
    pub thumb_hover_color: Color,
    /// Fill color of the thumb while actively dragged.
    pub thumb_dragging_color: Color,
}

impl ScrollbarStyle {
    /// Constructs a [`ScrollbarStyle`] derived from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            thickness: 10.0,
            padding: 2.0,
            min_thumb_length: 28.0,
            radius: 4.0,
            track_color: palette.well,
            thumb_color: palette.border_strong,
            thumb_hover_color: palette.text_muted,
            thumb_dragging_color: palette.accent,
        }
    }
}

impl Default for ScrollbarStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

/// Interactive scrollbar leaf [`View`] bound to a shared [`ScrollState`].
#[derive(Clone)]
pub struct Scrollbar {
    axis: Axis,
    state: ScrollState,
    style: Option<ScrollbarStyle>,
    auto_hide: bool,
    on_scroll: Option<SharedCallback<ScrollOffset>>,
    key: Option<u64>,
    label: Option<String>,
}

impl fmt::Debug for Scrollbar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scrollbar")
            .field("axis", &self.axis)
            .field("state", &self.state)
            .field("style", &self.style)
            .field("auto_hide", &self.auto_hide)
            .field("has_on_scroll", &self.on_scroll.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl Scrollbar {
    /// Creates a `Scrollbar` along `axis` bound to `state`.
    ///
    /// Defaults to `auto_hide = true` and [`ScrollbarStyle::default`].
    #[must_use]
    pub fn new(axis: Axis, state: ScrollState) -> Self {
        Self {
            axis,
            state,
            style: None,
            auto_hide: true,
            on_scroll: None,
            key: None,
            label: None,
        }
    }

    /// Creates a vertical `Scrollbar` (`Axis::Vertical`) bound to `state`.
    #[must_use]
    pub fn vertical(state: ScrollState) -> Self {
        Self::new(Axis::Vertical, state)
    }

    /// Creates a horizontal `Scrollbar` (`Axis::Horizontal`) bound to `state`.
    #[must_use]
    pub fn horizontal(state: ScrollState) -> Self {
        Self::new(Axis::Horizontal, state)
    }

    /// Replaces the [`ScrollbarStyle`].
    #[must_use]
    pub fn style(mut self, style: ScrollbarStyle) -> Self {
        self.style = Some(style);
        self
    }

    /// Derives the [`ScrollbarStyle`] from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(ScrollbarStyle::from_palette(palette))
    }

    /// Controls whether the scrollbar hides when content fits within the viewport
    /// (`max_offset <= 0.0`). Defaults to `true`.
    #[must_use]
    pub fn auto_hide(mut self, auto_hide: bool) -> Self {
        self.auto_hide = auto_hide;
        self
    }

    /// Registers an optional callback invoked after pointer interaction updates [`ScrollState`].
    #[must_use]
    pub fn on_scroll(
        mut self,
        callback: impl Fn(ScrollOffset) + utils::MaybeSendSync + 'static,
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

impl View for Scrollbar {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let last_metrics = self.state.metrics();
        ScrollbarWidget {
            axis: self.axis,
            state: self.state.clone(),
            style: self.style,
            auto_hide: self.auto_hide,
            on_scroll: self.on_scroll.clone(),
            last_metrics,
            hovered: false,
            drag: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ThumbDrag {
    grab_offset: f32,
}

#[derive(Debug, Clone, Copy)]
struct ThumbGeometry {
    track_start: f32,
    track_length: f32,
    thumb_start: f32,
    thumb_length: f32,
    max_offset: f32,
}

impl ThumbGeometry {
    #[must_use]
    fn compute(
        axis: Axis,
        bounds: Bounds,
        style: &ScrollbarStyle,
        metrics: ScrollMetrics,
    ) -> Option<Self> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let main_extent = sanitize_non_negative(axis.main_of(bounds));
        let cross_extent = sanitize_non_negative(axis.cross_of(bounds));
        if main_extent <= 0.0 || cross_extent <= 0.0 {
            return None;
        }

        let pad = sanitize_non_negative(style.padding).min(main_extent * 0.5);
        let track_start = pad;
        let track_length = (main_extent - 2.0 * pad).max(0.0);
        if track_length <= 0.0 {
            return None;
        }

        let max_off = metrics.max_offset();
        let (viewport, content, offset, max_offset) = match axis {
            Axis::Vertical => (
                sanitize_non_negative(metrics.viewport_size[1]),
                sanitize_non_negative(metrics.content_size[1]),
                sanitize_non_negative(metrics.offset.y),
                max_off.y,
            ),
            Axis::Horizontal => (
                sanitize_non_negative(metrics.viewport_size[0]),
                sanitize_non_negative(metrics.content_size[0]),
                sanitize_non_negative(metrics.offset.x),
                max_off.x,
            ),
        };

        if max_offset <= 0.0 {
            return Some(Self {
                track_start,
                track_length,
                thumb_start: track_start,
                thumb_length: track_length,
                max_offset: 0.0,
            });
        }

        let ratio = if content > 0.0 {
            (viewport / content).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let min_len = sanitize_non_negative(style.min_thumb_length).min(track_length);
        let thumb_length = (track_length * ratio).clamp(min_len, track_length);
        let travel = (track_length - thumb_length).max(0.0);
        let fraction = (offset / max_offset).clamp(0.0, 1.0);
        let thumb_start = track_start + fraction * travel;

        Some(Self {
            track_start,
            track_length,
            thumb_start,
            thumb_length,
            max_offset,
        })
    }

    #[must_use]
    fn travel(self) -> f32 {
        (self.track_length - self.thumb_length).max(0.0)
    }

    #[must_use]
    fn offset_for_thumb_start(self, thumb_start: f32) -> f32 {
        let travel = self.travel();
        if travel <= 0.0 || self.max_offset <= 0.0 {
            return 0.0;
        }
        let clamped = thumb_start.clamp(self.track_start, self.track_start + travel);
        let fraction = ((clamped - self.track_start) / travel).clamp(0.0, 1.0);
        sanitize_non_negative(fraction * self.max_offset).min(self.max_offset)
    }
}

struct ScrollbarWidget {
    axis: Axis,
    state: ScrollState,
    style: Option<ScrollbarStyle>,
    auto_hide: bool,
    on_scroll: Option<SharedCallback<ScrollOffset>>,
    last_metrics: ScrollMetrics,
    hovered: bool,
    drag: Option<ThumbDrag>,
}

impl ScrollbarWidget {
    #[inline]
    #[must_use]
    fn layout_style(&self) -> ScrollbarStyle {
        self.style.unwrap_or_default()
    }

    #[must_use]
    fn resolve_render_style(&self, ctx: &mut Context<'_>) -> ScrollbarStyle {
        match self.style {
            Some(style) => style,
            None => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                ScrollbarStyle::from_palette(&palette)
            }
        }
    }
    #[must_use]
    fn axis_coord(&self, pos: [f32; 2]) -> f32 {
        match self.axis {
            Axis::Horizontal => sanitize_finite(pos[0], 0.0),
            Axis::Vertical => sanitize_finite(pos[1], 0.0),
        }
    }

    #[must_use]
    fn axis_max_offset(&self, metrics: ScrollMetrics) -> f32 {
        let max = metrics.max_offset();
        match self.axis {
            Axis::Vertical => max.y,
            Axis::Horizontal => max.x,
        }
    }

    fn apply_axis_offset(&mut self, next_axis_val: f32) -> bool {
        let current = self.state.offset();
        let next = match self.axis {
            Axis::Vertical => ScrollOffset::new(current.x, next_axis_val),
            Axis::Horizontal => ScrollOffset::new(next_axis_val, current.y),
        };
        if next != current {
            self.state.set_offset(next);
            self.last_metrics = self.state.metrics();
            if let Some(cb) = &self.on_scroll {
                cb(next);
            }
            true
        } else {
            false
        }
    }

    fn handle_press(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        if !event
            .mouse_ray()
            .is_some_and(|ray| self.hit_test(bounds, ray, ctx))
        {
            return InputEffect::default();
        }
        let Some(pos) = event.mouse_position() else {
            return InputEffect::default();
        };

        let metrics = self.state.metrics();
        let style = self.layout_style();
        let Some(geom) = ThumbGeometry::compute(self.axis, bounds, &style, metrics) else {
            return InputEffect::default();
        };
        if geom.max_offset <= 0.0 {
            return InputEffect::default();
        }

        let main_pos = self.axis_coord(pos);
        let thumb_end = geom.thumb_start + geom.thumb_length;

        let grab_offset = if (geom.thumb_start..=thumb_end).contains(&main_pos) {
            main_pos - geom.thumb_start
        } else {
            let half = geom.thumb_length * 0.5;
            let next_offset = geom.offset_for_thumb_start(main_pos - half);
            self.apply_axis_offset(next_offset);
            half
        };

        self.drag = Some(ThumbDrag { grab_offset });
        InputEffect {
            dirty: Dirty::RENDER,
            propagation: Propagation::Stop,
            capture: PointerCapture::Exclusive,
        }
    }

    fn handle_move(&mut self, bounds: Bounds, event: &DeviceEvent) -> InputEffect {
        let Some(drag) = self.drag else {
            return InputEffect::default();
        };
        let mut dirty = Dirty::empty();
        if let Some(pos) = event.mouse_position() {
            let metrics = self.state.metrics();
            let style = self.layout_style();
            if let Some(geom) = ThumbGeometry::compute(self.axis, bounds, &style, metrics)
                && geom.max_offset > 0.0
            {
                let main_pos = self.axis_coord(pos);
                let next_offset = geom.offset_for_thumb_start(main_pos - drag.grab_offset);
                if self.apply_axis_offset(next_offset) {
                    dirty |= Dirty::RENDER;
                }
            }
        }
        InputEffect {
            dirty,
            propagation: Propagation::Stop,
            capture: PointerCapture::Exclusive,
        }
    }

    fn handle_release(&mut self) -> InputEffect {
        if self.drag.take().is_some() {
            InputEffect {
                dirty: Dirty::RENDER,
                propagation: Propagation::Stop,
                capture: PointerCapture::None,
            }
        } else {
            InputEffect::default()
        }
    }
}

impl Widget for ScrollbarWidget {
    type V = Scrollbar;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.on_scroll = view.on_scroll.clone();
        self.state = view.state.clone();

        let prev_thickness = self.layout_style().thickness;
        let next_thickness = view.style.unwrap_or_default().thickness;
        let layout_changed = self.axis != view.axis || prev_thickness != next_thickness;
        let style_or_hide_changed = self.style != view.style || self.auto_hide != view.auto_hide;

        if self.axis != view.axis {
            self.drag = None;
        }

        self.axis = view.axis;
        self.style = view.style;
        self.auto_hide = view.auto_hide;

        let metrics = self.state.metrics();
        let metrics_changed = metrics != self.last_metrics;
        if metrics_changed {
            self.last_metrics = metrics;
        }

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        } else if style_or_hide_changed || metrics_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn poll(&mut self, info: PollInfo, _ctx: &mut Context<'_>) -> PollEffect {
        let metrics = self.state.metrics();
        let changed = metrics != self.last_metrics;
        if changed {
            self.last_metrics = metrics;
        }
        match info.phase.default_effect() {
            PollEffect::Keep { dirty, next_poll } => PollEffect::Keep {
                dirty: if changed {
                    dirty | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::Enter { dirty, next_poll } => PollEffect::Enter {
                dirty: if changed {
                    dirty | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::FinishExit => PollEffect::FinishExit,
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::None
    }

    fn cursor(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.drag.is_some() {
            Some(CursorIcon::Grabbing)
        } else if self.axis_max_offset(self.state.metrics()) > 0.0 {
            Some(CursorIcon::Pointer)
        } else {
            None
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        if self.auto_hide && self.axis_max_offset(self.state.metrics()) <= 0.0 {
            return false;
        }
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
        let DeviceEventData::MouseInput {
            event: mouse_event, ..
        } = event.event()
        else {
            return InputEffect::default();
        };

        if matches!(
            mouse_event,
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
        ) {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: if self.drag.is_some() {
                    PointerCapture::Exclusive
                } else {
                    PointerCapture::None
                },
            };
        }

        match *mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => self.handle_press(bounds, event, ctx),
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => self.handle_release(),
            None | Some(MouseInput::Moved { .. }) => self.handle_move(bounds, event),
            _ if self.drag.is_some() => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::Exclusive,
            },
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                let hovered = presence.is_within();
                if self.hovered != hovered {
                    self.hovered = hovered;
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
            WidgetEvent::ActiveChanged(_) | WidgetEvent::FocusChanged { .. } => Dirty::empty(),
        }
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let thickness = sanitize_non_negative(self.layout_style().thickness);
        match self.axis {
            Axis::Vertical => sanitize_measured(
                Bounds::xy(thickness, 0.0),
                Bounds::xy(thickness, 0.0),
                Bounds::xy(thickness, Constraints::UNBOUNDED),
            ),
            Axis::Horizontal => sanitize_measured(
                Bounds::xy(0.0, thickness),
                Bounds::xy(0.0, thickness),
                Bounds::xy(Constraints::UNBOUNDED, thickness),
            ),
        }
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let metrics = self.state.metrics();
        if metrics != self.last_metrics {
            self.last_metrics = metrics;
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let metrics = self.state.metrics();
        let style = self.resolve_render_style(ctx);
        let Some(geom) = ThumbGeometry::compute(self.axis, bounds, &style, metrics) else {
            return Draw::default();
        };

        if self.auto_hide && geom.max_offset <= 0.0 {
            return Draw::default();
        }

        let mut draw = Draw::default();

        // 1. Track background.
        let track_shape = ShapeStyle::rect().fill(style.track_color);
        paint_visual_at(&track_shape, bounds, [0.0, 0.0], ctx, &mut draw);

        // 2. Thumb pill inset by `style.padding` on the cross axis.
        let cross_extent = sanitize_non_negative(self.axis.cross_of(bounds));
        let cross_pad = sanitize_non_negative(style.padding).min(cross_extent * 0.5);
        let thumb_cross = (cross_extent - 2.0 * cross_pad).max(0.0);

        let thumb_color = if self.drag.is_some() {
            style.thumb_dragging_color
        } else if self.hovered {
            style.thumb_hover_color
        } else {
            style.thumb_color
        };

        let thumb_shape = ShapeStyle::rounded(style.radius).fill(thumb_color);
        let (x, y, w, h) = match self.axis {
            Axis::Vertical => (cross_pad, geom.thumb_start, thumb_cross, geom.thumb_length),
            Axis::Horizontal => (geom.thumb_start, cross_pad, geom.thumb_length, thumb_cross),
        };
        paint_visual_at(&thumb_shape, Bounds::xy(w, h), [x, y], ctx, &mut draw);

        draw
    }
}

/// Composite scrollable viewport pairing a [`ScrollView`] with non-overlapping gutter
/// [`Scrollbar`]s bound to a shared [`ScrollState`].
///
/// # Why `ScrollState` is passed explicitly
///
/// Declarative `View` trees are recreated on every `Component::view()` pass, whereas
/// [`ScrollState`] is a retained handle owned by the component. Taking `ScrollState`
/// explicitly guarantees a single source of truth shared between the viewport, its
/// scrollbar(s), and any external programmatic scrolling, without resetting scroll position
/// across view rebuilds.
pub struct ScrollArea<V: View> {
    scroll_view: ScrollView<V>,
    v_bar: Scrollbar,
    h_bar: Scrollbar,
    axis: ScrollAxis,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View + fmt::Debug> fmt::Debug for ScrollArea<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScrollArea")
            .field("scroll_view", &self.scroll_view)
            .field("v_bar", &self.v_bar)
            .field("h_bar", &self.h_bar)
            .field("axis", &self.axis)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl<V: View> ScrollArea<V> {
    /// Creates a vertically scrollable `ScrollArea` bound to `state`.
    #[must_use]
    pub fn new(state: ScrollState, child: V) -> Self {
        Self::with_axis(ScrollAxis::Vertical, state, child)
    }

    /// Creates a vertically scrollable `ScrollArea` with a right-edge scrollbar gutter.
    #[must_use]
    pub fn vertical(state: ScrollState, child: V) -> Self {
        Self::with_axis(ScrollAxis::Vertical, state, child)
    }

    /// Creates a horizontally scrollable `ScrollArea` with a bottom-edge scrollbar gutter.
    #[must_use]
    pub fn horizontal(state: ScrollState, child: V) -> Self {
        Self::with_axis(ScrollAxis::Horizontal, state, child)
    }

    /// Creates a two-axis `ScrollArea` with both right and bottom scrollbar gutters.
    #[must_use]
    pub fn both(state: ScrollState, child: V) -> Self {
        Self::with_axis(ScrollAxis::Both, state, child)
    }

    #[must_use]
    fn with_axis(axis: ScrollAxis, state: ScrollState, child: V) -> Self {
        let scroll_view = ScrollView::new(child)
            .axis(axis)
            .state(state.clone())
            .key(SCROLL_VIEW_SLOT_KEY);
        let v_bar = Scrollbar::vertical(state.clone()).key(VERTICAL_BAR_SLOT_KEY);
        let h_bar = Scrollbar::horizontal(state).key(HORIZONTAL_BAR_SLOT_KEY);
        Self {
            scroll_view,
            v_bar,
            h_bar,
            axis,
            key: None,
            label: None,
        }
    }

    /// Selects which axes can scroll and which scrollbar gutters are shown.
    #[must_use]
    pub fn axis(mut self, axis: ScrollAxis) -> Self {
        self.axis = axis;
        self.scroll_view = self.scroll_view.axis(axis);
        self
    }

    /// Replaces the [`ScrollbarStyle`] applied to the scrollbar gutter(s).
    #[must_use]
    pub fn scrollbar_style(mut self, style: ScrollbarStyle) -> Self {
        self.v_bar = self.v_bar.style(style);
        self.h_bar = self.h_bar.style(style);
        self
    }

    /// Derives the [`ScrollbarStyle`] applied to the scrollbar gutter(s) from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.scrollbar_style(ScrollbarStyle::from_palette(palette))
    }

    /// Controls whether scrollbars hide when content fits within the viewport.
    #[must_use]
    pub fn auto_hide(mut self, auto_hide: bool) -> Self {
        self.v_bar = self.v_bar.auto_hide(auto_hide);
        self.h_bar = self.h_bar.auto_hide(auto_hide);
        self
    }

    /// Controls whether vertical-only wheel deltas map to horizontal scrolling when
    /// `axis == ScrollAxis::Horizontal`. Defaults to `true`.
    #[must_use]
    pub fn wheel_swap_for_horizontal(mut self, swap: bool) -> Self {
        self.scroll_view = self.scroll_view.wheel_swap_for_horizontal(swap);
        self
    }

    /// Registers a callback invoked with updated [`ScrollMetrics`] when either wheel input
    /// or scrollbar interaction changes the scroll offset.
    #[must_use]
    pub fn on_scroll(
        mut self,
        callback: impl Fn(ScrollMetrics) + utils::MaybeSendSync + 'static,
    ) -> Self {
        let shared: SharedCallback<ScrollMetrics> = Arc::new(callback);
        let cb_view = Arc::clone(&shared);
        self.scroll_view = self.scroll_view.on_scroll(move |metrics| cb_view(metrics));

        let v_state = self.v_bar.state.clone();
        let cb_v = Arc::clone(&shared);
        self.v_bar = self.v_bar.on_scroll(move |_| cb_v(v_state.metrics()));

        let h_state = self.h_bar.state.clone();
        self.h_bar = self.h_bar.on_scroll(move |_| shared(h_state.metrics()));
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

impl<V: View> View for ScrollArea<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        ScrollAreaWidget::<V> {
            axis: self.axis,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.scroll_view);
        if self.axis.allows_y() {
            children.child(&self.v_bar);
        }
        if self.axis.allows_x() {
            children.child(&self.h_bar);
        }
    }
}

struct ScrollAreaWidget<V: View> {
    axis: ScrollAxis,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> ScrollAreaWidget<V> {
    #[must_use]
    fn bar_indices(&self) -> (Option<usize>, Option<usize>) {
        match self.axis {
            ScrollAxis::Vertical => (Some(1), None),
            ScrollAxis::Horizontal => (None, Some(1)),
            ScrollAxis::Both => (Some(1), Some(2)),
        }
    }
}

impl<V: View> Widget for ScrollAreaWidget<V> {
    type V = ScrollArea<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.axis != view.axis {
            self.axis = view.axis;
            Dirty::LAYOUT
        } else {
            Dirty::empty()
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let (v_idx, h_idx) = self.bar_indices();
        let mut v_w = 0.0_f32;
        let mut h_h = 0.0_f32;

        // Pass 1: measure gutter scrollbars to learn their thickness.
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if Some(idx) == v_idx {
                let m = child.measure(Constraints::unbounded(), ctx);
                v_w = sanitize_non_negative(m.preferred.x);
            } else if Some(idx) == h_idx {
                let m = child.measure(Constraints::unbounded(), ctx);
                h_h = sanitize_non_negative(m.preferred.y);
            }
            idx += 1;
        });

        // Pass 2: measure ScrollView with viewport constraints deflated by gutter sizes.
        let vp_constraints = deflate_constraints_xy(constraints, v_w, h_h);
        let mut vp_m = Measured::default();
        let mut seen = false;
        children.for_each(|_, mut child| {
            if !seen {
                seen = true;
                vp_m = child.measure(vp_constraints, ctx);
            }
        });

        sanitize_measured(
            Bounds::new(vp_m.min.x + v_w, vp_m.min.y + h_h, vp_m.min.z),
            Bounds::new(
                vp_m.preferred.x + v_w,
                vp_m.preferred.y + h_h,
                vp_m.preferred.z,
            ),
            Bounds::new(
                add_limit(vp_m.max.x, v_w),
                add_limit(vp_m.max.y, h_h),
                vp_m.max.z,
            ),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let w = sanitize_non_negative(bounds.x);
        let h = sanitize_non_negative(bounds.y);
        let z = sanitize_non_negative(bounds.z);
        let (v_idx, h_idx) = self.bar_indices();

        // Pass 1: measure scrollbar gutter thicknesses.
        let mut v_w = 0.0_f32;
        let mut h_h = 0.0_f32;
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if Some(idx) == v_idx {
                let m = child.measure(Constraints::unbounded(), ctx);
                v_w = sanitize_non_negative(m.preferred.x).min(w);
            } else if Some(idx) == h_idx {
                let m = child.measure(Constraints::unbounded(), ctx);
                h_h = sanitize_non_negative(m.preferred.y).min(h);
            }
            idx += 1;
        });

        let vp_w = (w - v_w).max(0.0);
        let vp_h = (h - h_h).max(0.0);

        // Pass 2: lay out ScrollView first so ScrollState receives fresh metrics before
        // sibling Scrollbar::layout runs on the very same frame.
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if idx == 0 {
                child.layout(
                    Position {
                        bounds: Bounds::new(vp_w, vp_h, z),
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            } else if Some(idx) == v_idx {
                child.layout(
                    Position {
                        bounds: Bounds::new(v_w, vp_h, z),
                        affine: Matrix4::new_translation(&Vector3::new(vp_w, 0.0, 0.0)),
                    },
                    ctx,
                );
            } else if Some(idx) == h_idx {
                child.layout(
                    Position {
                        bounds: Bounds::new(vp_w, h_h, z),
                        affine: Matrix4::new_translation(&Vector3::new(0.0, vp_h, 0.0)),
                    },
                    ctx,
                );
            }
            idx += 1;
        });

        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

fn deflate_constraints_xy(c: Constraints, sub_x: f32, sub_y: f32) -> Constraints {
    let [min_x, max_x] = sanitize_range(c.x);
    let [min_y, max_y] = sanitize_range(c.y);
    Constraints::new(
        [
            (min_x - sub_x).max(0.0),
            sub_limit(max_x, sub_x),
        ],
        [
            (min_y - sub_y).max(0.0),
            sub_limit(max_y, sub_y),
        ],
        c.z,
    )
}

fn sub_limit(limit: f32, sub: f32) -> f32 {
    let limit = sanitize_limit(limit);
    if limit.is_finite() {
        (limit - sub).max(0.0)
    } else {
        Constraints::UNBOUNDED
    }
}

fn add_limit(limit: f32, add: f32) -> f32 {
    let limit = sanitize_limit(limit);
    if limit.is_finite() {
        limit + add
    } else {
        Constraints::UNBOUNDED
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
    use matcha_window::event::device_event::DeviceEventState;

    #[derive(Clone)]
    struct FixedLeaf {
        size: Bounds,
    }

    impl FixedLeaf {
        fn new(w: f32, h: f32) -> Self {
            Self {
                size: Bounds::xy(w, h),
            }
        }
    }

    impl View for FixedLeaf {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.clone()
        }
    }

    impl Widget for FixedLeaf {
        type V = Self;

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
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(self.size)
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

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

    #[test]
    fn scroll_area_vertical_thumb_drag_updates_scroll_state_and_emits_callback() {
        let state = ScrollState::new();
        let events = Arc::new(Mutex::new(Vec::<ScrollMetrics>::new()));
        let events_c = Arc::clone(&events);

        // Viewport will be 190x200 (10px right scrollbar gutter).
        // Content is 190x800 -> max_offset.y = 600.0.
        // With padding = 0.0, track_length = 200.0, ratio = 0.25 -> thumb_length = 50.0, travel = 150.0.
        let style = ScrollbarStyle {
            thickness: 10.0,
            padding: 0.0,
            min_thumb_length: 20.0,
            ..ScrollbarStyle::default()
        };

        let area = ScrollArea::vertical(state.clone(), FixedLeaf::new(190.0, 800.0))
            .scrollbar_style(style)
            .on_scroll(move |m| events_c.lock().expect("events").push(m))
            .key(3)
            .label("list-scroll");

        assert_eq!(View::key(&area), Some(3));
        assert_eq!(View::label(&area), Some("list-scroll"));

        let (mut tree, mut services, env) = setup_tree(&area, Bounds::xy(200.0, 200.0));
        let metrics = state.metrics();
        assert_eq!(metrics.viewport_size, [190.0, 200.0]);
        assert_eq!(metrics.content_size, [190.0, 800.0]);

        // Initial render draws track + thumb in the vertical scrollbar.
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert_eq!(scene.phases[0].objects.len(), 2);

        let mut device = DeviceEventState::default();
        // Press on thumb at x = 195 (inside right gutter [190, 200]), y = 10 (inside thumb [0, 50]).
        move_mouse(&mut device, &mut tree, [195.0, 10.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        press_mouse(&mut device, &mut tree, env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);
        assert_eq!(state.offset(), ScrollOffset::ZERO);

        // Drag down by 75px (half of 150px travel) -> offset.y = 300.0.
        move_mouse(&mut device, &mut tree, [195.0, 85.0], env, &mut services);
        assert!((state.offset().y - 300.0).abs() < 1e-3);
        assert_eq!(state.offset().x, 0.0);

        // Drag down to bottom -> clamps to 600.0.
        move_mouse(&mut device, &mut tree, [195.0, 260.0], env, &mut services);
        assert!((state.offset().y - 600.0).abs() < 1e-3);

        release_mouse(&mut device, &mut tree, env, &mut services);
        assert!(!events.lock().expect("events").is_empty());
    }

    #[test]
    fn scrollbar_track_click_jumps_thumb_center_and_starts_drag() {
        let state = ScrollState::new();
        let style = ScrollbarStyle {
            thickness: 10.0,
            padding: 0.0,
            min_thumb_length: 20.0,
            ..ScrollbarStyle::default()
        };

        // Viewport 190x200, content 190x800 -> thumb_length = 50.0, travel = 150.0, max_offset = 600.0.
        let area = ScrollArea::vertical(state.clone(), FixedLeaf::new(190.0, 800.0))
            .scrollbar_style(style);
        let (mut tree, mut services, env) = setup_tree(&area, Bounds::xy(200.0, 200.0));
        let mut device = DeviceEventState::default();

        // Click on track outside thumb at y = 100.0: centering 50px thumb puts thumb_start = 75.0
        // -> fraction = 75 / 150 = 0.5 -> offset.y = 300.0.
        move_mouse(&mut device, &mut tree, [195.0, 100.0], env, &mut services);
        press_mouse(&mut device, &mut tree, env, &mut services);
        assert!((state.offset().y - 300.0).abs() < 1e-3);

        // Continuing to drag immediately moves from the centered grab point.
        move_mouse(&mut device, &mut tree, [195.0, 175.0], env, &mut services);
        assert!((state.offset().y - 600.0).abs() < 1e-3);
        release_mouse(&mut device, &mut tree, env, &mut services);
    }

    #[test]
    fn auto_hide_hides_scrollbar_when_content_fits_and_both_axes_preserve_orthogonal_offset() {
        let state = ScrollState::new();
        // Content 100x100 fits inside 200x200 -> auto_hide hides scrollbar draws.
        let fitting = ScrollArea::vertical(state.clone(), FixedLeaf::new(100.0, 100.0));
        let (mut tree, mut services, env) = setup_tree(&fitting, Bounds::xy(200.0, 200.0));
        let scene_hidden = render::render(&mut tree, env, &mut services).expect("render");
        assert!(scene_hidden.phases[0].objects.is_empty());

        // Switching auto_hide to false shows the scrollbar even when content fits.
        let visible = ScrollArea::vertical(state.clone(), FixedLeaf::new(100.0, 100.0))
            .auto_hide(false);
        tree.update(&visible, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 200.0), env, &mut services);
        let scene_shown = render::render(&mut tree, env, &mut services).expect("render");
        assert_eq!(scene_shown.phases[0].objects.len(), 2);

        // Two-axis ScrollArea preserves x when dragging vertical bar and y when dragging horizontal bar.
        let both_state = ScrollState::with_offset(ScrollOffset::new(50.0, 75.0));
        let style = ScrollbarStyle {
            thickness: 10.0,
            padding: 0.0,
            min_thumb_length: 20.0,
            ..ScrollbarStyle::default()
        };
        let both = ScrollArea::both(both_state.clone(), FixedLeaf::new(600.0, 600.0))
            .scrollbar_style(style);
        let (mut tree2, mut services2, env2) = setup_tree(&both, Bounds::xy(210.0, 210.0));
        let mut device = DeviceEventState::default();

        // Click horizontal scrollbar track at bottom (x = 100, y = 205) -> changes x, preserves y = 75.0.
        move_mouse(&mut device, &mut tree2, [100.0, 205.0], env2, &mut services2);
        press_mouse(&mut device, &mut tree2, env2, &mut services2);
        release_mouse(&mut device, &mut tree2, env2, &mut services2);
        assert_eq!(both_state.offset().y, 75.0);
        assert_ne!(both_state.offset().x, 50.0);
    }

    #[test]
    fn poll_observes_external_scroll_state_change_with_wait_next_poll() {
        let state = ScrollState::new();
        let bar = Scrollbar::vertical(state.clone()).key(5).label("v-bar");
        assert_eq!(View::key(&bar), Some(5));
        assert_eq!(View::label(&bar), Some("v-bar"));
        assert!(format!("{bar:?}").contains("Scrollbar"));

        // Mount paired ScrollArea so ScrollState has real viewport/content metrics.
        let area = ScrollArea::vertical(state.clone(), FixedLeaf::new(100.0, 600.0));
        let (mut tree, mut services, env) = setup_tree(&area, Bounds::xy(200.0, 200.0));
        let _ = render::render(&mut tree, env, &mut services).expect("initial render");

        // Mutate ScrollState externally and run poll -> tree updates without busy polling.
        state.set_offset(ScrollOffset::new(0.0, 120.0));
        let summary = poll::poll(&mut tree, env, &mut services);
        assert_eq!(summary.next_poll, matcha_better_tree::widget::NextPoll::Wait);
        assert!(summary.dirty.contains(Dirty::RENDER));
        assert!(summary.dirty.contains(Dirty::LAYOUT));
        layout::layout(&mut tree, Bounds::xy(200.0, 200.0), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("post-poll render");
        assert_eq!(state.offset().y, 120.0);
    }

    #[test]
    fn auto_hidden_scrollbar_passes_pointer_hits_through_and_palette_derives_style() {
        use crate::function::ClickArea;
        use crate::layout::Stack;

        let light = ControlPalette::light();
        let state = ScrollState::new();
        let bar = Scrollbar::vertical(state.clone()).palette(&light);
        assert_eq!(bar.style, Some(ScrollbarStyle::from_palette(&light)));

        let area = ScrollArea::vertical(state.clone(), FixedLeaf::new(100.0, 100.0)).palette(&light);
        assert_eq!(area.v_bar.style, Some(ScrollbarStyle::from_palette(&light)));
        assert_eq!(area.h_bar.style, Some(ScrollbarStyle::from_palette(&light)));

        // Overlay an auto-hidden Scrollbar (max_offset == 0) above a ClickArea in a Stack.
        let clicks = Arc::new(Mutex::new(0usize));
        let clicks_c = Arc::clone(&clicks);
        let stacked = Stack::new()
            .child(
                ClickArea::new(FixedLeaf::new(40.0, 100.0))
                    .on_click(move |_| *clicks_c.lock().expect("clicks") += 1),
            )
            .child(Scrollbar::vertical(state));

        let (mut tree, mut services, env) = setup_tree(&stacked, Bounds::xy(40.0, 100.0));
        let mut device = DeviceEventState::default();

        // Click lands inside the Scrollbar's [0..10, 0..100] region -> passes through to ClickArea.
        move_mouse(&mut device, &mut tree, [5.0, 50.0], env, &mut services);
        press_mouse(&mut device, &mut tree, env, &mut services);
        release_mouse(&mut device, &mut tree, env, &mut services);
        assert_eq!(*clicks.lock().expect("clicks"), 1);
    }

    #[test]
    fn scrollbar_and_scroll_area_inherit_palette_switch_live_shadow_and_respect_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(160.0, 120.0);

        let mut trackless = ControlPalette::light();
        trackless.well = Color::TRANSPARENT;

        // ScrollArea's inner Scrollbar inherits ControlPalette live Dark -> Light.
        let state = ScrollState::new();
        let make_area = || ScrollArea::vertical(state.clone(), FixedLeaf::new(120.0, 400.0));
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), make_area()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        assert_eq!(dark_scene.phases[0].objects.len(), 2);

        tree.update(&Provide::new(ControlPalette::light(), make_area()), env, &mut services);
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

        tree.update(&Provide::new(trackless, make_area()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let trackless_scene = render::render(&mut tree, env, &mut services).expect("trackless");
        assert_eq!(trackless_scene.phases[0].objects.len(), 1);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_state = ScrollState::new();
        let make_shadow = || ScrollArea::vertical(shadow_state.clone(), FixedLeaf::new(120.0, 400.0));
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(trackless, make_shadow()),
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
                Provide::new(trackless, make_shadow()),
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

        // Explicit .palette(&dark) on ScrollArea ignores ancestor Provide switches.
        let exp_state = ScrollState::new();
        let make_explicit = || {
            ScrollArea::vertical(exp_state.clone(), FixedLeaf::new(120.0, 400.0))
                .palette(&ControlPalette::dark())
        };
        let mut exp_tree = Tree::new();
        exp_tree.update(
            &Provide::new(ControlPalette::dark(), make_explicit()),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        layout::layout(&mut exp_tree, bounds, env, &mut services);
        let exp_dark = render::render(&mut exp_tree, env, &mut services).expect("exp dark");
        exp_tree.update(&Provide::new(trackless, make_explicit()), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), 2);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
