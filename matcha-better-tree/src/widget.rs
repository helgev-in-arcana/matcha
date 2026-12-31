//! View/Widget contracts and re-exported widget value types.

pub(crate) mod draw;
pub(crate) mod input;
pub(crate) mod layout;
pub(crate) mod lifecycle;

pub use crate::tree::mount::{AnyView, TreeContext};
pub use draw::{Draw, Mask, Paint, PaintParams};
pub use render_interface::RenderMode;
pub use input::{
    FocusHandle, FocusPolicy, FocusReason, FocusScope, HitPolicy, InputEffect, InputPolicy,
    PointerCapture, Presence, Propagation, UiId, WidgetEvent,
};
pub use layout::{Child, Children, LayoutEffect, MeasureChild, MeasureChildren};
pub use lifecycle::{AppLifecycle, Dirty, NextPoll, PollEffect, WidgetState};
pub use matcha_window::event::device_event::{DeviceEvent, MouseRay};
pub use matcha_window::window::CursorIcon;

use std::any::Any;

use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured, Rect3};

pub trait View: Any + utils::MaybeSendSync {
    /// State owned by each independent mount of this view.
    type W: Widget<V = Self>;

    /// Properties this parent associates with each child. Equal values must be
    /// interchangeable for measurement and layout. Use `()` for ordinary children.
    type ChildData: PartialEq + utils::MaybeSendSync + 'static;

    fn label(&self) -> Option<&str> {
        None
    }

    /// Explicit identity among siblings. `None` matches by type and order of appearance.
    fn key(&self) -> Option<u64> {
        None
    }

    /// Receive the previous widget when this mount is reused, or `None` on creation.
    /// Return the widget to retain and its local [Dirty] flags. New mounts have no
    /// caches, so return [Dirty::empty] on creation. The tree combines these flags
    /// with layout changes detected by [TreeContext::children]. Omitting the
    /// declaration keeps existing children, including on an early return.
    /// Use [apply_widget] to share the create-or-update logic.
    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, Self::ChildData>,
    ) -> (Box<Self::W>, Dirty);
}

/// Create a widget on its first [View::apply], or update the existing box in place.
/// Only the selected closure runs. Creation returns [Dirty::empty] because a new
/// mount has no caches. The caller still controls child declarations via
/// [TreeContext::children].
pub fn apply_widget<W>(
    widget: Option<Box<W>>,
    create: impl FnOnce() -> W,
    update: impl FnOnce(&mut W) -> Dirty,
) -> (Box<W>, Dirty) {
    match widget {
        None => (Box::new(create()), Dirty::empty()),
        Some(mut widget) => {
            let dirty = update(&mut widget);
            (widget, dirty)
        }
    }
}

/// Mounted state. By default a single child receives the parent's constraints
/// and bounds unchanged. Multiple children overlap at the origin, including
/// during exit, and report their combined [`Measured::overlay`] size.
/// Implement [WidgetInput] and [WidgetRender] with empty blocks when the widget
/// needs no input, notifications or local drawing.
///
/// ```
/// use matcha_better_tree::widget::{
///     Dirty, TreeContext, View, Widget, WidgetInput, WidgetRender,
/// };
///
/// struct Wrapper<V>(V);
/// struct WrapperWidget<V>(std::marker::PhantomData<V>);
///
/// impl<V: View> View for Wrapper<V> {
///     type W = WrapperWidget<V>;
///     type ChildData = ();
///
///     fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
///         ctx.children(|c| c.child(&self.0));
///         let widget = widget.unwrap_or_else(|| Box::new(WrapperWidget(std::marker::PhantomData)));
///         (widget, Dirty::empty())
///     }
/// }
///
/// impl<V: View> Widget for WrapperWidget<V> {
///     type V = Wrapper<V>;
/// }
///
/// impl<V: View> WidgetInput for WrapperWidget<V> {}
/// impl<V: View> WidgetRender for WrapperWidget<V> {}
/// ```
pub trait Widget: Any + utils::MaybeSendSync + WidgetInput + WidgetRender {
    type V: View<W = Self>;

    /// Advance local state before measurement, layout, and rendering. Parents run
    /// before their updated children, including children declared during this poll.
    /// A child declaration here replaces the full list from apply.
    /// Hidden subtrees still poll. Read time through `ctx.context().frame_time()` and
    /// repeat any outstanding deadline on every poll, including early polls.
    /// [NextPoll::WaitUntil] requests a wakeup. Execution may occur later.
    /// Scheduling a poll leaves cached draws intact. Return [Dirty::RENDER] when
    /// advancing an animation changes this widget's drawing.
    ///
    /// New widgets in window content and standalone trees start inactive.
    /// [WidgetState::effect] and [WidgetState::default_effect] activate declared
    /// widgets and finish exits. Use `state.default_effect().active_if(open)`
    /// to hide a widget while retaining its subtree.
    ///
    /// An omitted active child receives `declared: false`. Return `active: true` to
    /// continue drawing without input during exit. Re-declaring the same explicit
    /// key and view type cancels exit. Omitted inactive children are dropped immediately.
    fn poll(
        &mut self,
        state: WidgetState,
        ctx: TreeContext<'_, <Self::V as View>::ChildData>,
    ) -> PollEffect {
        let _ = ctx;
        state.default_effect()
    }

    /// Measure local bounds range (`min`..=`max`) and `preferred` size within `constraints`.
    /// A cached result includes the environment dependencies of every child result used by
    /// this call, including repeated or cached measurements.
    /// The default forwards constraints with [`MeasureChildren::measure_passthrough`].
    fn measure(
        &self,
        constraints: Constraints,
        children: MeasureChildren<'_, <Self::V as View>::ChildData>,
        ctx: &mut Context,
    ) -> Measured {
        children.measure_passthrough(constraints, ctx)
    }

    /// Lay out this widget's children using its assigned local bounds.
    /// Any child placements passed to [`Child::layout`] are relative to this widget.
    /// Child measurements and layouts contribute their dependencies to this layout's cache.
    /// Store any resolved geometry needed by later input or rendering here.
    /// Measurements taken before layout remain cached, so layout must preserve
    /// the inputs to this widget's own sizing and measurement. Return
    /// [`LayoutEffect::RenderChanged`] when it changes this widget's own drawing at
    /// the same bounds. Changes to this widget's bounds already invalidate its drawing.
    /// The default places all participating children at the origin with these bounds.
    fn layout(
        &mut self,
        bounds: Bounds,
        children: Children<'_, <Self::V as View>::ChildData>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        children.layout_passthrough(bounds, ctx)
    }
}

/// Input routing, state notifications and device queries for a mounted widget.
pub trait WidgetInput {
    /// Local envelope of all eligible target points, independent of child clips.
    /// Report Dirty::BOUNDS when this or hit eligibility changes without layout. Unknown shapes
    /// stay on the exact hit-test path.
    fn hit_bounds(&self, _bounds: Bounds) -> crate::metrics::Extent {
        crate::metrics::Extent::Unbounded
    }

    /// Current pointer and focus policies. Defaults to pass-through with no focus.
    /// Called during target lookup, so keep this query inexpensive.
    fn input_policy(&self) -> InputPolicy {
        InputPolicy::default()
    }

    /// Observe or intercept an event from root to target (inclusive), before normal input.
    /// `mouse_position()` is widget-local. Stop cancels the rest of the normal
    /// route for this event. It does not undo [`Self::notify`] state changes.
    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect {
        let _ = (bounds, event, ctx);
        InputEffect::default()
    }

    /// Handle a device event from target to root. `mouse_position()` is widget-local.
    /// Pointer capture can also deliver moves and button events directly to the holder.
    /// Report LAYOUT and/or RENDER independently, even when stopping propagation.
    /// Defaults to a no-op that continues propagation with no invalidation.
    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        let _ = (bounds, event, ctx);
        InputEffect::default()
    }

    /// Receive [`WidgetEvent`] state transitions directly, without preview or bubbling.
    /// Use these to reflect hover and pressed state or cancel a gesture on capture loss.
    /// Report LAYOUT and/or RENDER if the transition changes layout or appearance.
    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
        let _ = (event, ctx);
        Dirty::empty()
    }

    /// Choose a cursor icon for the widget-local mouse ray. For 2D regions,
    /// [`MouseRay::intersect_xy`] returns the position on this widget's plane.
    ///
    /// The framework queries the exclusive capture path or the hovered path
    /// from leaf to root. Shared holders are fallbacks if the hover path has
    /// no icon. The first `Some(icon)` wins, defaulting to [`CursorIcon::Default`].
    fn cursor(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<CursorIcon> {
        let _ = (bounds, ray, ctx);
        None
    }

    /// Declaratively opt in to OS IME input while this widget holds keyboard focus.
    ///
    /// Return `Some(rect)` to enable IME and report the widget-local caret/preedit rectangle
    /// for OS candidate window placement. Defaults to `None` (IME disabled).
    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<Rect3> {
        let _ = (bounds, ctx);
        None
    }

    /// Return the nearest forward hit accepted by [`MouseRay::contains_t`], or `None`.
    /// Pointer routing uses `t = 0` at the near end of the input range and `t = far - near`
    /// at the far end, even without depth testing. Return the forward intersection
    /// without clamping. When clipping descendants, routing queries the whole
    /// projected line. If there is no forward hit, return a negative hit if
    /// present. Only in-range forward intersections can target this widget.
    /// Keep the input direction unnormalized so affine placements preserve `t`. The default shape is
    /// the rectangle from the origin to `(bounds.x, bounds.y)` on the XY plane,
    /// with inclusive edges. A volumetric widget can intersect the ray with its
    /// geometry here. [`Child::hit_test`] uses this same shape during measurement and layout.
    ///
    /// During pointer hit-testing, [`InputPolicy::hit`] controls when this is consulted
    /// (at most once per node, and not at all for [`HitPolicy::PASSTHROUGH`]): when
    /// [`HitPolicy::clips_children`] is true, returning `None` prunes descendants; when
    /// [`HitPolicy::hits_self`] is true, returning `Some(t)` allows this widget to be selected
    /// if no descendant is hit.
    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context) -> Option<f32> {
        if bounds.z.is_nan() || bounds.z < 0.0 {
            return None;
        }
        ray.hit_xy(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
    }
}

/// Local drawing. Children are rendered independently.
pub trait WidgetRender {
    /// Local coverage of this widget's own colors, including paint transforms,
    /// overflow and all animation states. Excludes children. Return Unbounded
    /// when uncertain. Report Dirty::BOUNDS when this changes without layout.
    fn paint_bounds(&self, _bounds: Bounds) -> crate::metrics::Extent {
        crate::metrics::Extent::Unbounded
    }

    /// Sample visible animation after layout, even when the local Draw is cached.
    /// The slice corresponds to [Draw::animated]. Its parameters start from the
    /// cached values on every call and only affect the current scene. Keep all
    /// animated colors within the declared paint envelope. Invisible branches
    /// receive no calls or wakeups. Use [Widget::poll] for lifecycle work.
    fn animate(
        &self,
        _bounds: Bounds,
        _now: web_time::Instant,
        _paints: &mut [PaintParams],
    ) -> NextPoll {
        NextPoll::Wait
    }

    /// Produce widget-local drawing definitions. The framework assigns the submitted content
    /// IDs and retains them while the draw cache is valid. Generators must capture immutable
    /// parameters; mutable external resources require an explicit update result.
    /// Any color generator reading the phase-start snapshot must mark `Color::reads_backdrop`.
    /// Reading [Context::frame_time] here does not invalidate the cached draw on
    /// later frames. See [Self::animate] for time-based updates to cached paints.
    /// The default draws nothing locally. Children still render normally.
    fn render(&self, _bounds: Bounds, _ctx: &mut Context) -> Draw {
        Draw::default()
    }
}
