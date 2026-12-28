//! View/Widget contracts and re-exported widget value types.

pub(crate) mod draw;
pub(crate) mod input;
pub(crate) mod layout;
pub(crate) mod lifecycle;

pub use crate::tree::mount::{AnyView, TreeContext};
pub use draw::{Draw, Mask, Paint};
pub use input::{
    FocusHandle, FocusPolicy, FocusReason, FocusScope, HitPolicy, ImeConfig, InputEffect,
    PointerCapture, Presence, Propagation, UiId, WidgetEvent,
};
pub use layout::{Child, Children, LayoutEffect, MeasureChild, MeasureChildren};
pub use lifecycle::{AppLifecycle, Dirty, NextPoll, PollEffect, WidgetPhase};
pub use matcha_window::event::device_event::{DeviceEvent, MouseRay};
pub use matcha_window::window::CursorIcon;

use std::any::Any;

use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured};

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

    /// When `true`, a newly mounted widget starts in [`WidgetPhase::PendingEnter`]
    /// inside a host that supports transitions, waiting for [`PollEffect::Enter`]
    /// before participating in layout, drawing, or hit testing.
    fn starts_inactive(&self) -> bool {
        false
    }

    /// Receive the previous widget when this mount is reused, or `None` on creation.
    /// Return the widget to retain and its local [Dirty] flags. New mounts have no
    /// caches, so return [Dirty::empty] on creation. The tree combines these flags
    /// with layout changes detected by [TreeContext::children]. Omitting the
    /// declaration keeps existing children, including on an early return.
    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, Self::ChildData>,
    ) -> (Box<Self::W>, Dirty);
}

pub trait Widget: Any + utils::MaybeSendSync {
    type V: View<W = Self>;

    /// Observe or intercept an event from root to target (inclusive), before normal input.
    /// `mouse_position()` is widget-local. Stop cancels the rest of preview and normal input.
    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect {
        let _ = (bounds, event, ctx);
        InputEffect::default()
    }

    /// Handle an event from target to root. `mouse_position()` is widget-local.
    /// The framework routes events; widgets do not forward them to children.
    /// Report LAYOUT and/or RENDER independently, even when stopping propagation.
    /// Defaults to a no-op that continues propagation with no invalidation.
    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        let _ = (bounds, event, ctx);
        InputEffect::default()
    }

    /// Receive framework-synthesized state transitions such as hover, active, or capture loss.
    /// Report LAYOUT and/or RENDER if the transition changes layout or appearance.
    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
        let _ = (event, ctx);
        Dirty::empty()
    }

    /// Receive application lifecycle transitions (`Resumed`, `Suspended`, `Exiting`).
    ///
    /// Delivered across all live nodes in the tree (parents before children, crossing
    /// nested windows and detached layer portals). Defaults to a no-op.
    fn lifecycle(&mut self, event: AppLifecycle, ctx: &mut Context) {
        let _ = (event, ctx);
    }

    /// Pointer hit-testing policy for this widget.
    ///
    /// Defaults to [`HitPolicy::PASSTHROUGH`]: descendants are hit-tested without clipping,
    /// this widget is not selected as the hit target itself, and events targeting a
    /// descendant still bubble through this widget.
    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    /// Keyboard focus and Tab-traversal policy for this widget.
    ///
    /// Defaults to [`FocusPolicy::None`].
    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::None
    }

    /// Focus scoping behavior (Tab trapping and focus restoration) for this widget's subtree.
    ///
    /// Defaults to [`FocusScope::NONE`].
    fn focus_scope(&self) -> FocusScope {
        FocusScope::NONE
    }

    /// Optional [`FocusHandle`] bound to this widget for cross-subtree focus requests and transfers.
    ///
    /// Defaults to `None`.
    fn focus_handle(&self) -> Option<FocusHandle> {
        None
    }

    /// Choose a cursor icon for the widget-local mouse ray. For 2D regions,
    /// [`MouseRay::intersect_xy`] returns the position on this widget's plane.
    ///
    /// The framework queries the active or hovered path from leaf to root, selecting the
    /// first `Some(icon)` and falling back to [`CursorIcon::Default`].
    fn cursor(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<CursorIcon> {
        let _ = (bounds, ray, ctx);
        None
    }

    /// Declaratively opt in to OS IME input while this widget holds keyboard focus.
    ///
    /// Return `Some(config)` to enable IME and report the widget-local caret/preedit rectangle
    /// for OS candidate window placement. Defaults to `None` (IME disabled).
    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<ImeConfig> {
        let _ = (bounds, ctx);
        None
    }

    /// Test this widget's own shape against a local mouse ray. The default shape is
    /// the rectangle from the origin to `(bounds.x, bounds.y)` on the XY plane,
    /// with inclusive edges. A volumetric widget can intersect the ray with its
    /// geometry here. [`Child::hit_test`] uses this same shape during measurement and layout.
    ///
    /// During pointer hit-testing, this method is consulted according to [`Widget::hit_policy`]
    /// (at most once per node, and not at all for [`HitPolicy::PASSTHROUGH`]): when
    /// [`HitPolicy::clips_children`] is true, returning `false` prunes descendants; when
    /// [`HitPolicy::hits_self`] is true, returning `true` allows this widget to be selected
    /// if no descendant is hit.
    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context) -> bool {
        bounds.z >= 0.0
            && ray.intersect_xy().is_some_and(|[x, y]| {
                (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y)
            })
    }

    /// Advance local state before measurement, layout, and rendering.
    /// Every retained widget in the current window is polled, parents first, even while
    /// awaiting entry or exit. A child declaration here replaces the full list from apply.
    /// New children participate immediately. Read time through `ctx.context().frame_time()`.
    /// Each full pass replaces previous requests, so an early poll must repeat any deadline
    /// that still matters. `WaitUntil` requests a wakeup; execution may occur later.
    ///
    /// An active child omitted from its parent's declaration is polled as
    /// [`WidgetPhase::Exiting`]. Return [`PollEffect::FinishExit`] to drop it on this pass,
    /// or [`PollEffect::Keep`] to keep it in layout and drawing. A new declaration with
    /// the same explicit key and view type updates that widget and cancels its exit.
    /// Use [`WidgetPhase::effect`] to report work with the default transitions,
    /// or [`WidgetPhase::default_effect`] when there is no work.
    fn poll(
        &mut self,
        phase: WidgetPhase,
        ctx: TreeContext<'_, <Self::V as View>::ChildData>,
    ) -> PollEffect {
        let _ = ctx;
        phase.default_effect()
    }

    /// Measure local bounds range (`min`..=`max`) and `preferred` size within `constraints`.
    /// A cached result includes the environment dependencies of every child result used by
    /// this call, including repeated or cached measurements.
    /// A transparent wrapper can use [`MeasureChildren::measure_passthrough`].
    fn measure(
        &self,
        constraints: Constraints,
        children: MeasureChildren<'_, <Self::V as View>::ChildData>,
        ctx: &mut Context,
    ) -> Measured;

    /// Lay out this widget's children using its assigned local bounds.
    /// Any child placements passed to [`Child::layout`] are relative to this widget.
    /// Child measurements and layouts contribute their dependencies to this layout's cache.
    /// Store any resolved geometry needed by later input or rendering here.
    /// Measurements taken before layout remain cached, so layout must preserve
    /// the inputs to this widget's own sizing and measurement. Return
    /// [`LayoutEffect::RenderChanged`] when it changes this widget's own drawing at
    /// the same bounds. Changes to this widget's bounds already invalidate its drawing.
    /// See [`Children::layout_passthrough`] for a transparent wrapper.
    fn layout(
        &mut self,
        bounds: Bounds,
        children: Children<'_, <Self::V as View>::ChildData>,
        ctx: &mut Context,
    ) -> LayoutEffect;

    /// Produce widget-local drawing definitions. The framework assigns the submitted content
    /// IDs and retains them while the draw cache is valid. Generators must capture immutable
    /// parameters; mutable external resources require an explicit update result.
    /// Any color generator reading the phase-start snapshot must mark `Color::reads_backdrop`.
    /// The default draws nothing locally. Children still render normally.
    fn render(&self, _bounds: Bounds, _ctx: &mut Context) -> Draw {
        Draw::default()
    }
}
