//! View/Widget contracts, child handles, and re-exported widget value types.

pub(crate) mod draw;
pub(crate) mod input;
pub(crate) mod lifecycle;

pub use draw::{Color, Draw, Mask};
pub use input::{
    FocusPolicy, FocusPresence, FocusReason, HitPolicy, ImeConfig, ImeCursorArea, InputPropagation,
    InputResult, PointerCapture, PointerPresence, WidgetEvent,
};
pub use lifecycle::{Lifecycle, NextPoll, PollInfo, UpdateResult, WidgetPhase};
pub use matcha_window::event::device_event::MouseRay;

use std::any::Any;
use std::marker::PhantomData;

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::window::CursorIcon;

use crate::arena::Id as NodeId;
use crate::context::{BuildContext, Context};
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::sizing::Sizing;
use crate::tree::Tree;
use crate::tree::mount::AnyView;
use crate::tree::reconcile::DeclContext;

pub(crate) struct ChildLink<P> {
    pub node: NodeId,
    pub data: P,
    pub z_index: i32,
}

/// Abstracts the layout pass operations available through [`Child`] without coupling
/// widget contracts or the retained tree to a concrete layout pass module.
pub(crate) trait ChildLayout: 'static {
    fn measure(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        constraints: Constraints,
        ctx: &mut Context,
    ) -> Measured;
    fn layout(&mut self, tree: &mut Tree, id: NodeId, position: Position, ctx: &mut Context);
    fn hit_test(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        ray: MouseRay,
        ctx: &mut Context,
    ) -> Option<bool>;
}

/// The phase of child handles supplied to [`Widget::measure`].
pub enum Measuring {}

/// The phase of child handles supplied to [`Widget::layout`].
pub enum Placing {}

/// Participating children available to [`Widget::measure`]. Child placement is performed
/// by [`Widget::layout`].
///
/// ```compile_fail,E0599
/// use matcha_better_tree::{context::Context, metrics::Position, widget::MeasureChildren};
///
/// fn place_during_measure(mut children: MeasureChildren<'_>, ctx: &mut Context<'_>) {
///     children.for_each(|_, mut child| child.layout(Position::default(), ctx));
/// }
/// ```
pub type MeasureChildren<'a, P = ()> = Children<'a, P, Measuring>;

/// Participating children in layout order. A retiring child keeps its last declared data;
/// a child awaiting entry is not part of this collection.
pub struct Children<'a, P = (), Phase = Placing> {
    links: &'a [ChildLink<P>],
    tree: &'a mut Tree,
    layout: &'a mut dyn ChildLayout,
    phase: PhantomData<fn() -> Phase>,
}

impl<'a, P, Phase> Children<'a, P, Phase> {
    pub(crate) fn new(
        links: &'a [ChildLink<P>],
        tree: &'a mut Tree,
        layout: &'a mut dyn ChildLayout,
    ) -> Self {
        Self {
            links,
            tree,
            layout,
            phase: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.tree.participating_ids(self.links).count()
    }

    pub fn is_empty(&self) -> bool {
        self.tree.participating_ids(self.links).next().is_none()
    }

    /// The order is stable across multiple passes within a widget callback. A child handle
    /// can only be used during its visit.
    ///
    /// ```compile_fail,E0521
    /// use matcha_better_tree::widget::{Child, Children};
    ///
    /// fn save_child<'a>(mut children: Children<'a>) -> Option<Child<'a>> {
    ///     let mut saved = None;
    ///     children.for_each(|_, child| saved = Some(child));
    ///     saved
    /// }
    /// ```
    pub fn for_each(&mut self, mut visit: impl for<'child> FnMut(&'child P, Child<'child, Phase>)) {
        for link in self.links {
            if !self.tree.participates(link.node) {
                continue;
            }
            visit(&link.data, Child::new(self.tree, link.node, self.layout));
        }
    }
}

/// A child's operations for the duration of a visit through [`Children::for_each`].
/// Helpers that measure children in both callbacks can accept `Child<'_, Phase>`
/// with a generic `Phase`. The default phase, [`Placing`], also supports [`Child::layout`].
pub struct Child<'a, Phase = Placing> {
    tree: &'a mut Tree,
    id: NodeId,
    layout: &'a mut dyn ChildLayout,
    phase: PhantomData<fn() -> Phase>,
}

impl<'a, Phase> Child<'a, Phase> {
    pub(crate) fn new(tree: &'a mut Tree, id: NodeId, layout: &'a mut dyn ChildLayout) -> Self {
        Self {
            tree,
            id,
            layout,
            phase: PhantomData,
        }
    }

    pub fn measure(&mut self, constraints: Constraints, ctx: &mut Context) -> Measured {
        self.layout.measure(self.tree, self.id, constraints, ctx)
    }

    /// Measure this child and return only its [`Measured::preferred`] bounds.
    pub fn measure_size(&mut self, constraints: Constraints, ctx: &mut Context) -> Bounds {
        self.measure(constraints, ctx).preferred
    }

    /// Sizing hints reported by the mounted child widget via [`Widget::sizing`].
    pub fn sizing(&self) -> Sizing {
        self.tree
            .node_ref(self.id)
            .expect("live child")
            .body()
            .sizing()
    }

    /// Test the child's own shape against a parent-local ray using its last placement.
    /// This calls [`Widget::hit_test`] independently of [`HitPolicy`]. An exiting
    /// child returns `Some(false)`. A missing placement or unusable transform or ray
    /// yields `None`.
    pub fn hit_test(&mut self, ray: MouseRay, ctx: &mut Context) -> Option<bool> {
        self.layout.hit_test(self.tree, self.id, ray, ctx)
    }
}

impl Child<'_, Placing> {
    /// Place the child using bounds in its own coordinates and an affine mapping to its parent.
    pub fn layout(&mut self, position: Position, ctx: &mut Context) {
        self.layout.layout(self.tree, self.id, position, ctx);
    }
}

pub trait View: Any {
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

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self>;

    /// Declare this view's complete list of children in sibling order.
    /// Reconciliation calls this once after building or updating the widget.
    fn children<'a>(&'a self, _children: &mut DeclContext<'a, Self::ChildData>) {}
}

/// Type-erased owned [`View`] declaration, preserving the inner view's concrete type and key
/// during sibling reconciliation without inserting an extra wrapper node in the tree.
pub struct DynView(Box<dyn AnyView>);

impl DynView {
    pub fn new<V: View>(view: V) -> Self {
        Self(Box::new(view))
    }

    pub(crate) fn as_any_view(&self) -> &dyn AnyView {
        self.0.as_ref()
    }
}

/// Whether this widget's own drawing changed during [layout](Widget::layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum LayoutResult {
    /// Keep any cached drawing. Child placement alone does not change the local drawing.
    Unchanged,
    /// Regenerate the local drawing on the next render pass.
    RenderChanged,
}

pub trait Widget: Any + utils::MaybeSendSync {
    type V: View;

    /// Update this widget's retained state. The framework calls [`View::children`]
    /// for the current declaration even when this method returns empty flags.
    /// Report LAYOUT for changes affecting measurement/child layout, RENDER for changes to
    /// this widget's drawing, or LAYOUT | RENDER for both. Descendant layout caches are retained until
    /// their own update or Constraints/Bounds keys require work.
    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> UpdateResult;

    /// Advance local state before measurement, layout, and rendering.
    /// Every retained widget in the current window is polled, children first, even while
    /// awaiting entry or exit. Read the shared pass time through `ctx.frame_time()`.
    /// Each full pass replaces previous requests, so an early poll must repeat any deadline
    /// that still matters. `WaitUntil` requests a wakeup; execution may occur later.
    ///
    /// An active child omitted from its parent's declaration is polled as
    /// [`WidgetPhase::Exiting`]. Return [`Lifecycle::FinishExit`] to drop it on this pass,
    /// or [`Lifecycle::Keep`] to keep it in layout and drawing. A new declaration with
    /// the same explicit key and view type updates that widget and cancels its exit.
    /// Use [`WidgetPhase::default_lifecycle`] for phases this widget does not customize.
    fn poll(&mut self, info: PollInfo, _ctx: &mut Context) -> Lifecycle {
        info.phase.default_lifecycle()
    }

    /// Observe or intercept an event from root to target (inclusive), before normal input.
    /// `mouse_position()` is widget-local. Stop cancels the rest of preview and normal input.
    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputResult {
        let _ = (bounds, event, ctx);
        InputResult::default()
    }

    /// Handle an event from target to root. `mouse_position()` is widget-local.
    /// The framework routes events; widgets do not forward them to children.
    /// Report LAYOUT and/or RENDER independently, even when stopping propagation.
    /// Defaults to a no-op that continues propagation with no invalidation.
    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputResult {
        let _ = (bounds, event, ctx);
        InputResult::default()
    }

    /// Receive framework-synthesized state transitions such as hover, active, or capture loss.
    /// Report LAYOUT and/or RENDER if the transition changes layout or appearance.
    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> UpdateResult {
        let _ = (event, ctx);
        UpdateResult::empty()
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
    /// Defaults to [`FocusPolicy::NONE`].
    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::NONE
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
    /// Return `Some(config)` to enable IME and optionally report a widget-local
    /// [`ImeCursorArea`] for OS candidate window placement. Defaults to `None` (IME disabled).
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

    /// Intrinsic and flex sizing hints inspected by container layouts via [`Child::sizing`].
    /// Widget changes affecting this value must report [`UpdateResult::LAYOUT`].
    fn sizing(&self) -> Sizing {
        Sizing::default()
    }

    /// Measure local bounds range (`min`..=`max`) and `preferred` size within `constraints`.
    /// A cached result includes the environment dependencies of every child result used by
    /// this call, including repeated or cached measurements.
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
    /// [`LayoutResult::RenderChanged`] when it changes this widget's own drawing at
    /// the same bounds. Changes to this widget's bounds already invalidate its drawing.
    fn layout(
        &mut self,
        bounds: Bounds,
        children: Children<'_, <Self::V as View>::ChildData>,
        ctx: &mut Context,
    ) -> LayoutResult;

    /// Produce widget-local drawing definitions. The framework assigns the submitted content
    /// IDs and retains them while the draw cache is valid. Generators must capture immutable
    /// parameters; mutable external resources require an explicit update result.
    /// Any color generator reading the phase-start snapshot must mark `Color::reads_backdrop`.
    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw;
}
