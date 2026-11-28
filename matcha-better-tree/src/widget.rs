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

use std::any::Any;
use std::marker::PhantomData;

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::window::CursorIcon;

use crate::arena::Id as NodeId;
use crate::context::{BuildContext, Context};
use crate::metrics::{Bounds, Constraints, Measured, Point, Position};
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
    fn is_inside(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        point: Point,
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

    /// Test the child's own shape in parent-local coordinates. Returns `None` when
    /// the child has no placement or the point cannot be mapped into its coordinates.
    pub fn is_inside(&mut self, point: Point, ctx: &mut Context) -> Option<bool> {
        self.layout.is_inside(self.tree, self.id, point, ctx)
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

    /// Declaratively choose a cursor icon for a widget-local point.
    ///
    /// The framework queries the active or hovered path from leaf to root, selecting the
    /// first `Some(icon)` and falling back to [`CursorIcon::Default`].
    fn cursor(&self, bounds: Bounds, point: Point, ctx: &mut Context) -> Option<CursorIcon> {
        let _ = (bounds, point, ctx);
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

    /// Test a point in this widget's local coordinates. The framework applies the relative
    /// affine's inverse before calling this method. Test only this widget's own shape.
    ///
    /// During pointer hit-testing, this method is consulted according to [`Widget::hit_policy`]
    /// (at most once per node, and not at all for [`HitPolicy::PASSTHROUGH`]): when
    /// [`HitPolicy::clips_children`] is true, returning `false` prunes descendants; when
    /// [`HitPolicy::hits_self`] is true, returning `true` allows this widget to be selected
    /// if no descendant is hit.
    fn is_inside(&self, b: Bounds, p: Point, ctx: &mut Context) -> bool {
        let _ = ctx;

        (0.0 <= p.x && p.x <= b.x) && (0.0 <= p.y && p.y <= b.y) && (0.0 <= p.z && p.z <= b.z)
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
    /// Re-running layout alone does not invalidate this widget's drawing. Updates affecting
    /// both child layout and this widget's appearance must also request RENDER.
    fn layout(
        &self,
        bounds: Bounds,
        children: Children<'_, <Self::V as View>::ChildData>,
        ctx: &mut Context,
    );

    /// Produce widget-local drawing definitions. The framework assigns the submitted content
    /// IDs and retains them while the draw cache is valid. Generators must capture immutable
    /// parameters; mutable external resources require an explicit update result.
    /// Any color generator reading the phase-start snapshot must mark `Color::reads_backdrop`.
    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw;
}
