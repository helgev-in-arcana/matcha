use std::any::Any;

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::window::CursorIcon;
use nalgebra::Matrix4;
use smallvec::SmallVec;
use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured, Point, Position};
use crate::sizing::Sizing;
use crate::tree::Tree;
use crate::tree::mount::AnyView;
use crate::tree::reconcile::DeclContext;

const COLOR_SMALLVEC: usize = 2;

#[derive(PartialEq)]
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

/// Participating children in layout order. A retiring child keeps its last declared data;
/// a child awaiting entry is not part of this collection.
pub struct Children<'a, P = ()> {
    links: &'a [ChildLink<P>],
    tree: &'a mut Tree,
    layout: &'a mut dyn ChildLayout,
}

impl<'a, P> Children<'a, P> {
    pub(crate) fn new(
        links: &'a [ChildLink<P>],
        tree: &'a mut Tree,
        layout: &'a mut dyn ChildLayout,
    ) -> Self {
        Self {
            links,
            tree,
            layout,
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
    pub fn for_each(&mut self, mut visit: impl for<'child> FnMut(&'child P, Child<'child>)) {
        for link in self.links {
            if !self.tree.participates(link.node) {
                continue;
            }
            visit(
                &link.data,
                Child {
                    tree: self.tree,
                    id: link.node,
                    layout: self.layout,
                },
            );
        }
    }
}

/// A child's operations for the duration of a visit through [`Children::for_each`].
pub struct Child<'a> {
    tree: &'a mut Tree,
    id: NodeId,
    layout: &'a mut dyn ChildLayout,
}

impl Child<'_> {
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

    /// Place the child using bounds in its own coordinates and an affine mapping to its parent.
    pub fn layout(&mut self, position: Position, ctx: &mut Context) {
        self.layout.layout(self.tree, self.id, position, ctx);
    }

    /// Test the child's own shape in parent-local coordinates. Returns `None` when
    /// the child has no placement or the point cannot be mapped into its coordinates.
    pub fn is_inside(&mut self, point: Point, ctx: &mut Context) -> Option<bool> {
        self.layout.is_inside(self.tree, self.id, point, ctx)
    }

    #[cfg(test)]
    pub(crate) fn new_for_test<'a>(
        tree: &'a mut Tree,
        id: NodeId,
        layout: &'a mut dyn ChildLayout,
    ) -> Child<'a> {
        Child { tree, id, layout }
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

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_, Self::ChildData>)
    -> impl Widget<V = Self>;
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

    /// Update this widget and declare every child, even when returning empty flags.
    /// Report LAYOUT for changes affecting measurement/child layout, RENDER for changes to
    /// this widget's drawing, or LAYOUT | RENDER for both. Descendant layout caches are retained until
    /// their own update or Constraints/Bounds keys require work.
    fn update<'a>(
        &mut self,
        view: &'a Self::V,
        ctx: &mut DeclContext<'a, '_, <Self::V as View>::ChildData>,
    ) -> UpdateResult;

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
    /// this call, including repeated or cached measurements. Placing children during
    /// measurement also makes this work sensitive to window metric changes, since a subsequent
    /// layout can choose a different placement order.
    fn measure(
        &self,
        constraints: Constraints,
        children: Children<'_, <Self::V as View>::ChildData>,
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

bitflags::bitflags! {
    /// Independent invalidation requests for this widget. Empty means no change.
    /// Child structure and descendant layout changes are detected separately by the framework.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    #[must_use]
    pub struct UpdateResult: u8 {
        /// Invalidate measurement and child layout on this widget and its ancestors.
        /// Does not invalidate drawing when the widget's own Bounds stay unchanged.
        const LAYOUT = 1 << 0;
        /// Invalidate this widget's local drawing without invalidating measurement/layout.
        const RENDER = 1 << 1;
    }
}

/// When a widget next wants to be polled.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum NextPoll {
    #[default]
    Wait,
    Poll,
    WaitUntil(Instant),
}

impl NextPoll {
    /// Combine independent wake requests. `Poll` takes precedence over waiting,
    /// `Wait` leaves the other request unchanged, and deadlines use the earlier time.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Poll, _) | (_, Self::Poll) => Self::Poll,
            (Self::Wait, next) | (next, Self::Wait) => next,
            (Self::WaitUntil(a), Self::WaitUntil(b)) => Self::WaitUntil(a.min(b)),
        }
    }

    pub fn is_due(self, now: Instant) -> bool {
        match self {
            Self::Wait => false,
            Self::Poll => true,
            Self::WaitUntil(deadline) => deadline <= now,
        }
    }
}

/// This widget's participation in its parent's layout. An inactive ancestor can still
/// hide an active descendant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetPhase {
    /// Mounted and polled, but not yet included in layout, drawing, or hit testing.
    PendingEnter,
    /// Declared and participating in the tree.
    Active,
    /// No longer declared. Still included in layout and drawing, but not in hit testing.
    Exiting,
}

impl WidgetPhase {
    /// Whether this widget participates in parent layout and rendering.
    pub fn is_participating(self) -> bool {
        !matches!(self, Self::PendingEnter)
    }

    /// Whether this widget accepts pointer hit-testing.
    pub fn accepts_input(self) -> bool {
        matches!(self, Self::Active)
    }

    /// Enter or finish exiting on this poll; while active, request no work.
    pub fn default_lifecycle(self) -> Lifecycle {
        match self {
            Self::PendingEnter => Lifecycle::Enter {
                update: UpdateResult::empty(),
                next_poll: NextPoll::Wait,
            },
            Self::Active => Lifecycle::default(),
            Self::Exiting => Lifecycle::FinishExit,
        }
    }
}

/// Tree state observed after polling this widget's children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollInfo {
    pub phase: WidgetPhase,
    /// A direct child joined, left, or changed position in the active child list since
    /// mounting or the previous poll. Multiple changes are reported once. Descendant
    /// cache changes and updates to a child's properties alone do not set this flag.
    pub active_children_changed: bool,
}

/// This widget's requested action. Only the cache and timing requests are aggregated;
/// entry and exit apply to this node alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum Lifecycle {
    /// Keep the current phase. In particular, `NextPoll::Wait` does not remove a widget.
    Keep {
        update: UpdateResult,
        next_poll: NextPoll,
    },
    /// Join the active children. The tree handles relayout. In any other phase
    /// this behaves like `Keep` with the same work.
    Enter {
        update: UpdateResult,
        next_poll: NextPoll,
    },
    /// Release this subtree, including its wake requests. In any phase other than
    /// `Exiting`, this has no effect.
    FinishExit,
}

impl Default for Lifecycle {
    fn default() -> Self {
        Self::Keep {
            update: UpdateResult::empty(),
            next_poll: NextPoll::Wait,
        }
    }
}

/// Controls how pointer hit-testing evaluates a widget and its descendants.
///
/// Target resolution uses `HitPolicy` together with [`Widget::is_inside`] to select one
/// target node before event dispatch. Once a target is chosen, [`Widget::preview_input`]
/// and [`Widget::input`] still traverse every ancestor along the root-to-target path,
/// regardless of an ancestor's `HitPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitPolicy {
    clip_children: bool,
    hit_self: bool,
}

impl HitPolicy {
    /// Do not clip descendants and do not hit this widget itself.
    ///
    /// Descendants are still hit-tested, and events targeting a descendant still bubble
    /// through this widget.
    pub const PASSTHROUGH: Self = Self::new(false, false);

    /// Do not clip descendants; hit this widget itself when no descendant is hit and
    /// [`Widget::is_inside`] returns `true`.
    pub const OPAQUE: Self = Self::new(false, true);

    /// Clip descendants to [`Widget::is_inside`], and do not hit this widget itself.
    pub const CLIP_PASSTHROUGH: Self = Self::new(true, false);

    /// Clip descendants to [`Widget::is_inside`], and hit this widget itself when no
    /// descendant is hit and [`Widget::is_inside`] returns `true`.
    pub const CLIP_OPAQUE: Self = Self::new(true, true);

    /// Construct a policy from its child-clipping and self-hit flags.
    #[must_use]
    pub const fn new(clip_children: bool, hit_self: bool) -> Self {
        Self {
            clip_children,
            hit_self,
        }
    }

    /// Whether descendants are skipped when [`Widget::is_inside`] returns `false`.
    #[must_use]
    pub const fn clips_children(self) -> bool {
        self.clip_children
    }

    /// Whether this widget can be selected as the hit target when no descendant is hit.
    #[must_use]
    pub const fn hits_self(self) -> bool {
        self.hit_self
    }
}

impl Default for HitPolicy {
    fn default() -> Self {
        Self::PASSTHROUGH
    }
}

/// Controls whether a widget can receive keyboard focus and participate in Tab traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FocusPolicy {
    focusable: bool,
    tab_stop: bool,
}

impl FocusPolicy {
    /// Widget cannot receive focus and is skipped by Tab traversal.
    pub const NONE: Self = Self::new(false, false);

    /// Widget can receive focus (e.g. via pointer click or [`Context::request_focus`]),
    /// but is skipped by Tab traversal.
    pub const FOCUSABLE: Self = Self::new(true, false);

    /// Widget can receive focus and participates in Tab / Shift+Tab traversal.
    pub const TAB_STOP: Self = Self::new(true, true);

    /// Construct a policy from its focusability and Tab-stop flags.
    ///
    /// Enforces the invariant that any Tab stop is also focusable (`focusable || tab_stop`).
    #[must_use]
    pub const fn new(focusable: bool, tab_stop: bool) -> Self {
        Self {
            focusable: focusable || tab_stop,
            tab_stop,
        }
    }

    /// Whether this widget can receive keyboard focus.
    #[must_use]
    pub const fn is_focusable(self) -> bool {
        self.focusable
    }

    /// Whether this widget participates in Tab / Shift+Tab traversal.
    #[must_use]
    pub const fn is_tab_stop(self) -> bool {
        self.tab_stop
    }
}

impl Default for FocusPolicy {
    fn default() -> Self {
        Self::NONE
    }
}

/// Relationship of keyboard focus to a widget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FocusPresence {
    /// Neither this widget nor any descendant holds focus.
    #[default]
    None,
    /// A descendant of this widget holds focus, not this widget directly.
    Descendant,
    /// This widget itself holds focus directly.
    Direct,
}

impl FocusPresence {
    /// Returns `true` when this widget or any of its descendants holds focus.
    #[must_use]
    pub const fn is_within(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` only when this widget itself holds focus directly.
    #[must_use]
    pub const fn is_direct(self) -> bool {
        matches!(self, Self::Direct)
    }
}

/// What caused a widget's focus state to change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusReason {
    Pointer,
    Keyboard,
    Programmatic,
}

/// Widget-local caret/preedit rectangle reported by [`Widget::ime`] for OS candidate placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImeCursorArea {
    pub position: [f32; 2],
    pub size: [f32; 2],
}

/// Declarative IME configuration returned by [`Widget::ime`] for a focused widget.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImeConfig {
    pub cursor_area: Option<ImeCursorArea>,
}

/// Relationship of the pointer (or pressed active target) to a widget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointerPresence {
    /// Neither this widget nor any descendant is targeted.
    #[default]
    None,
    /// A descendant of this widget is targeted, not this widget directly.
    Descendant,
    /// This widget itself is the direct target.
    Direct,
}

impl PointerPresence {
    /// Returns `true` when this widget or any of its descendants is targeted.
    #[must_use]
    pub const fn is_within(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` only when this widget itself is the direct target.
    #[must_use]
    pub const fn is_direct(self) -> bool {
        matches!(self, Self::Direct)
    }
}

/// Framework-synthesized state transition delivered to [`Widget::notify`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetEvent {
    /// This widget's hover presence changed.
    HoverChanged(PointerPresence),
    /// This widget's active (pointer-pressed) presence changed.
    ActiveChanged(PointerPresence),
    /// This widget's keyboard focus presence changed.
    FocusChanged {
        presence: FocusPresence,
        reason: FocusReason,
    },
    /// A previously held [`PointerCapture`] was forcibly revoked.
    CaptureLost,
}

/// Per-event pointer capture lease returned in [`InputResult::capture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointerCapture {
    /// Do not hold pointer capture (releases any existing lease held by this widget).
    #[default]
    None,
    /// Exclusively route subsequent pointer move and click events directly to this widget,
    /// suppressing normal hit-testing and hover updates for other widgets.
    Exclusive,
    /// Receive subsequent pointer move and click events even outside this widget's bounds
    /// while allowing normal hit-testing and hover updates for other widgets.
    Shared,
}

/// Whether the current event should reach further widgets or the next dispatch phase.
/// This does not capture future pointer events or affect cache invalidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputPropagation {
    Continue,
    Stop,
}

/// Local state changes, event propagation, and pointer capture lease are independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct InputResult {
    pub update: UpdateResult,
    pub propagation: InputPropagation,
    pub capture: PointerCapture,
}

impl Default for InputResult {
    fn default() -> Self {
        Self {
            update: UpdateResult::empty(),
            propagation: InputPropagation::Continue,
            capture: PointerCapture::None,
        }
    }
}

/// Own content is painted before children. Siblings paint in ascending z-index,
/// with ties following the parent's child order.
#[derive(Clone, Default)]
pub struct Draw {
    pub color: SmallVec<[Color; COLOR_SMALLVEC]>,
    /// Coverage applied to this widget's colors and its entire descendant subtree.
    /// Nested coverage multiplies. This is a visual mask, not a pointer hit-test shape.
    pub mask: Option<Mask>,
}

#[derive(Clone)]
pub struct Color {
    pub mesh: render_interface::MeshSource,
    pub texture: render_interface::TextureSource,
    /// Object-local -> widget-local; ancestors' placement is composed during Scene assembly.
    pub transform: Matrix4<f32>,
    pub opacity: f32,
    /// Coverage applied only to this Color, composed under any enclosing [`Draw::mask`].
    /// `mask.transform` is mask-local -> widget-local, matching [`Draw::mask`].
    pub mask: Option<Mask>,
    /// Whether `texture` reads the phase-start snapshot.
    /// Scene assembly opens a new `Phase` before this Color (when the current phase is non-empty)
    /// and assigns a fresh `TextureId` on each Scene build while retaining this widget's `Draw` cache.
    pub reads_backdrop: bool,
}

#[derive(Clone)]
pub struct Mask {
    pub mesh: render_interface::MeshSource,
    pub mask: render_interface::MaskSource,
    /// Mask-local -> widget-local. Parent masks contribute coverage, not another transform.
    pub transform: Matrix4<f32>,
}
