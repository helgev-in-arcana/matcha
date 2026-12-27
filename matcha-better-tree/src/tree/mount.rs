//! Type erasure between typed View/Widget declarations and arena nodes.

use std::any::{Any, TypeId};

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::window::CursorIcon;

use super::Tree;
use super::node::{NodeKind, UiKey, UiNode};
use super::reconcile::host::ReconcileCtx;
use super::reconcile::{Candidate, DeclContext};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured};
use crate::pass::layout::ChildGeometry;
use crate::provide::ProvidedValue;
use crate::widget::MouseRay;
use crate::widget::{
    AppLifecycle, Children, Dirty, Draw, FocusHandle, FocusPolicy, FocusScope, HitPolicy,
    ImeConfig, InputEffect, LayoutEffect, MeasureChildren, PollEffect, View, Widget, WidgetEvent,
    WidgetPhase,
};

pub struct ChildLink<P> {
    pub node: NodeId,
    pub data: P,
    pub z_index: i32,
}

pub(crate) struct Branch<P> {
    // Only Provide nodes allocate storage for an inherited value.
    provided: Option<Box<ProvidedValue>>,
    children: Vec<ChildLink<P>>,
    // Indices into children in ascending z-order. Empty when declaration order already matches.
    z_order: Vec<usize>,
}

impl<P> Default for Branch<P> {
    fn default() -> Self {
        Self {
            provided: None,
            children: Vec::new(),
            z_order: Vec::new(),
        }
    }
}

impl<P> Branch<P> {
    fn provided_value(&self) -> Option<ProvidedValue> {
        self.provided.as_deref().cloned()
    }

    fn child_count(&self) -> usize {
        self.children.len()
    }

    fn child_id(&self, index: usize) -> NodeId {
        self.children[index].node
    }

    fn child_id_at_z_order_index(&self, index: usize) -> NodeId {
        let slot = self.z_order.get(index).copied().unwrap_or(index);
        self.children[slot].node
    }

    fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool) {
        let previous_len = self.children.len();
        self.children.retain(|link| keep(link.node));
        if self.children.len() != previous_len && !self.z_order.is_empty() {
            self.refresh_z_order();
        }
    }

    fn refresh_z_order(&mut self) {
        self.z_order.clear();
        if !self.children.is_sorted_by_key(|child| child.z_index) {
            self.z_order.extend(0..self.children.len());
            self.z_order
                .sort_unstable_by_key(|&index| (self.children[index].z_index, index));
        }
    }
}

pub(crate) trait AnyBranch: Any + utils::MaybeSendSync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn provided_value(&self) -> Option<ProvidedValue>;
    fn child_count(&self) -> usize;
    fn child_id(&self, index: usize) -> NodeId;
    fn child_id_at_z_order_index(&self, index: usize) -> NodeId;
    fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool);
}

impl<P: utils::MaybeSendSync + 'static> AnyBranch for Branch<P> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn provided_value(&self) -> Option<ProvidedValue> {
        Branch::provided_value(self)
    }

    fn child_count(&self) -> usize {
        Branch::child_count(self)
    }

    fn child_id(&self, index: usize) -> NodeId {
        Branch::child_id(self, index)
    }

    fn child_id_at_z_order_index(&self, index: usize) -> NodeId {
        Branch::child_id_at_z_order_index(self, index)
    }

    fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool) {
        Branch::retain_children(self, keep);
    }
}

/// Inline storage for the common `ChildData = ()` case and boxed storage for typed child data.
pub(crate) enum BranchStorage {
    Unit(Branch<()>),
    Typed(Box<dyn AnyBranch>),
}

impl BranchStorage {
    fn from_branch<P: utils::MaybeSendSync + 'static>(branch: Branch<P>) -> Self {
        let mut slot = Some(branch);
        if let Some(unit) = (&mut slot as &mut dyn Any).downcast_mut::<Option<Branch<()>>>() {
            Self::Unit(unit.take().expect("slot initialized with branch"))
        } else {
            Self::Typed(Box::new(slot.take().expect("slot initialized with branch")))
        }
    }

    fn downcast_ref<P: utils::MaybeSendSync + 'static>(&self) -> &Branch<P> {
        let any: &dyn Any = match self {
            Self::Unit(branch) => branch,
            Self::Typed(branch) => branch.as_any(),
        };
        any.downcast_ref::<Branch<P>>()
            .expect("branch ChildData type must match mounted widget")
    }

    fn downcast_mut<P: utils::MaybeSendSync + 'static>(&mut self) -> &mut Branch<P> {
        let any: &mut dyn Any = match self {
            Self::Unit(branch) => branch,
            Self::Typed(branch) => branch.as_any_mut(),
        };
        any.downcast_mut::<Branch<P>>()
            .expect("branch ChildData type must match mounted widget")
    }

    pub fn provided_value(&self) -> Option<ProvidedValue> {
        match self {
            Self::Unit(branch) => branch.provided_value(),
            Self::Typed(branch) => branch.provided_value(),
        }
    }

    pub fn child_count(&self) -> usize {
        match self {
            Self::Unit(branch) => branch.child_count(),
            Self::Typed(branch) => branch.child_count(),
        }
    }

    pub fn child_id(&self, index: usize) -> NodeId {
        match self {
            Self::Unit(branch) => branch.child_id(index),
            Self::Typed(branch) => branch.child_id(index),
        }
    }

    pub fn child_id_at_z_order_index(&self, index: usize) -> NodeId {
        match self {
            Self::Unit(branch) => branch.child_id_at_z_order_index(index),
            Self::Typed(branch) => branch.child_id_at_z_order_index(index),
        }
    }

    pub fn child_ids(&self) -> impl ExactSizeIterator<Item = NodeId> + DoubleEndedIterator + '_ {
        (0..self.child_count()).map(|index| self.child_id(index))
    }

    pub fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool) {
        match self {
            Self::Unit(branch) => branch.retain_children(keep),
            Self::Typed(branch) => branch.retain_children(keep),
        }
    }
}

/// Mounted widget paired with its child-link storage inside a `UiNode`.
pub(crate) struct NodeBody {
    widget: Box<dyn AnyWidget>,
    branch: BranchStorage,
}

impl NodeBody {
    fn new(widget: Box<dyn AnyWidget>, branch: BranchStorage) -> Self {
        Self { widget, branch }
    }

    pub fn widget(&self) -> &dyn AnyWidget {
        self.widget.as_ref()
    }

    pub fn widget_mut(&mut self) -> &mut dyn AnyWidget {
        self.widget.as_mut()
    }

    pub fn branch(&self) -> &BranchStorage {
        &self.branch
    }

    pub fn branch_mut(&mut self) -> &mut BranchStorage {
        &mut self.branch
    }

    pub fn try_update(
        mut self,
        view: &dyn AnyView,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> (Self, Option<BodyUpdate>) {
        let (widget, update) = self
            .widget
            .try_update(view, &mut self.branch, tree, id, rec);
        self.widget = widget;
        (self, update)
    }

    pub fn poll(
        &mut self,
        phase: WidgetPhase,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> (PollEffect, BodyUpdate) {
        self.widget.poll(phase, &mut self.branch, tree, id, rec)
    }

    pub fn measure(
        &self,
        constraints: Constraints,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> Measured {
        self.widget
            .measure(constraints, &self.branch, tree, layout, ctx)
    }

    pub fn layout(
        &mut self,
        bounds: Bounds,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> LayoutEffect {
        self.widget.layout(bounds, &self.branch, tree, layout, ctx)
    }
}

// Keep arena and reconciliation details behind the type-erased view boundary.
pub struct Mount<'a, 'host> {
    pub(super) tree: &'a mut Tree,
    pub(super) id: NodeId,
    pub(super) old_children: Vec<Candidate>,
    pub(super) rec: &'a mut ReconcileCtx<'host>,
}

pub struct BuiltBody {
    pub(super) kind: NodeKind,
    pub(super) phase: WidgetPhase,
    pub(super) body: NodeBody,
}

#[derive(Default)]
pub(crate) struct BodyUpdate {
    pub dirty: Dirty,
    pub subtree_dirty: Dirty,
    pub changed_provider: Option<TypeId>,
}

/// The part of a child's update visible to its parent. Drawing stays local,
/// while a detached layer reports work without changing the parent's layout.
#[derive(Default)]
pub(crate) struct ChildChanges {
    pub parent_layout: bool,
    pub subtree_dirty: Dirty,
}

impl BodyUpdate {
    pub fn include_child(&mut self, changes: ChildChanges) {
        if changes.parent_layout {
            self.dirty |= Dirty::LAYOUT;
        }
        self.subtree_dirty |= changes.subtree_dirty;
    }

    pub fn finish(self, node: &mut UiNode) -> ChildChanges {
        node.caches_mut().invalidate(self.dirty);
        if !node.is_participating() || node.is_window() {
            return ChildChanges::default();
        }
        ChildChanges {
            parent_layout: self.dirty.contains(Dirty::LAYOUT) && !node.is_detached_layer(),
            subtree_dirty: self.dirty | self.subtree_dirty,
        }
    }
}

pub trait AnyView: Any + utils::MaybeSendSync {
    fn label(&self) -> Option<&str>;
    fn ui_key(&self) -> UiKey;
    fn build_body(&self, mount: Mount<'_, '_>) -> BuiltBody;
}

impl<V: View> AnyView for V {
    fn label(&self) -> Option<&str> {
        View::label(self)
    }

    fn ui_key(&self) -> UiKey {
        match View::key(self) {
            Some(key) => UiKey::Key(key),
            None => UiKey::Type(TypeId::of::<V>()),
        }
    }

    fn build_body(&self, mut mount: Mount<'_, '_>) -> BuiltBody {
        let mut kind = NodeKind::Widget;
        let phase = if self.starts_inactive() && mount.rec.allow_transitions() {
            WidgetPhase::PendingEnter
        } else {
            WidgetPhase::Active
        };
        let mut branch = Branch::<V::ChildData>::default();
        // A new mount starts with empty caches.
        let (widget, _) = self.apply(
            None,
            TreeContext {
                tree: mount.tree,
                id: mount.id,
                rec: mount.rec.reborrow(),
                branch: &mut branch,
                target: Target::New {
                    kind: &mut kind,
                    candidates: &mut mount.old_children,
                },
            },
        );

        // A replacement that omitted its declaration cannot keep the old parent's links.
        if !mount.old_children.is_empty() {
            DeclContext::<V::ChildData>::new(mount.id, mount.old_children)
                .build_children(mount.tree, mount.rec);
        }
        BuiltBody {
            kind,
            phase,
            body: NodeBody::new(widget, BranchStorage::from_branch(branch)),
        }
    }
}

enum Target<'a> {
    New {
        kind: &'a mut NodeKind,
        candidates: &'a mut Vec<Candidate>,
    },
    Existing(&'a mut BodyUpdate),
}

/// Services and child declaration for one [`View::apply`] or [`Widget::poll`] call.
pub struct TreeContext<'a, P = ()> {
    tree: &'a mut Tree,
    id: NodeId,
    rec: ReconcileCtx<'a>,
    branch: &'a mut Branch<P>,
    target: Target<'a>,
}

impl TreeContext<'_, ()> {
    pub(crate) fn window(mut self, spec: &crate::window::config::WindowSpec) {
        if let Target::New { kind, candidates } = self.target {
            *kind = NodeKind::Window;
            // Keep replacement candidates reachable until the first frame. They
            // carry no window-specific layout properties and cannot exit here.
            self.branch.children = candidates
                .drain(..)
                .rev()
                .map(|old| ChildLink {
                    node: old.node,
                    data: (),
                    z_index: 0,
                })
                .collect();
        }
        self.rec.host().declare_window(self.id, spec);
    }
}

impl<P> TreeContext<'_, P> {
    /// Access services in the current node's scope.
    pub fn context(&mut self) -> Context<'_> {
        self.rec.node_context(self.id)
    }
}

impl<P: PartialEq> TreeContext<'_, P> {
    /// Reconcile the full list before returning. Local views may be borrowed for
    /// the call. An empty declaration retires existing children. Skipping this
    /// call preserves them. Consuming the context allows at most one declaration.
    pub fn children<'v>(mut self, declare: impl FnOnce(&mut DeclContext<'v, P>)) {
        let branch = self.branch;
        let candidates = match &mut self.target {
            Target::New { candidates, .. } => std::mem::take(*candidates),
            Target::Existing(_) => self
                .tree
                .child_candidates(branch.children.iter().map(|link| link.node)),
        };
        let mut decl = DeclContext::new(self.id, candidates);
        declare(&mut decl);

        match self.target {
            Target::New { kind, .. } => {
                *kind = decl.node_kind();
                branch.provided = decl.take_provided().map(Box::new);
                if let Some(value) = branch.provided.as_deref() {
                    self.rec.provide(value.clone());
                }
                branch.children = decl.build_children(self.tree, &mut self.rec);
            }
            Target::Existing(update) => {
                // Retiring children still need the mounted scope.
                if let Some(current) = branch.provided.as_deref_mut() {
                    if let Some(next) = decl.take_provided()
                        && !current.same_value(&next)
                    {
                        update.changed_provider = Some(next.type_id());
                        *current = next;
                    }
                    self.rec.provide(current.clone());
                }
                decl.update_children(self.tree, &mut self.rec, &mut branch.children, update);
            }
        }
        branch.refresh_z_order();
    }
}

pub(crate) trait AnyWidget: utils::MaybeSendSync {
    fn try_update(
        self: Box<Self>,
        view: &dyn AnyView,
        branch: &mut BranchStorage,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> (Box<dyn AnyWidget>, Option<BodyUpdate>);
    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect;
    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect;
    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty;
    fn lifecycle(&mut self, event: AppLifecycle, ctx: &mut Context);
    fn poll(
        &mut self,
        phase: WidgetPhase,
        branch: &mut BranchStorage,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> (PollEffect, BodyUpdate);
    fn hit_policy(&self) -> HitPolicy;
    fn focus_policy(&self) -> FocusPolicy;
    fn focus_scope(&self) -> FocusScope;
    fn focus_handle(&self) -> Option<FocusHandle>;
    fn cursor(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<CursorIcon>;
    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<ImeConfig>;
    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> bool;
    fn measure(
        &self,
        constraints: Constraints,
        branch: &BranchStorage,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> Measured;
    fn layout(
        &mut self,
        bounds: Bounds,
        branch: &BranchStorage,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> LayoutEffect;
    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw;
}

impl<W: Widget> AnyWidget for W {
    fn try_update(
        self: Box<Self>,
        view: &dyn AnyView,
        branch: &mut BranchStorage,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> (Box<dyn AnyWidget>, Option<BodyUpdate>) {
        let Some(view) = (view as &dyn Any).downcast_ref::<W::V>() else {
            return (self, None);
        };
        let mut update = BodyUpdate::default();
        let (widget, dirty) = view.apply(
            Some(self),
            TreeContext {
                tree,
                id,
                rec: rec.reborrow(),
                branch: branch.downcast_mut::<<W::V as View>::ChildData>(),
                target: Target::Existing(&mut update),
            },
        );
        update.dirty |= dirty;
        (widget, Some(update))
    }

    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect {
        Widget::preview_input(self, bounds, event, ctx)
    }

    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        Widget::input(self, bounds, event, ctx)
    }

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
        Widget::notify(self, event, ctx)
    }

    fn lifecycle(&mut self, event: AppLifecycle, ctx: &mut Context) {
        Widget::lifecycle(self, event, ctx);
    }

    fn poll(
        &mut self,
        phase: WidgetPhase,
        branch: &mut BranchStorage,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> (PollEffect, BodyUpdate) {
        let mut update = BodyUpdate::default();
        let response = Widget::poll(
            self,
            phase,
            TreeContext {
                tree,
                id,
                rec: rec.reborrow(),
                branch: branch.downcast_mut::<<W::V as View>::ChildData>(),
                target: Target::Existing(&mut update),
            },
        );
        (response, update)
    }

    fn hit_policy(&self) -> HitPolicy {
        Widget::hit_policy(self)
    }

    fn focus_policy(&self) -> FocusPolicy {
        Widget::focus_policy(self)
    }

    fn focus_scope(&self) -> FocusScope {
        Widget::focus_scope(self)
    }

    fn focus_handle(&self) -> Option<FocusHandle> {
        Widget::focus_handle(self)
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<CursorIcon> {
        Widget::cursor(self, bounds, ray, ctx)
    }

    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<ImeConfig> {
        Widget::ime(self, bounds, ctx)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> bool {
        Widget::hit_test(self, bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        branch: &BranchStorage,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> Measured {
        let links = &branch.downcast_ref::<<W::V as View>::ChildData>().children;
        Widget::measure(
            self,
            constraints,
            MeasureChildren::new(links, tree, layout),
            ctx,
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        branch: &BranchStorage,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> LayoutEffect {
        let links = &branch.downcast_ref::<<W::V as View>::ChildData>().children;
        Widget::layout(self, bounds, Children::new(links, tree, layout), ctx)
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw {
        Widget::render(self, bounds, ctx)
    }
}
