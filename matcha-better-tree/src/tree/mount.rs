//! Type erasure between typed View/Widget declarations and arena nodes.

use std::any::{Any, TypeId};

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::window::CursorIcon;

use super::Tree;
use super::node::{NodeKind, UiKey};
use super::reconcile::host::ReconcileCtx;
use super::reconcile::{Candidate, DeclContext};
use crate::arena::Id as NodeId;
use crate::context::{BuildContext, Context};
use crate::metrics::{Bounds, Constraints, Measured};
use crate::pass::layout::ChildGeometry;
use crate::provide::ProvidedValue;
use crate::widget::MouseRay;
use crate::widget::{
    Children, Dirty, Draw, FocusHandle, FocusPolicy, FocusScope, HitPolicy, ImeConfig, InputEffect,
    LayoutEffect, MeasureChildren, PollEffect, PollInfo, View, Widget, WidgetEvent, WidgetPhase,
};

pub struct ChildLink<P> {
    pub node: NodeId,
    pub data: P,
    pub z_index: i32,
}

struct Mounted<W: Widget> {
    widget: W,
    children: Vec<ChildLink<<W::V as View>::ChildData>>,
    // Indices into children in ascending z-order. Empty when declaration order already matches.
    z_order: Vec<usize>,
}

impl<W: Widget> Mounted<W> {
    fn refresh_z_order(&mut self) {
        self.z_order.clear();
        if !self.children.is_sorted_by_key(|child| child.z_index) {
            self.z_order.extend(0..self.children.len());
            self.z_order
                .sort_unstable_by_key(|&index| (self.children[index].z_index, index));
        }
    }
}

pub struct BuiltBody {
    pub(super) kind: NodeKind,
    pub(super) phase: WidgetPhase,
    pub(super) body: Box<dyn AnyWidget>,
}

pub trait AnyView: Any {
    fn label(&self) -> Option<&str>;
    fn ui_key(&self) -> UiKey;
    fn build_body(
        &self,
        tree: &mut Tree,
        id: NodeId,
        old_children: Vec<Candidate>,
        rec: &mut ReconcileCtx<'_>,
    ) -> BuiltBody;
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

    fn build_body(
        &self,
        tree: &mut Tree,
        id: NodeId,
        old_children: Vec<Candidate>,
        rec: &mut ReconcileCtx<'_>,
    ) -> BuiltBody {
        let mut phase = WidgetPhase::Active;
        let initial_phase = rec.can_poll().then_some(&mut phase);
        let widget = self.build(&mut BuildContext::new(rec.node_context(id), initial_phase));
        let mut declaration = DeclContext::from_view(self, id, old_children);
        let kind = declaration.node_kind();
        let provided = declaration.take_provided();
        let children = if let Some(ref value) = provided {
            let mut child_rec = rec.with_provided(value.clone());
            declaration.build_children(tree, &mut child_rec)
        } else {
            declaration.build_children(tree, rec)
        };
        let mut mounted = Mounted {
            widget,
            children,
            z_order: Vec::new(),
        };
        mounted.refresh_z_order();
        let body: Box<dyn AnyWidget> = match provided {
            Some(provided) => Box::new(MountedProvided {
                inner: mounted,
                provided,
            }),
            None => Box::new(mounted),
        };
        BuiltBody { kind, phase, body }
    }
}

pub trait AnyWidget: utils::MaybeSendSync {
    fn provided_value(&self) -> Option<ProvidedValue> {
        None
    }
    fn child_count(&self) -> usize;
    fn child_id(&self, index: usize) -> NodeId;
    fn child_id_at_z_order_index(&self, index: usize) -> NodeId;
    fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool);
    fn try_update(
        &mut self,
        view: &dyn AnyView,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> Option<Dirty>;
    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect;
    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect;
    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty;
    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> PollEffect;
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
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> Measured;
    fn layout(
        &mut self,
        bounds: Bounds,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> LayoutEffect;
    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw;
}

impl dyn AnyWidget + '_ {
    pub fn child_ids(&self) -> impl ExactSizeIterator<Item = NodeId> + DoubleEndedIterator {
        (0..self.child_count()).map(|index| self.child_id(index))
    }
}

impl<W: Widget> AnyWidget for Mounted<W> {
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

    fn try_update(
        &mut self,
        view: &dyn AnyView,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> Option<Dirty> {
        let view = (view as &dyn Any).downcast_ref::<W::V>()?;
        let old_children = tree.child_candidates(self);
        let mut result = self.widget.update(view, &mut rec.node_context(id));
        let declaration = DeclContext::from_view(view, id, old_children);
        if declaration.update_children(tree, rec, &mut self.children) {
            result |= Dirty::LAYOUT;
        }
        self.refresh_z_order();
        Some(result)
    }

    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect {
        self.widget.preview_input(bounds, event, ctx)
    }

    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        self.widget.input(bounds, event, ctx)
    }

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
        self.widget.notify(event, ctx)
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> PollEffect {
        self.widget.poll(info, ctx)
    }

    fn hit_policy(&self) -> HitPolicy {
        self.widget.hit_policy()
    }

    fn focus_policy(&self) -> FocusPolicy {
        self.widget.focus_policy()
    }

    fn focus_scope(&self) -> FocusScope {
        self.widget.focus_scope()
    }

    fn focus_handle(&self) -> Option<FocusHandle> {
        self.widget.focus_handle()
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<CursorIcon> {
        self.widget.cursor(bounds, ray, ctx)
    }

    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<ImeConfig> {
        self.widget.ime(bounds, ctx)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> bool {
        self.widget.hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> Measured {
        self.widget.measure(
            constraints,
            MeasureChildren::new(&self.children, tree, layout),
            ctx,
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> LayoutEffect {
        self.widget
            .layout(bounds, Children::new(&self.children, tree, layout), ctx)
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw {
        self.widget.render(bounds, ctx)
    }
}

/// Retained body for a [`Provide`](crate::provide::Provide) node.
///
/// Kept as a separate `AnyWidget` wrapper so non-`Provide` nodes pay zero memory overhead
/// while `MountedProvided` remains the single source of truth for the retained value.
struct MountedProvided<W: Widget> {
    inner: Mounted<W>,
    provided: ProvidedValue,
}

impl<W: Widget> AnyWidget for MountedProvided<W> {
    fn provided_value(&self) -> Option<ProvidedValue> {
        Some(self.provided.clone())
    }

    fn child_count(&self) -> usize {
        self.inner.child_count()
    }

    fn child_id(&self, index: usize) -> NodeId {
        self.inner.child_id(index)
    }

    fn child_id_at_z_order_index(&self, index: usize) -> NodeId {
        self.inner.child_id_at_z_order_index(index)
    }

    fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool) {
        self.inner.retain_children(keep);
    }

    fn try_update(
        &mut self,
        view: &dyn AnyView,
        tree: &mut Tree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> Option<Dirty> {
        let view = (view as &dyn Any).downcast_ref::<W::V>()?;
        let old_children = tree.child_candidates(&self.inner);
        let mut result = self.inner.widget.update(view, &mut rec.node_context(id));
        let mut declaration = DeclContext::from_view(view, id, old_children);
        if let Some(new_provided) = declaration.take_provided()
            && !self.provided.same_value(&new_provided)
        {
            self.provided = new_provided;
        }
        let mut child_rec = rec.with_provided(self.provided.clone());
        if declaration.update_children(tree, &mut child_rec, &mut self.inner.children) {
            result |= Dirty::LAYOUT;
        }
        self.inner.refresh_z_order();
        Some(result)
    }

    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect {
        self.inner.preview_input(bounds, event, ctx)
    }

    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        self.inner.input(bounds, event, ctx)
    }

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
        self.inner.notify(event, ctx)
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> PollEffect {
        self.inner.poll(info, ctx)
    }

    fn hit_policy(&self) -> HitPolicy {
        self.inner.hit_policy()
    }

    fn focus_policy(&self) -> FocusPolicy {
        self.inner.focus_policy()
    }

    fn focus_scope(&self) -> FocusScope {
        self.inner.focus_scope()
    }

    fn focus_handle(&self) -> Option<FocusHandle> {
        self.inner.focus_handle()
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<CursorIcon> {
        self.inner.cursor(bounds, ray, ctx)
    }

    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<ImeConfig> {
        self.inner.ime(bounds, ctx)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> bool {
        self.inner.hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> Measured {
        self.inner.measure(constraints, tree, layout, ctx)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        tree: &mut Tree,
        layout: &mut ChildGeometry,
        ctx: &mut Context,
    ) -> LayoutEffect {
        self.inner.layout(bounds, tree, layout, ctx)
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw {
        self.inner.render(bounds, ctx)
    }
}
