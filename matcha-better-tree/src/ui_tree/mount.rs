//! Type erasure between typed View/Widget declarations and arena nodes.

use std::any::{Any, TypeId};

use matcha_window::event::device_event::DeviceEvent;

use super::context::Context;
use super::layout::{ChildGeometry, Children};
use super::node::{NodeKind, UiKey, UiNode};
use super::reconcile::{Candidate, Declaration, ReconcileCtx};
use super::widget::{
    Draw, InputResult, Lifecycle, PollInfo, UpdateResult, View, Widget, WidgetPhase,
};
use super::{NodeId, UiTree};
use crate::metrics::{Bounds, Constraints, Point};

#[derive(PartialEq)]
pub(super) struct ChildLink<P> {
    pub node: NodeId,
    pub data: P,
}

pub(super) struct Mounted<W: Widget> {
    widget: W,
    children: Vec<ChildLink<<W::V as View>::ChildData>>,
}

pub(super) trait AnyView: Any {
    fn label(&self) -> Option<&str>;
    fn ui_key(&self) -> UiKey;
    fn build_node(
        &self,
        tree: &mut UiTree,
        parent: Option<NodeId>,
        id: NodeId,
        old_children: Vec<Candidate>,
        rec: &mut ReconcileCtx<'_>,
    ) -> UiNode;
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

    fn build_node(
        &self,
        tree: &mut UiTree,
        parent: Option<NodeId>,
        id: NodeId,
        old_children: Vec<Candidate>,
        rec: &mut ReconcileCtx<'_>,
    ) -> UiNode {
        let label = View::label(self).map(str::to_owned);
        let key = self.ui_key();
        let mut declaration =
            Declaration::new(id, old_children, Some(WidgetPhase::Active), rec.can_poll());
        let widget = {
            let env = rec.env();
            let (platform, services) = rec.host().context_parts();
            let mut ctx = Context::new(env, platform, services);
            self.build(&mut declaration.context(&mut ctx))
        };
        let phase = declaration
            .initial_phase()
            .expect("build supplies initial phase");
        let kind = if declaration.is_window() {
            NodeKind::Window
        } else {
            NodeKind::Widget
        };
        let mut children = Vec::new();
        declaration.finish(tree, rec, &mut children);
        UiNode::new(
            label,
            key,
            parent,
            kind,
            phase,
            Box::new(Mounted { widget, children }),
        )
    }
}

pub(super) trait AnyWidget: utils::MaybeSendSync {
    fn child_count(&self) -> usize;
    fn child_id(&self, index: usize) -> NodeId;
    fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool);
    fn try_update(
        &mut self,
        view: &dyn AnyView,
        tree: &mut UiTree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> Option<UpdateResult>;
    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputResult;
    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputResult;
    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> Lifecycle;
    fn is_inside(&self, b: Bounds, p: Point, ctx: &mut Context) -> bool;
    fn measure(
        &self,
        constraints: Constraints,
        tree: &mut UiTree,
        ctx: &mut Context,
    ) -> (Bounds, ChildGeometry);
    fn layout(&self, bounds: Bounds, tree: &mut UiTree, ctx: &mut Context) -> ChildGeometry;
    fn uses_backdrop(&self) -> bool;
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

    fn retain_children(&mut self, keep: &mut dyn FnMut(NodeId) -> bool) {
        self.children.retain(|link| keep(link.node));
    }

    fn try_update(
        &mut self,
        view: &dyn AnyView,
        tree: &mut UiTree,
        id: NodeId,
        rec: &mut ReconcileCtx<'_>,
    ) -> Option<UpdateResult> {
        let view = (view as &dyn Any).downcast_ref::<W::V>()?;
        let old_children = tree.child_candidates(self);
        let mut declaration = Declaration::new(id, old_children, None, rec.can_poll());
        let mut result = {
            let env = rec.env();
            let (platform, services) = rec.host().context_parts();
            let mut ctx = Context::new(env, platform, services);
            self.widget.update(view, &mut declaration.context(&mut ctx))
        };
        if declaration.finish(tree, rec, &mut self.children) {
            result |= UpdateResult::LAYOUT;
        }
        Some(result)
    }

    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputResult {
        self.widget.preview_input(bounds, event, ctx)
    }

    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputResult {
        self.widget.input(bounds, event, ctx)
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> Lifecycle {
        self.widget.poll(info, ctx)
    }

    fn is_inside(&self, b: Bounds, p: Point, ctx: &mut Context) -> bool {
        self.widget.is_inside(b, p, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        tree: &mut UiTree,
        ctx: &mut Context,
    ) -> (Bounds, ChildGeometry) {
        let mut geometry = ChildGeometry::default();
        let bounds = self.widget.measure(
            constraints,
            Children::new(&self.children, tree, &mut geometry),
            ctx,
        );
        (bounds, geometry)
    }

    fn layout(&self, bounds: Bounds, tree: &mut UiTree, ctx: &mut Context) -> ChildGeometry {
        let mut geometry = ChildGeometry::default();
        self.widget.layout(
            bounds,
            Children::new(&self.children, tree, &mut geometry),
            ctx,
        );
        geometry
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw {
        self.widget.render(bounds, ctx)
    }

    fn uses_backdrop(&self) -> bool {
        self.widget.uses_backdrop()
    }
}
