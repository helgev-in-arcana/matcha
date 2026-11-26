//! Type erasure between typed View/Widget declarations and arena nodes.

use std::any::{Any, TypeId};

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::window::CursorIcon;

use super::Tree;
use super::node::{NodeKind, UiKey, UiNode};
use super::reconcile::host::ReconcileCtx;
use super::reconcile::{Candidate, Declaration};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured, Point};
use crate::sizing::Sizing;
use crate::widget::{
    ChildLayout, ChildLink, Children, Draw, FocusPolicy, HitPolicy, ImeConfig, InputResult,
    Lifecycle, PollInfo, UpdateResult, View, Widget, WidgetEvent, WidgetPhase,
};

struct Mounted<W: Widget> {
    widget: W,
    children: Vec<ChildLink<<W::V as View>::ChildData>>,
    // Indices into children in ascending z-order. Empty when declaration order already matches.
    z_order: Vec<usize>,
}

impl<W: Widget> Mounted<W> {
    fn finish_declaration(
        &mut self,
        declaration: Declaration<'_, <W::V as View>::ChildData>,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
    ) -> bool {
        let layout_changed = declaration.finish(tree, rec, &mut self.children);
        self.refresh_z_order();
        layout_changed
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

pub trait AnyView: Any {
    fn label(&self) -> Option<&str>;
    fn ui_key(&self) -> UiKey;
    fn build_node(
        &self,
        tree: &mut Tree,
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
        tree: &mut Tree,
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
            let mut ctx = rec.widget_context();
            let mut node_ctx = ctx.for_focus_node(id);
            self.build(&mut declaration.context(&mut node_ctx))
        };
        let phase = declaration
            .initial_phase()
            .expect("build supplies initial phase");
        let kind = if declaration.is_window() {
            NodeKind::Window
        } else {
            NodeKind::Widget
        };
        let mut mounted = Mounted {
            widget,
            children: Vec::new(),
            z_order: Vec::new(),
        };
        mounted.finish_declaration(declaration, tree, rec);
        UiNode::new(label, key, parent, kind, phase, Box::new(mounted))
    }
}

pub trait AnyWidget: utils::MaybeSendSync {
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
    ) -> Option<UpdateResult>;
    fn preview_input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputResult;
    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputResult;
    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> UpdateResult;
    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> Lifecycle;
    fn hit_policy(&self) -> HitPolicy;
    fn focus_policy(&self) -> FocusPolicy;
    fn cursor(&self, bounds: Bounds, point: Point, ctx: &mut Context) -> Option<CursorIcon>;
    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<ImeConfig>;
    fn is_inside(&self, b: Bounds, p: Point, ctx: &mut Context) -> bool;
    fn sizing(&self) -> Sizing;
    fn measure(
        &self,
        constraints: Constraints,
        tree: &mut Tree,
        layout: &mut dyn ChildLayout,
        ctx: &mut Context,
    ) -> Measured;
    fn layout(
        &self,
        bounds: Bounds,
        tree: &mut Tree,
        layout: &mut dyn ChildLayout,
        ctx: &mut Context,
    );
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
    ) -> Option<UpdateResult> {
        let view = (view as &dyn Any).downcast_ref::<W::V>()?;
        let old_children = tree.child_candidates(self);
        let mut declaration = Declaration::new(id, old_children, None, rec.can_poll());
        let mut result = {
            let mut ctx = rec.widget_context();
            let mut node_ctx = ctx.for_focus_node(id);
            self.widget
                .update(view, &mut declaration.context(&mut node_ctx))
        };
        if self.finish_declaration(declaration, tree, rec) {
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

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> UpdateResult {
        self.widget.notify(event, ctx)
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> Lifecycle {
        self.widget.poll(info, ctx)
    }

    fn hit_policy(&self) -> HitPolicy {
        self.widget.hit_policy()
    }

    fn focus_policy(&self) -> FocusPolicy {
        self.widget.focus_policy()
    }

    fn cursor(&self, bounds: Bounds, point: Point, ctx: &mut Context) -> Option<CursorIcon> {
        self.widget.cursor(bounds, point, ctx)
    }

    fn ime(&self, bounds: Bounds, ctx: &mut Context) -> Option<ImeConfig> {
        self.widget.ime(bounds, ctx)
    }

    fn is_inside(&self, b: Bounds, p: Point, ctx: &mut Context) -> bool {
        self.widget.is_inside(b, p, ctx)
    }

    fn sizing(&self) -> Sizing {
        self.widget.sizing()
    }

    fn measure(
        &self,
        constraints: Constraints,
        tree: &mut Tree,
        layout: &mut dyn ChildLayout,
        ctx: &mut Context,
    ) -> Measured {
        self.widget.measure(
            constraints,
            Children::new(&self.children, tree, layout),
            ctx,
        )
    }

    fn layout(
        &self,
        bounds: Bounds,
        tree: &mut Tree,
        layout: &mut dyn ChildLayout,
        ctx: &mut Context,
    ) {
        self.widget
            .layout(bounds, Children::new(&self.children, tree, layout), ctx);
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context) -> Draw {
        self.widget.render(bounds, ctx)
    }
}
