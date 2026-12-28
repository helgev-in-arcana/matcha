//! Retained arena-backed widget tree, subtree invalidation, and reconciliation.

pub(crate) mod caches;
pub(crate) mod mount;
pub(crate) mod node;
pub mod reconcile;

use std::any::TypeId;

use caches::InvalidatedCaches;
use matcha_window::window::WindowId;
use mount::{ChildLink, NodeBody};
use node::UiNode;
use reconcile::host::ReconcileHost;

use crate::arena::{Arena, Id as NodeId};
use crate::context::Context;
#[cfg(test)]
use crate::env::EnvMask;
use crate::env::FrameEnv;
use crate::metrics::Bounds;
use crate::provide::InheritedScope;
use crate::services::{PlatformState, SharedServices};
use crate::widget::{AppLifecycle, Dirty, WidgetEvent};

#[derive(Default)]
struct InheritedChanges {
    in_layout: InvalidatedCaches,
    in_layers: Dirty,
}

impl InheritedChanges {
    fn dirty(&self) -> Dirty {
        self.in_layout.update_result() | self.in_layers
    }
}

/// Owns a UI tree of retained widget nodes.
/// Widget callbacks that panic can leave reconciliation incomplete; discard the tree
/// after catching such a panic, as callbacks are not a transactional boundary.
pub(crate) struct Tree {
    nodes: Arena<UiNode>,
    root: Option<NodeId>,
}

impl Tree {
    pub fn new() -> Self {
        Self {
            nodes: Arena::new(),
            root: None,
        }
    }

    /// Immediately release selected CPU cache values without changing placement.
    /// Returned Scenes may still share their resources; GPU residency belongs to the renderer.
    pub fn clear_caches(&mut self, flags: Dirty) {
        if !flags.is_empty() {
            for node in self.nodes.values_mut() {
                node.caches_mut().invalidate(flags);
            }
        }
    }

    pub(crate) fn root(&self) -> Option<NodeId> {
        self.root
    }

    pub(crate) fn with_body<R>(
        &mut self,
        id: NodeId,
        f: impl FnOnce(&mut Self, &NodeBody) -> R,
    ) -> R {
        self.with_body_mut(id, |tree, body| f(tree, body))
    }

    pub(crate) fn with_body_mut<R>(
        &mut self,
        id: NodeId,
        f: impl FnOnce(&mut Self, &mut NodeBody) -> R,
    ) -> R {
        let mut body = self.node_ref_mut(id).expect("live node").take_body();
        let result = f(self, &mut body);
        self.node_ref_mut(id)
            .expect("tree node must remain alive during callback")
            .restore_body(body);
        result
    }

    /// Notify all live nodes in parent-first order, crossing window and portal boundaries.
    pub(crate) fn lifecycle<'a>(
        &mut self,
        event: AppLifecycle,
        shared: &mut SharedServices,
        environment: impl Fn(Option<WindowId>) -> (FrameEnv, Option<&'a PlatformState>),
    ) {
        fn visit<'a>(
            tree: &mut Tree,
            id: NodeId,
            inherited: &InheritedScope,
            event: AppLifecycle,
            shared: &mut SharedServices,
            environment: &impl Fn(Option<WindowId>) -> (FrameEnv, Option<&'a PlatformState>),
        ) {
            let Some(node) = tree.node_ref_mut(id) else {
                return;
            };
            let (env, platform) = environment(node.window());
            let mut ctx = Context::new(env, platform, shared)
                .with_focus_node(id)
                .with_inherited(inherited.clone());
            let child_inherited = inherited.push_if_provided(node.provided_value());
            let widget = node.body_mut().widget_mut();
            let dirty = widget.notify(WidgetEvent::AppLifecycle(event), &mut ctx);
            if !dirty.is_empty() {
                ctx.request_redraw();
                tree.invalidate_node(id, dirty);
            }
            tree.for_each_child(id, |tree, child| {
                visit(tree, child, &child_inherited, event, shared, environment);
            });
        }

        if let Some(root) = self.root {
            visit(
                self,
                root,
                &InheritedScope::empty(),
                event,
                shared,
                &environment,
            );
        }
    }

    /// Remove `id` and all of its descendants in child-before-parent order so an ancestor
    /// cannot observe or re-use freed slots while removing windows.
    pub(crate) fn remove_subtree(&mut self, id: NodeId, on_remove_window: &mut impl FnMut(NodeId)) {
        let Some(node) = self.nodes.remove(id) else {
            return;
        };
        for child in node.body().branch().child_ids().rev() {
            self.remove_subtree(child, on_remove_window);
        }
        if node.is_window() {
            on_remove_window(id);
        }
    }

    /// Remove all nodes from the tree.
    pub fn clear(&mut self) {
        self.clear_with(|_| {});
    }

    pub(crate) fn clear_with(&mut self, mut on_remove_window: impl FnMut(NodeId)) {
        if let Some(root) = self.root.take() {
            self.remove_subtree(root, &mut on_remove_window);
        }
        self.nodes.clear();
    }

    /// Apply a mounted widget's update outside reconciliation. Drawing is local;
    /// measurement and layout propagate to the nearest window or detached layer boundary, or the root.
    pub(crate) fn invalidate_node(&mut self, id: NodeId, mut flags: Dirty) {
        let mut current = Some(id);
        while let Some(id) = current {
            let node = self.node_ref_mut(id).expect("live invalidation target");
            node.caches_mut().invalidate(flags);
            if !flags.contains(Dirty::LAYOUT) || node.is_window() || node.is_detached_layer() {
                break;
            }
            current = node.parent();
            flags = Dirty::LAYOUT;
        }
    }

    /// Invalidate one scope, stopping at nested window boundaries.
    pub(crate) fn invalidate_caches_from(&mut self, id: NodeId, flags: Dirty) {
        if !flags.is_empty() {
            self.node_ref_mut(id)
                .expect("live invalidation root")
                .caches_mut()
                .invalidate(flags);
            self.for_each_child_in_scope(id, |tree, child| {
                tree.invalidate_caches_from(child, flags);
            });
        }
    }

    /// Propagate observed environment changes through a window content root without
    /// crossing nested window boundaries.
    #[cfg(test)]
    pub(crate) fn apply_env_changes_subtree(&mut self, root: NodeId, changed: EnvMask) {
        if !changed.is_empty() && !self.node_ref(root).expect("live content").is_window() {
            self.invalidate_env_from(root, changed);
        }
    }

    #[cfg(test)]
    fn invalidate_env_from(&mut self, id: NodeId, changed: EnvMask) -> InvalidatedCaches {
        let mut affected = InvalidatedCaches::empty();
        let is_detached = self
            .node_ref(id)
            .expect("live window content")
            .is_detached_layer();
        self.for_each_child_in_scope(id, |tree, child| {
            affected |= tree.invalidate_env_from(child, changed);
        });
        let node = self.node_ref_mut(id).expect("live window content");
        node.caches_mut().invalidate_env(changed, &mut affected);
        if !node.is_participating() || is_detached {
            return InvalidatedCaches::empty();
        }
        affected
    }

    /// A window inherits from the changed ancestor unless a closer provider
    /// shadows it. The ancestor may itself have just replaced a provider.
    pub(crate) fn inherits_from(&self, id: NodeId, provider: NodeId, ty: TypeId) -> bool {
        let mut current = self.node_ref(id).and_then(UiNode::parent);
        while let Some(id) = current {
            if id == provider {
                return true;
            }
            let Some(node) = self.node_ref(id) else {
                break;
            };
            if node
                .provided_value()
                .is_some_and(|value| value.type_id() == ty)
            {
                break;
            }
            current = node.parent();
        }
        false
    }

    /// Notify all affected windows directly. Only touch caches in the current scope.
    pub(crate) fn invalidate_inherited_from(
        &mut self,
        root: NodeId,
        ty: TypeId,
        host: &mut dyn ReconcileHost,
    ) -> Dirty {
        host.inherited_changed(self, root, ty);
        self.invalidate_inherited_in_scope(root, ty)
    }

    pub(crate) fn invalidate_inherited_in_scope(&mut self, root: NodeId, ty: TypeId) -> Dirty {
        let changes = self.invalidate_inherited_children(root, ty);
        let affected = changes.in_layout;
        if !affected.intersects(InvalidatedCaches::MEASURE | InvalidatedCaches::LAYOUT) {
            return changes.dirty();
        }

        let mut current = Some(root);
        while let Some(id) = current {
            let Some(node) = self.node_ref_mut(id) else {
                break;
            };
            if node.is_window() {
                break;
            }
            if affected.contains(InvalidatedCaches::MEASURE) {
                node.caches_mut().invalidate(Dirty::LAYOUT);
            } else {
                node.caches_mut().reopen_layout();
            }
            if node.is_detached_layer() {
                break;
            }
            current = node.parent();
        }
        changes.dirty()
    }

    fn invalidate_inherited_children(&mut self, id: NodeId, ty: TypeId) -> InheritedChanges {
        let mut result = InheritedChanges::default();
        self.for_each_child_in_scope(id, |tree, child| {
            let node = tree.node_ref(child).expect("live child");
            if node
                .provided_value()
                .is_some_and(|value| value.type_id() == ty)
            {
                return;
            }
            let mut affected = tree.invalidate_inherited_children(child, ty);
            let node = tree.node_ref_mut(child).expect("live child");
            node.caches_mut()
                .invalidate_inherited(ty, &mut affected.in_layout);
            if node.participates_in_parent_layout() {
                result.in_layout |= affected.in_layout;
                result.in_layers |= affected.in_layers;
            } else if node.is_detached_layer() {
                result.in_layers |= affected.dirty();
            }
        });
        result
    }

    // On native window recreation, keep live widget handles targeting the new OS id.
    pub(crate) fn bind_window_content(
        &mut self,
        root: NodeId,
        id: Option<WindowId>,
    ) {
        self.for_each_child(root, |tree, child| {
            let node = tree.node_ref_mut(child).expect("live child link");
            node.set_window(id);
            if !node.is_window() {
                tree.bind_window_content(child, id);
            }
        });
    }

    pub(crate) fn window_content(&self, window_node: NodeId) -> NodeId {
        let node = self.node_ref(window_node).expect("live window");
        let mut children = node.body().branch().child_ids();
        let (Some(content), None) = (children.next(), children.next()) else {
            unreachable!("a Window declares exactly one content child");
        };
        content
    }

    pub(crate) fn is_subtree_resized(&self, root: NodeId, bounds: Bounds) -> bool {
        let node = self.node_ref(root).expect("live window content");
        if !node.is_participating() || node.is_window() {
            return false;
        }
        if node.is_detached_layer() {
            return node.body().branch().child_ids().any(|child| {
                let child_node = self.node_ref(child).expect("live portal content");
                child_node.is_participating()
                    && !child_node.is_window()
                    && child_node
                        .placement()
                        .is_some_and(|placed| placed.bounds() != bounds)
            });
        }
        node.placement()
            .is_some_and(|placed| placed.bounds() != bounds)
    }

    fn for_each_child_in_scope(&mut self, id: NodeId, mut visit: impl FnMut(&mut Self, NodeId)) {
        self.for_each_child(id, |tree, child| {
            if !tree.node_ref(child).expect("live child").is_window() {
                visit(tree, child);
            }
        });
    }

    /// Traverse stable links without holding an arena borrow across the callback.
    /// The visitor may mutate descendants, but must not change this child list.
    pub(crate) fn for_each_child(&mut self, id: NodeId, mut visit: impl FnMut(&mut Self, NodeId)) {
        let count = self
            .node_ref(id)
            .expect("live parent")
            .body()
            .branch()
            .child_count();
        for index in 0..count {
            let child = self
                .node_ref(id)
                .expect("live parent")
                .body()
                .branch()
                .child_id(index);
            visit(self, child);
        }
    }

    pub(crate) fn node_ref(&self, id: NodeId) -> Option<&UiNode> {
        self.nodes.get(id)
    }

    pub(crate) fn node_ref_mut(&mut self, id: NodeId) -> Option<&mut UiNode> {
        self.nodes.get_mut(id)
    }

    pub(crate) fn participates_in_parent_layout(&self, id: NodeId) -> bool {
        self.node_ref(id)
            .expect("live child link")
            .participates_in_parent_layout()
    }

    pub(crate) fn parent_layout_ids<'a, P>(
        &'a self,
        links: &'a [ChildLink<P>],
    ) -> impl Iterator<Item = NodeId> + 'a {
        links
            .iter()
            .map(|link| link.node)
            .filter(|&id| self.participates_in_parent_layout(id))
    }

    #[cfg(test)]
    pub(crate) fn nodes(&self) -> &Arena<UiNode> {
        &self.nodes
    }
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}
