//! Retained arena-backed widget tree, subtree invalidation, and reconciliation.

pub(crate) mod caches;
pub(crate) mod mount;
pub(crate) mod node;
pub mod reconcile;

use std::any::TypeId;

use caches::InvalidatedCaches;
use mount::{AnyWidget, ChildLink, NodeBody};
use node::UiNode;
use reconcile::host::ReconcileHost;

use crate::arena::{Arena, Id as NodeId};
use crate::env::EnvMask;
use crate::metrics::Bounds;
use crate::provide::InheritedScope;
use crate::widget::Dirty;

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

    /// Visit every live node in parent-before-child DFS order, crossing window and portal boundaries.
    pub(crate) fn visit_all_widgets_mut(
        &mut self,
        mut visit: impl FnMut(
            &mut dyn AnyWidget,
            NodeId,
            Option<matcha_window::window::WindowId>,
            &InheritedScope,
        ),
    ) {
        fn visit_node(
            tree: &mut Tree,
            id: NodeId,
            inherited: &InheritedScope,
            visit: &mut impl FnMut(
                &mut dyn AnyWidget,
                NodeId,
                Option<matcha_window::window::WindowId>,
                &InheritedScope,
            ),
        ) {
            let (_, provided, child_count) = {
                let Some(node) = tree.node_ref_mut(id) else {
                    return;
                };
                let window = node.window();
                let provided = node.provided_value();
                let child_count = node.body().branch().child_count();
                visit(node.body_mut().widget_mut(), id, window, inherited);
                (window, provided, child_count)
            };
            let child_inherited = inherited.push_if_provided(provided);
            for index in 0..child_count {
                let Some(child) = tree
                    .node_ref(id)
                    .map(|node| node.body().branch().child_id(index))
                else {
                    break;
                };
                visit_node(tree, child, &child_inherited, visit);
            }
        }

        if let Some(root) = self.root {
            visit_node(self, root, &InheritedScope::empty(), &mut visit);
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
    pub(crate) fn apply_env_changes_subtree(&mut self, root: NodeId, changed: EnvMask) {
        if !changed.is_empty() && !self.node_ref(root).expect("live content").is_window() {
            self.invalidate_env_from(root, changed);
        }
    }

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

    /// Inherited values cross window and portal boundaries. Geometry changes only
    /// propagate back to parents in the same layout scope.
    pub(crate) fn invalidate_inherited_from(
        &mut self,
        root: NodeId,
        ty: TypeId,
        host: &mut dyn ReconcileHost,
    ) -> Dirty {
        let changes = self.invalidate_inherited_children(root, ty, host);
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

    fn invalidate_inherited_children(
        &mut self,
        id: NodeId,
        ty: TypeId,
        host: &mut dyn ReconcileHost,
    ) -> InheritedChanges {
        let mut result = InheritedChanges::default();
        self.for_each_child(id, |tree, child| {
            let node = tree.node_ref(child).expect("live child");
            if node
                .provided_value()
                .is_some_and(|value| value.type_id() == ty)
            {
                return;
            }
            let mut affected = tree.invalidate_inherited_children(child, ty, host);
            let node = tree.node_ref_mut(child).expect("live child");
            if node.is_window() {
                // A retained component may have skipped the window declaration.
                let content = node.body().branch().child_ids().next();
                if !affected.dirty().is_empty()
                    && let Some(window) = content.and_then(|id| tree.node_ref(id)?.window())
                {
                    host.redraw_window(window);
                }
                return;
            }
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
        id: Option<matcha_window::window::WindowId>,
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
