//! Retained arena-backed widget tree, subtree invalidation, and reconciliation.

pub(crate) mod caches;
pub(crate) mod mount;
pub(crate) mod node;
pub mod reconcile;

use std::any::TypeId;

use caches::InvalidatedCaches;
use mount::{AnyWidget, ChildLink};
use node::UiNode;
use reconcile::host::ReconcileHost;

use crate::arena::{Arena, Id as NodeId};
use crate::env::EnvMask;
use crate::metrics::Bounds;
use crate::widget::Dirty;

/// Owns a UI tree of retained widget nodes.
/// Widget callbacks that panic can leave reconciliation incomplete; discard the tree
/// after catching such a panic, as callbacks are not a transactional boundary.
pub struct Tree {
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
        f: impl FnOnce(&mut Self, &dyn AnyWidget) -> R,
    ) -> R {
        self.with_body_mut(id, |tree, body| f(tree, body))
    }

    pub(crate) fn with_body_mut<R>(
        &mut self,
        id: NodeId,
        f: impl FnOnce(&mut Self, &mut dyn AnyWidget) -> R,
    ) -> R {
        let mut body = self.node_ref_mut(id).expect("live node").take_body();
        let result = f(self, body.as_mut());
        self.node_ref_mut(id)
            .expect("tree node must remain alive during callback")
            .restore_body(body);
        result
    }

    /// Remove `id` and all of its descendants in child-before-parent order so an ancestor
    /// cannot observe or re-use freed slots while removing windows.
    pub(crate) fn remove_subtree(&mut self, id: NodeId, on_remove_window: &mut impl FnMut(NodeId)) {
        let Some(node) = self.nodes.remove(id) else {
            return;
        };
        for child in node.body().child_ids().rev() {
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

    /// Push selective invalidation for an inherited value of type `ty` supplied at `root`.
    ///
    /// Walks logical descendants of `root`, pruning at inner shadowing `Provide<T, _>` nodes,
    /// crossing detached layer portals and nested `Window` boundaries, notifying `host` for
    /// any affected window, and reopening ancestor layout/measure caches up to the enclosing
    /// window or detached layer boundary.
    pub(crate) fn invalidate_inherited_from(
        &mut self,
        root: NodeId,
        ty: TypeId,
        host: &mut dyn ReconcileHost,
    ) {
        let mut subtree_affected = InvalidatedCaches::empty();
        let mut window_scope_dirty = Dirty::empty();
        let child_count = self
            .node_ref(root)
            .map_or(0, |node| node.body().child_count());
        for index in 0..child_count {
            let Some(child) = self.node_ref(root).map(|node| node.body().child_id(index)) else {
                break;
            };
            self.invalidate_inherited_descendant(
                child,
                ty,
                host,
                &mut subtree_affected,
                &mut window_scope_dirty,
            );
        }

        let reopen_measure = subtree_affected.contains(InvalidatedCaches::MEASURE);
        let reopen_layout = reopen_measure || subtree_affected.contains(InvalidatedCaches::LAYOUT);
        window_scope_dirty |= subtree_affected.update_result();

        if reopen_layout || !window_scope_dirty.is_empty() {
            let mut current = Some(root);
            let mut propagating_layout = reopen_layout;
            while let Some(id) = current {
                let Some(node) = self.node_ref_mut(id) else {
                    break;
                };
                if node.is_window() {
                    if !window_scope_dirty.is_empty() {
                        host.on_window_invalidated(id, window_scope_dirty);
                    }
                    break;
                }
                if propagating_layout {
                    if reopen_measure {
                        node.caches_mut().invalidate(Dirty::LAYOUT);
                    } else {
                        node.caches_mut().reopen_layout();
                    }
                    if node.is_detached_layer() {
                        propagating_layout = false;
                    }
                }
                current = node.parent();
            }
        }
    }

    fn invalidate_inherited_descendant(
        &mut self,
        id: NodeId,
        ty: TypeId,
        host: &mut dyn ReconcileHost,
        parent_layout_affected: &mut InvalidatedCaches,
        enclosing_window_dirty: &mut Dirty,
    ) {
        let (is_window, is_detached, shadows_ty, child_count) = {
            let Some(node) = self.node_ref(id) else {
                return;
            };
            let shadows = node
                .provided_value()
                .is_some_and(|provided| provided.type_id() == ty);
            (
                node.is_window(),
                node.is_detached_layer(),
                shadows,
                node.body().child_count(),
            )
        };

        if shadows_ty {
            return;
        }

        let mut local_affected = InvalidatedCaches::empty();
        let mut nested_window_dirty = Dirty::empty();
        {
            let child_window_dirty = if is_window {
                &mut nested_window_dirty
            } else {
                &mut *enclosing_window_dirty
            };

            for index in 0..child_count {
                let Some(child) = self.node_ref(id).map(|node| node.body().child_id(index)) else {
                    break;
                };
                self.invalidate_inherited_descendant(
                    child,
                    ty,
                    host,
                    &mut local_affected,
                    child_window_dirty,
                );
            }
        }

        if is_window {
            let dirty = nested_window_dirty | local_affected.update_result();
            if !dirty.is_empty() {
                host.on_window_invalidated(id, dirty);
            }
            return;
        }

        let Some(node) = self.node_ref_mut(id) else {
            return;
        };
        node.caches_mut()
            .invalidate_inherited(ty, &mut local_affected);

        if !node.is_participating() {
            return;
        }

        if is_detached {
            *enclosing_window_dirty |= local_affected.update_result();
            return;
        }

        *parent_layout_affected |= local_affected;
    }

    pub(crate) fn window_content(&self, window_node: NodeId) -> NodeId {
        let node = self.node_ref(window_node).expect("live window");
        let mut children = node.body().child_ids();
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
            return node.body().child_ids().any(|child| {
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

    /// Descend within this scope without holding a borrow across a recursive call.
    fn for_each_child_in_scope(&mut self, id: NodeId, mut visit: impl FnMut(&mut Self, NodeId)) {
        let child_count = self
            .node_ref(id)
            .expect("live invalidation root")
            .body()
            .child_count();
        for index in 0..child_count {
            let child = self
                .node_ref(id)
                .expect("live invalidation root")
                .body()
                .child_id(index);
            if !self.node_ref(child).expect("live child").is_window() {
                visit(self, child);
            }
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
