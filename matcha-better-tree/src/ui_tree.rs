//! Pure arena-backed retained UI tree with reconciliation, layout, polling, input, and rendering.

mod cache;
mod context;
mod env;
mod input;
mod layout;
mod mount;
mod node;
mod poll;
mod reconcile;
mod render;
pub mod widget;

use crate::arena::Arena;
use crate::metrics::Bounds;
use mount::{AnyWidget, ChildLink};
use node::{InvalidatedCaches, UiNode};
use widget::UpdateResult;

pub(crate) use crate::arena::Id as NodeId;
pub(crate) use env::EnvMask;
pub(crate) use reconcile::ReconcileHost;

pub use crate::services::Services;
pub use env::FrameEnv;
pub use poll::PollSummary;
pub use render::RenderError;

/// Owns a UI tree of retained widget nodes.
/// Widget callbacks that panic can leave reconciliation incomplete; discard the tree
/// after catching such a panic, as callbacks are not a transactional boundary.
pub struct UiTree {
    nodes: Arena<UiNode>,
    root: Option<NodeId>,
}

impl UiTree {
    pub fn new() -> Self {
        Self {
            nodes: Arena::new(),
            root: None,
        }
    }

    /// Immediately release selected CPU cache values without changing placement.
    /// Returned Scenes may still share their resources; GPU residency belongs to the renderer.
    pub fn clear_caches(&mut self, flags: UpdateResult) {
        if !flags.is_empty() {
            for (_, node) in self.nodes.iter_mut() {
                node.invalidate(flags);
            }
        }
    }

    fn with_body<R>(&mut self, id: NodeId, f: impl FnOnce(&mut Self, &dyn AnyWidget) -> R) -> R {
        let body = self.node_ref_mut(id).expect("live node").take_body();
        let result = f(self, body.as_ref());
        self.node_ref_mut(id)
            .expect("tree node must remain alive during callback")
            .restore_body(body);
        result
    }

    fn with_body_mut<R>(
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

    /// Apply a mounted widget's update outside reconciliation. Drawing is local;
    /// measurement and layout propagate to the nearest window boundary or the root.
    fn invalidate_node(&mut self, id: NodeId, mut flags: UpdateResult) {
        let mut current = Some(id);
        while let Some(id) = current {
            let node = self.node_ref_mut(id).expect("live invalidation target");
            node.invalidate(flags);
            if !flags.contains(UpdateResult::LAYOUT) || node.is_window() {
                break;
            }
            current = node.parent();
            flags = UpdateResult::LAYOUT;
        }
    }

    /// Invalidate one scope, stopping at nested window boundaries.
    pub(crate) fn invalidate_caches_from(&mut self, id: NodeId, flags: UpdateResult) {
        if !flags.is_empty() {
            self.node_ref_mut(id)
                .expect("live invalidation root")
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
        self.for_each_child_in_scope(id, |tree, child| {
            affected |= tree.invalidate_env_from(child, changed);
        });
        let node = self.node_ref_mut(id).expect("live window content");
        node.invalidate_env(changed, &mut affected);
        if !node.is_participating() {
            return InvalidatedCaches::empty();
        }
        affected
    }

    pub(crate) fn window_content(&self, window_node: NodeId) -> NodeId {
        let node = self.node_ref(window_node).expect("live window");
        let mut children = node.child_ids();
        let (Some(content), None) = (children.next(), children.next()) else {
            unreachable!("a Window declares exactly one content child");
        };
        content
    }

    pub(crate) fn is_subtree_resized(&self, root: NodeId, bounds: Bounds) -> bool {
        let node = self.node_ref(root).expect("live window content");
        node.is_participating()
            && !node.is_window()
            && node
                .placement()
                .is_some_and(|placed| placed.bounds() != bounds)
    }

    /// Descend within this scope without holding a borrow across a recursive call.
    fn for_each_child_in_scope(&mut self, id: NodeId, mut visit: impl FnMut(&mut Self, NodeId)) {
        let child_count = self
            .node_ref(id)
            .expect("live invalidation root")
            .child_count();
        for index in 0..child_count {
            let child = self
                .node_ref(id)
                .expect("live invalidation root")
                .child_id(index);
            if !self.node_ref(child).expect("live child").is_window() {
                visit(self, child);
            }
        }
    }

    fn node_ref(&self, id: NodeId) -> Option<&UiNode> {
        self.nodes.get(id)
    }

    fn node_ref_mut(&mut self, id: NodeId) -> Option<&mut UiNode> {
        self.nodes.get_mut(id)
    }

    fn participates(&self, id: NodeId) -> bool {
        self.node_ref(id)
            .expect("live child link")
            .is_participating()
    }

    fn participating_ids<'a, P>(
        &'a self,
        links: &'a [ChildLink<P>],
    ) -> impl Iterator<Item = NodeId> + 'a {
        links
            .iter()
            .map(|link| link.node)
            .filter(|&id| self.participates(id))
    }
}

impl Default for UiTree {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
