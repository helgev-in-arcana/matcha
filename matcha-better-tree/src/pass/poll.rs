//! Mutable widget work before measurement, layout, and rendering.

use super::WindowEnv;
use crate::arena::Id as NodeId;
use crate::env::EnvMask;
use crate::tree::Tree;
use crate::tree::caches::InvalidatedCaches;
use crate::tree::mount::ChildChanges;
use crate::tree::reconcile::host::{ReconcileCtx, ReconcileHost};
use crate::widget::lifecycle::{Dirty, NextPoll};

/// Cache invalidation and wake requests remaining after a full tree or Window poll.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct PollSummary {
    /// Changes anywhere in the participating subtree, including declarations
    /// applied during poll. A descendant draw change leaves parent draws cached.
    pub dirty: Dirty,
    pub next_poll: NextPoll,
}

pub(crate) fn poll_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: &WindowEnv,
    changed: EnvMask,
    can_exit: bool,
    host: &mut dyn ReconcileHost,
) -> PollSummary {
    let mut ctx = ReconcileCtx::with_inherited(host, env.frame, can_exit, env.inherited.clone());
    let polled = poll_node(tree, root, &mut ctx, changed, false)
        .expect("poll roots cannot be retiring children");
    if polled.changes.parent_layout {
        tree.invalidate_node(root, Dirty::LAYOUT);
    }
    PollSummary {
        dirty: polled.changes.subtree_dirty | polled.env_update.update_result(),
        next_poll: polled.next_poll,
    }
}

/// Keep selective environment invalidation separate from blanket layout changes.
#[derive(Default)]
struct PolledNode {
    changes: ChildChanges,
    env_update: InvalidatedCaches,
    next_poll: NextPoll,
}

fn poll_node(
    tree: &mut Tree,
    id: NodeId,
    ctx: &mut ReconcileCtx<'_>,
    changed: EnvMask,
    ancestor_exiting: bool,
) -> Option<PolledNode> {
    let mut polled = PolledNode::default();
    let (is_window, is_detached, state) = {
        let node = tree.node_ref(id).expect("live poll tree");
        (node.is_window(), node.is_detached_layer(), node.state())
    };
    if is_window {
        // Check after parent callbacks so even a newly declared window under
        // a retiring ancestor cannot escape to the event loop.
        if ancestor_exiting && state.active {
            defer_windows(tree, id, ctx.host());
            polled.changes.parent_layout = true;
        } else if !ancestor_exiting && !state.active {
            tree.node_ref_mut(id).expect("live window").set_active(true);
            polled.changes.parent_layout = true;
        }
        return Some(polled);
    }

    let (response, mut update) =
        tree.with_body_mut(id, |tree, body| body.poll(state, tree, id, ctx));
    if let Some(ty) = update.changed_provider {
        update.subtree_dirty |= tree.invalidate_inherited_from(id, ty, ctx.host());
    }
    if !state.declared && !response.active {
        return None;
    }
    let exiting = ancestor_exiting || !state.declared;
    tree.with_body_mut(id, |tree, body| {
        let mut child_ctx = ctx.reborrow();
        if let Some(value) = body.branch().provided_value() {
            child_ctx.provide(value);
        }
        body.branch_mut().retain_children(&mut |child| {
            if let Some(child_poll) = poll_node(tree, child, &mut child_ctx, changed, exiting) {
                update.include_child(child_poll.changes);
                polled.env_update |= child_poll.env_update;
                polled.next_poll = polled.next_poll.merge(child_poll.next_poll);
                true
            } else {
                if tree
                    .node_ref(child)
                    .expect("live child")
                    .is_detached_layer()
                {
                    update.subtree_dirty |= Dirty::RENDER | Dirty::BOUNDS;
                } else {
                    update.dirty |= Dirty::LAYOUT;
                }
                tree.remove_subtree(child, &mut |id| child_ctx.host().remove_window(id));
                false
            }
        });
    });

    let node = tree.node_ref_mut(id).expect("live poll node");
    if state.active != response.active {
        node.set_active(response.active);
        update.dirty |= Dirty::LAYOUT;
    }
    update.dirty |= response.dirty;
    polled.next_poll = polled.next_poll.merge(response.next_poll);
    node.caches_mut()
        .invalidate_env(changed, &mut polled.env_update);
    if is_detached || !node.is_participating() {
        update.subtree_dirty |= polled.env_update.update_result();
        polled.env_update = InvalidatedCaches::empty();
    }
    polled.changes = update.finish(node);
    // A newly hidden child still leaves its parent's layout. Later work stays local.
    if state.active && !response.active {
        polled.changes = ChildChanges {
            parent_layout: !is_detached,
            subtree_dirty: if is_detached {
                Dirty::RENDER
            } else {
                Dirty::LAYOUT
            },
        };
    }
    Some(polled)
}

// Close all native descendants, preserving their declarations for keyed revival.
// Each nested window resumes when its own enclosing window is polled again.
fn defer_windows(tree: &mut Tree, id: NodeId, host: &mut dyn ReconcileHost) {
    let node = tree.node_ref_mut(id).expect("live window subtree");
    if node.is_window() {
        node.set_active(false);
        host.defer_window(id);
    }
    node.caches_mut().invalidate(Dirty::LAYOUT | Dirty::RENDER);
    tree.for_each_child(id, |tree, child| defer_windows(tree, child, host));
}
