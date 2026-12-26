//! Mutable widget work before measurement, layout, and rendering.

use crate::arena::Id as NodeId;
use crate::env::{EnvMask, FrameEnv};
use crate::provide::InheritedScope;
use crate::tree::Tree;
use crate::tree::caches::InvalidatedCaches;
use crate::tree::reconcile::host::{ReconcileCtx, ReconcileHost};
use crate::widget::lifecycle::{Dirty, NextPoll, PollEffect, WidgetPhase};

/// Cache invalidation and wake requests remaining after a full tree or Window poll.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct PollSummary {
    pub dirty: Dirty,
    pub next_poll: NextPoll,
}

pub(crate) fn poll_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    changed: EnvMask,
    can_exit: bool,
    host: &mut dyn ReconcileHost,
) -> PollSummary {
    let inherited = InheritedScope::resolve_ancestors(tree, root);
    let mut ctx = ReconcileCtx::with_inherited(host, env, can_exit, inherited);
    let mut root_poll =
        poll_node(tree, root, &mut ctx, changed).expect("poll roots cannot be retiring children");
    if root_poll.parent_layout_dirty {
        // Descendants have already propagated to this root. Complete its boundary once.
        tree.invalidate_node(root, Dirty::LAYOUT);
    }
    // Selective environment invalidation must never trigger blanket layout invalidation.
    root_poll.work.dirty |= root_poll.env_update.update_result();
    root_poll.work
}

/// Work still visible to the parent after polling a retained node.
#[derive(Default)]
struct PolledNode {
    work: PollSummary,
    env_update: InvalidatedCaches,
    entered: bool,
    /// Layout invalidation that affects this node's logical parent (false for detached layers).
    parent_layout_dirty: bool,
}

fn poll_node(
    tree: &mut Tree,
    id: NodeId,
    ctx: &mut ReconcileCtx<'_>,
    changed: EnvMask,
) -> Option<PolledNode> {
    let mut polled = PolledNode::default();
    let (is_window, is_detached, phase) = {
        let node = tree.node_ref(id).expect("live poll tree");
        (node.is_window(), node.is_detached_layer(), node.phase())
    };
    if is_window {
        return Some(polled);
    }

    let mut children_changed = false;
    let mut child_layout_dirty = false;
    let (response, update) = tree.with_body_mut(id, |tree, body| body.poll(phase, tree, id, ctx));
    if let Some(ty) = update.changed_provider {
        tree.invalidate_inherited_from(id, ty);
    }
    if response == PollEffect::FinishExit && phase == WidgetPhase::Exiting {
        return None;
    }
    tree.with_body_mut(id, |tree, body| {
        let mut child_ctx = ctx.reborrow();
        if let Some(value) = body.branch().provided_value() {
            child_ctx.provide(value);
        }
        body.branch_mut().retain_children(&mut |child| {
            let child_is_detached = tree
                .node_ref(child)
                .expect("live child")
                .is_detached_layer();
            if let Some(child_poll) = poll_node(tree, child, &mut child_ctx, changed) {
                polled.work.dirty |= child_poll.work.dirty;
                polled.work.next_poll = polled.work.next_poll.merge(child_poll.work.next_poll);
                if child_is_detached {
                    polled.work.dirty |= child_poll.env_update.update_result();
                } else {
                    polled.env_update |= child_poll.env_update;
                    children_changed |= child_poll.entered;
                    child_layout_dirty |= child_poll.parent_layout_dirty;
                }
                true
            } else {
                tree.remove_subtree(child, &mut |id| child_ctx.host().remove_window(id));
                if child_is_detached {
                    polled.work.dirty |= Dirty::RENDER;
                } else {
                    children_changed = true;
                }
                false
            }
        });
    });

    let node = tree.node_ref_mut(id).expect("live poll node");
    let (local_update, local_poll) = match response {
        PollEffect::Keep {
            dirty: update,
            next_poll,
        } => (update, next_poll),
        PollEffect::Enter {
            dirty: update,
            next_poll,
        } => {
            polled.entered = node.enter();
            (update, next_poll)
        }
        PollEffect::FinishExit => (Dirty::empty(), NextPoll::Wait),
    };
    let local_update = local_update | update.dirty;
    let local_layout_dirty = children_changed
        || polled.entered
        || child_layout_dirty
        || local_update.contains(Dirty::LAYOUT);
    if children_changed || polled.entered {
        polled.work.dirty |= Dirty::LAYOUT;
    }
    node.caches_mut()
        .invalidate_env(changed, &mut polled.env_update);
    node.caches_mut().invalidate(
        local_update
            | if local_layout_dirty {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            },
    );
    polled.work.dirty |= local_update;
    polled.work.next_poll = polled.work.next_poll.merge(local_poll);
    polled.parent_layout_dirty = local_layout_dirty && !is_detached;
    if is_detached {
        polled.work.dirty |= polled.env_update.update_result();
        polled.env_update = InvalidatedCaches::empty();
        polled.entered = false;
    }
    // Hidden widgets still invalidate their own caches and wake the window.
    if !node.is_participating() {
        polled.work.dirty = Dirty::empty();
        polled.env_update = InvalidatedCaches::empty();
        polled.parent_layout_dirty = false;
    }
    Some(polled)
}
