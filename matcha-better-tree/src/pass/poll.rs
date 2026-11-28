//! Mutable widget work before measurement, layout, and rendering.

use crate::arena::Id as NodeId;
use crate::context::{Context, PendingFocusRequest};
use crate::env::{EnvMask, FrameEnv};
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::tree::caches::InvalidatedCaches;
use crate::widget::lifecycle::{Lifecycle, NextPoll, UpdateResult};

/// Cache invalidation and wake requests remaining after a full tree or Window poll.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct PollSummary {
    pub update: UpdateResult,
    pub next_poll: NextPoll,
}

/// Poll a standalone tree once, children before parents, even when caches are valid.
/// Call this before measurement/layout/rendering and use the same frame time for those
/// passes. The returned timing replaces the previous full-pass request.
pub fn poll(tree: &mut Tree, env: FrameEnv, services: &mut Services) -> PollSummary {
    let Some(root) = tree.root() else {
        return PollSummary::default();
    };
    let (platform, shared, input) = services.input_parts_mut();
    poll_subtree(
        tree,
        root,
        env,
        EnvMask::empty(),
        platform,
        shared,
        input.pending_focus_mut(),
    )
}

pub(crate) fn poll_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    changed: EnvMask,
    platform: &PlatformState,
    services: &mut SharedServices,
    pending_focus: &mut Option<PendingFocusRequest>,
) -> PollSummary {
    let mut ctx = Context::new(env, Some(platform), services).with_focus_slot(pending_focus);
    let mut root_poll =
        poll_node(tree, root, &mut ctx, changed).expect("poll roots cannot be retiring children");
    if root_poll.work.update.contains(UpdateResult::LAYOUT) {
        // Descendants have already propagated to this root. Complete its boundary once.
        tree.invalidate_node(root, UpdateResult::LAYOUT);
    }
    // Selective environment invalidation must never trigger blanket layout invalidation.
    root_poll.work.update |= root_poll.env_update.update_result();
    root_poll.work
}

/// Work still visible to the parent after polling a retained node.
#[derive(Default)]
struct PolledNode {
    work: PollSummary,
    env_update: InvalidatedCaches,
    entered: bool,
}

fn poll_node(
    tree: &mut Tree,
    id: NodeId,
    ctx: &mut Context,
    changed: EnvMask,
) -> Option<PolledNode> {
    let mut polled = PolledNode::default();
    if tree.node_ref(id).expect("live poll tree").is_window() {
        return Some(polled);
    }

    let mut children_changed = false;
    let response = tree.with_body_mut(id, |tree, body| {
        body.retain_children(&mut |child| {
            if let Some(child_poll) = poll_node(tree, child, ctx, changed) {
                polled.work.update |= child_poll.work.update;
                polled.work.next_poll = polled.work.next_poll.merge(child_poll.work.next_poll);
                polled.env_update |= child_poll.env_update;
                children_changed |= child_poll.entered;
                true
            } else {
                tree.remove_subtree(child, &mut |_| {
                    debug_assert!(false, "exiting subtree must not contain windows");
                });
                children_changed = true;
                false
            }
        });
        let info = tree
            .node_ref_mut(id)
            .expect("children cannot remove their parent")
            .take_poll_info(children_changed);
        body.poll(info, &mut ctx.for_focus_node(id))
    });

    let node = tree.node_ref_mut(id).expect("live poll node");
    let (local_update, local_poll) = match response {
        Lifecycle::Keep { update, next_poll } => (update, next_poll),
        Lifecycle::Enter { update, next_poll } => {
            polled.entered = node.enter();
            (update, next_poll)
        }
        Lifecycle::FinishExit if node.is_exiting() => return None,
        Lifecycle::FinishExit => (UpdateResult::empty(), NextPoll::Wait),
    };
    if children_changed || polled.entered {
        polled.work.update |= UpdateResult::LAYOUT;
    }
    node.caches_mut()
        .invalidate_env(changed, &mut polled.env_update);
    node.caches_mut()
        .invalidate(local_update | (polled.work.update & UpdateResult::LAYOUT));
    polled.work.update |= local_update;
    polled.work.next_poll = polled.work.next_poll.merge(local_poll);
    // Hidden widgets still invalidate their own caches and wake the window.
    if !node.is_participating() {
        polled.work.update = UpdateResult::empty();
        polled.env_update = InvalidatedCaches::empty();
    }
    Some(polled)
}
