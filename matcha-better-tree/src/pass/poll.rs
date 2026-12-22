//! Mutable widget work before measurement, layout, and rendering.

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::InputState;
use crate::provide::InheritedScope;
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::tree::caches::InvalidatedCaches;
use crate::widget::lifecycle::{Dirty, PollEffect, NextPoll};

/// Cache invalidation and wake requests remaining after a full tree or Window poll.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct PollSummary {
    pub dirty: Dirty,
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
    poll_subtree(tree, root, env, EnvMask::empty(), platform, shared, input)
}

pub(crate) fn poll_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    changed: EnvMask,
    platform: &PlatformState,
    services: &mut SharedServices,
    input: &mut InputState,
) -> PollSummary {
    let focused = input.focused_node();
    let inherited = InheritedScope::resolve_ancestors(tree, root);
    let mut ctx = Context::new(env, Some(platform), services)
        .with_inherited(inherited)
        .with_focus_slot(input.pending_focus_mut())
        .with_focused_node(focused);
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
    ctx: &mut Context,
    changed: EnvMask,
) -> Option<PolledNode> {
    let mut polled = PolledNode::default();
    let (is_window, is_detached) = {
        let node = tree.node_ref(id).expect("live poll tree");
        (node.is_window(), node.is_detached_layer())
    };
    if is_window {
        return Some(polled);
    }

    let mut children_changed = false;
    let mut child_layout_dirty = false;
    let response = tree.with_body_mut(id, |tree, body| {
        let mut child_ctx = match body.provided_value() {
            Some(provided) => ctx.reborrow().with_provided(provided),
            None => ctx.reborrow(),
        };
        body.retain_children(&mut |child| {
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
                tree.remove_subtree(child, &mut |_| {
                    debug_assert!(false, "exiting subtree must not contain windows");
                });
                if child_is_detached {
                    polled.work.dirty |= Dirty::RENDER;
                } else {
                    children_changed = true;
                }
                false
            }
        });
        drop(child_ctx);
        let info = tree
            .node_ref_mut(id)
            .expect("children cannot remove their parent")
            .take_poll_info(children_changed);
        body.poll(info, &mut ctx.for_focus_node(id))
    });

    let node = tree.node_ref_mut(id).expect("live poll node");
    let (local_update, local_poll) = match response {
        PollEffect::Keep { dirty: update, next_poll } => (update, next_poll),
        PollEffect::Enter { dirty: update, next_poll } => {
            polled.entered = node.enter();
            (update, next_poll)
        }
        PollEffect::FinishExit if node.is_exiting() => return None,
        PollEffect::FinishExit => (Dirty::empty(), NextPoll::Wait),
    };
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
