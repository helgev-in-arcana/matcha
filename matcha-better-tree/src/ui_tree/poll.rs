//! Mutable widget work before measurement, layout, and rendering.

use super::context::Context;
use super::env::{EnvMask, FrameEnv};
use super::node::InvalidatedCaches;
use super::widget::{Lifecycle, NextPoll, UpdateResult};
use super::{NodeId, Services, UiTree};
use crate::services::{PlatformState, SharedServices};

/// Cache invalidation and wake requests remaining after a full tree or Window poll.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct PollSummary {
    pub update: UpdateResult,
    pub next_poll: NextPoll,
}

impl UiTree {
    /// Poll a standalone tree once, children before parents, even when caches are valid.
    /// Call this before measurement/layout/rendering and use the same frame time for those
    /// passes. The returned timing replaces the previous full-pass request.
    pub fn poll(&mut self, env: FrameEnv, services: &mut Services) -> PollSummary {
        let Some(root) = self.root else {
            return PollSummary::default();
        };
        let (platform, shared) = services.parts_mut();
        self.poll_subtree(root, env, EnvMask::empty(), platform, shared)
    }

    pub(crate) fn poll_subtree(
        &mut self,
        root: NodeId,
        env: FrameEnv,
        changed: EnvMask,
        platform: &mut PlatformState,
        services: &mut SharedServices,
    ) -> PollSummary {
        let mut ctx = Context::new(env, platform, services);
        // The tree root (or a window's single content root) is always declared.
        let (lifecycle, env_update) = self.poll_node(root, &mut ctx, changed);
        let mut result = match lifecycle {
            Lifecycle::Keep { update, next_poll } | Lifecycle::Enter { update, next_poll } => {
                PollSummary { update, next_poll }
            }
            Lifecycle::FinishExit => unreachable!("poll roots cannot be retiring children"),
        };
        if result.update.contains(UpdateResult::LAYOUT) {
            // Descendants have already propagated to this root. Complete its boundary once.
            self.invalidate_node(root, UpdateResult::LAYOUT);
        }
        // Environment dependencies were applied independently to each cached result.
        // Only widget-requested layout work needs the unconditional ancestor invalidation above.
        result.update |= env_update.update_result();
        result
    }

    // The lifecycle carries widget requests. Selective environment changes are reported
    // separately because they must not trigger blanket ancestor layout invalidation.
    fn poll_node(
        &mut self,
        id: NodeId,
        ctx: &mut Context,
        changed: EnvMask,
    ) -> (Lifecycle, InvalidatedCaches) {
        let node = self.node_ref_mut(id).expect("live poll tree");
        if node.is_window() {
            return (Lifecycle::default(), InvalidatedCaches::empty());
        }

        let (response, membership_changed, mut env_update, mut update, mut next_poll) = self
            .with_body_mut(id, |tree, body| {
                let mut membership_changed = false;
                let mut env_update = InvalidatedCaches::empty();
                let mut update = UpdateResult::empty();
                let mut next_poll = NextPoll::Wait;
                body.retain_children(&mut |child| {
                    let (result, child_env_update) = tree.poll_node(child, ctx, changed);
                    env_update |= child_env_update;
                    membership_changed |= !matches!(result, Lifecycle::Keep { .. });
                    match result {
                        Lifecycle::Keep {
                            update: child_update,
                            next_poll: child_poll,
                        }
                        | Lifecycle::Enter {
                            update: child_update,
                            next_poll: child_poll,
                        } => {
                            update |= child_update;
                            next_poll = next_poll.merge(child_poll);
                            true
                        }
                        Lifecycle::FinishExit => {
                            tree.remove_reverse_scan_order(child, &mut |_| {
                                debug_assert!(false, "exiting subtree must not contain windows");
                            });
                            false
                        }
                    }
                });
                let info = tree
                    .node_ref_mut(id)
                    .expect("children cannot remove their parent")
                    .take_poll_info(membership_changed);
                let response = body.poll(info, ctx);
                (response, membership_changed, env_update, update, next_poll)
            });

        let node = self.node_ref_mut(id).expect("live poll node");
        let (local_update, local_poll, entered) = match response {
            Lifecycle::Keep { update, next_poll } => (update, next_poll, false),
            Lifecycle::Enter { update, next_poll } => (update, next_poll, node.enter()),
            Lifecycle::FinishExit if node.is_exiting() => {
                return (Lifecycle::FinishExit, InvalidatedCaches::empty());
            }
            Lifecycle::FinishExit => (UpdateResult::empty(), NextPoll::Wait, false),
        };
        if membership_changed || entered {
            update |= UpdateResult::LAYOUT;
        }
        node.invalidate_env(changed, &mut env_update);
        // Hidden widgets can invalidate local caches and wake the Window. Their work
        // doesn't affect the visible layout or request a redraw until they participate.
        node.invalidate(local_update | (update & UpdateResult::LAYOUT));
        update |= local_update;
        next_poll = next_poll.merge(local_poll);
        if !node.is_participating() {
            update = UpdateResult::empty();
            env_update = InvalidatedCaches::empty();
        }
        let lifecycle = if entered {
            Lifecycle::Enter { update, next_poll }
        } else {
            Lifecycle::Keep { update, next_poll }
        };
        (lifecycle, env_update)
    }
}
