//! Stateless tree targeting, active path queries, path-presence diffing, and event dispatch.

use matcha_window::event::device_event::DeviceEvent;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::metrics::{Bounds, Point};
use crate::tree::Tree;
use crate::widget::input::{
    FocusPresence, InputPropagation, InputResult, PointerCapture, PointerPresence, WidgetEvent,
};
use crate::widget::lifecycle::UpdateResult;

/// Walk toward the root until a missing, inactive or window node ends the path.
pub(super) fn active_ancestors(tree: &Tree, target: NodeId) -> impl Iterator<Item = NodeId> + '_ {
    let mut next = Some(target);
    std::iter::from_fn(move || {
        let id = next.take()?;
        let node = tree.node_ref(id)?;
        if !node.is_active() || node.is_window() {
            return None;
        }
        next = node.parent();
        Some(id)
    })
}

pub(super) fn is_live_active_in_subtree(tree: &Tree, root: NodeId, id: NodeId) -> bool {
    active_ancestors(tree, id).any(|ancestor| ancestor == root)
}

pub(super) fn active_ancestor_path(
    tree: &Tree,
    root: NodeId,
    target: NodeId,
) -> Option<Vec<NodeId>> {
    let mut path = Vec::new();
    for id in active_ancestors(tree, target) {
        path.push(id);
        if id == root {
            path.reverse();
            return Some(path);
        }
    }
    None
}

/// Reverse paint order: frontmost child's subtree first, then this widget itself,
/// governed by each widget's [`HitPolicy`](crate::widget::HitPolicy).
/// Assumes parent content is behind children.
fn hit_path_from_leaf(
    tree: &Tree,
    id: NodeId,
    point: Point,
    ctx: &mut Context,
) -> Option<Vec<NodeId>> {
    let node = tree.node_ref(id)?;
    // Retiring widgets still paint, but the entire subtree stops receiving new input.
    if !node.is_active() || node.is_window() {
        return None;
    }
    let mut scoped = ctx.unobserved();
    let placement = node.placement()?;
    let point = placement.local_point(point)?;
    let policy = node.body().hit_policy();

    if policy.clips_children()
        && !node
            .body()
            .is_inside(placement.bounds(), point, &mut scoped)
    {
        return None;
    }

    let body = node.body();
    for index in (0..body.child_count()).rev() {
        let child = body.child_id_at_z_order_index(index);
        if let Some(mut path) = hit_path_from_leaf(tree, child, point, &mut scoped) {
            path.push(id);
            return Some(path);
        }
    }

    // A clipping widget already tested this point before visiting its children.
    (policy.hits_self()
        && (policy.clips_children()
            || node
                .body()
                .is_inside(placement.bounds(), point, &mut scoped)))
    .then(|| vec![id])
}

/// Hit-test `point` from `root` and return the resulting `root -> target` path (empty on miss).
pub(super) fn hit_test_path(
    tree: &Tree,
    root: NodeId,
    point: Point,
    ctx: &mut Context,
) -> Vec<NodeId> {
    let mut path = hit_path_from_leaf(tree, root, point, ctx).unwrap_or_default();
    path.reverse();
    path
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PathPresence {
    None,
    Descendant,
    Direct,
}

impl PathPresence {
    pub fn into_pointer(self) -> PointerPresence {
        match self {
            Self::None => PointerPresence::None,
            Self::Descendant => PointerPresence::Descendant,
            Self::Direct => PointerPresence::Direct,
        }
    }

    pub fn into_focus(self) -> FocusPresence {
        match self {
            Self::None => FocusPresence::None,
            Self::Descendant => FocusPresence::Descendant,
            Self::Direct => FocusPresence::Direct,
        }
    }
}

fn presence_in_path(path: &[NodeId], id: NodeId) -> PathPresence {
    if path.last() == Some(&id) {
        PathPresence::Direct
    } else if path.contains(&id) {
        PathPresence::Descendant
    } else {
        PathPresence::None
    }
}

pub(super) fn notify_if_present(
    tree: &mut Tree,
    id: NodeId,
    event: WidgetEvent,
    ctx: &mut Context,
) -> UpdateResult {
    let Some(node) = tree.node_ref_mut(id) else {
        return UpdateResult::empty();
    };
    let mut node_ctx = ctx.for_focus_node(id);
    let flags = node.body_mut().notify(event, &mut node_ctx);
    if !flags.is_empty() {
        tree.invalidate_node(id, flags);
    }
    flags
}

/// Diff `old_path` against `new_path` and notify leaving nodes (leaf -> root) followed by
/// entering or presence-changing nodes (root -> leaf).
pub(super) fn diff_and_notify_path(
    tree: &mut Tree,
    old_path: &[NodeId],
    new_path: &[NodeId],
    make_event: impl Fn(PathPresence) -> WidgetEvent,
    ctx: &mut Context,
) -> UpdateResult {
    if old_path == new_path {
        return UpdateResult::empty();
    }
    let mut update = UpdateResult::empty();
    // Notify leaving nodes first (leaf -> root).
    for &id in old_path.iter().rev() {
        if !new_path.contains(&id) {
            update |= notify_if_present(tree, id, make_event(PathPresence::None), ctx);
        }
    }
    // Notify entering or presence-changing nodes (root -> leaf).
    for &id in new_path {
        let old = presence_in_path(old_path, id);
        let new = if new_path.last() == Some(&id) {
            PathPresence::Direct
        } else {
            PathPresence::Descendant
        };
        if new != old {
            update |= notify_if_present(tree, id, make_event(new), ctx);
        }
    }
    update
}

pub(super) fn local_event_for_path(
    tree: &Tree,
    ids: &[NodeId],
    event: &DeviceEvent,
) -> Option<(Bounds, DeviceEvent)> {
    let mut local_event = event.clone();
    let mut last_bounds = None;
    for &id in ids {
        let placement = tree.node_ref(id)?.placement()?;
        local_event = local_event.transform(placement.affine());
        last_bounds = Some(placement.bounds());
    }
    Some((last_bounds?, local_event))
}

/// Deliver `event` directly to a single active node `id` within `root`'s subtree.
pub(super) fn deliver_direct(
    tree: &mut Tree,
    root: NodeId,
    id: NodeId,
    event: &DeviceEvent,
    ctx: &mut Context,
) -> Option<InputResult> {
    let ids = active_ancestor_path(tree, root, id)?;
    let (bounds, local_event) = local_event_for_path(tree, &ids, event)?;
    let mut node_ctx = ctx.for_focus_node(id);
    let response = tree
        .node_ref_mut(id)?
        .body_mut()
        .input(bounds, &local_event, &mut node_ctx);
    if !response.update.is_empty() {
        tree.invalidate_node(id, response.update);
    }
    Some(response)
}

#[derive(Clone, Copy)]
pub(super) enum InputPhase {
    Preview,
    Bubble,
}

/// Dispatch `preview_input` (root -> target) followed by `input` (target -> root) along `ids`.
pub(super) fn dispatch_normal_path(
    tree: &mut Tree,
    ids: &[NodeId],
    event: &DeviceEvent,
    ctx: &mut Context,
    mut on_delivery: impl FnMut(NodeId, InputPhase, PointerCapture),
) -> InputResult {
    if ids.is_empty() {
        return InputResult::default();
    }
    let mut local_event = event.clone();
    let mut path = Vec::with_capacity(ids.len());
    for &id in ids {
        let Some(placement) = tree.node_ref(id).and_then(|node| node.placement()) else {
            return InputResult::default();
        };
        local_event = local_event.transform(placement.affine());
        path.push((id, placement.bounds(), local_event.clone()));
    }

    let mut result = InputResult::default();
    let mut deepest_changed: Option<usize> = None;
    let preview = (0..path.len()).map(|index| (index, InputPhase::Preview));
    let bubble = (0..path.len())
        .rev()
        .map(|index| (index, InputPhase::Bubble));
    for (index, phase) in preview.chain(bubble) {
        let (id, bounds, event) = &path[index];
        let widget = tree
            .node_ref_mut(*id)
            .expect("input callbacks cannot remove nodes")
            .body_mut();
        let mut node_ctx = ctx.for_focus_node(*id);
        let response = match phase {
            InputPhase::Preview => widget.preview_input(*bounds, event, &mut node_ctx),
            InputPhase::Bubble => widget.input(*bounds, event, &mut node_ctx),
        };
        result.update |= response.update;
        if response.update.contains(UpdateResult::RENDER) {
            tree.invalidate_node(*id, UpdateResult::RENDER);
        }
        if response.update.contains(UpdateResult::LAYOUT) {
            deepest_changed = Some(deepest_changed.map_or(index, |old| old.max(index)));
        }
        on_delivery(*id, phase, response.capture);
        if response.propagation == InputPropagation::Stop {
            result.propagation = InputPropagation::Stop;
            break;
        }
    }

    // All layout requests lie on the hit path, so the deepest one covers them all,
    // including ancestors whose input callback was skipped by Stop.
    if let Some(last) = deepest_changed {
        tree.invalidate_node(path[last].0, UpdateResult::LAYOUT);
    }

    result
}
