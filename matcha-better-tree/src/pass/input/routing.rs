//! Stateless tree targeting, active path queries, path-presence diffing, and event dispatch.

use matcha_window::event::device_event::DeviceEvent;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::layer::DetachedLayer;
use crate::metrics::Bounds;
use crate::provide::InheritedScope;
use crate::tree::Tree;
use crate::widget::MouseRay;
use crate::widget::input::{InputEffect, PointerCapture, Presence, Propagation, WidgetEvent};
use crate::widget::lifecycle::Dirty;

/// Active detached layer portals under a window root, in strict pre-order DFS declaration order.
#[derive(Default)]
pub(super) struct ActivePortals {
    pub background: Vec<NodeId>,
    pub overlay: Vec<NodeId>,
}

pub(super) fn collect_active_portals(tree: &Tree, root: NodeId) -> ActivePortals {
    fn visit(tree: &Tree, id: NodeId, out: &mut ActivePortals) {
        let Some(node) = tree.node_ref(id) else {
            return;
        };
        if !node.is_active() || node.is_window() {
            return;
        }
        if let Some(layer) = node.detached_layer() {
            match layer {
                DetachedLayer::Background => out.background.push(id),
                DetachedLayer::Overlay => out.overlay.push(id),
            }
        }
        for child in node.body().child_ids() {
            visit(tree, child, out);
        }
    }

    let mut portals = ActivePortals::default();
    visit(tree, root, &mut portals);
    portals
}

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

/// Return the active visual/event dispatch path `[visual_root, ..., target]` if `target`
/// is live, active, and belongs to `window_root` (every logical ancestor up to `window_root`
/// is active and no nested `Window` boundary is crossed).
///
/// `visual_root` is either `window_root` (for `Default` nodes) or the content root child of
/// the nearest enclosing detached layer portal. Portal wrapper nodes themselves are never
/// included in a visual path.
pub(super) fn active_visual_path(
    tree: &Tree,
    window_root: NodeId,
    target: NodeId,
) -> Option<Vec<NodeId>> {
    let mut visual_path = Vec::new();
    let mut hit_portal = false;
    let mut reached_window_root = false;

    for id in active_ancestors(tree, target) {
        let node = tree.node_ref(id)?;
        if node.is_detached_layer() {
            if visual_path.is_empty() {
                return None;
            }
            hit_portal = true;
        } else if !hit_portal {
            visual_path.push(id);
        }

        if id == window_root {
            reached_window_root = true;
            break;
        }
    }

    if !reached_window_root || visual_path.is_empty() {
        return None;
    }
    visual_path.reverse();
    Some(visual_path)
}

/// Reverse paint order: frontmost child's subtree first, then this widget itself,
/// governed by each widget's [`HitPolicy`](crate::widget::HitPolicy).
/// Assumes parent content is behind children.
fn hit_path_from_leaf(
    tree: &Tree,
    id: NodeId,
    ray: MouseRay,
    ctx: &mut Context,
) -> Option<Vec<NodeId>> {
    let node = tree.node_ref(id)?;
    // Retiring widgets still paint, but the entire subtree stops receiving new input.
    if !node.is_active() || node.is_window() || node.is_detached_layer() {
        return None;
    }
    let mut scoped = ctx.unobserved();
    let placement = node.placement()?;
    let ray = placement.local_ray(ray)?;
    let policy = node.body().hit_policy();

    if policy.clips_children() && !node.body().hit_test(placement.bounds(), ray, &mut scoped) {
        return None;
    }

    let body = node.body();
    if let Some(provided) = body.provided_value() {
        let mut child_ctx = scoped.reborrow().with_provided(provided);
        for index in (0..body.child_count()).rev() {
            let child = body.child_id_at_z_order_index(index);
            if let Some(mut path) = hit_path_from_leaf(tree, child, ray, &mut child_ctx) {
                path.push(id);
                return Some(path);
            }
        }
    } else {
        for index in (0..body.child_count()).rev() {
            let child = body.child_id_at_z_order_index(index);
            if let Some(mut path) = hit_path_from_leaf(tree, child, ray, &mut scoped) {
                path.push(id);
                return Some(path);
            }
        }
    }

    // A clipping widget already tested this point before visiting its children.
    (policy.hits_self()
        && (policy.clips_children() || node.body().hit_test(placement.bounds(), ray, &mut scoped)))
    .then(|| vec![id])
}

fn hit_test_portal_list(
    tree: &Tree,
    portals: &[NodeId],
    ray: MouseRay,
    ctx: &mut Context,
) -> Option<Vec<NodeId>> {
    for &portal_id in portals.iter().rev() {
        let Some(portal) = tree.node_ref(portal_id) else {
            continue;
        };
        let inherited = InheritedScope::resolve_ancestors(tree, portal_id);
        let mut portal_ctx = ctx.unobserved().with_inherited(inherited);
        for content_id in portal.body().child_ids().rev() {
            if let Some(mut path) = hit_path_from_leaf(tree, content_id, ray, &mut portal_ctx) {
                path.reverse();
                return Some(path);
            }
        }
    }
    None
}

/// Hit-test `ray` in strict reverse paint order (`Overlay` -> `Default` -> `Background`)
/// and return the resulting `[visual_root, ..., target]` path (empty on miss).
pub(super) fn hit_test_path(
    tree: &Tree,
    root: NodeId,
    ray: MouseRay,
    ctx: &mut Context,
) -> Vec<NodeId> {
    let portals = collect_active_portals(tree, root);
    if let Some(path) = hit_test_portal_list(tree, &portals.overlay, ray, ctx) {
        return path;
    }
    let root_inherited = InheritedScope::resolve_ancestors(tree, root);
    let mut root_ctx = ctx.unobserved().with_inherited(root_inherited);
    if let Some(mut path) = hit_path_from_leaf(tree, root, ray, &mut root_ctx) {
        path.reverse();
        return path;
    }
    hit_test_portal_list(tree, &portals.background, ray, ctx).unwrap_or_default()
}

fn presence_in_path(path: &[NodeId], id: NodeId) -> Presence {
    if path.last() == Some(&id) {
        Presence::Direct
    } else if path.contains(&id) {
        Presence::Descendant
    } else {
        Presence::None
    }
}

pub(super) fn notify_if_present(
    tree: &mut Tree,
    id: NodeId,
    event: WidgetEvent,
    ctx: &mut Context,
) -> Dirty {
    if tree.node_ref(id).is_none() {
        return Dirty::empty();
    }
    let inherited = InheritedScope::resolve_ancestors(tree, id);
    let Some(node) = tree.node_ref_mut(id) else {
        return Dirty::empty();
    };
    let mut node_ctx = ctx.for_focus_node(id).with_inherited(inherited);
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
    make_event: impl Fn(Presence) -> WidgetEvent,
    ctx: &mut Context,
) -> Dirty {
    if old_path == new_path {
        return Dirty::empty();
    }
    let mut update = Dirty::empty();
    // Notify leaving nodes first (leaf -> root).
    for &id in old_path.iter().rev() {
        if !new_path.contains(&id) {
            update |= notify_if_present(tree, id, make_event(Presence::None), ctx);
        }
    }
    // Notify entering or presence-changing nodes (root -> leaf).
    for &id in new_path {
        let old = presence_in_path(old_path, id);
        let new = if new_path.last() == Some(&id) {
            Presence::Direct
        } else {
            Presence::Descendant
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
        local_event = local_event.to_local(placement.affine_inverse());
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
) -> Option<InputEffect> {
    let ids = active_visual_path(tree, root, id)?;
    let (bounds, local_event) = local_event_for_path(tree, &ids, event)?;
    let inherited = InheritedScope::resolve_ancestors(tree, id);
    let mut node_ctx = ctx.for_focus_node(id).with_inherited(inherited);
    let response = tree
        .node_ref_mut(id)?
        .body_mut()
        .input(bounds, &local_event, &mut node_ctx);
    if !response.dirty.is_empty() {
        tree.invalidate_node(id, response.dirty);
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
) -> InputEffect {
    if ids.is_empty() {
        return InputEffect::default();
    }
    let mut local_event = event.clone();
    let mut scope = InheritedScope::resolve_ancestors(tree, ids[0]);
    let mut path = Vec::with_capacity(ids.len());
    for &id in ids {
        let Some(node) = tree.node_ref(id) else {
            return InputEffect::default();
        };
        let Some(placement) = node.placement() else {
            return InputEffect::default();
        };
        let node_scope = scope.clone();
        scope = scope.push_if_provided(node.provided_value());
        local_event = local_event.to_local(placement.affine_inverse());
        path.push((id, placement.bounds(), local_event.clone(), node_scope));
    }

    let mut result = InputEffect::default();
    let mut deepest_changed: Option<usize> = None;
    let preview = (0..path.len()).map(|index| (index, InputPhase::Preview));
    let bubble = (0..path.len())
        .rev()
        .map(|index| (index, InputPhase::Bubble));
    for (index, phase) in preview.chain(bubble) {
        let (id, bounds, event, node_scope) = &path[index];
        let widget = tree
            .node_ref_mut(*id)
            .expect("input callbacks cannot remove nodes")
            .body_mut();
        let mut node_ctx = ctx.for_focus_node(*id).with_inherited(node_scope.clone());
        let response = match phase {
            InputPhase::Preview => widget.preview_input(*bounds, event, &mut node_ctx),
            InputPhase::Bubble => widget.input(*bounds, event, &mut node_ctx),
        };
        result.dirty |= response.dirty;
        if response.dirty.contains(Dirty::RENDER) {
            tree.invalidate_node(*id, Dirty::RENDER);
        }
        if response.dirty.contains(Dirty::LAYOUT) {
            deepest_changed = Some(deepest_changed.map_or(index, |old| old.max(index)));
        }
        on_delivery(*id, phase, response.capture);
        if response.propagation == Propagation::Stop {
            result.propagation = Propagation::Stop;
            break;
        }
    }

    // All layout requests lie on the hit path, so the deepest one covers them all,
    // including ancestors whose input callback was skipped by Stop.
    if let Some(last) = deepest_changed {
        tree.invalidate_node(path[last].0, Dirty::LAYOUT);
    }

    result
}
