//! Hit-testing and preview/bubble mouse input dispatch.

use matcha_window::event::device_event::{DeviceEvent, DeviceEventData};
use matcha_window::window::CursorIcon;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::metrics::{Bounds, Point};
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::widget::{InputPropagation, InputResult, UpdateResult};

/// Dispatch a viewport-coordinate mouse event through the hit target's ancestor path.
/// Layout must be current. Focus/capture and non-mouse delivery are separate routes.
pub fn input(
    tree: &mut Tree,
    event: &DeviceEvent,
    env: FrameEnv,
    services: &mut Services,
) -> InputResult {
    let Some(root) = tree.root() else {
        return InputResult::default();
    };
    let (platform, shared) = services.parts_mut();
    input_subtree(tree, root, event, env, platform, shared)
}

pub(crate) fn input_subtree(
    tree: &mut Tree,
    root: NodeId,
    event: &DeviceEvent,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
) -> InputResult {
    if !matches!(event.event(), DeviceEventData::MouseInput { .. }) {
        return InputResult::default();
    }

    let Some([x, y]) = event.mouse_position() else {
        platform.set_cursor_icon(CursorIcon::Default);
        return InputResult::default();
    };
    let root_point = Point { x, y, z: 0.0 };
    let target = {
        let mut ctx = Context::new(env, Some(platform), services);
        hit_test(tree, root, root_point, &mut ctx)
    };
    let Some(target) = target else {
        platform.set_cursor_icon(CursorIcon::Default);
        return InputResult::default();
    };

    // Snapshot the selected path and each node's local event before any callback runs.
    let mut ids = Vec::new();
    let mut current = Some(target);
    while let Some(id) = current {
        let node = tree
            .node_ref(id)
            .expect("hit target and ancestors are live");
        ids.push(id);
        current = if id == root { None } else { node.parent() };
    }
    ids.reverse();
    let mut local_event = event.clone();
    let path: Vec<_> = ids
        .iter()
        .copied()
        .map(|id| {
            let placement = tree
                .node_ref(id)
                .expect("hit path contains live nodes")
                .placement()
                .expect("hit path contains placed nodes");
            local_event = local_event.transform(placement.affine());
            (id, placement.bounds(), local_event.clone())
        })
        .collect();

    let mut result = InputResult::default();
    let mut deepest_changed: Option<usize> = None;
    let preview = (0..path.len()).map(|index| (index, true));
    let bubble = (0..path.len()).rev().map(|index| (index, false));
    {
        let mut ctx = Context::new(env, Some(platform), services);
        for (index, is_preview) in preview.chain(bubble) {
            let (id, bounds, event) = &path[index];
            let widget = tree
                .node_ref_mut(*id)
                .expect("input callbacks cannot remove nodes")
                .body_mut();
            let response = if is_preview {
                widget.preview_input(*bounds, event, &mut ctx)
            } else {
                widget.input(*bounds, event, &mut ctx)
            };
            result.update |= response.update;
            if response.update.contains(UpdateResult::RENDER) {
                tree.invalidate_node(*id, UpdateResult::RENDER);
            }
            if response.update.contains(UpdateResult::LAYOUT) {
                deepest_changed = Some(deepest_changed.map_or(index, |old| old.max(index)));
            }
            if response.propagation == InputPropagation::Stop {
                result.propagation = InputPropagation::Stop;
                break;
            }
        }
    }

    // All layout requests lie on the hit path, so the deepest one covers them all,
    // including ancestors whose input callback was skipped by Stop.
    if let Some(last) = deepest_changed {
        tree.invalidate_node(path[last].0, UpdateResult::LAYOUT);
    }
    resolve_cursor_along_path(tree, &ids, root_point, env, platform, services);
    result
}

/// Map a root-local point down a root-to-node chain, yielding each node's local coordinates.
fn local_points_along_path(
    tree: &Tree,
    nodes: &[NodeId],
    root_point: Point,
) -> Vec<(NodeId, Bounds, Point)> {
    let mut point = root_point;
    let mut mapped = Vec::with_capacity(nodes.len());
    for &id in nodes {
        let Some(node) = tree.node_ref(id) else {
            break;
        };
        let Some(placement) = node.placement() else {
            break;
        };
        let Some(local) = placement.local_point(point) else {
            break;
        };
        point = local;
        mapped.push((id, placement.bounds(), local));
    }
    mapped
}

/// Walk `nodes` (ordered root -> leaf) from leaf to root, picking the first `Some(icon)`
/// from [`Widget::cursor`](crate::widget::Widget::cursor) or falling back to
/// [`CursorIcon::Default`], and write the resolved icon into `platform`.
pub(crate) fn resolve_cursor_along_path(
    tree: &Tree,
    nodes: &[NodeId],
    root_point: Point,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
) -> CursorIcon {
    let icon = {
        let mut ctx = Context::new(env, Some(platform), services);
        let mut scoped = ctx.unobserved();
        let mapped = local_points_along_path(tree, nodes, root_point);
        mapped
            .iter()
            .rev()
            .find_map(|&(id, bounds, point)| {
                let node = tree.node_ref(id)?;
                node.body().cursor(bounds, point, &mut scoped)
            })
            .unwrap_or(CursorIcon::Default)
    };
    platform.set_cursor_icon(icon);
    icon
}

/// Reverse paint order: frontmost child's subtree first, then this widget itself,
/// governed by each widget's [`HitPolicy`](crate::widget::HitPolicy).
/// Assumes parent content is behind children.
fn hit_test(tree: &Tree, id: NodeId, point: Point, ctx: &mut Context) -> Option<NodeId> {
    let node = tree.node_ref(id)?;
    // Retiring widgets still paint, but the entire subtree stops receiving new input.
    if !node.is_active() || node.is_window() {
        return None;
    }
    let mut scoped = ctx.unobserved();
    let placement = node.placement()?;
    let point = placement.local_point(point)?;
    let policy = node.body().hit_policy();

    let inside = if policy.clips_children() {
        let inside = node.body().is_inside(placement.bounds(), point, &mut scoped);
        if !inside {
            return None;
        }
        Some(true)
    } else {
        None
    };

    for index in (0..node.child_count()).rev() {
        let child = node.child_id_at_z_order_index(index);
        if let Some(target) = hit_test(tree, child, point, &mut scoped) {
            return Some(target);
        }
    }

    if !policy.hits_self() {
        return None;
    }

    let is_inside =
        inside.unwrap_or_else(|| node.body().is_inside(placement.bounds(), point, &mut scoped));
    is_inside.then_some(id)
}

#[cfg(test)]
pub(crate) fn hit_test_for_test(
    tree: &Tree,
    id: NodeId,
    point: Point,
    ctx: &mut Context,
) -> Option<NodeId> {
    hit_test(tree, id, point, ctx)
}
