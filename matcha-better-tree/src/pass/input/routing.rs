//! Stateless tree targeting, active path queries, path-presence diffing, and event dispatch.

use matcha_window::event::device_event::DeviceEvent;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::layer::{DepthLoad, DepthSettings, DetachedLayer, Layer};
use crate::metrics::Bounds;
use crate::tree::Tree;
use crate::tree::node::UiNode;
use crate::widget::MouseRay;
use crate::widget::input::{InputEffect, PointerCapture, Presence, Propagation, WidgetEvent};
use crate::widget::lifecycle::Dirty;

/// Active detached layer portals under a window root, in strict pre-order DFS declaration order.
#[derive(Default)]
pub(super) struct ActivePortals {
    background: Vec<NodeId>,
    overlay: Vec<NodeId>,
}

impl ActivePortals {
    pub(super) fn paint_order(&self, layer: DetachedLayer, portal: NodeId) -> (Layer, usize) {
        let (layer, siblings) = match layer {
            DetachedLayer::Background => (Layer::Background, &self.background),
            DetachedLayer::Overlay => (Layer::Overlay, &self.overlay),
        };
        let order = siblings.iter().position(|&id| id == portal).unwrap_or(0);
        (layer, order)
    }
}

/// Retiring nodes can still paint. Input stops at them and at nested windows.
pub(super) fn active_node(tree: &Tree, id: NodeId) -> Option<&UiNode> {
    tree.node_ref(id)
        .filter(|node| node.accepts_input() && !node.is_window())
}

/// Visit the logical subtree in declaration order, including detached portals.
pub(super) fn visit_active(tree: &Tree, id: NodeId, visit: &mut impl FnMut(NodeId, &UiNode)) {
    let Some(node) = active_node(tree, id) else {
        return;
    };
    visit(id, node);
    for child in node.child_ids() {
        visit_active(tree, child, visit);
    }
}

pub(super) fn collect_active_portals(tree: &Tree, root: NodeId) -> ActivePortals {
    let mut portals = ActivePortals::default();
    fn collect(tree: &Tree, id: NodeId, out: &mut ActivePortals) {
        let Some(node) = active_node(tree, id) else {
            return;
        };
        if node.caches().spatial.is_some_and(|s| !s.has_portals) {
            return;
        }
        match node.detached_layer() {
            Some(DetachedLayer::Background) => out.background.push(id),
            Some(DetachedLayer::Overlay) => out.overlay.push(id),
            None => {}
        }
        for child in node.child_ids() {
            collect(tree, child, out);
        }
    }
    collect(tree, root, &mut portals);
    portals
}

/// Walk from target through root (inclusive), stopping at missing, inactive or window nodes.
pub(super) fn active_ancestors(
    tree: &Tree,
    root: NodeId,
    target: NodeId,
) -> impl Iterator<Item = (NodeId, &UiNode)> {
    let mut next = Some(target);
    std::iter::from_fn(move || {
        let id = next.take()?;
        let node = active_node(tree, id)?;
        if id != root {
            next = node.parent();
        }
        Some((id, node))
    })
}

pub(super) fn is_live_active_in_subtree(tree: &Tree, root: NodeId, id: NodeId) -> bool {
    active_ancestors(tree, root, id).any(|(ancestor, _)| ancestor == root)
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
    let mut path = Vec::new();
    if !walk_visual_path(tree, window_root, target, |id| {
        path.push(id);
        true
    }) {
        return None;
    }
    path.reverse();
    Some(path)
}

/// Visit the visual path from the target up. Beyond a portal, only check that
/// the remaining logical ancestors are active all the way to the window root.
pub(super) fn walk_visual_path(
    tree: &Tree,
    root: NodeId,
    target: NodeId,
    mut visit: impl FnMut(NodeId) -> bool,
) -> bool {
    let mut ancestors = active_ancestors(tree, root, target);
    while let Some((id, node)) = ancestors.next() {
        if node.is_detached_layer() {
            return id != target && (id == root || ancestors.any(|(id, _)| id == root));
        }
        if !visit(id) {
            return false;
        }
        if id == root {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct Hit {
    node: NodeId,
    t: f32,
}

// Candidates arrive in reverse paint order, so equal depths keep the first hit.
// A subtree returns only its best candidate. Parents remain fallbacks even if
// their own plane would have been closer than a hit descendant.
fn consider(best: &mut Option<Hit>, candidate: Hit, depth_test: bool) -> bool {
    if best.is_none_or(|previous| candidate.t < previous.t) {
        *best = Some(candidate);
    }
    !depth_test || candidate.t == 0.0
}

/// A visual path starts at the window root or immediately inside its portal.
pub(super) fn path_layer(tree: &Tree, ids: &[NodeId]) -> Layer {
    ids.first()
        .and_then(|&id| tree.node_ref(id)?.parent())
        .and_then(|id| tree.node_ref(id)?.detached_layer())
        .map(Layer::from)
        .unwrap_or_default()
}

fn path_event(tree: &Tree, ids: &[NodeId], event: &DeviceEvent, ctx: &Context) -> DeviceEvent {
    if let Some(cameras) = ctx.cameras {
        let camera = cameras.get(path_layer(tree, ids));
        event.map_mouse_rays(|ray| camera.ray(ray))
    } else {
        event.clone()
    }
}

fn hit_subtree(
    tree: &Tree,
    id: NodeId,
    ray: MouseRay,
    depth_test: bool,
    limit: f32,
    clip_limits: [f32; 2],
    ctx: &mut Context,
) -> Option<Hit> {
    let node = active_node(tree, id)?;
    if node.is_detached_layer() {
        return None;
    }
    let mut scoped = ctx.unobserved();
    let placement = node.placement()?;
    let ray = placement.local_ray(ray)?;
    if node
        .caches()
        .spatial
        .is_some_and(|s| !s.hit.intersects(ray, limit))
    {
        return None;
    }
    let widget = node.body().widget();
    let policy = widget.input_policy().hit;
    // Screen-space clipping ignores both depth limits. Only the parent uses
    // the projected line. Children and target selection keep the original ray.
    let clip = if policy.clips_children() {
        let line = MouseRay {
            min_t: clip_limits[0],
            max_t: clip_limits[1],
            ..ray
        };
        Some(
            widget
                .hit_test(placement.bounds(), line, &mut scoped)
                .filter(|t| t.is_finite() && *t > clip_limits[0] && *t < clip_limits[1])?,
        )
    } else {
        None
    };
    let hit = scoped.with_child_scope(node.provided_value(), |ctx| {
        let mut best: Option<Hit> = None;
        for child in node.child_ids_in_z_order().rev() {
            // Only siblings can bound one another. A deeper child still
            // suppresses its own parent even when another branch is nearer.
            let limit = best.map_or(ray.max_t, |h| h.t);
            if let Some(hit) = hit_subtree(tree, child, ray, depth_test, limit, clip_limits, ctx)
                && consider(&mut best, hit, depth_test)
            {
                break;
            }
        }
        best
    });
    if hit.is_some() || !policy.hits_self() {
        return hit;
    }
    let t = clip.or_else(|| widget.hit_test(placement.bounds(), ray, &mut scoped))?;
    ray.contains_t(t).then_some(Hit { node: id, t })
}

/// Reverse paint order for hit testing and focus traps. Each portal's content
/// is an independent visual subtree, including when portals are nested.
pub(super) fn front_to_back_roots(tree: &Tree, root: NodeId) -> impl Iterator<Item = NodeId> + '_ {
    layered_roots(tree, root).map(|(_, id)| id)
}

fn layered_roots(tree: &Tree, root: NodeId) -> impl Iterator<Item = (Layer, NodeId)> + '_ {
    let portals = collect_active_portals(tree, root);
    let contents = move |id| {
        let portal = tree.node_ref(id).expect("collected active portal");
        portal.child_ids().rev()
    };
    portals
        .overlay
        .into_iter()
        .rev()
        .flat_map(contents)
        .map(|id| (Layer::Overlay, id))
        .chain([(Layer::Default, root)])
        .chain(
            portals
                .background
                .into_iter()
                .rev()
                .flat_map(contents)
                .map(|id| (Layer::Background, id)),
        )
}

/// Compare roots until crossing a depth clear with a winner. The default root
/// is always visited, even when it has no input, so neither boundary is lost.
pub(super) fn hit_test_path(
    tree: &Tree,
    root: NodeId,
    ray: MouseRay,
    depth: DepthSettings,
    ctx: &mut Context,
) -> Vec<NodeId> {
    let mut best = None;
    let mut previous = Layer::Overlay;
    let mut current = None;
    let mut projected = Some(ray);
    let mut clip_limits = [f32::NEG_INFINITY, f32::INFINITY];
    for (layer, visual_root) in layered_roots(tree, root) {
        if layer != previous && best.is_some() && depth.load(previous) == DepthLoad::Clear {
            break;
        }
        previous = layer;
        if let Some(cameras) = ctx.cameras {
            let camera = cameras.get(layer);
            if current.is_none_or(|prev| !std::ptr::eq(prev, camera)) {
                current = Some(camera);
                projected = camera.ray(ray);
                if let Some(ray) = projected {
                    clip_limits = camera.clip_limits(ray);
                }
            }
        }
        let Some(ray) = projected else { continue };
        let inherited = ctx.inherited_scope().resolve_in_window(tree, visual_root);
        let mut scoped = ctx.unobserved().with_inherited(inherited);
        if let Some(hit) = hit_subtree(
            tree,
            visual_root,
            ray,
            depth.test,
            ray.max_t,
            clip_limits,
            &mut scoped,
        ) && consider(&mut best, hit, depth.test)
        {
            break;
        }
    }
    best.and_then(|hit| active_visual_path(tree, root, hit.node))
        .unwrap_or_default()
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
    let inherited = ctx.inherited_scope().resolve_in_window(tree, id);
    let Some(node) = tree.node_ref_mut(id) else {
        return Dirty::empty();
    };
    let mut node_ctx = ctx.for_focus_node(id).with_inherited(inherited);
    let flags = node.body_mut().widget_mut().notify(event, &mut node_ctx);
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
    // Skip ancestors shared by both paths. The last common node can
    // still change between direct and descendant presence.
    let common = old_path
        .iter()
        .zip(new_path)
        .take_while(|(a, b)| a == b)
        .count();
    let start = common.saturating_sub(1);
    let old_path = &old_path[start..];
    let new_path = &new_path[start..];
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
    ctx: &Context,
) -> Option<(Bounds, DeviceEvent)> {
    let mut local_event = path_event(tree, ids, event, ctx);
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
    let (bounds, local_event) = local_event_for_path(tree, &ids, event, ctx)?;
    let inherited = ctx.inherited_scope().resolve_in_window(tree, id);
    let mut node_ctx = ctx.for_focus_node(id).with_inherited(inherited);
    let response =
        tree.node_ref_mut(id)?
            .body_mut()
            .widget_mut()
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
    let mut local_event = path_event(tree, ids, event, ctx);
    let mut scope = ctx.inherited_scope().resolve_in_window(tree, ids[0]);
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
            .body_mut()
            .widget_mut();
        let mut node_ctx = ctx.for_focus_node(*id).with_inherited(node_scope.clone());
        let response = match phase {
            InputPhase::Preview => widget.preview_input(*bounds, event, &mut node_ctx),
            InputPhase::Bubble => widget.input(*bounds, event, &mut node_ctx),
        };
        result.dirty |= response.dirty;
        let local = response.dirty & (Dirty::RENDER | Dirty::BOUNDS);
        if !local.is_empty() {
            tree.invalidate_node(*id, local);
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
