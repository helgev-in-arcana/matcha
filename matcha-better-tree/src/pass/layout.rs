//! Measurement, relative placement, child geometry queries, and layout cache management.

use nalgebra::Matrix4;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::tree::node::UiNode;
use crate::widget::MouseRay;

/// Environment dependencies of child geometry consumed by one widget callback.
#[derive(Default)]
pub(crate) struct ChildGeometry {
    pub dependencies: EnvMask,
}

impl ChildGeometry {
    pub fn measure(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        constraints: Constraints,
        ctx: &mut Context,
    ) -> Measured {
        let node = tree.node_ref(id).expect("live measured node");
        let env = ctx.geometry_environment();
        if let Some((measured, dependencies)) = node.caches().cached_measure(constraints, &env) {
            self.dependencies |= dependencies;
            return measured;
        }

        let mut geometry = ChildGeometry::default();
        let (measured, reads) = tree.with_body(id, |tree, body| {
            ctx.observe_env_reads(|ctx| body.measure(constraints, tree, &mut geometry, ctx))
        });
        let node = tree
            .node_ref_mut(id)
            .expect("tree cannot be changed during measurement");
        let dependencies = reads | geometry.dependencies;
        node.caches_mut()
            .store_measure(constraints, env, measured, dependencies);
        self.dependencies |= dependencies;
        measured
    }

    /// Place the child using bounds in its own coordinates and an affine mapping to its parent.
    pub fn layout(&mut self, tree: &mut Tree, id: NodeId, position: Position, ctx: &mut Context) {
        self.dependencies |= layout_node(tree, id, position, ctx);
    }

    pub fn hit_test(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        ray: MouseRay,
        ctx: &mut Context,
    ) -> Option<bool> {
        // Placement can reflect an earlier layout, even if no child callback runs here.
        self.dependencies |= EnvMask::VIEWPORT_SIZE;
        let node = tree.node_ref(id).expect("live child");
        if node.is_exiting() {
            return Some(false);
        }
        let placement = node.placement()?;
        let local_ray = placement.local_ray(ray)?;
        let (hit, reads) =
            ctx.observe_env_reads(|ctx| node.body().hit_test(placement.bounds(), local_ray, ctx));
        self.dependencies |= reads;
        Some(hit)
    }
}

/// Assign root-local bounds and lay out a standalone tree.
pub fn layout(tree: &mut Tree, bounds: Bounds, env: FrameEnv, services: &mut Services) {
    let Some(root) = tree.root() else {
        return;
    };
    let (platform, shared) = services.parts();
    layout_subtree(tree, root, bounds, env, platform, shared);
}

struct PortalLayout {
    portal: NodeId,
    anchor: Option<Position>,
}

pub(crate) fn layout_subtree(
    tree: &mut Tree,
    root: NodeId,
    bounds: Bounds,
    env: FrameEnv,
    platform: &PlatformState,
    services: &mut SharedServices,
) {
    let mut ctx = Context::new(env, Some(platform), services);
    let root_position = Position {
        bounds,
        affine: Matrix4::identity(),
    };
    let root_is_detached = tree.node_ref(root).is_some_and(UiNode::is_detached_layer);

    // Pass 1: Lay out the Default tree (skipping detached layer portals).
    if !root_is_detached {
        layout_node(tree, root, root_position, &mut ctx);
    }

    // Pass 2: Lay out detached layer portals in declaration order with window bounds
    // and their logical parent's composed window-space anchor.
    layout_detached_portals_under(tree, root, root_position, &mut ctx);
}

fn layout_detached_portals_under(
    tree: &mut Tree,
    subtree_root: NodeId,
    window_position: Position,
    ctx: &mut Context,
) {
    let mut portals = Vec::new();
    collect_direct_portals(tree, subtree_root, Matrix4::identity(), None, &mut portals);
    for entry in portals {
        layout_portal_node(tree, entry.portal, entry.anchor, window_position, ctx);
    }
}

fn collect_direct_portals(
    tree: &Tree,
    id: NodeId,
    parent_world: Matrix4<f32>,
    parent_anchor: Option<Position>,
    out: &mut Vec<PortalLayout>,
) {
    let Some(node) = tree.node_ref(id) else {
        return;
    };
    if !node.is_participating() || node.is_window() {
        return;
    }
    if node.is_detached_layer() {
        out.push(PortalLayout {
            portal: id,
            anchor: parent_anchor,
        });
        return;
    }
    let (world, self_anchor) = match node.placement() {
        Some(placement) => {
            let world = parent_world * placement.affine();
            let anchor = Position {
                bounds: placement.bounds(),
                affine: world,
            };
            (world, Some(anchor))
        }
        None => (parent_world, None),
    };
    for child in node.body().child_ids() {
        collect_direct_portals(tree, child, world, self_anchor, out);
    }
}

fn layout_portal_node(
    tree: &mut Tree,
    portal_id: NodeId,
    anchor: Option<Position>,
    window_position: Position,
    ctx: &mut Context,
) {
    let content_count = tree
        .node_ref(portal_id)
        .map_or(0, |node| node.body().child_count());
    for index in 0..content_count {
        let Some(content_id) = tree
            .node_ref(portal_id)
            .map(|node| node.body().child_id(index))
        else {
            break;
        };
        let (is_detached, is_participating) = tree
            .node_ref(content_id)
            .map_or((false, false), |node| {
                (node.is_detached_layer(), node.is_participating())
            });
        if is_detached {
            if is_participating {
                layout_portal_node(tree, content_id, None, window_position, ctx);
            }
        } else {
            let mut portal_ctx = ctx.reborrow().with_anchor(anchor);
            layout_node(tree, content_id, window_position, &mut portal_ctx);
            layout_detached_portals_under(tree, content_id, window_position, ctx);
        }
    }
}

fn layout_node(tree: &mut Tree, id: NodeId, position: Position, ctx: &mut Context) -> EnvMask {
    let Some(node) = tree.node_ref_mut(id) else {
        return EnvMask::empty();
    };
    // Direct roots (including a Window's content) have no Children iterator to filter them.
    if !node.is_participating() || node.is_detached_layer() {
        return EnvMask::empty();
    }
    node.set_placement(position);

    // Movement changes placement but does not invalidate the children's local layout.
    let env = ctx.geometry_environment();
    if let Some(dependencies) = node.caches().cached_layout(position.bounds, &env) {
        return dependencies;
    }

    let mut geometry = ChildGeometry::default();
    let (result, reads) = tree.with_body_mut(id, |tree, body| {
        ctx.observe_env_reads(|ctx| body.layout(position.bounds, tree, &mut geometry, ctx))
    });
    let node = tree
        .node_ref_mut(id)
        .expect("tree cannot be changed during layout");
    let dependencies = reads | geometry.dependencies;
    node.caches_mut()
        .store_layout(position.bounds, env, dependencies, result);
    dependencies
}
