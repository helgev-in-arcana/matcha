//! Measurement, relative placement, child geometry queries, and layout cache management.

use nalgebra::Matrix4;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::metrics::{Bounds, Constraints, Measured, Point, Position};
use crate::services::Services;
use crate::services::platform::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::ChildLayout;

/// Results consumed and placement performed by a single geometry callback.
#[derive(Default)]
pub(crate) struct ChildGeometry {
    pub dependencies: EnvMask,
    pub placed: bool,
}

impl ChildLayout for ChildGeometry {
    fn measure(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        constraints: Constraints,
        ctx: &mut Context,
    ) -> Measured {
        let (measured, geometry) = measure_node(tree, id, constraints, ctx);
        self.dependencies |= geometry.dependencies;
        self.placed |= geometry.placed;
        measured
    }

    /// Place the child using bounds in its own coordinates and an affine mapping to its parent.
    fn layout(&mut self, tree: &mut Tree, id: NodeId, position: Position, ctx: &mut Context) {
        self.dependencies |= layout_node(tree, id, position, ctx);
        self.placed = true;
    }

    /// Test the child's own shape in parent-local coordinates. Returns `None` when
    /// the child has no placement or the point cannot be mapped into its coordinates.
    fn is_inside(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        point: Point,
        ctx: &mut Context,
    ) -> Option<bool> {
        // Placement can reflect an earlier layout, even if no child callback runs here.
        self.dependencies |= EnvMask::VIEWPORT_SIZE;
        let node = tree.node_ref(id).expect("live child");
        if node.is_exiting() {
            return Some(false);
        }
        let placement = node.placement()?;
        let point = placement.local_point(point)?;
        let (inside, reads) =
            ctx.observe_env_reads(|ctx| node.body().is_inside(placement.bounds(), point, ctx));
        self.dependencies |= reads;
        Some(inside)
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

pub(crate) fn layout_subtree(
    tree: &mut Tree,
    root: NodeId,
    bounds: Bounds,
    env: FrameEnv,
    platform: &PlatformState,
    services: &mut SharedServices,
) {
    let mut ctx = Context::new(env, Some(platform), services);
    layout_node(
        tree,
        root,
        Position {
            bounds,
            affine: Matrix4::identity(),
        },
        &mut ctx,
    );
}

#[cfg(test)]
pub(crate) fn measure_subtree(
    tree: &mut Tree,
    id: NodeId,
    constraints: Constraints,
    env: FrameEnv,
    platform: &PlatformState,
    services: &mut SharedServices,
) -> Measured {
    let mut ctx = Context::new(env, Some(platform), services);
    measure_node(tree, id, constraints, &mut ctx).0
}

#[cfg(test)]
pub(crate) fn measure_node_for_test(
    tree: &mut Tree,
    id: NodeId,
    constraints: Constraints,
    ctx: &mut Context,
) -> Measured {
    measure_node(tree, id, constraints, ctx).0
}

#[cfg(test)]
pub(crate) fn layout_node_for_test(
    tree: &mut Tree,
    id: NodeId,
    position: Position,
    ctx: &mut Context,
) {
    layout_node(tree, id, position, ctx);
}

fn layout_node(tree: &mut Tree, id: NodeId, position: Position, ctx: &mut Context) -> EnvMask {
    let Some(node) = tree.node_ref_mut(id) else {
        return EnvMask::empty();
    };
    // Direct roots (including a Window's content) have no Children iterator to filter them.
    if !node.is_participating() {
        return EnvMask::empty();
    }
    node.set_placement(position);

    // Movement changes placement but does not invalidate the children's local layout.
    let env = ctx.geometry_environment();
    if let Some(dependencies) = node.caches().cached_layout(position.bounds, &env) {
        return dependencies;
    }

    let mut geometry = ChildGeometry::default();
    let ((), reads) = tree.with_body(id, |tree, body| {
        ctx.observe_env_reads(|ctx| body.layout(position.bounds, tree, &mut geometry, ctx))
    });
    let node = tree
        .node_ref_mut(id)
        .expect("tree cannot be changed during layout");
    let dependencies = reads | geometry.dependencies;
    node.caches_mut()
        .store_layout(position.bounds, env, dependencies);
    dependencies
}

fn measure_node(
    tree: &mut Tree,
    id: NodeId,
    constraints: Constraints,
    ctx: &mut Context,
) -> (Measured, ChildGeometry) {
    let node = tree.node_ref_mut(id).expect("live measured node");
    let env = ctx.geometry_environment();
    if let Some((measured, dependencies)) = node.caches().cached_measure(constraints, &env) {
        return (
            measured,
            ChildGeometry {
                dependencies,
                placed: false,
            },
        );
    }

    let mut geometry = ChildGeometry::default();
    let (measured, reads) = tree.with_body(id, |tree, body| {
        ctx.observe_env_reads(|ctx| body.measure(constraints, tree, &mut geometry, ctx))
    });
    let node = tree
        .node_ref_mut(id)
        .expect("tree cannot be changed during measurement");
    geometry.dependencies |= reads;
    geometry.dependencies = node.caches_mut().store_measure(
        constraints,
        env,
        measured,
        geometry.dependencies,
        geometry.placed,
    );
    (measured, geometry)
}
