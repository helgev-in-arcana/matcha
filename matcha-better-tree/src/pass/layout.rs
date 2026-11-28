//! Measurement, relative placement, child geometry queries, and layout cache management.

use nalgebra::Matrix4;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::widget::{ChildLayout, MouseRay};

/// Environment dependencies of child geometry consumed by one widget callback.
#[derive(Default)]
pub(crate) struct ChildGeometry {
    pub dependencies: EnvMask,
}

impl ChildLayout for ChildGeometry {
    fn measure(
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
    fn layout(&mut self, tree: &mut Tree, id: NodeId, position: Position, ctx: &mut Context) {
        self.dependencies |= layout_node(tree, id, position, ctx);
    }

    fn hit_test(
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
