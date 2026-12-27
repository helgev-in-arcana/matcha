//! Measurement, relative placement, child geometry queries, and layout cache management.

use nalgebra::Matrix4;

use super::{LayerRoot, portal_roots};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv, ReadRecorder};
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::provide::{InheritedScope, ProvidedValue};
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::MouseRay;

/// Environment and inherited dependencies of child geometry consumed by one widget callback.
#[derive(Default)]
pub(crate) struct ChildGeometry {
    pub dependencies: ReadRecorder,
}

impl ChildGeometry {
    /// Include reads from child geometry, except for values supplied inside this subtree.
    fn observe<R>(
        ctx: &mut Context,
        provided: Option<ProvidedValue>,
        callback: impl FnOnce(&mut Self, &mut Context<'_>) -> R,
    ) -> (R, ReadRecorder) {
        let provided_ty = provided.as_ref().map(ProvidedValue::type_id);
        let mut geometry = Self::default();
        let (result, mut reads) = ctx.with_child_scope(provided, |ctx| {
            ctx.observe_reads(|ctx| callback(&mut geometry, ctx))
        });
        reads.merge_recorder(&geometry.dependencies);
        if let Some(ty) = provided_ty {
            reads.remove_inherited(ty);
        }
        (result, reads)
    }

    pub fn measure(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        constraints: Constraints,
        ctx: &mut Context,
    ) -> Measured {
        let node = tree.node_ref(id).expect("live measured node");
        let env = ctx.geometry_environment();
        let anchor = ctx.anchor_bits();
        if let Some((measured, dependencies)) =
            node.caches().cached_measure(constraints, &env, anchor)
        {
            self.dependencies.merge_deps(dependencies);
            return measured;
        }

        let (measured, reads) = tree.with_body(id, |tree, body| {
            Self::observe(ctx, body.branch().provided_value(), |geometry, ctx| {
                body.measure(constraints, tree, geometry, ctx)
            })
        });
        let dependencies = reads.into_deps(anchor);
        self.dependencies.merge_deps(&dependencies);
        let node = tree
            .node_ref_mut(id)
            .expect("tree cannot be changed during measurement");
        node.caches_mut()
            .store_measure(constraints, env, measured, dependencies);
        measured
    }

    /// Place the child using bounds in its own coordinates and an affine mapping to its parent.
    pub fn layout(&mut self, tree: &mut Tree, id: NodeId, position: Position, ctx: &mut Context) {
        layout_node(tree, id, position, ctx, Some(&mut self.dependencies));
    }

    pub fn hit_test(
        &mut self,
        tree: &mut Tree,
        id: NodeId,
        ray: MouseRay,
        ctx: &mut Context,
    ) -> Option<bool> {
        // Placement can reflect an earlier layout, even if no child callback runs here.
        self.dependencies.record_env(EnvMask::VIEWPORT_SIZE);
        let node = tree.node_ref(id).expect("live child");
        if node.is_exiting() {
            return Some(false);
        }
        let placement = node.placement()?;
        let local_ray = placement.local_ray(ray)?;
        let (hit, reads) = ctx.observe_reads(|ctx| {
            node.body()
                .widget()
                .hit_test(placement.bounds(), local_ray, ctx)
        });
        self.dependencies.merge_recorder(&reads);
        Some(hit)
    }
}

pub(crate) fn layout_subtree(
    tree: &mut Tree,
    root: NodeId,
    bounds: Bounds,
    env: FrameEnv,
    platform: &PlatformState,
    services: &mut SharedServices,
) {
    let root_inherited = InheritedScope::resolve_ancestors(tree, root);
    let mut ctx = Context::new(env, Some(platform), services).with_inherited(root_inherited);
    let root_position = Position {
        bounds,
        affine: Matrix4::identity(),
    };
    // layout_node skips detached layers, including a portal at the root.
    layout_node(tree, root, root_position, &mut ctx, None);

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
    collect_direct_portals(
        tree,
        subtree_root,
        Matrix4::identity(),
        None,
        ctx.inherited_scope(),
        &mut portals,
    );
    for entry in portals {
        let mut portal_ctx = ctx
            .reborrow()
            .with_inherited(entry.inherited)
            .with_anchor(entry.anchor);
        layout_node(tree, entry.node, window_position, &mut portal_ctx, None);
        // Nested portals start a new coordinate space, even directly under a portal.
        layout_detached_portals_under(tree, entry.node, window_position, &mut portal_ctx);
    }
}

fn collect_direct_portals(
    tree: &Tree,
    id: NodeId,
    parent_world: Matrix4<f32>,
    parent_anchor: Option<Position>,
    inherited: &InheritedScope,
    out: &mut Vec<LayerRoot>,
) {
    let Some(node) = tree.node_ref(id) else {
        return;
    };
    if !node.is_participating() || node.is_window() {
        return;
    }
    if node.is_detached_layer() {
        out.extend(portal_roots(node, parent_anchor, inherited));
        return;
    }
    let children = node.body().branch().child_ids();
    if children.len() == 0 {
        return;
    }
    let child_inherited = inherited.push_if_provided(node.provided_value());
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
    for child in children {
        collect_direct_portals(tree, child, world, self_anchor, &child_inherited, out);
    }
}

fn layout_node(
    tree: &mut Tree,
    id: NodeId,
    position: Position,
    ctx: &mut Context,
    deps_out: Option<&mut ReadRecorder>,
) {
    let Some(node) = tree.node_ref_mut(id) else {
        return;
    };
    // Direct roots (including a Window's content) have no Children iterator to filter them.
    if !node.is_participating() || node.is_detached_layer() {
        return;
    }
    node.set_placement(position);

    // Movement changes placement but does not invalidate the children's local layout.
    let env = ctx.geometry_environment();
    let anchor = ctx.anchor_bits();
    if let Some(dependencies) = node.caches().cached_layout(position.bounds, &env, anchor) {
        if let Some(out) = deps_out {
            out.merge_deps(dependencies);
        }
        return;
    }

    let (result, reads) = tree.with_body_mut(id, |tree, body| {
        ChildGeometry::observe(ctx, body.branch().provided_value(), |geometry, ctx| {
            body.layout(position.bounds, tree, geometry, ctx)
        })
    });
    let dependencies = reads.into_deps(anchor);
    if let Some(out) = deps_out {
        out.merge_deps(&dependencies);
    }
    let node = tree
        .node_ref_mut(id)
        .expect("tree cannot be changed during layout");
    node.caches_mut()
        .store_layout(position.bounds, env, dependencies, result);
}
