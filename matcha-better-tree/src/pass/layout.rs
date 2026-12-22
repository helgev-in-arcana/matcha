//! Measurement, relative placement, child geometry queries, and layout cache management.

use nalgebra::Matrix4;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv, ReadRecorder};
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::provide::{InheritedScope, ProvidedValue};
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::tree::node::UiNode;
use crate::widget::MouseRay;

/// Environment and inherited dependencies of child geometry consumed by one widget callback.
#[derive(Default)]
pub(crate) struct ChildGeometry {
    pub dependencies: ReadRecorder,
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
            self.dependencies.merge_deps(dependencies);
            return measured;
        }

        let mut geometry = ChildGeometry::default();
        let ((measured, provided_ty), mut reads) = tree.with_body(id, |tree, body| {
            let provided = body.provided_value();
            let provided_ty = provided.as_ref().map(ProvidedValue::type_id);
            let (measured, reads) = if let Some(provided) = provided {
                let mut scoped = ctx.reborrow().with_provided(provided);
                scoped.observe_reads(|ctx| body.measure(constraints, tree, &mut geometry, ctx))
            } else {
                ctx.observe_reads(|ctx| body.measure(constraints, tree, &mut geometry, ctx))
            };
            ((measured, provided_ty), reads)
        });
        reads.merge_recorder(&geometry.dependencies);
        if let Some(ty) = provided_ty {
            reads.remove_inherited(ty);
        }
        let dependencies = reads.into_deps();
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
        let (hit, reads) =
            ctx.observe_reads(|ctx| node.body().hit_test(placement.bounds(), local_ray, ctx));
        self.dependencies.merge_recorder(&reads);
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
    inherited: InheritedScope,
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
    let root_is_detached = tree.node_ref(root).is_some_and(UiNode::is_detached_layer);

    // Pass 1: Lay out the Default tree (skipping detached layer portals).
    if !root_is_detached {
        layout_node(tree, root, root_position, &mut ctx, None);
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
    collect_direct_portals(
        tree,
        subtree_root,
        Matrix4::identity(),
        None,
        ctx.inherited_scope(),
        &mut portals,
    );
    for entry in portals {
        layout_portal_node(
            tree,
            entry.portal,
            entry.anchor,
            entry.inherited,
            window_position,
            ctx,
        );
    }
}

fn collect_direct_portals(
    tree: &Tree,
    id: NodeId,
    parent_world: Matrix4<f32>,
    parent_anchor: Option<Position>,
    inherited: &InheritedScope,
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
            inherited: inherited.clone(),
        });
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
    for child in node.body().child_ids() {
        collect_direct_portals(tree, child, world, self_anchor, &child_inherited, out);
    }
}

fn layout_portal_node(
    tree: &mut Tree,
    portal_id: NodeId,
    anchor: Option<Position>,
    inherited: InheritedScope,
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
                layout_portal_node(
                    tree,
                    content_id,
                    None,
                    inherited.clone(),
                    window_position,
                    ctx,
                );
            }
        } else {
            let mut portal_ctx = ctx
                .reborrow()
                .with_anchor(anchor)
                .with_inherited(inherited.clone());
            layout_node(tree, content_id, window_position, &mut portal_ctx, None);
            let mut nested_ctx = ctx.reborrow().with_inherited(inherited.clone());
            layout_detached_portals_under(tree, content_id, window_position, &mut nested_ctx);
        }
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
    if let Some(dependencies) = node.caches().cached_layout(position.bounds, &env) {
        if let Some(out) = deps_out {
            out.merge_deps(dependencies);
        }
        return;
    }

    let mut geometry = ChildGeometry::default();
    let ((result, provided_ty), mut reads) = tree.with_body_mut(id, |tree, body| {
        let provided = body.provided_value();
        let provided_ty = provided.as_ref().map(ProvidedValue::type_id);
        let (result, reads) = if let Some(provided) = provided {
            let mut scoped = ctx.reborrow().with_provided(provided);
            scoped.observe_reads(|ctx| body.layout(position.bounds, tree, &mut geometry, ctx))
        } else {
            ctx.observe_reads(|ctx| body.layout(position.bounds, tree, &mut geometry, ctx))
        };
        ((result, provided_ty), reads)
    });
    reads.merge_recorder(&geometry.dependencies);
    if let Some(ty) = provided_ty {
        reads.remove_inherited(ty);
    }
    let dependencies = reads.into_deps();
    if let Some(out) = deps_out {
        out.merge_deps(&dependencies);
    }
    let node = tree
        .node_ref_mut(id)
        .expect("tree cannot be changed during layout");
    node.caches_mut()
        .store_layout(position.bounds, env, dependencies, result);
}
