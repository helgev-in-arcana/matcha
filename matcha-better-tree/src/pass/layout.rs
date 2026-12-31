//! Measurement, relative placement, child geometry queries, and layout cache management.

use std::cell::Cell;

use nalgebra::Matrix4;

use super::{LayerRoot, WindowEnv, portal_roots};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, ReadRecorder};
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::provide::{InheritedScope, ProvidedValue};
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::{MouseRay, WidgetState};

/// Geometry dependencies collected during one measurement or layout callback.
#[derive(Default)]
pub(crate) struct ChildGeometry {
    pub dependencies: ReadRecorder,
    reads_child_state: Cell<bool>,
}

impl ChildGeometry {
    pub fn child_state(&self, tree: &Tree, id: NodeId) -> WidgetState {
        self.reads_child_state.set(true);
        tree.node_ref(id).expect("live child link").state()
    }

    /// Include reads from child geometry, except for values supplied inside this subtree.
    fn observe<R>(
        ctx: &mut Context,
        provided: Option<ProvidedValue>,
        callback: impl FnOnce(&mut Self, &mut Context<'_>) -> R,
    ) -> (R, ReadRecorder, bool) {
        let provided_ty = provided.as_ref().map(ProvidedValue::type_id);
        let mut geometry = Self::default();
        let (result, mut reads) = ctx.with_child_scope(provided, |ctx| {
            ctx.observe_reads(|ctx| callback(&mut geometry, ctx))
        });
        reads.merge_recorder(&geometry.dependencies);
        if let Some(ty) = provided_ty {
            reads.remove_inherited(ty);
        }
        (result, reads, geometry.reads_child_state.get())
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
            node.caches()
                .cached_measure(constraints, &env, anchor.clone())
        {
            self.dependencies.merge_deps(dependencies);
            return measured;
        }

        let (measured, reads, reads_child_state) = tree.with_body(id, |tree, body| {
            Self::observe(ctx, body.branch().provided_value(), |geometry, ctx| {
                body.measure(constraints, tree, geometry, ctx)
            })
        });
        let dependencies = reads.into_deps(anchor);
        self.dependencies.merge_deps(&dependencies);
        let node = tree
            .node_ref_mut(id)
            .expect("tree cannot be changed during measurement");
        node.caches_mut().store_measure(
            constraints,
            env,
            measured,
            dependencies,
            reads_child_state,
        );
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
        self.reads_child_state.set(true);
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
        Some(hit.is_some_and(|t| local_ray.contains_t(t)))
    }
}

pub(crate) fn layout_subtree(
    tree: &mut Tree,
    root: NodeId,
    bounds: Bounds,
    env: &WindowEnv,
    platform: &PlatformState,
    services: &mut SharedServices,
) {
    let mut ctx = env.context(platform, services);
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
    refresh_spatial(tree, subtree_root);
    let mut portals = Vec::new();
    collect_direct_portals(
        tree,
        subtree_root,
        Matrix4::identity(),
        None,
        ctx.inherited_scope(),
        ctx.layer,
        &mut portals,
    );
    for entry in portals {
        let mut portal_ctx = ctx.reborrow().with_inherited(entry.inherited).with_anchor(
            entry.anchor,
            entry.source,
            entry.layer,
        );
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
    source: crate::layer::Layer,
    out: &mut Vec<LayerRoot>,
) {
    let Some(node) = tree.node_ref(id) else {
        return;
    };
    if !node.is_participating() || node.is_window() {
        return;
    }
    if node.is_detached_layer() {
        out.extend(portal_roots(node, source, parent_anchor, inherited));
        return;
    }
    if node.caches().spatial.is_some_and(|s| !s.has_portals) {
        return;
    }
    let children = node.child_ids();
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
        collect_direct_portals(
            tree,
            child,
            world,
            self_anchor,
            &child_inherited,
            source,
            out,
        );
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
    if let Some(dependencies) = node
        .caches()
        .cached_layout(position.bounds, &env, anchor.clone())
    {
        if let Some(out) = deps_out {
            out.merge_deps(dependencies);
        }
        return;
    }

    let (result, reads, reads_child_state) = tree.with_body_mut(id, |tree, body| {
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
    node.caches_mut().store_layout(
        position.bounds,
        env,
        dependencies,
        result,
        reads_child_state,
    );
}

// Each visual root owns its own coordinate system. Moving a whole subtree
// only changes its contribution to its parent's box.
pub(super) fn refresh_spatial(tree: &mut Tree, id: NodeId) {
    use crate::spatial::{Extent, Spatial};
    let node = tree.node_ref(id).expect("live layout root");
    if node.starts_layout_scope() || !node.is_participating() || node.caches().spatial.is_some() {
        return;
    }
    let Some(place) = node.current_placement() else {
        return;
    };
    let widget = node.body().widget();
    let own = widget.paint_bounds(place.bounds()).checked();
    let hit = if widget.input_policy().hit.hits_self() {
        widget.hit_bounds(place.bounds()).checked()
    } else {
        Extent::Empty
    };
    let mut spatial = Spatial {
        own,
        paint: own,
        hit,
        has_portals: false,
    };
    tree.for_each_child(id, |tree, child| {
        let node = tree.node_ref(child).expect("live child");
        if node.is_detached_layer() {
            spatial.has_portals = true;
            return;
        }
        if node.is_window() || !node.is_participating() {
            return;
        }
        refresh_spatial(tree, child);
        let node = tree.node_ref(child).expect("live child");
        if let (Some(local), Some(place)) = (node.caches().spatial, node.current_placement()) {
            spatial.has_portals |= local.has_portals;
            spatial.paint = spatial
                .paint
                .union(local.paint.transformed(&place.affine()));
            spatial.hit = spatial.hit.union(local.hit.transformed(&place.affine()));
        } else {
            spatial.has_portals = true;
            spatial.paint = Extent::Unbounded;
            spatial.hit = Extent::Unbounded;
        }
    });
    tree.node_ref_mut(id)
        .expect("live layout root")
        .caches_mut()
        .spatial = Some(spatial);
}
