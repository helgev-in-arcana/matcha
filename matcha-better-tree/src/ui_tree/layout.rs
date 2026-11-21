//! Measurement, relative placement, child geometry queries, and layout cache management.

use nalgebra::Matrix4;

use super::context::Context;
use super::env::{EnvMask, FrameEnv};
use super::mount::ChildLink;
use super::{NodeId, Services, UiTree};
use crate::metrics::{Bounds, Constraints, Point, Position};
use crate::services::{PlatformState, SharedServices};

/// Results consumed and placement performed by a single geometry callback.
#[derive(Default)]
pub(super) struct ChildGeometry {
    pub dependencies: EnvMask,
    pub placed: bool,
}

/// Participating children in layout order. A retiring child keeps its last declared data;
/// a child awaiting entry is not part of this collection.
pub struct Children<'a, P = ()> {
    links: &'a [ChildLink<P>],
    tree: &'a mut UiTree,
    geometry: &'a mut ChildGeometry,
}

impl<'a, P> Children<'a, P> {
    pub(super) fn new(
        links: &'a [ChildLink<P>],
        tree: &'a mut UiTree,
        geometry: &'a mut ChildGeometry,
    ) -> Self {
        Self {
            links,
            tree,
            geometry,
        }
    }

    pub fn len(&self) -> usize {
        self.tree.participating_ids(self.links).count()
    }

    pub fn is_empty(&self) -> bool {
        self.tree.participating_ids(self.links).next().is_none()
    }

    /// The order is stable across multiple passes within a widget callback. A child handle
    /// can only be used during its visit.
    ///
    /// ```compile_fail,E0521
    /// use matcha_better_tree::ui_tree::widget::{Child, Children};
    ///
    /// fn save_child<'a>(mut children: Children<'a>) -> Option<Child<'a>> {
    ///     let mut saved = None;
    ///     children.for_each(|_, child| saved = Some(child));
    ///     saved
    /// }
    /// ```
    pub fn for_each(&mut self, mut visit: impl for<'child> FnMut(&'child P, Child<'child>)) {
        for link in self.links {
            if !self.tree.participates(link.node) {
                continue;
            }
            visit(
                &link.data,
                Child {
                    tree: self.tree,
                    id: link.node,
                    geometry: self.geometry,
                },
            );
        }
    }
}

/// A child's operations for the duration of a visit through [`Children::for_each`].
pub struct Child<'a> {
    tree: &'a mut UiTree,
    id: NodeId,
    geometry: &'a mut ChildGeometry,
}

impl Child<'_> {
    pub fn measure(&mut self, constraints: Constraints, ctx: &mut Context) -> Bounds {
        let (bounds, geometry) = self.tree.measure_node(self.id, constraints, ctx);
        self.geometry.dependencies |= geometry.dependencies;
        self.geometry.placed |= geometry.placed;
        bounds
    }

    /// Place the child using bounds in its own coordinates and an affine mapping to its parent.
    pub fn layout(&mut self, position: Position, ctx: &mut Context) {
        self.geometry.dependencies |= self.tree.layout_node(self.id, position, ctx);
        self.geometry.placed = true;
    }

    /// Test the child's own shape in parent-local coordinates. Returns `None` when
    /// the child has no placement or the point cannot be mapped into its coordinates.
    pub fn is_inside(&mut self, point: Point, ctx: &mut Context) -> Option<bool> {
        // Placement can reflect an earlier layout, even if no child callback runs here.
        self.geometry.dependencies |= EnvMask::DPI | EnvMask::VIEWPORT_SIZE;
        let node = self.tree.node_ref(self.id).expect("live child");
        if node.is_exiting() {
            return Some(false);
        }
        let placement = node.placement()?;
        let point = placement.local_point(point)?;
        let (inside, reads) =
            ctx.observe_env_reads(|ctx| node.body().is_inside(placement.bounds(), point, ctx));
        self.geometry.dependencies |= reads;
        Some(inside)
    }

    #[cfg(test)]
    pub(super) fn new_for_test<'a>(
        tree: &'a mut UiTree,
        id: NodeId,
        geometry: &'a mut ChildGeometry,
    ) -> Child<'a> {
        Child { tree, id, geometry }
    }
}

impl UiTree {
    /// Assign root-local bounds and lay out a standalone tree.
    pub fn layout(&mut self, bounds: Bounds, env: FrameEnv, services: &mut Services) {
        let Some(root) = self.root else {
            return;
        };
        let (platform, shared) = services.parts_mut();
        self.layout_subtree(root, bounds, env, platform, shared);
    }

    pub(crate) fn layout_subtree(
        &mut self,
        root: NodeId,
        bounds: Bounds,
        env: FrameEnv,
        platform: &mut PlatformState,
        services: &mut SharedServices,
    ) {
        let mut ctx = Context::new(env, platform, services);
        self.layout_node(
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
        &mut self,
        id: NodeId,
        constraints: Constraints,
        env: FrameEnv,
        platform: &mut PlatformState,
        services: &mut SharedServices,
    ) -> Bounds {
        let mut ctx = Context::new(env, platform, services);
        self.measure_node(id, constraints, &mut ctx).0
    }

    pub(super) fn layout_node(
        &mut self,
        id: NodeId,
        position: Position,
        ctx: &mut Context,
    ) -> EnvMask {
        let Some(node) = self.node_ref_mut(id) else {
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

        let (child_geometry, reads) = self.with_body(id, |tree, body| {
            ctx.observe_env_reads(|ctx| body.layout(position.bounds, tree, ctx))
        });
        let node = self
            .node_ref_mut(id)
            .expect("tree cannot be changed during layout");
        let dependencies = reads | child_geometry.dependencies;
        node.caches_mut()
            .store_layout(position.bounds, env, dependencies);
        dependencies
    }

    pub(super) fn measure_node(
        &mut self,
        id: NodeId,
        constraints: Constraints,
        ctx: &mut Context,
    ) -> (Bounds, ChildGeometry) {
        let node = self.node_ref_mut(id).expect("live measured node");
        let env = ctx.geometry_environment();
        if let Some((bounds, dependencies)) = node.caches().cached_measure(constraints, &env) {
            return (
                bounds,
                ChildGeometry {
                    dependencies,
                    placed: false,
                },
            );
        }

        let ((bounds, mut geometry), reads) = self.with_body(id, |tree, body| {
            ctx.observe_env_reads(|ctx| body.measure(constraints, tree, ctx))
        });
        let node = self
            .node_ref_mut(id)
            .expect("tree cannot be changed during measurement");
        geometry.dependencies |= reads;
        geometry.dependencies = node.caches_mut().store_measure(
            constraints,
            env,
            bounds,
            geometry.dependencies,
            geometry.placed,
        );
        (bounds, geometry)
    }
}
