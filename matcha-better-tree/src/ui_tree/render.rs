//! Widget-local draw caching and lowering to the renderer's absolute Scene contract.

use nalgebra::Matrix4;
use render_interface::{Object, Phase, PixelMask, PixelMaskIndex, Scene};

use super::context::Context;
use super::env::FrameEnv;
use super::{NodeId, Services, UiTree};
use crate::services::{PlatformState, SharedServices};

mod resources;

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("layout must be up to date before rendering")]
    LayoutRequired,
    #[error(transparent)]
    Resource(#[from] render_interface::DuplicateResource),
    #[error("mask index capacity exceeded")]
    MaskIndexOverflow,
}

impl UiTree {
    /// Build a complete Scene for PlainRenderer (or another render-interface implementation).
    /// Call layout after geometry updates. This method does not schedule layout or GPU work.
    /// Pure draw definitions/IDs are reused; Backdrop subtrees are refreshed every call.
    /// Rebuild the Scene when its external background or target mapping changes: replaying a
    /// previously returned Scene keeps its immutable IDs, including those of snapshot readers.
    pub fn render(&mut self, env: FrameEnv, services: &mut Services) -> Result<Scene, RenderError> {
        let Some(root) = self.root else {
            return Ok(Scene::default());
        };
        let (platform, shared) = services.parts_mut();
        self.render_subtree(root, env, platform, shared)
    }

    pub(crate) fn render_subtree(
        &mut self,
        root: NodeId,
        env: FrameEnv,
        platform: &mut PlatformState,
        services: &mut SharedServices,
    ) -> Result<Scene, RenderError> {
        self.check_render_layout(root)?;
        let mut scene = Scene::default();
        scene.phases.push(Phase::default());
        let mut ctx = Context::new(env, platform, services);
        self.render_node(root, Matrix4::identity(), None, false, &mut ctx, &mut scene)?;
        Ok(scene)
    }

    fn check_render_layout(&self, id: NodeId) -> Result<(), RenderError> {
        let node = self.node_ref(id).expect("live render tree");
        if node.is_window() || !node.is_participating() {
            return Ok(());
        }
        // A layout entry is published for the last placement, including any local
        // environment supplied by its parent. Rendering uses that completed placement.
        if !node.has_current_layout() {
            return Err(RenderError::LayoutRequired);
        }
        for child in node.child_ids() {
            self.check_render_layout(child)?;
        }
        Ok(())
    }

    fn render_node(
        &mut self,
        id: NodeId,
        parent_transform: Matrix4<f32>,
        parent_mask: Option<PixelMaskIndex>,
        inherited_backdrop: bool,
        ctx: &mut Context,
        scene: &mut Scene,
    ) -> Result<(), RenderError> {
        let node = self.node_ref_mut(id).expect("live render tree");
        if !node.is_participating() || node.is_window() {
            return Ok(());
        }
        let placement = node.placement().expect("layout validated before rendering");
        let backdrop = inherited_backdrop || node.body().uses_backdrop();
        let world = parent_transform * placement.affine();
        let child_count = node.child_count();

        let mut scoped = ctx.unobserved();
        let draw = node.cached_or_render(placement.bounds(), backdrop, |widget, bounds| {
            let (draw, reads) = scoped.observe_env_reads(|ctx| widget.render(bounds, ctx));
            resources::manage(draw).map(|draw| (draw, reads))
        })?;

        // All generators for this widget see the snapshot before its own colors. Later
        // dependent children get a new phase after those colors. Empty phases are reused.
        if backdrop
            && scene
                .phases
                .last()
                .is_some_and(|phase| !phase.objects.is_empty())
        {
            scene.phases.push(Phase::default());
        }
        let mask = if let Some(mask) = &draw.mask {
            let mesh = scene.resources.share_mesh(&mask.mesh)?;
            let texture = scene.resources.share_mask(&mask.mask)?;
            let index = PixelMaskIndex(
                u32::try_from(scene.pixel_masks.len())
                    .map_err(|_| RenderError::MaskIndexOverflow)?,
            );
            scene.pixel_masks.push(PixelMask {
                mesh,
                texture,
                transform: world * mask.transform,
                parent: parent_mask,
            });
            Some(index)
        } else {
            parent_mask
        };
        for color in &draw.color {
            let mesh = scene.resources.share_mesh(&color.mesh)?;
            let texture = scene.resources.share_texture(&color.texture)?;
            scene
                .phases
                .last_mut()
                .expect("scene starts with a phase")
                .objects
                .push(Object {
                    mesh,
                    texture,
                    transform: world * color.transform,
                    mask,
                    opacity: color.opacity,
                });
        }
        // Render callbacks cannot change topology. Copy one ID after each short borrow
        // instead of allocating a snapshot of the children for every rendered node.
        for index in 0..child_count {
            let child = self.node_ref(id).expect("live render tree").child_id(index);
            self.render_node(child, world, mask, backdrop, ctx, scene)?;
        }
        Ok(())
    }
}
