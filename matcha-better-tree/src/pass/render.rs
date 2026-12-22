//! Widget-local draw caching and lowering to the renderer's absolute Scene contract.

use nalgebra::Matrix4;
use render_interface::{Object, Phase, PixelMask, PixelMaskIndex, Scene};

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::layer::DetachedLayer;
use crate::metrics::Position;
use crate::provide::InheritedScope;
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::widget::draw::{Draw, Mask};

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

/// Build a complete Scene for PlainRenderer (or another render-interface implementation).
/// Call layout after geometry updates. This method does not schedule layout or GPU work.
/// Cached Draw definitions/IDs are reused; colors marked with `reads_backdrop` open a new
/// Phase (when needed), while `TextureSource::per_object` keeps its managed ID (prepared
/// transiently per `Object`) and shared snapshot readers receive a fresh `TextureId` per Scene.
/// Rebuild the Scene when its external background or target mapping changes: replaying a
/// previously returned Scene keeps its immutable IDs, including those of snapshot readers.
pub fn render(
    tree: &mut Tree,
    env: FrameEnv,
    services: &mut Services,
) -> Result<Scene, RenderError> {
    let Some(root) = tree.root() else {
        return Ok(Scene::default());
    };
    let (platform, shared) = services.parts();
    render_subtree(tree, root, env, platform, shared)
}

struct PortalRender {
    portal: NodeId,
    anchor: Option<Position>,
    inherited: InheritedScope,
}

#[derive(Default)]
struct RenderPortals {
    background: Vec<PortalRender>,
    overlay: Vec<PortalRender>,
}

pub(crate) fn render_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    platform: &PlatformState,
    services: &mut SharedServices,
) -> Result<Scene, RenderError> {
    check_render_layout(tree, root)?;
    let root_inherited = InheritedScope::resolve_ancestors(tree, root);
    let mut portals = RenderPortals::default();
    collect_render_portals(
        tree,
        root,
        Matrix4::identity(),
        None,
        &root_inherited,
        &mut portals,
    );

    let mut scene = Scene::default();
    scene.phases.push(Phase::default());
    let mut ctx = Context::new(env, Some(platform), services).with_inherited(root_inherited);

    // Paint strictly in window-global layer order: Background -> Default -> Overlay.
    for entry in &portals.background {
        render_portal(
            tree,
            entry.portal,
            entry.anchor,
            &entry.inherited,
            &mut ctx,
            &mut scene,
        )?;
    }
    render_node(
        tree,
        root,
        Matrix4::identity(),
        None,
        &mut ctx,
        &mut scene,
    )?;
    for entry in &portals.overlay {
        render_portal(
            tree,
            entry.portal,
            entry.anchor,
            &entry.inherited,
            &mut ctx,
            &mut scene,
        )?;
    }
    Ok(scene)
}

fn collect_render_portals(
    tree: &Tree,
    id: NodeId,
    parent_world: Matrix4<f32>,
    parent_anchor: Option<Position>,
    inherited: &InheritedScope,
    out: &mut RenderPortals,
) {
    let Some(node) = tree.node_ref(id) else {
        return;
    };
    if !node.is_participating() || node.is_window() {
        return;
    }
    if let Some(layer) = node.detached_layer() {
        let entry = PortalRender {
            portal: id,
            anchor: parent_anchor,
            inherited: inherited.clone(),
        };
        match layer {
            DetachedLayer::Background => out.background.push(entry),
            DetachedLayer::Overlay => out.overlay.push(entry),
        }
        // Portal content starts at window identity; nested portals compose from there.
        for child in node.body().child_ids() {
            collect_render_portals(tree, child, Matrix4::identity(), None, inherited, out);
        }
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
        collect_render_portals(tree, child, world, self_anchor, &child_inherited, out);
    }
}

fn render_portal(
    tree: &mut Tree,
    portal_id: NodeId,
    anchor: Option<Position>,
    inherited: &InheritedScope,
    ctx: &mut Context,
    scene: &mut Scene,
) -> Result<(), RenderError> {
    let mut portal_ctx = ctx
        .reborrow()
        .with_anchor(anchor)
        .with_inherited(inherited.clone());
    let child_count = tree
        .node_ref(portal_id)
        .map_or(0, |node| node.body().child_count());
    for index in 0..child_count {
        let Some(child) = tree
            .node_ref(portal_id)
            .map(|node| node.body().child_id(index))
        else {
            break;
        };
        render_node(
            tree,
            child,
            Matrix4::identity(),
            None,
            &mut portal_ctx,
            scene,
        )?;
    }
    Ok(())
}

fn check_render_layout(tree: &Tree, id: NodeId) -> Result<(), RenderError> {
    let node = tree.node_ref(id).expect("live render tree");
    if node.is_window() || !node.is_participating() {
        return Ok(());
    }
    // Detached layer wrappers are never placed by their logical parent; validate their contents.
    if !node.is_detached_layer() && !node.has_current_layout() {
        return Err(RenderError::LayoutRequired);
    }
    for child in node.body().child_ids() {
        check_render_layout(tree, child)?;
    }
    Ok(())
}

fn render_node(
    tree: &mut Tree,
    id: NodeId,
    parent_transform: Matrix4<f32>,
    parent_mask: Option<PixelMaskIndex>,
    ctx: &mut Context,
    scene: &mut Scene,
) -> Result<(), RenderError> {
    let (world, subtree_mask, child_count, provided) = {
        let node = tree.node_ref_mut(id).expect("live render tree");
        if !node.is_participating() || node.is_window() || node.is_detached_layer() {
            return Ok(());
        }
        let placement = node.placement().expect("layout validated before rendering");
        let world = parent_transform * placement.affine();
        let child_count = node.body().child_count();
        let provided = node.provided_value();
        let anchor_bits = ctx.anchor_bits();

        let draw = node.cached_or_render(placement.bounds(), anchor_bits, |widget, bounds| {
            let (draw, reads) = ctx.observe_reads(|ctx| widget.render(bounds, ctx));
            resources::manage(draw).map(|draw| (draw, reads.into_deps()))
        })?;

        let subtree_mask = append_draw(scene, draw, world, parent_mask)?;
        (world, subtree_mask, child_count, provided)
    };
    // Render callbacks cannot change topology. Copy one ID after each short borrow
    // instead of allocating a snapshot of the children for every rendered node.
    if let Some(provided) = provided {
        let mut child_ctx = ctx.reborrow().with_provided(provided);
        for index in 0..child_count {
            let child = tree
                .node_ref(id)
                .expect("live render tree")
                .body()
                .child_id_at_z_order_index(index);
            render_node(tree, child, world, subtree_mask, &mut child_ctx, scene)?;
        }
    } else {
        for index in 0..child_count {
            let child = tree
                .node_ref(id)
                .expect("live render tree")
                .body()
                .child_id_at_z_order_index(index);
            render_node(tree, child, world, subtree_mask, ctx, scene)?;
        }
    }
    Ok(())
}

fn append_draw(
    scene: &mut Scene,
    draw: &Draw,
    world: Matrix4<f32>,
    parent_mask: Option<PixelMaskIndex>,
) -> Result<Option<PixelMaskIndex>, RenderError> {
    let subtree_mask = extend_mask(scene, world, draw.mask.as_ref(), parent_mask)?;
    for color in &draw.color {
        if color.reads_backdrop
            && scene
                .phases
                .last()
                .is_some_and(|phase| !phase.objects.is_empty())
        {
            scene.phases.push(Phase::default());
        }
        let color_mask = extend_mask(scene, world, color.mask.as_ref(), subtree_mask)?;
        let mesh = scene.resources.share_mesh(&color.mesh)?;
        let texture = if color.reads_backdrop && !color.texture.is_per_object() {
            let fresh = resources::fresh_texture(&color.texture);
            scene.resources.share_texture(&fresh)?
        } else {
            scene.resources.share_texture(&color.texture)?
        };
        scene
            .phases
            .last_mut()
            .expect("scene starts with a phase")
            .objects
            .push(Object {
                mesh,
                texture,
                transform: world * color.transform,
                mask: color_mask,
                opacity: color.opacity,
            });
    }
    Ok(subtree_mask)
}

fn extend_mask(
    scene: &mut Scene,
    world: Matrix4<f32>,
    mask: Option<&Mask>,
    parent: Option<PixelMaskIndex>,
) -> Result<Option<PixelMaskIndex>, RenderError> {
    let Some(mask) = mask else {
        return Ok(parent);
    };
    let mesh = scene.resources.share_mesh(&mask.mesh)?;
    let texture = scene.resources.share_mask(&mask.mask)?;
    let index = PixelMaskIndex(
        u32::try_from(scene.pixel_masks.len()).map_err(|_| RenderError::MaskIndexOverflow)?,
    );
    scene.pixel_masks.push(PixelMask {
        mesh,
        texture,
        transform: world * mask.transform,
        parent,
    });
    Ok(Some(index))
}
