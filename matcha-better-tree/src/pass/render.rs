//! Widget-local draw caching and lowering to the renderer's absolute Scene contract.

use nalgebra::Matrix4;
use render_interface::{Object, Phase, PixelMask, PixelMaskIndex, Scene};

use super::{LayerRoot, WindowEnv, portal_roots};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::layer::{DepthLoad, DetachedLayer, Layer};
use crate::metrics::Position;
use crate::provide::InheritedScope;
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::tree::caches::CompactDraw;
use crate::widget::{Mask, NextPoll, PaintParams, RenderMode};

/// Scene and the wake request contributed by its visible animations.
pub struct RenderedFrame {
    pub scene: Scene,
    pub next_animation: NextPoll,
}

mod resources;
mod visibility;
use visibility::Visibility;

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("animated paint range is outside Draw::color")]
    InvalidAnimationRange,
    #[error("layout must be up to date before rendering")]
    LayoutRequired,
    #[error(transparent)]
    Resource(#[from] render_interface::DuplicateResource),
    #[error("mask index capacity exceeded")]
    MaskIndexOverflow,
}

#[derive(Default)]
struct RenderPortals {
    background: Vec<LayerRoot>,
    overlay: Vec<LayerRoot>,
}

// A hidden object can separate two depth-sorted runs or carry a layer
// transition that must precede a later phase's backdrop snapshot. Keep
// looking for the next paint in either case, even through culled ancestors.
struct PaintOrder {
    depth_test: bool,
    retain_next: bool,
}

pub(crate) fn render_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: &WindowEnv,
    viewport: [f32; 2],
    platform: &PlatformState,
    services: &mut SharedServices,
) -> Result<RenderedFrame, RenderError> {
    let mut next_animation = NextPoll::Wait;
    let mut portals = RenderPortals::default();
    validate_layout_and_collect_portals(
        tree,
        root,
        Layer::Default,
        None,
        &env.inherited,
        &mut portals,
    )?;

    let mut scene = Scene {
        camera: env
            .cameras
            .as_ref()
            .map(|c| c.get(Layer::Default).camera)
            .unwrap_or_default(),
        depth_range: Some(env.depth.range),
        ..Scene::default()
    };
    scene.phases.push(Phase::default());
    let default = LayerRoot {
        node: root,
        layer: Layer::Default,
        source: Layer::Default,
        anchor: None,
        inherited: env.inherited.clone(),
    };
    // All layer roots start at window identity, without an enclosing mask.
    let layers = [
        (Layer::Background, portals.background.as_slice()),
        (Layer::Default, std::slice::from_ref(&default)),
        (Layer::Overlay, portals.overlay.as_slice()),
    ];
    // Count color objects, not masks. A clear is independent of backdrop
    // snapshots and can fall in the middle of a phase. Carry it across empty layers.
    let mut pending_clear = false;
    let mut current = (scene.camera, env.depth.range);
    let mut order = PaintOrder {
        depth_test: env.depth.test,
        // The first color selects the initial snapshot camera, even if it
        // belongs to a fully offscreen layer.
        retain_next: env.cameras.as_ref().is_some_and(|c| c.has_overrides()),
    };
    let default_camera = if env.cameras.is_none() {
        render_interface::CameraTransform::new(
            scene.camera,
            viewport,
            Some(env.depth.range),
            env.depth.test,
        )
        .ok()
    } else {
        None
    };
    for (layer, roots) in layers {
        let camera = env
            .cameras
            .as_ref()
            .map(|c| &c.get(layer).transform)
            .or(default_camera.as_ref());
        let visibility = Visibility::new(camera);
        pending_clear |= env.depth.test && env.depth.load(layer) == DepthLoad::Clear;
        let before = (pending_clear || env.cameras.is_some()).then(|| object_count(&scene));
        if before.is_some_and(|index| index > 0) {
            let camera_change = env.cameras.as_ref().is_some_and(|cameras| {
                let selected = cameras.get(layer);
                (selected.camera, selected.range) != current
            });
            order.retain_next |= pending_clear || camera_change;
        }
        for entry in roots {
            // Standalone hosts can render after a bounds-only update without layout.
            super::layout::refresh_spatial(tree, entry.node);
            let mut ctx = env
                .context(platform, services)
                .with_inherited(entry.inherited.clone())
                .with_anchor(entry.anchor, entry.source, entry.layer);
            render_node(
                tree,
                entry.node,
                Matrix4::identity(),
                None,
                Some(visibility),
                &mut order,
                &mut ctx,
                &mut scene,
                &mut next_animation,
            )?;
        }
        if let Some(index) = before
            && object_count(&scene) > index
        {
            if let Some(cameras) = &env.cameras {
                let selected = cameras.get(layer);
                let next = (selected.camera, selected.range);
                if index == 0 {
                    scene.camera = next.0;
                    scene.depth_range = Some(next.1);
                } else if next != current {
                    scene.camera_changes.push(render_interface::CameraChange {
                        before: index,
                        camera: next.0,
                        depth_range: Some(next.1),
                    });
                    pending_clear = false;
                }
                current = next;
            }
            if index > 0 && pending_clear {
                scene.depth_clear_before.push(index);
            }
            pending_clear = false;
        }
    }
    Ok(RenderedFrame {
        scene,
        next_animation,
    })
}

fn object_count(scene: &Scene) -> usize {
    scene.phases.iter().map(|phase| phase.objects.len()).sum()
}

// Validate the entire window before the first draw callback, including detached content.
fn validate_layout_and_collect_portals(
    tree: &Tree,
    id: NodeId,
    source: Layer,
    parent_anchor: Option<Position>,
    inherited: &InheritedScope,
    out: &mut RenderPortals,
) -> Result<(), RenderError> {
    let node = tree.node_ref(id).expect("live render tree");
    if !node.is_participating() || node.is_window() {
        return Ok(());
    }
    if let Some(layer) = node.detached_layer() {
        let roots = match layer {
            DetachedLayer::Background => &mut out.background,
            DetachedLayer::Overlay => &mut out.overlay,
        };
        // Keep all siblings together before collecting any nested portals.
        roots.extend(portal_roots(node, source, parent_anchor, inherited));
        // Portal content starts at window identity; nested portals compose from there.
        for child in node.child_ids() {
            validate_layout_and_collect_portals(tree, child, layer.into(), None, inherited, out)?;
        }
        return Ok(());
    }
    let placement = node
        .current_placement()
        .ok_or(RenderError::LayoutRequired)?;
    let children = node.child_ids();
    // A valid cached branch with no portals was fully placed in layout.
    if children.len() == 0 || node.caches().spatial.is_some_and(|s| !s.has_portals) {
        return Ok(());
    }
    let child_inherited = inherited.push_if_provided(node.provided_value());
    let parent_world = parent_anchor.map_or_else(Matrix4::identity, |anchor| anchor.affine);
    let anchor = Position {
        bounds: placement.bounds(),
        affine: parent_world * placement.affine(),
    };
    for child in children {
        validate_layout_and_collect_portals(
            tree,
            child,
            source,
            Some(anchor),
            &child_inherited,
            out,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_node(
    tree: &mut Tree,
    id: NodeId,
    parent_transform: Matrix4<f32>,
    parent_mask: Option<PixelMaskIndex>,
    visibility: Option<Visibility<'_>>,
    order: &mut PaintOrder,
    ctx: &mut Context,
    scene: &mut Scene,
    next_animation: &mut NextPoll,
) -> Result<(), RenderError> {
    let (world, subtree_mask, child_count, provided, visibility) = {
        let node = tree.node_ref_mut(id).expect("live render tree");
        if !node.is_participating() || node.starts_layout_scope() {
            return Ok(());
        }
        let placement = node.placement().expect("layout validated before rendering");
        let world = parent_transform * placement.affine();
        let spatial = node.caches().spatial;
        let visibility = visibility.filter(|v| spatial.is_none_or(|s| v.visible(s.paint, world)));
        if visibility.is_none() && !order.retain_next {
            return Ok(());
        }
        let child_count = node.body().branch().child_count();
        let provided = node.provided_value();
        let anchor_bits = ctx.anchor_bits();

        let (widget, draw) =
            node.cached_or_render(placement.bounds(), anchor_bits.clone(), |widget, bounds| {
                let (draw, reads) = ctx.observe_reads(|ctx| widget.render(bounds, ctx));
                resources::manage(draw).map(|draw| (draw, reads.into_deps(anchor_bits)))
            })?;

        let visibility = visibility.and_then(|v| v.clipped(draw.mask.as_deref(), world));
        if visibility.is_none() && !order.retain_next {
            return Ok(());
        }
        let subtree_mask = extend_mask(scene, world, draw.mask.as_deref(), parent_mask)?;
        // A parent's mask still applies when only the children are visible.
        let visible = visibility.is_some_and(|v| spatial.is_none_or(|s| v.visible(s.own, world)));
        if let Some(last) = draw.color.last()
            && (visible || order.retain_next)
        {
            order.retain_next = order.depth_test && last.render_mode != RenderMode::Ordered;
            let mut params = smallvec::SmallVec::<[PaintParams; 1]>::new();
            if visible && !draw.animated.is_empty() {
                params.extend(
                    draw.color[draw.animated.clone()]
                        .iter()
                        .map(|paint| PaintParams {
                            transform: paint.transform,
                            opacity: paint.opacity,
                        }),
                );
                let next = widget.animate(placement.bounds(), ctx.frame_time(), &mut params);
                *next_animation = next_animation.merge(next);
            }
            append_colors(scene, draw, world, subtree_mask, &params, visible)?;
            if visibility.is_none() && !order.retain_next {
                return Ok(());
            }
        }
        (world, subtree_mask, child_count, provided, visibility)
    };
    // Render callbacks cannot change topology. Copy one ID after each short borrow
    // instead of allocating a snapshot of the children for every rendered node.
    ctx.with_child_scope(provided, |ctx| {
        for index in 0..child_count {
            let child = tree
                .node_ref(id)
                .expect("live render tree")
                .body()
                .branch()
                .child_id_at_z_order_index(index);
            render_node(
                tree,
                child,
                world,
                subtree_mask,
                visibility,
                order,
                ctx,
                scene,
                next_animation,
            )?;
        }
        Ok(())
    })
}

fn append_colors(
    scene: &mut Scene,
    draw: &CompactDraw,
    world: Matrix4<f32>,
    subtree_mask: Option<PixelMaskIndex>,
    params: &[PaintParams],
    visible: bool,
) -> Result<(), RenderError> {
    for (i, color) in draw.color.iter().enumerate() {
        let animated = params.get(i.wrapping_sub(draw.animated.start));
        if color.reads_backdrop
            && scene
                .phases
                .last()
                .is_some_and(|phase| !phase.objects.is_empty())
        {
            scene.phases.push(Phase::default());
        }
        let color_mask = extend_mask(scene, world, color.mask.as_deref(), subtree_mask)?;
        let mesh = scene.resources.share_mesh(&color.mesh)?;
        let texture = if color.reads_backdrop && !color.texture.is_per_object() {
            scene
                .resources
                .insert_texture(color.texture.with_fresh_id())?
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
                transform: world * animated.map_or(color.transform, |p| p.transform),
                mask: color_mask,
                // A retained boundary must be inert even if the base transform
                // differs from the (unsampled) animation's offscreen position.
                opacity: if visible {
                    animated.map_or(color.opacity, |p| p.opacity)
                } else {
                    0.
                },
                render_mode: color.render_mode,
            });
    }
    Ok(())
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
