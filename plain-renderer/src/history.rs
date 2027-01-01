//! A history owns only the resolved linear colour and CPU comparison data.
//! Work attachments (including depth and all MSAA samples) stay shared.
use crate::{
    PlainRendererConfig, PlainTarget,
    compositor::{COLOR, plan::DrawPlan},
    damage::{Damage, Picture},
    plan::FramePlan,
    resources::{extent, make_image},
};
use render_interface::*;
use std::sync::Arc;

/// The most recently submitted incremental image for one output, initially empty.
///
/// Keep one per window. Replacing the history or switching renderers forces
/// a complete draw. The image costs 8 bytes per pixel and may also be held
/// by the last output binding and in-flight GPU work.
#[derive(Default)]
pub struct RenderHistory {
    last: Option<Snapshot>,
}

struct Snapshot {
    device: Arc<wgpu::Device>,
    image: wgpu::TextureView,
    settings: Settings,
    picture: Picture,
    damage: Damage,
}

#[derive(PartialEq)]
struct Settings {
    config: PlainRendererConfig,
    logical_size: [f32; 2],
    clear: wgpu::Color,
    camera: Camera,
    range: Option<DepthRange>,
    cameras: Vec<(Camera, Option<DepthRange>)>,
}

impl RenderHistory {
    /// Disjoint region-local `[x, y, width, height]` rectangles redrawn on the
    /// last successful call. None means full redraw or no history, an empty
    /// slice means only the final image needed presenting.
    pub fn redrawn_regions(&self) -> Option<&[[u32; 4]]> {
        match &self.last.as_ref()?.damage {
            Damage::Full => None,
            Damage::Regions(regions) => Some(regions),
        }
    }

    /// Stage a replacement. The caller publishes it only after queue submission.
    pub(crate) fn stage(
        &self,
        device: &Arc<wgpu::Device>,
        config: PlainRendererConfig,
        scene: &Scene,
        target: &PlainTarget<'_>,
        plan: &FramePlan,
        draws: &mut DrawPlan,
    ) -> Self {
        // Every shared source in a single phase sees only the initial clear,
        // even on a cache miss. Later phases can read arbitrary screen pixels.
        if target.initial.is_some()
            || plan.phases.len() > 1
            || plan.phases.iter().any(|p| !p.object_textures.is_empty())
        {
            return Self::default();
        }
        let size = target.region.size();
        let settings = Settings {
            config,
            logical_size: target.logical_size,
            clear: target.clear,
            camera: scene.camera,
            range: scene.depth_range,
            cameras: scene
                .camera_changes
                .iter()
                .map(|c| (c.camera, c.depth_range))
                .collect(),
        };
        let picture = Picture::capture(scene, draws);
        let previous = self.last.as_ref().filter(|old| {
            Arc::ptr_eq(&old.device, device) && old.image.texture().size() == extent(size)
        });
        let mut damage = previous
            .filter(|old| old.settings == settings)
            .map_or(Damage::Full, |old| picture.damage(&old.picture, size));
        if let Damage::Regions(regions) = &damage
            && !draws.try_restrict(regions)
        {
            damage = Damage::Full;
        }
        let image = previous.map_or_else(
            || {
                let mut desc = TextureDescriptor::fixed(size, COLOR);
                desc.usages = wgpu::TextureUsages::RENDER_ATTACHMENT;
                make_image(device, desc).view
            },
            |old| old.image.clone(),
        );
        Self {
            last: Some(Snapshot {
                device: device.clone(),
                image,
                settings,
                picture,
                damage,
            }),
        }
    }

    /// Full redraws can render or resolve directly into the retained image.
    pub(crate) fn resolved_target<'a>(
        &'a self,
        scratch: &'a wgpu::TextureView,
    ) -> &'a wgpu::TextureView {
        match &self.last {
            Some(s) if matches!(s.damage, Damage::Full) => &s.image,
            _ => scratch,
        }
    }

    pub(crate) fn output<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        resolved: &'a wgpu::TextureView,
    ) -> &'a wgpu::TextureView {
        let Some(s) = &self.last else { return resolved };
        if let Damage::Regions(regions) = &s.damage {
            for &[x, y, w, h] in regions {
                let origin = wgpu::Origin3d { x, y, z: 0 };
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        origin,
                        ..resolved.texture().as_image_copy()
                    },
                    wgpu::TexelCopyTextureInfo {
                        origin,
                        ..s.image.texture().as_image_copy()
                    },
                    extent([w, h]),
                );
            }
        }
        &s.image
    }
}
