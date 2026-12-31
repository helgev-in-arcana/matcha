//! Validate and remap widget resource IDs before publishing a cached Draw.
use std::collections::HashMap;

use render_interface::{
    MaskId, MaskSource, MeshId, MeshSource, ResourcePool, TextureId, TextureSource,
};

use super::RenderError;
use crate::widget::draw::{Draw, Mask};

pub(super) fn manage(mut draw: Draw) -> Result<Draw, RenderError> {
    if draw.color.get(draw.animated.clone()).is_none() {
        return Err(RenderError::InvalidAnimationRange);
    }
    // A lone paint or mask has at most one source of each kind, so no IDs can alias.
    match (draw.color.as_mut_slice(), &mut draw.mask) {
        ([], None) => return Ok(draw),
        ([], Some(mask)) => {
            mask.mesh = mask.mesh.with_fresh_id();
            mask.mask = mask.mask.with_fresh_id();
            return Ok(draw);
        }
        ([paint], None) if paint.mask.is_none() => {
            paint.mesh = paint.mesh.with_fresh_id();
            paint.texture = paint.texture.with_fresh_id();
            return Ok(draw);
        }
        _ => {}
    }

    // Validate repeated definitions and give aliases within this Draw the same new ID.
    let mut templates = ResourcePool::default();
    let mut meshes = HashMap::<MeshId, MeshSource>::new();
    let mut textures = HashMap::<TextureId, TextureSource>::new();
    let mut masks = HashMap::<MaskId, MaskSource>::new();
    for color in &mut draw.color {
        templates.share_mesh(&color.mesh)?;
        templates.share_texture(&color.texture)?;
        color.mesh = meshes
            .entry(color.mesh.id())
            .or_insert_with(|| color.mesh.with_fresh_id())
            .clone();
        color.texture = textures
            .entry(color.texture.id())
            .or_insert_with(|| color.texture.with_fresh_id())
            .clone();
        if let Some(mask) = &mut color.mask {
            remap_mask(mask, &mut templates, &mut meshes, &mut masks)?;
        }
    }
    if let Some(mask) = &mut draw.mask {
        remap_mask(mask, &mut templates, &mut meshes, &mut masks)?;
    }
    Ok(draw)
}

fn remap_mask(
    mask: &mut Mask,
    templates: &mut ResourcePool,
    meshes: &mut HashMap<MeshId, MeshSource>,
    masks: &mut HashMap<MaskId, MaskSource>,
) -> Result<(), RenderError> {
    templates.share_mesh(&mask.mesh)?;
    templates.share_mask(&mask.mask)?;
    mask.mesh = meshes
        .entry(mask.mesh.id())
        .or_insert_with(|| mask.mesh.with_fresh_id())
        .clone();
    mask.mask = masks
        .entry(mask.mask.id())
        .or_insert_with(|| mask.mask.with_fresh_id())
        .clone();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::widget::{Mask, Paint};
    use nalgebra::Matrix4;
    use render_interface::{MeshDescriptor, PrepareOutputLayout, TextureDescriptor};

    #[test]
    fn mask_only_draw_assigns_fresh_ids_to_both_sources() {
        let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()));
        let mask = MaskSource::new(
            TextureDescriptor::fixed([4, 4], wgpu::TextureFormat::R8Unorm),
            |_| Ok(()),
        );
        let draw = Draw {
            mask: Some(Mask {
                mesh: mesh.clone(),
                mask: mask.clone(),
                transform: Matrix4::identity(),
            }),
            ..Draw::default()
        };
        let managed = manage(draw)
            .expect("valid draw")
            .mask
            .expect("mask retained");
        assert_ne!(managed.mesh.id(), mesh.id());
        assert_ne!(managed.mask.id(), mask.id());
    }

    #[test]
    fn assigned_ids_are_fresh_but_aliases_and_output_layout_survive() {
        let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()))
            .with_output_layout(PrepareOutputLayout::AnyRegion);
        let texture = TextureSource::new(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        );
        let mask = MaskSource::new(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::R8Unorm),
            |_| Ok(()),
        );
        let draw = Draw {
            color: vec![Paint {
                mesh: mesh.clone(),
                texture: texture.clone(),
                transform: Matrix4::identity(),
                opacity: 1.0,
                mask: None,
                render_mode: Default::default(),
                reads_backdrop: false,
            }]
            .into(),
            mask: Some(Mask {
                mesh: mesh.clone(),
                mask: mask.clone(),
                transform: Matrix4::identity(),
            }),
            ..Draw::default()
        };
        let first = manage(draw.clone()).unwrap();
        let second = manage(draw).unwrap();
        assert_ne!(first.color[0].mesh.id(), mesh.id());
        assert_ne!(first.color[0].texture.id(), texture.id());
        assert_ne!(first.mask.as_ref().unwrap().mask.id(), mask.id());
        assert_ne!(first.color[0].mesh.id(), second.color[0].mesh.id());
        assert_eq!(
            first.color[0].mesh.id(),
            first.mask.as_ref().unwrap().mesh.id()
        );
        assert_eq!(
            first.color[0].mesh.output_layout(),
            PrepareOutputLayout::AnyRegion
        );
    }

    #[test]
    fn conflicting_template_descriptors_are_reported_before_remapping() {
        let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()));
        let texture = TextureSource::new(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        );
        let conflicting =
            MeshSource::with_id(mesh.id(), MeshDescriptor::triangles(6, 0), |_| Ok(()));
        let draw = Draw {
            color: vec![
                Paint {
                    mesh,
                    texture: texture.clone(),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: None,
                    render_mode: Default::default(),
                    reads_backdrop: false,
                },
                Paint {
                    mesh: conflicting,
                    texture,
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: None,
                    render_mode: Default::default(),
                    reads_backdrop: false,
                },
            ]
            .into(),
            mask: None,
            ..Draw::default()
        };
        assert!(matches!(manage(draw), Err(RenderError::Resource(_))));
    }

    #[test]
    fn per_color_masks_get_fresh_ids_and_preserve_mask_aliases_and_output_layout() {
        let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()));
        let texture = TextureSource::new(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        );
        let mask_source = MaskSource::new(
            TextureDescriptor::fixed([4, 4], wgpu::TextureFormat::R8Unorm),
            |_| Ok(()),
        )
        .with_output_layout(PrepareOutputLayout::AnyRegion);
        let other_mask = MaskSource::new(
            TextureDescriptor::fixed([2, 2], wgpu::TextureFormat::R8Unorm),
            |_| Ok(()),
        );
        let mask_template = Mask {
            mesh: mesh.clone(),
            mask: mask_source.clone(),
            transform: Matrix4::identity(),
        };
        let draw = Draw {
            color: vec![
                Paint {
                    mesh: mesh.clone(),
                    texture: texture.clone(),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: Some(mask_template.clone()),
                    render_mode: Default::default(),
                    reads_backdrop: false,
                },
                Paint {
                    mesh: mesh.clone(),
                    texture: texture.clone(),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: Some(Mask {
                        mesh: mesh.clone(),
                        mask: other_mask.clone(),
                        transform: Matrix4::identity(),
                    }),
                    render_mode: Default::default(),
                    reads_backdrop: false,
                },
            ]
            .into(),
            mask: Some(mask_template),
            ..Draw::default()
        };
        let managed = manage(draw).unwrap();
        let first_color_mask = managed.color[0].mask.as_ref().unwrap();
        let second_color_mask = managed.color[1].mask.as_ref().unwrap();
        let draw_mask = managed.mask.as_ref().unwrap();

        assert_ne!(first_color_mask.mask.id(), mask_source.id());
        assert_eq!(first_color_mask.mask.id(), draw_mask.mask.id());
        assert_eq!(first_color_mask.mesh.id(), managed.color[0].mesh.id());
        assert_eq!(draw_mask.mesh.id(), managed.color[0].mesh.id());
        assert_ne!(second_color_mask.mask.id(), first_color_mask.mask.id());
        assert_ne!(second_color_mask.mask.id(), other_mask.id());
        assert_eq!(
            first_color_mask.mask.output_layout(),
            PrepareOutputLayout::AnyRegion
        );
    }

    #[test]
    fn conflicting_mask_template_descriptors_across_color_and_draw_fail() {
        let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()));
        let texture = TextureSource::new(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        );
        let mask_source = MaskSource::new(
            TextureDescriptor::fixed([4, 4], wgpu::TextureFormat::R8Unorm),
            |_| Ok(()),
        );
        let conflicting = MaskSource::with_id(
            mask_source.id(),
            TextureDescriptor::fixed([8, 8], wgpu::TextureFormat::R8Unorm),
            |_| Ok(()),
        );
        let draw = Draw {
            color: vec![Paint {
                mesh: mesh.clone(),
                texture,
                transform: Matrix4::identity(),
                opacity: 1.0,
                mask: Some(Mask {
                    mesh: mesh.clone(),
                    mask: conflicting,
                    transform: Matrix4::identity(),
                }),
                render_mode: Default::default(),
                reads_backdrop: false,
            }]
            .into(),
            mask: Some(Mask {
                mesh,
                mask: mask_source,
                transform: Matrix4::identity(),
            }),
            ..Draw::default()
        };
        assert!(matches!(manage(draw), Err(RenderError::Resource(_))));
    }

    #[test]
    fn manage_preserves_per_object_texture_kind_and_output_layout() {
        let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()));
        let texture = TextureSource::per_object(
            TextureDescriptor::scalable([16.0, 12.0], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        )
        .with_output_layout(PrepareOutputLayout::AnyRegion);
        let original_id = texture.id();
        let draw = Draw {
            color: vec![Paint {
                mesh,
                texture,
                transform: Matrix4::identity(),
                opacity: 1.0,
                mask: None,
                render_mode: Default::default(),
                reads_backdrop: true,
            }]
            .into(),
            mask: None,
            ..Draw::default()
        };
        let managed = manage(draw).unwrap();
        let remapped = &managed.color[0].texture;
        assert_ne!(remapped.id(), original_id);
        assert!(remapped.is_per_object());
        assert_eq!(remapped.output_layout(), PrepareOutputLayout::AnyRegion);
    }
}
