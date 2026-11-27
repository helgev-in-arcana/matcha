//! Prepare submitted IDs for the cached Draw, independently of generic cache storage.
//! Future caller-managed resources can bypass remapping here while using the same Scene writer.
use std::collections::HashMap;

use render_interface::{
    MaskId, MaskSource, MeshId, MeshSource, ResourcePool, TextureId, TextureSource,
};

use super::RenderError;
use crate::widget::draw::{Draw, Mask};

// Reuse aliases inside one Draw (e.g. a color and mask sharing a mesh, or colors sharing a mask).
// Equal template IDs must describe equal content; ResourcePool checks descriptor/output-layout consistency.
pub(super) fn manage(mut draw: Draw) -> Result<Draw, RenderError> {
    let mut templates = ResourcePool::default();
    let mut meshes = HashMap::<MeshId, MeshSource>::new();
    let mut textures = HashMap::<TextureId, TextureSource>::new();
    let mut masks = HashMap::<MaskId, MaskSource>::new();
    for color in &mut draw.color {
        templates.share_mesh(&color.mesh)?;
        templates.share_texture(&color.texture)?;
        color.mesh = meshes
            .entry(color.mesh.id())
            .or_insert_with(|| fresh_mesh(&color.mesh))
            .clone();
        color.texture = textures
            .entry(color.texture.id())
            .or_insert_with(|| fresh_texture(&color.texture))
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
        .or_insert_with(|| fresh_mesh(&mask.mesh))
        .clone();
    mask.mask = masks
        .entry(mask.mask.id())
        .or_insert_with(|| fresh_mask(&mask.mask))
        .clone();
    Ok(())
}

fn fresh_mesh(source: &MeshSource) -> MeshSource {
    let source = source.clone();
    let layout = source.output_layout();
    MeshSource::new(*source.descriptor(), move |ctx| source.prepare(ctx)).with_output_layout(layout)
}

pub(super) fn fresh_texture(source: &TextureSource) -> TextureSource {
    let source = source.clone();
    let layout = source.output_layout();
    if source.is_per_object() {
        TextureSource::per_object(*source.descriptor(), move |ctx| source.prepare_for_object(ctx))
            .with_output_layout(layout)
    } else {
        TextureSource::new(*source.descriptor(), move |ctx| source.prepare(ctx))
            .with_output_layout(layout)
    }
}

fn fresh_mask(source: &MaskSource) -> MaskSource {
    let source = source.clone();
    let layout = source.output_layout();
    MaskSource::new(*source.descriptor(), move |ctx| source.prepare(ctx)).with_output_layout(layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::widget::{Color, Mask};
    use nalgebra::Matrix4;
    use render_interface::{MeshDescriptor, PrepareOutputLayout, TextureDescriptor};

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
            color: vec![Color {
                mesh: mesh.clone(),
                texture: texture.clone(),
                transform: Matrix4::identity(),
                opacity: 1.0,
                mask: None,
                reads_backdrop: false,
            }]
            .into(),
            mask: Some(Mask {
                mesh: mesh.clone(),
                mask: mask.clone(),
                transform: Matrix4::identity(),
            }),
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
                Color {
                    mesh,
                    texture: texture.clone(),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: None,
                    reads_backdrop: false,
                },
                Color {
                    mesh: conflicting,
                    texture,
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: None,
                    reads_backdrop: false,
                },
            ]
            .into(),
            mask: None,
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
                Color {
                    mesh: mesh.clone(),
                    texture: texture.clone(),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: Some(mask_template.clone()),
                    reads_backdrop: false,
                },
                Color {
                    mesh: mesh.clone(),
                    texture: texture.clone(),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: Some(Mask {
                        mesh: mesh.clone(),
                        mask: other_mask.clone(),
                        transform: Matrix4::identity(),
                    }),
                    reads_backdrop: false,
                },
            ]
            .into(),
            mask: Some(mask_template),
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
            color: vec![Color {
                mesh: mesh.clone(),
                texture,
                transform: Matrix4::identity(),
                opacity: 1.0,
                mask: Some(Mask {
                    mesh: mesh.clone(),
                    mask: conflicting,
                    transform: Matrix4::identity(),
                }),
                reads_backdrop: false,
            }]
            .into(),
            mask: Some(Mask {
                mesh,
                mask: mask_source,
                transform: Matrix4::identity(),
            }),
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
            color: vec![Color {
                mesh,
                texture,
                transform: Matrix4::identity(),
                opacity: 1.0,
                mask: None,
                reads_backdrop: true,
            }]
            .into(),
            mask: None,
        };
        let managed = manage(draw).unwrap();
        let remapped = &managed.color[0].texture;
        assert_ne!(remapped.id(), original_id);
        assert!(remapped.is_per_object());
        assert_eq!(remapped.output_layout(), PrepareOutputLayout::AnyRegion);
    }
}
