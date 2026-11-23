use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use render_interface::{MaskDescriptor, MaskSource, MeshDescriptor, MeshSource, PixelMaskIndex, TextureDescriptor, TextureSource};

use super::*;

#[derive(Clone)]
struct RenderTestView {
    key: u64,
    draw: Draw,
    children: Vec<(RenderTestView, Matrix4<f32>)>,
    render_calls: Arc<AtomicUsize>,
}

impl RenderTestView {
    fn new(key: u64, draw: Draw) -> Self {
        Self {
            key,
            draw,
            children: Vec::new(),
            render_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn with_child(mut self, child: RenderTestView, affine: Matrix4<f32>) -> Self {
        self.children.push((child, affine));
        self
    }
}

struct RenderTestWidget {
    draw: Draw,
    render_calls: Arc<AtomicUsize>,
}

impl View for RenderTestView {
    type ChildData = Matrix4<f32>;

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_, Matrix4<f32>>) -> impl Widget<V = Self> {
        for (child, affine) in &self.children {
            ctx.child_with(child, *affine);
        }
        RenderTestWidget {
            draw: self.draw.clone(),
            render_calls: Arc::clone(&self.render_calls),
        }
    }
}

impl Widget for RenderTestWidget {
    type V = RenderTestView;

    fn update<'a>(
        &mut self,
        view: &'a Self::V,
        ctx: &mut DeclContext<'a, '_, Matrix4<f32>>,
    ) -> UpdateResult {
        for (child, affine) in &view.children {
            ctx.child_with(child, *affine);
        }
        self.draw = view.draw.clone();
        UpdateResult::RENDER
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn measure(
        &self,
        _: Constraints,
        mut children: Children<'_, Matrix4<f32>>,
        ctx: &mut Context,
    ) -> Measured {
        children.for_each(|_, mut child| {
            child.measure(Constraints::default(), ctx);
        });
        Measured::exact(bounds())
    }

    fn layout(&self, _: Bounds, mut children: Children<'_, Matrix4<f32>>, ctx: &mut Context) {
        children.for_each(|affine, mut child| {
            child.layout(position(*affine), ctx);
        });
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.render_calls.fetch_add(1, Ordering::Relaxed);
        self.draw.clone()
    }
}

fn dummy_mesh() -> MeshSource {
    MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()))
}

fn dummy_texture() -> TextureSource {
    TextureSource::new(
        TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
        |_| Ok(()),
    )
}

fn dummy_mask() -> MaskSource {
    MaskSource::new(
        MaskDescriptor::fixed([4, 4], wgpu::TextureFormat::R8Unorm),
        |_| Ok(()),
    )
}

fn make_color(mesh: MeshSource, texture: TextureSource, mask: Option<Mask>, opacity: f32) -> Color {
    Color {
        mesh,
        texture,
        transform: Matrix4::identity(),
        opacity,
        mask,
    }
}

#[test]
fn per_color_masks_compose_under_draw_mask_without_leaking_to_siblings_or_children() {
    let mesh = dummy_mesh();
    let texture = dummy_texture();

    let parent_subtree_mask = Mask {
        mesh: mesh.clone(),
        mask: dummy_mask(),
        transform: translation(1.0, 0.0, 0.0),
    };
    let parent_color_mask = Mask {
        mesh: mesh.clone(),
        mask: dummy_mask(),
        transform: translation(2.0, 0.0, 0.0),
    };
    let child_color_mask = Mask {
        mesh: mesh.clone(),
        mask: dummy_mask(),
        transform: translation(3.0, 4.0, 0.0),
    };

    let parent_draw = Draw {
        color: vec![
            make_color(mesh.clone(), texture.clone(), Some(parent_color_mask), 0.1),
            make_color(mesh.clone(), texture.clone(), None, 0.2),
        ]
        .into(),
        mask: Some(parent_subtree_mask),
    };
    let child_draw = Draw {
        color: vec![
            make_color(mesh.clone(), texture.clone(), Some(child_color_mask), 0.3),
            make_color(mesh, texture, None, 0.4),
        ]
        .into(),
        mask: None,
    };

    let child_affine = translation(10.0, 20.0, 0.0);
    let view = RenderTestView::new(1, parent_draw).with_child(RenderTestView::new(2, child_draw), child_affine);

    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();
    tree.update(&view, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    let scene = render::render(&mut tree, env, &mut services).unwrap();

    // Expected pixel_masks order:
    // [0] parent Draw::mask (parent: None)
    // [1] parent color[0].mask (parent: Some(0))
    // [2] child color[0].mask (parent: Some(0))
    assert_eq!(scene.pixel_masks.len(), 3);
    assert_eq!(scene.pixel_masks[0].parent, None);
    assert_eq!(scene.pixel_masks[0].transform, translation(1.0, 0.0, 0.0));
    assert_eq!(scene.pixel_masks[1].parent, Some(PixelMaskIndex(0)));
    assert_eq!(scene.pixel_masks[1].transform, translation(2.0, 0.0, 0.0));
    assert_eq!(scene.pixel_masks[2].parent, Some(PixelMaskIndex(0)));
    assert_eq!(
        scene.pixel_masks[2].transform,
        child_affine * translation(3.0, 4.0, 0.0)
    );

    let objects = &scene.phases[0].objects;
    assert_eq!(objects.len(), 4);
    assert_eq!(objects[0].mask, Some(PixelMaskIndex(1)));
    assert_eq!(objects[1].mask, Some(PixelMaskIndex(0)));
    assert_eq!(objects[2].mask, Some(PixelMaskIndex(2)));
    assert_eq!(objects[3].mask, Some(PixelMaskIndex(0)));
}

#[test]
fn shared_mask_source_across_colors_reuses_managed_mask_id_in_scene() {
    let mesh = dummy_mesh();
    let texture = dummy_texture();
    let shared_mask = dummy_mask();

    let draw = Draw {
        color: vec![
            make_color(
                mesh.clone(),
                texture.clone(),
                Some(Mask {
                    mesh: mesh.clone(),
                    mask: shared_mask.clone(),
                    transform: translation(5.0, 0.0, 0.0),
                }),
                0.5,
            ),
            make_color(
                mesh.clone(),
                texture,
                Some(Mask {
                    mesh,
                    mask: shared_mask.clone(),
                    transform: translation(12.0, 8.0, 0.0),
                }),
                0.75,
            ),
        ]
        .into(),
        mask: None,
    };

    let view = RenderTestView::new(1, draw);
    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();
    tree.update(&view, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    let scene = render::render(&mut tree, env, &mut services).unwrap();

    assert_eq!(scene.pixel_masks.len(), 2);
    assert_ne!(scene.pixel_masks[0].texture, shared_mask.id());
    assert_eq!(scene.pixel_masks[0].texture, scene.pixel_masks[1].texture);
    assert_eq!(scene.pixel_masks[0].transform, translation(5.0, 0.0, 0.0));
    assert_eq!(scene.pixel_masks[1].transform, translation(12.0, 8.0, 0.0));
    assert_eq!(scene.phases[0].objects[0].mask, Some(PixelMaskIndex(0)));
    assert_eq!(scene.phases[0].objects[1].mask, Some(PixelMaskIndex(1)));
}
