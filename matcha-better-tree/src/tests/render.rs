use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use render_interface::{
    MaskDescriptor, MaskSource, MeshDescriptor, MeshSource, PixelMaskIndex, PrepareOutputLayout,
    TextureDescriptor, TextureSource,
};

use super::*;

#[derive(Clone)]
struct RenderTestView {
    key: u64,
    draw: Draw,
    children: Vec<(RenderTestView, Matrix4<f32>)>,
    extent: crate::metrics::Extent,
    render_calls: Arc<AtomicUsize>,
}

impl RenderTestView {
    fn new(key: u64, draw: Draw) -> Self {
        Self {
            key,
            draw,
            children: Vec::new(),
            extent: crate::metrics::Extent::Unbounded,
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
    extent: crate::metrics::Extent,
    render_calls: Arc<AtomicUsize>,
}

impl View for RenderTestView {
    type W = RenderTestWidget;
    type ChildData = Matrix4<f32>;

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, Matrix4<f32>>,
    ) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let mut dirty = Dirty::RENDER;
            if widget.extent != self.extent {
                dirty |= Dirty::BOUNDS;
                widget.extent = self.extent;
            }
            widget.draw = self.draw.clone();
            (widget, dirty)
        } else {
            (
                Box::new(RenderTestWidget {
                    extent: self.extent,
                    draw: self.draw.clone(),
                    render_calls: Arc::clone(&self.render_calls),
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|ctx| {
            for (child, affine) in &self.children {
                ctx.child_with(child, *affine);
            }
        });
        (widget, dirty)
    }
}

impl Widget for RenderTestWidget {
    type V = RenderTestView;

    fn measure(
        &self,
        _: Constraints,
        mut children: MeasureChildren<'_, Matrix4<f32>>,
        ctx: &mut Context,
    ) -> Measured {
        children.for_each(|_, mut child| {
            child.measure(Constraints::default(), ctx);
        });
        Measured::exact(bounds())
    }

    fn layout(
        &mut self,
        _: Bounds,
        mut children: Children<'_, Matrix4<f32>>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        children.for_each(|affine, mut child| {
            child.layout(position(*affine), ctx);
        });
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for RenderTestWidget {}

impl WidgetRender for RenderTestWidget {
    fn animate(
        &self,
        _: Bounds,
        _: web_time::Instant,
        paints: &mut [crate::widget::PaintParams],
    ) -> crate::widget::NextPoll {
        for paint in paints {
            paint.opacity *= 0.5;
        }
        crate::widget::NextPoll::Poll
    }

    fn paint_bounds(&self, _: Bounds) -> crate::metrics::Extent {
        self.extent
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.render_calls.fetch_add(1, Ordering::Relaxed);
        self.draw.clone()
    }
}

fn laid_out_ui(view: &RenderTestView, env: FrameEnv) -> StandaloneUi {
    let mut ui = StandaloneUi::new();
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    ui
}

#[test]
fn apply_combines_local_render_changes_with_child_layout_changes() {
    let env = FrameEnv::default();
    let view = RenderTestView::new(1, Draw::default());
    let mut ui = laid_out_ui(&view, env);
    ui.render(env).unwrap();
    let root = ui.tree.root().unwrap();
    let caches = ui.tree.node_ref(root).unwrap().caches();
    assert!(caches.has_layout());
    assert!(caches.has_render());

    // The parent reports only RENDER. Adding the child also requires LAYOUT.
    let view = view.with_child(RenderTestView::new(2, Draw::default()), Matrix4::identity());
    ui.update(&view, env);
    let _ = ui.poll(env);
    let caches = ui.tree.node_ref(root).unwrap().caches();
    assert!(!caches.has_layout());
    assert!(!caches.has_render());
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

fn make_color(
    mesh: MeshSource,
    texture: TextureSource,
    mask: Option<Mask>,
    opacity: f32,
    reads_backdrop: bool,
) -> Paint {
    Paint {
        mesh,
        texture,
        transform: Matrix4::identity(),
        opacity,
        mask,
        render_mode: Default::default(),
        reads_backdrop,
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
            make_color(
                mesh.clone(),
                texture.clone(),
                Some(parent_color_mask),
                0.1,
                false,
            ),
            make_color(mesh.clone(), texture.clone(), None, 0.2, false),
        ]
        .into(),
        mask: Some(parent_subtree_mask),
        ..Draw::default()
    };
    let child_draw = Draw {
        color: vec![
            make_color(
                mesh.clone(),
                texture.clone(),
                Some(child_color_mask),
                0.3,
                false,
            ),
            make_color(mesh, texture, None, 0.4, false),
        ]
        .into(),
        mask: None,
        ..Draw::default()
    };

    let child_affine = translation(10.0, 20.0, 0.0);
    let view = RenderTestView::new(1, parent_draw)
        .with_child(RenderTestView::new(2, child_draw), child_affine);

    let env = FrameEnv::default();
    let mut ui = laid_out_ui(&view, env);
    let scene = ui.render(env).unwrap();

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
                false,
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
                false,
            ),
        ]
        .into(),
        mask: None,
        ..Draw::default()
    };

    let view = RenderTestView::new(1, draw);
    let env = FrameEnv::default();
    let mut ui = laid_out_ui(&view, env);
    let scene = ui.render(env).unwrap();

    assert_eq!(scene.pixel_masks.len(), 2);
    assert_ne!(scene.pixel_masks[0].texture, shared_mask.id());
    assert_eq!(scene.pixel_masks[0].texture, scene.pixel_masks[1].texture);
    assert_eq!(scene.pixel_masks[0].transform, translation(5.0, 0.0, 0.0));
    assert_eq!(scene.pixel_masks[1].transform, translation(12.0, 8.0, 0.0));
    assert_eq!(scene.phases[0].objects[0].mask, Some(PixelMaskIndex(0)));
    assert_eq!(scene.phases[0].objects[1].mask, Some(PixelMaskIndex(1)));
}

#[test]
fn cached_paint_keeps_its_explicit_render_mode() {
    use crate::widget::RenderMode;
    let mut paint = make_color(dummy_mesh(), dummy_texture(), None, 1., false);
    paint.render_mode = RenderMode::Transparent;
    let view = RenderTestView::new(
        1,
        Draw {
            color: vec![paint].into(),
            mask: None,
            ..Draw::default()
        },
    );
    let env = FrameEnv::default();
    let mut ui = laid_out_ui(&view, env);
    for _ in 0..2 {
        let scene = ui.render(env).unwrap();
        assert_eq!(
            scene.phases[0].objects[0].render_mode,
            RenderMode::Transparent
        );
    }
}

#[test]
fn reads_backdrop_splits_phases_mid_widget_and_reuses_empty_leading_phase() {
    let mesh = dummy_mesh();
    let texture = dummy_texture();
    let env = FrameEnv::default();

    // Leading backdrop color reuses empty phase 0 instead of leaving an empty leading phase.
    let leading_view = RenderTestView::new(
        1,
        Draw {
            color: vec![
                make_color(mesh.clone(), texture.clone(), None, 0.1, true),
                make_color(mesh.clone(), texture.clone(), None, 0.2, false),
            ]
            .into(),
            mask: None,
            ..Draw::default()
        },
    );
    let mut leading_ui = laid_out_ui(&leading_view, env);
    let leading_scene = leading_ui.render(env).unwrap();
    let leading_phases: Vec<Vec<f32>> = leading_scene
        .phases
        .iter()
        .map(|p| p.objects.iter().map(|o| o.opacity).collect())
        .collect();
    assert_eq!(leading_phases, vec![vec![0.1, 0.2]]);

    // Mid-widget [pure, backdrop, pure, backdrop] yields 3 phases: [pure], [backdrop, pure], [backdrop].
    let mid_view = RenderTestView::new(
        2,
        Draw {
            color: vec![
                make_color(mesh.clone(), texture.clone(), None, 0.1, false),
                make_color(mesh.clone(), texture.clone(), None, 0.2, true),
                make_color(mesh.clone(), texture.clone(), None, 0.3, false),
                make_color(mesh, texture, None, 0.4, true),
            ]
            .into(),
            mask: None,
            ..Draw::default()
        },
    );
    let mut mid_ui = laid_out_ui(&mid_view, env);
    let mid_scene = mid_ui.render(env).unwrap();
    let mid_phases: Vec<Vec<f32>> = mid_scene
        .phases
        .iter()
        .map(|p| p.objects.iter().map(|o| o.opacity).collect())
        .collect();
    assert_eq!(mid_phases, vec![vec![0.1], vec![0.2, 0.3], vec![0.4]]);
}

#[test]
fn reads_backdrop_refreshes_texture_id_per_scene_while_keeping_draw_and_child_caches() {
    let mesh = dummy_mesh();
    let pure_tex = dummy_texture();
    let backdrop_desc = TextureDescriptor::scalable([32.0, 24.0], wgpu::TextureFormat::Rgba8Unorm);
    let backdrop_tex = TextureSource::new(backdrop_desc, |_| Ok(()))
        .with_output_layout(PrepareOutputLayout::AnyRegion);
    let backdrop_mask = dummy_mask();
    let child_tex = dummy_texture();

    let parent_draw = Draw {
        color: vec![
            make_color(mesh.clone(), pure_tex, None, 1.0, false),
            make_color(
                mesh.clone(),
                backdrop_tex,
                Some(Mask {
                    mesh: mesh.clone(),
                    mask: backdrop_mask,
                    transform: Matrix4::identity(),
                }),
                0.8,
                true,
            ),
        ]
        .into(),
        mask: None,
        ..Draw::default()
    };
    let child_draw = Draw {
        color: vec![make_color(mesh, child_tex, None, 0.5, false)].into(),
        mask: None,
        ..Draw::default()
    };

    let child_view = RenderTestView::new(2, child_draw);
    let child_calls = Arc::clone(&child_view.render_calls);
    let parent_view =
        RenderTestView::new(1, parent_draw).with_child(child_view, Matrix4::identity());
    let parent_calls = Arc::clone(&parent_view.render_calls);

    let env = FrameEnv::default();
    let mut ui = laid_out_ui(&parent_view, env);

    let scene1 = ui.render(env).unwrap();
    let scene2 = ui.render(env).unwrap();

    // Cached Draw is retained across repeated renders on both parent and pure child.
    assert_eq!(parent_calls.load(Ordering::Relaxed), 1);
    assert_eq!(child_calls.load(Ordering::Relaxed), 1);

    // Phases: [parent pure], [parent backdrop, child pure] — pure child stays in phase 1.
    assert_eq!(scene1.phases.len(), 2);
    assert_eq!(scene2.phases.len(), 2);
    assert_eq!(scene1.phases[0].objects.len(), 1);
    assert_eq!(scene1.phases[1].objects.len(), 2);
    assert_eq!(scene2.phases[0].objects.len(), 1);
    assert_eq!(scene2.phases[1].objects.len(), 2);

    let p1_pure = &scene1.phases[0].objects[0];
    let p2_pure = &scene2.phases[0].objects[0];
    assert_eq!(p1_pure.mesh, p2_pure.mesh);
    assert_eq!(p1_pure.texture, p2_pure.texture);

    let p1_bd = &scene1.phases[1].objects[0];
    let p2_bd = &scene2.phases[1].objects[0];
    assert_eq!(p1_bd.mesh, p2_bd.mesh);
    let m1 = scene1.pixel_masks[p1_bd.mask.unwrap().0 as usize].texture;
    let m2 = scene2.pixel_masks[p2_bd.mask.unwrap().0 as usize].texture;
    assert_eq!(m1, m2);
    assert_ne!(p1_bd.texture, p2_bd.texture);

    let src1 = scene1.resources.texture(p1_bd.texture).unwrap();
    let src2 = scene2.resources.texture(p2_bd.texture).unwrap();
    assert_eq!(*src1.descriptor(), backdrop_desc);
    assert_eq!(*src2.descriptor(), backdrop_desc);
    assert_eq!(src1.output_layout(), PrepareOutputLayout::AnyRegion);
    assert_eq!(src2.output_layout(), PrepareOutputLayout::AnyRegion);

    let c1 = &scene1.phases[1].objects[1];
    let c2 = &scene2.phases[1].objects[1];
    assert_eq!(c1.mesh, c2.mesh);
    assert_eq!(c1.texture, c2.texture);
}

#[test]
fn per_object_backdrop_texture_splits_phase_without_per_scene_id_churn() {
    let mesh = dummy_mesh();
    let pure_tex = dummy_texture();
    let backdrop_desc = TextureDescriptor::scalable([32.0, 24.0], wgpu::TextureFormat::Rgba8Unorm);
    let backdrop_tex = TextureSource::per_object(backdrop_desc, |_| Ok(()))
        .with_output_layout(PrepareOutputLayout::AnyRegion);

    let draw = Draw {
        color: vec![
            make_color(mesh.clone(), pure_tex, None, 1.0, false),
            make_color(mesh, backdrop_tex, None, 0.9, true),
        ]
        .into(),
        mask: None,
        ..Draw::default()
    };
    let view = RenderTestView::new(1, draw);
    let calls = Arc::clone(&view.render_calls);

    let env = FrameEnv::default();
    let mut ui = laid_out_ui(&view, env);

    let scene1 = ui.render(env).unwrap();
    let scene2 = ui.render(env).unwrap();

    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(scene1.phases.len(), 2);
    assert_eq!(scene2.phases.len(), 2);

    let obj1 = &scene1.phases[1].objects[0];
    let obj2 = &scene2.phases[1].objects[0];
    assert_eq!(obj1.texture, obj2.texture);
    let src = scene1.resources.texture(obj1.texture).unwrap();
    assert!(src.is_per_object());
    assert_eq!(*src.descriptor(), backdrop_desc);
    assert_eq!(src.output_layout(), PrepareOutputLayout::AnyRegion);
}

#[test]
fn viewport_skips_render_callbacks_and_reopens_on_extent_change() {
    use crate::metrics::Extent;
    let env = FrameEnv::default().with_viewport_size([100.; 2]);
    let mut leaf = RenderTestView::new(3, Draw::default());
    leaf.extent = Extent::xy(bounds());
    let calls = leaf.render_calls.clone();
    let mut group = RenderTestView::new(2, Draw::default()).with_child(leaf, Matrix4::identity());
    group.extent = Extent::Empty;
    let group_calls = group.render_calls.clone();
    let mut view =
        RenderTestView::new(1, Draw::default()).with_child(group, translation(0., 200., 0.));
    let mut ui = laid_out_ui(&view, env);
    ui.render(env).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(group_calls.load(Ordering::Relaxed), 0);

    view.children[0].0.children[0].0.extent = Extent::new([0., -190., 0.], [10., -180., 0.]);
    ui.update(&view, env);
    let _ = ui.poll(env);
    assert!(
        ui.tree
            .node_ref(ui.tree.root().unwrap())
            .unwrap()
            .caches()
            .has_layout()
    );
    ui.render(env).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(group_calls.load(Ordering::Relaxed), 1);

    view.children[0].0.children[0].0.extent = Extent::xy(bounds());
    ui.update(&view, env);
    let _ = ui.poll(env);
    ui.render(env).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(group_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn only_visible_animated_paints_request_frames_and_reuse_their_sources() {
    use crate::metrics::Extent;
    use crate::widget::NextPoll;
    let env = FrameEnv::default().with_viewport_size([100.; 2]);
    let mut draw = Draw::default();
    draw.color
        .push(make_color(dummy_mesh(), dummy_texture(), None, 1., false));
    draw.color
        .push(make_color(dummy_mesh(), dummy_texture(), None, 1., false));
    draw.animated = 1..2;
    let mut leaf = RenderTestView::new(2, draw);
    leaf.extent = Extent::xy(bounds());
    let mut view = RenderTestView::new(
        1,
        Draw {
            mask: Some(Mask {
                mesh: render_interface::unit_quad(),
                mask: dummy_mask(),
                transform: Matrix4::new_scaling(10.),
            }),
            ..Draw::default()
        },
    )
    .with_child(leaf, translation(0., 50., 0.));
    let mut ui = laid_out_ui(&view, env);
    let hidden = ui.render_frame(env).unwrap();
    assert_eq!(hidden.next_animation, NextPoll::Wait);
    assert!(hidden.scene.phases[0].objects.is_empty());

    view.children[0].1 = Matrix4::identity();
    ui.update(&view, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let first = ui.render_frame(env).unwrap();
    let second = ui.render_frame(env).unwrap();
    assert_eq!(first.next_animation, NextPoll::Poll);
    assert_eq!(second.next_animation, NextPoll::Poll);
    let objects = &second.scene.phases[0].objects;
    assert_eq!(objects[0].opacity, 1.);
    assert_eq!(objects[1].opacity, 0.5);
    assert_eq!(objects[1].mesh, first.scene.phases[0].objects[1].mesh);
    assert_eq!(objects[1].texture, first.scene.phases[0].objects[1].texture);
}

#[test]
fn culling_preserves_sort_runs_and_backdrop_boundaries_without_waking_hidden_paints() {
    use crate::metrics::Extent;
    use render_interface::RenderMode::{Ordered, Transparent};
    let draw = |mode, backdrop| {
        let mut draw = Draw::default();
        let mut paint = make_color(dummy_mesh(), dummy_texture(), None, 0.5, backdrop);
        paint.render_mode = mode;
        draw.color.push(paint);
        draw
    };
    for (mode, backdrop) in [(Ordered, false), (Transparent, false), (Transparent, true)] {
        let mut hidden = RenderTestView::new(3, draw(mode, backdrop));
        hidden.extent = Extent::xy(bounds());
        hidden.draw.animated = 0..1;
        let mut group =
            RenderTestView::new(2, Draw::default()).with_child(hidden, Matrix4::identity());
        group.extent = Extent::Empty;
        let view = RenderTestView::new(1, draw(Transparent, false))
            .with_child(group, translation(0., 200., 0.))
            .with_child(
                RenderTestView::new(4, draw(Transparent, false)),
                translation(0., 0., 5.),
            );
        let env = FrameEnv::default().with_viewport_size([100.; 2]);
        let mut ui = laid_out_ui(&view, env).with_depth_test(true);
        let frame = ui.render_frame(env).unwrap();
        assert_eq!(frame.next_animation, crate::widget::NextPoll::Wait);
        assert_eq!(frame.scene.phases.len(), if backdrop { 2 } else { 1 });
        let objects: Vec<_> = frame.scene.phases.iter().flat_map(|p| &p.objects).collect();
        assert_eq!(objects.len(), 3);
        assert_eq!(objects[1].render_mode, mode);
        assert_eq!(objects[1].opacity, 0.);
    }
}
