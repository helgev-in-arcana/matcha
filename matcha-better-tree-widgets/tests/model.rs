//! Public integration tests for `matcha_better_tree_widgets::model` combined with
//! `matcha_better_tree_widgets::layout`, `matcha_better_tree` passes, and `plain_renderer`.

use std::io::Cursor;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::pass::{input, layout, poll, render};
use matcha_better_tree::services::Services;
use matcha_better_tree::tree::Tree;
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, Draw, HitPolicy, InputEffect, LayoutEffect, MeasureChildren,
    Paint, Propagation, View, Widget,
};
use matcha_better_tree_widgets::layout::{
    Align, Empty, Padding, SizedBox, Stack, column, row,
};
use matcha_better_tree_widgets::metrics::{Alignment, Length};
use matcha_better_tree_widgets::model::{
    Border, Canvas, CanvasVisual, Clip, Color, ColorStop, ContentFit, CornerRadius, EmptyVisual,
    Graphic, Image, ImageData, ImageVisual, LinearGradient, ModelExt, ShapeStyle, Surface,
};
use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
use matcha_window::event::device_event::{
    DeviceEventData, DeviceEventState, ElementState, MouseInput,
};
use nalgebra::{Matrix4, Vector3};
use plain_renderer::{PlacementMode, PlainRenderer, PlainTarget};
use render_interface::{
    PixelMaskIndex, PrepareOutputLayout, Scene, TextureDescriptor, TextureRegion, TextureSource,
};

fn build_and_render(view: &impl View, bounds: Bounds) -> (Tree, Services, Scene) {
    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();
    tree.update(view, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    layout::layout(&mut tree, bounds, env, &mut services);
    let scene = render::render(&mut tree, env, &mut services).expect("render pass succeeds");
    (tree, services, scene)
}

fn dispatch_click(
    tree: &mut Tree,
    position: [f32; 2],
    env: FrameEnv,
    services: &mut Services,
) {
    let mut device = DeviceEventState::default();
    let moved = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position }),
        }))
        .expect("move event");
    let _ = input::input(tree, &moved, env, services);

    let pressed = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            }),
        }))
        .expect("press event");
    let _ = input::input(tree, &pressed, env, services);

    let released = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            }),
        }))
        .expect("release event");
    let _ = input::input(tree, &released, env, services);
}

#[derive(Clone)]
struct ClickLeaf {
    clicks: Arc<AtomicUsize>,
    emit_paint: bool,
    size: Bounds,
}

impl ClickLeaf {
    fn new(clicks: Arc<AtomicUsize>, size: Bounds) -> Self {
        Self {
            clicks,
            emit_paint: true,
            size,
        }
    }
}

impl View for ClickLeaf {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        self.clone()
    }
}

impl Widget for ClickLeaf {
    type V = Self;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.clicks = Arc::clone(&view.clicks);
        self.emit_paint = view.emit_paint;
        self.size = view.size;
        Dirty::empty()
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        if event.on_click(|_| ()).is_some() {
            self.clicks.fetch_add(1, Ordering::Relaxed);
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: Default::default(),
            };
        }
        InputEffect::default()
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        Measured::exact(self.size)
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if self.emit_paint && bounds.x > 0.0 && bounds.y > 0.0 {
            let bytes = Color::WHITE.to_premultiplied_linear_f16_bytes();
            let texture = TextureSource::new(
                TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba16Float),
                move |mut ctx| render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &bytes),
            )
            .with_output_layout(PrepareOutputLayout::AnyRegion);
            draw.color.push(Paint {
                mesh: render_interface::unit_quad(),
                texture,
                transform: Matrix4::new_nonuniform_scaling(&Vector3::new(
                    bounds.x, bounds.y, 1.0,
                )),
                opacity: 1.0,
                mask: None,
                reads_backdrop: false,
            });
        }
        draw
    }
}

fn encode_png(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let img = image::RgbaImage::from_fn(width, height, |x, y| image::Rgba(pixel(x, y)));
    img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("encode test PNG");
    bytes
}

fn create_noop_device_and_queue() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions { enable: true },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    futures::executor::block_on(async {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .expect("noop wgpu adapter");
        adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("noop wgpu device")
    })
}

#[test]
fn noop_plain_renderer_executes_all_model_prepare_callbacks() {
    let (device, queue) = create_noop_device_and_queue();
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("model integration test target"),
        size: wgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    // Opaque PNG -> Rgba8UnormSrgb
    let opaque_png = encode_png(8, 4, |x, _| [200, (x * 20) as u8, 40, 255]);
    let opaque_img = ImageData::from_encoded_bytes(&opaque_png).expect("opaque PNG");
    assert_eq!(opaque_img.format(), wgpu::TextureFormat::Rgba8UnormSrgb);

    // Translucent PNG -> Rgba16Float (premultiplied linear)
    let translucent_png = encode_png(12, 6, |x, y| {
        [255, 128, 64, if (x + y) % 2 == 0 { 128 } else { 255 }]
    });
    let translucent_img =
        ImageData::from_encoded_bytes(&translucent_png).expect("translucent PNG");
    assert_eq!(translucent_img.format(), wgpu::TextureFormat::Rgba16Float);

    // Raw premultiplied RGBA8 and RGBA16F
    let premul8 =
        ImageData::from_premultiplied_rgba8(6, 4, vec![64; 6 * 4 * 4]).expect("premul8");
    let premul16 = ImageData::from_premultiplied_rgba16f(
        4,
        4,
        Color::from_hex_alpha(0x80_C0_FF_80)
            .to_premultiplied_linear_f16_bytes()
            .repeat(16),
    )
    .expect("premul16");

    let solid_rect = SizedBox::fixed(
        40.0,
        30.0,
        Graphic::new(
            ShapeStyle::rect()
                .fill(Color::from_hex(0x22_44_88))
                .border(Border::new(2.0, Color::WHITE)),
        ),
    );
    let grad_rect = SizedBox::fixed(
        40.0,
        30.0,
        Graphic::new(
            ShapeStyle::rect().fill(LinearGradient::horizontal(
                Color::from_rgb8(255, 64, 0),
                Color::from_rgb8(0, 128, 255),
            )),
        ),
    );
    let degen_grad_rect = SizedBox::fixed(
        40.0,
        30.0,
        Graphic::new(ShapeStyle::rect().fill(LinearGradient::new(
            [0.5, 0.5],
            [0.5, 0.5],
            vec![
                ColorStop::new(0.0, Color::WHITE),
                ColorStop::new(1.0, Color::BLACK),
            ],
        ))),
    );
    let rounded_clipped = SizedBox::fixed(
        48.0,
        36.0,
        Surface::new(
            Graphic::new(
                ShapeStyle::rounded_corners(CornerRadius::new(18.0, 0.0, 10.0, 4.0))
                    .fill(LinearGradient::vertical(
                        Color::WHITE,
                        Color::from_hex_alpha(0x33_99_FF_40),
                    ))
                    .stroke(30.0, Color::from_hex(0x11_22_33)),
            ),
            ShapeStyle::rounded(12.0)
                .fill(Color::from_hex_alpha(0x33_CC_66_C0))
                .stroke(3.0, Color::BLACK),
        )
        .clip(true),
    );
    let circle_clipped = SizedBox::fixed(
        44.0,
        44.0,
        Surface::new(
            Graphic::new(ShapeStyle::rect().fill(Color::WHITE)),
            ShapeStyle::circle()
                .fill(Color::from_rgb8(255, 180, 0))
                .stroke(4.0, Color::BLACK),
        )
        .clip(true),
    );
    let ellipse_clipped = SizedBox::fixed(
        56.0,
        32.0,
        Clip::new(
            Graphic::new(
                ShapeStyle::ellipse()
                    .fill(LinearGradient::new(
                        [0.0, 0.0],
                        [1.0, 1.0],
                        vec![
                            ColorStop::new(0.0, Color::BLACK),
                            ColorStop::new(0.5, Color::from_hex(0x00_FF_CC)),
                            ColorStop::new(1.0, Color::WHITE),
                        ],
                    ))
                    .stroke(3.0, Color::WHITE),
            ),
            ShapeStyle::ellipse(),
        ),
    );

    let canvas = SizedBox::fixed(
        40.0,
        30.0,
        Canvas::with_revision(1, |bounds, _ctx, sink| {
            let tex_bytes = Color::from_hex(0xAA_55_FF).to_premultiplied_linear_f16_bytes();
            let texture = TextureSource::new(
                TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba16Float),
                move |mut ctx| {
                    render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &tex_bytes)
                },
            )
            .with_output_layout(PrepareOutputLayout::AnyRegion);
            sink.push(Paint {
                mesh: render_interface::unit_quad(),
                texture,
                transform: Matrix4::new_nonuniform_scaling(&Vector3::new(
                    bounds.x, bounds.y, 1.0,
                )),
                opacity: 0.9,
                mask: None,
                reads_backdrop: false,
            });
        }),
    );

    let images_row = row()
        .gap(4.0)
        .child(SizedBox::fixed(
            32.0,
            32.0,
            Image::new(opaque_img).fit(ContentFit::Contain),
        ))
        .child(SizedBox::fixed(
            32.0,
            32.0,
            Image::new(translucent_img)
                .fit(ContentFit::Cover)
                .alignment(Alignment::CENTER),
        ))
        .child(SizedBox::fixed(
            4.0,
            4.0,
            Image::new(premul8)
                .fit(ContentFit::None)
                .alignment(Alignment::BOTTOM_RIGHT),
        ))
        .child(SizedBox::fixed(
            24.0,
            24.0,
            Image::new(premul16).fit(ContentFit::Fill),
        ));

    let tuple_graphic = SizedBox::fixed(
        36.0,
        36.0,
        Graphic::new((
            ShapeStyle::rect().fill(Color::BLACK),
            ShapeStyle::circle().fill(Color::WHITE),
        )),
    );

    let root = column()
        .gap(6.0)
        .child(
            row()
                .gap(4.0)
                .child(solid_rect)
                .child(grad_rect)
                .child(degen_grad_rect)
                .child(rounded_clipped),
        )
        .child(
            row()
                .gap(4.0)
                .child(circle_clipped)
                .child(ellipse_clipped)
                .child(canvas)
                .child(tuple_graphic),
        )
        .child(images_row);

    let (_tree, _services, scene) = build_and_render(&root, Bounds::xy(256.0, 256.0));
    assert!(!scene.phases[0].objects.is_empty());
    assert!(
        scene.pixel_masks.len() >= 5,
        "expected rounded, circle, ellipse, and Cover/None image overflow masks, got {}",
        scene.pixel_masks.len()
    );

    for mode in [PlacementMode::Atlas, PlacementMode::Dedicated] {
        let mut renderer = PlainRenderer::new(&device, &queue);
        renderer.set_placement_mode(mode);

        let make_target = || PlainTarget {
            region: TextureRegion::whole(&target_view, target_tex.format())
                .expect("whole target region"),
            logical_size: [256.0, 256.0],
            clear: wgpu::Color::TRANSPARENT,
            initial: None,
        };

        renderer
            .render(&scene, make_target())
            .expect("PlainRenderer::render succeeds for all model prepare callbacks");
        let cold = renderer.stats();
        assert!(cold.prepared > 0, "{mode:?}: expected resources prepared");
        assert!(cold.draw_calls > 0, "{mode:?}: expected draw calls");
        assert!(cold.mask_passes > 0, "{mode:?}: expected mask passes");

        // Second render with identical scene hits GPU resource cache cleanly.
        renderer
            .render(&scene, make_target())
            .expect("warm PlainRenderer::render succeeds");
        let warm = renderer.stats();
        assert!(warm.cache_hits > 0, "{mode:?}: expected warm cache hits");
        assert_eq!(warm.prepared, 0, "{mode:?}: no redundant re-preparation");
    }
}

#[test]
fn surface_unclipped_is_passthrough_for_child_and_sibling_behind() {
    let behind_clicks = Arc::new(AtomicUsize::new(0));
    let child_clicks = Arc::new(AtomicUsize::new(0));

    let behind = ClickLeaf::new(Arc::clone(&behind_clicks), Bounds::xy(100.0, 100.0));
    let front_overlay = row()
        // Left half [0..50]: unclipped Surface over Empty must NOT steal clicks from `behind`.
        .child(SizedBox::fixed(
            50.0,
            100.0,
            Surface::new(Empty::new(), ShapeStyle::rect().fill(Color::WHITE)),
        ))
        // Right half [50..100]: unclipped Surface over ClickLeaf delivers clicks to child.
        .child(SizedBox::fixed(
            50.0,
            100.0,
            Surface::new(
                ClickLeaf::new(Arc::clone(&child_clicks), Bounds::xy(50.0, 100.0)),
                ShapeStyle::rect().fill(Color::BLACK),
            ),
        ));

    let root = Stack::new().child(behind).child(front_overlay);

    let env = FrameEnv::default();
    let (mut tree, mut services, scene) = build_and_render(&root, Bounds::xy(100.0, 100.0));
    assert!(scene.pixel_masks.is_empty());

    // Click left half -> passes through unclipped Surface to `behind`.
    dispatch_click(&mut tree, [25.0, 50.0], env, &mut services);
    assert_eq!(behind_clicks.load(Ordering::Relaxed), 1);
    assert_eq!(child_clicks.load(Ordering::Relaxed), 0);

    // Click right half -> reaches `child` inside Surface and stops propagation.
    dispatch_click(&mut tree, [75.0, 50.0], env, &mut services);
    assert_eq!(behind_clicks.load(Ordering::Relaxed), 1);
    assert_eq!(child_clicks.load(Ordering::Relaxed), 1);
}

#[test]
fn clipped_surface_and_clip_prune_corner_clicks_and_support_hit_test_opt_out() {
    let env = FrameEnv::default();

    // 1. Surface::clip(true) with Circle
    let surface_clicks = Arc::new(AtomicUsize::new(0));
    let leaf = ClickLeaf::new(Arc::clone(&surface_clicks), Bounds::xy(100.0, 100.0));
    let clipped_surface =
        Surface::new(leaf, ShapeStyle::circle().fill(Color::WHITE)).clip(true);

    let (mut tree, mut services, scene) =
        build_and_render(&clipped_surface, Bounds::xy(100.0, 100.0));
    assert_eq!(scene.pixel_masks.len(), 1);

    // Corner (3, 3) is outside the inscribed circle -> pruned.
    dispatch_click(&mut tree, [3.0, 3.0], env, &mut services);
    assert_eq!(surface_clicks.load(Ordering::Relaxed), 0);
    // Center (50, 50) is inside -> delivered.
    dispatch_click(&mut tree, [50.0, 50.0], env, &mut services);
    assert_eq!(surface_clicks.load(Ordering::Relaxed), 1);

    // Opt-out via clip_hit_test(false) keeps visual mask while allowing corner clicks.
    let visual_only_surface = clipped_surface.clip_hit_test(false);
    tree.update(&visual_only_surface, env, &mut services);
    layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
    let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
    assert_eq!(scene.pixel_masks.len(), 1);
    dispatch_click(&mut tree, [3.0, 3.0], env, &mut services);
    assert_eq!(surface_clicks.load(Ordering::Relaxed), 2);

    // 2. Clip::rounded(child, 40.0)
    let clip_clicks = Arc::new(AtomicUsize::new(0));
    let clip_leaf = ClickLeaf::new(Arc::clone(&clip_clicks), Bounds::xy(100.0, 100.0));
    let rounded_clip = Clip::rounded(clip_leaf, 40.0);

    let (mut tree, mut services, scene) =
        build_and_render(&rounded_clip, Bounds::xy(100.0, 100.0));
    assert_eq!(scene.pixel_masks.len(), 1);
    assert_eq!(scene.phases[0].objects.len(), 1);

    dispatch_click(&mut tree, [3.0, 3.0], env, &mut services);
    assert_eq!(clip_clicks.load(Ordering::Relaxed), 0);
    dispatch_click(&mut tree, [50.0, 50.0], env, &mut services);
    assert_eq!(clip_clicks.load(Ordering::Relaxed), 1);

    let visual_only_clip = rounded_clip.clip_hit_test(false);
    tree.update(&visual_only_clip, env, &mut services);
    layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
    let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
    assert_eq!(scene.pixel_masks.len(), 1);
    dispatch_click(&mut tree, [3.0, 3.0], env, &mut services);
    assert_eq!(clip_clicks.load(Ordering::Relaxed), 2);
}

#[test]
fn zero_size_bounds_emit_zero_objects_and_explicit_zero_clip_masks_overflow() {
    let img = ImageData::from_premultiplied_rgba8(16, 16, vec![255; 16 * 16 * 4]).expect("img");
    let canvas_calls = Arc::new(AtomicUsize::new(0));
    let canvas_calls_ref = Arc::clone(&canvas_calls);

    // Unclipped visuals emit 0 objects and 0 masks on zero bounds.
    let unclipped_root = Stack::new()
        .child(Surface::new(
            Graphic::new(ShapeStyle::circle().fill(Color::WHITE).stroke(2.0, Color::BLACK)),
            ShapeStyle::rounded(10.0)
                .fill(LinearGradient::horizontal(Color::BLACK, Color::WHITE))
                .stroke(2.0, Color::WHITE),
        ))
        .child(Image::new(img).fit(ContentFit::Cover))
        .child(Canvas::with_revision(1, move |_, _, _| {
            canvas_calls_ref.fetch_add(1, Ordering::Relaxed);
        }));

    for zero_bounds in [
        Bounds::xy(0.0, 0.0),
        Bounds::xy(0.0, 50.0),
        Bounds::xy(50.0, 0.0),
    ] {
        let (_tree, _services, scene) = build_and_render(&unclipped_root, zero_bounds);
        assert!(
            scene.phases[0].objects.is_empty(),
            "zero bounds {zero_bounds:?} must emit 0 objects"
        );
        assert!(
            scene.pixel_masks.is_empty(),
            "unclipped zero bounds {zero_bounds:?} must emit 0 pixel masks"
        );
    }
    assert_eq!(canvas_calls.load(Ordering::Relaxed), 0);

    // Explicit Clip and Surface::clip(true) with zero area must emit a valid zero-coverage
    // PixelMask so overflowing descendants (e.g. fixed child under Align) stay clipped.
    let overflowing_child = Align::new(
        Alignment::TOP_LEFT,
        SizedBox::new(Graphic::new(ShapeStyle::rect().fill(Color::WHITE)))
            .width(Length::px(40.0))
            .height(Length::px(40.0)),
    );
    let collapsed_clip = Clip::rect(overflowing_child.clone());
    let (_tree, _services, clip_scene) = build_and_render(&collapsed_clip, Bounds::xy(0.0, 40.0));
    assert_eq!(clip_scene.phases[0].objects.len(), 1);
    assert_eq!(clip_scene.pixel_masks.len(), 1);
    assert_eq!(
        clip_scene.phases[0].objects[0].mask,
        Some(PixelMaskIndex(0)),
        "overflowing child under collapsed Clip must inherit zero-coverage mask"
    );

    let collapsed_surface =
        Surface::new(overflowing_child, ShapeStyle::rect().fill(Color::BLACK)).clip(true);
    let (_tree, _services, surf_scene) =
        build_and_render(&collapsed_surface, Bounds::xy(0.0, 40.0));
    assert_eq!(surf_scene.phases[0].objects.len(), 1);
    assert_eq!(surf_scene.pixel_masks.len(), 1);
    assert_eq!(
        surf_scene.phases[0].objects[0].mask,
        Some(PixelMaskIndex(0)),
        "overflowing child under collapsed Surface::clip(true) must inherit zero-coverage mask"
    );

    // Confirm PlainRenderer accepts the zero-coverage mask on the NOOP device.
    let (device, queue) = create_noop_device_and_queue();
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("collapsed clip test target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut renderer = PlainRenderer::new(&device, &queue);
    let target = PlainTarget {
        region: TextureRegion::whole(&target_view, wgpu::TextureFormat::Rgba8Unorm)
            .expect("valid region"),
        logical_size: [64.0, 64.0],
        clear: wgpu::Color::TRANSPARENT,
        initial: None,
    };
    render_interface::Renderer::render(&mut renderer, &clip_scene, target)
        .expect("PlainRenderer accepts collapsed zero-coverage clip mask");
}

#[test]
fn nested_clip_and_clipped_surface_build_valid_pixel_mask_parent_chains() {
    let leaf = Graphic::new(ShapeStyle::rect().fill(Color::WHITE));
    let inner_clip = Clip::rounded(leaf, 10.0);
    let mid_surface = Surface::new(inner_clip, ShapeStyle::circle().fill(Color::BLACK)).clip(true);
    let outer_clip = Clip::rect(mid_surface);

    let (_tree, _services, scene) = build_and_render(&outer_clip, Bounds::xy(100.0, 100.0));
    assert_eq!(scene.pixel_masks.len(), 3);
    assert_eq!(scene.pixel_masks[0].parent, None);
    assert_eq!(scene.pixel_masks[1].parent, Some(PixelMaskIndex(0)));
    assert_eq!(scene.pixel_masks[2].parent, Some(PixelMaskIndex(1)));

    // Mid Surface's circle fill and inner Graphic's rect fill both appear in order under masks 1 and 2.
    assert_eq!(scene.phases[0].objects.len(), 2);
    assert_eq!(scene.phases[0].objects[0].mask, Some(PixelMaskIndex(1)));
    assert_eq!(scene.phases[0].objects[1].mask, Some(PixelMaskIndex(2)));
}

#[test]
fn model_ext_postfix_chaining_composes_with_layout_containers() {
    let view = Align::center(
        Padding::all(
            8.0,
            row()
                .gap(10.0)
                .child(SizedBox::fixed(
                    30.0,
                    20.0,
                    Graphic::new(ShapeStyle::rect().fill(Color::BLACK)),
                ))
                .child(SizedBox::fixed(
                    40.0,
                    20.0,
                    Graphic::new(ShapeStyle::circle().fill(Color::WHITE)),
                ))
                .clip_with(ShapeStyle::rect()),
        )
        .surface(
            ShapeStyle::rounded(6.0)
                .fill(Color::from_hex(0x20_20_20))
                .stroke(1.0, Color::WHITE),
        )
        .clip(true),
    );

    let (_tree, _services, scene) = build_and_render(&view, Bounds::xy(200.0, 100.0));
    // Surface fill + Surface border + 2 row child graphics = 4 objects;
    // outer Surface mask (0) -> inner row ModelExt::clip_with mask (1).
    assert_eq!(scene.phases[0].objects.len(), 4);
    assert_eq!(scene.pixel_masks.len(), 2);
    assert_eq!(scene.pixel_masks[0].parent, None);
    assert_eq!(scene.pixel_masks[1].parent, Some(PixelMaskIndex(0)));
    assert_eq!(scene.phases[0].objects[0].mask, Some(PixelMaskIndex(0)));
    assert_eq!(scene.phases[0].objects[1].mask, Some(PixelMaskIndex(0)));
    assert_eq!(scene.phases[0].objects[2].mask, Some(PixelMaskIndex(1)));
    assert_eq!(scene.phases[0].objects[3].mask, Some(PixelMaskIndex(1)));
}

#[test]
fn canvas_visual_with_revision_skips_redraw_until_revision_increments() {
    let calls = Arc::new(AtomicUsize::new(0));
    let build_view = |rev: u64| {
        let calls_ref = Arc::clone(&calls);
        let visual = CanvasVisual::with_revision(rev, move |bounds, _ctx, sink| {
            calls_ref.fetch_add(1, Ordering::Relaxed);
            let bytes = Color::WHITE.to_premultiplied_linear_f16_bytes();
            let texture = TextureSource::new(
                TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba16Float),
                move |mut ctx| render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &bytes),
            )
            .with_output_layout(PrepareOutputLayout::AnyRegion);
            sink.push(Paint {
                mesh: render_interface::unit_quad(),
                texture,
                transform: Matrix4::new_nonuniform_scaling(&Vector3::new(
                    bounds.x, bounds.y, 1.0,
                )),
                opacity: 1.0,
                mask: None,
                reads_backdrop: false,
            });
        });
        SizedBox::fixed(60.0, 40.0, Canvas::from_visual(visual))
    };

    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();

    tree.update(&build_view(1), env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    layout::layout(&mut tree, Bounds::xy(60.0, 40.0), env, &mut services);
    let scene = render::render(&mut tree, env, &mut services).expect("render 1");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(scene.phases[0].objects.len(), 1);

    // Same revision: no redraw.
    tree.update(&build_view(1), env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("render 2");
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Incremented revision: triggers redraw.
    tree.update(&build_view(2), env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("render 3");
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn image_measure_preserves_aspect_ratio_across_layout_constraints() {
    struct ProbeHost {
        constraints: Constraints,
        measured: Arc<Mutex<Vec<Measured>>>,
        child: Image,
    }

    impl View for ProbeHost {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            ProbeHostWidget {
                constraints: self.constraints,
                measured: Arc::clone(&self.measured),
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct ProbeHostWidget {
        constraints: Constraints,
        measured: Arc<Mutex<Vec<Measured>>>,
    }

    impl Widget for ProbeHostWidget {
        type V = ProbeHost;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.constraints = view.constraints;
            Dirty::LAYOUT
        }

        fn measure(
            &self,
            _constraints: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(self.constraints, ctx);
            });
            out
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(self.constraints, ctx);
                self.measured.lock().expect("measured lock").push(m);
                child.layout(
                    Position {
                        bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    let data = ImageData::from_rgba8_srgb(200, 100, vec![255; 200 * 100 * 4]).expect("200x100");
    let measured = Arc::new(Mutex::new(Vec::new()));
    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();

    let cases = [
        // Finite width, unbounded height -> 100x50 (2:1 preserved)
        (
            Constraints::new([0.0, 100.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
            ContentFit::Contain,
            Bounds::xy(100.0, 50.0),
        ),
        // Fixed small width-limited -> 60x30
        (
            Constraints::from_max_size([60.0, 40.0]),
            ContentFit::Contain,
            Bounds::xy(60.0, 30.0),
        ),
        // Fixed small height-limited -> 40x20
        (
            Constraints::from_max_size([100.0, 20.0]),
            ContentFit::Contain,
            Bounds::xy(40.0, 20.0),
        ),
        // Fixed large -> caps at intrinsic 200x100
        (
            Constraints::from_max_size([400.0, 300.0]),
            ContentFit::Contain,
            Bounds::xy(200.0, 100.0),
        ),
        // ContentFit::None -> intrinsic 200x100 even under smaller max constraints
        (
            Constraints::from_max_size([50.0, 50.0]),
            ContentFit::None,
            Bounds::xy(200.0, 100.0),
        ),
    ];

    for (constraints, fit, expected_preferred) in cases {
        measured.lock().expect("measured lock").clear();
        let host = ProbeHost {
            constraints,
            measured: Arc::clone(&measured),
            child: Image::new(data.clone()).fit(fit),
        };
        tree.update(&host, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        let m = measured.lock().expect("measured lock")[0];
        assert_eq!(m.min, Bounds::xy(0.0, 0.0));
        assert!(
            (m.preferred.x - expected_preferred.x).abs() < 1e-4
                && (m.preferred.y - expected_preferred.y).abs() < 1e-4
                && m.preferred.z == expected_preferred.z,
            "expected preferred {:?}, got {:?}",
            expected_preferred,
            m.preferred
        );
        assert_eq!(
            m.max,
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0)
        );
    }

    // Also verify ImageVisual works directly inside Surface.
    let img_surface =
        Surface::new(Empty::new(), ImageVisual::new(data).fit(ContentFit::Cover)).clip(true);
    let (_tree, _services, scene) = build_and_render(&img_surface, Bounds::xy(100.0, 100.0));
    assert_eq!(scene.phases[0].objects.len(), 1);
    assert!(!scene.pixel_masks.is_empty());
}

#[test]
fn tuple_visual_paints_first_before_second_in_scene_object_order() {
    let first = ShapeStyle::rect().fill(Color::BLACK).opacity(0.25);
    let second = ShapeStyle::circle().fill(Color::WHITE).opacity(0.75);
    let graphic = Graphic::new((first, second));

    let (_tree, _services, scene) = build_and_render(&graphic, Bounds::xy(80.0, 60.0));
    assert_eq!(scene.phases[0].objects.len(), 2);
    assert_eq!(scene.phases[0].objects[0].opacity, 0.25);
    assert_eq!(scene.phases[0].objects[1].opacity, 0.75);

    // Tuple clip_mask fallback: (EmptyVisual, ShapeStyle::circle()) uses B's clip mask.
    let fallback_clip = Surface::new(
        Graphic::new(ShapeStyle::rect().fill(Color::WHITE)),
        (EmptyVisual, ShapeStyle::circle()),
    )
    .clip(true);
    let (_tree, _services, scene) = build_and_render(&fallback_clip, Bounds::xy(80.0, 80.0));
    assert_eq!(scene.pixel_masks.len(), 1);
    assert_eq!(scene.phases[0].objects[0].mask, Some(PixelMaskIndex(0)));
}

#[test]
fn diagonal_rounded_clip_rejects_clicks_in_both_clipped_corners() {
    let clicks = Arc::new(AtomicUsize::new(0));
    let leaf = ClickLeaf::new(Arc::clone(&clicks), Bounds::xy(100.0, 100.0));
    let diagonal = ShapeStyle::rounded_corners(CornerRadius::new(100.0, 0.0, 100.0, 0.0));
    let view = Clip::new(leaf, diagonal);

    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();
    tree.update(&view, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

    // (95, 95) lies inside the top-left corner's 100x100 square, but outside the bottom-right arc.
    dispatch_click(&mut tree, [95.0, 95.0], env, &mut services);
    assert_eq!(clicks.load(Ordering::Relaxed), 0);

    // (5, 5) lies outside the top-left arc.
    dispatch_click(&mut tree, [5.0, 5.0], env, &mut services);
    assert_eq!(clicks.load(Ordering::Relaxed), 0);

    // (50, 50) lies inside both arcs.
    dispatch_click(&mut tree, [50.0, 50.0], env, &mut services);
    assert_eq!(clicks.load(Ordering::Relaxed), 1);
}
