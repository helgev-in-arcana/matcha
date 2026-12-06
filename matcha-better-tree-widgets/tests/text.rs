//! Public integration tests for `matcha_better_tree_widgets::model` text primitives
//! (`Text`, `TextVisual`, `TextEngine`, `TextLayout`, `TextStyle`, `TextSpan`) combined with
//! `matcha_better_tree_widgets::layout`, `matcha_better_tree` passes, and `plain_renderer`.

use std::path::Path;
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
use matcha_better_tree_widgets::layout::{FlexItem, FlexSizing, SizedBox, Stack, column, row};
use matcha_better_tree_widgets::model::{
    Clip, Color, FontFamily, FontStyle, FontWeight, GenericFamily, Graphic, LineHeight, ShapeStyle,
    Surface, Text, TextAffinity, TextAlign, TextCursor, TextEngine, TextSpan, TextStyle,
    TextVisual, TextWrap,
};
use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
use matcha_window::event::device_event::{
    DeviceEventData, DeviceEventState, ElementState, MouseInput,
};
use nalgebra::{Matrix4, Vector3};
use plain_renderer::{PlacementMode, PlainRenderer, PlainTarget};
use render_interface::{
    PixelMaskIndex, PrepareOutputLayout, Scene, TextureDescriptor, TextureExtent, TextureRegion,
    TextureSource,
};

fn load_noto_sans_jp_bytes() -> Option<Arc<[u8]>> {
    let font_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
    std::fs::read(&font_path).ok().map(Arc::from)
}

fn engine_with_noto_sans_jp() -> TextEngine {
    if let Some(bytes) = load_noto_sans_jp_bytes() {
        let engine = TextEngine::empty();
        let faces = engine.register_font_bytes(bytes);
        assert!(faces >= 1, "NotoSansJP-VF.ttf must register at least 1 face");
        assert!(
            engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"),
            "Noto Sans JP must bind to GenericFamily::SansSerif"
        );
        engine
    } else {
        TextEngine::new()
    }
}

fn services_with_noto_sans_jp() -> Services {
    let mut services = Services::new();
    services.insert_resource(engine_with_noto_sans_jp());
    services
}

fn build_and_render_with_services(
    view: &impl View,
    bounds: Bounds,
    services: &mut Services,
) -> (Tree, Scene) {
    let env = FrameEnv::default();
    let mut tree = Tree::new();
    tree.update(view, env, services);
    let _ = poll::poll(&mut tree, env, services);
    layout::layout(&mut tree, bounds, env, services);
    let scene = render::render(&mut tree, env, services).expect("render pass succeeds");
    (tree, scene)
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

/// Recording wrapper that captures the exact [`Bounds`] assigned to its child during layout.
struct BoundsProbe<V: View> {
    recorded: Arc<Mutex<Vec<Bounds>>>,
    child: V,
}

impl<V: View> View for BoundsProbe<V> {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        BoundsProbeWidget::<V> {
            recorded: Arc::clone(&self.recorded),
            _marker: std::marker::PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct BoundsProbeWidget<V: View> {
    recorded: Arc<Mutex<Vec<Bounds>>>,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for BoundsProbeWidget<V> {
    type V = BoundsProbe<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.recorded = Arc::clone(&view.recorded);
        Dirty::empty()
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut out = Measured::default();
        children.for_each(|_, mut child| {
            out = child.measure(constraints, ctx);
        });
        out
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        self.recorded.lock().expect("bounds lock").push(bounds);
        children.for_each(|_, mut child| {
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

/// Recording wrapper that measures its child with custom [`Constraints`].
struct MeasureProbe<V: View> {
    constraints: Constraints,
    recorded: Arc<Mutex<Vec<Measured>>>,
    child: V,
}

impl<V: View> View for MeasureProbe<V> {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        MeasureProbeWidget::<V> {
            constraints: self.constraints,
            recorded: Arc::clone(&self.recorded),
            _marker: std::marker::PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct MeasureProbeWidget<V: View> {
    constraints: Constraints,
    recorded: Arc<Mutex<Vec<Measured>>>,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for MeasureProbeWidget<V> {
    type V = MeasureProbe<V>;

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
            self.recorded.lock().expect("measured lock").push(m);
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

fn measure_view(view: impl View, constraints: Constraints, services: &mut Services) -> Measured {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let probe = MeasureProbe {
        constraints,
        recorded: Arc::clone(&recorded),
        child: view,
    };
    let env = FrameEnv::default();
    let mut tree = Tree::new();
    tree.update(&probe, env, services);
    let _ = poll::poll(&mut tree, env, services);
    layout::layout(&mut tree, Bounds::xy(300.0, 300.0), env, services);
    let guard = recorded.lock().expect("measured lock");
    *guard.last().expect("measured must be recorded")
}

#[derive(Clone)]
struct ClickTarget {
    clicks: Arc<AtomicUsize>,
    size: Bounds,
}

impl View for ClickTarget {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        self.clone()
    }
}

impl Widget for ClickTarget {
    type V = Self;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.clicks = Arc::clone(&view.clicks);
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
        if bounds.x > 0.0 && bounds.y > 0.0 {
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

#[test]
fn noop_plain_renderer_renders_plain_cjk_rich_ellipsis_and_composed_text_in_both_modes() {
    let (device, queue) = create_noop_device_and_queue();
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("text integration test target"),
        size: wgpu::Extent3d {
            width: 320,
            height: 320,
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

    let plain = Text::new("Hello Matcha Text!")
        .font_size(16.0)
        .font_weight(FontWeight::BOLD)
        .label("plain-text")
        .key(1);

    let jp_wrapping = SizedBox::fixed(
        140.0,
        64.0,
        Text::new("日本語の文章が指定幅で自然に折り返されて描画されます。")
            .font_size(14.0)
            .align(TextAlign::Start)
            .wrap(TextWrap::Wrap)
            .line_height(LineHeight::font_size_relative(1.3)),
    );

    let rich = SizedBox::fixed(
        260.0,
        40.0,
        Text::rich(vec![
            TextSpan::new("Matcha ")
                .color(Color::from_hex(0x1E_88_E5))
                .font_weight(FontWeight::BOLD),
            TextSpan::new("Rich ")
                .color(Color::from_hex(0xD8_1B_60))
                .underline(true),
            TextSpan::new("日本語")
                .color(Color::from_hex(0x2E7D32))
                .font_size(18.0)
                .strikethrough(true),
            TextSpan::new(" text!")
                .font_style(FontStyle::Italic)
                .letter_spacing(1.5),
        ])
        .font_size(14.0),
    );

    let ellipsized = SizedBox::fixed(
        110.0,
        48.0,
        Text::new("長い日本語とEnglishが混在するテキストを二行で省略記号付きに切り詰めるテストです。")
            .font_size(14.0)
            .max_lines(2)
            .ellipsis(true),
    );

    // TextVisual directly inside Surface background AND layered `(ShapeStyle, TextVisual)` tuple.
    let surface_with_text_visual = SizedBox::fixed(
        150.0,
        36.0,
        Surface::new(
            Text::new("Inside Surface").font_size(13.0).color(Color::WHITE),
            (
                ShapeStyle::rounded(6.0).fill(Color::from_hex(0x26_32_38)),
                TextVisual::new("BG")
                    .font_size(10.0)
                    .color(Color::from_hex_alpha(0xFF_FF_FF_40))
                    .align(TextAlign::End),
            ),
        ),
    );

    let tuple_graphic = SizedBox::fixed(
        140.0,
        32.0,
        Graphic::new((
            ShapeStyle::rect().fill(Color::from_hex(0xEE_EE_EE)),
            TextVisual::new("Badge ラベル")
                .font_size(14.0)
                .color(Color::BLACK)
                .align(TextAlign::Center),
        )),
    );

    let root = column()
        .gap(6.0)
        .child(plain)
        .child(jp_wrapping)
        .child(rich)
        .child(ellipsized)
        .child(
            row()
                .gap(6.0)
                .child(surface_with_text_visual)
                .child(tuple_graphic),
        );

    let mut services = services_with_noto_sans_jp();
    let (_tree, scene) = build_and_render_with_services(&root, Bounds::xy(320.0, 320.0), &mut services);

    // 4 standalone Text objects + Surface (ShapeStyle + TextVisual + child Text) + tuple Graphic (ShapeStyle + TextVisual) = 9 objects.
    assert!(
        scene.phases[0].objects.len() >= 9,
        "expected >= 9 scene objects across all text widgets and composed visuals, got {}",
        scene.phases[0].objects.len()
    );
    assert!(
        scene.pixel_masks.is_empty(),
        "none of the unclipped text widgets or unclipped surfaces should emit clip masks"
    );

    // Verify scalable Rgba16Float + AnyRegion on standalone Text paints.
    let scalable_text_count = scene.phases[0]
        .objects
        .iter()
        .filter(|obj| {
            scene.resources.texture(obj.texture).is_some_and(|tex| {
                let desc = tex.descriptor();
                matches!(desc.size, TextureExtent::Scalable(_))
                    && desc.format == wgpu::TextureFormat::Rgba16Float
                    && tex.output_layout() == PrepareOutputLayout::AnyRegion
            })
        })
        .count();
    assert!(
        scalable_text_count >= 7,
        "expected >= 7 scalable Rgba16Float AnyRegion text paints, got {scalable_text_count}"
    );

    for mode in [PlacementMode::Atlas, PlacementMode::Dedicated] {
        let mut renderer = PlainRenderer::new(&device, &queue);
        renderer.set_placement_mode(mode);

        let make_target = || PlainTarget {
            region: TextureRegion::whole(&target_view, target_tex.format())
                .expect("whole target region"),
            logical_size: [320.0, 320.0],
            clear: wgpu::Color::TRANSPARENT,
            initial: None,
        };

        renderer
            .render(&scene, make_target())
            .expect("cold PlainRenderer::render succeeds for all text prepare callbacks");
        let cold = renderer.stats();
        assert!(cold.prepared > 0, "{mode:?}: expected resources prepared");
        assert!(cold.draw_calls > 0, "{mode:?}: expected draw calls");

        renderer
            .render(&scene, make_target())
            .expect("warm PlainRenderer::render succeeds");
        let warm = renderer.stats();
        assert!(warm.cache_hits > 0, "{mode:?}: expected warm cache hits");
        assert_eq!(warm.prepared, 0, "{mode:?}: no redundant re-preparation");
    }
}

#[test]
fn pure_measured_contract_and_layout_column_row_wrapping_integration() {
    let mut services = services_with_noto_sans_jp();
    let sample = "Matcha layout containers negotiate widths cleanly with wrapping text";
    let narrow_constraints =
        Constraints::new([0.0, 110.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]);

    // NoWrap: exact width regardless of `.ellipsis(true)` vs `.ellipsis(false)`.
    let nowrap_no_ellipsis = measure_view(
        Text::new(sample)
            .font_size(16.0)
            .wrap(TextWrap::NoWrap)
            .ellipsis(false),
        narrow_constraints,
        &mut services,
    );
    let nowrap_with_ellipsis = measure_view(
        Text::new(sample)
            .font_size(16.0)
            .wrap(TextWrap::NoWrap)
            .ellipsis(true),
        narrow_constraints,
        &mut services,
    );
    assert_eq!(nowrap_no_ellipsis, nowrap_with_ellipsis);
    assert_eq!(nowrap_no_ellipsis.min, nowrap_no_ellipsis.preferred);
    assert_eq!(nowrap_no_ellipsis.preferred, nowrap_no_ellipsis.max);
    assert!(nowrap_no_ellipsis.preferred.x > 110.0);

    // Wrap: min <= preferred <= max regardless of `.ellipsis(true)` vs `.ellipsis(false)`.
    let wrap_no_ellipsis = measure_view(
        Text::new(sample)
            .font_size(16.0)
            .wrap(TextWrap::Wrap)
            .ellipsis(false),
        narrow_constraints,
        &mut services,
    );
    let wrap_with_ellipsis = measure_view(
        Text::new(sample)
            .font_size(16.0)
            .wrap(TextWrap::Wrap)
            .ellipsis(true),
        narrow_constraints,
        &mut services,
    );
    assert_eq!(wrap_no_ellipsis, wrap_with_ellipsis);
    assert!(wrap_no_ellipsis.min.x <= wrap_no_ellipsis.preferred.x);
    assert!(wrap_no_ellipsis.preferred.x <= wrap_no_ellipsis.max.x);
    assert!(wrap_no_ellipsis.preferred.y > nowrap_no_ellipsis.preferred.y);

    // Integration with `layout::column`: narrow column wraps text to taller height than wide column.
    let narrow_bounds = Arc::new(Mutex::new(Vec::new()));
    let wide_bounds = Arc::new(Mutex::new(Vec::new()));

    let narrow_col = column().child(BoundsProbe {
        recorded: Arc::clone(&narrow_bounds),
        child: Text::new("日本語と英語が混ざった長めの文章がカラム内で自動的に折り返されます。")
            .font_size(16.0),
    });
    let wide_col = column().child(BoundsProbe {
        recorded: Arc::clone(&wide_bounds),
        child: Text::new("日本語と英語が混ざった長めの文章がカラム内で自動的に折り返されます。")
            .font_size(16.0),
    });

    let _ = build_and_render_with_services(&narrow_col, Bounds::xy(100.0, 400.0), &mut services);
    let _ = build_and_render_with_services(&wide_col, Bounds::xy(600.0, 400.0), &mut services);

    let narrow_b = *narrow_bounds.lock().expect("narrow lock").last().expect("narrow bounds");
    let wide_b = *wide_bounds.lock().expect("wide lock").last().expect("wide bounds");
    assert!(
        narrow_b.x <= 100.0 + 1e-3,
        "narrow column text width {} should fit <= 100",
        narrow_b.x
    );
    assert!(
        narrow_b.y > wide_b.y,
        "narrow column text height ({}) must exceed wide column height ({})",
        narrow_b.y,
        wide_b.y
    );

    // Integration with `layout::row`: fixed icon sibling + flex wrapping text share width cleanly.
    let row_text_bounds = Arc::new(Mutex::new(Vec::new()));
    let layout_row = row()
        .gap(10.0)
        .child(SizedBox::fixed(50.0, 20.0, Graphic::new(ShapeStyle::rect().fill(Color::BLACK))))
        .child_with(
            BoundsProbe {
                recorded: Arc::clone(&row_text_bounds),
                child: Text::new(sample).font_size(14.0),
            },
            FlexItem {
                sizing: FlexSizing::expand(1.0),
                align: None,
            },
        );
    let _ = build_and_render_with_services(&layout_row, Bounds::xy(180.0, 200.0), &mut services);
    let text_b = *row_text_bounds.lock().expect("row lock").last().expect("row text bounds");
    assert!(
        (text_b.x - 120.0).abs() <= 1.0,
        "flex wrapping text in 180px row with 50px sibling + 10px gap should receive ~120px width, got {}",
        text_b.x
    );
    assert!(text_b.y > 20.0, "wrapping text in 120px slot should wrap across multiple lines");
}

#[test]
fn empty_whitespace_zero_opacity_and_zero_bounds_emit_zero_objects_and_masks() {
    let cases = [
        (Text::new(""), Bounds::xy(120.0, 40.0)),
        (Text::new("   \t\n  "), Bounds::xy(120.0, 40.0)),
        (Text::rich(Vec::new()), Bounds::xy(120.0, 40.0)),
        (Text::rich(vec![TextSpan::new("")]), Bounds::xy(120.0, 40.0)),
        (Text::new("Hidden").opacity(0.0), Bounds::xy(120.0, 40.0)),
        (
            Text::new("Hidden").color(Color::TRANSPARENT),
            Bounds::xy(120.0, 40.0),
        ),
        (Text::new("Hidden").max_lines(0), Bounds::xy(120.0, 40.0)),
        (Text::new("Zero width"), Bounds::xy(0.0, 40.0)),
        (Text::new("Zero height"), Bounds::xy(120.0, 0.0)),
    ];

    for (view, bounds) in cases {
        let mut services = services_with_noto_sans_jp();
        let (_tree, scene) = build_and_render_with_services(&view, bounds, &mut services);
        let total_objects: usize = scene.phases.iter().map(|p| p.objects.len()).sum();
        assert_eq!(total_objects, 0, "expected 0 scene objects for {view:?} in {bounds:?}");
        assert!(
            scene.pixel_masks.is_empty(),
            "expected 0 pixel masks for {view:?} in {bounds:?}"
        );
    }
}

#[test]
fn text_is_unclipped_by_default_and_clip_rect_adds_mask_orthogonally() {
    let mut services = services_with_noto_sans_jp();
    let overflowing = Text::new("This long non-wrapping line overflows a tiny 30px box")
        .font_size(18.0)
        .wrap(TextWrap::NoWrap);

    let unclipped = SizedBox::fixed(30.0, 20.0, overflowing.clone());
    let (_tree, unclipped_scene) =
        build_and_render_with_services(&unclipped, Bounds::xy(200.0, 100.0), &mut services);
    assert_eq!(unclipped_scene.phases[0].objects.len(), 1);
    assert!(
        unclipped_scene.pixel_masks.is_empty(),
        "Text must NOT clip by default"
    );
    assert!(unclipped_scene.phases[0].objects[0].mask.is_none());

    let clipped = SizedBox::fixed(30.0, 20.0, Clip::rect(overflowing));
    let (_tree, clipped_scene) =
        build_and_render_with_services(&clipped, Bounds::xy(200.0, 100.0), &mut services);
    assert_eq!(clipped_scene.phases[0].objects.len(), 1);
    assert_eq!(
        clipped_scene.pixel_masks.len(),
        1,
        "wrapping Text in Clip::rect must add exactly 1 clip mask"
    );
    assert_eq!(
        clipped_scene.phases[0].objects[0].mask,
        Some(PixelMaskIndex(0))
    );
}

#[test]
fn font_registration_and_font_generation_invalidation_updates_retained_text_widget() {
    let engine = TextEngine::empty();
    assert_eq!(engine.font_generation(), 0);

    let mut services = Services::new();
    services.insert_resource(engine);

    let env = FrameEnv::default();
    let mut tree = Tree::new();
    let view = Text::new("日本語とLatin").font_size(18.0);

    // Before any font is registered, the widget still updates/layouts/renders without panicking.
    tree.update(&view, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    layout::layout(&mut tree, Bounds::xy(240.0, 60.0), env, &mut services);
    let scene_before = render::render(&mut tree, env, &mut services).expect("render before font");
    assert_eq!(
        scene_before.phases[0].objects.len(),
        0,
        "empty font collection has no glyph ink to render"
    );

    // Register NotoSansJP-VF.ttf into the shared TextEngine resource and bind SansSerif.
    let Some(font_bytes) = load_noto_sans_jp_bytes() else {
        return;
    };
    let shared_engine = services
        .resource::<TextEngine>()
        .expect("TextEngine resource must exist");
    let faces = shared_engine.register_font_bytes(font_bytes);
    assert!(faces >= 1);
    assert_eq!(shared_engine.font_generation(), 1);
    assert!(shared_engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
    assert_eq!(shared_engine.font_generation(), 2);

    // Next frame (`poll -> layout -> render`) on the SAME retained widget invalidates via font_generation.
    let summary = poll::poll(&mut tree, env, &mut services);
    assert!(
        summary.dirty.contains(Dirty::LAYOUT) && summary.dirty.contains(Dirty::RENDER),
        "poll must detect font_generation change and mark LAYOUT | RENDER dirty"
    );
    layout::layout(&mut tree, Bounds::xy(240.0, 60.0), env, &mut services);
    let scene_after = render::render(&mut tree, env, &mut services).expect("render after font");
    assert_eq!(
        scene_after.phases[0].objects.len(),
        1,
        "font_generation bump must invalidate cached layout and render newly loaded glyphs"
    );

    // Also verify update(&same_view) detects subsequent font_generation bumps cleanly.
    assert!(shared_engine.set_generic_family(GenericFamily::SystemUi, "Noto Sans JP"));
    assert_eq!(shared_engine.font_generation(), 3);
    tree.update(&view, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    layout::layout(&mut tree, Bounds::xy(240.0, 60.0), env, &mut services);
    let scene_after_update =
        render::render(&mut tree, env, &mut services).expect("render after second font bump");
    assert_eq!(scene_after_update.phases[0].objects.len(), 1);
}

#[test]
fn text_layout_editing_primitives_work_on_latin_and_japanese_multiline_text() {
    let engine = engine_with_noto_sans_jp();
    let style = TextStyle::new().font_size(16.0);
    let text = "Hello Matcha\n日本語の編集テスト";
    let mut layout = engine.shape_plain(text, &style);
    layout.break_lines(None, TextAlign::Start, None);
    assert_eq!(layout.line_count(), 2);

    // Start caret.
    let c0 = layout.cursor_from_byte_index(0, TextAffinity::Downstream);
    assert_eq!(c0.index(), 0);
    let r0 = layout.caret_rect(c0, 2.0);
    assert_eq!(r0.width, 2.0);
    assert!(r0.height > 0.0);

    // Move right / left across Latin characters.
    let c1 = layout.move_cursor_right(c0);
    assert_eq!(c1.index(), 1);
    let r1 = layout.caret_rect(c1, 2.0);
    assert!(r1.x > r0.x);
    assert_eq!(layout.move_cursor_left(c1).index(), 0);

    // Line end & line start on line 0.
    let line0_end = layout.move_cursor_line_end(c0);
    assert_eq!(line0_end.index(), "Hello Matcha".len());
    assert_eq!(layout.move_cursor_line_start(line0_end).index(), 0);

    // Move down to Japanese line 1 and step through multi-byte UTF-8 characters.
    let line1_start_byte = "Hello Matcha\n".len();
    let jp_start = layout.cursor_from_byte_index(line1_start_byte, TextAffinity::Downstream);
    let jp_r0 = layout.caret_rect(jp_start, 2.0);
    assert!(jp_r0.y > r0.y, "line 1 caret must sit below line 0");

    let jp_next = layout.move_cursor_right(jp_start);
    assert_eq!(
        jp_next.index(),
        line1_start_byte + "日".len(),
        "moving right across '日' must advance by 3 UTF-8 bytes"
    );
    let jp_r1 = layout.caret_rect(jp_next, 2.0);
    assert!(jp_r1.x > jp_r0.x);
    assert_eq!(layout.move_cursor_left(jp_next).index(), line1_start_byte);

    // Move down from line 0 lands on line 1; move up returns to line 0.
    let down = layout.move_cursor_down(c1);
    assert!(down.index() >= line1_start_byte);
    assert!(text.is_char_boundary(down.index()));
    let up = layout.move_cursor_up(down);
    assert!(up.index() <= "Hello Matcha".len());

    // Hit-test via `cursor_from_point` on line 0 and line 1.
    let hit_line0 = layout.cursor_from_point([r1.x, r1.y + r1.height * 0.5]);
    assert!(hit_line0.index() <= "Hello Matcha".len());
    let hit_line1 = layout.cursor_from_point([jp_r1.x, jp_r1.y + jp_r1.height * 0.5]);
    assert!(hit_line1.index() >= line1_start_byte);
    assert!(text.is_char_boundary(hit_line1.index()));

    // Selection rects across both Latin & Japanese lines.
    let end = layout.cursor_from_byte_index(text.len(), TextAffinity::Upstream);
    let sel_rects = layout.selection_rects(c1, end);
    assert!(
        sel_rects.len() >= 2,
        "multi-line selection must return >= 2 rects, got {}",
        sel_rects.len()
    );
    for rect in &sel_rects {
        assert!(rect.width > 0.0 && rect.height > 0.0);
    }

    // Reversed anchor/focus produces identical coverage count.
    let rev_rects = layout.selection_rects(end, c1);
    assert_eq!(rev_rects.len(), sel_rects.len());

    // Collapsed selection yields no rects.
    assert!(layout.selection_rects(jp_next, jp_next).is_empty());

    // Soft-wrapped Japanese paragraph supports cursor navigation and selection cleanly.
    let wrapped_jp = "日本語の段落が複数行に折り返された状態でカーソル移動と選択範囲を確認します。";
    let mut wrapped = engine.shape_plain(wrapped_jp, &style);
    wrapped.break_lines(Some(90.0), TextAlign::Start, None);
    assert!(wrapped.line_count() >= 3);
    let w_start = wrapped.cursor_from_byte_index(0, TextAffinity::Downstream);
    let w_down = wrapped.move_cursor_down(w_start);
    assert!(w_down.index() > 0 && wrapped_jp.is_char_boundary(w_down.index()));
    let w_end = wrapped.cursor_from_byte_index(wrapped_jp.len(), TextAffinity::Upstream);
    assert!(wrapped.selection_rects(w_start, w_end).len() >= 3);
}

#[test]
fn ieee754_edge_cases_default_color_and_passthrough_hit_policy() {
    // Default text color is Color::BLACK.
    assert_eq!(TextStyle::new().text_color(), Color::BLACK);
    assert_eq!(TextVisual::new("abc").text_style().text_color(), Color::BLACK);

    let mut services = services_with_noto_sans_jp();

    // Malformed IEEE 754 inputs never panic and sanitize cleanly.
    let weird = Text::new("日本語 Edge Case!")
        .font_family(FontFamily::SansSerif)
        .font_size(f32::NAN)
        .font_weight(FontWeight::new(f32::INFINITY))
        .font_style(FontStyle::oblique(f32::NEG_INFINITY))
        .line_height(LineHeight::metrics_relative(f32::NAN))
        .letter_spacing(f32::INFINITY)
        .opacity(f32::NAN)
        .ellipsis(true)
        .max_lines(2);

    let measured = measure_view(
        weird.clone(),
        Constraints::new([f32::NAN, f32::INFINITY], [-5.0, f32::NAN], [0.0, 0.0]),
        &mut services,
    );
    assert!(measured.preferred.x.is_finite() && measured.preferred.y.is_finite());

    let (_tree, scene) =
        build_and_render_with_services(&weird, Bounds::xy(100.0, 40.0), &mut services);
    assert_eq!(
        scene.phases[0].objects.len(),
        0,
        "NaN font_size/opacity sanitizes to 0 and emits no paint"
    );

    // Ultra-narrow CJK ellipsis (1px width) degrades cleanly without panicking on UTF-8 boundaries.
    let tiny_ellipsis = SizedBox::fixed(
        1.0,
        24.0,
        Text::new("日本語の長い文章").font_size(16.0).ellipsis(true).max_lines(1),
    );
    let (_tree, tiny_scene) =
        build_and_render_with_services(&tiny_ellipsis, Bounds::xy(100.0, 100.0), &mut services);
    assert_eq!(tiny_scene.phases[0].objects.len(), 1);

    // HitPolicy::PASSTHROUGH: Text overlaid on top of ClickTarget must not block clicks.
    let clicks = Arc::new(AtomicUsize::new(0));
    let overlay = Stack::new()
        .child(ClickTarget {
            clicks: Arc::clone(&clicks),
            size: Bounds::xy(120.0, 40.0),
        })
        .child(Text::new("Click through me").font_size(16.0));

    let env = FrameEnv::default();
    let (mut tree, _scene) =
        build_and_render_with_services(&overlay, Bounds::xy(120.0, 40.0), &mut services);
    dispatch_click(&mut tree, [20.0, 15.0], env, &mut services);
    assert_eq!(
        clicks.load(Ordering::Relaxed),
        1,
        "Text must use HitPolicy::PASSTHROUGH and let clicks reach underlying targets"
    );
    // Keep TextCursor imported & exercised cleanly.
    let default_cursor = TextCursor::default();
    assert_eq!(default_cursor.index(), 0);
    assert_eq!(default_cursor.affinity(), TextAffinity::Downstream);
}

#[test]
fn crlf_nowrap_align_justify_max_lines_and_engine_swap_regressions() {
    let engine = engine_with_noto_sans_jp();
    let style = TextStyle::new().font_size(16.0);

    // 1. Windows CRLF (`A\r\nB`) must produce 2 lines (not 3) and preserve source byte indices.
    let mut crlf = engine.shape_plain("A\r\nB", &style);
    crlf.break_lines(None, TextAlign::Start, None);
    assert_eq!(crlf.line_count(), 2, "A\\r\\nB must be exactly 2 lines");
    let end_cursor = crlf.cursor_from_byte_index("A\r\nB".len(), TextAffinity::Upstream);
    assert_eq!(end_cursor.index(), "A\r\nB".len());
    let b_start = crlf.cursor_from_byte_index(3, TextAffinity::Downstream);
    assert_eq!(b_start.index(), 3);

    // 2. max_lines(1) height with tight LineHeight::absolute(4.0) must not exceed 2-line height,
    //    and cursor_from_point / move_cursor_down must stay inside visible line 0.
    let tight_style = TextStyle::new()
        .font_size(20.0)
        .line_height(LineHeight::absolute(4.0));
    let mut uncapped = engine.shape_plain("A\nB", &tight_style);
    uncapped.break_lines(None, TextAlign::Start, None);
    let mut capped = engine.shape_plain("A\nB", &tight_style);
    capped.break_lines(None, TextAlign::Start, Some(1));
    assert!(
        capped.size()[1] <= uncapped.size()[1] + 1e-4,
        "capped 1-line height ({}) must not exceed 2-line height ({})",
        capped.size()[1],
        uncapped.size()[1]
    );
    let hit_below = capped.cursor_from_point([5.0, 200.0]);
    assert!(hit_below.index() <= 2, "hit test must not enter hidden line B");
    let moved_down = capped.move_cursor_down(TextCursor::new(0, TextAffinity::Downstream));
    assert!(moved_down.index() <= 2, "move_cursor_down must not enter hidden line B");

    // 3. Justify must NOT mutate Measured::max.x across wrap hints.
    let mut services = services_with_noto_sans_jp();
    let para = "alpha beta gamma delta epsilon zeta eta theta";
    let m_start = measure_view(
        Text::new(para).font_size(16.0).align(TextAlign::Start),
        Constraints::new([0.0, 120.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
        &mut services,
    );
    let m_justify = measure_view(
        Text::new(para).font_size(16.0).align(TextAlign::Justify),
        Constraints::new([0.0, 120.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
        &mut services,
    );
    assert!(
        (m_start.max.x - m_justify.max.x).abs() < 1e-3,
        "Justify must not alter intrinsic max.x (start={}, justify={})",
        m_start.max.x,
        m_justify.max.x
    );

    // 4. NoWrap with TextAlign::End must shift the painted quad right inside wide bounds.
    let (_t1, scene_start) = build_and_render_with_services(
        &Text::new("OK")
            .font_size(16.0)
            .wrap(TextWrap::NoWrap)
            .align(TextAlign::Start),
        Bounds::xy(200.0, 40.0),
        &mut services,
    );
    let (_t2, scene_end) = build_and_render_with_services(
        &Text::new("OK")
            .font_size(16.0)
            .wrap(TextWrap::NoWrap)
            .align(TextAlign::End),
        Bounds::xy(200.0, 40.0),
        &mut services,
    );
    let start_x = scene_start.phases[0].objects[0].transform[(0, 3)];
    let end_x = scene_end.phases[0].objects[0].transform[(0, 3)];
    assert!(
        end_x > start_x + 100.0,
        "NoWrap TextAlign::End must paint near right edge (start_x={start_x}, end_x={end_x})"
    );

    // 5. Underlined spaces with NoWrap measure positive width and paint inside shrink-wrapping Align.
    let underlined_spaces = matcha_better_tree_widgets::layout::Align::new(
        matcha_better_tree_widgets::metrics::Alignment::CENTER,
        Text::new("   ")
            .font_size(16.0)
            .underline(true)
            .wrap(TextWrap::NoWrap),
    );
    let (_t3, space_scene) =
        build_and_render_with_services(&underlined_spaces, Bounds::xy(120.0, 40.0), &mut services);
    assert_eq!(
        space_scene.phases[0].objects.len(),
        1,
        "underlined spaces must receive positive width and emit paint"
    );

    // 6. Replacing TextEngine via Services::insert_resource (even generation 0 -> generation 0)
    //    must invalidate retained Text widget caches.
    let env = FrameEnv::default();
    let mut swap_services = Services::new();
    swap_services.insert_resource(TextEngine::empty());
    let mut tree = Tree::new();
    let view = Text::new("Hello").font_size(16.0);
    tree.update(&view, env, &mut swap_services);
    let _ = poll::poll(&mut tree, env, &mut swap_services);
    layout::layout(&mut tree, Bounds::xy(120.0, 40.0), env, &mut swap_services);
    let s_empty = render::render(&mut tree, env, &mut swap_services).expect("render empty");
    assert_eq!(s_empty.phases[0].objects.len(), 0);

    // Insert a brand-new engine (generation 0 with system fonts, or Noto if available).
    swap_services.insert_resource(engine_with_noto_sans_jp());
    let _ = poll::poll(&mut tree, env, &mut swap_services);
    layout::layout(&mut tree, Bounds::xy(120.0, 40.0), env, &mut swap_services);
    let s_loaded = render::render(&mut tree, env, &mut swap_services).expect("render loaded");
    assert_eq!(
        s_loaded.phases[0].objects.len(),
        1,
        "replacing TextEngine resource must invalidate retained Text widget"
    );
}
