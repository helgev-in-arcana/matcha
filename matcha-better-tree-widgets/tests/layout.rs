use std::io::Cursor;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use ::image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use matcha_better_tree::{
    context::{BuildContext, Context},
    env::FrameEnv,
    metrics::{Bounds, Constraints, Measured},
    pass::{layout::layout, poll::poll, render::render},
    services::Services,
    tree::Tree,
    widget::{
        Children, Draw, InputEffect, LayoutEffect, MeasureChildren, MouseRay, Dirty, View,
        Widget,
    },
};
use matcha_better_tree_widgets::{
    AlignItems, AnyView, ColorRect, Column, Container, Image, JustifyContent, Length, ObjectFit,
    Padding, Row, Sides, Sizing, Wrap,
};
use matcha_window::event::device_event::DeviceEvent;
use render_interface::{Object, Scene};

const WINDOW: [f32; 2] = [800.0, 600.0];

#[derive(Default)]
struct Fixture {
    tree: Tree,
    env: FrameEnv,
    services: Services,
}

impl Fixture {
    fn scene(&mut self, view: impl View, size: [f32; 2]) -> Scene {
        self.tree
            .update(&Container::new(view), self.env, &mut self.services);
        let _ = poll(&mut self.tree, self.env, &mut self.services);
        layout(
            &mut self.tree,
            Bounds::xy(size[0], size[1]),
            self.env,
            &mut self.services,
        );
        render(&mut self.tree, self.env, &mut self.services).expect("render scene")
    }
}

fn rect_geom(obj: &Object) -> [f32; 4] {
    let m = &obj.transform;
    [m[(0, 3)], m[(1, 3)], m[(0, 0)], m[(1, 1)]]
}

fn rects(scene: &Scene) -> Vec<[f32; 4]> {
    scene.phases[0].objects.iter().map(rect_geom).collect()
}

fn png(width: u32, height: u32) -> Arc<[u8]> {
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::from(RgbaImage::from_pixel(
        width,
        height,
        Rgba([200, 100, 50, 255]),
    ))
    .write_to(&mut bytes, ImageFormat::Png)
    .expect("encode png");
    bytes.into_inner().into()
}

#[derive(Default)]
struct ProbeLog {
    builds: AtomicUsize,
    allocated: std::sync::Mutex<Vec<Bounds>>,
}

struct WrappableBox {
    key: u64,
    min_w: f32,
    pref_w: f32,
    line_height: f32,
    sizing: Sizing,
    log: Arc<ProbeLog>,
}

struct WrappableWidget {
    min_w: f32,
    pref_w: f32,
    line_height: f32,
    sizing: Sizing,
    log: Arc<ProbeLog>,
}

impl View for WrappableBox {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
        self.log.builds.fetch_add(1, Ordering::Relaxed);
        WrappableWidget {
            min_w: self.min_w,
            pref_w: self.pref_w,
            line_height: self.line_height,
            sizing: self.sizing,
            log: Arc::clone(&self.log),
        }
    }
}

impl Widget for WrappableWidget {
    type V = WrappableBox;

    fn update(&mut self, view: &Self::V, _: &mut Context) -> Dirty {
        if self.min_w == view.min_w
            && self.pref_w == view.pref_w
            && self.line_height == view.line_height
            && self.sizing == view.sizing
        {
            return Dirty::empty();
        }
        self.min_w = view.min_w;
        self.pref_w = view.pref_w;
        self.line_height = view.line_height;
        self.sizing = view.sizing;
        Dirty::LAYOUT
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
        InputEffect::default()
    }

    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> bool {
        false
    }

    fn measure(&self, c: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        let inner = self.sizing.content_constraints(c);
        let width = self
            .pref_w
            .min(inner.max_x())
            .max(self.min_w.min(inner.max_x()));
        let lines = (self.pref_w / width.max(1.0)).ceil().max(1.0);
        let height = lines * self.line_height;
        let content = Measured::new(
            Bounds::xy(self.min_w.min(width), height),
            Bounds::xy(width, height),
            Bounds::xy(self.pref_w.max(width), height),
        );
        self.sizing.measured(c, content)
    }

    fn layout(&mut self, bounds: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        self.log.allocated.lock().unwrap().push(bounds);
        LayoutEffect::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

#[test]
fn column_sizing_and_justify_content_match_css_rules() {
    let mut f = Fixture::default();

    let auto = Column::new()
        .align_items(AlignItems::Start)
        .child(ColorRect::new(50.0, 20.0).with_key(1))
        .child(ColorRect::new(50.0, 40.0).with_key(2));
    assert_eq!(
        rects(&f.scene(auto, WINDOW)),
        vec![[0.0, 0.0, 50.0, 20.0], [0.0, 20.0, 50.0, 40.0]]
    );

    let centered = Column::new()
        .height(Length::Fill)
        .align_items(AlignItems::Start)
        .justify_content(JustifyContent::Center)
        .child(ColorRect::new(50.0, 20.0).with_key(1))
        .child(ColorRect::new(50.0, 40.0).with_key(2));
    assert_eq!(
        rects(&f.scene(centered, WINDOW)),
        vec![[0.0, 270.0, 50.0, 20.0], [0.0, 290.0, 50.0, 40.0]]
    );

    let end = Column::new()
        .height(Length::Fill)
        .align_items(AlignItems::Start)
        .justify_content(JustifyContent::End)
        .child(ColorRect::new(50.0, 20.0).with_key(1))
        .child(ColorRect::new(50.0, 40.0).with_key(2));
    assert_eq!(
        rects(&f.scene(end, WINDOW)),
        vec![[0.0, 540.0, 50.0, 20.0], [0.0, 560.0, 50.0, 40.0]]
    );

    let between = Column::new()
        .height(Length::Fill)
        .align_items(AlignItems::Start)
        .justify_content(JustifyContent::SpaceBetween)
        .child(ColorRect::new(50.0, 20.0).with_key(1))
        .child(ColorRect::new(50.0, 40.0).with_key(2));
    assert_eq!(
        rects(&f.scene(between, WINDOW)),
        vec![[0.0, 0.0, 50.0, 20.0], [0.0, 560.0, 50.0, 40.0]]
    );

    let around = Row::new()
        .width(Length::Px(120.0))
        .justify_content(JustifyContent::SpaceAround)
        .child(ColorRect::new(20.0, 10.0).with_key(1))
        .child(ColorRect::new(40.0, 10.0).with_key(2));
    // Leftover = 60 across 2 items => 30 per item => 15 before first, 30 between.
    assert_eq!(
        rects(&f.scene(around, WINDOW)),
        vec![[15.0, 0.0, 20.0, 10.0], [65.0, 0.0, 40.0, 10.0]]
    );
}

#[test]
fn stretch_percent_min_max_and_aspect_ratio_resolve_consistently() {
    let mut f = Fixture::default();

    // Default AlignItems::Stretch stretches children horizontally unless child has explicit width.
    let stretched = Column::new()
        .width(Length::Px(300.0))
        .child(ColorRect::new(50.0, 20.0).with_key(1))
        .child(
            ColorRect::new(50.0, 20.0)
                .width(Length::Px(80.0))
                .with_key(2),
        );
    assert_eq!(
        rects(&f.scene(stretched, WINDOW)),
        vec![[0.0, 0.0, 300.0, 20.0], [0.0, 20.0, 80.0, 20.0]]
    );

    // Percent & aspect-ratio on leaf widgets inside a Fill row, and Container bounds clamping.
    let sized = Row::new()
        .width(Length::Fill)
        .align_items(AlignItems::Start)
        .child(
            ColorRect::new(10.0, 10.0)
                .width(Length::Percent(25.0))
                .aspect_ratio(2.0)
                .with_key(1),
        )
        .child(
            Container::new(ColorRect::new(50.0, 60.0).align_self(AlignItems::Stretch))
                .min_width(Length::Px(120.0))
                .max_height(Length::Px(25.0))
                .with_key(2),
        );
    // Child 1: 25% of 800 = 200, aspect 2.0 => height 100. Child 2: min_width 120, max_height 25.
    assert_eq!(
        rects(&f.scene(sized, WINDOW)),
        vec![[0.0, 0.0, 200.0, 100.0], [200.0, 0.0, 120.0, 25.0]]
    );

    // Container honors align_self on its single child (Start keeps natural size; End aligns far corner).
    let aligned_container = Row::new()
        .align_items(AlignItems::Start)
        .child(
            Container::new(ColorRect::new(40.0, 20.0))
                .width(Length::Px(100.0))
                .height(Length::Px(60.0))
                .with_key(1),
        )
        .child(
            Container::new(ColorRect::new(40.0, 20.0).align_self(AlignItems::End))
                .width(Length::Px(100.0))
                .height(Length::Px(60.0))
                .with_key(2),
        );
    assert_eq!(
        rects(&f.scene(aligned_container, WINDOW)),
        vec![[0.0, 0.0, 40.0, 20.0], [160.0, 40.0, 40.0, 20.0]]
    );
}

#[test]
fn align_items_and_align_self_work_in_row_and_column() {
    let mut f = Fixture::default();
    let col = Column::new()
        .align_items(AlignItems::Start)
        .child(ColorRect::new(100.0, 20.0).with_key(1))
        .child(
            ColorRect::new(40.0, 20.0)
                .align_self(AlignItems::End)
                .with_key(2),
        )
        .child(
            ColorRect::new(40.0, 20.0)
                .align_self(AlignItems::Center)
                .with_key(3),
        );
    assert_eq!(
        rects(&f.scene(col, WINDOW)),
        vec![
            [0.0, 0.0, 100.0, 20.0],
            [60.0, 20.0, 40.0, 20.0],
            [30.0, 40.0, 40.0, 20.0],
        ]
    );
}

#[test]
fn grow_shrink_caps_and_wrappable_min_content_distribution() {
    let mut f = Fixture::default();

    // Proportional grow + max_width cap redistributes remainder to uncapped grower.
    let grow_capped = Row::new()
        .width(Length::Fill)
        .child(ColorRect::new(50.0, 20.0).with_key(1))
        .child(
            ColorRect::new(0.0, 20.0)
                .grow(1.0)
                .max_width(Length::Px(100.0))
                .with_key(2),
        )
        .child(ColorRect::new(0.0, 20.0).grow(2.0).with_key(3));
    // 800 - 50 = 750 leftover; 250 / 500 -> item 2 caps at 100, item 3 absorbs 650.
    assert_eq!(
        rects(&f.scene(grow_capped, WINDOW)),
        vec![
            [0.0, 0.0, 50.0, 20.0],
            [50.0, 0.0, 100.0, 20.0],
            [150.0, 0.0, 650.0, 20.0],
        ]
    );

    // Weighted shrink & shrink(0.0) & min_width bound via direct leaf Sizing and stretched Container.
    let shrink_row = Row::new()
        .width(Length::Px(400.0))
        .child(
            ColorRect::new(10.0, 20.0)
                .width(Length::Px(300.0))
                .min_width(Length::Px(250.0))
                .with_key(1),
        )
        .child(
            Container::new(ColorRect::new(10.0, 20.0).align_self(AlignItems::Stretch))
                .width(Length::Px(300.0))
                .with_key(2),
        );
    assert_eq!(
        rects(&f.scene(shrink_row, WINDOW)),
        vec![[0.0, 0.0, 250.0, 20.0], [250.0, 0.0, 150.0, 20.0]]
    );

    // Zero shrink refuses to shrink.
    let zero_shrink = Row::new()
        .width(Length::Px(400.0))
        .child(
            ColorRect::new(10.0, 20.0)
                .width(Length::Px(300.0))
                .shrink(0.0)
                .with_key(1),
        )
        .child(
            ColorRect::new(10.0, 20.0)
                .width(Length::Px(300.0))
                .with_key(2),
        );
    assert_eq!(
        rects(&f.scene(zero_shrink, WINDOW)),
        vec![[0.0, 0.0, 300.0, 20.0], [300.0, 0.0, 100.0, 20.0]]
    );

    // Two-pass shrink settles WrappableBox at its min-content floor (40) rather than crushing to leftover 20px.
    let text_log = Arc::new(ProbeLog::default());
    let text_row = Row::new()
        .width(Length::Px(120.0))
        .align_items(AlignItems::Start)
        .child(ColorRect::new(100.0, 20.0).shrink(0.0).with_key(1))
        .child(WrappableBox {
            key: 2,
            min_w: 40.0,
            pref_w: 120.0,
            line_height: 16.0,
            sizing: Sizing::default(),
            log: Arc::clone(&text_log),
        });
    let scene = f.scene(text_row, WINDOW);
    assert_eq!(rects(&scene), vec![[0.0, 0.0, 100.0, 20.0]]);
    let allocated = *text_log.allocated.lock().unwrap().last().unwrap();
    assert_eq!(allocated.x, 40.0);

    // When the row has cross-axis room, Pass 2 re-measurement reports the full wrapped height (120 -> 3 lines * 16 = 48).
    let tall_log = Arc::new(ProbeLog::default());
    let tall_row = Row::new()
        .width(Length::Px(120.0))
        .height(Length::Px(100.0))
        .align_items(AlignItems::Start)
        .with_key(10)
        .child(ColorRect::new(100.0, 20.0).shrink(0.0).with_key(1))
        .child(WrappableBox {
            key: 2,
            min_w: 40.0,
            pref_w: 120.0,
            line_height: 16.0,
            sizing: Sizing::default(),
            log: Arc::clone(&tall_log),
        });
    let _ = f.scene(tall_row, WINDOW);
    let allocated = *tall_log.allocated.lock().unwrap().last().unwrap();
    assert_eq!(allocated, Bounds::xy(40.0, 48.0));
}

#[test]
fn order_reverse_wrap_wrap_reverse_and_align_content() {
    let mut f = Fixture::default();

    // Order + reverse re-arrange layout positions even when Paint/declaration order stays intact.
    let ordered = Column::new()
        .align_items(AlignItems::Start)
        .child(ColorRect::new(50.0, 20.0).order(1).with_key(1))
        .child(ColorRect::new(50.0, 40.0).order(-1).with_key(2));
    // Declared index 0 has order 1 -> laid out below declared index 1 (height 40).
    assert_eq!(
        rects(&f.scene(ordered, WINDOW)),
        vec![[0.0, 40.0, 50.0, 20.0], [0.0, 0.0, 50.0, 40.0]]
    );

    let reversed = Row::new()
        .reverse(true)
        .child(ColorRect::new(50.0, 20.0).with_key(1))
        .child(ColorRect::new(30.0, 20.0).with_key(2));
    assert_eq!(
        rects(&f.scene(reversed, WINDOW)),
        vec![[30.0, 0.0, 50.0, 20.0], [0.0, 0.0, 30.0, 20.0]]
    );

    // Wrapping with gap within lines and between lines.
    let wrapped = Row::new()
        .width(Length::Px(250.0))
        .gap(10.0)
        .wrap(Wrap::Wrap)
        .align_items(AlignItems::Start)
        .child(ColorRect::new(100.0, 20.0).with_key(1))
        .child(ColorRect::new(100.0, 20.0).with_key(2))
        .child(ColorRect::new(100.0, 30.0).with_key(3));
    assert_eq!(
        rects(&f.scene(wrapped, WINDOW)),
        vec![
            [0.0, 0.0, 100.0, 20.0],
            [110.0, 0.0, 100.0, 20.0],
            [0.0, 30.0, 100.0, 30.0],
        ]
    );

    // WrapReverse stacks lines from far edge while preserving within-line left-to-right order.
    let wrap_rev = Row::new()
        .width(Length::Px(250.0))
        .wrap(Wrap::WrapReverse)
        .align_items(AlignItems::Start)
        .child(ColorRect::new(100.0, 20.0).with_key(1))
        .child(ColorRect::new(100.0, 20.0).with_key(2))
        .child(ColorRect::new(100.0, 30.0).with_key(3));
    assert_eq!(
        rects(&f.scene(wrap_rev, WINDOW)),
        vec![
            [0.0, 30.0, 100.0, 20.0],
            [100.0, 30.0, 100.0, 20.0],
            [0.0, 0.0, 100.0, 30.0],
        ]
    );

    // align_content: SpaceBetween distributes extra cross space across wrapped lines.
    let spaced_lines = Row::new()
        .width(Length::Px(250.0))
        .height(Length::Px(200.0))
        .wrap(Wrap::Wrap)
        .align_items(AlignItems::Start)
        .align_content(JustifyContent::SpaceBetween)
        .child(ColorRect::new(100.0, 20.0).with_key(1))
        .child(ColorRect::new(100.0, 20.0).with_key(2))
        .child(ColorRect::new(100.0, 30.0).with_key(3));
    assert_eq!(
        rects(&f.scene(spaced_lines, WINDOW)),
        vec![
            [0.0, 0.0, 100.0, 20.0],
            [100.0, 0.0, 100.0, 20.0],
            [0.0, 170.0, 100.0, 30.0],
        ]
    );
}

#[test]
fn leaf_widgets_and_dyn_children_update_sizing_and_preserve_identity() {
    let mut f = Fixture::default();
    let img = png(4, 2);

    // Padding and Image accept Sizing builders directly, and Row accepts heterogeneous AnyView items.
    let probe_log = Arc::new(ProbeLog::default());
    let make_row = |col_height: Length, pad_width: Length| {
        Row::new()
            .align_items(AlignItems::Start)
            .child(
                Padding::new(ColorRect::new(10.0, 10.0), Sides::all(5.0))
                    .width(pad_width)
                    .with_key(1),
            )
            .child(
                Image::from_bytes(Arc::clone(&img), 40.0, 20.0)
                    .fit(ObjectFit::Fill)
                    .aspect_ratio(2.0)
                    .with_key(2),
            )
            .child(WrappableBox {
                key: 3,
                min_w: 30.0,
                pref_w: 60.0,
                line_height: 15.0,
                sizing: Sizing::default().height(col_height),
                log: Arc::clone(&probe_log),
            })
    };

    let s1 = f.scene(make_row(Length::Auto, Length::Auto), WINDOW);
    // Child 1 (Padding) = 20x20 enclosing inner 10x10 at (5,5); Child 2 (Image) = 40x20 at x=20.
    assert_eq!(
        rects(&s1),
        vec![[5.0, 5.0, 10.0, 10.0], [20.0, 0.0, 40.0, 20.0]]
    );
    assert_eq!(probe_log.builds.load(Ordering::Relaxed), 1);

    // Re-declared Sizing change takes effect while preserving child identity (no rebuild).
    let s2 = f.scene(make_row(Length::Px(50.0), Length::Px(100.0)), WINDOW);
    assert_eq!(
        rects(&s2),
        vec![[5.0, 5.0, 10.0, 10.0], [100.0, 0.0, 40.0, 20.0]]
    );
    assert_eq!(probe_log.builds.load(Ordering::Relaxed), 1);
    assert_eq!(
        *probe_log.allocated.lock().unwrap().last().unwrap(),
        Bounds::xy(60.0, 50.0)
    );

    // Explicit AnyView reordering keeps existing child identity; default Stretch stretches ColorRect to row height 50.
    let children: [Box<dyn AnyView>; 2] = [
        Box::new(WrappableBox {
            key: 3,
            min_w: 30.0,
            pref_w: 60.0,
            line_height: 15.0,
            sizing: Sizing::default().height(Length::Px(50.0)),
            log: Arc::clone(&probe_log),
        }),
        Box::new(ColorRect::new(25.0, 25.0).with_key(4)),
    ];
    let reordered = Row::new().children(children);
    let s3 = f.scene(reordered, WINDOW);
    assert_eq!(rects(&s3), vec![[60.0, 0.0, 25.0, 50.0]]);
    assert_eq!(probe_log.builds.load(Ordering::Relaxed), 1);
}
