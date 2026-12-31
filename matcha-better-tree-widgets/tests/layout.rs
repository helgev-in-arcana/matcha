//! Public integration tests for `matcha_better_tree_widgets::{layout, metrics}`.

use std::f32::consts::FRAC_PI_2;
use std::sync::{Arc, Mutex};

use matcha_better_tree::StandaloneUi;
use matcha_better_tree::context::Context;
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, LayoutEffect, MeasureChildren, Paint, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
};
use matcha_better_tree_widgets::layout::{
    Align, Empty, FlexItem, Padding, SizedBox, Stack, StackItem, Transform, column, row,
};
use matcha_better_tree_widgets::metrics::{
    Alignment, AxisAlign, CrossAlign, EdgeInsets, Length, MainAlign,
};
use nalgebra::{Matrix4, Point3};
use render_interface::{
    MeshDescriptor, MeshSource, Scene, TextureDescriptor, TextureExtent, TextureSource,
};

#[derive(Default)]
struct LeafRecord {
    id: u32,
    measured_constraints: Vec<Constraints>,
    layout_bounds: Vec<Bounds>,
}

#[derive(Clone)]
struct TaggedLeaf {
    id: u32,
    reported: Measured,
    records: Arc<Mutex<Vec<LeafRecord>>>,
}

impl TaggedLeaf {
    fn new(id: u32, reported: Measured, records: Arc<Mutex<Vec<LeafRecord>>>) -> Self {
        Self {
            id,
            reported,
            records,
        }
    }
}

impl View for TaggedLeaf {
    type W = Self;
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(u64::from(self.id))
    }

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        if let Some(mut widget) = widget {
            let dirty = if widget.reported != self.reported {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            widget.id = self.id;
            widget.reported = self.reported;
            widget.records = Arc::clone(&self.records);
            (widget, dirty)
        } else {
            (Box::new(self.clone()), Dirty::empty())
        }
    }
}

impl Widget for TaggedLeaf {
    type V = Self;

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        self.records.lock().expect("records lock").push(LeafRecord {
            id: self.id,
            measured_constraints: vec![constraints],
            layout_bounds: Vec::new(),
        });
        self.reported
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        self.records.lock().expect("records lock").push(LeafRecord {
            id: self.id,
            measured_constraints: Vec::new(),
            layout_bounds: vec![bounds],
        });
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for TaggedLeaf {}

impl WidgetRender for TaggedLeaf {
    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        // Encode leaf id in TextureExtent::Fixed([id, 1]) while keeping valid opacity == 1.0.
        draw.color.push(Paint {
            mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
            texture: TextureSource::new(
                TextureDescriptor::fixed([self.id.max(1), 1], wgpu::TextureFormat::Rgba8Unorm),
                |_| Ok(()),
            ),
            transform: Matrix4::identity(),
            opacity: 1.0,
            mask: None,
            render_mode: Default::default(),
            reads_backdrop: false,
        });
        draw
    }
}

struct MeasureProbe<V: View> {
    constraints: Constraints,
    measured_out: Arc<Mutex<Vec<Measured>>>,
    child: V,
}

impl<V: View> View for MeasureProbe<V> {
    type W = MeasureProbeWidget<V>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            widget.constraints = self.constraints;
            (widget, Dirty::LAYOUT)
        } else {
            (
                Box::new(MeasureProbeWidget::<V> {
                    constraints: self.constraints,
                    measured_out: Arc::clone(&self.measured_out),
                    _marker: std::marker::PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

struct MeasureProbeWidget<V: View> {
    constraints: Constraints,
    measured_out: Arc<Mutex<Vec<Measured>>>,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for MeasureProbeWidget<V> {
    type V = MeasureProbe<V>;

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
            self.measured_out.lock().expect("measured lock").push(m);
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
}

impl<V: View> WidgetInput for MeasureProbeWidget<V> {}

impl<V: View> WidgetRender for MeasureProbeWidget<V> {}

fn object_id(scene: &Scene, index: usize) -> u32 {
    let obj = &scene.phases[0].objects[index];
    assert!(
        (obj.opacity - 1.0).abs() < 1e-6,
        "unexpected opacity: {}",
        obj.opacity
    );
    match scene
        .resources
        .texture(obj.texture)
        .expect("texture registered in scene")
        .descriptor()
        .size
    {
        TextureExtent::Fixed([id, _]) => id,
        other => panic!("expected fixed texture extent carrying leaf id, got {other:?}"),
    }
}

fn object_ids(scene: &Scene) -> Vec<u32> {
    (0..scene.phases[0].objects.len())
        .map(|i| object_id(scene, i))
        .collect()
}

fn assert_point_close(actual: Point3<f32>, expected: Point3<f32>) {
    assert!(
        (actual.x - expected.x).abs() < 1e-4
            && (actual.y - expected.y).abs() < 1e-4
            && (actual.z - expected.z).abs() < 1e-4,
        "expected {expected:?}, got {actual:?}"
    );
}

#[test]
fn composed_depth_layout_updates_placement_and_removes_children() {
    use matcha_better_tree_widgets::layout::LayoutExt;

    let leaf = TaggedLeaf::new(1, Measured::exact(Bounds::xy(20., 10.)), Arc::default());
    let bounds = Bounds::new(100., 80., 60.);
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    for (front, expected_z) in [(4., 30.), (12., 34.)] {
        let panel = leaf
            .clone()
            .transform()
            .translate_z(2.)
            .depth(Length::px(8.))
            .padding(EdgeInsets::all(5.).with_depth(3., 1.))
            .center()
            .align_z(AxisAlign::CENTER);
        let view = Stack::new().child_with(
            panel,
            StackItem::positioned_xyz(None, None, None, None, Some(front), Some(2.)),
        );
        ui.update(&view, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let scene = ui.render(env).unwrap();
        // Center a padded 12-deep box between the pins, then add front
        // padding (3) and the layout-neutral translation (2).
        assert_point_close(
            scene.phases[0].objects[0]
                .transform
                .transform_point(&Point3::origin()),
            Point3::new(40., 35., expected_z),
        );
    }
    assert_eq!(
        leaf.records
            .lock()
            .unwrap()
            .iter()
            .flat_map(|r| &r.layout_bounds)
            .next_back(),
        Some(&Bounds::new(20., 10., 8.)),
    );
    ui.update(&Stack::new(), env);
    let _ = ui.poll(env);
    ui.layout(bounds, env);
    assert!(object_ids(&ui.render(env).unwrap()).is_empty());
}

#[test]
fn composed_dashboard_layout_world_transforms_and_z_ordering() {
    let records = Arc::new(Mutex::new(Vec::new()));

    // Root viewport: 400 x 200 x 10.
    // Stack:
    //  - z = -1: background Aligned(CENTER) -> SizedBox::fixed(360, 160, leaf #1)
    //  - z =  0: Padding(all 20) -> Column(gap 10):
    //      - Row(gap 10, CrossAlign::Center):
    //          - SizedBox::fixed(60, 40, leaf #2)
    //          - SizedBox::spacer(20, 10) (Empty)
    //          - expanded(1.0): Transform(rotate 90 deg around CENTER) -> leaf #3 (pref 40x20)
    //      - expanded(1.0): Align(BOTTOM_RIGHT) -> SizedBox::fixed(80, 30, leaf #4)
    //  - z =  5: Positioned(right: 10, top: 10) -> SizedBox::fixed(30, 20, leaf #5)
    let bg = TaggedLeaf::new(1, Measured::exact(Bounds::xy(10.0, 10.0)), Arc::clone(&records));
    let left_btn = TaggedLeaf::new(
        2,
        Measured::exact(Bounds::xy(10.0, 10.0)),
        Arc::clone(&records),
    );
    let badge = TaggedLeaf::new(
        3,
        Measured::exact(Bounds::new(40.0, 20.0, 4.0)),
        Arc::clone(&records),
    );
    let footer_cta = TaggedLeaf::new(
        4,
        Measured::exact(Bounds::xy(10.0, 10.0)),
        Arc::clone(&records),
    );
    let overlay = TaggedLeaf::new(
        5,
        Measured::exact(Bounds::new(10.0, 10.0, 6.0)),
        Arc::clone(&records),
    );

    let header_row = row()
        .gap(10.0)
        .cross_align(CrossAlign::Center)
        .child(SizedBox::fixed(60.0, 40.0, left_btn))
        .child(SizedBox::spacer(20.0, 10.0))
        .expand(Transform::new(badge).rotate(FRAC_PI_2), 1.0);

    let body = SizedBox::full(Padding::all(
        20.0,
        column()
            .gap(10.0)
            .cross_align(CrossAlign::Stretch)
            .child(header_row)
            .expand(Align::new(Alignment::BOTTOM_RIGHT, SizedBox::fixed(80.0, 30.0, footer_cta)), 1.0),
    ));

    let root = Stack::new()
        .key(100)
        .label("dashboard")
        .child_with_z(
            SizedBox::fixed(360.0, 160.0, bg),
            StackItem::aligned(Alignment::new(AxisAlign::CENTER, AxisAlign::CENTER)),
            -1,
        )
        .child(body)
        .child_with_z(
            SizedBox::fixed(30.0, 20.0, overlay),
            StackItem::positioned(None, Some(10.0), Some(10.0), None),
            5,
        );

    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::new(400.0, 200.0, 10.0), env);
    let scene = ui.render(env).expect("render succeeds");

    let objects = &scene.phases[0].objects;
    // Empty spacer emits no Paint, so 5 leaves render in ascending z-index: #1 (-1), #2, #3, #4 (0), #5 (5).
    assert_eq!(object_ids(&scene), vec![1, 2, 3, 4, 5]);

    // #1: centered 360x160 inside 400x200 -> origin (20, 20, 0).
    assert_point_close(
        objects[0].transform.transform_point(&Point3::origin()),
        Point3::new(20.0, 20.0, 0.0),
    );

    // #2: Padding(20) + Row start (0, cross center in 40h -> 0) -> (20, 20, 0).
    assert_point_close(
        objects[1].transform.transform_point(&Point3::origin()),
        Point3::new(20.0, 20.0, 0.0),
    );

    // #3: Inner width = 360. Row used = 60 + 10 + 20 + 10 = 100 -> Expand gets 260 x 20 (centered at y = 20 + (40 - 20)/2 = 30),
    // starting at x = 20 + 60 + 10 + 20 + 10 = 120.
    // Transform box is 260 x 20 -> center pivot in local coords = (130, 10) -> world (250, 40).
    // Local (0, 0) rotated +90deg around (130, 10) -> (130 + 10, 10 - 130) = (140, -120) -> world (260, -90).
    assert_point_close(
        objects[2].transform.transform_point(&Point3::new(130.0, 10.0, 0.0)),
        Point3::new(250.0, 40.0, 0.0),
    );
    assert_point_close(
        objects[2].transform.transform_point(&Point3::origin()),
        Point3::new(260.0, -90.0, 0.0),
    );

    // #4: Column inner = 360 x 160. Header height = 40, gap = 10 -> footer Align slot = 360 x 110 at world (20, 70).
    // BOTTOM_RIGHT of 80x30 inside 360x110 -> local (280, 80) -> world (300, 150).
    assert_point_close(
        objects[3].transform.transform_point(&Point3::origin()),
        Point3::new(300.0, 150.0, 0.0),
    );

    // #5: Positioned(right: 10, top: 10) in 400x200 with 30x20 -> world (360, 10, 0).
    assert_point_close(
        objects[4].transform.transform_point(&Point3::origin()),
        Point3::new(360.0, 10.0, 0.0),
    );

    // Verify recorded layout bounds for leaves #3 and #5 (preserving child Z).
    let guard = records.lock().expect("records lock");
    let leaf3_bounds = guard
        .iter()
        .filter(|r| r.id == 3 && !r.layout_bounds.is_empty())
        .map(|r| r.layout_bounds[0])
        .next_back()
        .expect("leaf 3 layout bounds");
    assert_eq!(leaf3_bounds, Bounds::new(260.0, 20.0, 4.0));

    let leaf5_bounds = guard
        .iter()
        .filter(|r| r.id == 5 && !r.layout_bounds.is_empty())
        .map(|r| r.layout_bounds[0])
        .next_back()
        .expect("leaf 5 layout bounds");
    assert_eq!(leaf5_bounds, Bounds::new(30.0, 20.0, 6.0));
}

#[test]
fn non_clamping_measured_and_z_bounds_propagate_across_wrappers() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let measured_out = Arc::new(Mutex::new(Vec::new()));

    let child_m = Measured::new(
        Bounds::new(15.0, 25.0, 3.0),
        Bounds::new(50.0, 60.0, 6.0),
        Bounds::new(90.0, 100.0, 12.0),
    );
    let leaf = TaggedLeaf::new(10, child_m, Arc::clone(&records));

    // Padding(10, 20) -> Transform -> Sized(width: 240, height: Fit, min_height: 150)
    // Incoming constraints are tighter: x=[0, 100], y=[0, 80], z=[2, 15].
    let view = MeasureProbe {
        constraints: Constraints::new([0.0, 100.0], [0.0, 80.0], [2.0, 15.0]),
        measured_out: Arc::clone(&measured_out),
        child: Padding::new(
            EdgeInsets::symmetric(10.0, 20.0),
            Transform::new(
                SizedBox::new(leaf)
                    .width(Length::px(240.0))
                    .min_height(150.0),
            )
            .translate(5.0, 5.0),
        ),
    };

    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    ui.update(&view, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::new(300.0, 200.0, 14.0), env);
    let _ = ui.render(env).expect("render succeeds");

    let m = *measured_out
        .lock()
        .expect("measured lock")
        .last()
        .expect("measured recorded");

    // Non-clamping: inner Sized reports X=(240,240,240), Y=(150,150,150), Z=(3,6,12).
    // Padding(h=20, v=40) inflates XY while preserving Z=(3,6,12).
    assert_eq!(m.min, Bounds::new(260.0, 190.0, 3.0));
    assert_eq!(m.preferred, Bounds::new(260.0, 190.0, 6.0));
    assert_eq!(m.max, Bounds::new(260.0, 190.0, 12.0));

    // Leaf received deflated Z-preserving constraints from Padding -> Sized.
    let guard = records.lock().expect("records lock");
    let leaf_c = guard
        .iter()
        .find_map(|r| r.measured_constraints.first().copied())
        .expect("leaf measured constraint");
    assert_eq!(
        leaf_c,
        Constraints::new([240.0, 240.0], [150.0, 150.0], [2.0, 15.0])
    );
}

#[test]
fn empty_and_flex_row_column_reconcile_cleanly_on_updates() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();

    let make_tree = |gap: f32| {
        row()
            .gap(gap)
            .main_align(MainAlign::SpaceBetween)
            .child_with(
                SizedBox::fixed(40.0, 20.0, TaggedLeaf::new(1, Measured::default(), Arc::clone(&records))),
                FlexItem::default(),
            )
            .child(Empty::new().key(2).label("divider"))
            .child_with(
                SizedBox::fixed(40.0, 20.0, TaggedLeaf::new(3, Measured::default(), Arc::clone(&records))),
                FlexItem::default(),
            )
    };

    ui.update(&make_tree(10.0), env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 40.0), env);
    let scene1 = ui.render(env).expect("render succeeds");
    // 3 children including Empty at index 1 (width 0):
    // total_children = 80, count = 3, gap = 10 -> used = 100 -> free = 100 -> dist.gap = 10 + 50 = 60.
    // Child 1 at x=0, Empty at x=40+60=100, Child 3 at x=100+0+60=160.
    assert_eq!(object_ids(&scene1), vec![1, 3]);
    assert_point_close(
        scene1.phases[0].objects[0].transform.transform_point(&Point3::origin()),
        Point3::new(0.0, 0.0, 0.0),
    );
    assert_point_close(
        scene1.phases[0].objects[1].transform.transform_point(&Point3::origin()),
        Point3::new(160.0, 0.0, 0.0),
    );

    // Update with identical gap reuses layout; changing to column flips axis.
    let col = column().child(Empty::new());
    ui.update(&col, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 40.0), env);
    let scene2 = ui.render(env).expect("render succeeds");
    assert!(scene2.phases[0].objects.is_empty());
}

#[derive(Clone)]
struct WrappingLeaf {
    id: u32,
    content_width: f32,
    line_height: f32,
    records: Arc<Mutex<Vec<LeafRecord>>>,
}

impl View for WrappingLeaf {
    type W = Self;
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(u64::from(self.id))
    }

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        if let Some(mut widget) = widget {
            widget.id = self.id;
            widget.content_width = self.content_width;
            widget.line_height = self.line_height;
            widget.records = Arc::clone(&self.records);
            (widget, Dirty::empty())
        } else {
            (Box::new(self.clone()), Dirty::empty())
        }
    }
}

impl Widget for WrappingLeaf {
    type V = Self;

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        self.records.lock().expect("records lock").push(LeafRecord {
            id: self.id,
            measured_constraints: vec![constraints],
            layout_bounds: Vec::new(),
        });
        let avail_w = constraints.max_x();
        let (pref_w, h) = if avail_w.is_finite() {
            let w = self.content_width.min(avail_w.max(1.0));
            let lines = (self.content_width / w).ceil().max(1.0);
            (w, lines * self.line_height)
        } else {
            (self.content_width, self.line_height)
        };
        Measured::new(
            Bounds::xy(0.0, h),
            Bounds::xy(pref_w, h),
            Bounds::xy(Constraints::UNBOUNDED, h),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        self.records.lock().expect("records lock").push(LeafRecord {
            id: self.id,
            measured_constraints: Vec::new(),
            layout_bounds: vec![bounds],
        });
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for WrappingLeaf {}

impl WidgetRender for WrappingLeaf {
    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        draw.color.push(Paint {
            mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
            texture: TextureSource::new(
                TextureDescriptor::fixed([self.id.max(1), 1], wgpu::TextureFormat::Rgba8Unorm),
                |_| Ok(()),
            ),
            transform: Matrix4::identity(),
            opacity: 1.0,
            mask: None,
            render_mode: Default::default(),
            reads_backdrop: false,
        });
        draw
    }
}

#[test]
fn column_with_wrapping_row_allocates_exact_wrapped_height_without_overflow() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let row_measured = Arc::new(Mutex::new(Vec::new()));
    let col_measured = Arc::new(Mutex::new(Vec::new()));

    // Inside width 100:
    // - Row has [SizedBox::fixed(20, 10, #1), Expand(1.0) WrappingLeaf(content_w=100, line_h=20, #2)].
    //   Pass 1 gives WrappingLeaf max_x=100 (1 line = 20h); allocate_main assigns 80px;
    //   Pass 2 re-measures WrappingLeaf at x=[80, 80] -> ceil(100/80) = 2 lines = 40h!
    // - Column(width 100) stacks that Row above a 100x15 footer (#3), so Column must allocate
    //   40px height to Row and place footer at y = 40 (zero vertical overflow or overlap).
    let make_row = || {
        row()
            .child(SizedBox::fixed(
                20.0,
                10.0,
                TaggedLeaf::new(1, Measured::default(), Arc::clone(&records)),
            ))
            .expand(
                WrappingLeaf {
                    id: 2,
                    content_width: 100.0,
                    line_height: 20.0,
                    records: Arc::clone(&records),
                },
                1.0,
            )
    };

    let env = FrameEnv::default();

    // Verify Row::measure directly under width 100 reports exact wrapped height 40.
    let row_probe = MeasureProbe {
        constraints: Constraints::new([0.0, 100.0], [0.0, 120.0], [0.0, 0.0]),
        measured_out: Arc::clone(&row_measured),
        child: make_row(),
    };
    let mut row_ui = StandaloneUi::new();
    row_ui.update(&row_probe, env);
    let _ = row_ui.poll(env);
    row_ui.layout(Bounds::xy(100.0, 120.0), env);
    let _ = row_ui.render(env).expect("render succeeds");
    let rm = *row_measured
        .lock()
        .expect("measured lock")
        .last()
        .expect("row measured");
    assert_eq!(rm.preferred, Bounds::xy(100.0, 40.0));

    // Verify Column(width 100) sees Row's wrapped height 40 and places footer below at y = 40.
    records.lock().expect("records lock").clear();
    let col_view = MeasureProbe {
        constraints: Constraints::new([0.0, 100.0], [0.0, 120.0], [0.0, 0.0]),
        measured_out: Arc::clone(&col_measured),
        child: column()
            .cross_align(CrossAlign::Stretch)
            .child(make_row())
            .child(SizedBox::fixed(
                100.0,
                15.0,
                TaggedLeaf::new(3, Measured::default(), Arc::clone(&records)),
            )),
    };
    let mut col_ui = StandaloneUi::new();
    col_ui.update(&col_view, env);
    let _ = col_ui.poll(env);
    col_ui.layout(Bounds::xy(100.0, 120.0), env);
    let scene = col_ui.render(env).expect("render succeeds");

    let cm = *col_measured
        .lock()
        .expect("measured lock")
        .last()
        .expect("column measured");
    assert_eq!(cm.preferred, Bounds::xy(100.0, 55.0));

    assert_eq!(object_ids(&scene), vec![1, 2, 3]);
    assert_point_close(
        scene.phases[0].objects[0].transform.transform_point(&Point3::origin()),
        Point3::new(0.0, 0.0, 0.0),
    );
    assert_point_close(
        scene.phases[0].objects[1].transform.transform_point(&Point3::origin()),
        Point3::new(20.0, 0.0, 0.0),
    );
    assert_point_close(
        scene.phases[0].objects[2].transform.transform_point(&Point3::origin()),
        Point3::new(0.0, 40.0, 0.0),
    );

    let guard = records.lock().expect("records lock");
    let wrap_bounds = guard
        .iter()
        .filter(|r| r.id == 2 && !r.layout_bounds.is_empty())
        .map(|r| r.layout_bounds[0])
        .next_back()
        .expect("wrapping leaf layout bounds");
    assert_eq!(wrap_bounds, Bounds::xy(80.0, 40.0));
}

#[test]
fn nested_flex_finite_max_and_non_growing_align_do_not_over_allocate() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let env = FrameEnv::default();

    // Part 1: Verify unbounded measurement of inner Flex containing:
    //  - Content { grow: 1.0 } with finite max (min=20, pref=30, max=50)
    //  - Content { grow: 0.0 } wrapping Align(CENTER, SizedBox::fixed(40, 20)) (whose max is UNBOUNDED)
    // Inner Flex must report exact finite main_max = 50 + 40 = 90 (NOT UNBOUNDED),
    // so outer Flex (inner with grow=1.0 + fixed 30) reports exact finite main_max = 120.
    let grow_leaf = TaggedLeaf::new(
        1,
        Measured::new(Bounds::xy(20.0, 20.0), Bounds::xy(30.0, 20.0), Bounds::xy(50.0, 20.0)),
        Arc::clone(&records),
    );
    let align_child = Align::new(
        Alignment::new(AxisAlign::CENTER, AxisAlign::CENTER),
        SizedBox::fixed(
            40.0,
            20.0,
            TaggedLeaf::new(2, Measured::default(), Arc::clone(&records)),
        ),
    );
    let inner_with_align = row()
        .child_with(grow_leaf.clone(), FlexItem::default().grow(1.0))
        .child_with(align_child, FlexItem::default());

    let outer_unbounded_measured = Arc::new(Mutex::new(Vec::new()));
    let outer_unbounded = MeasureProbe {
        constraints: Constraints::new([0.0, Constraints::UNBOUNDED], [0.0, 100.0], [0.0, 0.0]),
        measured_out: Arc::clone(&outer_unbounded_measured),
        child: row()
            .child_with(inner_with_align, FlexItem::default().grow(1.0))
            .child(SizedBox::fixed(
                30.0,
                20.0,
                TaggedLeaf::new(3, Measured::default(), Arc::clone(&records)),
            )),
    };

    let mut ui1 = StandaloneUi::new();
    ui1.update(&outer_unbounded, env);
    let _ = ui1.poll(env);
    ui1.layout(Bounds::xy(200.0, 40.0), env);
    let _ = ui1.render(env).expect("render succeeds");

    let m_outer = *outer_unbounded_measured
        .lock()
        .expect("measured lock")
        .last()
        .expect("outer measured");
    assert_eq!(m_outer.min.x, 100.0);
    assert_eq!(m_outer.preferred.x, 100.0);
    assert_eq!(m_outer.max.x, 120.0);

    // Part 2: Verify outer Flex layout (width 200) does NOT over-allocate inner Flex beyond its
    // finite main_max when inner Flex has:
    //  - Content { grow: 1.0 } finite-max (pref=30, max=50)
    //  - Content { grow: 0.0 } unbounded-max (min=40, pref=40, max=UNBOUNDED)
    // Inner Flex reports main_max = 50 + 40 = 90, so inside a 200px outer Row alongside Expand(1.0),
    // inner Flex receives exactly 90px (children 50 + 40) and Expand(1.0) receives the full 110px.
    records.lock().expect("records lock").clear();
    let inner_layout_row = row()
        .child_with(grow_leaf, FlexItem::default().grow(1.0))
        .child_with(
            TaggedLeaf::new(
                4,
                Measured::new(
                    Bounds::xy(40.0, 20.0),
                    Bounds::xy(40.0, 20.0),
                    Bounds::xy(Constraints::UNBOUNDED, 20.0),
                ),
                Arc::clone(&records),
            ),
            FlexItem::default(),
        );
    let outer_layout_row = row()
        .child_with(inner_layout_row, FlexItem::default().grow(1.0))
        .expand(
            TaggedLeaf::new(5, Measured::exact(Bounds::xy(10.0, 20.0)), Arc::clone(&records)),
            1.0,
        );

    let mut ui2 = StandaloneUi::new();
    ui2.update(&outer_layout_row, env);
    let _ = ui2.poll(env);
    ui2.layout(Bounds::xy(200.0, 40.0), env);
    let scene2 = ui2.render(env).expect("render succeeds");

    assert_eq!(object_ids(&scene2), vec![1, 4, 5]);
    assert_point_close(
        scene2.phases[0].objects[0].transform.transform_point(&Point3::origin()),
        Point3::new(0.0, 0.0, 0.0),
    );
    assert_point_close(
        scene2.phases[0].objects[1].transform.transform_point(&Point3::origin()),
        Point3::new(50.0, 0.0, 0.0),
    );
    assert_point_close(
        scene2.phases[0].objects[2].transform.transform_point(&Point3::origin()),
        Point3::new(90.0, 0.0, 0.0),
    );

    let guard = records.lock().expect("records lock");
    let bounds_for = |id: u32| {
        guard
            .iter()
            .filter(|r| r.id == id && !r.layout_bounds.is_empty())
            .map(|r| r.layout_bounds[0])
            .next_back()
            .expect("leaf layout bounds")
    };
    assert_eq!(bounds_for(1), Bounds::xy(50.0, 20.0));
    assert_eq!(bounds_for(4), Bounds::xy(40.0, 20.0));
    assert_eq!(bounds_for(5), Bounds::xy(110.0, 20.0));
}

#[test]
fn space_evenly_does_not_overflow_at_usize_max_and_exiting_child_does_not_override_active_measure()
{
    use matcha_better_tree::widget::{NextPoll, PollEffect, WidgetState};

    // L6: SpaceEvenly must not integer-overflow `count + 1` at `usize::MAX`.
    let dist = MainAlign::SpaceEvenly.distribute(100.0, 0.0, usize::MAX, 0.0);
    assert!(dist.start_offset.is_finite());
    assert!(dist.gap.is_finite());

    // M6: When a keyed child stays alive during exit, single-child
    // wrappers must report the replacement (active) child's Measured rather than the exiting one.
    #[derive(Clone)]
    struct KeepExitLeaf {
        key: u64,
        width: f32,
    }
    impl View for KeepExitLeaf {
        type W = Self;
        type ChildData = ();
        fn key(&self) -> Option<u64> {
            Some(self.key)
        }
        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                widget.width = self.width;
                (widget, Dirty::empty())
            } else {
                (Box::new(self.clone()), Dirty::empty())
            }
        }
    }
    impl Widget for KeepExitLeaf {
        type V = Self;

        fn poll(&mut self, state: WidgetState, _: TreeContext<'_>) -> PollEffect {
            if !state.declared {
                PollEffect {
                    active: true,
                    dirty: Dirty::empty(),
                    next_poll: NextPoll::Wait,
                }
            } else {
                state.default_effect()
            }
        }

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(Bounds::xy(self.width, 20.0))
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for KeepExitLeaf {}

    impl WidgetRender for KeepExitLeaf {}

    struct ProbeHost<V: View> {
        child: V,
        measured: Arc<Mutex<Vec<Measured>>>,
    }
    struct ProbeHostWidget<V: View> {
        measured: Arc<Mutex<Vec<Measured>>>,
        _marker: std::marker::PhantomData<fn() -> V>,
    }
    impl<V: View> View for ProbeHost<V> {
        type W = ProbeHostWidget<V>;
        type ChildData = ();
        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let (widget, dirty) = if let Some(mut widget) = widget {
                widget.measured = Arc::clone(&self.measured);
                (widget, Dirty::LAYOUT)
            } else {
                (
                    Box::new(ProbeHostWidget::<V> {
                        measured: Arc::clone(&self.measured),
                        _marker: std::marker::PhantomData,
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.child));
            (widget, dirty)
        }
    }
    impl<V: View> Widget for ProbeHostWidget<V> {
        type V = ProbeHost<V>;

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::default()
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(Constraints::unbounded(), ctx);
                self.measured.lock().expect("lock").push(m);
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
    }

    impl<V: View> WidgetInput for ProbeHostWidget<V> {}

    impl<V: View> WidgetRender for ProbeHostWidget<V> {}

    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    let measured = Arc::new(Mutex::new(Vec::new()));

    // Start with keyed child #1 (width 10) inside Padding::all(5).
    ui.update(
        &ProbeHost {
            child: Padding::all(5.0, KeepExitLeaf { key: 1, width: 10.0 }),
            measured: Arc::clone(&measured),
        },
        env,
    );
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 50.0), env);
    assert_eq!(
        measured.lock().expect("lock").last().copied(),
        Some(Measured::exact(Bounds::xy(20.0, 30.0)))
    );

    // Replace with keyed child #2 (width 100); #1 stays alive in Exiting phase.
    ui.update(
        &ProbeHost {
            child: Padding::all(5.0, KeepExitLeaf { key: 2, width: 100.0 }),
            measured: Arc::clone(&measured),
        },
        env,
    );
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 50.0), env);
    assert_eq!(
        measured.lock().expect("lock").last().copied(),
        Some(Measured::exact(Bounds::xy(110.0, 30.0)))
    );
}
