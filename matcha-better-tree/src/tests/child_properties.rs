use super::*;

/// Each declaration creates a fresh value. Equal settings should preserve warmed caches.
trait Allocation: PartialEq + utils::MaybeSendSync + 'static {
    fn from_label(label: &str) -> Self;
    fn width(&self, measured: f32) -> f32;
}

#[derive(PartialEq)]
struct ExtraWidth(String);

impl Allocation for ExtraWidth {
    fn from_label(label: &str) -> Self {
        Self(label.to_owned())
    }

    fn width(&self, measured: f32) -> f32 {
        measured + self.0.len() as f32
    }
}

#[derive(PartialEq)]
struct FixedWidth(u16);

impl Allocation for FixedWidth {
    fn from_label(label: &str) -> Self {
        Self(label.parse().unwrap())
    }

    fn width(&self, _: f32) -> f32 {
        f32::from(self.0)
    }
}

#[derive(Default)]
struct Measurements {
    builds: usize,
    measures: usize,
    layouts: Vec<f32>,
    renders: usize,
}

struct Leaf {
    key: u64,
    natural_width: f32,
    log: Arc<Mutex<Measurements>>,
}

struct LeafWidget {
    width: f32,
    log: Arc<Mutex<Measurements>>,
}

impl View for Leaf {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        None
    }
    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        self.log.lock().unwrap().builds += 1;
        LeafWidget {
            width: self.natural_width,
            log: self.log.clone(),
        }
    }
}

impl Widget for LeafWidget {
    type V = Leaf;

    fn update<'a>(&mut self, _: &'a Leaf, _: &mut DeclContext<'a, '_>) -> UpdateResult {
        UpdateResult::empty()
    }

    fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
        self.log.lock().unwrap().measures += 1;
        Measured::exact(Bounds {
            x: self.width,
            ..bounds()
        })
    }

    fn layout(&self, assigned: Bounds, _: Children<'_>, _: &mut Context) {
        self.log.lock().unwrap().layouts.push(assigned.x);
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.log.lock().unwrap().renders += 1;
        Draw::default()
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }
}

#[derive(Default)]
struct RowLog {
    measures: usize,
    renders: usize,
    // (natural width, allocated width) pairs as seen on each completed layout.
    layouts: Vec<Vec<(f32, f32)>>,
}

struct Row<V, P> {
    slots: Vec<(&'static str, V)>,
    log: Arc<Mutex<RowLog>>,
    allocation: PhantomData<P>,
}

impl<V, P> Row<V, P> {
    fn new(slots: Vec<(&'static str, V)>) -> Self {
        Self {
            slots,
            log: Arc::default(),
            allocation: PhantomData,
        }
    }
}

impl<V: View, P: Allocation> Row<V, P> {
    fn declare<'a>(&'a self, ctx: &mut DeclContext<'a, '_, P>) {
        for (label, child) in &self.slots {
            ctx.child_with(child, P::from_label(label));
        }
    }
}

struct RowWidget<V, P> {
    log: Arc<Mutex<RowLog>>,
    view_type: PhantomData<fn() -> Row<V, P>>,
}

impl<V: View, P: Allocation> View for Row<V, P> {
    type ChildData = P;

    fn label(&self) -> Option<&str> {
        None
    }

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_, P>) -> impl Widget<V = Self> {
        self.declare(ctx);
        RowWidget::<V, P> {
            log: self.log.clone(),
            view_type: PhantomData,
        }
    }
}

impl<V: View, P: Allocation> Widget for RowWidget<V, P> {
    type V = Row<V, P>;

    fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_, P>) -> UpdateResult {
        view.declare(ctx);
        UpdateResult::empty()
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: Children<'_, P>,
        ctx: &mut Context,
    ) -> Measured {
        self.log.lock().unwrap().measures += 1;
        let mut width = 0.0;
        children.for_each(|allocation, mut child| {
            width += allocation.width(child.measure_size(constraints, ctx).x);
        });
        Measured::exact(Bounds {
            x: width,
            ..bounds()
        })
    }

    fn layout(&self, _: Bounds, mut children: Children<'_, P>, ctx: &mut Context) {
        let mut widths = Vec::new();
        children.for_each(|_, mut child| widths.push(child.measure_size(Constraints::default(), ctx).x));
        let mut widths = widths.into_iter();
        let mut x = 0.0;
        let mut assigned = Vec::new();
        children.for_each(|allocation, mut child| {
            let measured = widths.next().unwrap();
            let width = allocation.width(measured);
            child.layout(
                Position {
                    bounds: Bounds {
                        x: width,
                        ..bounds()
                    },
                    affine: translation(x, 0.0, 0.0),
                },
                ctx,
            );
            x += width;
            assigned.push((measured, width));
        });
        assert!(widths.next().is_none());
        self.log.lock().unwrap().layouts.push(assigned);
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.log.lock().unwrap().renders += 1;
        Draw::default()
    }
    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }
}

#[test]
fn property_comparison_controls_parent_layout_and_keeps_keyed_settings_with_their_children() {
    let a = Arc::default();
    let b = Arc::default();
    let row = Row::<_, ExtraWidth>::new(vec![
        (
            "aa",
            Leaf {
                key: 1,
                natural_width: 10.0,
                log: Arc::clone(&a),
            },
        ),
        (
            "bbbbb",
            Leaf {
                key: 2,
                natural_width: 20.0,
                log: Arc::clone(&b),
            },
        ),
    ]);
    let row_log = row.log.clone();
    // Even when its measured size changes, the row still receives width 100.
    let mut root = Row::<_, FixedWidth>::new(vec![("100", row)]);
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();

    tree.update(&root, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    tree.update(&root, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(
        root.log.lock().unwrap().layouts.as_slice(),
        &[vec![(37.0, 100.0)]]
    );
    assert_eq!(row_log.lock().unwrap().measures, 1);
    assert_eq!(
        row_log.lock().unwrap().layouts.as_slice(),
        &[vec![(10.0, 12.0), (20.0, 25.0)]]
    );

    root.slots[0].1.slots[0].0 = "aaaa";
    tree.update(&root, env, &mut services);
    assert!(matches!(
        render::render(&mut tree, env, &mut services),
        Err(RenderError::LayoutRequired)
    ));
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(root.log.lock().unwrap().layouts[1], vec![(39.0, 100.0)]);
    assert_eq!(row_log.lock().unwrap().measures, 2);
    assert_eq!(row_log.lock().unwrap().renders, 1);
    assert_eq!(root.log.lock().unwrap().renders, 1);
    assert_eq!(
        row_log.lock().unwrap().layouts[1],
        vec![(10.0, 14.0), (20.0, 25.0)]
    );
    assert_eq!(a.lock().unwrap().measures, 1);
    assert_eq!(a.lock().unwrap().layouts, vec![12.0, 14.0]);
    assert_eq!(a.lock().unwrap().renders, 2);
    assert_eq!(b.lock().unwrap().measures, 1);
    assert_eq!(b.lock().unwrap().layouts, vec![25.0]);
    assert_eq!(b.lock().unwrap().renders, 1);

    root.slots[0].1.slots.swap(0, 1);
    tree.update(&root, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(
        row_log.lock().unwrap().layouts[2],
        vec![(20.0, 25.0), (10.0, 14.0)]
    );
    assert_eq!(a.lock().unwrap().builds, 1);
    assert_eq!(b.lock().unwrap().builds, 1);
    assert_eq!(a.lock().unwrap().layouts, vec![12.0, 14.0]);
    assert_eq!(b.lock().unwrap().layouts, vec![25.0]);
}

#[test]
fn replacing_parent_type_redeclares_the_properties_of_a_retained_child() {
    let log = Arc::default();
    let leaf = || Leaf {
        key: 1,
        natural_width: 10.0,
        log: Arc::clone(&log),
    };
    let old = Row::<_, ExtraWidth>::new(vec![("xx", leaf())]);
    let new = Row::<_, FixedWidth>::new(vec![("51", leaf())]);
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();

    tree.update(&old, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    tree.update(&new, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    let log = log.lock().unwrap();
    assert_eq!(log.builds, 1);
    assert_eq!(log.layouts, vec![12.0, 51.0]);
}

#[test]
fn child_sizing_reads_widget_hints_and_layout_update_invalidates_parent() {
    use crate::sizing::{Length, Sizing};

    struct HintedLeaf {
        key: u64,
        sizing: Sizing,
        log: Arc<Mutex<Measurements>>,
    }
    struct HintedWidget {
        sizing: Sizing,
        log: Arc<Mutex<Measurements>>,
    }

    impl View for HintedLeaf {
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            self.log.lock().unwrap().builds += 1;
            HintedWidget {
                sizing: self.sizing,
                log: Arc::clone(&self.log),
            }
        }
    }

    impl Widget for HintedWidget {
        type V = HintedLeaf;

        fn update<'a>(&mut self, view: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
            if self.sizing == view.sizing {
                return UpdateResult::empty();
            }
            self.sizing = view.sizing;
            UpdateResult::LAYOUT
        }

        fn sizing(&self) -> Sizing {
            self.sizing
        }

        fn measure(&self, c: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            self.log.lock().unwrap().measures += 1;
            self.sizing.measured(c, Measured::exact(Bounds::xy(10.0, 10.0)))
        }

        fn layout(&self, assigned: Bounds, _: Children<'_>, _: &mut Context) {
            self.log.lock().unwrap().layouts.push(assigned.x);
        }

        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }

        fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
            InputResult::default()
        }
    }

    struct SizingReaderParent {
        child: HintedLeaf,
        seen_grow: Arc<Mutex<Vec<f32>>>,
    }
    struct SizingReaderWidget {
        seen_grow: Arc<Mutex<Vec<f32>>>,
    }

    impl View for SizingReaderParent {
        type ChildData = ();

        fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            ctx.child(&self.child);
            SizingReaderWidget {
                seen_grow: Arc::clone(&self.seen_grow),
            }
        }
    }

    impl Widget for SizingReaderWidget {
        type V = SizingReaderParent;

        fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
            ctx.child(&view.child);
            UpdateResult::empty()
        }

        fn measure(
            &self,
            constraints: Constraints,
            mut children: Children<'_>,
            ctx: &mut Context,
        ) -> Measured {
            let mut size = Bounds::default();
            children.for_each(|_, mut child| size = child.measure_size(constraints, ctx));
            Measured::exact(size)
        }

        fn layout(&self, bounds: Bounds, mut children: Children<'_>, ctx: &mut Context) {
            children.for_each(|_, mut child| {
                let sizing = child.sizing();
                self.seen_grow.lock().unwrap().push(sizing.grow);
                let width = bounds.x + sizing.grow * 20.0;
                child.layout(
                    Position {
                        bounds: Bounds::xy(width, bounds.y),
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
        }

        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }

        fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
            InputResult::default()
        }
    }

    let log = Arc::default();
    let seen_grow = Arc::new(Mutex::new(Vec::new()));
    let view = |grow| SizingReaderParent {
        child: HintedLeaf {
            key: 1,
            sizing: Sizing::default().width(Length::Px(30.0)).grow(grow),
            log: Arc::clone(&log),
        },
        seen_grow: Arc::clone(&seen_grow),
    };

    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    tree.update(&view(1.0), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    // Unchanged declaration preserves parent layout cache.
    tree.update(&view(1.0), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    // Changed Sizing reports UpdateResult::LAYOUT and re-runs parent layout with updated grow.
    tree.update(&view(3.0), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);

    assert_eq!(*seen_grow.lock().unwrap(), vec![1.0, 3.0]);
    assert_eq!(log.lock().unwrap().builds, 1);
    assert_eq!(log.lock().unwrap().layouts, vec![30.0, 70.0]);
}
