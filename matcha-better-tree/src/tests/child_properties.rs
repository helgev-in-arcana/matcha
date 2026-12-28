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
    type W = LeafWidget;
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| {
            self.log.lock().unwrap().builds += 1;
            Box::new(LeafWidget {
                width: self.natural_width,
                log: self.log.clone(),
            })
        });
        (widget, Dirty::empty())
    }
}

impl Widget for LeafWidget {
    type V = Leaf;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        self.log.lock().unwrap().measures += 1;
        Measured::exact(Bounds {
            x: self.width,
            ..bounds()
        })
    }

    fn layout(&mut self, assigned: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        self.log.lock().unwrap().layouts.push(assigned.x);
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for LeafWidget {}

impl WidgetRender for LeafWidget {
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.log.lock().unwrap().renders += 1;
        Draw::default()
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

struct RowWidget<V, P> {
    log: Arc<Mutex<RowLog>>,
    view_type: PhantomData<fn() -> Row<V, P>>,
}

impl<V: View, P: Allocation> View for Row<V, P> {
    type W = RowWidget<V, P>;
    type ChildData = P;

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, P>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| {
            Box::new(RowWidget::<V, P> {
                log: self.log.clone(),
                view_type: PhantomData,
            })
        });
        ctx.children(|ctx| {
            for (label, child) in &self.slots {
                ctx.child_with(child, P::from_label(label));
            }
        });
        (widget, Dirty::empty())
    }
}

impl<V: View, P: Allocation> Widget for RowWidget<V, P> {
    type V = Row<V, P>;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, P>,
        ctx: &mut Context,
    ) -> Measured {
        self.log.lock().unwrap().measures += 1;
        let mut width = 0.0;
        children.for_each(|allocation, mut child| {
            width += allocation.width(child.measure(constraints, ctx).preferred.x);
        });
        Measured::exact(Bounds {
            x: width,
            ..bounds()
        })
    }

    fn layout(
        &mut self,
        _: Bounds,
        mut children: Children<'_, P>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        let mut widths = Vec::new();
        children.for_each(|_, mut child| {
            widths.push(child.measure(Constraints::default(), ctx).preferred.x)
        });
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
        LayoutEffect::Unchanged
    }
}

impl<V: View, P: Allocation> WidgetInput for RowWidget<V, P> {}

impl<V: View, P: Allocation> WidgetRender for RowWidget<V, P> {
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.log.lock().unwrap().renders += 1;
        Draw::default()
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
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();

    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    ui.update(&root, env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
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
    ui.update(&root, env);
    assert!(matches!(ui.render(env), Err(RenderError::LayoutRequired)));
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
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
    ui.update(&root, env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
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
fn owned_and_borrowed_children_share_identity_and_follow_retained_parent_state() {
    struct Pair(Leaf, Leaf);
    struct PairWidget(bool);

    impl View for Pair {
        type W = PairWidget;
        type ChildData = f32;

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_, f32>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = if let Some(mut widget) = widget {
                widget.0 = !widget.0;
                widget
            } else {
                Box::new(PairWidget(false))
            };
            let flipped = widget.0;
            ctx.children(|ctx| {
                let (first, second) = if flipped {
                    (&self.1, &self.0)
                } else {
                    (&self.0, &self.1)
                };
                ctx.child_owned_with_z_index(
                    Leaf {
                        key: first.key,
                        natural_width: first.natural_width,
                        log: Arc::clone(&first.log),
                    },
                    first.natural_width,
                    1,
                );
                ctx.child_with(second, second.natural_width);
            });
            (widget, Dirty::empty())
        }
    }

    impl Widget for PairWidget {
        type V = Pair;

        fn measure(
            &self,
            _: Constraints,
            _: MeasureChildren<'_, f32>,
            _: &mut Context,
        ) -> Measured {
            Measured::default()
        }

        fn layout(
            &mut self,
            _: Bounds,
            mut children: Children<'_, f32>,
            ctx: &mut Context,
        ) -> LayoutEffect {
            children.for_each(|width, mut child| {
                assert_eq!(child.measure(Constraints::default(), ctx).preferred.x, *width);
                child.layout(Position::default(), ctx);
            });
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for PairWidget {}

    impl WidgetRender for PairWidget {}

    let leaf = |key, natural_width| Leaf {
        key,
        natural_width,
        log: Arc::default(),
    };
    let pair = Pair(leaf(1, 10.0), leaf(2, 20.0));
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    ui.update(&pair, env);
    let _ = ui.poll(env);
    let root = ui.tree.root().expect("pair mounted");
    let first = ui
        .tree
        .node_ref(root)
        .expect("pair")
        .body()
        .branch()
        .child_id(0);
    ui.layout(bounds(), env);
    for expected_index in [1, 0] {
        ui.update(&pair, env);
        ui.layout(bounds(), env);
        let parent = ui
            .tree
            .node_ref(root)
            .expect("retained pair")
            .body()
            .branch();
        assert_eq!(parent.child_id(expected_index), first);
        assert_eq!(parent.child_id_at_z_order_index(1), parent.child_id(0));
        assert_eq!(Arc::strong_count(&pair.0.log), 2);
        assert_eq!(Arc::strong_count(&pair.1.log), 2);
    }
    assert_eq!(pair.0.log.lock().expect("first leaf").builds, 1);
    assert_eq!(pair.1.log.lock().expect("second leaf").builds, 1);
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
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();

    ui.update(&old, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    ui.update(&new, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let log = log.lock().unwrap();
    assert_eq!(log.builds, 1);
    assert_eq!(log.layouts, vec![12.0, 51.0]);
}
