use super::*;
use crate::cache::Cache;

struct ViewportWidthView(Arc<Mutex<Observations>>);
struct ViewportWidthWidget(Arc<Mutex<Observations>>);

impl View for ViewportWidthView {
    type ChildData = ();

    fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        ViewportWidthWidget(Arc::clone(&self.0))
    }
}

impl Widget for ViewportWidthWidget {
    type V = ViewportWidthView;

    fn update<'a>(&mut self, view: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
        self.0 = Arc::clone(&view.0);
        UpdateResult::empty()
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn measure(&self, _: Constraints, _: Children<'_>, ctx: &mut Context) -> Measured {
        record_scope(&self.0, "measure", ctx);
        self.0.lock().unwrap().measure_calls += 1;
        Measured::exact(Bounds {
            x: ctx.viewport_size()[0],
            ..bounds()
        })
    }

    fn layout(&self, bounds: Bounds, _: Children<'_>, ctx: &mut Context) {
        record_scope(&self.0, "layout", ctx);
        let mut observations = self.0.lock().unwrap();
        observations.layout_calls += 1;
        observations.layout_bounds.push(bounds);
    }

    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        record_scope(&self.0, "render", ctx);
        self.0.lock().unwrap().render_calls += 1;
        Draw::default()
    }
}

#[test]
fn layout_invalidation_recomputes_measurement_and_layout_but_keeps_drawing() {
    let observations = Arc::default();
    let (mut tree, _, child) = setup(ViewportWidthView(Arc::clone(&observations)));
    let mut services = Services::new();
    let env = FrameEnv::default().with_viewport_size([10.0, 20.0]);
    assert_eq!(
        measure_test(&mut tree, child, Constraints::default(), env, &mut services).x,
        10.0
    );
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();

    tree.clear_caches(UpdateResult::LAYOUT);
    let env = env.with_viewport_size([20.0, 20.0]);
    assert!(!tree.node_ref(child).unwrap().caches().has_measure());
    assert!(matches!(
        render::render(&mut tree, env, &mut services),
        Err(RenderError::LayoutRequired)
    ));
    // Recomputing measurement must not make layout valid again.
    assert_eq!(
        measure_test(&mut tree, child, Constraints::default(), env, &mut services).x,
        20.0
    );
    assert!(matches!(
        render::render(&mut tree, env, &mut services),
        Err(RenderError::LayoutRequired)
    ));
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(
        measure_test(&mut tree, child, Constraints::default(), env, &mut services).x,
        20.0
    );
    let observed = observations.lock().unwrap();
    assert_eq!(observed.measure_calls, 2);
    assert_eq!(observed.layout_calls, 2);
    assert_eq!(observed.render_calls, 1);
}

#[test]
fn clearing_selected_caches_preserves_other_results_and_placement() {
    let observations = Arc::default();
    let (mut tree, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let mut services = Services::new();
    let env = FrameEnv::default();
    measure_test(&mut tree, child, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    let placement = tree.node_ref(child).unwrap().placement().unwrap();

    tree.clear_caches(UpdateResult::RENDER);
    assert!(
        tree.nodes()
            .iter()
            .all(|(_, node)| !node.caches().has_render())
    );
    assert!(tree.node_ref(child).unwrap().caches().has_measure());
    assert_eq!(
        tree.node_ref(child).unwrap().placement().unwrap().affine(),
        placement.affine()
    );
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(observations.lock().unwrap().layout_calls, 1);
    assert_eq!(observations.lock().unwrap().render_calls, 2);

    tree.clear_caches(UpdateResult::LAYOUT);
    assert!(
        tree.nodes()
            .iter()
            .all(|(_, node)| !node.caches().has_measure() && !node.caches().has_layout())
    );
    assert!(tree.node_ref(child).unwrap().caches().has_render());
    tree.clear_caches(UpdateResult::RENDER);
    tree.clear_caches(UpdateResult::empty());
    assert!(matches!(
        render::render(&mut tree, env, &mut services),
        Err(RenderError::LayoutRequired)
    ));
}

#[test]
fn generic_cache_matches_keys_reuses_values_and_releases_replaced_entries() {
    use std::rc::Rc;

    #[derive(PartialEq)]
    struct Key(u8);
    struct Value;
    // Keys need neither Default nor Clone, and values need neither Default nor equality.
    let first = Rc::new(Value);
    let second = Rc::new(Value);
    let mut cache = Cache::<Key, Rc<Value>>::default();
    assert!(cache.get(&Key(1)).is_none());
    cache.store(Key(1), Rc::clone(&first));
    assert_eq!(Rc::strong_count(&first), 2);
    assert!(cache.get(&Key(2)).is_none());
    let reused = cache
        .get_or_try_insert_with(Key(1), false, || Err::<Rc<Value>, _>("must reuse"))
        .unwrap();
    assert!(Rc::ptr_eq(reused, &first));

    let replaced = cache
        .get_or_try_insert_with(Key(2), false, || Ok::<_, ()>(Rc::clone(&second)))
        .unwrap();
    assert!(Rc::ptr_eq(replaced, &second));
    assert!(cache.get(&Key(1)).is_none());
    assert_eq!(Rc::strong_count(&first), 1);
    assert_eq!(Rc::strong_count(&second), 2);
    let refreshed = cache
        .get_or_try_insert_with(Key(2), true, || Ok::<_, ()>(Rc::clone(&first)))
        .unwrap();
    assert!(Rc::ptr_eq(refreshed, &first));
    assert_eq!(Rc::strong_count(&second), 1);
    cache.invalidate();
    cache.invalidate();
    assert!(cache.get(&Key(2)).is_none());
    assert_eq!(Rc::strong_count(&first), 1);
}

#[test]
fn failed_generation_keeps_the_previous_key_and_value_and_can_be_retried() {
    let mut cache = Cache::<u32, String>::default();
    assert!(
        cache
            .get_or_try_insert_with(1, false, || Err::<String, _>("failed"))
            .is_err()
    );
    assert!(cache.value().is_none());
    cache.store(1, String::from("old"));

    // Both a changed key and a forced refresh must retain the original entry on failure.
    for (key, refresh) in [(2, false), (1, true), (2, false)] {
        assert!(
            cache
                .get_or_try_insert_with(key, refresh, || Err::<String, _>("failed"))
                .is_err()
        );
        assert_eq!(cache.get(&1).map(String::as_str), Some("old"));
        assert!(cache.get(&2).is_none());
    }
    assert_eq!(
        cache
            .get_or_try_insert_with(2, false, || Ok::<_, ()>(String::from("new")))
            .unwrap(),
        "new"
    );
    assert!(cache.get(&1).is_none());
    assert_eq!(cache.get(&2).map(String::as_str), Some("new"));
    cache.invalidate();
    assert!(
        cache
            .get_or_try_insert_with(2, true, || Err::<String, _>("failed"))
            .is_err()
    );
    assert!(cache.value().is_none());
}

#[test]
fn measured_range_round_trips_through_measure_cache() {
    struct RangeView(Arc<Mutex<usize>>);
    struct RangeWidget(Arc<Mutex<usize>>);

    impl View for RangeView {
        type ChildData = ();

        fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            RangeWidget(Arc::clone(&self.0))
        }
    }

    impl Widget for RangeWidget {
        type V = RangeView;

        fn update<'a>(&mut self, view: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
            self.0 = Arc::clone(&view.0);
            UpdateResult::empty()
        }

        fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
            InputResult::default()
        }

        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            *self.0.lock().unwrap() += 1;
            Measured::new(
                Bounds::new(12.0, 8.0, 1.0),
                Bounds::new(40.0, 20.0, 2.0),
                Bounds::new(90.0, 36.0, 4.0),
            )
        }

        fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {}

        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    let calls = Arc::default();
    let (mut tree, _, child) = setup(RangeView(Arc::clone(&calls)));
    let mut services = Services::new();
    let env = FrameEnv::default();
    let first = measure_full_test(&mut tree, child, Constraints::default(), env, &mut services);
    let second = measure_full_test(&mut tree, child, Constraints::default(), env, &mut services);
    assert_eq!(first, second);
    assert_eq!(first.min, Bounds::new(12.0, 8.0, 1.0));
    assert_eq!(first.preferred, Bounds::new(40.0, 20.0, 2.0));
    assert_eq!(first.max, Bounds::new(90.0, 36.0, 4.0));
    assert_eq!(*calls.lock().unwrap(), 1);
}
