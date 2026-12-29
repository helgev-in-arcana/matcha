use super::*;

#[test]
fn lifecycle_dirty_invalidates_local_drawing_and_ancestor_layout_and_requests_redraw() {
    let (mut ui, root, child) = setup(ViewportWidthView(Arc::default()));
    let env = FrameEnv::default();
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    assert!(ui.tree.node_ref(root).unwrap().caches().has_layout());
    assert!(ui.tree.node_ref(child).unwrap().caches().has_render());
    ui.take_redraw_requested();

    ui.lifecycle(AppLifecycle::Suspended, env);
    assert!(!ui.take_redraw_requested());
    assert!(ui.tree.node_ref(root).unwrap().caches().has_layout());
    assert!(ui.tree.node_ref(child).unwrap().caches().has_render());

    ui.lifecycle(AppLifecycle::Resumed, env);
    assert!(ui.take_redraw_requested());
    assert!(!ui.tree.node_ref(root).unwrap().caches().has_layout());
    assert!(!ui.tree.node_ref(child).unwrap().caches().has_render());
}

#[test]
fn layout_invalidation_recomputes_measurement_and_layout_but_keeps_drawing() {
    let observations = Arc::default();
    let (mut ui, _, child) = setup(ViewportWidthView(Arc::clone(&observations)));
    let env = FrameEnv::default().with_viewport_size([10.0, 20.0]);
    assert_eq!(
        measure_test(&mut ui, child, Constraints::default(), env).x,
        10.0
    );
    ui.layout(bounds(), env);
    ui.render(env).unwrap();

    ui.clear_caches(Dirty::LAYOUT);
    let env = env.with_viewport_size([20.0, 20.0]);
    assert!(!ui.tree.node_ref(child).unwrap().caches().has_measure());
    assert!(matches!(ui.render(env), Err(RenderError::LayoutRequired)));
    // Recomputing measurement must not make layout valid again.
    assert_eq!(
        measure_test(&mut ui, child, Constraints::default(), env).x,
        20.0
    );
    assert!(matches!(ui.render(env), Err(RenderError::LayoutRequired)));
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    assert_eq!(
        measure_test(&mut ui, child, Constraints::default(), env).x,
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
    let (mut ui, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let env = FrameEnv::default();
    measure_test(&mut ui, child, Constraints::default(), env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    let placement = ui.tree.node_ref(child).unwrap().placement().unwrap();

    ui.clear_caches(Dirty::RENDER);
    assert!(
        ui.tree
            .nodes()
            .iter()
            .all(|(_, node)| !node.caches().has_render())
    );
    assert!(ui.tree.node_ref(child).unwrap().caches().has_measure());
    assert_eq!(
        ui.tree
            .node_ref(child)
            .unwrap()
            .placement()
            .unwrap()
            .affine(),
        placement.affine()
    );
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    assert_eq!(observations.lock().unwrap().layout_calls, 1);
    assert_eq!(observations.lock().unwrap().render_calls, 2);

    ui.clear_caches(Dirty::LAYOUT);
    assert!(
        ui.tree
            .nodes()
            .iter()
            .all(|(_, node)| !node.caches().has_measure() && !node.caches().has_layout())
    );
    assert!(ui.tree.node_ref(child).unwrap().caches().has_render());
    ui.clear_caches(Dirty::RENDER);
    ui.clear_caches(Dirty::empty());
    assert!(matches!(ui.render(env), Err(RenderError::LayoutRequired)));
}

#[test]
fn measured_range_round_trips_through_measure_cache() {
    struct RangeView(Arc<Mutex<usize>>);
    struct RangeWidget(Arc<Mutex<usize>>);

    impl View for RangeView {
        type W = RangeWidget;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            _: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = if let Some(mut widget) = widget {
                widget.0 = Arc::clone(&self.0);
                widget
            } else {
                Box::new(RangeWidget(Arc::clone(&self.0)))
            };
            (widget, Dirty::empty())
        }
    }

    impl Widget for RangeWidget {
        type V = RangeView;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            *self.0.lock().unwrap() += 1;
            Measured::new(
                Bounds::new(12.0, 8.0, 1.0),
                Bounds::new(40.0, 20.0, 2.0),
                Bounds::new(90.0, 36.0, 4.0),
            )
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for RangeWidget {}

    impl WidgetRender for RangeWidget {}

    let calls = Arc::default();
    let (mut ui, _, child) = setup(RangeView(Arc::clone(&calls)));
    let env = FrameEnv::default();
    let first = measure_full_test(&mut ui, child, Constraints::default(), env);
    let second = measure_full_test(&mut ui, child, Constraints::default(), env);
    assert_eq!(first, second);
    assert_eq!(first.min, Bounds::new(12.0, 8.0, 1.0));
    assert_eq!(first.preferred, Bounds::new(40.0, 20.0, 2.0));
    assert_eq!(first.max, Bounds::new(90.0, 36.0, 4.0));
    assert_eq!(*calls.lock().unwrap(), 1);
}
