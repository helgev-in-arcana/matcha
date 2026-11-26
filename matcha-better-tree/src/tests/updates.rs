use super::*;

#[derive(Default)]
struct Calls {
    builds: usize,
    updates: usize,
    measures: usize,
    layouts: usize,
}

#[derive(Clone)]
struct NodeView {
    key: u64,
    width: f32,
    children: Vec<NodeView>,
    alternate_child: Option<AlternateView>,
    calls: Arc<Mutex<Calls>>,
}

impl NodeView {
    fn new(key: u64, width: f32, children: Vec<NodeView>) -> Self {
        Self {
            key,
            width,
            children,
            alternate_child: None,
            calls: Arc::default(),
        }
    }

    fn declare_children<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) {
        for child in &self.children {
            ctx.child(child);
        }
        if let Some(child) = &self.alternate_child {
            ctx.child(child);
        }
    }
}

struct NodeWidget {
    width: f32,
    calls: Arc<Mutex<Calls>>,
}

impl View for NodeView {
    type ChildData = ();
    fn label(&self) -> Option<&str> {
        None
    }
    fn key(&self) -> Option<u64> {
        Some(self.key)
    }
    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        self.calls.lock().unwrap().builds += 1;
        self.declare_children(ctx);
        NodeWidget {
            width: self.width,
            calls: Arc::clone(&self.calls),
        }
    }
}

impl Widget for NodeWidget {
    type V = NodeView;
    fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
        self.calls.lock().unwrap().updates += 1;
        let changed = self.width != view.width;
        self.width = view.width;
        // Deliberately report only local changes: the framework must detect child changes.
        view.declare_children(ctx);
        if changed {
            UpdateResult::LAYOUT
        } else {
            UpdateResult::empty()
        }
    }
    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }
    fn measure(
        &self,
        constraints: Constraints,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> Measured {
        self.calls.lock().unwrap().measures += 1;
        let mut x = self.width;
        children.for_each(|_, mut child| x += child.measure_size(constraints, ctx).x);
        Measured::exact(Bounds { x, ..bounds() })
    }
    fn layout(&self, assigned: Bounds, mut children: Children<'_>, ctx: &mut Context) {
        self.calls.lock().unwrap().layouts += 1;
        let width = assigned.x / children.len().max(1) as f32;
        let mut index = 0;
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: Bounds {
                        x: width,
                        ..assigned
                    },
                    affine: translation(index as f32 * width, 0.0, 0.0),
                },
                ctx,
            );
            index += 1;
        });
    }
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw {
            color: SmallVec::new(),
            mask: None,
        }
    }
}

fn refresh(tree: &mut Tree, view: &NodeView) {
    tree.update(
        &ContainerView {
            child: view.clone(),
            child_position: position(Matrix4::identity()),
        },
        FrameEnv::default(),
        &mut Services::new(),
    );
}

fn warm(tree: &mut Tree, child: NodeId) -> Bounds {
    let mut services = Services::new();
    let env = FrameEnv::default();
    let measured = measure_test(tree, child, Constraints::default(), env, &mut services);
    layout_node_test(
        tree,
        child,
        position(Matrix4::identity()),
        env,
        &mut services,
    );
    measured
}

fn assert_cached(tree: &Tree, id: NodeId, expected: bool) {
    let node = tree.node_ref(id).unwrap();
    assert_eq!(node.caches().has_measure(), expected);
    assert_eq!(node.caches().has_layout(), expected);
}

#[test]
fn unchanged_update_reuses_caches_but_still_updates_descendants() {
    let view = NodeView::new(0, 0.0, vec![NodeView::new(1, 10.0, vec![])]);
    let (mut tree, _, child) = setup(view.clone());
    warm(&mut tree, child);
    refresh(&mut tree, &view);
    assert_eq!(warm(&mut tree, child).x, 10.0);
    for view in [&view, &view.children[0]] {
        let calls = view.calls.lock().unwrap();
        assert_eq!(calls.updates, 1);
        assert_eq!(calls.measures, 1);
        assert_eq!(calls.layouts, 1);
    }
}

#[test]
fn leaf_change_invalidates_all_ancestors_but_preserves_sibling_and_placement() {
    let mut view = NodeView::new(
        0,
        0.0,
        vec![
            NodeView::new(1, 0.0, vec![NodeView::new(2, 10.0, vec![])]),
            NodeView::new(3, 5.0, vec![]),
        ],
    );
    let (mut tree, root, top) = setup(view.clone());
    assert_eq!(warm(&mut tree, top).x, 15.0);
    let branch = child_at(&tree, top, 0);
    let leaf = child_at(&tree, branch, 0);
    let sibling = child_at(&tree, top, 1);
    let placement = tree.node_ref(leaf).unwrap().placement().unwrap();
    warm(&mut tree, root);
    view.children[0].children[0].width = 20.0;
    refresh(&mut tree, &view);
    for id in [root, top, branch, leaf] {
        assert_cached(&tree, id, false);
    }
    assert_cached(&tree, sibling, true);
    let retained = tree.node_ref(leaf).unwrap().placement().unwrap();
    assert_eq!(retained.bounds(), placement.bounds());
    assert_eq!(retained.affine(), placement.affine());
    assert_eq!(retained.affine_inverse(), placement.affine_inverse());
    assert_eq!(warm(&mut tree, top).x, 25.0);
    let sibling_calls = view.children[1].calls.lock().unwrap();
    assert_eq!(sibling_calls.updates, 1); // A changed first child must not skip later children.
    assert_eq!(sibling_calls.measures, 1);
    assert_eq!(sibling_calls.layouts, 1);
}

#[test]
fn node_invalidation_keeps_drawing_local_and_stops_layout_at_the_window() {
    use crate::app::window_ui::WindowedUi;
    use crate::window::Window;
    use matcha_window::headless_interface::HeadlessEventLoop;
    use web_time::Instant;

    let view = ContainerView {
        child: Window::new(NodeView::new(
            0,
            0.0,
            vec![
                NodeView::new(1, 10.0, vec![]),
                NodeView::new(2, 5.0, vec![]),
            ],
        )),
        child_position: position(Matrix4::identity()),
    };
    let mut ui = WindowedUi::new();
    let event_loop = HeadlessEventLoop::new();
    let mut open = windows::headless_factory(&event_loop);
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    ui.try_update(&view, now, &mut open).unwrap();
    let outside = ui.tree().root().unwrap();
    let window = child_at(ui.tree(), outside, 0);
    let parent = child_at(ui.tree(), window, 0);
    let leaf = child_at(ui.tree(), parent, 0);
    let sibling = child_at(ui.tree(), parent, 1);
    let native = windows::native_id(&ui, window);

    // The outer pass measures and places the Window. The native pass visits its content.
    {
        let mut services = Services::new();
        let tree = ui.tree_mut();
        measure_test(tree, outside, Constraints::default(), env, &mut services);
        layout::layout(tree, bounds(), env, &mut services);
        render::render(tree, env, &mut services).unwrap();
    }
    ui.measure_window_node(native, parent, Constraints::default(), now);
    ui.layout_window(native, now);
    ui.render_window(native, now).unwrap().unwrap();

    ui.tree_mut().invalidate_node(leaf, UpdateResult::RENDER);
    for id in [outside, window, parent, leaf, sibling] {
        assert_cached(ui.tree(), id, true);
    }
    let has_draw = |ui: &WindowedUi, id| ui.tree().node_ref(id).unwrap().caches().has_render();
    assert!(!has_draw(&ui, leaf));
    for id in [outside, parent, sibling] {
        assert!(has_draw(&ui, id));
    }

    ui.render_window(native, now).unwrap().unwrap();
    ui.tree_mut().invalidate_node(leaf, UpdateResult::LAYOUT);
    for id in [leaf, parent, window] {
        assert_cached(ui.tree(), id, false);
    }
    for id in [outside, sibling] {
        assert_cached(ui.tree(), id, true);
    }
    assert!(has_draw(&ui, leaf));
}

#[test]
fn parent_change_retains_descendant_caches_until_bounds_change() {
    let mut view = NodeView::new(0, 0.0, vec![NodeView::new(1, 10.0, vec![])]);
    let (mut tree, _, parent) = setup(view.clone());
    warm(&mut tree, parent);
    let leaf = child_at(&tree, parent, 0);
    view.width = 2.0;
    refresh(&mut tree, &view);
    assert_cached(&tree, parent, false);
    assert_cached(&tree, leaf, true);
    assert_eq!(warm(&mut tree, parent).x, 12.0);
    assert_eq!(view.calls.lock().unwrap().layouts, 2);
    assert_eq!(view.children[0].calls.lock().unwrap().layouts, 1);
    let mut larger = position(Matrix4::identity());
    larger.bounds.x = 20.0;
    layout_node_test(
        &mut tree,
        parent,
        larger,
        FrameEnv::default(),
        &mut Services::new(),
    );
    assert_eq!(view.children[0].calls.lock().unwrap().layouts, 2);
    assert_eq!(view.children[0].calls.lock().unwrap().measures, 1);
}

#[test]
fn adding_and_removing_children_invalidates_unchanged_parent() {
    let mut view = NodeView::new(0, 0.0, vec![NodeView::new(1, 10.0, vec![])]);
    let (mut tree, _, parent) = setup(view.clone());
    warm(&mut tree, parent);
    view.children.push(NodeView::new(2, 5.0, vec![]));
    refresh(&mut tree, &view);
    assert_cached(&tree, parent, false);
    assert_eq!(warm(&mut tree, parent).x, 15.0);
    let removed = child_at(&tree, parent, 1);
    assert!(tree.node_ref(removed).unwrap().placement().is_some());
    // Reconciliation keeps the omitted child until its default poll completes the exit.
    let mut services = Services::new();
    let env = FrameEnv::default();
    view.children.pop();
    refresh(&mut tree, &view);
    assert_eq!(
        tree.node_ref(removed).unwrap().phase(),
        WidgetPhase::Exiting
    );
    assert_cached(&tree, parent, true);
    assert!(
        poll::poll(&mut tree, env, &mut services)
            .update
            .contains(UpdateResult::LAYOUT)
    );
    assert_cached(&tree, parent, false);
    assert!(tree.node_ref(removed).is_none());
    assert_eq!(warm(&mut tree, parent).x, 10.0);
    view.children.clear();
    refresh(&mut tree, &view);
    assert!(
        poll::poll(&mut tree, env, &mut services)
            .update
            .contains(UpdateResult::LAYOUT)
    );
    assert_cached(&tree, parent, false);
    assert_eq!(warm(&mut tree, parent).x, 0.0);
}

#[test]
fn reordering_keyed_children_repositions_them_without_relaying_out_children() {
    let mut view = NodeView::new(
        0,
        0.0,
        vec![
            NodeView::new(1, 10.0, vec![]),
            NodeView::new(2, 5.0, vec![]),
        ],
    );
    let (mut tree, _, parent) = setup(view.clone());
    warm(&mut tree, parent);
    let previous = tree
        .node_ref(parent)
        .unwrap()
        .child_ids()
        .collect::<Vec<_>>();
    view.children.swap(0, 1);
    refresh(&mut tree, &view);
    assert_cached(&tree, parent, false);
    assert_eq!(
        tree.node_ref(parent)
            .unwrap()
            .child_ids()
            .collect::<Vec<_>>(),
        [previous[1], previous[0]]
    );
    for id in &previous {
        assert_cached(&tree, *id, true);
    }
    warm(&mut tree, parent);
    assert_eq!(
        tree.node_ref(previous[0])
            .unwrap()
            .placement()
            .unwrap()
            .affine(),
        translation(5.0, 0.0, 0.0)
    );
    for child in &view.children {
        assert_eq!(child.calls.lock().unwrap().layouts, 1);
    }
}

#[derive(Clone)]
struct AlternateView {
    key: u64,
    width: f32,
}

struct AlternateWidget(f32);

impl View for AlternateView {
    type ChildData = ();
    fn label(&self) -> Option<&str> {
        None
    }
    fn key(&self) -> Option<u64> {
        Some(self.key)
    }
    fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        AlternateWidget(self.width)
    }
}

impl Widget for AlternateWidget {
    type V = AlternateView;
    fn update<'a>(&mut self, view: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
        let changed = self.0 != view.width;
        self.0 = view.width;
        if changed {
            UpdateResult::LAYOUT
        } else {
            UpdateResult::empty()
        }
    }
    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }
    fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
        Measured::exact(Bounds {
            x: self.0,
            ..bounds()
        })
    }
    fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {}
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw {
            color: SmallVec::new(),
            mask: None,
        }
    }
}

#[test]
fn same_key_type_rebuild_reports_layout_change_and_bumps_generation_at_reused_slot() {
    let mut view = NodeView::new(0, 0.0, vec![NodeView::new(1, 10.0, vec![])]);
    let (mut tree, root, parent) = setup(view.clone());
    let child = child_at(&tree, parent, 0);
    assert_eq!(warm(&mut tree, root).x, 10.0);
    view.children.clear();
    view.alternate_child = Some(AlternateView {
        key: 1,
        width: 20.0,
    });
    refresh(&mut tree, &view);
    let rebuilt = child_at(&tree, parent, 0);
    assert_ne!(rebuilt, child);
    assert!(tree.node_ref(child).is_none());
    assert_eq!(rebuilt.index(), child.index());
    assert_eq!(rebuilt.generation(), child.generation() + 1);
    assert_eq!(tree.node_ref(rebuilt).unwrap().parent(), Some(parent));
    for id in [root, parent, rebuilt] {
        assert_cached(&tree, id, false);
    }
    assert_eq!(warm(&mut tree, root).x, 20.0);
}

#[test]
fn dyn_view_preserves_identity_and_replaces_on_type_change_at_same_key() {
    struct DynHost(Vec<DynView>);
    struct DynHostWidget;

    impl View for DynHost {
        type ChildData = ();

        fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            for child in &self.0 {
                ctx.child_dyn(child);
            }
            DynHostWidget
        }
    }

    impl Widget for DynHostWidget {
        type V = DynHost;

        fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
            for child in &view.0 {
                ctx.child_dyn(child);
            }
            UpdateResult::empty()
        }

        fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
            InputResult::default()
        }

        fn measure(
            &self,
            constraints: Constraints,
            mut children: Children<'_>,
            ctx: &mut Context,
        ) -> Measured {
            let mut total = 0.0;
            children.for_each(|_, mut child| total += child.measure_size(constraints, ctx).x);
            Measured::exact(Bounds::xy(total, 10.0))
        }

        fn layout(&self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) {
            children.for_each(|_, mut child| {
                let bounds = child.measure_size(Constraints::default(), ctx);
                child.layout(
                    Position {
                        bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
        }

        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    let calls_a = Arc::new(Mutex::new(Calls::default()));
    let calls_b = Arc::new(Mutex::new(Calls::default()));
    let node = |key, width, calls: &Arc<Mutex<Calls>>| NodeView {
        key,
        width,
        children: vec![],
        alternate_child: None,
        calls: Arc::clone(calls),
    };

    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    tree.update(
        &DynHost(vec![
            DynView::new(node(1, 10.0, &calls_a)),
            DynView::new(AlternateView { key: 2, width: 25.0 }),
            DynView::new(node(3, 15.0, &calls_b)),
        ]),
        env,
        &mut services,
    );
    let root = tree.root().unwrap();
    let id_1 = child_at(&tree, root, 0);
    let id_2 = child_at(&tree, root, 1);
    let id_3 = child_at(&tree, root, 2);
    assert_eq!(measure_test(&mut tree, root, Constraints::default(), env, &mut services).x, 50.0);

    // Reorder heterogeneous keyed DynView children without rebuilding nodes.
    tree.update(
        &DynHost(vec![
            DynView::new(node(3, 15.0, &calls_b)),
            DynView::new(AlternateView { key: 2, width: 30.0 }),
            DynView::new(node(1, 10.0, &calls_a)),
        ]),
        env,
        &mut services,
    );
    assert_eq!(child_at(&tree, root, 0), id_3);
    assert_eq!(child_at(&tree, root, 1), id_2);
    assert_eq!(child_at(&tree, root, 2), id_1);
    assert_eq!(calls_a.lock().unwrap().builds, 1);
    assert_eq!(calls_b.lock().unwrap().builds, 1);
    assert_eq!(measure_test(&mut tree, root, Constraints::default(), env, &mut services).x, 55.0);

    // Replacing key 2 with a different concrete View type rebuilds in the same arena slot
    // with an incremented generation so stale NodeIds become invalid.
    let calls_replaced = Arc::new(Mutex::new(Calls::default()));
    tree.update(
        &DynHost(vec![
            DynView::new(node(3, 15.0, &calls_b)),
            DynView::new(node(2, 40.0, &calls_replaced)),
            DynView::new(node(1, 10.0, &calls_a)),
        ]),
        env,
        &mut services,
    );
    let new_id_2 = child_at(&tree, root, 1);
    assert_ne!(new_id_2, id_2);
    assert!(tree.node_ref(id_2).is_none());
    assert_eq!(new_id_2.index(), id_2.index());
    assert_eq!(new_id_2.generation(), id_2.generation() + 1);
    assert_eq!(calls_replaced.lock().unwrap().builds, 1);
    assert_eq!(measure_test(&mut tree, root, Constraints::default(), env, &mut services).x, 65.0);
}

#[test]
fn root_type_replacement_bumps_generation_and_reparents_surviving_children() {
    let child_view = NodeView::new(10, 15.0, vec![]);
    let child_calls = Arc::clone(&child_view.calls);
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();

    tree.update(
        &NodeView::new(1, 5.0, vec![child_view.clone()]),
        env,
        &mut services,
    );
    let old_root = tree.root().unwrap();
    let surviving_child = child_at(&tree, old_root, 0);
    assert_eq!(tree.node_ref(surviving_child).unwrap().parent(), Some(old_root));

    tree.update(
        &ContainerView {
            child: child_view,
            child_position: position(Matrix4::identity()),
        },
        env,
        &mut services,
    );
    let new_root = tree.root().unwrap();
    assert_ne!(new_root, old_root);
    assert!(tree.node_ref(old_root).is_none());
    assert_eq!(new_root.index(), old_root.index());
    assert_eq!(new_root.generation(), old_root.generation() + 1);
    assert_eq!(child_at(&tree, new_root, 0), surviving_child);
    assert_eq!(
        tree.node_ref(surviving_child).unwrap().parent(),
        Some(new_root)
    );
    assert_eq!(child_calls.lock().unwrap().builds, 1);
    assert_eq!(child_calls.lock().unwrap().updates, 1);
}

#[test]
fn retiring_sibling_stays_anchored_before_type_replaced_successor() {
    struct Host(Vec<DynView>);
    struct HostWidget;
    impl View for Host {
        type ChildData = ();
        fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            for child in &self.0 {
                ctx.child_dyn(child);
            }
            HostWidget
        }
    }
    impl Widget for HostWidget {
        type V = Host;
        fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
            for child in &view.0 {
                ctx.child_dyn(child);
            }
            UpdateResult::empty()
        }
        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            Measured::default()
        }
        fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {}
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    struct StickyView(u64);
    struct StickyWidget;
    impl View for StickyView {
        type ChildData = ();
        fn key(&self) -> Option<u64> {
            Some(self.0)
        }
        fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            StickyWidget
        }
    }
    impl Widget for StickyWidget {
        type V = StickyView;
        fn update<'a>(&mut self, _: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
            UpdateResult::empty()
        }
        fn poll(&mut self, _: PollInfo, _: &mut Context) -> Lifecycle {
            Lifecycle::default()
        }
        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            Measured::default()
        }
        fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {}
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    tree.update(
        &Host(vec![
            DynView::new(StickyView(1)),
            DynView::new(NodeView::new(2, 10.0, vec![])),
            DynView::new(NodeView::new(3, 10.0, vec![])),
        ]),
        env,
        &mut services,
    );
    let root = tree.root().unwrap();
    let retiring_id = child_at(&tree, root, 0);
    let old_anchor = child_at(&tree, root, 1);
    let tail_id = child_at(&tree, root, 2);

    // Omit key 1 (starts retiring) while simultaneously type-replacing key 2.
    tree.update(
        &Host(vec![
            DynView::new(AlternateView { key: 2, width: 20.0 }),
            DynView::new(NodeView::new(3, 10.0, vec![])),
        ]),
        env,
        &mut services,
    );
    let children: Vec<_> = tree.node_ref(root).unwrap().child_ids().collect();
    assert_eq!(children.len(), 3);
    assert_eq!(children[0], retiring_id);
    assert!(tree.node_ref(retiring_id).unwrap().is_exiting());
    assert_ne!(children[1], old_anchor);
    assert!(tree.node_ref(old_anchor).is_none());
    assert_eq!(children[1].index(), old_anchor.index());
    assert_eq!(children[1].generation(), old_anchor.generation() + 1);
    assert_eq!(children[2], tail_id);
}
