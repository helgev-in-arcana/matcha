use super::*;

#[test]
fn apply_widget_creates_once_and_updates_the_same_box() {
    let (widget, dirty) = apply_widget(None, || 1, |_| panic!("unexpected update"));
    assert_eq!(dirty, Dirty::empty());
    let original = std::ptr::from_ref(&*widget);
    let (widget, dirty) = apply_widget(
        Some(widget),
        || panic!("unexpected creation"),
        |value| {
            *value += 1;
            Dirty::RENDER
        },
    );
    assert_eq!(original, std::ptr::from_ref(&*widget));
    assert_eq!(*widget, 2);
    assert_eq!(dirty, Dirty::RENDER);
}

#[derive(Default)]
struct Calls {
    builds: usize,
    updates: usize,
    child_declarations: usize,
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
}

struct NodeWidget {
    width: f32,
    calls: Arc<Mutex<Calls>>,
}

impl View for NodeView {
    type W = NodeWidget;
    type ChildData = ();
    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let mut dirty = Dirty::empty();
            widget.calls.lock().unwrap().updates += 1;
            let changed = widget.width != self.width;
            widget.width = self.width;
            // Deliberately report only local changes: the framework must detect child changes.
            if changed {
                dirty = Dirty::LAYOUT;
            }
            (widget, dirty)
        } else {
            self.calls.lock().unwrap().builds += 1;
            (
                Box::new(NodeWidget {
                    width: self.width,
                    calls: Arc::clone(&self.calls),
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|ctx| {
            self.calls
                .lock()
                .expect("declaration log")
                .child_declarations += 1;
            for child in &self.children {
                ctx.child(child);
            }
            if let Some(child) = &self.alternate_child {
                ctx.child(child);
            }
        });
        (widget, dirty)
    }
}

impl Widget for NodeWidget {
    type V = NodeView;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        self.calls.lock().unwrap().measures += 1;
        let mut x = self.width;
        children.for_each(|_, mut child| x += child.measure(constraints, ctx).preferred.x);
        Measured::exact(Bounds { x, ..bounds() })
    }

    fn layout(
        &mut self,
        assigned: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> LayoutEffect {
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
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for NodeWidget {}

impl WidgetRender for NodeWidget {}

fn refresh(ui: &mut StandaloneUi, view: &NodeView) {
    ui.update(
        &ContainerView {
            child: view.clone(),
            child_position: position(Matrix4::identity()),
        },
        FrameEnv::default(),
    );
}

fn warm(ui: &mut StandaloneUi, child: NodeId) -> Bounds {
    let env = FrameEnv::default();
    let measured = measure_test(ui, child, Constraints::default(), env);
    layout_node_test(ui, child, position(Matrix4::identity()), env);
    measured
}

fn assert_cached(tree: &Tree, id: NodeId, expected: bool) {
    let node = tree.node_ref(id).unwrap();
    assert_eq!(node.caches().has_measure(), expected);
    assert_eq!(node.caches().has_layout(), expected);
}

enum LocalParent {
    Declare(NodeView),
    Keep,
    Clear,
}

struct LocalParentWidget;

impl View for LocalParent {
    type W = LocalParentWidget;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(LocalParentWidget));
        match self {
            Self::Declare(leaf) => {
                let before = leaf.calls.lock().unwrap().child_declarations;
                let local = NodeView::new(1, 0.0, vec![leaf.clone()]);
                ctx.children(|c| c.child(&local));
                // The grandchild must have been visited before apply returns.
                assert_eq!(leaf.calls.lock().unwrap().child_declarations, before + 1);
            }
            Self::Keep => return (widget, Dirty::empty()),
            Self::Clear => {
                ctx.children(|_| {});
                return (widget, Dirty::RENDER);
            }
        }
        (widget, Dirty::empty())
    }
}

impl Widget for LocalParentWidget {
    type V = LocalParent;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for LocalParentWidget {}

impl WidgetRender for LocalParentWidget {}

#[test]
fn clean_parent_still_applies_locally_borrowed_subtree() {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    let mut leaf = NodeView::new(2, 10.0, vec![]);
    ui.update(&LocalParent::Declare(leaf.clone()), env);
    let _ = ui.poll(env);
    let child = child_at(&ui.tree, ui.tree.root().unwrap(), 0);
    assert_eq!(warm(&mut ui, child).x, 10.0);
    leaf.width = 20.0;
    ui.update(&LocalParent::Declare(leaf.clone()), env);
    assert_eq!(warm(&mut ui, child).x, 20.0);
    let calls = leaf.calls.lock().unwrap();
    assert_eq!((calls.builds, calls.updates), (1, 1));
}

#[test]
fn keep_preserves_children_but_empty_declaration_retires_them() {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    let leaf = NodeView::new(2, 10.0, vec![]);
    ui.update(&LocalParent::Declare(leaf.clone()), env);
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    let child = child_at(&ui.tree, root, 0);
    let grandchild = child_at(&ui.tree, child, 0);
    ui.update(&LocalParent::Keep, env);
    let _ = ui.poll(env);
    assert_eq!(child_at(&ui.tree, root, 0), child);
    assert_eq!(child_at(&ui.tree, child, 0), grandchild);
    assert_eq!(leaf.calls.lock().unwrap().updates, 0);

    ui.update(&LocalParent::Clear, env);
    assert!(ui.tree.node_ref(child).unwrap().is_exiting());
    let _ = ui.poll(env);
    assert!(ui.tree.node_ref(child).is_none());
    assert!(ui.tree.node_ref(grandchild).is_none());
}

#[test]
fn keep_on_a_replacement_drops_unclaimed_subtrees() {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    ui.update(
        &NodeView::new(0, 0.0, vec![NodeView::new(1, 1.0, vec![])]),
        env,
    );
    let old = ui.tree.root().unwrap();
    let child = child_at(&ui.tree, old, 0);
    ui.update(&LocalParent::Keep, env);
    assert!(ui.tree.node_ref(old).is_none());
    assert!(ui.tree.node_ref(child).is_none());
    assert_eq!(ui.tree.nodes().iter().count(), 1);
}

#[test]
fn unchanged_update_reuses_caches_but_still_updates_descendants() {
    let view = NodeView::new(0, 0.0, vec![NodeView::new(1, 10.0, vec![])]);
    let (mut ui, _, child) = setup(view.clone());
    for node in [&view, &view.children[0]] {
        assert_eq!(node.calls.lock().unwrap().child_declarations, 1);
    }
    warm(&mut ui, child);
    refresh(&mut ui, &view);
    assert_eq!(warm(&mut ui, child).x, 10.0);
    for view in [&view, &view.children[0]] {
        let calls = view.calls.lock().unwrap();
        assert_eq!(calls.updates, 1);
        assert_eq!(calls.child_declarations, 2);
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
    let (mut ui, root, top) = setup(view.clone());
    assert_eq!(warm(&mut ui, top).x, 15.0);
    let branch = child_at(&ui.tree, top, 0);
    let leaf = child_at(&ui.tree, branch, 0);
    let sibling = child_at(&ui.tree, top, 1);
    let placement = ui.tree.node_ref(leaf).unwrap().placement().unwrap();
    warm(&mut ui, root);
    view.children[0].children[0].width = 20.0;
    refresh(&mut ui, &view);
    for id in [root, top, branch, leaf] {
        assert_cached(&ui.tree, id, false);
    }
    assert_cached(&ui.tree, sibling, true);
    let retained = ui.tree.node_ref(leaf).unwrap().placement().unwrap();
    assert_eq!(retained.bounds(), placement.bounds());
    assert_eq!(retained.affine(), placement.affine());
    assert_eq!(retained.affine_inverse(), placement.affine_inverse());
    assert_eq!(warm(&mut ui, top).x, 25.0);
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
    let _ = ui.poll_window(native, now).unwrap();

    // The outer pass measures and places the Window. The native pass visits its content.
    with_outer_ui(ui.tree_mut(), |outer| {
        measure_test(outer, outside, Constraints::default(), env);
        outer.layout(bounds(), env);
        outer.render(env).unwrap();
    });
    ui.measure_window_node(native, parent, Constraints::default(), now);
    ui.layout_window(native, now);
    ui.render_window(native, now).unwrap().unwrap();

    ui.tree_mut().invalidate_node(leaf, Dirty::RENDER);
    for id in [outside, window, parent, leaf, sibling] {
        assert_cached(ui.tree(), id, true);
    }
    let has_draw = |ui: &WindowedUi, id| ui.tree().node_ref(id).unwrap().caches().has_render();
    assert!(!has_draw(&ui, leaf));
    for id in [outside, parent, sibling] {
        assert!(has_draw(&ui, id));
    }

    ui.render_window(native, now).unwrap().unwrap();
    ui.tree_mut().invalidate_node(leaf, Dirty::LAYOUT);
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
    let (mut ui, _, parent) = setup(view.clone());
    warm(&mut ui, parent);
    let leaf = child_at(&ui.tree, parent, 0);
    view.width = 2.0;
    refresh(&mut ui, &view);
    assert_cached(&ui.tree, parent, false);
    assert_cached(&ui.tree, leaf, true);
    assert_eq!(warm(&mut ui, parent).x, 12.0);
    assert_eq!(view.calls.lock().unwrap().layouts, 2);
    assert_eq!(view.children[0].calls.lock().unwrap().layouts, 1);
    let mut larger = position(Matrix4::identity());
    larger.bounds.x = 20.0;
    layout_node_test(&mut ui, parent, larger, FrameEnv::default());
    assert_eq!(view.children[0].calls.lock().unwrap().layouts, 2);
    assert_eq!(view.children[0].calls.lock().unwrap().measures, 1);
}

#[test]
fn adding_and_removing_children_invalidates_unchanged_parent() {
    let mut view = NodeView::new(0, 0.0, vec![NodeView::new(1, 10.0, vec![])]);
    let (mut ui, _, parent) = setup(view.clone());
    warm(&mut ui, parent);
    view.children.push(NodeView::new(2, 5.0, vec![]));
    refresh(&mut ui, &view);
    assert_cached(&ui.tree, parent, true);
    assert!(ui.poll(FrameEnv::default()).dirty.contains(Dirty::LAYOUT));
    assert_cached(&ui.tree, parent, false);
    assert_eq!(warm(&mut ui, parent).x, 15.0);
    let removed = child_at(&ui.tree, parent, 1);
    assert!(ui.tree.node_ref(removed).unwrap().placement().is_some());
    // Reconciliation keeps the omitted child until its default poll completes the exit.
    let env = FrameEnv::default();
    view.children.pop();
    refresh(&mut ui, &view);
    assert_eq!(
        ui.tree.node_ref(removed).unwrap().state(),
        WidgetState {
            declared: false,
            active: true
        }
    );
    assert_cached(&ui.tree, parent, true);
    assert!(ui.poll(env).dirty.contains(Dirty::LAYOUT));
    assert_cached(&ui.tree, parent, false);
    assert!(ui.tree.node_ref(removed).is_none());
    assert_eq!(warm(&mut ui, parent).x, 10.0);
    view.children.clear();
    refresh(&mut ui, &view);
    assert!(ui.poll(env).dirty.contains(Dirty::LAYOUT));
    assert_cached(&ui.tree, parent, false);
    assert_eq!(warm(&mut ui, parent).x, 0.0);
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
    let (mut ui, _, parent) = setup(view.clone());
    warm(&mut ui, parent);
    let previous = ui
        .tree
        .node_ref(parent)
        .unwrap()
        .child_ids()
        .collect::<Vec<_>>();
    view.children.swap(0, 1);
    refresh(&mut ui, &view);
    assert_cached(&ui.tree, parent, false);
    assert_eq!(
        ui.tree
            .node_ref(parent)
            .unwrap()
            .child_ids()
            .collect::<Vec<_>>(),
        [previous[1], previous[0]]
    );
    for id in &previous {
        assert_cached(&ui.tree, *id, true);
    }
    warm(&mut ui, parent);
    assert_eq!(
        ui.tree
            .node_ref(previous[0])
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
    type W = AlternateWidget;
    type ChildData = ();
    fn key(&self) -> Option<u64> {
        Some(self.key)
    }
    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        match widget {
            Some(w) if w.0 == self.width => (w, Dirty::empty()),
            Some(_) => (Box::new(AlternateWidget(self.width)), Dirty::LAYOUT),
            None => (Box::new(AlternateWidget(self.width)), Dirty::empty()),
        }
    }
}

impl Widget for AlternateWidget {
    type V = AlternateView;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::exact(Bounds {
            x: self.0,
            ..bounds()
        })
    }
}

impl WidgetInput for AlternateWidget {}

impl WidgetRender for AlternateWidget {}

#[test]
fn returning_a_new_box_retains_the_mount_and_supplies_the_next_update() {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    let mut view = AlternateView {
        key: 1,
        width: 10.0,
    };
    ui.update(&view, env);
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    assert_eq!(warm(&mut ui, root).x, 10.0);

    view.width = 20.0;
    ui.update(&view, env);
    assert_eq!(ui.tree.root(), Some(root));
    assert_eq!(warm(&mut ui, root).x, 20.0);

    ui.update(&view, env);
    assert_cached(&ui.tree, root, true);
}

#[test]
fn same_key_type_rebuild_reports_layout_change_and_bumps_generation_at_reused_slot() {
    let mut view = NodeView::new(0, 0.0, vec![NodeView::new(1, 10.0, vec![])]);
    let (mut ui, root, parent) = setup(view.clone());
    let child = child_at(&ui.tree, parent, 0);
    assert_eq!(warm(&mut ui, root).x, 10.0);
    view.children.clear();
    view.alternate_child = Some(AlternateView {
        key: 1,
        width: 20.0,
    });
    refresh(&mut ui, &view);
    let _ = ui.poll(FrameEnv::default());
    let rebuilt = child_at(&ui.tree, parent, 0);
    assert_ne!(rebuilt, child);
    assert!(ui.tree.node_ref(child).is_none());
    assert_eq!(rebuilt.index(), child.index());
    assert_eq!(rebuilt.generation(), child.generation() + 1);
    assert_eq!(ui.tree.node_ref(rebuilt).unwrap().parent(), Some(parent));
    for id in [root, parent, rebuilt] {
        assert_cached(&ui.tree, id, false);
    }
    assert_eq!(warm(&mut ui, root).x, 20.0);
}

struct DynHost(Vec<Box<dyn AnyView>>);
struct DynHostWidget;

impl View for DynHost {
    type W = DynHostWidget;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(DynHostWidget));
        ctx.children(|ctx| {
            for child in &self.0 {
                ctx.child(child.as_ref());
            }
        });
        (widget, Dirty::empty())
    }
}

impl Widget for DynHostWidget {
    type V = DynHost;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        let mut total = 0.0;
        children.for_each(|_, mut child| total += child.measure(constraints, ctx).preferred.x);
        Measured::exact(Bounds::xy(total, 10.0))
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for DynHostWidget {}

impl WidgetRender for DynHostWidget {}

#[test]
fn dyn_view_preserves_identity_and_replaces_on_type_change_at_same_key() {
    let calls_a = Arc::new(Mutex::new(Calls::default()));
    let calls_b = Arc::new(Mutex::new(Calls::default()));
    let node = |key, width, calls: &Arc<Mutex<Calls>>| NodeView {
        key,
        width,
        children: vec![],
        alternate_child: None,
        calls: Arc::clone(calls),
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    ui.update(
        &DynHost(vec![
            Box::new(node(1, 10.0, &calls_a)),
            Box::new(AlternateView {
                key: 2,
                width: 25.0,
            }),
            Box::new(node(3, 15.0, &calls_b)),
        ]),
        env,
    );
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    let id_1 = child_at(&ui.tree, root, 0);
    let id_2 = child_at(&ui.tree, root, 1);
    let id_3 = child_at(&ui.tree, root, 2);
    assert_eq!(
        measure_test(&mut ui, root, Constraints::default(), env).x,
        50.0
    );

    // Reorder heterogeneous keyed AnyView children without rebuilding nodes.
    ui.update(
        &DynHost(vec![
            Box::new(node(3, 15.0, &calls_b)),
            Box::new(AlternateView {
                key: 2,
                width: 30.0,
            }),
            Box::new(node(1, 10.0, &calls_a)),
        ]),
        env,
    );
    assert_eq!(child_at(&ui.tree, root, 0), id_3);
    assert_eq!(child_at(&ui.tree, root, 1), id_2);
    assert_eq!(child_at(&ui.tree, root, 2), id_1);
    assert_eq!(calls_a.lock().unwrap().builds, 1);
    assert_eq!(calls_b.lock().unwrap().builds, 1);
    assert_eq!(
        measure_test(&mut ui, root, Constraints::default(), env).x,
        55.0
    );

    // Replacing key 2 with a different concrete View type rebuilds in the same arena slot
    // with an incremented generation so stale NodeIds become invalid.
    let calls_replaced = Arc::new(Mutex::new(Calls::default()));
    ui.update(
        &DynHost(vec![
            Box::new(node(3, 15.0, &calls_b)),
            Box::new(node(2, 40.0, &calls_replaced)),
            Box::new(node(1, 10.0, &calls_a)),
        ]),
        env,
    );
    let _ = ui.poll(env);
    let new_id_2 = child_at(&ui.tree, root, 1);
    assert_ne!(new_id_2, id_2);
    assert!(ui.tree.node_ref(id_2).is_none());
    assert_eq!(new_id_2.index(), id_2.index());
    assert_eq!(new_id_2.generation(), id_2.generation() + 1);
    assert_eq!(calls_replaced.lock().unwrap().builds, 1);
    assert_eq!(
        measure_test(&mut ui, root, Constraints::default(), env).x,
        65.0
    );
}

#[test]
fn root_type_replacement_bumps_generation_and_reparents_surviving_children() {
    let child_view = NodeView::new(10, 15.0, vec![]);
    let child_calls = Arc::clone(&child_view.calls);
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();

    ui.update(&NodeView::new(1, 5.0, vec![child_view.clone()]), env);
    let _ = ui.poll(env);
    let old_root = ui.tree.root().unwrap();
    let surviving_child = child_at(&ui.tree, old_root, 0);
    assert_eq!(
        ui.tree.node_ref(surviving_child).unwrap().parent(),
        Some(old_root)
    );

    ui.update(
        &ContainerView {
            child: child_view,
            child_position: position(Matrix4::identity()),
        },
        env,
    );
    let _ = ui.poll(env);
    let new_root = ui.tree.root().unwrap();
    assert_ne!(new_root, old_root);
    assert!(ui.tree.node_ref(old_root).is_none());
    assert_eq!(new_root.index(), old_root.index());
    assert_eq!(new_root.generation(), old_root.generation() + 1);
    assert_eq!(child_at(&ui.tree, new_root, 0), surviving_child);
    assert_eq!(
        ui.tree.node_ref(surviving_child).unwrap().parent(),
        Some(new_root)
    );
    assert_eq!(child_calls.lock().unwrap().builds, 1);
    assert_eq!(child_calls.lock().unwrap().updates, 1);
}

#[test]
fn retiring_sibling_stays_anchored_before_type_replaced_successor() {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    ui.update(
        &DynHost(vec![
            Box::new(NodeView::new(1, 10.0, vec![])),
            Box::new(NodeView::new(2, 10.0, vec![])),
            Box::new(NodeView::new(3, 10.0, vec![])),
        ]),
        env,
    );
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    let retiring_id = child_at(&ui.tree, root, 0);
    let old_anchor = child_at(&ui.tree, root, 1);
    let tail_id = child_at(&ui.tree, root, 2);

    // Omit key 1 (starts retiring) while simultaneously type-replacing key 2.
    ui.update(
        &DynHost(vec![
            Box::new(AlternateView {
                key: 2,
                width: 20.0,
            }),
            Box::new(NodeView::new(3, 10.0, vec![])),
        ]),
        env,
    );
    let children: Vec<_> = ui.tree.node_ref(root).unwrap().child_ids().collect();
    assert_eq!(children.len(), 3);
    assert_eq!(children[0], retiring_id);
    assert!(ui.tree.node_ref(retiring_id).unwrap().is_exiting());
    assert_ne!(children[1], old_anchor);
    assert!(ui.tree.node_ref(old_anchor).is_none());
    assert_eq!(children[1].index(), old_anchor.index());
    assert_eq!(children[1].generation(), old_anchor.generation() + 1);
    assert_eq!(children[2], tail_id);
}

#[test]
fn borrowing_one_view_twice_retains_two_distinct_siblings() {
    struct Twice(ProbeView);
    struct TwiceWidget;

    impl View for Twice {
        type W = TwiceWidget;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = widget.unwrap_or_else(|| Box::new(TwiceWidget));
            ctx.children(|ctx| {
                ctx.child(&self.0);
                ctx.child(&self.0);
            });
            (widget, Dirty::empty())
        }
    }

    impl Widget for TwiceWidget {
        type V = Twice;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::default()
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for TwiceWidget {}

    impl WidgetRender for TwiceWidget {}

    let mut ui = StandaloneUi::new();
    let view = Twice(ProbeView(Arc::default()));
    let env = FrameEnv::default();
    ui.update(&view, env);
    let _ = ui.poll(env);
    let root = ui.tree.root().expect("mounted pair");
    let first = child_at(&ui.tree, root, 0);
    let second = child_at(&ui.tree, root, 1);
    assert_ne!(first, second);

    ui.update(&view, env);
    assert_eq!(child_at(&ui.tree, root, 0), first);
    assert_eq!(child_at(&ui.tree, root, 1), second);
}

#[test]
fn unkeyed_siblings_follow_type_order_and_cannot_revive_a_retiring_instance() {
    let mut ui = StandaloneUi::new();
    let a = Arc::default();
    let b = Arc::default();
    let probe = |trace: &Arc<_>| Box::new(ProbeView(Arc::clone(trace)));
    let container = || {
        Box::new(ContainerView {
            child: ProbeView(Arc::default()),
            child_position: position(Matrix4::identity()),
        })
    };
    let declare = |ui: &mut StandaloneUi, children| {
        ui.update(&DynHost(children), FrameEnv::default());
    };

    declare(&mut ui, vec![probe(&a), container(), probe(&b)]);
    let _ = ui.poll(FrameEnv::default());
    let root = ui.tree.root().unwrap();
    let first = child_at(&ui.tree, root, 0);
    let container_id = child_at(&ui.tree, root, 1);
    let second = child_at(&ui.tree, root, 2);

    declare(&mut ui, vec![container(), probe(&b), probe(&a)]);
    let children = |tree: &Tree| tree.node_ref(root).unwrap().child_ids().collect::<Vec<_>>();
    assert_eq!(children(&ui.tree), [container_id, first, second]);

    declare(&mut ui, vec![container(), probe(&b)]);
    declare(&mut ui, vec![container(), probe(&b), probe(&a)]);
    let fresh = child_at(&ui.tree, root, 2);
    assert_ne!(fresh, second);
    assert_eq!(children(&ui.tree), [container_id, first, fresh, second]);
    assert!(ui.tree.node_ref(second).unwrap().is_exiting());
}

#[test]
fn wide_shuffle_matches_explicit_keys_and_unkeyed_occurrences_across_exits() {
    const COUNT: usize = 256;
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    let keyed = |i| Box::new(NodeView::new(i as u64, 1.0, vec![])) as Box<dyn AnyView>;
    let unkeyed = || Box::new(ProbeView(Arc::default())) as Box<dyn AnyView>;
    let mut children: Vec<_> = (0..COUNT).map(keyed).collect();
    children.extend([unkeyed(), unkeyed(), unkeyed()]);
    let mut host = DynHost(children);
    ui.update(&host, env);
    let _ = ui.poll(env);
    let root = ui.tree.root().expect("host");
    let ids = |ui: &StandaloneUi| {
        ui.tree
            .node_ref(root)
            .expect("host")
            .child_ids()
            .collect::<Vec<_>>()
    };
    let original = ids(&ui);

    // Omit one of each kind, then redeclare both before the next poll.
    host.0.pop();
    host.0.remove(1);
    ui.update(&host, env);
    host.0.insert(1, keyed(1));
    host.0[..COUNT].reverse();
    host.0.push(unkeyed());
    ui.update(&host, env);

    let next = ids(&ui);
    assert!(next[..COUNT].iter().eq(original[..COUNT].iter().rev()));
    assert_eq!(next[COUNT..COUNT + 2], original[COUNT..COUNT + 2]);
    assert_ne!(next[COUNT + 2], original[COUNT + 2]);
    assert_eq!(next[COUNT + 3..], original[COUNT + 2..]);
    let _ = ui.poll(env);
    assert_eq!(ids(&ui), next[..COUNT + 3]);
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "explicit key Key(7) is used by more than one sibling")]
fn duplicate_explicit_key_is_rejected_during_declaration() {
    let child = NodeView::new(7, 1.0, vec![]);
    let view = NodeView::new(0, 0.0, vec![child.clone(), child]);
    StandaloneUi::new().update(&view, FrameEnv::default());
}
