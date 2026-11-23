use super::*;

#[derive(Debug, Clone, PartialEq)]
struct Delivery {
    key: u64,
    preview: bool,
    mouse: Option<[f32; 2]>,
}

#[derive(Clone)]
struct InputView {
    key: u64,
    placement: Position,
    z_index: Option<i32>,
    draw: Draw,
    children: Vec<InputView>,
    preview: InputResult,
    input: InputResult,
    hit_self: bool,
    log: Arc<Mutex<Vec<Delivery>>>,
}

impl InputView {
    fn node(key: u64, log: &Arc<Mutex<Vec<Delivery>>>, children: Vec<Self>) -> Self {
        Self {
            key,
            placement: position(Matrix4::identity()),
            z_index: None,
            draw: Draw::default(),
            children,
            preview: InputResult::default(),
            input: InputResult::default(),
            hit_self: true,
            log: Arc::clone(log),
        }
    }

    fn declare<'a>(&'a self, ctx: &mut DeclContext<'a, '_, Position>) {
        for child in &self.children {
            match child.z_index {
                Some(z) => ctx.child_with_z_index(child, child.placement, z),
                None => ctx.child_with(child, child.placement),
            }
        }
    }
}

struct InputWidget {
    view: InputView,
    width: f32,
}

impl View for InputView {
    type ChildData = Position;
    fn label(&self) -> Option<&str> {
        None
    }
    fn key(&self) -> Option<u64> {
        Some(self.key)
    }
    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_, Position>) -> impl Widget<V = Self> {
        self.declare(ctx);
        InputWidget {
            view: self.clone(),
            width: 10.0,
        }
    }
}

impl InputWidget {
    fn record(&mut self, preview: bool, event: &DeviceEvent) -> InputResult {
        self.view.log.lock().unwrap().push(Delivery {
            key: self.view.key,
            preview,
            mouse: event.mouse_position(),
        });
        let result = if preview {
            self.view.preview
        } else {
            self.view.input
        };
        if result.update.contains(UpdateResult::LAYOUT) {
            self.width += 1.0;
        }
        result
    }
}

impl Widget for InputWidget {
    type V = InputView;
    fn update<'a>(
        &mut self,
        view: &'a Self::V,
        ctx: &mut DeclContext<'a, '_, Position>,
    ) -> UpdateResult {
        self.view = view.clone();
        view.declare(ctx);
        UpdateResult::empty()
    }
    fn preview_input(&mut self, _: Bounds, event: &DeviceEvent, _: &mut Context) -> InputResult {
        self.record(true, event)
    }
    fn input(&mut self, _: Bounds, event: &DeviceEvent, _: &mut Context) -> InputResult {
        self.record(false, event)
    }
    fn is_inside(&self, b: Bounds, p: Point, _: &mut Context) -> bool {
        self.view.hit_self
            && (0.0..=b.x).contains(&p.x)
            && (0.0..=b.y).contains(&p.y)
            && (0.0..=b.z).contains(&p.z)
    }
    fn measure(
        &self,
        constraints: Constraints,
        mut children: Children<'_, Position>,
        ctx: &mut Context,
    ) -> Measured {
        let mut width = self.width;
        children.for_each(|_, mut child| width += child.measure_size(constraints, ctx).x);
        Measured::exact(Bounds {
            x: width,
            ..bounds()
        })
    }
    fn layout(&self, _: Bounds, mut children: Children<'_, Position>, ctx: &mut Context) {
        children.for_each(|placement, mut child| child.layout(*placement, ctx));
    }
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.view.draw.clone()
    }
}

fn tree() -> InputView {
    let log = Arc::default();
    let leaf = InputView::node(3, &log, vec![]);
    let branch = InputView::node(2, &log, vec![leaf]);
    let mut sibling = InputView::node(4, &log, vec![]);
    sibling.placement.affine = translation(100.0, 0.0, 0.0);
    InputView::node(1, &log, vec![branch, sibling])
}

fn ready(view: &InputView) -> Tree {
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    tree.update(view, env, &mut services);
    let root = tree.root().unwrap();
    measure_test(&mut tree, root, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    tree
}

fn find(tree: &Tree, key: u64) -> NodeId {
    tree.nodes()
        .iter()
        .find_map(|(id, node)| node.has_key(key).then_some(id))
        .unwrap()
}

fn assert_invalidated(tree: &Tree, changed_keys: &[u64]) {
    for (_, node) in tree.nodes().iter() {
        let Some(key) = node.explicit_key() else {
            panic!("test widgets are keyed")
        };
        assert_eq!(
            !node.caches().has_measure(),
            changed_keys.contains(&key),
            "measure: {key}"
        );
        assert_eq!(
            !node.caches().has_layout(),
            changed_keys.contains(&key),
            "layout: {key}"
        );
        assert!(node.placement().is_some());
    }
}

fn order(view: &InputView) -> Vec<(u64, bool)> {
    view.log
        .lock()
        .unwrap()
        .iter()
        .map(|d| (d.key, d.preview))
        .collect()
}

#[test]
fn preview_descends_and_normal_input_bubbles_on_one_path() {
    let view = tree();
    let mut tree = ready(&view);
    let result = input::input(
        &mut tree,
        &mouse_event(5.0, 5.0),
        FrameEnv::default(),
        &mut Services::new(),
    );
    assert_eq!(result, InputResult::default());
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (2, true),
            (3, true),
            (3, false),
            (2, false),
            (1, false)
        ]
    );
    assert_invalidated(&tree, &[]);
}

#[test]
fn preview_stop_prevents_target_delivery_but_invalidates_ancestors() {
    let mut view = tree();
    view.children[0].preview = InputResult {
        update: UpdateResult::LAYOUT,
        propagation: InputPropagation::Stop,
    };
    let mut tree = ready(&view);
    assert_eq!(
        input::input(
            &mut tree,
            &mouse_event(5.0, 5.0),
            FrameEnv::default(),
            &mut Services::new()
        ),
        view.children[0].preview
    );
    assert_eq!(order(&view), vec![(1, true), (2, true)]);
    assert_invalidated(&tree, &[1, 2]);
}

#[test]
fn target_stop_does_not_stop_cache_invalidation_to_root() {
    let mut view = tree();
    view.children[0].children[0].input = InputResult {
        update: UpdateResult::LAYOUT,
        propagation: InputPropagation::Stop,
    };
    let mut tree = ready(&view);
    let mut services = Services::new();
    let result = input::input(
        &mut tree,
        &mouse_event(5.0, 5.0),
        FrameEnv::default(),
        &mut services,
    );
    assert_eq!(result, view.children[0].children[0].input);
    assert_eq!(
        order(&view),
        vec![(1, true), (2, true), (3, true), (3, false)]
    );
    assert_invalidated(&tree, &[1, 2, 3]);
    // The actual mutated size must be observed under the same constraints.
    let parent = find(&tree, 2);
    let leaf = child_at(&tree, parent, 0);
    assert_eq!(
        measure_test(
            &mut tree,
            leaf,
            Constraints::default(),
            FrameEnv::default(),
            &mut services
        )
        .x,
        11.0
    );
}

#[test]
fn changes_in_preview_survive_a_later_unchanged_stop() {
    let mut view = tree();
    view.preview.update = UpdateResult::LAYOUT;
    view.children[0].children[0].input.propagation = InputPropagation::Stop;
    let mut tree = ready(&view);
    let result = input::input(
        &mut tree,
        &mouse_event(5.0, 5.0),
        FrameEnv::default(),
        &mut Services::new(),
    );
    assert_eq!(
        result,
        InputResult {
            update: UpdateResult::LAYOUT,
            propagation: InputPropagation::Stop
        }
    );
    assert_invalidated(&tree, &[1]);
}

#[test]
fn unchanged_stop_preserves_all_caches() {
    let mut view = tree();
    view.children[0].input.propagation = InputPropagation::Stop;
    let mut tree = ready(&view);
    assert_eq!(
        input::input(
            &mut tree,
            &mouse_event(5.0, 5.0),
            FrameEnv::default(),
            &mut Services::new()
        ),
        view.children[0].input
    );
    assert_eq!(
        order(&view),
        vec![(1, true), (2, true), (3, true), (3, false), (2, false)]
    );
    assert_invalidated(&tree, &[]);
}

#[test]
fn changed_continue_reaches_root_and_preserves_unvisited_sibling() {
    let mut view = tree();
    view.children[0].children[0].input.update = UpdateResult::LAYOUT;
    let mut tree = ready(&view);
    let result = input::input(
        &mut tree,
        &mouse_event(5.0, 5.0),
        FrameEnv::default(),
        &mut Services::new(),
    );
    assert_eq!(result, view.children[0].children[0].input);
    assert_eq!(order(&view).last(), Some(&(1, false)));
    assert_invalidated(&tree, &[1, 2, 3]);
}

#[test]
fn overflowing_child_is_targeted_and_each_phase_gets_local_coordinates() {
    let mut view = tree();
    view.children.pop();
    view.children[0].placement.affine = translation(100.0, 0.0, 0.0);
    view.children[0].children[0].placement.affine = translation(20.0, 0.0, 0.0);
    let mut tree = ready(&view);
    let _ = input::input(
        &mut tree,
        &mouse_event(125.0, 5.0),
        FrameEnv::default(),
        &mut Services::new(),
    );
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (2, true),
            (3, true),
            (3, false),
            (2, false),
            (1, false)
        ]
    );
    let points: Vec<_> = view
        .log
        .lock()
        .unwrap()
        .iter()
        .map(|d| d.mouse.unwrap()[0])
        .collect();
    assert_eq!(points, vec![125.0, 25.0, 5.0, 5.0, 25.0, 125.0]);
}

#[test]
fn overlapping_siblings_follow_declaration_order_even_after_slot_preserving_reorder() {
    let log = Arc::default();
    let mut view = InputView::node(
        1,
        &log,
        vec![
            InputView::node(2, &log, vec![]),
            InputView::node(3, &log, vec![]),
        ],
    );
    let mut tree = ready(&view);
    let mut services = Services::new();
    let env = FrameEnv::default();
    let original_front = find(&tree, 3);
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    // Continue bubbles to the parent, not through to the sibling behind it.
    assert_eq!(
        order(&view),
        vec![(1, true), (3, true), (3, false), (1, false)]
    );
    view.log.lock().unwrap().clear();
    view.children.swap(0, 1);
    tree.update(&view, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    assert_eq!(find(&tree, 3), original_front);
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![(1, true), (2, true), (2, false), (1, false)]
    );
}

#[test]
fn z_index_orders_whole_subtrees_for_paint_and_hit_without_affecting_layout() {
    use render_interface::{MeshDescriptor, MeshSource, TextureDescriptor, TextureSource};

    let log = Arc::default();
    let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()));
    let texture = TextureSource::new(
        TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
        |_| Ok(()),
    );
    let node = |key: u64, z_index, children| {
        let mut node = InputView::node(key, &log, children);
        node.z_index = z_index;
        node.draw.color.push(Color {
            mesh: mesh.clone(),
            texture: texture.clone(),
            transform: Matrix4::identity(),
            opacity: key as f32 / 8.0,
            mask: None,
            reads_backdrop: false,
        });
        node
    };
    let first = node(2, Some(-1), vec![node(3, Some(100), vec![])]);
    let mut view = node(
        1,
        None,
        vec![first, node(4, None, vec![]), node(5, Some(-1), vec![])],
    );
    let mut tree = ready(&view);
    let original = find(&tree, 2);
    let env = FrameEnv::default();
    let mut services = Services::new();

    let assert_scene_and_hit =
        |tree: &mut Tree, services: &mut Services, painted: &[u64], target| {
            let scene = render::render(tree, env, services).unwrap();
            let keys: Vec<_> = scene.phases[0]
                .objects
                .iter()
                .map(|object| (object.opacity * 8.0) as u64)
                .collect();
            assert_eq!(keys, painted);
            log.lock().unwrap().clear();
            let _ = input::input(tree, &mouse_event(5.0, 5.0), env, services);
            let deliveries = log.lock().unwrap();
            assert_eq!(
                deliveries.iter().find(|call| !call.preview).unwrap().key,
                target
            );
        };

    // Negative children stay above the parent; even a very high grandchild stays in its subtree.
    assert_scene_and_hit(&mut tree, &mut services, &[1, 2, 3, 5, 4], 4);
    view.children[0].z_index = Some(9);
    tree.update(&view, env, &mut services);
    assert_invalidated(&tree, &[]);
    assert_eq!(find(&tree, 2), original);
    assert_scene_and_hit(&mut tree, &mut services, &[1, 5, 4, 2, 3], 3);

    // The retained link keeps its z-index while exiting, but no longer accepts input.
    let mut first = view.children.remove(0);
    tree.update(&view, env, &mut services);
    assert_scene_and_hit(&mut tree, &mut services, &[1, 5, 4, 2, 3], 4);
    first.z_index = None;
    view.children.insert(0, first);
    tree.update(&view, env, &mut services);
    assert_eq!(find(&tree, 2), original);
    assert_scene_and_hit(&mut tree, &mut services, &[1, 5, 2, 3, 4], 4);

    view.children.remove(0);
    tree.update(&view, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    assert_scene_and_hit(&mut tree, &mut services, &[1, 5, 4], 4);
}

#[test]
fn singular_and_non_hitting_front_widgets_allow_searching_behind_them() {
    for singular in [false, true] {
        let log = Arc::default();
        let back = InputView::node(2, &log, vec![]);
        let mut front = InputView::node(3, &log, vec![]);
        if singular {
            front.placement.affine = Matrix4::new_scaling(0.0);
        } else {
            front.hit_self = false;
        }
        let view = InputView::node(1, &log, vec![back, front]);
        let mut tree = ready(&view);
        let _ = input::input(
            &mut tree,
            &mouse_event(5.0, 5.0),
            FrameEnv::default(),
            &mut Services::new(),
        );
        assert_eq!(
            order(&view),
            vec![(1, true), (2, true), (2, false), (1, false)]
        );
    }
}

#[test]
fn empty_unplaced_and_missed_trees_produce_no_callbacks() {
    let view = tree();
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    let event = mouse_event(500.0, 500.0);
    assert_eq!(
        input::input(&mut tree, &event, env, &mut services),
        InputResult::default()
    );
    tree.update(&view, env, &mut services);
    assert_eq!(
        input::input(&mut tree, &event, env, &mut services),
        InputResult::default()
    );
    layout::layout(&mut tree, bounds(), env, &mut services);
    assert_eq!(
        input::input(&mut tree, &event, env, &mut services),
        InputResult::default()
    );
    assert!(view.log.lock().unwrap().is_empty());
}

#[test]
fn preview_and_bubble_union_flags_without_cross_invalidating_drawing() {
    let mut view = tree();
    view.preview.update = UpdateResult::RENDER;
    view.children[0].children[0].input = InputResult {
        update: UpdateResult::LAYOUT,
        propagation: InputPropagation::Stop,
    };
    let mut tree = ready(&view);
    let mut services = Services::new();
    let env = FrameEnv::default();
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(
        input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services),
        InputResult {
            update: UpdateResult::LAYOUT | UpdateResult::RENDER,
            propagation: InputPropagation::Stop,
        }
    );
    assert_invalidated(&tree, &[1, 2, 3]);
    assert!(!tree.node_ref(find(&tree, 1)).unwrap().caches().has_render());
    for key in [2, 3, 4] {
        assert!(
            tree.node_ref(find(&tree, key))
                .unwrap()
                .caches()
                .has_render()
        );
    }
}
