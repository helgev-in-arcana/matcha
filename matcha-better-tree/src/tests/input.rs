use std::sync::atomic::{AtomicUsize, Ordering};

use matcha_window::window::CursorIcon;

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
    hit_policy: HitPolicy,
    hit_self: bool,
    cursor: Option<CursorIcon>,
    cursor_points: Arc<Mutex<Vec<(u64, Point)>>>,
    is_inside_calls: Arc<AtomicUsize>,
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
            hit_policy: HitPolicy::OPAQUE,
            hit_self: true,
            cursor: None,
            cursor_points: Arc::default(),
            is_inside_calls: Arc::new(AtomicUsize::new(0)),
            log: Arc::clone(log),
        }
    }

    fn with_policy(mut self, policy: HitPolicy) -> Self {
        self.hit_policy = policy;
        self
    }

    fn with_cursor(mut self, icon: CursorIcon) -> Self {
        self.cursor = Some(icon);
        self
    }

    fn with_bounds(mut self, x: f32, y: f32) -> Self {
        self.placement.bounds = Bounds { x, y, z: 10.0 };
        self
    }

    fn with_offset(mut self, x: f32, y: f32) -> Self {
        self.placement.affine = translation(x, y, 0.0);
        self
    }

    fn is_inside_count(&self) -> usize {
        self.is_inside_calls.load(Ordering::Relaxed)
    }

    fn reset_is_inside_count(&self) {
        self.is_inside_calls.store(0, Ordering::Relaxed);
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
    fn hit_policy(&self) -> HitPolicy {
        self.view.hit_policy
    }
    fn cursor(&self, _: Bounds, p: Point, _: &mut Context) -> Option<CursorIcon> {
        self.view.cursor_points.lock().unwrap().push((self.view.key, p));
        self.view.cursor
    }
    fn is_inside(&self, b: Bounds, p: Point, _: &mut Context) -> bool {
        self.view.is_inside_calls.fetch_add(1, Ordering::Relaxed);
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

#[test]
fn hit_policy_constants_default_and_accessors() {
    assert_eq!(HitPolicy::default(), HitPolicy::PASSTHROUGH);
    assert!(!HitPolicy::PASSTHROUGH.clips_children());
    assert!(!HitPolicy::PASSTHROUGH.hits_self());

    assert!(!HitPolicy::OPAQUE.clips_children());
    assert!(HitPolicy::OPAQUE.hits_self());

    assert!(HitPolicy::CLIP_PASSTHROUGH.clips_children());
    assert!(!HitPolicy::CLIP_PASSTHROUGH.hits_self());

    assert!(HitPolicy::CLIP_OPAQUE.clips_children());
    assert!(HitPolicy::CLIP_OPAQUE.hits_self());

    assert_eq!(HitPolicy::new(false, false), HitPolicy::PASSTHROUGH);
    assert_eq!(HitPolicy::new(false, true), HitPolicy::OPAQUE);
    assert_eq!(HitPolicy::new(true, false), HitPolicy::CLIP_PASSTHROUGH);
    assert_eq!(HitPolicy::new(true, true), HitPolicy::CLIP_OPAQUE);
}

#[test]
fn passthrough_lets_sibling_behind_hit_visits_children_and_receives_bubbled_events() {
    let log = Arc::default();
    let back = InputView::node(2, &log, vec![]).with_policy(HitPolicy::OPAQUE);
    let inside_child = InputView::node(4, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_bounds(4.0, 4.0);
    let overflow_child = InputView::node(5, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_offset(20.0, 0.0);
    let front = InputView::node(3, &log, vec![inside_child, overflow_child])
        .with_policy(HitPolicy::PASSTHROUGH);
    let view = InputView::node(1, &log, vec![back, front]).with_policy(HitPolicy::PASSTHROUGH);
    let mut tree = ready(&view);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Empty area on passthrough front falls through to opaque sibling behind;
    // is_inside is never called on PASSTHROUGH nodes.
    let _ = input::input(&mut tree, &mouse_event(7.0, 7.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![(1, true), (2, true), (2, false), (1, false)]
    );
    assert_eq!(view.is_inside_count(), 0);
    assert_eq!(view.children[1].is_inside_count(), 0);

    // Child inside passthrough front is hit and events bubble through front to root.
    view.log.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(2.0, 2.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (3, true),
            (4, true),
            (4, false),
            (3, false),
            (1, false),
        ]
    );
    assert_eq!(view.is_inside_count(), 0);
    assert_eq!(view.children[1].is_inside_count(), 0);

    // Overflowing child outside passthrough front's bounds is still hit and bubbles through front.
    view.log.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(25.0, 5.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (3, true),
            (5, true),
            (5, false),
            (3, false),
            (1, false),
        ]
    );
    assert_eq!(view.is_inside_count(), 0);
    assert_eq!(view.children[1].is_inside_count(), 0);
}

#[test]
fn opaque_blocks_siblings_behind_prioritizes_children_and_bubbles_continue_to_parent() {
    let log = Arc::default();
    let back = InputView::node(2, &log, vec![]).with_policy(HitPolicy::OPAQUE);
    let child = InputView::node(4, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_bounds(4.0, 4.0);
    let overflow_child = InputView::node(5, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_offset(20.0, 0.0);
    let front =
        InputView::node(3, &log, vec![child, overflow_child]).with_policy(HitPolicy::OPAQUE);
    let view = InputView::node(1, &log, vec![back, front]).with_policy(HitPolicy::PASSTHROUGH);
    let mut tree = ready(&view);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // In-bounds empty area hits front, blocks back, and Continue bubbles to parent (not back).
    let _ = input::input(&mut tree, &mouse_event(7.0, 7.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![(1, true), (3, true), (3, false), (1, false)]
    );
    assert_eq!(view.children[1].is_inside_count(), 1);
    assert_eq!(view.children[0].is_inside_count(), 0);

    // Child takes priority over opaque parent without calling parent's is_inside.
    view.log.lock().unwrap().clear();
    view.children[1].reset_is_inside_count();
    let _ = input::input(&mut tree, &mouse_event(2.0, 2.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (3, true),
            (4, true),
            (4, false),
            (3, false),
            (1, false),
        ]
    );
    assert_eq!(view.children[1].is_inside_count(), 0);

    // OPAQUE does not clip overflowing children.
    view.log.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(25.0, 5.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (3, true),
            (5, true),
            (5, false),
            (3, false),
            (1, false),
        ]
    );
    assert_eq!(view.children[1].is_inside_count(), 0);
}

#[test]
fn clip_passthrough_clips_out_of_bounds_children_and_falls_through_empty_area() {
    let log = Arc::default();
    let back = InputView::node(2, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_bounds(30.0, 10.0);
    let inside_child = InputView::node(4, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_bounds(4.0, 4.0);
    let outside_child = InputView::node(5, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_offset(15.0, 0.0);
    let front = InputView::node(3, &log, vec![inside_child, outside_child])
        .with_policy(HitPolicy::CLIP_PASSTHROUGH);
    let view = InputView::node(1, &log, vec![back, front]).with_policy(HitPolicy::PASSTHROUGH);
    let mut tree = ready(&view);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Point over outside_child is clipped by front (outside_child is not visited) and hits back.
    let _ = input::input(&mut tree, &mouse_event(20.0, 5.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![(1, true), (2, true), (2, false), (1, false)]
    );
    assert_eq!(view.children[1].is_inside_count(), 1);
    assert_eq!(view.children[1].children[1].is_inside_count(), 0);

    // Point in front's empty in-bounds area passes through to sibling behind.
    view.log.lock().unwrap().clear();
    view.children[1].reset_is_inside_count();
    let _ = input::input(&mut tree, &mouse_event(7.0, 7.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![(1, true), (2, true), (2, false), (1, false)]
    );
    assert_eq!(view.children[1].is_inside_count(), 1);

    // Point on inside_child hits inside_child and bubbles through clipped passthrough front.
    view.log.lock().unwrap().clear();
    view.children[1].reset_is_inside_count();
    let _ = input::input(&mut tree, &mouse_event(2.0, 2.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (3, true),
            (4, true),
            (4, false),
            (3, false),
            (1, false),
        ]
    );
    assert_eq!(view.children[1].is_inside_count(), 1);
}

#[test]
fn clip_opaque_clips_children_hits_self_and_calls_is_inside_at_most_once() {
    let log = Arc::default();
    let back = InputView::node(2, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_bounds(30.0, 10.0);
    let inside_child = InputView::node(4, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_bounds(4.0, 4.0);
    let outside_child = InputView::node(5, &log, vec![])
        .with_policy(HitPolicy::OPAQUE)
        .with_offset(15.0, 0.0);
    let front = InputView::node(3, &log, vec![inside_child, outside_child])
        .with_policy(HitPolicy::CLIP_OPAQUE);
    let view = InputView::node(1, &log, vec![back, front]).with_policy(HitPolicy::PASSTHROUGH);
    let mut tree = ready(&view);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Point over outside_child is clipped by front without visiting children, hitting back.
    let _ = input::input(&mut tree, &mouse_event(20.0, 5.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![(1, true), (2, true), (2, false), (1, false)]
    );
    assert_eq!(view.children[1].is_inside_count(), 1);
    assert_eq!(view.children[1].children[1].is_inside_count(), 0);

    // Point in front's empty in-bounds area hits front itself, blocks back,
    // and reuses the single is_inside result rather than calling is_inside twice.
    view.log.lock().unwrap().clear();
    view.children[0].reset_is_inside_count();
    view.children[1].reset_is_inside_count();
    let _ = input::input(&mut tree, &mouse_event(7.0, 7.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![(1, true), (3, true), (3, false), (1, false)]
    );
    assert_eq!(view.children[1].is_inside_count(), 1);
    assert_eq!(view.children[0].is_inside_count(), 0);

    // Point on inside_child hits inside_child with only 1 is_inside call on front.
    view.log.lock().unwrap().clear();
    view.children[1].reset_is_inside_count();
    view.children[1].children[0].reset_is_inside_count();
    let _ = input::input(&mut tree, &mouse_event(2.0, 2.0), env, &mut services);
    assert_eq!(
        order(&view),
        vec![
            (1, true),
            (3, true),
            (4, true),
            (4, false),
            (3, false),
            (1, false),
        ]
    );
    assert_eq!(view.children[1].is_inside_count(), 1);
    assert_eq!(view.children[1].children[0].is_inside_count(), 1);
}

#[test]
fn default_widget_input_can_be_omitted_and_continues_propagation() {
    struct DefaultPassthroughView;
    struct DefaultPassthroughWidget;

    impl View for DefaultPassthroughView {
        type ChildData = ();
        fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            DefaultPassthroughWidget
        }
    }

    impl Widget for DefaultPassthroughWidget {
        type V = DefaultPassthroughView;
        fn update<'a>(&mut self, _: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
            UpdateResult::empty()
        }
        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }
        fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {}
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    struct OpaqueDefaultInputView;
    struct OpaqueDefaultInputWidget;

    impl View for OpaqueDefaultInputView {
        type ChildData = ();
        fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            OpaqueDefaultInputWidget
        }
    }

    impl Widget for OpaqueDefaultInputWidget {
        type V = OpaqueDefaultInputView;
        fn update<'a>(&mut self, _: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
            UpdateResult::empty()
        }
        fn hit_policy(&self) -> HitPolicy {
            HitPolicy::OPAQUE
        }
        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }
        fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {}
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    struct RecordingParentView<V> {
        child: V,
        log: Arc<Mutex<Vec<bool>>>,
    }
    struct RecordingParentWidget<V> {
        log: Arc<Mutex<Vec<bool>>>,
        child_type: PhantomData<fn() -> V>,
    }

    impl<V: View> View for RecordingParentView<V> {
        type ChildData = ();
        fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            ctx.child(&self.child);
            RecordingParentWidget {
                log: Arc::clone(&self.log),
                child_type: PhantomData,
            }
        }
    }

    impl<V: View> Widget for RecordingParentWidget<V> {
        type V = RecordingParentView<V>;
        fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
            ctx.child(&view.child);
            UpdateResult::empty()
        }
        fn preview_input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
            self.log.lock().unwrap().push(true);
            InputResult::default()
        }
        fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
            self.log.lock().unwrap().push(false);
            InputResult::default()
        }
        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }
        fn layout(&self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) {
            children.for_each(|_, mut child| child.layout(position(Matrix4::identity()), ctx));
        }
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    let mut services = Services::new();
    let env = FrameEnv::default();

    // Omitting hit_policy defaults to PASSTHROUGH, so a leaf without HitPolicy::OPAQUE is not hit.
    let passthrough_log = Arc::default();
    let mut passthrough_tree = Tree::new();
    passthrough_tree.update(
        &RecordingParentView {
            child: DefaultPassthroughView,
            log: Arc::clone(&passthrough_log),
        },
        env,
        &mut services,
    );
    layout::layout(&mut passthrough_tree, bounds(), env, &mut services);
    let _ = input::input(&mut passthrough_tree, &mouse_event(5.0, 5.0), env, &mut services);
    assert!(passthrough_log.lock().unwrap().is_empty());

    // Omitting Widget::input on an OPAQUE target compiles, hits the target,
    // returns InputResult::default() (Continue, empty update), and bubbles to its parent.
    let opaque_log = Arc::default();
    let mut opaque_tree = Tree::new();
    opaque_tree.update(
        &RecordingParentView {
            child: OpaqueDefaultInputView,
            log: Arc::clone(&opaque_log),
        },
        env,
        &mut services,
    );
    layout::layout(&mut opaque_tree, bounds(), env, &mut services);
    let root = opaque_tree.root().unwrap();
    let child = child_at(&opaque_tree, root, 0);
    let hit = with_ctx(env, &mut services, |ctx| {
        input::hit_test_for_test(
            &opaque_tree,
            root,
            Point {
                x: 5.0,
                y: 5.0,
                z: 0.0,
            },
            ctx,
        )
    });
    assert_eq!(hit, Some(child));

    let result = input::input(&mut opaque_tree, &mouse_event(5.0, 5.0), env, &mut services);
    assert_eq!(result, InputResult::default());
    assert_eq!(*opaque_log.lock().unwrap(), vec![true, false]);
}

#[test]
fn cursor_resolves_leaf_to_root_with_local_coordinates_and_defaults_on_none_or_miss() {
    let log = Arc::default();
    let cursor_points = Arc::default();
    let mut leaf_with_cursor = InputView::node(3, &log, vec![])
        .with_cursor(CursorIcon::Text)
        .with_bounds(4.0, 4.0)
        .with_offset(1.0, 2.0);
    leaf_with_cursor.cursor_points = Arc::clone(&cursor_points);

    let mut leaf_without_cursor = InputView::node(4, &log, vec![])
        .with_bounds(4.0, 4.0)
        .with_offset(5.0, 0.0);
    leaf_without_cursor.cursor_points = Arc::clone(&cursor_points);

    let mut parent = InputView::node(2, &log, vec![leaf_with_cursor, leaf_without_cursor])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_cursor(CursorIcon::Pointer)
        .with_offset(10.0, 20.0);
    parent.cursor_points = Arc::clone(&cursor_points);

    let mut plain = InputView::node(5, &log, vec![])
        .with_bounds(4.0, 4.0)
        .with_offset(40.0, 0.0);
    plain.cursor_points = Arc::clone(&cursor_points);

    let mut root = InputView::node(1, &log, vec![parent, plain]).with_policy(HitPolicy::PASSTHROUGH);
    root.cursor_points = Arc::clone(&cursor_points);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Leaf returning Some(Text) takes precedence over parent's Pointer, receiving local point.
    let _ = input::input(&mut tree, &mouse_event(13.0, 25.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Text);
    assert_eq!(
        *cursor_points.lock().unwrap(),
        vec![(
            3,
            Point {
                x: 2.0,
                y: 3.0,
                z: 0.0
            }
        )]
    );

    // Leaf returning None falls back to parent's Pointer (with parent-local point).
    cursor_points.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(17.0, 22.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
    assert_eq!(
        *cursor_points.lock().unwrap(),
        vec![
            (
                4,
                Point {
                    x: 2.0,
                    y: 2.0,
                    z: 0.0
                }
            ),
            (
                2,
                Point {
                    x: 7.0,
                    y: 2.0,
                    z: 0.0
                }
            ),
        ]
    );

    // Path where every widget returns None falls back to CursorIcon::Default.
    cursor_points.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(42.0, 2.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Default);

    // Missing all widgets resets cursor back to Default.
    let _ = input::input(&mut tree, &mouse_event(13.0, 25.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Text);
    let _ = input::input(&mut tree, &mouse_event(500.0, 500.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Default);
}
