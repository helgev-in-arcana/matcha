use std::sync::atomic::{AtomicUsize, Ordering};

use matcha_window::event::device_event::{
    Code, ElementState, ImeEvent, Key, KeyInput, KeyboardState, Location, NamedKey,
    mouse_input::{PhysicalMouseButton, ScrollDelta},
};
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
    notify_update: UpdateResult,
    hit_policy: HitPolicy,
    focus_policy: FocusPolicy,
    ime: Option<ImeConfig>,
    hit_self: bool,
    retain_on_exit: bool,
    cursor: Option<CursorIcon>,
    cursor_points: Arc<Mutex<Vec<(u64, Point)>>>,
    is_inside_calls: Arc<AtomicUsize>,
    notifications: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
    on_input: Option<Arc<dyn Fn(&DeviceEvent, &mut Context) -> InputResult + Send + Sync>>,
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
            notify_update: UpdateResult::empty(),
            hit_policy: HitPolicy::OPAQUE,
            focus_policy: FocusPolicy::NONE,
            ime: None,
            hit_self: true,
            retain_on_exit: false,
            cursor: None,
            cursor_points: Arc::default(),
            is_inside_calls: Arc::new(AtomicUsize::new(0)),
            notifications: Arc::default(),
            on_input: None,
            log: Arc::clone(log),
        }
    }

    fn with_policy(mut self, policy: HitPolicy) -> Self {
        self.hit_policy = policy;
        self
    }

    fn with_focus_policy(mut self, policy: FocusPolicy) -> Self {
        self.focus_policy = policy;
        self
    }

    fn with_ime(mut self, config: ImeConfig) -> Self {
        self.ime = Some(config);
        self
    }

    fn with_cursor(mut self, icon: CursorIcon) -> Self {
        self.cursor = Some(icon);
        self
    }

    fn with_notifications(mut self, notifications: &Arc<Mutex<Vec<(u64, WidgetEvent)>>>) -> Self {
        self.notifications = Arc::clone(notifications);
        self
    }

    fn with_on_input(
        mut self,
        handler: impl Fn(&DeviceEvent) -> InputResult + Send + Sync + 'static,
    ) -> Self {
        self.on_input = Some(Arc::new(move |ev, _| handler(ev)));
        self
    }

    fn with_on_input_ctx(
        mut self,
        handler: impl Fn(&DeviceEvent, &mut Context) -> InputResult + Send + Sync + 'static,
    ) -> Self {
        self.on_input = Some(Arc::new(handler));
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
    fn record(&mut self, preview: bool, event: &DeviceEvent, ctx: &mut Context) -> InputResult {
        self.view.log.lock().unwrap().push(Delivery {
            key: self.view.key,
            preview,
            mouse: event.mouse_position(),
        });
        let result = if preview {
            self.view.preview
        } else if let Some(handler) = &self.view.on_input {
            handler(event, ctx)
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
    fn poll(&mut self, info: PollInfo, _: &mut Context) -> Lifecycle {
        if info.phase == WidgetPhase::Exiting && self.view.retain_on_exit {
            Lifecycle::default()
        } else {
            info.phase.default_lifecycle()
        }
    }
    fn preview_input(
        &mut self,
        _: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputResult {
        self.record(true, event, ctx)
    }
    fn input(&mut self, _: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputResult {
        self.record(false, event, ctx)
    }
    fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> UpdateResult {
        self.view
            .notifications
            .lock()
            .unwrap()
            .push((self.view.key, event));
        self.view.notify_update
    }
    fn hit_policy(&self) -> HitPolicy {
        self.view.hit_policy
    }
    fn focus_policy(&self) -> FocusPolicy {
        self.view.focus_policy
    }
    fn cursor(&self, _: Bounds, p: Point, _: &mut Context) -> Option<CursorIcon> {
        self.view.cursor_points.lock().unwrap().push((self.view.key, p));
        self.view.cursor
    }
    fn ime(&self, _: Bounds, _: &mut Context) -> Option<ImeConfig> {
        self.view.ime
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
        ..InputResult::default()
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
        ..InputResult::default()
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
            propagation: InputPropagation::Stop,
            ..InputResult::default()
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
        ..InputResult::default()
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
            ..InputResult::default()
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

fn mouse_click_event(
    x: f32,
    y: f32,
    button: PhysicalMouseButton,
    state: ElementState,
) -> DeviceEvent {
    let mut machine = DeviceEventState::default();
    let _ = machine.process(DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Moved { position: [x, y] }),
    }));
    machine
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput { state, button }),
        }))
        .unwrap()
}

fn mouse_scroll_event(x: f32, y: f32, delta: [f32; 2]) -> DeviceEvent {
    let mut machine = DeviceEventState::default();
    let _ = machine.process(DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Moved { position: [x, y] }),
    }));
    machine
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw {
                delta: ScrollDelta::PixelDelta(delta),
            }),
        }))
        .unwrap()
}

fn mouse_left_event(x: f32, y: f32) -> DeviceEvent {
    let mut machine = DeviceEventState::default();
    let _ = machine.process(DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Moved { position: [x, y] }),
    }));
    machine
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Left),
        }))
        .unwrap()
}

#[test]
fn hover_presence_transitions_and_notify_invalidations() {
    assert!(!PointerPresence::None.is_within());
    assert!(!PointerPresence::None.is_direct());
    assert!(PointerPresence::Descendant.is_within());
    assert!(!PointerPresence::Descendant.is_direct());
    assert!(PointerPresence::Direct.is_within());
    assert!(PointerPresence::Direct.is_direct());

    let log = Arc::default();
    let notes = Arc::default();
    let child_a = InputView::node(3, &log, vec![])
        .with_notifications(&notes)
        .with_bounds(4.0, 4.0)
        .with_offset(0.0, 0.0);
    let mut child_b = InputView::node(4, &log, vec![])
        .with_notifications(&notes)
        .with_bounds(4.0, 4.0)
        .with_offset(5.0, 0.0);
    child_b.notify_update = UpdateResult::RENDER;
    let parent = InputView::node(2, &log, vec![child_a, child_b])
        .with_notifications(&notes)
        .with_bounds(20.0, 10.0);
    let root = InputView::node(1, &log, vec![parent])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();
    render::render(&mut tree, env, &mut services).unwrap();

    // None -> Direct on parent (empty area of parent).
    let _ = input::input(&mut tree, &mouse_event(15.0, 5.0), env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![
            (1, WidgetEvent::HoverChanged(PointerPresence::Descendant)),
            (2, WidgetEvent::HoverChanged(PointerPresence::Direct)),
        ]
    );

    // Direct -> Descendant on parent when moving onto child_a; root stays Descendant silently.
    notes.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(2.0, 2.0), env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![
            (2, WidgetEvent::HoverChanged(PointerPresence::Descendant)),
            (3, WidgetEvent::HoverChanged(PointerPresence::Direct)),
        ]
    );

    // Sibling switch child_a -> child_b shares common ancestors (1, 2) without spurious None.
    // child_b's notify returns RENDER and invalidates its render cache.
    notes.lock().unwrap().clear();
    let res = input::input(&mut tree, &mouse_event(7.0, 2.0), env, &mut services);
    assert_eq!(res.update, UpdateResult::RENDER);
    assert!(!tree.node_ref(find(&tree, 4)).unwrap().caches().has_render());
    assert_eq!(
        *notes.lock().unwrap(),
        vec![
            (3, WidgetEvent::HoverChanged(PointerPresence::None)),
            (4, WidgetEvent::HoverChanged(PointerPresence::Direct)),
        ]
    );

    // Moving off all widgets clears Descendant -> None and Direct -> None.
    notes.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(500.0, 500.0), env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![
            (4, WidgetEvent::HoverChanged(PointerPresence::None)),
            (2, WidgetEvent::HoverChanged(PointerPresence::None)),
            (1, WidgetEvent::HoverChanged(PointerPresence::None)),
        ]
    );
}

#[test]
fn active_presence_transitions_track_press_and_release_outside_bounds() {
    let log = Arc::default();
    let notes = Arc::default();
    let leaf = InputView::node(3, &log, vec![])
        .with_notifications(&notes)
        .with_bounds(10.0, 10.0);
    let parent = InputView::node(2, &log, vec![leaf])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);
    let root = InputView::node(1, &log, vec![parent])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Press primary on leaf sets active path [1, 2, 3].
    let _ = input::input(
        &mut tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    let active_events: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, ev)| matches!(ev, WidgetEvent::ActiveChanged(_)))
        .copied()
        .collect();
    assert_eq!(
        active_events,
        vec![
            (1, WidgetEvent::ActiveChanged(PointerPresence::Descendant)),
            (2, WidgetEvent::ActiveChanged(PointerPresence::Descendant)),
            (3, WidgetEvent::ActiveChanged(PointerPresence::Direct)),
        ]
    );

    // Pressing secondary while primary is held keeps active_path intact; releasing secondary alone keeps it.
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_click_event(50.0, 50.0, PhysicalMouseButton::Right, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    let _ = input::input(
        &mut tree,
        &mouse_click_event(50.0, 50.0, PhysicalMouseButton::Right, ElementState::Released(1)),
        env,
        &mut services,
    );
    assert!(
        !notes
            .lock()
            .unwrap()
            .iter()
            .any(|(_, ev)| matches!(ev, WidgetEvent::ActiveChanged(_)))
    );

    // Releasing primary outside the pressed widget clears active_path for all ancestors and leaf.
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_click_event(50.0, 50.0, PhysicalMouseButton::Left, ElementState::Released(1)),
        env,
        &mut services,
    );
    let active_events: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, ev)| matches!(ev, WidgetEvent::ActiveChanged(_)))
        .copied()
        .collect();
    assert_eq!(
        active_events,
        vec![
            (3, WidgetEvent::ActiveChanged(PointerPresence::None)),
            (2, WidgetEvent::ActiveChanged(PointerPresence::None)),
            (1, WidgetEvent::ActiveChanged(PointerPresence::None)),
        ]
    );
}

#[test]
fn exclusive_capture_routes_outside_and_across_left_suppresses_hover_keeps_cursor_and_bypasses_scroll()
{
    let log = Arc::default();
    let notes = Arc::default();

    let slider = InputView::node(2, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Grabbing)
        .with_bounds(10.0, 10.0)
        .with_on_input(|ev| {
            let is_release = matches!(
                ev.event(),
                DeviceEventData::MouseInput {
                    event: Some(MouseInput::Click {
                        click_state: ElementState::Released(_),
                        ..
                    }),
                    ..
                }
            );
            InputResult {
                capture: if is_release {
                    PointerCapture::None
                } else {
                    PointerCapture::Exclusive
                },
                ..InputResult::default()
            }
        });
    let other = InputView::node(3, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Text)
        .with_bounds(10.0, 10.0)
        .with_offset(20.0, 0.0);
    let root = InputView::node(1, &log, vec![slider, other])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Press slider -> acquires Exclusive capture.
    let _ = input::input(
        &mut tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);

    // Move over `other` (25, 5): routed ONLY directly to slider, `other` gets NO hover or input, cursor stays Grabbing.
    root.log.lock().unwrap().clear();
    notes.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(25.0, 5.0), env, &mut services);
    assert_eq!(order(&root), vec![(2, false)]);
    assert!(notes.lock().unwrap().is_empty());
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);

    // MouseInput::Left does NOT drop Exclusive capture or clear slider's hover/cursor.
    root.log.lock().unwrap().clear();
    notes.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_left_event(25.0, 5.0), env, &mut services);
    assert!(notes.lock().unwrap().is_empty());
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);

    // Scroll over `other` bypasses Exclusive capture via normal hit-test and does NOT drop the lease.
    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_scroll_event(25.0, 5.0, [0.0, -10.0]),
        env,
        &mut services,
    );
    assert_eq!(
        order(&root),
        vec![(1, true), (3, true), (3, false), (1, false)]
    );

    // Off-window move still reaches slider (lease survived Left and Scroll).
    root.log.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(-50.0, 5.0), env, &mut services);
    assert_eq!(order(&root), vec![(2, false)]);

    // Release outside bounds reaches slider; slider returns PointerCapture::None -> lease released,
    // hover immediately clears, and cursor immediately resets to Default before any next Moved.
    root.log.lock().unwrap().clear();
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_click_event(-50.0, 5.0, PhysicalMouseButton::Left, ElementState::Released(1)),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(2, false)]);
    assert!(
        notes
            .lock()
            .unwrap()
            .contains(&(2, WidgetEvent::HoverChanged(PointerPresence::None)))
    );
    assert_eq!(services.cursor_icon(), CursorIcon::Default);

    // Re-acquire Exclusive capture on slider, then release directly over `other` (25, 5):
    // hover and cursor switch immediately to `other` on the Released event itself.
    let _ = input::input(
        &mut tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);
    root.log.lock().unwrap().clear();
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_click_event(25.0, 5.0, PhysicalMouseButton::Left, ElementState::Released(1)),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(2, false)]);
    let release_notes = notes.lock().unwrap().clone();
    assert!(release_notes.contains(&(2, WidgetEvent::HoverChanged(PointerPresence::None))));
    assert!(release_notes.contains(&(3, WidgetEvent::HoverChanged(PointerPresence::Direct))));
    assert_eq!(services.cursor_icon(), CursorIcon::Text);

    // Subsequent move over `other` runs normal hit-test with no redundant hover transition.
    root.log.lock().unwrap().clear();
    notes.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(25.0, 5.0), env, &mut services);
    assert_eq!(
        order(&root),
        vec![(1, true), (3, true), (3, false), (1, false)]
    );
    assert!(notes.lock().unwrap().is_empty());
    assert_eq!(services.cursor_icon(), CursorIcon::Text);
}

#[test]
fn exclusive_capture_steals_from_shared_with_capture_lost_and_deepest_wins() {
    let log = Arc::default();
    let notes = Arc::default();

    let shared_holder = InputView::node(2, &log, vec![])
        .with_notifications(&notes)
        .with_bounds(10.0, 10.0)
        .with_on_input(|_| InputResult {
            capture: PointerCapture::Shared,
            ..InputResult::default()
        });

    let deep_child = InputView::node(4, &log, vec![])
        .with_notifications(&notes)
        .with_bounds(10.0, 10.0)
        .with_on_input(|_| InputResult {
            capture: PointerCapture::Exclusive,
            ..InputResult::default()
        });
    let parent = InputView::node(3, &log, vec![deep_child])
        .with_notifications(&notes)
        .with_bounds(10.0, 10.0)
        .with_offset(20.0, 0.0)
        .with_on_input(|_| InputResult {
            capture: PointerCapture::Exclusive,
            ..InputResult::default()
        });
    let root = InputView::node(1, &log, vec![shared_holder, parent])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Acquire Shared capture on key 2.
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);

    // Now move onto key 4 (child of key 3); both 4 and 3 return Exclusive (with Continue).
    // Deepest (4) wins, and key 2 receives CaptureLost.
    notes.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(25.0, 5.0), env, &mut services);
    assert!(
        notes
            .lock()
            .unwrap()
            .contains(&(2, WidgetEvent::CaptureLost))
    );

    // Subsequent event goes exclusively to key 4 (deepest winner).
    root.log.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    assert_eq!(order(&root), vec![(4, false)]);
}

#[test]
fn shared_capture_deduplicates_normal_delivery_allows_hover_orders_multiple_and_survives_scroll() {
    let log = Arc::default();
    let notes = Arc::default();

    let mut cap_a = InputView::node(2, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Move)
        .with_bounds(10.0, 10.0)
        .with_on_input(|_| InputResult {
            propagation: InputPropagation::Stop,
            capture: PointerCapture::Shared,
            ..InputResult::default()
        });
    cap_a.z_index = Some(1);

    let mut cap_b = InputView::node(3, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Grab)
        .with_bounds(10.0, 10.0)
        .with_offset(20.0, 0.0)
        .with_on_input(|_| InputResult {
            propagation: InputPropagation::Stop,
            capture: PointerCapture::Shared,
            ..InputResult::default()
        });
    cap_b.z_index = Some(5);

    let drop_target = InputView::node(4, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Pointer)
        .with_bounds(10.0, 10.0)
        .with_offset(40.0, 0.0);

    let root = InputView::node(1, &log, vec![cap_a, cap_b, drop_target])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Acquire Shared capture on cap_a (z=1) and cap_b (z=5).
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    let _ = input::input(&mut tree, &mouse_event(25.0, 5.0), env, &mut services);

    // Move over cap_a itself (5, 5): cap_a receives normal path ONCE (zero duplicate input calls!),
    // while undelivered cap_b receives direct input().
    root.log.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    let input_calls_a = root
        .log
        .lock()
        .unwrap()
        .iter()
        .filter(|d| d.key == 2 && !d.preview)
        .count();
    assert_eq!(input_calls_a, 1, "Shared capture must not receive duplicate input()");
    assert_eq!(order(&root), vec![(1, true), (2, true), (2, false), (3, false)]);

    // Move over drop_target (45, 5): drop_target gets hover + normal dispatch + Pointer cursor,
    // AND both cap_b (z=5) then cap_a (z=1) receive direct input in reverse z-order
    // even though cap_b returns Stop (Stop is a no-op in direct delivery).
    root.log.lock().unwrap().clear();
    notes.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(45.0, 5.0), env, &mut services);
    assert_eq!(
        order(&root),
        vec![(1, true), (4, true), (4, false), (1, false), (3, false), (2, false)]
    );
    assert!(
        notes
            .lock()
            .unwrap()
            .contains(&(4, WidgetEvent::HoverChanged(PointerPresence::Direct)))
    );
    assert_eq!(services.cursor_icon(), CursorIcon::Pointer);

    // Move over empty area (100, 100): cursor falls back to frontmost Shared capture (cap_b, z=5 -> Grab).
    let _ = input::input(&mut tree, &mouse_event(100.0, 100.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Grab);

    // Scroll over drop_target does NOT drop Shared leases.
    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_scroll_event(45.0, 5.0, [0.0, 12.0]),
        env,
        &mut services,
    );
    assert_eq!(
        order(&root),
        vec![(1, true), (4, true), (4, false), (1, false)]
    );
    root.log.lock().unwrap().clear();
    let _ = input::input(&mut tree, &mouse_event(100.0, 100.0), env, &mut services);
    assert_eq!(order(&root), vec![(3, false), (2, false)]);
}

#[test]
fn capture_lifecycle_handles_exiting_removal_type_replacement_and_focus_loss() {
    let log = Arc::default();
    let notes = Arc::default();

    let mut exiting_cap = InputView::node(2, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Grabbing)
        .with_bounds(10.0, 10.0)
        .with_on_input(|_| InputResult {
            capture: PointerCapture::Exclusive,
            ..InputResult::default()
        });
    exiting_cap.retain_on_exit = true;

    let mut view = InputView::node(1, &log, vec![exiting_cap])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&view);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Acquire Exclusive capture on key 2.
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);

    // Omit key 2 -> becomes Exiting; sync_input_state fires CaptureLost + HoverChanged(None) and resets cursor.
    view.children.clear();
    tree.update(&view, env, &mut services);
    notes.lock().unwrap().clear();
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    let events = notes.lock().unwrap().clone();
    assert!(events.contains(&(2, WidgetEvent::CaptureLost)));
    assert!(events.contains(&(2, WidgetEvent::HoverChanged(PointerPresence::None))));
    assert_eq!(services.cursor_icon(), CursorIcon::Default);

    // Test silent drop on type replacement (old NodeId invalidated via generation bump).
    struct AltView(Arc<Mutex<Vec<WidgetEvent>>>);
    struct AltWidget(Arc<Mutex<Vec<WidgetEvent>>>);
    impl View for AltView {
        type ChildData = ();
        fn key(&self) -> Option<u64> {
            Some(99)
        }
        fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            AltWidget(Arc::clone(&self.0))
        }
    }
    impl Widget for AltWidget {
        type V = AltView;
        fn update<'a>(&mut self, _: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
            UpdateResult::empty()
        }
        fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> UpdateResult {
            self.0.lock().unwrap().push(event);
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

    let mut services = Services::new();
    let mut replace_tree = Tree::new();
    let cap_root = InputView::node(99, &log, vec![])
        .with_notifications(&notes)
        .with_on_input(|_| InputResult {
            capture: PointerCapture::Exclusive,
            ..InputResult::default()
        });
    replace_tree.update(&cap_root, env, &mut services);
    layout::layout(&mut replace_tree, bounds(), env, &mut services);
    let _ = input::input(&mut replace_tree, &mouse_event(5.0, 5.0), env, &mut services);

    // Replace root type at the same key (same arena slot, generation + 1).
    let alt_notes = Arc::default();
    replace_tree.update(&AltView(Arc::clone(&alt_notes)), env, &mut services);
    layout::layout(&mut replace_tree, bounds(), env, &mut services);
    let _ = input::sync_input_state(&mut replace_tree, env, &mut services);
    // Replacement widget must NEVER receive CaptureLost or HoverChanged(None) meant for the old widget.
    assert!(alt_notes.lock().unwrap().is_empty());

    // Test WindowEvent::Focus(false) via standalone window_focus_lost:
    // forcibly releases captures, clears active/hover, and resets cursor to Default.
    let mut services = Services::new();
    let focus_notes = Arc::default();
    let focus_widget = InputView::node(10, &log, vec![])
        .with_notifications(&focus_notes)
        .with_cursor(CursorIcon::Grabbing)
        .with_on_input(|_| InputResult {
            capture: PointerCapture::Exclusive,
            ..InputResult::default()
        });
    let mut focus_tree = ready(&focus_widget);
    let _ = input::input(
        &mut focus_tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);

    focus_notes.lock().unwrap().clear();
    let _ = input::window_focus_lost(&mut focus_tree, env, &mut services);
    let lost_events = focus_notes.lock().unwrap().clone();
    assert!(lost_events.contains(&(10, WidgetEvent::CaptureLost)));
    assert!(lost_events.contains(&(10, WidgetEvent::ActiveChanged(PointerPresence::None))));
    assert!(lost_events.contains(&(10, WidgetEvent::HoverChanged(PointerPresence::None))));
    assert_eq!(services.cursor_icon(), CursorIcon::Default);
}

#[test]
fn sync_input_state_updates_hover_and_cursor_when_widget_moves_under_stationary_pointer() {
    let log = Arc::default();
    let notes = Arc::default();
    let moving = InputView::node(2, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Pointer)
        .with_bounds(10.0, 10.0)
        .with_offset(50.0, 0.0);
    let mut root = InputView::node(1, &log, vec![moving])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Pointer rests at (5, 5) over empty space.
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    assert!(notes.lock().unwrap().is_empty());
    assert_eq!(services.cursor_icon(), CursorIcon::Default);

    // Widget moves under the stationary pointer -> sync_input_state hovers it and sets Pointer cursor.
    root.children[0].placement.affine = translation(0.0, 0.0, 0.0);
    tree.update(&root, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![
            (1, WidgetEvent::HoverChanged(PointerPresence::Descendant)),
            (2, WidgetEvent::HoverChanged(PointerPresence::Direct)),
        ]
    );
    assert_eq!(services.cursor_icon(), CursorIcon::Pointer);

    // Widget moves away -> sync_input_state clears hover and resets cursor to Default.
    notes.lock().unwrap().clear();
    root.children[0].placement.affine = translation(50.0, 0.0, 0.0);
    tree.update(&root, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![
            (2, WidgetEvent::HoverChanged(PointerPresence::None)),
            (1, WidgetEvent::HoverChanged(PointerPresence::None)),
        ]
    );
    assert_eq!(services.cursor_icon(), CursorIcon::Default);
}

#[test]
fn left_during_exclusive_capture_then_exit_clears_ancestor_hover_without_spurious_direct() {
    let log = Arc::default();
    let notes = Arc::default();
    let mut child = InputView::node(3, &log, vec![])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Grabbing)
        .with_bounds(10.0, 10.0)
        .with_on_input(|_| InputResult {
            capture: PointerCapture::Exclusive,
            ..InputResult::default()
        });
    child.retain_on_exit = true;
    let parent = InputView::node(2, &log, vec![child])
        .with_notifications(&notes)
        .with_cursor(CursorIcon::Pointer)
        .with_bounds(10.0, 10.0);
    let mut root = InputView::node(1, &log, vec![parent])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Hover and acquire Exclusive capture on child (3).
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);

    // Pointer leaves window while child holds Exclusive capture.
    let _ = input::input(&mut tree, &mouse_left_event(5.0, 5.0), env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);

    // Child becomes Exiting; sync_input_state releases capture and clears hover across all ancestors
    // (parent must go Descendant -> None, NEVER spurious Direct while pointer is outside).
    root.children[0].children.clear();
    tree.update(&root, env, &mut services);
    notes.lock().unwrap().clear();
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    let events = notes.lock().unwrap().clone();
    assert!(events.contains(&(3, WidgetEvent::CaptureLost)));
    assert!(events.contains(&(3, WidgetEvent::HoverChanged(PointerPresence::None))));
    assert!(events.contains(&(2, WidgetEvent::HoverChanged(PointerPresence::None))));
    assert!(events.contains(&(1, WidgetEvent::HoverChanged(PointerPresence::None))));
    assert!(!events.contains(&(2, WidgetEvent::HoverChanged(PointerPresence::Direct))));
    assert_eq!(services.cursor_icon(), CursorIcon::Default);
}

#[test]
fn focus_policy_and_presence_invariants() {
    assert_eq!(FocusPolicy::default(), FocusPolicy::NONE);
    assert!(!FocusPolicy::NONE.is_focusable());
    assert!(!FocusPolicy::NONE.is_tab_stop());

    assert!(FocusPolicy::FOCUSABLE.is_focusable());
    assert!(!FocusPolicy::FOCUSABLE.is_tab_stop());

    assert!(FocusPolicy::TAB_STOP.is_focusable());
    assert!(FocusPolicy::TAB_STOP.is_tab_stop());

    // Invariant: tab_stop implies focusable.
    let enforced = FocusPolicy::new(false, true);
    assert!(enforced.is_focusable());
    assert!(enforced.is_tab_stop());
    assert_eq!(enforced, FocusPolicy::TAB_STOP);

    assert!(!FocusPresence::None.is_within());
    assert!(!FocusPresence::None.is_direct());
    assert!(FocusPresence::Descendant.is_within());
    assert!(!FocusPresence::Descendant.is_direct());
    assert!(FocusPresence::Direct.is_within());
    assert!(FocusPresence::Direct.is_direct());
}

#[test]
fn pointer_primary_press_auto_focuses_deepest_focusable_and_clears_on_miss() {
    let log = Arc::default();
    let notes = Arc::default();

    let non_focus_child = InputView::node(4, &log, vec![])
        .with_notifications(&notes)
        .with_bounds(4.0, 4.0)
        .with_offset(0.0, 0.0);
    let focus_child = InputView::node(5, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&notes)
        .with_bounds(4.0, 4.0)
        .with_offset(5.0, 0.0);
    let focus_parent = InputView::node(2, &log, vec![non_focus_child, focus_child])
        .with_focus_policy(FocusPolicy::FOCUSABLE)
        .with_notifications(&notes)
        .with_bounds(15.0, 10.0);
    let plain_sibling = InputView::node(3, &log, vec![])
        .with_notifications(&notes)
        .with_bounds(10.0, 10.0)
        .with_offset(20.0, 0.0);
    let root = InputView::node(1, &log, vec![focus_parent, plain_sibling])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Primary press on non_focus_child (4) walks up to focus_parent (2).
    let _ = input::input(
        &mut tree,
        &mouse_click_event(2.0, 2.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    let focus_events: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        focus_events,
        vec![
            (
                1,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Descendant,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Direct,
                    reason: FocusReason::Pointer,
                }
            ),
        ]
    );

    // Primary press on focus_child (5) moves focus Direct -> Descendant on parent (2) and None -> Direct on child (5).
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_click_event(7.0, 2.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    let focus_events: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        focus_events,
        vec![
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Descendant,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                5,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Direct,
                    reason: FocusReason::Pointer,
                }
            ),
        ]
    );

    // Secondary press on plain_sibling does NOT clear focus.
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_click_event(25.0, 5.0, PhysicalMouseButton::Right, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    assert!(
        !notes
            .lock()
            .unwrap()
            .iter()
            .any(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
    );

    // Primary press on non-focusable plain_sibling clears focus (clear_on_miss).
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &mouse_click_event(25.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    let focus_events: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        focus_events,
        vec![
            (
                5,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                1,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Pointer,
                }
            ),
        ]
    );
}

#[test]
fn context_focus_requests_work_in_input_poll_update_and_are_noop_in_layout_render() {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PhaseCall {
        BuildRequest,
        UpdateRequest,
        UpdateRelease,
        PollRequest,
        LayoutRequest,
        RenderRequest,
    }

    #[derive(Clone)]
    struct ReqView {
        key: u64,
        phase: PhaseCall,
        notes: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
    }
    struct ReqWidget {
        view: ReqView,
    }
    impl View for ReqView {
        type ChildData = ();
        fn key(&self) -> Option<u64> {
            Some(self.key)
        }
        fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            if self.phase == PhaseCall::BuildRequest {
                ctx.context().request_focus();
            }
            ReqWidget { view: self.clone() }
        }
    }
    impl Widget for ReqWidget {
        type V = ReqView;
        fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
            self.view = view.clone();
            match self.view.phase {
                PhaseCall::UpdateRequest => ctx.context().request_focus(),
                PhaseCall::UpdateRelease => ctx.context().release_focus(),
                _ => {}
            }
            UpdateResult::LAYOUT | UpdateResult::RENDER
        }
        fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> Lifecycle {
            if self.view.phase == PhaseCall::PollRequest {
                ctx.request_focus();
            }
            info.phase.default_lifecycle()
        }
        fn focus_policy(&self) -> FocusPolicy {
            FocusPolicy::FOCUSABLE
        }
        fn hit_policy(&self) -> HitPolicy {
            HitPolicy::OPAQUE
        }
        fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> UpdateResult {
            self.view
                .notes
                .lock()
                .unwrap()
                .push((self.view.key, event));
            UpdateResult::empty()
        }
        fn measure(&self, _: Constraints, _: Children<'_>, ctx: &mut Context) -> Measured {
            if self.view.phase == PhaseCall::LayoutRequest {
                ctx.request_focus();
            }
            Measured::exact(bounds())
        }
        fn layout(&self, _: Bounds, _: Children<'_>, ctx: &mut Context) {
            if self.view.phase == PhaseCall::LayoutRequest {
                ctx.request_focus();
            }
        }
        fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
            if self.view.phase == PhaseCall::RenderRequest {
                ctx.request_focus();
            }
            Draw::default()
        }
    }

    let notes = Arc::default();
    let mut view = ReqView {
        key: 1,
        phase: PhaseCall::LayoutRequest,
        notes: Arc::clone(&notes),
    };
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Calling request_focus on initial mount (View::build) takes effect on sync_input_state.
    let build_notes = Arc::default();
    let mut build_tree = Tree::new();
    let mut build_services = Services::new();
    build_tree.update(
        &ReqView {
            key: 7,
            phase: PhaseCall::BuildRequest,
            notes: Arc::clone(&build_notes),
        },
        env,
        &mut build_services,
    );
    let _ = input::sync_input_state(&mut build_tree, env, &mut build_services);
    assert_eq!(
        *build_notes.lock().unwrap(),
        vec![(
            7,
            WidgetEvent::FocusChanged {
                presence: FocusPresence::Direct,
                reason: FocusReason::Programmatic,
            }
        )]
    );

    // Calling request_focus in measure/layout/render must be a no-op.
    tree.update(&view, env, &mut services);
    let root = tree.root().unwrap();
    measure_test(&mut tree, root, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert!(notes.lock().unwrap().is_empty());

    view.phase = PhaseCall::RenderRequest;
    tree.update(&view, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert!(notes.lock().unwrap().is_empty());

    // Calling request_focus in update takes effect on sync_input_state with Programmatic reason.
    view.phase = PhaseCall::UpdateRequest;
    tree.update(&view, env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![(
            1,
            WidgetEvent::FocusChanged {
                presence: FocusPresence::Direct,
                reason: FocusReason::Programmatic,
            }
        )]
    );

    // Calling release_focus in update releases focus.
    notes.lock().unwrap().clear();
    view.phase = PhaseCall::UpdateRelease;
    tree.update(&view, env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![(
            1,
            WidgetEvent::FocusChanged {
                presence: FocusPresence::None,
                reason: FocusReason::Programmatic,
            }
        )]
    );

    // Calling request_focus in poll takes effect on sync_input_state.
    notes.lock().unwrap().clear();
    view.phase = PhaseCall::PollRequest;
    tree.update(&view, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert_eq!(
        *notes.lock().unwrap(),
        vec![(
            1,
            WidgetEvent::FocusChanged {
                presence: FocusPresence::Direct,
                reason: FocusReason::Programmatic,
            }
        )]
    );

    // Calling release_focus inside input() overrides pointer auto-focus on the same click.
    let log = Arc::default();
    let click_notes = Arc::default();
    let auto_blur = InputView::node(2, &log, vec![])
        .with_focus_policy(FocusPolicy::FOCUSABLE)
        .with_notifications(&click_notes)
        .with_on_input_ctx(|_, ctx| {
            ctx.release_focus();
            InputResult::default()
        });
    let mut click_tree = ready(&auto_blur);
    let mut click_services = Services::new();
    let _ = input::input(
        &mut click_tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut click_services,
    );
    let focus_events: Vec<_> = click_notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        focus_events,
        vec![
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Direct,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Programmatic,
                }
            ),
        ]
    );
}

#[test]
fn focus_falls_back_to_parent_on_exit_removal_or_replacement_and_survives_ancestor_replacement() {
    let log = Arc::default();
    let notes = Arc::default();

    let mut leaf = InputView::node(3, &log, vec![])
        .with_focus_policy(FocusPolicy::FOCUSABLE)
        .with_notifications(&notes);
    leaf.retain_on_exit = true;
    let parent = InputView::node(2, &log, vec![leaf])
        .with_focus_policy(FocusPolicy::FOCUSABLE)
        .with_notifications(&notes);
    let mut root = InputView::node(1, &log, vec![parent])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Focus leaf (3).
    let _ = input::input(
        &mut tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );

    // Omit leaf -> leaf becomes Exiting; sync_input_state falls back to focusable parent (2).
    root.children[0].children.clear();
    tree.update(&root, env, &mut services);
    notes.lock().unwrap().clear();
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    let focus_events: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        focus_events,
        vec![
            (
                3,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Programmatic,
                }
            ),
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Direct,
                    reason: FocusReason::Programmatic,
                }
            ),
        ]
    );

    // Now test surviving focused leaf when its ancestor is type-replaced.
    struct WrapperA {
        child: InputView,
        notes: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
    }
    struct WrapperAWidget {
        notes: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
    }
    impl View for WrapperA {
        type ChildData = ();
        fn key(&self) -> Option<u64> {
            Some(10)
        }
        fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            ctx.child(&self.child);
            WrapperAWidget {
                notes: Arc::clone(&self.notes),
            }
        }
    }
    impl Widget for WrapperAWidget {
        type V = WrapperA;
        fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
            ctx.child(&view.child);
            UpdateResult::empty()
        }
        fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> UpdateResult {
            self.notes.lock().unwrap().push((10, event));
            UpdateResult::empty()
        }
        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }
        fn layout(&self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) {
            children.for_each(|_, mut c| c.layout(position(Matrix4::identity()), ctx));
        }
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    struct WrapperB {
        child: InputView,
        notes: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
    }
    struct WrapperBWidget {
        notes: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
    }
    impl View for WrapperB {
        type ChildData = ();
        fn key(&self) -> Option<u64> {
            Some(10)
        }
        fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
            ctx.child(&self.child);
            WrapperBWidget {
                notes: Arc::clone(&self.notes),
            }
        }
    }
    impl Widget for WrapperBWidget {
        type V = WrapperB;
        fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
            ctx.child(&view.child);
            UpdateResult::empty()
        }
        fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> UpdateResult {
            self.notes.lock().unwrap().push((20, event));
            UpdateResult::empty()
        }
        fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }
        fn layout(&self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) {
            children.for_each(|_, mut c| c.layout(position(Matrix4::identity()), ctx));
        }
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }

    let anc_notes = Arc::default();
    let surviving_leaf = InputView::node(30, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&anc_notes);
    let mut anc_tree = Tree::new();
    let mut anc_services = Services::new();
    anc_tree.update(
        &WrapperA {
            child: surviving_leaf.clone(),
            notes: Arc::clone(&anc_notes),
        },
        env,
        &mut anc_services,
    );
    layout::layout(&mut anc_tree, bounds(), env, &mut anc_services);
    let _ = input::input(
        &mut anc_tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut anc_services,
    );

    // Type-replace root WrapperA -> WrapperB; surviving_leaf keeps its NodeId and focus!
    anc_notes.lock().unwrap().clear();
    anc_tree.update(
        &WrapperB {
            child: surviving_leaf,
            notes: Arc::clone(&anc_notes),
        },
        env,
        &mut anc_services,
    );
    layout::layout(&mut anc_tree, bounds(), env, &mut anc_services);
    let _ = input::sync_input_state(&mut anc_tree, env, &mut anc_services);
    let anc_focus: Vec<_> = anc_notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    // Leaf (30) stays Direct without interruption; new ancestor WrapperB (20) receives Descendant.
    assert_eq!(
        anc_focus,
        vec![(
            20,
            WidgetEvent::FocusChanged {
                presence: FocusPresence::Descendant,
                reason: FocusReason::Pointer,
            }
        )]
    );
}

#[test]
fn window_focus_lost_and_gained_retains_and_restores_logical_focus_with_fallback() {
    let log = Arc::default();
    let notes = Arc::default();
    let leaf = InputView::node(3, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&notes);
    let parent = InputView::node(2, &log, vec![leaf])
        .with_focus_policy(FocusPolicy::FOCUSABLE)
        .with_notifications(&notes);
    let mut root = InputView::node(1, &log, vec![parent])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Focus leaf via Pointer.
    let _ = input::input(
        &mut tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );

    // Window loses focus -> active focus_path notifies None (reason: Programmatic).
    notes.lock().unwrap().clear();
    let _ = input::window_focus_lost(&mut tree, env, &mut services);
    let lost_focus: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        lost_focus,
        vec![
            (
                3,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Programmatic,
                }
            ),
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Programmatic,
                }
            ),
            (
                1,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason: FocusReason::Programmatic,
                }
            ),
        ]
    );

    // Window regains focus -> restores leaf with preserved FocusReason::Pointer!
    notes.lock().unwrap().clear();
    let _ = input::window_focus_gained(&mut tree, env, &mut services);
    let gained_focus: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        gained_focus,
        vec![
            (
                1,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Descendant,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Descendant,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                3,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Direct,
                    reason: FocusReason::Pointer,
                }
            ),
        ]
    );

    // Lose focus again, remove leaf while unfocused, then regain focus -> falls back to parent (2).
    let _ = input::window_focus_lost(&mut tree, env, &mut services);
    root.children[0].children.clear();
    tree.update(&root, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    notes.lock().unwrap().clear();
    let _ = input::window_focus_gained(&mut tree, env, &mut services);
    let restored_fallback: Vec<_> = notes
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e, WidgetEvent::FocusChanged { .. }))
        .copied()
        .collect();
    assert_eq!(
        restored_fallback,
        vec![
            (
                1,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Descendant,
                    reason: FocusReason::Pointer,
                }
            ),
            (
                2,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Direct,
                    reason: FocusReason::Pointer,
                }
            ),
        ]
    );
}

fn key_event(logical_key: Key, state: ElementState, modifiers: Modifiers) -> DeviceEvent {
    let physical_key = match &logical_key {
        Key::Named(NamedKey::Tab) => Code::Tab,
        Key::Named(NamedKey::Enter) => Code::Enter,
        _ => Code::KeyA,
    };
    let mut machine = DeviceEventState::default();
    if !modifiers.is_empty() {
        let _ = machine.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            modifiers,
        )));
    }
    machine
        .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key,
            logical_key,
            text: None,
            location: Location::Standard,
            state,
            repeat: false,
            snapshot: KeyboardState::default(),
        })))
        .unwrap()
}

fn ime_device_event(ime: ImeEvent) -> DeviceEvent {
    DeviceEventState::default()
        .process(DeviceEvent::stateless(DeviceEventData::Ime(ime)))
        .unwrap()
}

#[test]
fn keyboard_and_modifiers_dispatch_along_focus_path_and_fallback_to_root_when_unfocused() {
    let log = Arc::default();
    let leaf = InputView::node(3, &log, vec![]).with_focus_policy(FocusPolicy::TAB_STOP);
    let parent = InputView::node(2, &log, vec![leaf]).with_policy(HitPolicy::PASSTHROUGH);
    let root = InputView::node(1, &log, vec![parent]).with_policy(HitPolicy::PASSTHROUGH);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Nothing focused yet -> KeyDown, KeyUp, and ModifiersChanged dispatch to [root].
    let _ = input::input(
        &mut tree,
        &key_event(Key::Character("a".into()), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(1, true), (1, false)]);

    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &DeviceEvent::stateless(DeviceEventData::ModifiersChanged(Modifiers::SHIFT)),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(1, true), (1, false)]);

    // Click leaf (3) to focus it -> keyboard & modifiers dispatch root -> parent -> leaf -> parent -> root.
    let _ = input::input(
        &mut tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &key_event(Key::Character("b".into()), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(
        order(&root),
        vec![(1, true), (2, true), (3, true), (3, false), (2, false), (1, false)]
    );

    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &key_event(Key::Character("b".into()), ElementState::Released(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(
        order(&root),
        vec![(1, true), (2, true), (3, true), (3, false), (2, false), (1, false)]
    );

    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &DeviceEvent::stateless(DeviceEventData::ModifiersChanged(Modifiers::CONTROL)),
        env,
        &mut services,
    );
    assert_eq!(
        order(&root),
        vec![(1, true), (2, true), (3, true), (3, false), (2, false), (1, false)]
    );
}

#[test]
fn tab_navigation_is_widget_first_cycles_in_declaration_order_skips_focusable_only_and_ignores_modified_tab()
{
    let log = Arc::default();
    let notes = Arc::default();

    // Key 2 is TAB_STOP (declared first), key 3 is FOCUSABLE only (skipped by Tab),
    // key 4 is TAB_STOP that consumes Tab (Stop), key 5 is TAB_STOP (declared last).
    let mut tab_a = InputView::node(2, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&notes);
    tab_a.z_index = Some(10); // High z-index must NOT alter declaration-order Tab traversal.

    let focusable_only = InputView::node(3, &log, vec![])
        .with_focus_policy(FocusPolicy::FOCUSABLE)
        .with_notifications(&notes);

    let tab_consumer = InputView::node(4, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&notes)
        .with_on_input(|ev| {
            let is_plain_tab = matches!(
                ev.event(),
                DeviceEventData::Keyboard(k)
                    if matches!(k.state, ElementState::Pressed(_))
                        && k.logical_key == Key::Named(NamedKey::Tab)
                        && !k.shift_held()
            );
            InputResult {
                propagation: if is_plain_tab {
                    InputPropagation::Stop
                } else {
                    InputPropagation::Continue
                },
                ..InputResult::default()
            }
        });

    let tab_b = InputView::node(5, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&notes);

    let root = InputView::node(1, &log, vec![tab_a, focusable_only, tab_consumer, tab_b])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    let take_direct_focus = |notes: &Arc<Mutex<Vec<(u64, WidgetEvent)>>>| -> Vec<(u64, FocusReason)> {
        let mut locked = notes.lock().unwrap();
        let res = locked
            .iter()
            .filter_map(|&(key, ev)| match ev {
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::Direct,
                    reason,
                } => Some((key, reason)),
                _ => None,
            })
            .collect();
        locked.clear();
        res
    };

    // Ctrl+Tab, Alt+Tab, and Meta+Tab must NOT trigger Tab focus traversal.
    for mods in [Modifiers::CONTROL, Modifiers::ALT, Modifiers::META] {
        let _ = input::input(
            &mut tree,
            &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), mods),
            env,
            &mut services,
        );
        assert!(take_direct_focus(&notes).is_empty(), "modified Tab {mods:?} must not traverse");
    }

    // Empty focus + Shift+Tab focuses the LAST tab stop (key 5).
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::SHIFT),
        env,
        &mut services,
    );
    assert_eq!(take_direct_focus(&notes), vec![(5, FocusReason::Keyboard)]);

    // Forward Tab from last (5) wraps around to first (2), skipping nothing.
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(take_direct_focus(&notes), vec![(2, FocusReason::Keyboard)]);

    // Forward Tab from key 2 skips key 3 (FOCUSABLE only) and lands on key 4.
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(take_direct_focus(&notes), vec![(4, FocusReason::Keyboard)]);

    // Plain Tab on key 4 is consumed (InputPropagation::Stop -> literal '\t'), so focus stays on key 4!
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert!(take_direct_focus(&notes).is_empty());

    // Shift+Tab on key 4 returns Continue, moving backward to key 2 (skipping key 3).
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::SHIFT),
        env,
        &mut services,
    );
    assert_eq!(take_direct_focus(&notes), vec![(2, FocusReason::Keyboard)]);
}

#[test]
fn ime_routes_directly_without_bubbling_and_composition_suppresses_keydown_and_tab_only() {
    let log = Arc::default();
    let notes = Arc::default();

    let field_a = InputView::node(2, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&notes)
        .with_bounds(10.0, 10.0);
    let field_b = InputView::node(3, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_notifications(&notes)
        .with_bounds(10.0, 10.0)
        .with_offset(20.0, 0.0);
    let root = InputView::node(1, &log, vec![field_a, field_b])
        .with_policy(HitPolicy::PASSTHROUGH)
        .with_notifications(&notes);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // IME when unfocused is ignored.
    let _ = input::input(
        &mut tree,
        &ime_device_event(ImeEvent::Preedit {
            text: "a".into(),
            cursor: Some((0, 1)),
        }),
        env,
        &mut services,
    );
    assert!(order(&root).is_empty());

    // Focus field_a (2).
    let _ = input::input(
        &mut tree,
        &mouse_click_event(5.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );

    // Non-empty Preedit delivers directly to field_a's input() ONLY (no preview, no root bubble)
    // and sets is_composing = true.
    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &ime_device_event(ImeEvent::Preedit {
            text: "にほん".into(),
            cursor: Some((0, 9)),
        }),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(2, false)]);

    // While composing: KeyDown (Pressed & LongPressed, including Tab) is suppressed and does NOT move focus.
    root.log.lock().unwrap().clear();
    notes.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Enter), ElementState::LongPressed(1), Modifiers::empty()),
        env,
        &mut services,
    );
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert!(order(&root).is_empty());
    assert!(notes.lock().unwrap().is_empty());

    // While composing: KeyUp and ModifiersChanged ARE still delivered.
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Enter), ElementState::Released(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(1, true), (2, true), (2, false), (1, false)]);

    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &DeviceEvent::stateless(DeviceEventData::ModifiersChanged(Modifiers::SHIFT)),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(1, true), (2, true), (2, false), (1, false)]);

    // Commit ends composition -> KeyDown resumes immediately!
    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &ime_device_event(ImeEvent::Commit { text: "日本".into() }),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(2, false)]);

    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &key_event(Key::Character("x".into()), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(1, true), (2, true), (2, false), (1, false)]);

    // Start composing again, then cancel via empty Preedit -> KeyDown resumes.
    let _ = input::input(
        &mut tree,
        &ime_device_event(ImeEvent::Preedit {
            text: "a".into(),
            cursor: None,
        }),
        env,
        &mut services,
    );
    let _ = input::input(
        &mut tree,
        &ime_device_event(ImeEvent::Preedit {
            text: String::new(),
            cursor: None,
        }),
        env,
        &mut services,
    );
    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &key_event(Key::Character("y".into()), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(1, true), (2, true), (2, false), (1, false)]);

    // Start composing on field_a, then click field_b (focus change resets is_composing = false)
    // -> KeyDown immediately reaches field_b.
    let _ = input::input(
        &mut tree,
        &ime_device_event(ImeEvent::Preedit {
            text: "z".into(),
            cursor: None,
        }),
        env,
        &mut services,
    );
    let _ = input::input(
        &mut tree,
        &mouse_click_event(25.0, 5.0, PhysicalMouseButton::Left, ElementState::Pressed(1)),
        env,
        &mut services,
    );
    root.log.lock().unwrap().clear();
    let _ = input::input(
        &mut tree,
        &key_event(Key::Character("k".into()), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert_eq!(order(&root), vec![(1, true), (3, true), (3, false), (1, false)]);
}

#[test]
fn declarative_ime_follows_focused_widget_window_focus_and_transforms_local_area() {
    let log = Arc::default();

    // IME field at child-local offset (5, 10) inside scaled & translated parent:
    // parent affine = translate(100, 50) * scale(2, 3)
    // child affine = translate(5, 10)
    // local cursor_area = pos [4, 2], size [10, 6]
    // -> in parent coords: [9, 12]..[19, 18]
    // -> in window-logical coords: [100 + 2*9, 50 + 3*12]..[100 + 2*19, 50 + 3*18]
    //                            = [118, 86]..[138, 104] => pos [118, 86], size [20, 18].
    let ime_field = InputView::node(3, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_ime(ImeConfig {
            cursor_area: Some(ImeCursorArea {
                position: [4.0, 2.0],
                size: [10.0, 6.0],
            }),
        })
        .with_bounds(20.0, 20.0)
        .with_offset(5.0, 10.0);

    let mut scaled_parent = InputView::node(2, &log, vec![ime_field])
        .with_policy(HitPolicy::PASSTHROUGH);
    scaled_parent.placement.affine =
        translation(100.0, 50.0, 0.0) * Matrix4::new_nonuniform_scaling(&Vector3::new(2.0, 3.0, 1.0));

    let ime_no_area = InputView::node(4, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_ime(ImeConfig { cursor_area: None })
        .with_bounds(10.0, 10.0)
        .with_offset(0.0, 0.0);

    let non_ime = InputView::node(5, &log, vec![])
        .with_focus_policy(FocusPolicy::TAB_STOP)
        .with_bounds(10.0, 10.0)
        .with_offset(20.0, 0.0);

    let root = InputView::node(1, &log, vec![scaled_parent, ime_no_area, non_ime])
        .with_policy(HitPolicy::PASSTHROUGH);

    let mut tree = ready(&root);
    let mut services = Services::new();
    let env = FrameEnv::default();

    // Unfocused initially -> IME disabled.
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    assert!(!services.is_ime_allowed());
    assert_eq!(services.ime_cursor_area(), None);

    // Tab focuses first TAB_STOP (ime_field, key 3) -> IME enabled with transformed logical AABB.
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert!(services.is_ime_allowed());
    assert_eq!(
        services.ime_cursor_area(),
        Some(([118.0, 86.0], [20.0, 18.0]))
    );
    // Verify DPI physical scaling in PlatformState (2x DPI => physical [236, 172], [40, 36]).
    assert_eq!(
        services.platform_mut().take_ime_cursor_area_push(true, 2.0),
        Some(([236.0, 172.0], [40.0, 36.0]))
    );

    // Window focus loss disables IME and clears cursor area; regain restores both!
    let _ = input::window_focus_lost(&mut tree, env, &mut services);
    assert!(!services.is_ime_allowed());
    assert_eq!(services.ime_cursor_area(), None);

    let _ = input::window_focus_gained(&mut tree, env, &mut services);
    assert!(services.is_ime_allowed());
    assert_eq!(
        services.ime_cursor_area(),
        Some(([118.0, 86.0], [20.0, 18.0]))
    );

    // Tab to ime_no_area (key 4) -> IME stays enabled, cursor_area cleared to None.
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert!(services.is_ime_allowed());
    assert_eq!(services.ime_cursor_area(), None);

    // Tab to non_ime (key 5) -> IME disabled.
    let _ = input::input(
        &mut tree,
        &key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(0), Modifiers::empty()),
        env,
        &mut services,
    );
    assert!(!services.is_ime_allowed());
    assert_eq!(services.ime_cursor_area(), None);
}
