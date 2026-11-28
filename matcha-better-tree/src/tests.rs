use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use matcha_window::event::device_event::{
    DeviceEvent, DeviceEventData, DeviceEventState, ElementState, Modifiers, MouseInput,
    mouse_input::PhysicalMouseButton,
};
use nalgebra::{Matrix4, Vector3, Vector4};

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::metrics::{Bounds, Constraints, Measured, Point, Position};
use crate::pass::layout::ChildGeometry;
use crate::pass::poll::PollSummary;
use crate::pass::render::RenderError;
use crate::pass::{input, layout, poll, render};
use crate::services::Services;
use crate::tree::Tree;
use crate::tree::reconcile::DeclContext;
use crate::widget::*;

mod cache;
mod child_properties;
mod env_invalidation;
mod env_override;
mod env_reads;
#[path = "tests/input.rs"]
mod input_tests;
#[path = "tests/poll.rs"]
mod poll_tests;
mod presence;
#[path = "tests/render.rs"]
mod render_tests;
mod updates;
mod windows;

#[derive(Default)]
struct Observations {
    events: Vec<DeviceEvent>,
    measure_calls: usize,
    layout_calls: usize,
    layout_bounds: Vec<Bounds>,
    render_calls: usize,
    scopes: Vec<(&'static str, [f32; 2])>,
}

fn record_scope(observations: &Arc<Mutex<Observations>>, stage: &'static str, ctx: &mut Context) {
    observations
        .lock()
        .unwrap()
        .scopes
        .push((stage, ctx.viewport_size()));
}

#[derive(Clone)]
struct ProbeView(Arc<Mutex<Observations>>);

impl View for ProbeView {
    type ChildData = ();

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        record_scope(&self.0, "build", ctx.context());
        self.clone()
    }
}

impl Widget for ProbeView {
    type V = Self;

    fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
        self.0 = Arc::clone(&view.0);
        record_scope(&self.0, "update", ctx.context());
        UpdateResult::empty()
    }

    fn input(&mut self, _: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputResult {
        record_scope(&self.0, "input", ctx);
        self.0.lock().unwrap().events.push(event.clone());
        InputResult::default()
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, ctx: &mut Context) -> Measured {
        record_scope(&self.0, "measure", ctx);
        self.0.lock().unwrap().measure_calls += 1;
        Measured::exact(bounds())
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

#[derive(Clone)]
struct ViewportWidthView(Arc<Mutex<Observations>>);

impl View for ViewportWidthView {
    type ChildData = ();

    fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        self.clone()
    }
}

impl Widget for ViewportWidthView {
    type V = Self;

    fn update<'a>(&mut self, view: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
        self.0 = Arc::clone(&view.0);
        UpdateResult::empty()
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, ctx: &mut Context) -> Measured {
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

struct ContainerView<V> {
    child: V,
    child_position: Position,
}

struct ContainerWidget<V> {
    view_type: PhantomData<fn() -> V>,
}

impl<V: View> View for ContainerView<V> {
    type ChildData = Position;
    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_, Position>) -> impl Widget<V = Self> {
        ctx.child_with(&self.child, self.child_position);
        ContainerWidget::<V> {
            view_type: PhantomData,
        }
    }
}

impl<V: View> Widget for ContainerWidget<V> {
    type V = ContainerView<V>;

    fn update<'a>(
        &mut self,
        view: &'a Self::V,
        ctx: &mut DeclContext<'a, '_, Position>,
    ) -> UpdateResult {
        ctx.child_with(&view.child, view.child_position);
        UpdateResult::empty()
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, Position>,
        ctx: &mut Context,
    ) -> Measured {
        let mut measured = None;
        children.for_each(|_, mut child| measured = Some(child.measure(constraints, ctx)));
        measured.expect("container has one child")
    }

    fn layout(&self, _: Bounds, mut children: Children<'_, Position>, ctx: &mut Context) {
        children.for_each(|position, mut child| child.layout(*position, ctx));
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

fn bounds() -> Bounds {
    Bounds {
        x: 10.0,
        y: 10.0,
        z: 10.0,
    }
}

fn position(affine: Matrix4<f32>) -> Position {
    Position {
        bounds: bounds(),
        affine,
    }
}

fn translation(x: f32, y: f32, z: f32) -> Matrix4<f32> {
    Matrix4::new_translation(&Vector3::new(x, y, z))
}

fn quarter_turn() -> Matrix4<f32> {
    Matrix4::new(
        0.0, -1.0, 0.0, 0.0, // x' = -y
        1.0, 0.0, 0.0, 0.0, // y' = x
        0.0, 0.0, 1.0, 0.0, // z' = z
        0.0, 0.0, 0.0, 1.0,
    )
}

fn child_at(tree: &Tree, parent: NodeId, index: usize) -> NodeId {
    tree.node_ref(parent).unwrap().body().child_id(index)
}

fn with_ctx<R>(env: FrameEnv, services: &mut Services, f: impl FnOnce(&mut Context<'_>) -> R) -> R {
    let (platform, shared) = services.parts();
    let mut ctx = Context::new(env, Some(platform), shared);
    f(&mut ctx)
}

fn measure_test(
    tree: &mut Tree,
    id: NodeId,
    constraints: Constraints,
    env: FrameEnv,
    services: &mut Services,
) -> Bounds {
    measure_full_test(tree, id, constraints, env, services).preferred
}

fn measure_full_test(
    tree: &mut Tree,
    id: NodeId,
    constraints: Constraints,
    env: FrameEnv,
    services: &mut Services,
) -> Measured {
    with_ctx(env, services, |ctx| {
        ChildGeometry::default().measure(tree, id, constraints, ctx)
    })
}

fn layout_node_test(
    tree: &mut Tree,
    id: NodeId,
    pos: Position,
    env: FrameEnv,
    services: &mut Services,
) {
    with_ctx(env, services, |ctx| {
        ChildGeometry::default().layout(tree, id, pos, ctx);
    });
}

macro_rules! child_access {
    ($tree:expr, $id:expr) => {
        Child::<Placing>::new($tree, $id, &mut ChildGeometry::default())
    };
}

fn setup<V: View>(child: V) -> (Tree, NodeId, NodeId) {
    let mut tree = Tree::new();
    let mut services = Services::new();
    tree.update(
        &ContainerView {
            child,
            child_position: position(Matrix4::identity()),
        },
        FrameEnv::default(),
        &mut services,
    );
    let root = tree.root().unwrap();
    // This fixture places the host only; each test controls when/how its child is laid out.
    tree.node_ref_mut(root)
        .unwrap()
        .set_placement(position(Matrix4::identity()));
    let child = child_at(&tree, root, 0);
    (tree, root, child)
}

fn mouse_click_event(
    x: f32,
    y: f32,
    button: PhysicalMouseButton,
    state: ElementState,
) -> DeviceEvent {
    mouse_input_at(x, y, MouseInput::ButtonInput { state, button })
}

fn mouse_input_at(x: f32, y: f32, input: MouseInput) -> DeviceEvent {
    let event = |input| {
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(input),
        })
    };
    let mut machine = DeviceEventState::default();
    let _ = machine.process(event(MouseInput::Moved { position: [x, y] }));
    machine.process(event(input)).unwrap()
}

fn mouse_event(x: f32, y: f32) -> DeviceEvent {
    DeviceEventState::default()
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: [x, y] }),
        }))
        .unwrap()
}

#[test]
fn hit_test_maps_affine_points_to_default_local_bounds() {
    let (mut tree, _, child) = setup(ProbeView(Arc::default()));
    let mut services = Services::new();
    for affine in [
        Matrix4::identity(),
        translation(100.0, 20.0, 7.0),
        quarter_turn(),
        Matrix4::new_nonuniform_scaling(&Vector3::new(-2.0, 3.0, 4.0)),
        translation(100.0, 20.0, 7.0)
            * quarter_turn()
            * Matrix4::new_nonuniform_scaling(&Vector3::new(2.0, 3.0, 4.0)),
    ] {
        with_ctx(FrameEnv::default(), &mut services, |ctx| {
            child_access!(&mut tree, child).layout(position(affine), ctx);
        });
        for (local, expected) in [
            (Vector4::new(2.0, 3.0, 4.0, 1.0), true),
            (Vector4::new(11.0, 3.0, 4.0, 1.0), false),
            (Vector4::new(2.0, 3.0, 11.0, 1.0), false),
        ] {
            let parent = affine * local;
            let inside = with_ctx(FrameEnv::default(), &mut services, |ctx| {
                child_access!(&mut tree, child).is_inside(
                    Point {
                        x: parent.x,
                        y: parent.y,
                        z: parent.z,
                    },
                    ctx,
                )
            });
            assert_eq!(inside, Some(expected), "affine={affine:?}, local={local:?}");
        }
    }
}

#[test]
fn translated_hit_test_includes_local_bounds_edges() {
    let (mut tree, _, child) = setup(ProbeView(Arc::default()));
    let mut services = Services::new();
    // Exact inverses avoid rounding at the boundary; arbitrary affine transforms above use
    // interior/exterior points so they don't impose a floating-point tolerance policy.
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(position(translation(100.0, 20.0, 7.0)), ctx);
    });
    for point in [
        Point {
            x: 100.0,
            y: 20.0,
            z: 7.0,
        },
        Point {
            x: 110.0,
            y: 30.0,
            z: 17.0,
        },
    ] {
        let inside = with_ctx(FrameEnv::default(), &mut services, |ctx| {
            child_access!(&mut tree, child).is_inside(point, ctx)
        });
        assert_eq!(inside, Some(true));
    }
}

#[test]
fn hit_test_uses_updated_affine_and_bounds() {
    let observations = Arc::default();
    let (mut tree, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let mut services = Services::new();
    let point = |x| Point { x, y: 5.0, z: 5.0 };
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(position(translation(100.0, 0.0, 0.0)), ctx);
        assert_eq!(
            child_access!(&mut tree, child).is_inside(point(105.0), ctx),
            Some(true)
        );
    });
    let mut updated = position(translation(200.0, 0.0, 0.0));
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(updated, ctx);
    });
    assert_eq!(observations.lock().unwrap().layout_calls, 1);
    let _ = input::input(
        &mut tree,
        &mouse_event(205.0, 5.0),
        FrameEnv::default(),
        &mut services,
    );
    assert_eq!(
        observations.lock().unwrap().events[0].mouse_position(),
        Some([5.0, 5.0])
    );
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        assert_eq!(
            child_access!(&mut tree, child).is_inside(point(105.0), ctx),
            Some(false)
        );
        assert_eq!(
            child_access!(&mut tree, child).is_inside(point(205.0), ctx),
            Some(true)
        );
        assert_eq!(
            child_access!(&mut tree, child).is_inside(point(215.0), ctx),
            Some(false)
        );
    });
    updated.bounds.x = 20.0;
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(updated, ctx);
        child_access!(&mut tree, child).layout(updated, ctx);
        assert_eq!(
            child_access!(&mut tree, child).is_inside(point(215.0), ctx),
            Some(true)
        );
    });
    let observations = observations.lock().unwrap();
    assert_eq!(observations.layout_calls, 2);
    assert_eq!(observations.layout_bounds, vec![bounds(), updated.bounds]);
}

#[test]
fn invalidating_layout_preserves_placement_and_recomputes_same_bounds() {
    let observations = Arc::default();
    let (mut tree, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let mut services = Services::new();
    let placed = position(translation(100.0, 0.0, 0.0));
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(placed, ctx);
    });
    tree.node_ref_mut(child)
        .unwrap()
        .caches_mut()
        .invalidate(UpdateResult::LAYOUT);

    let inside = with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).is_inside(
            Point {
                x: 105.0,
                y: 5.0,
                z: 0.0,
            },
            ctx,
        )
    });
    assert_eq!(inside, Some(true));
    let _ = input::input(
        &mut tree,
        &mouse_event(105.0, 5.0),
        FrameEnv::default(),
        &mut services,
    );
    assert_eq!(
        observations.lock().unwrap().events[0].mouse_position(),
        Some([5.0, 5.0])
    );
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(placed, ctx);
        child_access!(&mut tree, child).layout(placed, ctx);
    });
    assert_eq!(observations.lock().unwrap().layout_calls, 2);
}

#[test]
fn moving_container_reuses_descendant_layout() {
    let observations = Arc::default();
    let (mut tree, root, child) = setup(ContainerView {
        child: ProbeView(Arc::clone(&observations)),
        child_position: position(translation(10.0, 0.0, 0.0)),
    });
    let mut services = Services::new();
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(position(translation(100.0, 0.0, 0.0)), ctx);
        child_access!(&mut tree, child).layout(position(translation(200.0, 0.0, 0.0)), ctx);
    });
    assert_eq!(observations.lock().unwrap().layout_calls, 1);
    let hit_215 = with_ctx(FrameEnv::default(), &mut services, |ctx| {
        input::hit_test_for_test(
            &tree,
            root,
            Point {
                x: 215.0,
                y: 5.0,
                z: 0.0,
            },
            ctx,
        )
        .is_some()
    });
    assert!(hit_215);
    let hit_115 = with_ctx(FrameEnv::default(), &mut services, |ctx| {
        input::hit_test_for_test(
            &tree,
            root,
            Point {
                x: 115.0,
                y: 5.0,
                z: 0.0,
            },
            ctx,
        )
        .is_some()
    });
    assert!(!hit_115);
    let _ = input::input(
        &mut tree,
        &mouse_event(215.0, 5.0),
        FrameEnv::default(),
        &mut services,
    );
    assert_eq!(
        observations.lock().unwrap().events[0].mouse_position(),
        Some([5.0, 5.0])
    );
}

#[test]
fn singular_hit_test_returns_none_and_recovers_after_layout() {
    let (mut tree, _, child) = setup(ProbeView(Arc::default()));
    let mut services = Services::new();
    let point = Point {
        x: 5.0,
        y: 5.0,
        z: 5.0,
    };
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(position(Matrix4::new_scaling(0.0)), ctx);
        assert_eq!(child_access!(&mut tree, child).is_inside(point, ctx), None);
        child_access!(&mut tree, child).layout(position(Matrix4::identity()), ctx);
        assert_eq!(
            child_access!(&mut tree, child).is_inside(point, ctx),
            Some(true)
        );
    });
}

#[test]
fn child_and_tree_hit_tests_reject_unusable_local_coordinates() {
    let (mut tree, _, child) = setup(ProbeView(Arc::default()));
    let mut services = Services::new();
    for (affine, point) in [
        (
            Matrix4::identity(),
            Point {
                x: f32::NAN,
                y: 1.0,
                z: 0.0,
            },
        ),
        (
            Matrix4::identity(),
            Point {
                x: 1.0,
                y: f32::INFINITY,
                z: 0.0,
            },
        ),
        // Finite parent coordinates can still overflow during the inverse transform.
        (
            translation(-f32::MAX, 0.0, 0.0),
            Point {
                x: f32::MAX,
                y: 1.0,
                z: 0.0,
            },
        ),
        (
            Matrix4::new_scaling(0.0),
            Point {
                x: 1.0,
                y: 1.0,
                z: 0.0,
            },
        ),
    ] {
        with_ctx(FrameEnv::default(), &mut services, |ctx| {
            child_access!(&mut tree, child).layout(position(affine), ctx);
            assert_eq!(child_access!(&mut tree, child).is_inside(point, ctx), None);
            assert_eq!(input::hit_test_for_test(&tree, child, point, ctx), None);
        });
    }
}

#[test]
fn unplaced_and_removed_children_do_not_receive_input() {
    let observations = Arc::default();
    let (mut tree, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let mut services = Services::new();
    let event = mouse_event(5.0, 5.0);
    let point = Point {
        x: 5.0,
        y: 5.0,
        z: 0.0,
    };
    {
        let inside = with_ctx(FrameEnv::default(), &mut services, |ctx| {
            child_access!(&mut tree, child).is_inside(point, ctx)
        });
        assert_eq!(inside, None);
        let _ = input::input(&mut tree, &event, FrameEnv::default(), &mut services);
        with_ctx(FrameEnv::default(), &mut services, |ctx| {
            child_access!(&mut tree, child).layout(position(Matrix4::identity()), ctx);
        });
    }
    // Once the old child is removed, subsequent input cannot reach its widget.
    tree.update(
        &ProbeView(Arc::default()),
        FrameEnv::default(),
        &mut services,
    );
    assert!(tree.node_ref(child).is_none());
    let _ = input::input(&mut tree, &event, FrameEnv::default(), &mut services);
    assert!(observations.lock().unwrap().events.is_empty());
}

#[test]
fn nested_hit_test_applies_each_relative_transform_once() {
    let (mut tree, root, child) = setup(ContainerView {
        child: ProbeView(Arc::default()),
        child_position: position(
            translation(10.0, 5.0, 0.0)
                * Matrix4::new_nonuniform_scaling(&Vector3::new(2.0, 3.0, 1.0)),
        ),
    });
    let mut services = Services::new();
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(
            position(translation(100.0, 50.0, 0.0) * quarter_turn()),
            ctx,
        );
    });
    // Leaf-local (2, 3) -> container-local (14, 14) -> root-local (86, 64).
    let hit_inside = with_ctx(FrameEnv::default(), &mut services, |ctx| {
        input::hit_test_for_test(
            &tree,
            root,
            Point {
                x: 86.0,
                y: 64.0,
                z: 0.0,
            },
            ctx,
        )
        .is_some()
    });
    assert!(hit_inside);
    // Leaf-local (12, 3) is outside the leaf's bounds.
    let hit_outside = with_ctx(FrameEnv::default(), &mut services, |ctx| {
        input::hit_test_for_test(
            &tree,
            root,
            Point {
                x: 86.0,
                y: 84.0,
                z: 0.0,
            },
            ctx,
        )
        .is_some()
    });
    assert!(!hit_outside);
}

#[test]
fn nested_input_preserves_raw_event_and_delivers_local_mouse_position() {
    let observations = Arc::default();
    let (mut tree, _, child) = setup(ContainerView {
        child: ProbeView(Arc::clone(&observations)),
        child_position: position(
            translation(10.0, 5.0, 0.0)
                * Matrix4::new_nonuniform_scaling(&Vector3::new(2.0, 3.0, 1.0)),
        ),
    });
    let mut services = Services::new();
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(
            position(translation(100.0, 50.0, 0.0) * quarter_turn()),
            ctx,
        );
    });
    let event = mouse_event(86.0, 64.0);
    let _ = input::input(&mut tree, &event, FrameEnv::default(), &mut services);
    let observations = observations.lock().unwrap();
    assert_eq!(observations.events.len(), 1);
    let received = &observations.events[0];
    let local = received.mouse_position().unwrap();
    assert!((local[0] - 2.0).abs() < 1e-5);
    assert!((local[1] - 3.0).abs() < 1e-5);
    assert_eq!(received.raw_event(), event.raw_event());
    assert_eq!(received.mouse_viewport_position(), [86.0, 64.0]);
    assert_eq!(event.mouse_position(), Some([86.0, 64.0]));
}

#[test]
fn unfocused_child_does_not_receive_modifier_events() {
    let observations = Arc::default();
    let (mut tree, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let mut services = Services::new();
    with_ctx(FrameEnv::default(), &mut services, |ctx| {
        child_access!(&mut tree, child).layout(position(Matrix4::identity()), ctx);
    });
    let event = DeviceEvent::stateless(DeviceEventData::ModifiersChanged(Modifiers::default()));
    assert_eq!(
        input::input(&mut tree, &event, FrameEnv::default(), &mut services),
        InputResult::default()
    );
    let observations = observations.lock().unwrap();
    assert!(observations.events.is_empty());
}

/// Declares each native window directly under a common root.
pub(crate) struct WindowList<V: View>(pub Vec<crate::window::Window<V>>);

impl<V: View> WindowList<V> {
    fn declare<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) {
        for window in &self.0 {
            ctx.child(window);
        }
    }
}

impl<V: View> View for WindowList<V> {
    type ChildData = ();

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        self.declare(ctx);
        WindowListWidget(PhantomData)
    }
}

struct WindowListWidget<V>(PhantomData<fn() -> V>);

impl<V: View> Widget for WindowListWidget<V> {
    type V = WindowList<V>;

    fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
        view.declare(ctx);
        UpdateResult::empty()
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {}

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

#[test]
fn empty_tree_passes_succeed_cleanly() {
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();

    assert_eq!(
        poll::poll(&mut tree, env, &mut services),
        PollSummary::default()
    );
    layout::layout(&mut tree, bounds(), env, &mut services);
    let scene = render::render(&mut tree, env, &mut services).unwrap();
    assert!(scene.phases.is_empty());
    assert!(scene.pixel_masks.is_empty());
    assert_eq!(
        input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services),
        InputResult::default()
    );
    assert_eq!(
        input::sync_input_state(&mut tree, env, &mut services),
        UpdateResult::empty()
    );
    assert_eq!(
        input::window_focus_lost(&mut tree, env, &mut services),
        UpdateResult::empty()
    );
    assert_eq!(
        input::window_focus_gained(&mut tree, env, &mut services),
        UpdateResult::empty()
    );
    assert_eq!(tree.root(), None);
}
