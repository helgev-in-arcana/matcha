use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use matcha_window::event::device_event::{
    DeviceEvent, DeviceEventData, DeviceEventState, ElementState, Modifiers, MouseInput,
    mouse_input::PhysicalMouseButton,
};
use nalgebra::{Matrix4, Point3, Vector3, Vector4};

use crate::StandaloneUi;
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::metrics::{Bounds, Constraints, Measured, Position, Rect3, ScreenRect};
use crate::pass::input;
use crate::pass::layout::ChildGeometry;
use crate::pass::poll::PollSummary;
use crate::pass::render::RenderError;
use crate::services::Services;
use crate::tree::Tree;
use crate::widget::*;

mod cache;
mod child_properties;
mod env_invalidation;
mod env_override;
mod env_reads;
mod focus_extensions;
mod inherited_context;
#[path = "tests/input.rs"]
mod input_tests;
mod layers;
#[path = "tests/poll.rs"]
mod poll_tests;
mod presence;
#[path = "tests/render.rs"]
mod render_tests;
mod updates;
mod windows;
pub(crate) use windows::headless_factory;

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
    type W = Self;
    type ChildData = ();

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            let cx = &mut ctx.context();
            widget.0 = Arc::clone(&self.0);
            record_scope(&widget.0, "update", cx);
            widget
        } else {
            record_scope(&self.0, "build", &mut ctx.context());
            Box::new(self.clone())
        };
        (widget, Dirty::empty())
    }
}

impl Widget for ProbeView {
    type V = Self;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, ctx: &mut Context) -> Measured {
        record_scope(&self.0, "measure", ctx);
        self.0.lock().unwrap().measure_calls += 1;
        Measured::exact(bounds())
    }

    fn layout(&mut self, bounds: Bounds, _: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        record_scope(&self.0, "layout", ctx);
        let mut observations = self.0.lock().unwrap();
        observations.layout_calls += 1;
        observations.layout_bounds.push(bounds);
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for ProbeView {
    fn input(&mut self, _: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        record_scope(&self.0, "input", ctx);
        self.0.lock().unwrap().events.push(event.clone());
        InputEffect::default()
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            ..Default::default()
        }
    }
}

impl WidgetRender for ProbeView {
    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        record_scope(&self.0, "render", ctx);
        self.0.lock().unwrap().render_calls += 1;
        Draw::default()
    }
}

#[derive(Clone)]
struct ViewportWidthView(Arc<Mutex<Observations>>);

impl View for ViewportWidthView {
    type W = Self;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            widget.0 = Arc::clone(&self.0);
            widget
        } else {
            Box::new(self.clone())
        };
        (widget, Dirty::empty())
    }
}

impl Widget for ViewportWidthView {
    type V = Self;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, ctx: &mut Context) -> Measured {
        record_scope(&self.0, "measure", ctx);
        self.0.lock().unwrap().measure_calls += 1;
        Measured::exact(Bounds {
            x: ctx.viewport_size()[0],
            ..bounds()
        })
    }

    fn layout(&mut self, bounds: Bounds, _: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        record_scope(&self.0, "layout", ctx);
        let mut observations = self.0.lock().unwrap();
        observations.layout_calls += 1;
        observations.layout_bounds.push(bounds);
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for ViewportWidthView {
    fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> Dirty {
        match event {
            WidgetEvent::AppLifecycle(AppLifecycle::Resumed) => Dirty::LAYOUT | Dirty::RENDER,
            _ => Dirty::empty(),
        }
    }
}

impl WidgetRender for ViewportWidthView {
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
    type W = ContainerWidget<V>;
    type ChildData = Position;

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, Position>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| {
            Box::new(ContainerWidget::<V> {
                view_type: PhantomData,
            })
        });
        ctx.children(|ctx| {
            ctx.child_with(&self.child, self.child_position);
        });
        (widget, Dirty::empty())
    }
}

impl<V: View> Widget for ContainerWidget<V> {
    type V = ContainerView<V>;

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

    fn layout(
        &mut self,
        _: Bounds,
        mut children: Children<'_, Position>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        children.for_each(|position, mut child| child.layout(*position, ctx));
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for ContainerWidget<V> {}

impl<V: View> WidgetRender for ContainerWidget<V> {}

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
    tree.node_ref(parent).unwrap().body().branch().child_id(index)
}

fn with_ctx<R>(env: FrameEnv, services: &mut Services, f: impl FnOnce(&mut Context<'_>) -> R) -> R {
    let (platform, shared) = services.parts();
    let mut ctx = Context::new(env, Some(platform), shared);
    f(&mut ctx)
}

fn measure_test(
    ui: &mut StandaloneUi,
    id: NodeId,
    constraints: Constraints,
    env: FrameEnv,
) -> Bounds {
    measure_full_test(ui, id, constraints, env).preferred
}

fn measure_full_test(
    ui: &mut StandaloneUi,
    id: NodeId,
    constraints: Constraints,
    env: FrameEnv,
) -> Measured {
    let inherited = crate::provide::InheritedScope::resolve_ancestors(&ui.tree, id);
    with_ctx(env, &mut ui.services, |ctx| {
        let mut ctx = ctx.reborrow().with_inherited(inherited);
        ChildGeometry::default().measure(&mut ui.tree, id, constraints, &mut ctx)
    })
}

fn layout_node_test(ui: &mut StandaloneUi, id: NodeId, pos: Position, env: FrameEnv) {
    let inherited = crate::provide::InheritedScope::resolve_ancestors(&ui.tree, id);
    with_ctx(env, &mut ui.services, |ctx| {
        let mut ctx = ctx.reborrow().with_inherited(inherited);
        ChildGeometry::default().layout(&mut ui.tree, id, pos, &mut ctx);
    });
}

// Exercise the passes outside any native window, keeping the window registry intact.
fn with_outer_ui(tree: &mut Tree, run: impl FnOnce(&mut StandaloneUi)) {
    let mut outer = StandaloneUi::new();
    outer.tree = std::mem::take(tree);
    run(&mut outer);
    *tree = outer.tree;
}

macro_rules! child_access {
    ($tree:expr, $id:expr) => {
        Child::new($tree, $id, &mut ChildGeometry::default())
    };
}

fn setup<V: View>(child: V) -> (StandaloneUi, NodeId, NodeId) {
    let mut ui = StandaloneUi::new();
    ui.update(
        &ContainerView {
            child,
            child_position: position(Matrix4::identity()),
        },
        FrameEnv::default(),
    );
    let _ = ui.poll(FrameEnv::default());
    let root = ui.tree.root().unwrap();
    // This fixture places the host only; each test controls when/how its child is laid out.
    ui.tree
        .node_ref_mut(root)
        .unwrap()
        .set_placement(position(Matrix4::identity()));
    let child = child_at(&ui.tree, root, 0);
    (ui, root, child)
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
fn child_hit_test_maps_parent_rays_to_the_local_xy_plane() {
    let (mut ui, _, child) = setup(ProbeView(Arc::default()));
    for affine in [
        Matrix4::identity(),
        translation(100.0, 20.0, 7.0),
        quarter_turn(),
        Matrix4::new_nonuniform_scaling(&Vector3::new(-2.0, 3.0, 4.0)),
        translation(100.0, 20.0, 7.0)
            * quarter_turn()
            * Matrix4::new_nonuniform_scaling(&Vector3::new(2.0, 3.0, 4.0)),
    ] {
        with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
            child_access!(&mut ui.tree, child).layout(position(affine), ctx);
        });
        let oblique = Vector3::new(1.0, 0.0, 1.0);
        for (origin, direction, expected) in [
            (Point3::new(2.0, 3.0, -4.0), oblique, true), // Intersects at (6, 3).
            (Point3::new(8.0, 3.0, -4.0), oblique, false), // Intersects at (12, 3).
            (Point3::new(2.0, 3.0, 4.0), Vector3::z(), false), // Plane behind origin.
            (Point3::new(2.0, 3.0, -4.0), Vector3::x(), false), // Parallel to plane.
        ] {
            let parent_ray = MouseRay {
                origin: affine.transform_point(&origin),
                direction: affine.transform_vector(&direction),
            };
            let hit = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
                child_access!(&mut ui.tree, child).hit_test(parent_ray, ctx)
            });
            assert_eq!(hit, Some(expected), "{affine:?}, {parent_ray:?}");
        }
    }
}

#[test]
fn translated_hit_test_includes_local_bounds_edges() {
    let (mut ui, _, child) = setup(ProbeView(Arc::default()));
    // Exact inverses avoid rounding at the boundary; arbitrary affine transforms above use
    // interior/exterior points so they don't impose a floating-point tolerance policy.
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(position(translation(100.0, 20.0, 7.0)), ctx);
    });
    for position in [[100.0, 20.0], [110.0, 30.0]] {
        let hit = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
            child_access!(&mut ui.tree, child).hit_test(MouseRay::from_screen(position), ctx)
        });
        assert_eq!(hit, Some(true));
    }
}

#[test]
fn hit_test_uses_updated_affine_and_bounds() {
    let observations = Arc::default();
    let (mut ui, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let ray = |x| MouseRay::from_screen([x, 5.0]);
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(position(translation(100.0, 0.0, 0.0)), ctx);
        assert_eq!(
            child_access!(&mut ui.tree, child).hit_test(ray(105.0), ctx),
            Some(true)
        );
    });
    let mut updated = position(translation(200.0, 0.0, 0.0));
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(updated, ctx);
    });
    assert_eq!(observations.lock().unwrap().layout_calls, 1);
    let _ = ui.input(&mouse_event(205.0, 5.0), FrameEnv::default());
    assert_eq!(
        observations.lock().unwrap().events[0].mouse_position(),
        Some([5.0, 5.0])
    );
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        assert_eq!(
            child_access!(&mut ui.tree, child).hit_test(ray(105.0), ctx),
            Some(false)
        );
        assert_eq!(
            child_access!(&mut ui.tree, child).hit_test(ray(205.0), ctx),
            Some(true)
        );
        assert_eq!(
            child_access!(&mut ui.tree, child).hit_test(ray(215.0), ctx),
            Some(false)
        );
    });
    updated.bounds.x = 20.0;
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(updated, ctx);
        child_access!(&mut ui.tree, child).layout(updated, ctx);
        assert_eq!(
            child_access!(&mut ui.tree, child).hit_test(ray(215.0), ctx),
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
    let (mut ui, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let placed = position(translation(100.0, 0.0, 0.0));
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(placed, ctx);
    });
    ui.tree
        .node_ref_mut(child)
        .unwrap()
        .caches_mut()
        .invalidate(Dirty::LAYOUT);

    let hit = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).hit_test(MouseRay::from_screen([105.0, 5.0]), ctx)
    });
    assert_eq!(hit, Some(true));
    let _ = ui.input(&mouse_event(105.0, 5.0), FrameEnv::default());
    assert_eq!(
        observations.lock().unwrap().events[0].mouse_position(),
        Some([5.0, 5.0])
    );
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(placed, ctx);
        child_access!(&mut ui.tree, child).layout(placed, ctx);
    });
    assert_eq!(observations.lock().unwrap().layout_calls, 2);
}

#[test]
fn moving_container_reuses_descendant_layout() {
    let observations = Arc::default();
    let (mut ui, root, child) = setup(ContainerView {
        child: ProbeView(Arc::clone(&observations)),
        child_position: position(translation(10.0, 0.0, 0.0)),
    });
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(position(translation(100.0, 0.0, 0.0)), ctx);
        child_access!(&mut ui.tree, child).layout(position(translation(200.0, 0.0, 0.0)), ctx);
    });
    assert_eq!(observations.lock().unwrap().layout_calls, 1);
    let hit_215 = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        input::hit_test_for_test(&ui.tree, root, [215.0, 5.0], ctx).is_some()
    });
    assert!(hit_215);
    let hit_115 = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        input::hit_test_for_test(&ui.tree, root, [115.0, 5.0], ctx).is_some()
    });
    assert!(!hit_115);
    let _ = ui.input(&mouse_event(215.0, 5.0), FrameEnv::default());
    assert_eq!(
        observations.lock().unwrap().events[0].mouse_position(),
        Some([5.0, 5.0])
    );
}

#[test]
fn singular_hit_test_returns_none_and_recovers_after_layout() {
    let (mut ui, _, child) = setup(ProbeView(Arc::default()));
    let ray = MouseRay::from_screen([5.0, 5.0]);
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(position(Matrix4::new_scaling(0.0)), ctx);
        assert_eq!(child_access!(&mut ui.tree, child).hit_test(ray, ctx), None);
        child_access!(&mut ui.tree, child).layout(position(Matrix4::identity()), ctx);
        assert_eq!(
            child_access!(&mut ui.tree, child).hit_test(ray, ctx),
            Some(true)
        );
    });
}

#[test]
fn child_and_tree_hit_tests_reject_unusable_local_coordinates() {
    let (mut ui, _, child) = setup(ProbeView(Arc::default()));
    for (affine, screen_position) in [
        (Matrix4::identity(), [f32::NAN, 1.0]),
        (Matrix4::identity(), [1.0, f32::INFINITY]),
        // Finite parent coordinates can still overflow during the inverse transform.
        (translation(-f32::MAX, 0.0, 0.0), [f32::MAX, 1.0]),
        (Matrix4::new_scaling(0.0), [1.0, 1.0]),
    ] {
        with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
            child_access!(&mut ui.tree, child).layout(position(affine), ctx);
            let ray = MouseRay::from_screen(screen_position);
            assert_eq!(child_access!(&mut ui.tree, child).hit_test(ray, ctx), None);
            assert_eq!(
                input::hit_test_for_test(&ui.tree, child, screen_position, ctx),
                None
            );
        });
    }
}

#[test]
fn unplaced_and_removed_children_do_not_receive_input() {
    let observations = Arc::default();
    let (mut ui, _, child) = setup(ProbeView(Arc::clone(&observations)));
    let event = mouse_event(5.0, 5.0);
    let ray = MouseRay::from_screen([5.0, 5.0]);
    {
        let hit = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
            child_access!(&mut ui.tree, child).hit_test(ray, ctx)
        });
        assert_eq!(hit, None);
        let _ = ui.input(&event, FrameEnv::default());
        with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
            child_access!(&mut ui.tree, child).layout(position(Matrix4::identity()), ctx);
        });
    }
    // Once the old child is removed, subsequent input cannot reach its widget.
    ui.update(&ProbeView(Arc::default()), FrameEnv::default());
    assert!(ui.tree.node_ref(child).is_none());
    let _ = ui.input(&event, FrameEnv::default());
    assert!(observations.lock().unwrap().events.is_empty());
}

#[test]
fn nested_hit_test_applies_each_relative_transform_once() {
    let (mut ui, root, child) = setup(ContainerView {
        child: ProbeView(Arc::default()),
        child_position: position(
            translation(10.0, 5.0, 0.0)
                * Matrix4::new_nonuniform_scaling(&Vector3::new(2.0, 3.0, 1.0)),
        ),
    });
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(
            position(translation(100.0, 50.0, 0.0) * quarter_turn()),
            ctx,
        );
    });
    // Leaf-local (2, 3) -> container-local (14, 14) -> root-local (86, 64).
    let hit_inside = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        input::hit_test_for_test(&ui.tree, root, [86.0, 64.0], ctx).is_some()
    });
    assert!(hit_inside);
    // Leaf-local (12, 3) is outside the leaf's bounds.
    let hit_outside = with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        input::hit_test_for_test(&ui.tree, root, [86.0, 84.0], ctx).is_some()
    });
    assert!(!hit_outside);
}

#[test]
fn nested_input_preserves_raw_event_and_delivers_local_mouse_position() {
    let observations = Arc::default();
    let (mut ui, _, child) = setup(ContainerView {
        child: ProbeView(Arc::clone(&observations)),
        child_position: position(
            translation(10.0, 5.0, 0.0)
                * Matrix4::new_nonuniform_scaling(&Vector3::new(2.0, 3.0, 1.0)),
        ),
    });
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(
            position(translation(100.0, 50.0, 0.0) * quarter_turn()),
            ctx,
        );
    });
    let event = mouse_event(86.0, 64.0);
    let _ = ui.input(&event, FrameEnv::default());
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
    let (mut ui, _, child) = setup(ProbeView(Arc::clone(&observations)));
    with_ctx(FrameEnv::default(), &mut ui.services, |ctx| {
        child_access!(&mut ui.tree, child).layout(position(Matrix4::identity()), ctx);
    });
    let event = DeviceEvent::stateless(DeviceEventData::ModifiersChanged(Modifiers::default()));
    assert_eq!(
        ui.input(&event, FrameEnv::default()),
        InputEffect::default()
    );
    let observations = observations.lock().unwrap();
    assert!(observations.events.is_empty());
}

/// Declares each native window directly under a common root.
pub(crate) struct WindowList<V: View>(pub Vec<crate::window::Window<V>>);

impl<V: View> View for WindowList<V> {
    type W = WindowListWidget<V>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(WindowListWidget(PhantomData)));
        ctx.children(|ctx| {
            for window in &self.0 {
                ctx.child(window);
            }
        });
        (widget, Dirty::empty())
    }
}

pub(crate) struct WindowListWidget<V>(PhantomData<fn() -> V>);

impl<V: View> Widget for WindowListWidget<V> {
    type V = WindowList<V>;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for WindowListWidget<V> {}

impl<V: View> WidgetRender for WindowListWidget<V> {}

#[test]
fn empty_tree_passes_succeed_cleanly() {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();

    assert_eq!(ui.poll(env), PollSummary::default());
    ui.layout(bounds(), env);
    let scene = ui.render(env).unwrap();
    assert!(scene.phases.is_empty());
    assert!(scene.pixel_masks.is_empty());
    assert_eq!(
        ui.input(&mouse_event(5.0, 5.0), env),
        InputEffect::default()
    );
    assert_eq!(ui.sync_input_state(env), Dirty::empty());
    assert_eq!(ui.window_focus(false, env), Dirty::empty());
    assert_eq!(ui.window_focus(true, env), Dirty::empty());
    assert_eq!(ui.tree.root(), None);
}
