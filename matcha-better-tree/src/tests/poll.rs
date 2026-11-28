use super::*;
use crate::app::window_ui::WindowedUi;
use crate::widget::{Lifecycle, NextPoll, PollInfo};
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};
use matcha_window::headless_interface::HeadlessEventLoop;
use std::time::Duration;
use web_time::Instant;

#[derive(Default)]
struct PollState {
    response: PollSummary,
    width: f32,
    scopes: Vec<(Instant, [f32; 2])>,
    measures: usize,
    layouts: usize,
    renders: usize,
}

struct PollView {
    name: &'static str,
    z_index: i32,
    children: Vec<PollView>,
    state: Arc<Mutex<PollState>>,
    order: Arc<Mutex<Vec<&'static str>>>,
}

impl PollView {
    fn new(name: &'static str, children: Vec<Self>, order: &Arc<Mutex<Vec<&'static str>>>) -> Self {
        Self {
            name,
            z_index: 0,
            children,
            state: Arc::new(Mutex::new(PollState {
                width: 10.0,
                ..PollState::default()
            })),
            order: Arc::clone(order),
        }
    }
}

struct PollWidget {
    name: &'static str,
    width: f32,
    state: Arc<Mutex<PollState>>,
    order: Arc<Mutex<Vec<&'static str>>>,
}

impl View for PollView {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        Some(self.name)
    }

    fn children<'a>(&'a self, ctx: &mut DeclContext<'a>) {
        for child in &self.children {
            ctx.child_with_z_index(child, (), child.z_index);
        }
    }

    fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
        PollWidget {
            name: self.name,
            width: self.state.lock().unwrap().width,
            state: Arc::clone(&self.state),
            order: Arc::clone(&self.order),
        }
    }
}

impl Widget for PollWidget {
    type V = PollView;

    fn update(&mut self, _: &Self::V, _: &mut Context) -> UpdateResult {
        UpdateResult::empty()
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context) -> Lifecycle {
        if info.phase != WidgetPhase::Active {
            return info.phase.default_lifecycle();
        }
        self.order.lock().unwrap().push(self.name);
        let mut state = self.state.lock().unwrap();
        self.width = state.width;
        state
            .scopes
            .push((ctx.frame_time(), ctx.viewport_size()));
        Lifecycle::Keep {
            update: state.response.update,
            next_poll: state.response.next_poll,
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        self.state.lock().unwrap().measures += 1;
        let mut width = self.width;
        children.for_each(|_, mut child| width += child.measure_size(constraints, ctx).x);
        Measured::exact(Bounds {
            x: width,
            ..bounds()
        })
    }

    fn layout(&mut self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) -> LayoutResult {
        self.state.lock().unwrap().layouts += 1;
        let mut x = 0.0;
        children.for_each(|_, mut child| {
            let measured = child.measure_size(Constraints::default(), ctx);
            child.layout(
                Position {
                    bounds: measured,
                    affine: translation(x, 0.0, 0.0),
                },
                ctx,
            );
            x += measured.x;
        });
        LayoutResult::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.state.lock().unwrap().renders += 1;
        Draw::default()
    }
}

fn tree_view(order: &Arc<Mutex<Vec<&'static str>>>) -> PollView {
    PollView::new(
        "parent",
        vec![
            PollView::new("leaf", vec![], order),
            PollView::new("sibling", vec![], order),
        ],
        order,
    )
}

#[test]
fn full_poll_visits_cached_widgets_in_postorder_without_invalidating_them() {
    let order = Arc::default();
    let mut view = tree_view(&order);
    view.children[0].z_index = 1;
    let mut tree = Tree::new();
    let mut services = Services::new();
    let time = Instant::now();
    let env = FrameEnv::default().with_frame_time(time);
    tree.update(&view, env, &mut services);
    let root = tree.root().unwrap();
    measure_test(&mut tree, root, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();

    let result = poll::poll(&mut tree, env, &mut services);
    assert_eq!(result, PollSummary::default());
    assert_eq!(*order.lock().unwrap(), ["leaf", "sibling", "parent"]);
    let first = child_at(&tree, root, 0);
    let first_placement = tree.node_ref(first).unwrap().placement().unwrap();
    assert_eq!(first_placement.affine()[(0, 3)], 0.0);
    measure_test(&mut tree, root, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    for view in [&view, &view.children[0], &view.children[1]] {
        let state = view.state.lock().unwrap();
        assert_eq!((state.measures, state.layouts, state.renders), (1, 1, 1));
        assert_eq!(state.scopes.len(), 1);
        assert_eq!(state.scopes[0].0, time);
    }
}

#[test]
fn poll_invalidates_only_local_drawing_and_applies_layout_before_the_same_frame() {
    let order = Arc::default();
    let view = tree_view(&order);
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    tree.update(&view, env, &mut services);
    let root = tree.root().unwrap();
    let leaf = child_at(&tree, root, 0);
    measure_test(&mut tree, root, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();

    view.children[0].state.lock().unwrap().response.update = UpdateResult::RENDER;
    assert_eq!(
        poll::poll(&mut tree, env, &mut services).update,
        UpdateResult::RENDER
    );
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(view.state.lock().unwrap().renders, 1);
    assert_eq!(view.children[0].state.lock().unwrap().renders, 2);
    assert_eq!(view.children[1].state.lock().unwrap().renders, 1);
    assert_eq!(view.children[0].state.lock().unwrap().layouts, 1);

    {
        let mut state = view.children[0].state.lock().unwrap();
        state.width = 25.0;
        state.response.update = UpdateResult::LAYOUT;
    }
    assert_eq!(
        poll::poll(&mut tree, env, &mut services).update,
        UpdateResult::LAYOUT
    );
    assert!(!tree.node_ref(root).unwrap().caches().has_measure());
    assert!(tree.node_ref(leaf).unwrap().caches().has_render());
    assert_eq!(
        measure_test(&mut tree, root, Constraints::default(), env, &mut services).x,
        45.0
    );
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(
        tree.node_ref(leaf).unwrap().placement().unwrap().bounds().x,
        25.0
    );
    assert_eq!(view.state.lock().unwrap().layouts, 2);
    assert_eq!(view.children[0].state.lock().unwrap().layouts, 2);
    assert_eq!(view.children[1].state.lock().unwrap().layouts, 1);
}

#[test]
fn poll_aggregates_requests_and_each_pass_replaces_the_previous_deadline() {
    let order = Arc::default();
    let view = tree_view(&order);
    let now = Instant::now();
    let early = now + Duration::from_secs(1);
    let late = now + Duration::from_secs(2);
    view.children[0].state.lock().unwrap().response.next_poll = NextPoll::WaitUntil(late);
    view.children[1].state.lock().unwrap().response.next_poll = NextPoll::WaitUntil(early);
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default().with_frame_time(now);
    tree.update(&view, env, &mut services);
    assert_eq!(
        poll::poll(&mut tree, env, &mut services).next_poll,
        NextPoll::WaitUntil(early)
    );
    view.state.lock().unwrap().response.next_poll = NextPoll::Poll;
    assert_eq!(
        poll::poll(&mut tree, env, &mut services).next_poll,
        NextPoll::Poll
    );
    for view in [&view, &view.children[0], &view.children[1]] {
        view.state.lock().unwrap().response.next_poll = NextPoll::Wait;
    }
    assert_eq!(
        poll::poll(&mut tree, env, &mut services).next_poll,
        NextPoll::Wait
    );
    for request in [NextPoll::Wait, NextPoll::Poll, NextPoll::WaitUntil(early)] {
        assert_eq!(NextPoll::Wait.merge(request), request);
        assert_eq!(request.merge(NextPoll::Wait), request);
        assert_eq!(NextPoll::Poll.merge(request), NextPoll::Poll);
        assert_eq!(request.merge(NextPoll::Poll), NextPoll::Poll);
    }
    assert_eq!(
        NextPoll::WaitUntil(early).merge(NextPoll::WaitUntil(late)),
        NextPoll::WaitUntil(early)
    );
}

#[test]
fn native_poll_uses_window_scope_and_skips_nested_windows() {
    let order = Arc::default();
    let probe = PollView::new("inner", vec![], &order);
    let state = Arc::clone(&probe.state);
    let view = ContainerView {
        child: Window::new(ContainerView {
            child: Window::new(probe).with_config(WindowConfig {
                inner_size: Some(Apply::Init([240, 120].into())),
                ..WindowConfig::default()
            }),
            child_position: position(Matrix4::identity()),
        }),
        child_position: position(Matrix4::identity()),
    };
    let event_loop = HeadlessEventLoop::new();
    let mut open = windows::headless_factory(&event_loop);
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = WindowedUi::new();
    ui.try_update(&view, now, &mut open).unwrap();
    let outside = ui.tree().root().unwrap();
    let outer = child_at(ui.tree(), outside, 0);
    let outer_content = child_at(ui.tree(), outer, 0);
    let inner = child_at(ui.tree(), outer_content, 0);
    let outer_id = windows::native_id(&ui, outer);
    let inner_id = windows::native_id(&ui, inner);

    {
        let mut services = Services::new();
        let tree = ui.tree_mut();
        measure_test(tree, outside, Constraints::default(), env, &mut services);
        layout::layout(tree, bounds(), env, &mut services);
    }
    ui.measure_window_node(outer_id, outer_content, Constraints::default(), now);
    ui.layout_window(outer_id, now);
    ui.layout_window(inner_id, now);
    {
        let mut services = Services::new();
        let tree = ui.tree_mut();
        assert_eq!(poll::poll(tree, env, &mut services), PollSummary::default());
    }
    assert_eq!(ui.poll_window(outer_id, now), Some(PollSummary::default()));
    assert!(order.lock().unwrap().is_empty());

    state.lock().unwrap().response.update = UpdateResult::LAYOUT;
    assert_eq!(
        ui.poll_window(inner_id, now).unwrap().update,
        UpdateResult::LAYOUT
    );
    assert_eq!(*order.lock().unwrap(), ["inner"]);
    assert_eq!(state.lock().unwrap().scopes, [(now, [240.0, 120.0])]);
    assert!(!ui.tree().node_ref(inner).unwrap().caches().has_layout());
    for id in [outside, outer, outer_content] {
        assert!(ui.tree().node_ref(id).unwrap().caches().has_layout());
    }
    ui.clear();
    assert_eq!(ui.poll_window(inner_id, now), None);
    let mut services = Services::new();
    let tree = ui.tree_mut();
    assert_eq!(poll::poll(tree, env, &mut services), PollSummary::default());
}

#[test]
fn parent_draw_follows_the_child_width_resolved_during_layout() {
    struct Parent {
        child: PollView,
        drawn_widths: Arc<Mutex<Vec<f32>>>,
    }

    struct ParentWidget {
        child_width: f32,
        drawn_widths: Arc<Mutex<Vec<f32>>>,
    }

    impl View for Parent {
        type ChildData = ();

        fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
            ParentWidget {
                child_width: 0.0,
                drawn_widths: Arc::clone(&self.drawn_widths),
            }
        }

        fn children<'a>(&'a self, ctx: &mut DeclContext<'a>) {
            ctx.child(&self.child);
        }
    }

    impl Widget for ParentWidget {
        type V = Parent;

        fn update(&mut self, _: &Parent, _: &mut Context) -> UpdateResult {
            UpdateResult::empty()
        }

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }

        fn layout(
            &mut self,
            _: Bounds,
            mut children: Children<'_>,
            ctx: &mut Context,
        ) -> LayoutResult {
            let old_width = self.child_width;
            children.for_each(|_, mut child| {
                let bounds = child.measure_size(Constraints::default(), ctx);
                self.child_width = bounds.x;
                child.layout(
                    Position {
                        bounds,
                        ..Position::default()
                    },
                    ctx,
                );
            });
            if self.child_width != old_width {
                LayoutResult::RenderChanged
            } else {
                LayoutResult::Unchanged
            }
        }

        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            self.drawn_widths.lock().unwrap().push(self.child_width);
            Draw::default()
        }
    }

    let parent = Parent {
        child: PollView::new("child", vec![], &Arc::default()),
        drawn_widths: Arc::default(),
    };
    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();
    tree.update(&parent, env, &mut services);
    let mut frame = || {
        let summary = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds(), env, &mut services);
        render::render(&mut tree, env, &mut services).unwrap();
        summary.update
    };

    assert_eq!(frame(), UpdateResult::empty());
    {
        let mut child = parent.child.state.lock().unwrap();
        child.width = 25.0;
        child.response.update = UpdateResult::LAYOUT;
    }
    assert_eq!(frame(), UpdateResult::LAYOUT);
    assert_eq!(*parent.drawn_widths.lock().unwrap(), [10.0, 25.0]);

    // The child still requests layout, but the parent's drawing geometry is now unchanged.
    assert_eq!(frame(), UpdateResult::LAYOUT);
    assert_eq!(parent.child.state.lock().unwrap().measures, 3);
    assert_eq!(*parent.drawn_widths.lock().unwrap(), [10.0, 25.0]);
}
