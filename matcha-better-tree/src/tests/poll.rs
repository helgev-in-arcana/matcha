use super::*;
use crate::app::window_ui::WindowedUi;
use crate::widget::{NextPoll, PollEffect, WidgetState};
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};
use matcha_window::headless_interface::HeadlessEventLoop;
use std::time::Duration;
use web_time::Instant;

#[derive(Default)]
struct PollState {
    replace: Option<Vec<PollView>>,
    response: PollSummary,
    width: f32,
    scopes: Vec<(Instant, [f32; 2])>,
    measures: usize,
    layouts: usize,
    renders: usize,
}

struct PollView {
    name: &'static str,
    apply_dirty: Dirty,
    z_index: i32,
    children: Vec<PollView>,
    state: Arc<Mutex<PollState>>,
    order: Arc<Mutex<Vec<&'static str>>>,
}

impl PollView {
    fn new(name: &'static str, children: Vec<Self>, order: &Arc<Mutex<Vec<&'static str>>>) -> Self {
        Self {
            name,
            apply_dirty: Dirty::empty(),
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
    type W = PollWidget;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        Some(self.name)
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| {
            Box::new(PollWidget {
                name: self.name,
                width: self.state.lock().unwrap().width,
                state: Arc::clone(&self.state),
                order: Arc::clone(&self.order),
            })
        });
        ctx.children(|ctx| {
            for child in &self.children {
                ctx.child_with_z_index(child, (), child.z_index);
            }
        });
        (widget, self.apply_dirty)
    }
}

impl Widget for PollWidget {
    type V = PollView;

    fn poll(&mut self, widget: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        let ctx = &mut pass.context();
        if !widget.declared {
            return widget.default_effect();
        }
        self.order.lock().unwrap().push(self.name);
        let mut state = self.state.lock().unwrap();
        self.width = state.width;
        state.scopes.push((ctx.frame_time(), ctx.viewport_size()));
        let response = state.response;
        let replace = state.replace.take();
        drop(state);
        if let Some(children) = replace {
            pass.children(|c| {
                for child in &children {
                    c.child_with_z_index(child, (), child.z_index);
                }
            });
        }
        widget.effect(response.dirty, response.next_poll)
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        self.state.lock().unwrap().measures += 1;
        let mut width = self.width;
        children.for_each(|_, mut child| width += child.measure(constraints, ctx).preferred.x);
        Measured::exact(Bounds {
            x: width,
            ..bounds()
        })
    }

    fn layout(&mut self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        self.state.lock().unwrap().layouts += 1;
        let mut x = 0.0;
        children.for_each(|_, mut child| {
            let measured = child.measure(Constraints::default(), ctx).preferred;
            child.layout(
                Position {
                    bounds: measured,
                    affine: translation(x, 0.0, 0.0),
                },
                ctx,
            );
            x += measured.x;
        });
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for PollWidget {}

impl WidgetRender for PollWidget {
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
fn poll_reports_descendant_apply_and_stacking_changes_without_invalidating_parent_draws() {
    let order = Arc::default();
    let root = PollView::new("root", vec![tree_view(&order)], &order);
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();

    let mut updated = tree_view(&order);
    updated.children[0].apply_dirty = Dirty::RENDER;
    root.state.lock().unwrap().replace = Some(vec![updated]);
    assert_eq!(ui.poll(env).dirty, Dirty::RENDER);
    ui.render(env).unwrap();

    let mut reordered = tree_view(&order);
    reordered.children[0].z_index = 1;
    root.state.lock().unwrap().replace = Some(vec![reordered]);
    assert_eq!(ui.poll(env).dirty, Dirty::RENDER);
    ui.render(env).unwrap();
    let parent = &root.children[0];
    for (view, renders) in [
        (&root, 1),
        (parent, 1),
        (&parent.children[0], 2),
        (&parent.children[1], 1),
    ] {
        let state = view.state.lock().unwrap();
        assert_eq!((state.layouts, state.renders), (1, renders));
    }
    assert_eq!(ui.poll(env).dirty, Dirty::empty());
}

#[test]
fn full_poll_visits_cached_widgets_in_preorder_without_invalidating_them() {
    let order = Arc::default();
    let mut view = tree_view(&order);
    view.children[0].z_index = 1;
    let mut ui = StandaloneUi::new();
    let time = Instant::now();
    let env = FrameEnv::default().with_frame_time(time);
    ui.update(&view, env);
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();

    order.lock().unwrap().clear();
    let result = ui.poll(env);
    assert_eq!(result, PollSummary::default());
    assert_eq!(*order.lock().unwrap(), ["parent", "leaf", "sibling"]);
    let first = child_at(&ui.tree, root, 0);
    let first_placement = ui.tree.node_ref(first).unwrap().placement().unwrap();
    assert_eq!(first_placement.affine()[(0, 3)], 0.0);
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    for view in [&view, &view.children[0], &view.children[1]] {
        let state = view.state.lock().unwrap();
        assert_eq!((state.measures, state.layouts, state.renders), (1, 1, 1));
        assert_eq!(state.scopes.len(), 2);
        assert_eq!(state.scopes[1].0, time);
    }
}

#[test]
fn poll_invalidates_only_local_drawing_and_applies_layout_before_the_same_frame() {
    let order = Arc::default();
    let view = tree_view(&order);
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    ui.update(&view, env);
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    let leaf = child_at(&ui.tree, root, 0);
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();

    view.children[0].state.lock().unwrap().response.dirty = Dirty::RENDER;
    assert_eq!(ui.poll(env).dirty, Dirty::RENDER);
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    assert_eq!(view.state.lock().unwrap().renders, 1);
    assert_eq!(view.children[0].state.lock().unwrap().renders, 2);
    assert_eq!(view.children[1].state.lock().unwrap().renders, 1);
    assert_eq!(view.children[0].state.lock().unwrap().layouts, 1);

    {
        let mut state = view.children[0].state.lock().unwrap();
        state.width = 25.0;
        state.response.dirty = Dirty::LAYOUT;
    }
    assert_eq!(ui.poll(env).dirty, Dirty::LAYOUT);
    assert!(!ui.tree.node_ref(root).unwrap().caches().has_measure());
    assert!(ui.tree.node_ref(leaf).unwrap().caches().has_render());
    assert_eq!(
        measure_test(&mut ui, root, Constraints::default(), env).x,
        45.0
    );
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
    assert_eq!(
        ui.tree
            .node_ref(leaf)
            .unwrap()
            .placement()
            .unwrap()
            .bounds()
            .x,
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
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_frame_time(now);
    ui.update(&view, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(early));
    view.state.lock().unwrap().response.next_poll = NextPoll::Poll;
    assert_eq!(ui.poll(env).next_poll, NextPoll::Poll);
    for view in [&view, &view.children[0], &view.children[1]] {
        view.state.lock().unwrap().response.next_poll = NextPoll::Wait;
    }
    assert_eq!(ui.poll(env).next_poll, NextPoll::Wait);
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
    let _ = ui.poll_window(outer_id, now).unwrap();
    assert!(order.lock().unwrap().is_empty());
    let _ = ui.poll_window(inner_id, now).unwrap();
    assert_eq!(*order.lock().unwrap(), ["inner"]);
    order.lock().unwrap().clear();
    state.lock().unwrap().scopes.clear();

    with_outer_ui(ui.tree_mut(), |outer| {
        measure_test(outer, outside, Constraints::default(), env);
        outer.layout(bounds(), env);
    });
    ui.measure_window_node(outer_id, outer_content, Constraints::default(), now);
    ui.layout_window(outer_id, now);
    ui.layout_window(inner_id, now);
    with_outer_ui(ui.tree_mut(), |outer| {
        assert_eq!(outer.poll(env), PollSummary::default());
    });
    assert_eq!(ui.poll_window(outer_id, now), Some(PollSummary::default()));
    assert!(order.lock().unwrap().is_empty());

    state.lock().unwrap().response.dirty = Dirty::LAYOUT;
    assert_eq!(ui.poll_window(inner_id, now).unwrap().dirty, Dirty::LAYOUT);
    assert_eq!(*order.lock().unwrap(), ["inner"]);
    assert_eq!(state.lock().unwrap().scopes, [(now, [240.0, 120.0])]);
    assert!(!ui.tree().node_ref(inner).unwrap().caches().has_layout());
    for id in [outside, outer, outer_content] {
        assert!(ui.tree().node_ref(id).unwrap().caches().has_layout());
    }
    ui.clear();
    assert_eq!(ui.poll_window(inner_id, now), None);
    with_outer_ui(ui.tree_mut(), |outer| {
        assert_eq!(outer.poll(env), PollSummary::default());
    });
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
        type W = ParentWidget;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = widget.unwrap_or_else(|| {
                Box::new(ParentWidget {
                    child_width: 0.0,
                    drawn_widths: Arc::clone(&self.drawn_widths),
                })
            });
            ctx.children(|ctx| {
                ctx.child(&self.child);
            });
            (widget, Dirty::empty())
        }
    }

    impl Widget for ParentWidget {
        type V = Parent;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }

        fn layout(
            &mut self,
            _: Bounds,
            mut children: Children<'_>,
            ctx: &mut Context,
        ) -> LayoutEffect {
            let old_width = self.child_width;
            children.for_each(|_, mut child| {
                let bounds = child.measure(Constraints::default(), ctx).preferred;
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
                LayoutEffect::RenderChanged
            } else {
                LayoutEffect::Unchanged
            }
        }
    }

    impl WidgetInput for ParentWidget {}

    impl WidgetRender for ParentWidget {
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
    let mut ui = StandaloneUi::new();
    ui.update(&parent, env);
    let mut frame = || {
        let summary = ui.poll(env);
        ui.layout(bounds(), env);
        ui.render(env).unwrap();
        summary.dirty
    };

    assert_eq!(frame(), Dirty::LAYOUT);
    {
        let mut child = parent.child.state.lock().unwrap();
        child.width = 25.0;
        child.response.dirty = Dirty::LAYOUT;
    }
    assert_eq!(frame(), Dirty::LAYOUT);
    assert_eq!(*parent.drawn_widths.lock().unwrap(), [10.0, 25.0]);

    // The child still requests layout, but the parent's drawing geometry is now unchanged.
    assert_eq!(frame(), Dirty::LAYOUT);
    assert_eq!(parent.child.state.lock().unwrap().measures, 3);
    assert_eq!(*parent.drawn_widths.lock().unwrap(), [10.0, 25.0]);
}

#[test]
fn poll_reconciles_before_descent_and_collects_the_new_subtree_deadline() {
    let order = Arc::default();
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    let root = PollView::new("root", vec![PollView::new("old", vec![], &order)], &order);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let id = ui.tree.root().unwrap();
    let old = child_at(&ui.tree, id, 0);
    let next = PollView::new(
        "new",
        vec![PollView::new("grandchild", vec![], &order)],
        &order,
    );
    next.children[0].state.lock().unwrap().response.next_poll = NextPoll::Poll;
    // Same view type matches by occurrence, so clear the old list first.
    root.state.lock().unwrap().replace = Some(Vec::new());
    assert!(ui.poll(env).dirty.contains(Dirty::LAYOUT));
    assert!(ui.tree.node_ref(old).is_none());
    order.lock().unwrap().clear();
    root.state.lock().unwrap().replace = Some(vec![next]);
    let summary = ui.poll(env);
    assert_eq!(*order.lock().unwrap(), ["root", "new", "grandchild"]);
    assert_eq!(summary.next_poll, NextPoll::Poll);
    assert!(summary.dirty.contains(Dirty::LAYOUT));
    assert!(!ui.tree.node_ref(id).unwrap().caches().has_layout());
    ui.layout(bounds(), env);
    ui.render(env).unwrap();
}
