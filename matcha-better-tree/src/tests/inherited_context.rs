#![allow(clippy::unwrap_used)]

use std::any::TypeId;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use matcha_window::event::device_event::{ElementState, mouse_input::PhysicalMouseButton};
use matcha_window::headless_interface::HeadlessEventLoop;
use matcha_window::window::CursorIcon;
use web_time::Instant;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::layer::{Background, Overlay};
use crate::provide::{InheritedScope, Provide, ProvidedValue};
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};

/// Deliberately NOT `Clone` to verify `Provide<T, V>` does not require `T: Clone`.
#[derive(Debug, PartialEq, Eq)]
struct NonCloneToken(i32);

#[derive(Debug, PartialEq, Eq)]
struct OtherToken(u32);

#[derive(Default)]
struct ProbeLog {
    stages: Vec<(&'static str, Option<i32>)>,
    measure_calls: usize,
    layout_calls: usize,
    render_calls: usize,
    hit_test_calls: usize,
    cursor_calls: usize,
    ime_calls: usize,
    notify_events: Vec<(WidgetEvent, Option<i32>)>,
}

#[derive(Clone)]
struct FullProbeView {
    key: Option<u64>,
    log: Arc<Mutex<ProbeLog>>,
    read_in_measure: bool,
    read_in_layout: bool,
    read_in_render: bool,
    read_other_in_render: bool,
    size_from_token: bool,
    focusable: bool,
    ime_from_token: bool,
    cursor_from_token: bool,
}

impl FullProbeView {
    fn new(log: Arc<Mutex<ProbeLog>>) -> Self {
        Self {
            key: None,
            log,
            read_in_measure: true,
            read_in_layout: true,
            read_in_render: true,
            read_other_in_render: false,
            size_from_token: false,
            focusable: true,
            ime_from_token: true,
            cursor_from_token: true,
        }
    }

    fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    fn reading(mut self, measure: bool, layout: bool, render: bool) -> Self {
        self.read_in_measure = measure;
        self.read_in_layout = layout;
        self.read_in_render = render;
        self
    }

    fn with_other_in_render(mut self) -> Self {
        self.read_other_in_render = true;
        self
    }

    fn with_size_from_token(mut self) -> Self {
        self.size_from_token = true;
        self
    }
}

struct FullProbeWidget {
    log: Arc<Mutex<ProbeLog>>,
    read_in_measure: bool,
    read_in_layout: bool,
    read_in_render: bool,
    read_other_in_render: bool,
    size_from_token: bool,
    focusable: bool,
    ime_from_token: bool,
    cursor_from_token: bool,
}

fn read_token(ctx: &mut Context) -> Option<i32> {
    ctx.inherited::<NonCloneToken>().map(|v| v.0)
}

impl View for FullProbeView {
    type W = FullProbeWidget;
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            let cx = &mut ctx.context();
            widget.log = Arc::clone(&self.log);
            widget.read_in_measure = self.read_in_measure;
            widget.read_in_layout = self.read_in_layout;
            widget.read_in_render = self.read_in_render;
            widget.read_other_in_render = self.read_other_in_render;
            widget.size_from_token = self.size_from_token;
            widget.focusable = self.focusable;
            widget.ime_from_token = self.ime_from_token;
            widget.cursor_from_token = self.cursor_from_token;
            let val = read_token(cx);
            widget.log.lock().unwrap().stages.push(("update", val));
            widget
        } else {
            let val = read_token(&mut ctx.context());
            self.log.lock().unwrap().stages.push(("build", val));
            Box::new(FullProbeWidget {
                log: Arc::clone(&self.log),
                read_in_measure: self.read_in_measure,
                read_in_layout: self.read_in_layout,
                read_in_render: self.read_in_render,
                read_other_in_render: self.read_other_in_render,
                size_from_token: self.size_from_token,
                focusable: self.focusable,
                ime_from_token: self.ime_from_token,
                cursor_from_token: self.cursor_from_token,
            })
        };
        (widget, Dirty::empty())
    }
}

impl Widget for FullProbeWidget {
    type V = FullProbeView;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        let ctx = &mut pass.context();
        let val = read_token(ctx);
        self.log.lock().unwrap().stages.push(("poll", val));
        state.default_effect()
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, ctx: &mut Context) -> Measured {
        let val = if self.read_in_measure {
            read_token(ctx)
        } else {
            None
        };
        let mut log = self.log.lock().unwrap();
        log.measure_calls += 1;
        log.stages.push(("measure", val));
        let width = if self.size_from_token {
            val.unwrap_or(10) as f32
        } else {
            50.0
        };
        Measured::exact(Bounds::xy(width, 20.0))
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        let val = if self.read_in_layout {
            read_token(ctx)
        } else {
            None
        };
        let mut log = self.log.lock().unwrap();
        log.layout_calls += 1;
        log.stages.push(("layout", val));
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for FullProbeWidget {
    fn preview_input(&mut self, _: Bounds, _: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        let val = read_token(ctx);
        self.log.lock().unwrap().stages.push(("preview_input", val));
        InputEffect::default()
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        let val = read_token(ctx);
        self.log.lock().unwrap().stages.push(("input", val));
        InputEffect::default()
    }

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
        let val = read_token(ctx);
        let mut log = self.log.lock().unwrap();
        log.stages.push(("notify", val));
        log.notify_events.push((event, val));
        Dirty::empty()
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            focus: if self.focusable {
                FocusPolicy::TabStop
            } else {
                FocusPolicy::None
            },
            ..Default::default()
        }
    }

    fn cursor(&self, _: Bounds, _: MouseRay, ctx: &mut Context) -> Option<CursorIcon> {
        let val = read_token(ctx);
        let mut log = self.log.lock().unwrap();
        log.cursor_calls += 1;
        log.stages.push(("cursor", val));
        if !self.cursor_from_token {
            return None;
        }
        Some(match val {
            Some(1) => CursorIcon::Pointer,
            Some(2) => CursorIcon::Text,
            _ => CursorIcon::Crosshair,
        })
    }

    fn ime(&self, _: Bounds, ctx: &mut Context) -> Option<Rect3> {
        let val = read_token(ctx);
        let mut log = self.log.lock().unwrap();
        log.ime_calls += 1;
        log.stages.push(("ime", val));
        if !self.ime_from_token {
            return None;
        }
        let x = val.unwrap_or(0) as f32;
        Some(Rect3::xy([x, 0.0], [10.0, 20.0]))
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<f32> {
        let val = read_token(ctx);
        let mut log = self.log.lock().unwrap();
        log.hit_test_calls += 1;
        log.stages.push(("hit_test", val));
        ray.hit_xy(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
    }
}

impl WidgetRender for FullProbeWidget {
    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        let val = if self.read_in_render {
            read_token(ctx)
        } else {
            None
        };
        if self.read_other_in_render {
            let _ = ctx.inherited::<OtherToken>();
        }
        let mut log = self.log.lock().unwrap();
        log.render_calls += 1;
        log.stages.push(("render", val));
        Draw::default()
    }
}

/// Simple multi-child layout box that measures and places each participating child.
struct StackView<C: View> {
    key: Option<u64>,
    children: Vec<C>,
    provided: Option<(Arc<NonCloneToken>, C)>,
    measure_children_in_layout: bool,
    measure_calls: Arc<AtomicUsize>,
    layout_calls: Arc<AtomicUsize>,
    render_calls: Arc<AtomicUsize>,
    last_measured_widths: Arc<Mutex<Vec<f32>>>,
}

impl<C: View> StackView<C> {
    fn new(children: Vec<C>) -> Self {
        Self {
            key: None,
            children,
            provided: None,
            measure_children_in_layout: true,
            measure_calls: Arc::new(AtomicUsize::new(0)),
            layout_calls: Arc::new(AtomicUsize::new(0)),
            render_calls: Arc::new(AtomicUsize::new(0)),
            last_measured_widths: Arc::default(),
        }
    }

    fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    fn measure_in_layout(mut self, enabled: bool) -> Self {
        self.measure_children_in_layout = enabled;
        self
    }
}

struct StackWidget<C: View> {
    measure_children_in_layout: bool,
    measure_calls: Arc<AtomicUsize>,
    layout_calls: Arc<AtomicUsize>,
    render_calls: Arc<AtomicUsize>,
    last_measured_widths: Arc<Mutex<Vec<f32>>>,
    _child: PhantomData<fn() -> C>,
}

impl<C: View> View for StackView<C> {
    type W = StackWidget<C>;
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            widget.measure_children_in_layout = self.measure_children_in_layout;
            widget.measure_calls = Arc::clone(&self.measure_calls);
            widget.layout_calls = Arc::clone(&self.layout_calls);
            widget.render_calls = Arc::clone(&self.render_calls);
            widget.last_measured_widths = Arc::clone(&self.last_measured_widths);
            widget
        } else {
            Box::new(StackWidget::<C> {
                measure_children_in_layout: self.measure_children_in_layout,
                measure_calls: Arc::clone(&self.measure_calls),
                layout_calls: Arc::clone(&self.layout_calls),
                render_calls: Arc::clone(&self.render_calls),
                last_measured_widths: Arc::clone(&self.last_measured_widths),
                _child: PhantomData,
            })
        };
        ctx.children(|ctx| {
            if let Some((value, child)) = &self.provided {
                ctx.declare_provided(ProvidedValue::new(Arc::clone(value)), child);
            }
            for child in &self.children {
                ctx.child(child);
            }
        });
        (widget, Dirty::empty())
    }
}

impl<C: View> Widget for StackWidget<C> {
    type V = StackView<C>;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        self.measure_calls.fetch_add(1, Ordering::Relaxed);
        let mut total_x = 0.0_f32;
        let mut max_y = 0.0_f32;
        children.for_each(|_, mut child| {
            let m = child.measure(constraints, ctx).preferred;
            total_x += m.x;
            max_y = max_y.max(m.y);
        });
        Measured::exact(Bounds::xy(total_x, max_y))
    }

    fn layout(&mut self, bounds: Bounds, mut children: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        self.layout_calls.fetch_add(1, Ordering::Relaxed);
        let mut widths = Vec::new();
        let measure_in_layout = self.measure_children_in_layout;
        children.for_each(|_, mut child| {
            let child_bounds = if measure_in_layout {
                let m = child.measure(Constraints::default(), ctx).preferred;
                widths.push(m.x);
                m
            } else {
                bounds
            };
            child.layout(
                Position {
                    bounds: child_bounds,
                    affine: Matrix4::identity(),
                },
                ctx,
            );
        });
        *self.last_measured_widths.lock().unwrap() = widths;
        LayoutEffect::Unchanged
    }
}

impl<C: View> WidgetInput for StackWidget<C> {}

impl<C: View> WidgetRender for StackWidget<C> {
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.render_calls.fetch_add(1, Ordering::Relaxed);
        Draw::default()
    }
}

/// Wrapper hosting a single `Overlay` or `Background` portal next to a normal child.
struct PortalWrapper<N: View, P: View> {
    normal: N,
    overlay: Option<Overlay<P>>,
    background: Option<Background<P>>,
    layout_calls: Arc<AtomicUsize>,
    render_calls: Arc<AtomicUsize>,
}

struct PortalWrapperWidget<N: View, P: View> {
    layout_calls: Arc<AtomicUsize>,
    render_calls: Arc<AtomicUsize>,
    _types: PhantomData<fn() -> (N, P)>,
}

impl<N: View, P: View> View for PortalWrapper<N, P> {
    type W = PortalWrapperWidget<N, P>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            widget.layout_calls = Arc::clone(&self.layout_calls);
            widget.render_calls = Arc::clone(&self.render_calls);
            widget
        } else {
            Box::new(PortalWrapperWidget {
                layout_calls: Arc::clone(&self.layout_calls),
                render_calls: Arc::clone(&self.render_calls),
                _types: PhantomData,
            })
        };
        ctx.children(|ctx| {
            ctx.child(&self.normal);
            if let Some(overlay) = &self.overlay {
                ctx.child(overlay);
            }
            if let Some(background) = &self.background {
                ctx.child(background);
            }
        });
        (widget, Dirty::empty())
    }
}

impl<N: View, P: View> Widget for PortalWrapperWidget<N, P> {
    type V = PortalWrapper<N, P>;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        let mut measured = Measured::default();
        children.for_each(|_, mut child| {
            measured = child.measure(constraints, ctx);
        });
        measured
    }

    fn layout(&mut self, bounds: Bounds, mut children: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        self.layout_calls.fetch_add(1, Ordering::Relaxed);
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds,
                    affine: Matrix4::identity(),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }
}

impl<N: View, P: View> WidgetInput for PortalWrapperWidget<N, P> {}

impl<N: View, P: View> WidgetRender for PortalWrapperWidget<N, P> {
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.render_calls.fetch_add(1, Ordering::Relaxed);
        Draw::default()
    }
}

fn find_by_key(tree: &Tree, key: u64) -> NodeId {
    tree.nodes()
        .iter()
        .find_map(|(id, node)| node.has_key(key).then_some(id))
        .unwrap()
}

#[test]
fn provide_propagates_non_clone_value_across_all_callbacks() {
    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let view = |val: i32| {
        Provide::new(
            NonCloneToken(val),
            FullProbeView::new(Arc::clone(&log)).with_key(10),
        )
        .with_key(1)
        .with_label("token-provider")
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 100.0]);

    ui.update(&view(1), env);
    let root = ui.tree.root().unwrap();
    assert_eq!(
        ui.tree.node_ref(root).unwrap().label(),
        Some("token-provider")
    );
    assert_eq!(ui.tree.node_ref(root).unwrap().explicit_key(), Some(1));

    // Update with same value exercises update callback with value 1.
    ui.update(&view(1), env);
    let _ = ui.poll(env);
    let measured = measure_test(&mut ui, root, Constraints::default(), env);
    assert_eq!(measured, Bounds::xy(50.0, 20.0));
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();

    // Pointer press hits probe (via Provide HitPolicy::PASSTHROUGH), focuses it, triggers
    // hit_test, notify (hover, press, focus), preview_input, input, cursor, ime.
    let press = mouse_click_event(
        10.0,
        10.0,
        PhysicalMouseButton::Left,
        ElementState::Pressed(0),
    );
    let _ = ui.input(&press, env);

    assert_eq!(ui.cursor_icon(), CursorIcon::Pointer);
    assert_eq!(
        ui.ime_cursor_area(),
        Some(ScreenRect {
            position: [1.0, 0.0],
            size: [10.0, 20.0],
        })
    );

    let stages = log.lock().unwrap().stages.clone();
    for expected_stage in [
        "build",
        "update",
        "poll",
        "measure",
        "layout",
        "render",
        "hit_test",
        "notify",
        "preview_input",
        "input",
        "cursor",
        "ime",
    ] {
        assert!(
            stages.iter().any(|&(s, v)| s == expected_stage && v == Some(1)),
            "expected stage `{expected_stage}` to observe Some(1); got {stages:?}"
        );
    }

    // Update to value 2 and verify all passes observe 2 (including cursor & IME).
    log.lock().unwrap().stages.clear();
    ui.update(&view(2), env);
    let _ = ui.poll(env);
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    let move_ev = mouse_event(10.0, 10.0);
    let _ = ui.input(&move_ev, env);

    assert_eq!(ui.cursor_icon(), CursorIcon::Text);
    assert_eq!(
        ui.ime_cursor_area(),
        Some(ScreenRect {
            position: [2.0, 0.0],
            size: [10.0, 20.0],
        })
    );
    let stages = log.lock().unwrap().stages.clone();
    for expected_stage in [
        "update",
        "poll",
        "measure",
        "layout",
        "render",
        "hit_test",
        "preview_input",
        "input",
        "cursor",
        "ime",
    ] {
        assert!(
            stages.iter().any(|&(s, v)| s == expected_stage && v == Some(2)),
            "expected stage `{expected_stage}` to observe Some(2); got {stages:?}"
        );
    }
}

#[test]
fn selective_invalidation_isolates_measure_layout_render_and_non_readers() {
    let log_measure = Arc::new(Mutex::new(ProbeLog::default()));
    let log_layout = Arc::new(Mutex::new(ProbeLog::default()));
    let log_render = Arc::new(Mutex::new(ProbeLog::default()));
    let log_other = Arc::new(Mutex::new(ProbeLog::default()));
    let log_idle = Arc::new(Mutex::new(ProbeLog::default()));

    let parent_measure_calls = Arc::new(AtomicUsize::new(0));
    let parent_layout_calls = Arc::new(AtomicUsize::new(0));
    let parent_render_calls = Arc::new(AtomicUsize::new(0));

    let make_view = |token: i32, other: u32, measure_in_layout: bool| {
        let mut stack = StackView::new(vec![
            FullProbeView::new(Arc::clone(&log_measure))
                .with_key(10)
                .reading(true, false, false),
            FullProbeView::new(Arc::clone(&log_layout))
                .with_key(20)
                .reading(false, true, false),
            FullProbeView::new(Arc::clone(&log_render))
                .with_key(30)
                .reading(false, false, true),
            FullProbeView::new(Arc::clone(&log_other))
                .with_key(40)
                .reading(false, false, false)
                .with_other_in_render(),
            FullProbeView::new(Arc::clone(&log_idle))
                .with_key(50)
                .reading(false, false, false),
        ])
        .with_key(1)
        .measure_in_layout(measure_in_layout);
        stack.measure_calls = Arc::clone(&parent_measure_calls);
        stack.layout_calls = Arc::clone(&parent_layout_calls);
        stack.render_calls = Arc::clone(&parent_render_calls);

        Provide::new(OtherToken(other), Provide::new(NonCloneToken(token), stack))
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([300.0, 100.0]);

    ui.update(&make_view(1, 100, false), env);
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(Bounds::xy(300.0, 100.0), env);
    ui.render(env).unwrap();

    // Non-reader has zero inherited dependencies (no heap allocation in ReadDeps).
    let idle_caches = ui
        .tree
        .node_ref(find_by_key(&ui.tree, 50))
        .unwrap()
        .caches();
    assert_eq!(idle_caches.measure_inherited_deps(), Some(&[][..]));
    assert_eq!(idle_caches.layout_inherited_deps(), Some(&[][..]));
    assert_eq!(idle_caches.render_inherited_deps(), Some(&[][..]));

    // Changing NonCloneToken must selectively invalidate each cache according to its reads.
    ui.update(&make_view(2, 100, false), env);

    let warm = |tree: &Tree, key: u64| {
        let c = tree.node_ref(find_by_key(tree, key)).unwrap().caches();
        (c.has_measure(), c.has_layout(), c.has_render())
    };
    assert_eq!(warm(&ui.tree, 10), (false, true, true)); // measure only
    assert_eq!(warm(&ui.tree, 20), (true, false, true)); // layout only
    assert_eq!(warm(&ui.tree, 30), (true, true, false)); // render only
    assert_eq!(warm(&ui.tree, 40), (true, true, true)); // reads OtherToken, not NonCloneToken
    assert_eq!(warm(&ui.tree, 50), (true, true, true)); // reads nothing

    // Re-run passes and verify call counts incremented ONLY where invalidated.
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(Bounds::xy(300.0, 100.0), env);
    ui.render(env).unwrap();

    assert_eq!(log_measure.lock().unwrap().measure_calls, 2);
    assert_eq!(log_measure.lock().unwrap().layout_calls, 1);
    assert_eq!(log_measure.lock().unwrap().render_calls, 1);

    assert_eq!(log_layout.lock().unwrap().measure_calls, 1);
    assert_eq!(log_layout.lock().unwrap().layout_calls, 2);
    assert_eq!(log_layout.lock().unwrap().render_calls, 1);

    assert_eq!(log_render.lock().unwrap().measure_calls, 1);
    assert_eq!(log_render.lock().unwrap().layout_calls, 1);
    assert_eq!(log_render.lock().unwrap().render_calls, 2);

    assert_eq!(log_other.lock().unwrap().render_calls, 1);
    assert_eq!(log_idle.lock().unwrap().measure_calls, 1);
    assert_eq!(log_idle.lock().unwrap().layout_calls, 1);
    assert_eq!(log_idle.lock().unwrap().render_calls, 1);
    assert_eq!(parent_render_calls.load(Ordering::Relaxed), 1);

    // Now change ONLY OtherToken: only key 40's render is invalidated; parent layout stays warm!
    ui.update(&make_view(2, 200, false), env);
    assert_eq!(warm(&ui.tree, 1), (true, true, true));
    assert_eq!(warm(&ui.tree, 10), (true, true, true));
    assert_eq!(warm(&ui.tree, 20), (true, true, true));
    assert_eq!(warm(&ui.tree, 30), (true, true, true));
    assert_eq!(warm(&ui.tree, 40), (true, true, false));
    assert_eq!(warm(&ui.tree, 50), (true, true, true));

    ui.layout(Bounds::xy(300.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(parent_layout_calls.load(Ordering::Relaxed), 2); // did NOT re-run
    assert_eq!(log_other.lock().unwrap().render_calls, 2);
    assert_eq!(log_render.lock().unwrap().render_calls, 2);
}

#[test]
fn a_widget_can_stop_providing_an_inherited_value() {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    let mut view = StackView::new(Vec::new());
    let child = FullProbeView::new(Arc::default()).with_key(10);
    view.provided = Some((Arc::new(NonCloneToken(1)), child));
    ui.update(&view, env);
    let leaf = find_by_key(&ui.tree, 10);

    view.provided = None;
    ui.update(&view, env);
    let _ = ui.poll(env);
    assert!(ui.tree.node_ref(leaf).is_none());
}

#[test]
fn equal_value_and_shared_arc_trigger_zero_invalidation() {
    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 100.0]);

    let shared = Arc::new(NonCloneToken(42));
    let view_shared = Provide::shared(
        Arc::clone(&shared),
        FullProbeView::new(Arc::clone(&log)).with_key(10),
    );
    ui.update(&view_shared, env);
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();

    // Update with a fresh Arc carrying an equal value (PartialEq): zero invalidation.
    let view_equal = Provide::new(
        NonCloneToken(42),
        FullProbeView::new(Arc::clone(&log)).with_key(10),
    );
    ui.update(&view_equal, env);
    let leaf = find_by_key(&ui.tree, 10);
    let scope = InheritedScope::resolve_ancestors(&ui.tree, leaf);
    assert!(std::ptr::eq(
        scope.get::<NonCloneToken>().unwrap(),
        shared.as_ref()
    ));
    let c = ui.tree.node_ref(leaf).unwrap().caches();
    assert!(c.has_measure());
    assert!(c.has_layout());
    assert!(c.has_render());

    // Update again with the same Arc pointer via Provide::shared: zero invalidation.
    ui.update(&view_shared, env);
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();

    let log = log.lock().unwrap();
    assert_eq!(log.measure_calls, 1);
    assert_eq!(log.layout_calls, 1);
    assert_eq!(log.render_calls, 1);
}

#[test]
fn shadowing_isolates_outer_updates_and_inner_change_remeasures_parent() {
    let inner_log = Arc::new(Mutex::new(ProbeLog::default()));
    let outer_box_measures = Arc::new(AtomicUsize::new(0));
    let outer_box_layouts = Arc::new(AtomicUsize::new(0));
    let outer_box_widths = Arc::new(Mutex::new(Vec::new()));

    let make_view = |outer_val: i32, inner_val: i32| {
        let inner = Provide::new(
            NonCloneToken(inner_val),
            FullProbeView::new(Arc::clone(&inner_log))
                .with_key(30)
                .reading(true, false, true)
                .with_size_from_token(),
        )
        .with_key(20);
        let mut outer_box = StackView::new(vec![inner]).with_key(10);
        outer_box.measure_calls = Arc::clone(&outer_box_measures);
        outer_box.layout_calls = Arc::clone(&outer_box_layouts);
        outer_box.last_measured_widths = Arc::clone(&outer_box_widths);
        Provide::new(NonCloneToken(outer_val), outer_box).with_key(1)
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([300.0, 100.0]);

    ui.update(&make_view(100, 25), env);
    let _ = ui.poll(env);
    let root = ui.tree.root().unwrap();
    assert_eq!(
        measure_test(&mut ui, root, Constraints::default(), env).x,
        25.0
    );
    ui.layout(Bounds::xy(300.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(*outer_box_widths.lock().unwrap(), vec![25.0]);

    // Shadowing isolation: OuterBox's measure/layout deps must NOT contain NonCloneToken.
    let outer_box_caches = ui
        .tree
        .node_ref(find_by_key(&ui.tree, 10))
        .unwrap()
        .caches();
    assert!(
        !outer_box_caches
            .measure_inherited_deps()
            .unwrap()
            .contains(&TypeId::of::<NonCloneToken>())
    );
    assert!(
        !outer_box_caches
            .layout_inherited_deps()
            .unwrap()
            .contains(&TypeId::of::<NonCloneToken>())
    );

    // Changing outer Provide<NonCloneToken> MUST NOT invalidate OuterBox, InnerProvide, or InnerLeaf!
    ui.update(&make_view(999, 25), env);
    for key in [10, 20, 30] {
        let c = ui
            .tree
            .node_ref(find_by_key(&ui.tree, key))
            .unwrap()
            .caches();
        assert!(c.has_measure(), "key {key} measure spuriously invalidated");
        assert!(c.has_layout(), "key {key} layout spuriously invalidated");
        assert!(c.has_render(), "key {key} render spuriously invalidated");
    }
    measure_test(&mut ui, root, Constraints::default(), env);
    ui.layout(Bounds::xy(300.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(outer_box_measures.load(Ordering::Relaxed), 1);
    assert_eq!(outer_box_layouts.load(Ordering::Relaxed), 1);
    assert_eq!(inner_log.lock().unwrap().measure_calls, 1);
    assert_eq!(inner_log.lock().unwrap().render_calls, 1);

    // Changing inner Provide<NonCloneToken> from 25 -> 60 MUST re-measure InnerLeaf AND OuterBox!
    ui.update(&make_view(999, 60), env);
    assert_eq!(
        measure_test(&mut ui, root, Constraints::default(), env).x,
        60.0
    );
    ui.layout(Bounds::xy(300.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(*outer_box_widths.lock().unwrap(), vec![60.0]);
    assert_eq!(outer_box_measures.load(Ordering::Relaxed), 2);
    assert_eq!(outer_box_layouts.load(Ordering::Relaxed), 2);
    assert_eq!(inner_log.lock().unwrap().measure_calls, 2);
    assert_eq!(inner_log.lock().unwrap().render_calls, 2);
}

#[test]
fn replacing_or_removing_shadowing_provide_restores_outer_and_inserting_provide_invalidates_adopted_child() {
    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 100.0]);

    // Step 1: Keyed wrapper (key=2) has NO Provide; adopted child (key=10) reads None.
    let without_provide = StackView::new(vec![
        FullProbeView::new(Arc::clone(&log))
            .with_key(10)
            .reading(false, false, true),
    ])
    .with_key(2);
    ui.update(&without_provide, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(log.lock().unwrap().render_calls, 1);
    assert!(
        log.lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v.is_none())
    );
    let leaf_id = find_by_key(&ui.tree, 10);

    // Step 2: Replace key=2 with Provide(NonCloneToken(7)), adopting key=10!
    // Even though key=10 previously saw None, its TypeId read was recorded -> invalidated!
    log.lock().unwrap().stages.clear();
    let with_provide = Provide::new(
        NonCloneToken(7),
        FullProbeView::new(Arc::clone(&log))
            .with_key(10)
            .reading(false, false, true),
    )
    .with_key(2);
    ui.update(&with_provide, env);
    let _ = ui.poll(env);
    assert_eq!(find_by_key(&ui.tree, 10), leaf_id);
    assert!(!ui.tree.node_ref(leaf_id).unwrap().caches().has_render());
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(log.lock().unwrap().render_calls, 2);
    assert!(
        log.lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(7))
    );

    // Step 3: Put under OuterProvide(100) with inner shadowing Provide(7) at key=2, then replace
    // key=2 with non-Provide StackView adopting key=10 -> must restore outer value 100!
    let nested_shadow = Provide::new(
        NonCloneToken(100),
        Provide::new(
            NonCloneToken(7),
            FullProbeView::new(Arc::clone(&log))
                .with_key(10)
                .reading(false, false, true),
        )
        .with_key(2),
    );
    ui.update(&nested_shadow, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    let leaf_id = find_by_key(&ui.tree, 10);
    log.lock().unwrap().stages.clear();

    let shadow_removed = Provide::new(
        NonCloneToken(100),
        StackView::new(vec![
            FullProbeView::new(Arc::clone(&log))
                .with_key(10)
                .reading(false, false, true),
        ])
        .with_key(2),
    );
    ui.update(&shadow_removed, env);
    let _ = ui.poll(env);
    assert_eq!(find_by_key(&ui.tree, 10), leaf_id);
    assert!(!ui.tree.node_ref(leaf_id).unwrap().caches().has_render());
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    assert!(
        log.lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(100))
    );

    // Step 4: Replace Provide<NonCloneToken> at key=2 with Provide<OtherToken> adopting key=10.
    // Use distinct caches to detect missing invalidation of either type.
    let probe = || {
        FullProbeView::new(Arc::clone(&log))
            .with_key(10)
            .reading(false, true, false)
            .with_other_in_render()
    };
    let typed_a = Provide::new(NonCloneToken(55), probe()).with_key(2);
    ui.update(&typed_a, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    let leaf_id = find_by_key(&ui.tree, 10);
    let cached = ui.tree.node_ref(leaf_id).unwrap().caches();
    assert!(cached.has_layout() && cached.has_render());
    log.lock().unwrap().stages.clear();

    let typed_b = Provide::new(OtherToken(9), probe()).with_key(2);
    ui.update(&typed_b, env);
    let _ = ui.poll(env);
    assert_eq!(find_by_key(&ui.tree, 10), leaf_id);
    let cached = ui.tree.node_ref(leaf_id).unwrap().caches();
    assert!(!cached.has_layout());
    assert!(!cached.has_render());
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    assert!(
        log.lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "layout" && v.is_none())
    );
}

#[test]
fn overlay_and_background_portals_inherit_and_invalidate_live_without_invalidating_parent() {
    let overlay_log = Arc::new(Mutex::new(ProbeLog::default()));
    let bg_log = Arc::new(Mutex::new(ProbeLog::default()));
    let normal_log = Arc::new(Mutex::new(ProbeLog::default()));
    let wrapper_layouts = Arc::new(AtomicUsize::new(0));
    let wrapper_renders = Arc::new(AtomicUsize::new(0));

    let make_view = |token: i32| {
        Provide::new(
            NonCloneToken(token),
            PortalWrapper {
                normal: FullProbeView::new(Arc::clone(&normal_log))
                    .with_key(10)
                    .reading(false, false, false),
                overlay: Some(
                    Overlay::new(
                        FullProbeView::new(Arc::clone(&overlay_log))
                            .with_key(20)
                            .reading(false, true, true),
                    )
                    .with_key(200),
                ),
                background: Some(
                    Background::new(
                        FullProbeView::new(Arc::clone(&bg_log))
                            .with_key(30)
                            .reading(false, false, true),
                    )
                    .with_key(300),
                ),
                layout_calls: Arc::clone(&wrapper_layouts),
                render_calls: Arc::clone(&wrapper_renders),
            },
        )
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 100.0]);

    ui.update(&make_view(1), env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();

    // Pointer press hits the Overlay first (reverse paint order) and reads token 1.
    let press = mouse_click_event(
        10.0,
        10.0,
        PhysicalMouseButton::Left,
        ElementState::Pressed(0),
    );
    let _ = ui.input(&press, env);
    assert_eq!(ui.cursor_icon(), CursorIcon::Pointer);
    assert_eq!(
        ui.ime_cursor_area(),
        Some(ScreenRect {
            position: [1.0, 0.0],
            size: [10.0, 20.0],
        })
    );

    for (name, log) in [("overlay", &overlay_log), ("background", &bg_log)] {
        let stages = log.lock().unwrap().stages.clone();
        assert!(
            stages.iter().any(|&(s, v)| s == "build" && v == Some(1)),
            "{name} build: {stages:?}"
        );
        assert!(
            stages.iter().any(|&(s, v)| s == "poll" && v == Some(1)),
            "{name} poll: {stages:?}"
        );
        assert!(
            stages.iter().any(|&(s, v)| s == "render" && v == Some(1)),
            "{name} render: {stages:?}"
        );
    }

    // Update logical ancestor Provide(1 -> 2): Overlay and Background caches invalidate,
    // while non-reading logical parent (wrapper + normal) stays completely cached!
    overlay_log.lock().unwrap().stages.clear();
    bg_log.lock().unwrap().stages.clear();
    ui.update(&make_view(2), env);

    assert!(
        ui.tree
            .node_ref(find_by_key(&ui.tree, 10))
            .unwrap()
            .caches()
            .has_layout()
    );
    assert!(
        ui.tree
            .node_ref(find_by_key(&ui.tree, 10))
            .unwrap()
            .caches()
            .has_render()
    );
    assert!(
        !ui.tree
            .node_ref(find_by_key(&ui.tree, 20))
            .unwrap()
            .caches()
            .has_layout()
    );
    assert!(
        !ui.tree
            .node_ref(find_by_key(&ui.tree, 20))
            .unwrap()
            .caches()
            .has_render()
    );
    assert!(
        ui.tree
            .node_ref(find_by_key(&ui.tree, 30))
            .unwrap()
            .caches()
            .has_layout()
    );
    assert!(
        !ui.tree
            .node_ref(find_by_key(&ui.tree, 30))
            .unwrap()
            .caches()
            .has_render()
    );

    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    let _ = ui.input(&mouse_event(10.0, 10.0), env);

    assert_eq!(wrapper_layouts.load(Ordering::Relaxed), 1);
    assert_eq!(wrapper_renders.load(Ordering::Relaxed), 1);
    assert_eq!(overlay_log.lock().unwrap().layout_calls, 2);
    assert_eq!(overlay_log.lock().unwrap().render_calls, 2);
    assert_eq!(bg_log.lock().unwrap().render_calls, 2);
    assert_eq!(ui.cursor_icon(), CursorIcon::Text);
    assert_eq!(
        ui.ime_cursor_area(),
        Some(ScreenRect {
            position: [2.0, 0.0],
            size: [10.0, 20.0],
        })
    );
}

#[test]
fn nested_overlays_inherit_outer_and_shadowing_inner_provide() {
    let inner_overlay_log = Arc::new(Mutex::new(ProbeLog::default()));
    let outer_overlay_log = Arc::new(Mutex::new(ProbeLog::default()));
    let base_log = Arc::new(Mutex::new(ProbeLog::default()));

    let make_view = |outer_val: i32, inner_val: i32| {
        let dropdown = FullProbeView::new(Arc::clone(&inner_overlay_log))
            .with_key(30)
            .reading(false, true, true);
        let dialog = Provide::new(
            NonCloneToken(inner_val),
            PortalWrapper {
                normal: FullProbeView::new(Arc::clone(&outer_overlay_log))
                    .with_key(20)
                    .reading(false, true, true),
                overlay: Some(Overlay::new(dropdown).with_key(201)),
                background: None,
                layout_calls: Arc::new(AtomicUsize::new(0)),
                render_calls: Arc::new(AtomicUsize::new(0)),
            },
        );
        Provide::new(
            NonCloneToken(outer_val),
            PortalWrapper {
                normal: FullProbeView::new(Arc::clone(&base_log))
                    .with_key(10)
                    .reading(false, false, true),
                overlay: Some(Overlay::new(dialog).with_key(200)),
                background: None,
                layout_calls: Arc::new(AtomicUsize::new(0)),
                render_calls: Arc::new(AtomicUsize::new(0)),
            },
        )
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 100.0]);

    ui.update(&make_view(1, 2), env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();

    assert!(
        base_log
            .lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(1))
    );
    assert!(
        outer_overlay_log
            .lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(2))
    );
    assert!(
        inner_overlay_log
            .lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(2))
    );

    // Changing outer Provide(1 -> 10) invalidates base, but NOT shadowed dialog or dropdown!
    ui.update(&make_view(10, 2), env);
    assert!(
        !ui.tree
            .node_ref(find_by_key(&ui.tree, 10))
            .unwrap()
            .caches()
            .has_render()
    );
    assert!(
        ui.tree
            .node_ref(find_by_key(&ui.tree, 20))
            .unwrap()
            .caches()
            .has_render()
    );
    assert!(
        ui.tree
            .node_ref(find_by_key(&ui.tree, 30))
            .unwrap()
            .caches()
            .has_render()
    );
}

struct ThreeWindows<A: View, B: View, C: View>(Window<A>, Window<B>, Window<C>);
struct ThreeWindowsWidget<A: View, B: View, C: View>(PhantomData<fn() -> (A, B, C)>);

impl<A: View, B: View, C: View> View for ThreeWindows<A, B, C> {
    type W = ThreeWindowsWidget<A, B, C>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(ThreeWindowsWidget::<A, B, C>(PhantomData)));
        ctx.children(|ctx| {
            ctx.child(&self.0);
            ctx.child(&self.1);
            ctx.child(&self.2);
        });
        (widget, Dirty::empty())
    }
}

impl<A: View, B: View, C: View> Widget for ThreeWindowsWidget<A, B, C> {
    type V = ThreeWindows<A, B, C>;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        LayoutEffect::Unchanged
    }
}

impl<A: View, B: View, C: View> WidgetInput for ThreeWindowsWidget<A, B, C> {}

impl<A: View, B: View, C: View> WidgetRender for ThreeWindowsWidget<A, B, C> {}

#[test]
fn provide_selectively_invalidates_across_window_boundaries_and_respects_shadowing() {
    let win_a_log = Arc::new(Mutex::new(ProbeLog::default()));
    let win_b_log = Arc::new(Mutex::new(ProbeLog::default()));
    let shadowed_log = Arc::new(Mutex::new(ProbeLog::default()));

    let make_view = |root_val: i32, inner_val: i32| {
        Provide::new(
            NonCloneToken(root_val),
            ThreeWindows(
                Window::new(
                    FullProbeView::new(Arc::clone(&win_a_log))
                        .with_key(10)
                        .reading(true, true, true),
                )
                .with_key(1)
                .with_config(WindowConfig {
                    title: "A".into(),
                    inner_size: Some(Apply::Init([200, 100].into())),
                    ..WindowConfig::default()
                }),
                Window::new(
                    FullProbeView::new(Arc::clone(&win_b_log))
                        .with_key(20)
                        .reading(false, false, false),
                )
                .with_key(2)
                .with_config(WindowConfig {
                    title: "B".into(),
                    inner_size: Some(Apply::Init([200, 100].into())),
                    ..WindowConfig::default()
                }),
                Window::new(
                    Provide::new(
                        NonCloneToken(inner_val),
                        FullProbeView::new(Arc::clone(&shadowed_log))
                            .with_key(30)
                            .reading(false, false, true),
                    )
                    .with_key(31),
                )
                .with_key(3)
                .with_config(WindowConfig {
                    title: "C".into(),
                    inner_size: Some(Apply::Init([200, 100].into())),
                    ..WindowConfig::default()
                }),
            ),
        )
    };

    let event_loop = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&event_loop);
    let now = Instant::now();
    let mut ui = WindowedUi::new();

    ui.try_update(&make_view(1, 99), now, &mut open).unwrap();
    let id_a = super::windows::native_id(&ui, find_by_key(ui.tree(), 1));
    let id_b = super::windows::native_id(&ui, find_by_key(ui.tree(), 2));
    let id_c = super::windows::native_id(&ui, find_by_key(ui.tree(), 3));

    for id in [id_a, id_b, id_c] {
        let _ = ui.poll_window(id, now);
        ui.layout_window(id, now);
        ui.render_window(id, now).unwrap();
    }
    ui.measure_window_node(id_a, find_by_key(ui.tree(), 10), Constraints::default(), now);

    // Input, cursor, IME inside Window A observe root Provide value 1.
    let press = mouse_click_event(
        10.0,
        10.0,
        PhysicalMouseButton::Left,
        ElementState::Pressed(0),
    );
    let _ = ui.input_window(id_a, &press, now);
    assert_eq!(
        ui.windows().entry(id_a).unwrap().platform().cursor_icon(),
        CursorIcon::Pointer
    );
    assert_eq!(
        ui.windows()
            .entry(id_a)
            .unwrap()
            .platform()
            .ime_cursor_area(),
        Some(ScreenRect {
            position: [1.0, 0.0],
            size: [10.0, 20.0],
        })
    );

    // Window C saw shadowed value 99.
    assert!(
        shadowed_log
            .lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(99))
    );

    // The same value preserves every window's cached draw.
    ui.try_update(&make_view(1, 99), now, &mut open).unwrap();
    let has_draw = |ui: &WindowedUi, key| {
        let node = find_by_key(ui.tree(), key);
        ui.tree().node_ref(node).unwrap().caches().has_render()
    };
    let assert_clean_poll = |ui: &mut WindowedUi| {
        for id in [id_a, id_b, id_c] {
            assert!(ui.poll_window(id, now).unwrap().dirty.is_empty());
        }
    };
    assert_clean_poll(&mut ui);
    assert!([10, 20, 30].into_iter().all(|key| has_draw(&ui, key)));

    // A reads the outer value. B ignores it and C shadows it. App owns redraw requests.
    let redraws = || [id_a, id_b, id_c].map(|id| event_loop.redraw_request_count(id).unwrap());
    let before = redraws();
    ui.try_update(&make_view(2, 99), now, &mut open).unwrap();
    assert_eq!(redraws(), before);

    let caches_a = ui.tree().node_ref(find_by_key(ui.tree(), 10)).unwrap().caches();
    assert!(caches_a.has_measure());
    assert!(caches_a.has_layout());
    assert!(caches_a.has_render());

    // Crossing a window boundary only queues the change. A consumes it on redraw.
    assert_eq!(
        ui.poll_window(id_a, now).unwrap().dirty,
        Dirty::LAYOUT | Dirty::RENDER
    );
    let caches_a = ui.tree().node_ref(find_by_key(ui.tree(), 10)).unwrap().caches();
    assert!(!caches_a.has_measure());
    assert!(!caches_a.has_layout());
    assert!(!caches_a.has_render());

    let caches_b = ui.tree().node_ref(find_by_key(ui.tree(), 20)).unwrap().caches();
    assert!(caches_b.has_layout());
    assert!(caches_b.has_render());

    let caches_c = ui.tree().node_ref(find_by_key(ui.tree(), 30)).unwrap().caches();
    assert!(caches_c.has_layout());
    assert!(caches_c.has_render());

    assert_clean_poll(&mut ui);

    // Re-layout and re-render Window A; input/cursor/IME now see 2.
    ui.layout_window(id_a, now);
    ui.render_window(id_a, now).unwrap();
    let _ = ui.input_window(id_a, &mouse_event(10.0, 10.0), now);
    assert_eq!(
        ui.windows().entry(id_a).unwrap().platform().cursor_icon(),
        CursorIcon::Text
    );
    assert_eq!(
        ui.windows()
            .entry(id_a)
            .unwrap()
            .platform()
            .ime_cursor_area(),
        Some(ScreenRect {
            position: [2.0, 0.0],
            size: [10.0, 20.0],
        })
    );

    // Only C reads the inner value, and only during rendering.
    ui.try_update(&make_view(2, 42), now, &mut open).unwrap();
    assert_clean_poll(&mut ui);
    assert!(has_draw(&ui, 10));
    assert!(has_draw(&ui, 20));
    assert!(!has_draw(&ui, 30));
    ui.render_window(id_c, now).unwrap();
    assert!(
        shadowed_log
            .lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(42))
    );
}

#[test]
fn provide_inside_overlay_invalidates_overlay_without_reopening_outer_layout() {
    let overlay_log = Arc::new(Mutex::new(ProbeLog::default()));
    let normal_log = Arc::new(Mutex::new(ProbeLog::default()));
    let wrapper_layouts = Arc::new(AtomicUsize::new(0));

    let make_view = |overlay_val: i32| PortalWrapper {
        normal: FullProbeView::new(Arc::clone(&normal_log))
            .with_key(10)
            .reading(false, false, false),
        overlay: Some(
            Overlay::new(
                Provide::new(
                    NonCloneToken(overlay_val),
                    FullProbeView::new(Arc::clone(&overlay_log))
                        .with_key(20)
                        .reading(true, true, true),
                )
                .with_key(21),
            )
            .with_key(200),
        ),
        background: None,
        layout_calls: Arc::clone(&wrapper_layouts),
        render_calls: Arc::new(AtomicUsize::new(0)),
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 100.0]);

    ui.update(&make_view(1), env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(wrapper_layouts.load(Ordering::Relaxed), 1);

    // Changing Provide inside the Overlay invalidates overlay content, NOT the outer wrapper!
    ui.update(&make_view(2), env);
    assert!(
        ui.tree
            .node_ref(find_by_key(&ui.tree, 10))
            .unwrap()
            .caches()
            .has_layout()
    );
    assert!(
        !ui.tree
            .node_ref(find_by_key(&ui.tree, 20))
            .unwrap()
            .caches()
            .has_layout()
    );
    assert!(
        !ui.tree
            .node_ref(find_by_key(&ui.tree, 20))
            .unwrap()
            .caches()
            .has_render()
    );

    ui.layout(Bounds::xy(200.0, 100.0), env);
    ui.render(env).unwrap();
    assert_eq!(wrapper_layouts.load(Ordering::Relaxed), 1);
    assert_eq!(overlay_log.lock().unwrap().layout_calls, 2);
    assert_eq!(overlay_log.lock().unwrap().render_calls, 2);
}

#[test]
fn nested_window_input_keeps_its_own_presented_scope_through_local_providers() {
    let events = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&events);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let view = |token| {
        Window::new(Provide::new(
            NonCloneToken(token),
            Window::new(Provide::new(
                OtherToken(3),
                Overlay::new(FullProbeView::new(log.clone())),
            ))
            .with_key(2),
        ))
        .with_key(1)
    };
    ui.try_update(&view(1), now, &mut open).unwrap();
    let outer = super::windows::native_id(&ui, find_by_key(ui.tree(), 1));
    let inner = super::windows::native_id(&ui, find_by_key(ui.tree(), 2));
    super::windows::present(&mut ui, outer, now);
    super::windows::present(&mut ui, inner, now);
    ui.declare(&view(2), now);
    assert_eq!(ui.flush_windows(now, &mut open).0, [outer].into());
    super::windows::present(&mut ui, outer, now);
    assert_eq!(ui.flush_windows(now, &mut open).0, [inner].into());
    for expected in [1, 2] {
        log.lock().unwrap().stages.clear();
        let _ = ui.input_window(inner, &mouse_event(5.0, 5.0), now);
        assert!(
            log.lock()
                .unwrap()
                .stages
                .contains(&("input", Some(expected)))
        );
        if expected == 1 {
            super::windows::present(&mut ui, inner, now);
        }
    }
}

#[test]
fn nested_windows_consume_changed_types_without_waiting_for_parent_redraw() {
    let events = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&events);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let view = |value| {
        let inner = Window::new(FullProbeView::new(log.clone()).with_key(10)).with_key(2);
        let shadowed = Window::new(FullProbeView::new(Arc::default())).with_key(4);
        Provide::new(
            NonCloneToken(value),
            Window::new(ThreeWindows(
                inner,
                Window::new(Provide::new(NonCloneToken(99), shadowed)).with_key(3),
                Window::new(FullProbeView::new(Arc::default())).with_key(5),
            ))
            .with_key(1),
        )
    };
    ui.try_update(&view(1), now, &mut open).unwrap();
    let id = |key| super::windows::native_id(&ui, find_by_key(ui.tree(), key));
    let [outer, inner, middle, shadowed, sibling] = [1, 2, 3, 4, 5].map(id);
    super::windows::present(&mut ui, inner, now);
    super::windows::present(&mut ui, shadowed, now);

    // The outer window never renders. The nested windows receive the notification
    // directly, except for the one below a nearer provider of the same type.
    ui.declare(&view(2), now);
    ui.declare(&view(3), now);
    assert_eq!(
        ui.flush_windows(now, &mut open).0,
        [outer, inner, middle, sibling].into()
    );
    let node = find_by_key(ui.tree(), 10);
    assert!(ui.tree().node_ref(node).unwrap().caches().has_render());
    super::windows::present(&mut ui, inner, now);
    let log = log.lock().unwrap();
    assert_eq!(log.render_calls, 2);
    assert_eq!(log.stages.last(), Some(&("render", Some(3))));
    assert!(!ui.has_pending_windows(now));
}

#[test]
fn window_coalesces_changes_by_type_even_when_a_value_changes_back() {
    let events = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&events);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let view = |value, other| {
        let probe = FullProbeView::new(log.clone())
            .reading(false, true, false)
            .with_other_in_render();
        Provide::new(
            NonCloneToken(value),
            Provide::new(OtherToken(other), Window::new(probe)),
        )
    };
    ui.try_update(&view(1, 10), now, &mut open).unwrap();
    let id = ui.window_ids()[0];
    super::windows::present(&mut ui, id, now);

    // Layout reads NonCloneToken and rendering reads OtherToken. The final
    // NonCloneToken equals the presented value, but the change still counts.
    ui.declare(&view(2, 10), now);
    ui.declare(&view(2, 20), now);
    ui.declare(&view(1, 20), now);
    assert_eq!(ui.flush_windows(now, &mut open).0, [id].into());
    super::windows::present(&mut ui, id, now);
    super::windows::present(&mut ui, id, now);
    let log = log.lock().unwrap();
    assert_eq!((log.layout_calls, log.render_calls), (2, 2));
}

#[test]
fn retained_windows_receive_inherited_changes_even_without_cache_reads() {
    use crate::component::{Component, ComponentView, EventSender};

    struct Retained(Arc<Mutex<ProbeLog>>);
    impl Component for Retained {
        type Props = Arc<Mutex<ProbeLog>>;
        type Message = ();
        fn new(log: &Self::Props) -> Self {
            Self(log.clone())
        }
        fn update(&mut self, _: (), _: &mut Context, _: &EventSender<()>) {}
        fn view(&mut self, _: &mut Context, _: EventSender<()>) -> impl View {
            let probe = || FullProbeView::new(Arc::default());
            ThreeWindows(
                Window::new(Overlay::new(probe())).with_key(1),
                Window::new(FullProbeView::new(self.0.clone()).reading(false, false, false))
                    .with_key(2),
                Window::new(Provide::new(NonCloneToken(99), probe())).with_key(3),
            )
        }
    }
    let events = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&events);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let root = |value| {
        Provide::new(
            NonCloneToken(value),
            ComponentView::<Retained>::new(log.clone()),
        )
    };
    ui.declare(&root(1), now);
    let _ = ui.poll_root(now);
    let (ready, error) = ui.flush_windows(now, &mut open);
    assert!(error.is_none());
    assert_eq!(ready.len(), 3);
    for &id in &ready {
        super::windows::present(&mut ui, id, now);
    }
    let input_only = super::windows::native_id(&ui, find_by_key(ui.tree(), 2));
    ui.declare(&root(1), now);
    let _ = ui.poll_root(now);
    assert!(!ui.has_pending_windows(now));
    ui.declare(&root(2), now);
    let _ = ui.poll_root(now);
    assert_eq!(ui.flush_windows(now, &mut open).0, ready);
    assert!(!ui.has_pending_windows(now));

    let _ = ui.input_window(input_only, &mouse_event(5.0, 5.0), now);
    super::windows::present(&mut ui, input_only, now);
    let _ = ui.input_window(input_only, &mouse_event(5.0, 5.0), now);
    let log = log.lock().unwrap();
    let inputs: Vec<_> = log
        .stages
        .iter()
        .filter_map(|&(stage, value)| (stage == "input").then_some(value))
        .collect();
    assert_eq!(inputs, [Some(1), Some(2)]);
    assert_eq!((log.layout_calls, log.render_calls), (1, 1));
}

#[test]
fn app_root_provide_updates_window_descendants_end_to_end() {
    use gpu_utils::gpu::{Gpu, GpuDescriptor};
    use matcha_window::adapter::Adapter;
    use matcha_window::headless_interface::HeadlessEventLoopProxy;

    use crate::app::App;
    use crate::component::{Component, ComponentView, EventSender};

    struct ProvideRootProps {
        log: Arc<Mutex<ProbeLog>>,
        sender: Arc<Mutex<Option<EventSender<i32>>>>,
    }

    struct ProvideRoot {
        token: i32,
        log: Arc<Mutex<ProbeLog>>,
        sender: Arc<Mutex<Option<EventSender<i32>>>>,
    }

    impl Component for ProvideRoot {
        type Props = ProvideRootProps;
        type Message = i32;

        fn new(props: &ProvideRootProps) -> Self {
            Self {
                token: 1,
                log: Arc::clone(&props.log),
                sender: Arc::clone(&props.sender),
            }
        }

        fn init(&mut self, _: &mut Context, events: &EventSender<i32>) {
            *self.sender.lock().unwrap() = Some(events.clone());
        }

        fn update(&mut self, next: i32, _: &mut Context, _: &EventSender<i32>) {
            self.token = next;
        }

        fn view(&mut self, _: &mut Context, _: EventSender<i32>) -> impl View {
            Provide::new(
                NonCloneToken(self.token),
                Window::new(
                    FullProbeView::new(Arc::clone(&self.log))
                        .with_key(10)
                        .reading(false, true, true),
                )
                .with_config(WindowConfig {
                    title: "app-provide".into(),
                    inner_size: Some(Apply::Init([120, 80].into())),
                    ..WindowConfig::default()
                }),
            )
        }
    }

    let log = Arc::new(Mutex::new(ProbeLog::default()));
    let sender = Arc::new(Mutex::new(None));
    let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop())).unwrap();
    let mut adapter = Adapter::new(App::new(
        ComponentView::<ProvideRoot>::new(ProvideRootProps {
            log: Arc::clone(&log),
            sender: Arc::clone(&sender),
        }),
        gpu,
    ));
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();

    adapter.init(Box::new(proxy.clone()), &event_loop);
    adapter.create_surface(&event_loop);
    let win_id = event_loop.created_window_ids()[0];
    let redraws = || event_loop.redraw_request_count(win_id).unwrap();
    assert_eq!(redraws(), 1);
    adapter.render(win_id);

    assert_eq!(log.lock().unwrap().layout_calls, 1);
    assert_eq!(log.lock().unwrap().render_calls, 1);
    assert!(
        log.lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(1))
    );

    // Same token update -> cached layout & render stay valid!
    let before = redraws();
    sender
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .try_emit(1)
        .unwrap();
    for cmd in proxy.drain_commands() {
        adapter.ui_command(&event_loop, cmd);
    }
    assert_eq!(redraws(), before + 1);
    adapter.render(win_id);
    assert_eq!(log.lock().unwrap().layout_calls, 1);
    assert_eq!(log.lock().unwrap().render_calls, 1);

    // Distinct token (1 -> 2) -> root Provide invalidates window caches and triggers redraw!
    log.lock().unwrap().stages.clear();
    let before = redraws();
    sender
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .try_emit(2)
        .unwrap();
    for cmd in proxy.drain_commands() {
        adapter.ui_command(&event_loop, cmd);
    }
    assert_eq!(redraws(), before + 1);
    // The new root value is already live, but input still targets the old presentation.
    let raw = |event| {
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(event),
        })
    };
    adapter.device_event(
        &event_loop,
        win_id,
        raw(MouseInput::Moved { position: [5.0; 2] }),
    );
    adapter.device_event(
        &event_loop,
        win_id,
        raw(MouseInput::ButtonInput {
            button: PhysicalMouseButton::Left,
            state: ElementState::Pressed(0),
        }),
    );
    for stage in [
        "input",
        "preview_input",
        "hit_test",
        "cursor",
        "ime",
        "notify",
    ] {
        let log = log.lock().unwrap();
        assert!(
            log.stages.contains(&(stage, Some(1))),
            "{stage}: {:?}",
            log.stages
        );
        assert!(!log.stages.contains(&(stage, Some(2))));
    }
    adapter.render(win_id);
    assert_eq!(log.lock().unwrap().layout_calls, 2);
    adapter.device_event(
        &event_loop,
        win_id,
        raw(MouseInput::Moved { position: [6.0; 2] }),
    );
    assert!(log.lock().unwrap().stages.contains(&("input", Some(2))));
    assert_eq!(log.lock().unwrap().render_calls, 2);
    assert!(
        log.lock()
            .unwrap()
            .stages
            .iter()
            .any(|&(s, v)| s == "render" && v == Some(2))
    );

    adapter.exiting(&event_loop);
}
