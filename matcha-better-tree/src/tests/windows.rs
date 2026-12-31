use std::collections::HashMap;

use matcha_window::event::device_event::MouseRay;
use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::HeadlessEventLoop;
use matcha_window::window::{
    CursorIcon, Size, Theme, Window as OsWindow, WindowConfig as NativeConfig, WindowError,
    WindowId,
};
use web_time::Instant;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};

pub(crate) fn headless_factory(
    event_loop: &HeadlessEventLoop,
) -> impl FnMut(&WindowConfig) -> Result<OsWindow, WindowError> + '_ {
    |declaration| {
        let config = declaration.to_inner_config(NativeConfig::default().surface_config);
        OsWindow::new(&config, event_loop)
    }
}

fn probe() -> ProbeView {
    ProbeView(Arc::new(Mutex::new(Observations::default())))
}

fn config(title: &str, size: Option<Apply<Size>>) -> WindowConfig {
    WindowConfig {
        title: title.into(),
        inner_size: size,
        ..WindowConfig::default()
    }
}

fn update<V: View>(ui: &mut WindowedUi, event_loop: &HeadlessEventLoop, view: &V) {
    let mut open = headless_factory(event_loop);
    ui.try_update(view, Instant::now(), &mut open).unwrap();
}

pub(super) fn native_id(ui: &WindowedUi, node: NodeId) -> WindowId {
    assert!(ui.tree().node_ref(node).unwrap().is_window());
    ui.windows().window_for_node(node).unwrap().id()
}

fn measure_content(ui: &mut WindowedUi, window: NodeId, now: Instant) -> Bounds {
    let child = ui
        .tree()
        .node_ref(window)
        .unwrap()
        .child_ids()
        .next()
        .unwrap();
    let id = native_id(ui, window);
    ui.measure_window_node(id, child, Constraints::default(), now)
        .preferred
}

#[test]
fn changing_only_layout_depth_resizes_window_content() {
    let events = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let log = Arc::new(Mutex::new(Observations::default()));
    let view = || Window::new(ProbeView(log.clone()));
    update(&mut ui, &events, &view());
    let id = ui.window_ids()[0];
    let now = Instant::now();
    present(&mut ui, id, now);
    update(&mut ui, &events, &view().with_layout_depth(40.0));
    present(&mut ui, id, now);
    let log = log.lock().unwrap();
    assert_eq!(log.layout_bounds[0].z, 0.0);
    assert_eq!(
        log.layout_bounds[1],
        Bounds {
            z: 40.0,
            ..log.layout_bounds[0]
        }
    );
}

#[test]
fn perspective_camera_tracks_the_logical_viewport_on_resize() {
    let events = HeadlessEventLoop::new();
    let distance = 800.;
    let view = Window::new(probe())
        .with_config(config("perspective", Some(Apply::Init([640, 480].into()))))
        .with_camera_for_viewport(move |size| render_interface::Camera::perspective_ui(size, distance))
        .with_depth_range(1., 2000.);
    let mut ui = WindowedUi::with_renderer_config(plain_renderer::PlainRendererConfig {
        depth_test: true,
        ..Default::default()
    });
    update(&mut ui, &events, &view);
    let id = ui.window_ids()[0];
    let now = Instant::now();
    for size in [[640., 480.], [900., 560.]] {
        ui.window(id)
            .unwrap()
            .request_inner_size(size[0] as u32, size[1] as u32);
        let env = ui.begin_frame(id, now).unwrap();
        let _ = ui.poll_frame(id, &env).unwrap();
        ui.layout_frame(id, &env);
        let scene = ui.render_frame(id, &env).unwrap().unwrap();
        assert_eq!(
            scene.camera,
            render_interface::Camera::perspective_ui(size, 800.)
        );
        let camera = env
            .cameras
            .as_ref()
            .unwrap()
            .get(crate::layer::Layer::Default);
        let p = camera
            .ray(MouseRay::from_screen([45., 67.]))
            .unwrap()
            .intersect_xy()
            .unwrap();
        assert!((p[0] - 45.).abs() < 0.001 && (p[1] - 67.).abs() < 0.001);
        ui.end_frame(id, env);
    }
}

#[test]
fn resizing_during_a_frame_affects_only_the_next_frame() {
    let events = HeadlessEventLoop::new();
    let log = Arc::new(Mutex::new(Observations::default()));
    let view = Window::new(ProbeView(log.clone()))
        .with_config(config("viewport", Some(Apply::Init([100, 80].into()))));
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    ui.declare(&view, now);
    let (ready, err) = ui.flush_windows(now, &mut headless_factory(&events));
    assert!(err.is_none());
    let id = ready.into_iter().next().unwrap();

    let env = ui.begin_frame(id, now).unwrap();
    ui.window(id).unwrap().request_inner_size(150, 120);
    let _ = ui.poll_frame(id, &env).unwrap();
    ui.window(id).unwrap().request_inner_size(200, 160);
    assert!(ui.layout_frame(id, &env));
    ui.window(id).unwrap().request_inner_size(250, 200);
    ui.render_frame(id, &env).unwrap().unwrap();
    ui.end_frame(id, env);
    let _ = ui.input_window(id, &mouse_event(2.0, 2.0), now);
    assert_eq!(
        log.lock().unwrap().scopes,
        ["build", "layout", "render", "input"].map(|stage| (stage, [100.0, 80.0]))
    );

    present(&mut ui, id, now);
    let _ = ui.input_window(id, &mouse_event(3.0, 3.0), now);
    let log = log.lock().unwrap();
    assert_eq!(log.layout_bounds, [Bounds::xy(100.0, 80.0), Bounds::xy(250.0, 200.0)]);
    assert_eq!(
        &log.scopes[4..],
        ["layout", "render", "input"].map(|stage| (stage, [250.0, 200.0]))
    );
}

#[test]
fn window_content_is_reconciled_in_the_same_arena() {
    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    update(
        &mut ui,
        &event_loop,
        &Window::new(probe()).with_label("main"),
    );
    let root = ui.tree().root().unwrap();
    let child = child_at(ui.tree(), root, 0);
    assert_eq!(ui.tree().nodes().iter().count(), 2);
    assert_eq!(ui.tree().node_ref(root).unwrap().label(), Some("main"));
    assert_eq!(ui.tree().node_ref(child).unwrap().parent(), Some(root));

    let id = ui.window_ids()[0];
    assert_eq!(ui.window(id).unwrap().id(), id);
    assert_eq!(ui.windows().node(id), Some(root));

    let updated = Arc::new(Mutex::new(Observations::default()));
    update(
        &mut ui,
        &event_loop,
        &Window::new(ProbeView(updated.clone())).with_label("renamed"),
    );
    assert_eq!(child_at(ui.tree(), root, 0), child);
    assert_eq!(ui.windows().node(id), Some(root));
    let now = Instant::now();
    let _ = ui.poll_window(id, now).unwrap();
    assert!(ui.layout_window(id, now));
    let _ = ui.input_window(id, &mouse_event(5.0, 5.0), now);
    assert_eq!(updated.lock().unwrap().events.len(), 1);
}

#[test]
fn a_window_is_opened_during_build_and_uses_init_values_once() {
    let event_loop = HeadlessEventLoop::new();
    let mut open = headless_factory(&event_loop);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let observed = Arc::new(Mutex::new(Observations::default()));
    let view = |title, size| {
        Window::new(ProbeView(observed.clone())).with_config(config(title, Some(Apply::Init(size))))
    };
    ui.try_update(&view("first", [200, 100].into()), now, &mut open)
        .unwrap();
    let [id]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    assert_eq!(ui.window(id).unwrap().title(), "first");
    assert!(
        observed
            .lock()
            .unwrap()
            .scopes
            .iter()
            .any(|(stage, viewport)| *stage == "build" && *viewport == [200.0, 100.0])
    );

    ui.try_update(&view("latest", [400, 300].into()), now, &mut open)
        .unwrap();
    assert_eq!(event_loop.created_window_ids(), [id]);
    let window = ui.window(id).unwrap();
    assert_eq!(window.title(), "latest");
    assert_eq!(window.inner_size(), [200, 100]);
}

#[test]
fn retrying_a_failed_mount_uses_the_current_declaration_and_retains_live_windows() {
    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let view = |inner_title| {
        Window::new(Window::new(probe()).with_config(config(inner_title, None)))
            .with_config(config("outer", None))
    };

    let mut fail = |declaration: &WindowConfig| {
        if declaration.title == "first" {
            return Err(WindowError::BackendError("inner window open failed".into()));
        }
        headless_factory(&event_loop)(declaration)
    };
    let result = ui.try_update(&view("first"), now, &mut fail);
    assert!(result.is_err());
    let [outer]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    assert_eq!(ui.window_ids(), [outer]);
    assert_eq!(ui.windows().node(outer), ui.tree().root());
    let inner_node = child_at(ui.tree(), ui.tree().root().unwrap(), 0);
    assert!(ui.tree().node_ref(inner_node).unwrap().is_window());

    let mut open = headless_factory(&event_loop);
    let NextPoll::WaitUntil(retry) = ui.window_retry() else {
        panic!("failed open should be scheduled for retry");
    };
    ui.try_update(&view("retry"), retry, &mut open).unwrap();
    let [first, inner]: [_; 2] = event_loop.created_window_ids().try_into().unwrap();
    assert_eq!(outer, first);
    assert_eq!(ui.window(inner).unwrap().title(), "retry");
    assert_eq!(
        ui.windows().node(inner),
        Some(child_at(ui.tree(), ui.tree().root().unwrap(), 0))
    );
}

#[test]
fn init_preserves_native_changes_and_always_reapplies_unchanged_values() {
    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let view = |title, size| Window::new(probe()).with_config(config(title, size));
    update(
        &mut ui,
        &event_loop,
        &view("initial", Some(Apply::Init([200, 100].into()))),
    );
    let id = ui.window_ids()[0];
    ui.window(id).unwrap().request_inner_size(900, 800);
    update(
        &mut ui,
        &event_loop,
        &view("updated", Some(Apply::Init([400, 300].into()))),
    );
    assert_eq!(ui.window(id).unwrap().inner_size(), [900, 800]);
    assert_eq!(ui.window(id).unwrap().title(), "updated");
    let changed = Some(Apply::OnChange([400, 300].into()));
    update(&mut ui, &event_loop, &view("on change", changed));
    assert_eq!(ui.window(id).unwrap().inner_size(), [400, 300]);
    ui.window(id).unwrap().request_inner_size(900, 800);
    update(&mut ui, &event_loop, &view("same size", changed));
    assert_eq!(ui.window(id).unwrap().inner_size(), [900, 800]);
    update(&mut ui, &event_loop, &view("new size", Some(Apply::OnChange([500, 400].into()))));
    assert_eq!(ui.window(id).unwrap().inner_size(), [500, 400]);
    let controlled = Some(Apply::Always(Size::Logical {
        width: 320.0,
        height: 240.0,
    }));
    update(&mut ui, &event_loop, &view("updated", controlled));
    assert_eq!(ui.window(id).unwrap().inner_size(), [320, 240]);
    ui.window(id).unwrap().request_inner_size(900, 800);
    update(&mut ui, &event_loop, &view("updated", controlled));
    assert_eq!(ui.window(id).unwrap().inner_size(), [320, 240]);
    ui.window(id).unwrap().request_inner_size(600, 500);
    update(&mut ui, &event_loop, &view("unspecified", None));
    assert_eq!(ui.window(id).unwrap().inner_size(), [600, 500]);
}

#[test]
fn clearing_unregisters_windows_even_when_ids_are_retained() {
    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    update(&mut ui, &event_loop, &Window::new(probe()));
    let id = ui.window_ids()[0];
    ui.clear();
    ui.clear();
    assert!(ui.window(id).is_none());
    assert!(ui.windows().node(id).is_none());
    assert!(ui.window_ids().is_empty());
}

#[test]
fn updating_and_dropping_a_window_releases_its_close_handlers() {
    use std::sync::mpsc::{self, TryRecvError};

    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let window = |sender: mpsc::Sender<()>| {
        Window::new(probe()).on_close_requested(move || sender.send(()).unwrap())
    };
    let (first, previous) = mpsc::channel();
    update(&mut ui, &event_loop, &window(first));
    let id = ui.window_ids()[0];
    let (second, current) = mpsc::channel();
    update(&mut ui, &event_loop, &window(second));
    assert_eq!(previous.try_recv(), Err(TryRecvError::Disconnected));

    ui.window_event(id, &WindowEvent::CloseRequested);
    assert_eq!(current.try_recv(), Ok(()));
    drop(ui);
    assert_eq!(current.try_recv(), Err(TryRecvError::Disconnected));
}

#[test]
fn ids_never_resolve_in_another_ui_or_after_replacement() {
    let event_loop = HeadlessEventLoop::new();
    let mut first = WindowedUi::new();
    let mut second = WindowedUi::new();
    update(&mut first, &event_loop, &Window::new(probe()));
    update(&mut second, &event_loop, &Window::new(probe()));
    let old = first.window_ids()[0];
    let other = second.window_ids()[0];
    assert_ne!(old, other);
    assert!(!first.window_ids().contains(&other));
    assert!(!second.window_ids().contains(&old));
    first.clear();
    update(&mut first, &event_loop, &Window::new(probe()));
    assert_ne!(first.window_ids()[0], old);
    assert!(!first.window_ids().contains(&old));
}

#[test]
fn replacing_a_window_at_the_same_node_unregisters_only_the_old_id() {
    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    update(&mut ui, &event_loop, &Window::new(probe()));
    let root = ui.tree().root().unwrap();
    let old = ui.window_ids()[0];
    update(
        &mut ui,
        &event_loop,
        &Window::new(ContainerView {
            child: probe(),
            child_position: position(Matrix4::identity()),
        }),
    );
    assert!(!ui.window_ids().contains(&old));
    assert!(ui.windows().node(old).is_none());
    assert_eq!(ui.window_ids().len(), 1);
    let new = ui.window_ids()[0];
    let replaced_root = ui.tree().root().unwrap();
    assert_ne!(old, new);
    assert_ne!(replaced_root, root);
    assert!(ui.tree().node_ref(root).is_none());
    assert_eq!(ui.window(new).unwrap().id(), new);
    assert_eq!(ui.windows().node(new), Some(replaced_root));
    update(&mut ui, &event_loop, &probe());
    let plain_root = ui.tree().root().unwrap();
    assert!(ui.window_ids().is_empty());
    assert_ne!(plain_root, replaced_root);
    assert!(ui.tree().node_ref(replaced_root).is_none());
    assert!(!ui.tree().node_ref(plain_root).unwrap().is_window());
}

#[test]
fn keyed_windows_reorder_without_recreation_and_removal_invalidates_old_ids() {
    let mut ui = WindowedUi::new();
    let event_loop = HeadlessEventLoop::new();
    let mut open = headless_factory(&event_loop);
    let now = Instant::now();
    let view = |keys: &[u64]| {
        WindowList(
            keys.iter()
                .map(|&key| {
                    Window::new(probe())
                        .with_key(key)
                        .with_config(config(&key.to_string(), None))
                })
                .collect(),
        )
    };
    ui.try_update(&view(&[1, 2]), now, &mut open).unwrap();
    let ids: HashMap<_, _> = ui
        .window_ids()
        .into_iter()
        .map(|id| (ui.window(id).unwrap().title(), id))
        .collect();
    let first = ids["1"];
    let second = ids["2"];
    let first_location = ui.windows().node(first).unwrap();
    let second_location = ui.windows().node(second).unwrap();
    ui.try_update(&view(&[2, 1]), now, &mut open).unwrap();
    assert_eq!(event_loop.created_window_ids().len(), 2);
    let root = ui.tree().node_ref(ui.tree().root().unwrap()).unwrap();
    assert_eq!(
        root.child_ids().collect::<Vec<_>>(),
        [second_location, first_location]
    );
    ui.try_update(&view(&[2, 3]), now, &mut open).unwrap();
    assert_eq!(event_loop.created_window_ids().len(), 3);
    assert!(ui.window(first).is_none());
    assert_eq!(ui.windows().node(second), Some(second_location));
    assert_eq!(ui.window_ids().len(), 2);
}

#[test]
fn platform_getters_default_outside_window_scope_and_reflect_declarative_ime() {
    struct ImeProbe {
        inspect: fn(&mut Context),
        ime: Option<Rect3>,
        windows: Vec<Window<ImeProbe>>,
    }

    impl View for ImeProbe {
        type W = ImeProbeWidget;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            mut ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = if let Some(mut widget) = widget {
                let cx = &mut ctx.context();
                widget.ime = self.ime;
                (self.inspect)(cx);
                widget
            } else {
                (self.inspect)(&mut ctx.context());
                Box::new(ImeProbeWidget { ime: self.ime })
            };
            ctx.children(|ctx| {
                for window in &self.windows {
                    ctx.child(window);
                }
            });
            (widget, Dirty::empty())
        }
    }

    struct ImeProbeWidget {
        ime: Option<Rect3>,
    }
    impl Widget for ImeProbeWidget {
        type V = ImeProbe;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for ImeProbeWidget {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: HitPolicy::OPAQUE,
                focus: FocusPolicy::TabStop,
                ..Default::default()
            }
        }

        fn ime(&self, _: Bounds, _: &mut Context) -> Option<Rect3> {
            self.ime
        }
    }

    impl WidgetRender for ImeProbeWidget {}

    fn assert_defaults(ctx: &mut Context) {
        assert_eq!(ctx.cursor_icon(), CursorIcon::Default);
        assert!(!ctx.is_ime_allowed());
        assert_eq!(ctx.ime_cursor_area(), None);
    }

    const AREA: ScreenRect = ScreenRect {
        position: [10.0, 20.0],
        size: [30.0, 40.0],
    };
    let window = |inspect, ime, windows| {
        Window::new(ImeProbe {
            inspect,
            ime,
            windows,
        })
    };
    let mut root = ImeProbe {
        inspect: assert_defaults,
        ime: Some(Rect3::xy(AREA.position, AREA.size)),
        windows: vec![window(
            assert_defaults,
            Some(Rect3::xy(AREA.position, AREA.size)),
            vec![],
        )],
    };
    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    update(&mut ui, &event_loop, &root);
    let win = ui.window_ids()[0];
    let _ = ui.poll_window(win, now).unwrap();
    ui.layout_window(win, now);

    // Clicking the focusable IME widget inside the window enables IME and resolves its cursor area.
    let press = mouse_click_event(
        5.0,
        5.0,
        PhysicalMouseButton::Left,
        ElementState::Pressed(0),
    );
    let _ = ui.input_window(win, &press, now);

    root.windows[0] = window(
        |ctx| {
            assert_eq!(ctx.cursor_icon(), CursorIcon::Default);
            assert!(ctx.is_ime_allowed());
            assert_eq!(ctx.ime_cursor_area(), Some(AREA));
        },
        Some(Rect3::xy(AREA.position, AREA.size)),
        vec![window(assert_defaults, None, vec![])],
    );
    update(&mut ui, &event_loop, &root);
    assert_eq!(event_loop.created_window_ids().len(), 2);
    root.windows.push(window(assert_defaults, None, vec![]));
    update(&mut ui, &event_loop, &root);
    update(&mut ui, &event_loop, &root);
    assert_eq!(event_loop.created_window_ids().len(), 3);
}

#[test]
fn nested_windows_share_application_resources() {
    struct ServiceProbe(std::sync::mpsc::Sender<Arc<String>>);
    impl View for ServiceProbe {
        type W = ServiceWidget;
        type ChildData = ();
        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            mut ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = widget.unwrap_or_else(|| {
                self.0
                    .send(ctx.context().resource::<String>().unwrap())
                    .unwrap();
                Box::new(ServiceWidget)
            });
            (widget, Dirty::empty())
        }
    }
    struct ServiceWidget;
    impl Widget for ServiceWidget {
        type V = ServiceProbe;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::default()
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for ServiceWidget {}

    impl WidgetRender for ServiceWidget {}

    let mut ui = WindowedUi::new();
    let event_loop = HeadlessEventLoop::new();
    let shared = ui
        .shared_services_mut()
        .insert_resource(String::from("application resource"));
    let (sender, observed) = std::sync::mpsc::channel();
    update(
        &mut ui,
        &event_loop,
        &Window::new(Window::new(ServiceProbe(sender))),
    );
    assert_eq!(ui.window_ids().len(), 2);
    assert!(Arc::ptr_eq(&shared, &observed.try_recv().unwrap()));

    ui.clear();
    assert!(ui.window_ids().is_empty());
}

#[test]
fn parent_passes_do_not_visit_window_content_even_with_existing_placement() {
    let observed = Arc::new(Mutex::new(Observations::default()));
    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    update(
        &mut ui,
        &event_loop,
        &ContainerView {
            child: Window::new(ProbeView(observed.clone())),
            child_position: position(Matrix4::identity()),
        },
    );
    let root = ui.tree().root().unwrap();
    let window = child_at(ui.tree(), root, 0);
    let child = child_at(ui.tree(), window, 0);
    let native = native_id(&ui, window);
    let env = FrameEnv::default();

    with_outer_ui(ui.tree_mut(), |outer| {
        let measured = measure_test(outer, window, Constraints::default(), env);
        assert_eq!(measured, Bounds::default());
        outer.layout(bounds(), env);
        assert_eq!(observed.lock().unwrap().layout_calls, 0);
        outer.render(env).unwrap();
        layout_node_test(outer, child, position(Matrix4::identity()), env);
    });

    let assert_content_skipped = |ui: &mut WindowedUi| {
        with_outer_ui(ui.tree_mut(), |outer| {
            outer.render(env).unwrap();
            let _ = outer.input(&mouse_event(5.0, 5.0), env);
        });
        let observed = observed.lock().unwrap();
        assert!(observed.events.is_empty());
        assert_eq!(observed.render_calls, 0);
    };
    assert_content_skipped(&mut ui);

    assert!(ui.window_destroyed(native));
    assert!(ui.window(native).is_none());
    assert_eq!(child_at(ui.tree(), window, 0), child);
    assert_content_skipped(&mut ui);
}

pub(super) fn present(ui: &mut WindowedUi, id: WindowId, now: Instant) {
    let env = ui.begin_frame(id, now).unwrap();
    let _ = ui.poll_frame(id, &env).unwrap();
    assert!(ui.layout_frame(id, &env));
    ui.render_frame(id, &env).unwrap().unwrap();
    ui.end_frame(id, env);
}

#[test]
fn frame_time_read_in_render_reuses_the_draw_until_poll_requests_render() {
    use std::time::Duration;

    #[derive(Clone)]
    struct Clock {
        deadline: Instant,
        draws: Arc<Mutex<Vec<Instant>>>,
    }

    impl View for Clock {
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self>>, _: TreeContext<'_>) -> (Box<Self>, Dirty) {
            apply_widget(widget, || self.clone(), |_| Dirty::empty())
        }
    }

    impl Widget for Clock {
        type V = Self;

        fn poll(&mut self, state: WidgetState, mut ctx: TreeContext<'_>) -> PollEffect {
            if ctx.context().frame_time() < self.deadline {
                state.effect(Dirty::empty(), NextPoll::WaitUntil(self.deadline))
            } else {
                state.effect(Dirty::RENDER, NextPoll::Wait)
            }
        }
    }

    impl WidgetInput for Clock {}

    impl WidgetRender for Clock {
        fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
            self.draws.lock().expect("draws").push(ctx.frame_time());
            Draw::default()
        }
    }

    let events = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let start = Instant::now();
    let deadline = start + Duration::from_millis(100);
    let draws = Arc::new(Mutex::new(Vec::new()));
    let window = Window::new(Clock {
        deadline,
        draws: Arc::clone(&draws),
    });
    ui.try_update(&window, start, &mut headless_factory(&events))
        .expect("open clock window");
    let id = ui.window_ids()[0];

    present(&mut ui, id, start);
    present(&mut ui, id, start + Duration::from_millis(50));
    assert_eq!(*draws.lock().expect("draws"), [start]);
    present(&mut ui, id, deadline);
    assert_eq!(*draws.lock().expect("draws"), [start, deadline]);
}

#[test]
fn renderer_overrides_update_independently_and_can_return_to_app_defaults() {
    use plain_renderer::PlainRendererConfig;
    let events = HeadlessEventLoop::new();
    let defaults = PlainRendererConfig {
        sample_count: 4,
        depth_test: true,
    };
    let mut ui = WindowedUi::with_renderer_config(defaults);
    let view = |config| {
        let mut b = Window::new(probe()).with_key(2);
        if let Some(config) = config {
            b = b.with_renderer_config(config);
        }
        WindowList(vec![Window::new(probe()).with_key(1), b])
    };
    let flat = PlainRendererConfig::default();
    update(&mut ui, &events, &view(Some(flat)));
    let root = ui.tree().root().unwrap();
    let a = native_id(&ui, child_at(ui.tree(), root, 0));
    let b = native_id(&ui, child_at(ui.tree(), root, 1));
    let now = Instant::now();
    let frame = |ui: &mut WindowedUi, id, expected: PlainRendererConfig| {
        let env = ui.begin_frame(id, now).unwrap();
        assert_eq!(env.sample_count, expected.sample_count);
        assert_eq!(env.depth.test, expected.depth_test);
        let _ = ui.poll_frame(id, &env).unwrap();
        assert!(ui.layout_frame(id, &env));
        ui.render_frame(id, &env).unwrap().unwrap();
        ui.end_frame(id, env);
    };
    for config in [
        Some(flat),
        Some(PlainRendererConfig { depth_test: true, ..flat }),
        Some(PlainRendererConfig { sample_count: 4, ..flat }),
        None,
    ] {
        update(&mut ui, &events, &view(config));
        frame(&mut ui, a, defaults);
        frame(&mut ui, b, config.unwrap_or(defaults));
    }
    assert_eq!(events.created_window_ids().len(), 2);
}

#[test]
fn input_uses_the_presented_depth_range_until_the_next_successful_frame() {
    let events = HeadlessEventLoop::new();
    let log = Arc::new(Mutex::new(Observations::default()));
    let view = || Window::new(ProbeView(log.clone())).with_depth_range(-12., 8.);
    let mut ui = WindowedUi::with_renderer_config(plain_renderer::PlainRendererConfig {
        depth_test: true,
        ..Default::default()
    });
    update(&mut ui, &events, &view());
    let id = ui.window_ids()[0];
    let now = Instant::now();
    let env = ui.begin_frame(id, now).unwrap();
    assert!(env.depth.test);
    let _ = ui.poll_frame(id, &env).unwrap();
    assert!(ui.layout_frame(id, &env));
    let scene = ui.render_frame(id, &env).unwrap().unwrap();
    assert_eq!(
        scene.depth_range,
        Some(render_interface::DepthRange::new(-12., 8.))
    );
    ui.end_frame(id, env);

    update(&mut ui, &events, &view().with_hit_test_depth_range(1., 8.));
    let _ = ui.input_window(id, &mouse_event(2., 2.), now);
    present(&mut ui, id, now);
    let _ = ui.input_window(id, &mouse_event(2., 2.), now);
    let log = log.lock().unwrap();
    assert_eq!(log.events.len(), 1);
    let ray = log.events[0].mouse_ray().unwrap();
    assert_eq!(ray.origin.z, -12.);
    assert_eq!(ray.direction.z, 1.);
}

#[test]
fn input_keeps_the_presented_viewport_until_the_next_successful_frame() {
    let events = HeadlessEventLoop::new();
    let log = Arc::new(Mutex::new(Observations::default()));
    let view = Window::new(ProbeView(log.clone()))
        .with_config(config("viewport", Some(Apply::Init([100, 80].into()))));
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    ui.try_update(&view, now, &mut headless_factory(&events))
        .unwrap();
    let id = ui.window_ids()[0];
    present(&mut ui, id, now);
    ui.window(id).unwrap().request_inner_size(200, 160);
    let _ = ui.input_window(id, &mouse_event(2.0, 2.0), now);
    present(&mut ui, id, now);
    let _ = ui.input_window(id, &mouse_event(3.0, 3.0), now);
    let inputs: Vec<_> = log
        .lock()
        .unwrap()
        .scopes
        .iter()
        .filter_map(|(stage, size)| (*stage == "input").then_some(*size))
        .collect();
    assert_eq!(inputs, [[100.0, 80.0], [200.0, 160.0]]);
}

#[test]
fn native_events_refresh_only_the_target_window_and_selected_caches() {
    let a = Arc::new(Mutex::new(Observations::default()));
    let b = Arc::new(Mutex::new(Observations::default()));
    let view = WindowList(vec![
        Window::new(ProbeView(a.clone()))
            .with_key(1)
            .with_config(config("a", Some(Apply::Init([100, 80].into())))),
        Window::new(ProbeView(b.clone()))
            .with_key(2)
            .with_config(config("b", Some(Apply::Init([200, 160].into())))),
    ]);
    let event_loop = HeadlessEventLoop::new();
    let mut open = headless_factory(&event_loop);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    ui.try_update(&view, now, &mut open).unwrap();
    let nodes = ui
        .tree()
        .node_ref(ui.tree().root().unwrap())
        .unwrap()
        .child_ids()
        .collect::<Vec<_>>();
    let native_a = native_id(&ui, nodes[0]);
    let native_b = native_id(&ui, nodes[1]);
    for native in [native_a, native_b] {
        let _ = ui.poll_window(native, now).unwrap();
        assert!(ui.layout_window(native, now));
        assert!(ui.render_window(native, now).unwrap().is_some());
    }
    let child_a = child_at(ui.tree(), nodes[0], 0);
    let child_b = child_at(ui.tree(), nodes[1], 0);
    assert_eq!(
        ui.window_event(
            native_a,
            &WindowEvent::ScaleFactorChanged { scale_factor: 2.0 }
        ),
        Some(Dirty::empty())
    );
    assert!(
        ui.poll_window(native_a, now).unwrap().dirty.is_empty(),
        "ScaleFactorChanged without a logical viewport change must keep tree caches"
    );
    assert!(ui.tree().node_ref(child_a).unwrap().caches().has_layout());
    assert!(ui.tree().node_ref(child_a).unwrap().caches().has_render());

    let same_resize = WindowEvent::Resized {
        inner_size: [100.0, 80.0],
        outer_size: [100.0, 80.0],
    };
    assert_eq!(
        ui.window_event(native_a, &same_resize),
        Some(Dirty::LAYOUT | Dirty::RENDER)
    );
    // The event requests a redraw. Its environment changes are applied by the next window pass.
    assert_eq!(
        ui.poll_window(native_a, now).unwrap().dirty,
        Dirty::LAYOUT | Dirty::RENDER
    );
    assert!(!ui.tree().node_ref(child_a).unwrap().caches().has_layout());
    assert!(!ui.tree().node_ref(child_a).unwrap().caches().has_render());
    assert!(ui.tree().node_ref(child_b).unwrap().caches().has_layout());
    assert!(ui.tree().node_ref(child_b).unwrap().caches().has_render());
    ui.try_update(&view, now, &mut open).unwrap();
    assert!(matches!(
        ui.render_window(native_a, now),
        Err(RenderError::LayoutRequired)
    ));
    for native in [native_a, native_b] {
        ui.layout_window(native, now);
        ui.render_window(native, now).unwrap();
    }
    assert_eq!(a.lock().unwrap().layout_calls, 2);
    assert_eq!(a.lock().unwrap().render_calls, 2);
    assert_eq!(b.lock().unwrap().layout_calls, 1);
    assert_eq!(b.lock().unwrap().render_calls, 1);
    assert_eq!(
        ui.window_event(native_a, &same_resize),
        Some(Dirty::LAYOUT | Dirty::RENDER)
    );
    ui.layout_window(native_a, now);
    ui.render_window(native_a, now).unwrap();
    assert_eq!(a.lock().unwrap().layout_calls, 3);
    assert_eq!(a.lock().unwrap().render_calls, 3);
    let _ = ui.input_window(native_a, &mouse_event(5.0, 5.0), now);
    let scopes = a.lock().unwrap().scopes.clone();
    for stage in ["update", "layout", "render", "input"] {
        assert_eq!(
            scopes
                .iter()
                .rev()
                .find(|entry| entry.0 == stage)
                .unwrap()
                .1,
            [100.0, 80.0]
        );
    }
    assert!(b.lock().unwrap().events.is_empty());

    ui.window_event(native_a, &WindowEvent::Theme(Theme::Dark));
    assert!(ui.tree().node_ref(child_a).unwrap().caches().has_layout());
    assert!(!ui.tree().node_ref(child_a).unwrap().caches().has_render());
    ui.render_window(native_a, now).unwrap();
    assert_eq!(a.lock().unwrap().layout_calls, 3);
    assert_eq!(a.lock().unwrap().render_calls, 4);
    ui.render_window(native_a, now).unwrap();
    assert_eq!(a.lock().unwrap().render_calls, 4);
    for _ in 0..2 {
        assert_eq!(
            ui.window_event(native_a, &WindowEvent::Theme(Theme::Light)),
            Some(Dirty::RENDER)
        );
    }
    ui.render_window(native_a, now).unwrap();
    ui.render_window(native_a, now).unwrap();
    assert_eq!(a.lock().unwrap().render_calls, 5);
    ui.clear();
    assert_eq!(
        ui.window_event(native_a, &WindowEvent::CloseRequested),
        None
    );
    assert!(!ui.layout_window(native_a, now));
    assert!(ui.render_window(native_a, now).unwrap().is_none());
}

#[test]
fn environment_changes_reach_descendants_behind_unchanged_bounds() {
    let observed = Arc::new(Mutex::new(Observations::default()));
    let view = Window::new(ContainerView {
        child: ContainerView {
            child: ProbeView(observed.clone()),
            child_position: position(Matrix4::identity()),
        },
        child_position: position(Matrix4::identity()),
    })
    .with_config(config("outer", Some(Apply::Init([100, 80].into()))));
    let event_loop = HeadlessEventLoop::new();
    let mut open = headless_factory(&event_loop);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    ui.try_update(&view, now, &mut open).unwrap();
    let root = ui.tree().root().unwrap();
    let native = native_id(&ui, root);
    let _ = ui.poll_window(native, now).unwrap();
    assert_eq!(measure_content(&mut ui, root, now).x, 10.0);
    ui.layout_window(native, now);
    ui.render_window(native, now).unwrap();

    ui.window_event(
        native,
        &WindowEvent::Resized {
            inner_size: [100.0, 80.0],
            outer_size: [100.0, 80.0],
        },
    );
    assert!(matches!(
        ui.render_window(native, now),
        Err(RenderError::LayoutRequired)
    ));
    assert_eq!(measure_content(&mut ui, root, now).x, 10.0);
    ui.layout_window(native, now);
    ui.render_window(native, now).unwrap();
    let resize = WindowEvent::Resized {
        inner_size: [320.0, 240.0],
        outer_size: [320.0, 240.0],
    };
    // The backend can advance again before the UI processes its queued resize.
    for [w, h] in [[320, 240], [400, 300]] {
        ui.window(native).unwrap().request_inner_size(w, h);
        assert_eq!(
            ui.window_event(native, &resize),
            Some(Dirty::LAYOUT | Dirty::RENDER)
        );
        ui.layout_window(native, now);
        assert_eq!(measure_content(&mut ui, root, now).x, 10.0);
        ui.render_window(native, now).unwrap();
    }
    // A later model update can also run before the next size notification.
    ui.window(native).unwrap().request_inner_size(640, 480);
    ui.try_update(&view, now, &mut open).unwrap();
    let observations = observed.lock().unwrap();
    assert_eq!(observations.measure_calls, 4);
    assert_eq!(observations.layout_calls, 4);
    assert_eq!(observations.render_calls, 4);
    assert!(observations.layout_bounds.iter().all(|b| *b == bounds()));
    for (stage, expected_size) in [
        ("measure", [400.0, 300.0]),
        ("layout", [400.0, 300.0]),
        ("render", [400.0, 300.0]),
        ("update", [640.0, 480.0]),
    ] {
        let scope = observations
            .scopes
            .iter()
            .rev()
            .find(|scope| scope.0 == stage)
            .unwrap();
        assert_eq!(scope.1, expected_size);
    }
}

#[test]
fn destroying_the_outer_window_preserves_nested_window_caches() {
    let observed = Arc::new(Mutex::new(Observations::default()));
    let event_loop = HeadlessEventLoop::new();
    let mut open = headless_factory(&event_loop);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    ui.try_update(
        &Window::new(ContainerView {
            child: Window::new(ProbeView(observed.clone())),
            child_position: position(Matrix4::identity()),
        }),
        now,
        &mut open,
    )
    .unwrap();
    let outer = ui.tree().root().unwrap();
    let content = child_at(ui.tree(), outer, 0);
    let inner = child_at(ui.tree(), content, 0);
    let leaf = child_at(ui.tree(), inner, 0);
    let native_outer = native_id(&ui, outer);
    let native_inner = native_id(&ui, inner);
    let _ = ui.poll_window(native_outer, now).unwrap();
    let _ = ui.poll_window(native_inner, now).unwrap();
    for native in [native_outer, native_inner] {
        ui.layout_window(native, now);
        ui.render_window(native, now).unwrap();
    }
    assert!(ui.window_destroyed(native_outer));
    assert!(!ui.tree().node_ref(content).unwrap().caches().has_layout());
    assert!(ui.tree().node_ref(inner).unwrap().caches().has_layout());
    assert!(ui.tree().node_ref(leaf).unwrap().caches().has_layout());
    assert!(ui.tree().node_ref(leaf).unwrap().caches().has_render());
    ui.layout_window(native_inner, now);
    ui.render_window(native_inner, now).unwrap();
    assert_eq!(observed.lock().unwrap().layout_calls, 1);
    assert_eq!(observed.lock().unwrap().render_calls, 1);

    // Removing the outer window retains the inner native window and its environment.
    ui.try_update(
        &ContainerView {
            child: ContainerView {
                child: Window::new(ProbeView(observed.clone())),
                child_position: position(Matrix4::identity()),
            },
            child_position: position(Matrix4::identity()),
        },
        now,
        &mut open,
    )
    .unwrap();
    assert_eq!(native_id(&ui, inner), native_inner);
    ui.layout_window(native_inner, now);
    ui.render_window(native_inner, now).unwrap();
    assert_eq!(observed.lock().unwrap().layout_calls, 1);
    assert_eq!(observed.lock().unwrap().render_calls, 1);
}

#[test]
fn entering_and_leaving_a_window_invalidates_reused_descendants() {
    let observed = Arc::new(Mutex::new(Observations::default()));
    let content = || ContainerView {
        child: ProbeView(observed.clone()),
        child_position: position(Matrix4::identity()),
    };
    let event_loop = HeadlessEventLoop::new();
    let mut open = headless_factory(&event_loop);
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = WindowedUi::new();
    ui.try_update(&Window::new(content()), now, &mut open)
        .unwrap();
    let root = ui.tree().root().unwrap();
    let child = child_at(ui.tree(), root, 0);
    let leaf = child_at(ui.tree(), child, 0);
    let old_native = native_id(&ui, root);
    let _ = ui.poll_window(old_native, now).unwrap();
    assert_eq!(measure_content(&mut ui, root, now).x, 10.0);
    ui.layout_window(old_native, now);
    ui.render_window(old_native, now).unwrap();

    ui.try_update(
        &ContainerView {
            child: content(),
            child_position: position(Matrix4::identity()),
        },
        now,
        &mut open,
    )
    .unwrap();
    let plain_root = ui.tree().root().unwrap();
    assert_ne!(plain_root, root);
    assert!(ui.tree().node_ref(root).is_none());
    assert_eq!(child_at(ui.tree(), plain_root, 0), child);
    assert_eq!(
        ui.tree().node_ref(child).unwrap().parent(),
        Some(plain_root)
    );
    for id in [child, leaf] {
        let node = ui.tree().node_ref(id).unwrap();
        assert!(!node.caches().has_measure());
        assert!(!node.caches().has_layout());
        assert!(!node.caches().has_render());
    }
    assert_eq!(
        ui.window_event(old_native, &WindowEvent::CloseRequested),
        None
    );
    with_outer_ui(ui.tree_mut(), |outer| {
        assert_eq!(
            measure_test(outer, child, Constraints::default(), env).x,
            10.0
        );
        outer.layout(bounds(), env);
        outer.render(env).unwrap();
    });
    assert_eq!(observed.lock().unwrap().layout_calls, 2);
    assert_eq!(observed.lock().unwrap().render_calls, 2);

    ui.try_update(&Window::new(content()), now, &mut open)
        .unwrap();
    let new_window_root = ui.tree().root().unwrap();
    assert_ne!(new_window_root, plain_root);
    assert!(ui.tree().node_ref(plain_root).is_none());
    assert_eq!(child_at(ui.tree(), new_window_root, 0), child);
    assert_eq!(
        ui.tree().node_ref(child).unwrap().parent(),
        Some(new_window_root)
    );
    let leaf_node = ui.tree().node_ref(leaf).unwrap();
    assert!(!leaf_node.caches().has_layout());
    assert!(!leaf_node.caches().has_measure());
    assert!(!leaf_node.caches().has_render());
    let new_native = native_id(&ui, new_window_root);
    assert_ne!(old_native, new_native);
    ui.layout_window(new_native, now);
    ui.render_window(new_native, now).unwrap();
    assert_eq!(observed.lock().unwrap().layout_calls, 3);
    assert_eq!(observed.lock().unwrap().render_calls, 3);
}

#[test]
fn declarative_cursor_resolution_is_isolated_per_window() {
    struct CursorView {
        icon: Option<CursorIcon>,
    }
    struct CursorWidget {
        icon: Option<CursorIcon>,
    }
    impl View for CursorView {
        type W = CursorWidget;
        type ChildData = ();
        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            _: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = if let Some(mut widget) = widget {
                widget.icon = self.icon;
                widget
            } else {
                Box::new(CursorWidget { icon: self.icon })
            };
            (widget, Dirty::empty())
        }
    }
    impl Widget for CursorWidget {
        type V = CursorView;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for CursorWidget {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: HitPolicy::OPAQUE,
                ..Default::default()
            }
        }

        fn cursor(&self, _: Bounds, _: MouseRay, _: &mut Context) -> Option<CursorIcon> {
            self.icon
        }
    }

    impl WidgetRender for CursorWidget {}

    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let view = WindowList(vec![
        Window::new(CursorView {
            icon: Some(CursorIcon::Pointer),
        })
        .with_key(1)
        .with_config(config("a", Some(Apply::Init([100, 80].into())))),
        Window::new(CursorView {
            icon: Some(CursorIcon::Text),
        })
        .with_key(2)
        .with_config(config("b", Some(Apply::Init([100, 80].into())))),
    ]);
    update(&mut ui, &event_loop, &view);
    let root = ui.tree().root().unwrap();
    let win_a = native_id(&ui, child_at(ui.tree(), root, 0));
    let win_b = native_id(&ui, child_at(ui.tree(), root, 1));
    let _ = ui.poll_window(win_a, now).unwrap();
    ui.layout_window(win_a, now);
    let _ = ui.poll_window(win_b, now).unwrap();
    ui.layout_window(win_b, now);

    let _ = ui.input_window(win_a, &mouse_event(5.0, 5.0), now);
    assert_eq!(
        ui.windows().entry(win_a).unwrap().platform().cursor_icon(),
        CursorIcon::Pointer
    );
    assert_eq!(
        ui.windows().entry(win_b).unwrap().platform().cursor_icon(),
        CursorIcon::Default
    );

    let _ = ui.input_window(win_b, &mouse_event(5.0, 5.0), now);
    assert_eq!(
        ui.windows().entry(win_a).unwrap().platform().cursor_icon(),
        CursorIcon::Pointer
    );
    assert_eq!(
        ui.windows().entry(win_b).unwrap().platform().cursor_icon(),
        CursorIcon::Text
    );

    // Moving outside bounds in window A resets only window A to Default.
    let _ = ui.input_window(win_a, &mouse_event(500.0, 500.0), now);
    assert_eq!(
        ui.windows().entry(win_a).unwrap().platform().cursor_icon(),
        CursorIcon::Default
    );
    assert_eq!(
        ui.windows().entry(win_b).unwrap().platform().cursor_icon(),
        CursorIcon::Text
    );
}

#[test]
fn window_focus_loss_releases_capture_and_resets_cursor_for_that_window_only() {
    struct CaptureView {
        icon: CursorIcon,
        events: Arc<Mutex<Vec<WidgetEvent>>>,
    }
    struct CaptureWidget {
        icon: CursorIcon,
        events: Arc<Mutex<Vec<WidgetEvent>>>,
    }
    impl View for CaptureView {
        type W = CaptureWidget;
        type ChildData = ();
        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            _: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = if let Some(mut widget) = widget {
                widget.icon = self.icon;
                widget
            } else {
                Box::new(CaptureWidget {
                    icon: self.icon,
                    events: Arc::clone(&self.events),
                })
            };
            (widget, Dirty::empty())
        }
    }
    impl Widget for CaptureWidget {
        type V = CaptureView;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for CaptureWidget {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: HitPolicy::OPAQUE,
                ..Default::default()
            }
        }

        fn cursor(&self, _: Bounds, _: MouseRay, _: &mut Context) -> Option<CursorIcon> {
            Some(self.icon)
        }

        fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
            InputEffect {
                capture: PointerCapture::Exclusive,
                ..InputEffect::default()
            }
        }

        fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> Dirty {
            self.events.lock().unwrap().push(event);
            Dirty::RENDER
        }
    }

    impl WidgetRender for CaptureWidget {}

    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let events = Arc::default();
    let view = Window::new(CaptureView {
        icon: CursorIcon::Grabbing,
        events: Arc::clone(&events),
    })
    .with_config(config("focus-test", Some(Apply::Init([100, 80].into()))));
    update(&mut ui, &event_loop, &view);
    let win = ui.window_ids()[0];
    let _ = ui.poll_window(win, now).unwrap();
    ui.layout_window(win, now);

    let _ = ui.input_window(win, &mouse_event(5.0, 5.0), now);
    assert_eq!(
        ui.windows().entry(win).unwrap().platform().cursor_icon(),
        CursorIcon::Grabbing
    );
    events.lock().unwrap().clear();

    let result = ui.window_event(win, &WindowEvent::Focus(false));
    assert_eq!(result, Some(Dirty::RENDER));
    let notified = events.lock().unwrap().clone();
    assert!(notified.contains(&WidgetEvent::CaptureLost));
    assert!(notified.contains(&WidgetEvent::HoverChanged(Presence::None)));
    assert_eq!(
        ui.windows().entry(win).unwrap().platform().cursor_icon(),
        CursorIcon::Default
    );
    assert_eq!(
        ui.windows()
            .entry(win)
            .unwrap()
            .platform()
            .pushed_cursor_icon(),
        CursorIcon::Default
    );
}

#[test]
fn window_focus_events_retain_and_restore_widget_focus() {
    struct FocusView {
        events: Arc<Mutex<Vec<WidgetEvent>>>,
    }
    struct FocusWidget {
        events: Arc<Mutex<Vec<WidgetEvent>>>,
    }
    impl View for FocusView {
        type W = FocusWidget;
        type ChildData = ();
        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            _: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = widget.unwrap_or_else(|| {
                Box::new(FocusWidget {
                    events: Arc::clone(&self.events),
                })
            });
            (widget, Dirty::empty())
        }
    }
    impl Widget for FocusWidget {
        type V = FocusView;

        fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
            Measured::exact(bounds())
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for FocusWidget {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: HitPolicy::OPAQUE,
                focus: FocusPolicy::TabStop,
                ..Default::default()
            }
        }

        fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> Dirty {
            self.events.lock().unwrap().push(event);
            Dirty::RENDER
        }
    }

    impl WidgetRender for FocusWidget {}

    let event_loop = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let events = Arc::default();
    let view = Window::new(FocusView {
        events: Arc::clone(&events),
    })
    .with_config(config("focus-restore", Some(Apply::Init([100, 80].into()))));
    update(&mut ui, &event_loop, &view);
    let win = ui.window_ids()[0];
    let _ = ui.poll_window(win, now).unwrap();
    ui.layout_window(win, now);

    let press = mouse_click_event(
        5.0,
        5.0,
        PhysicalMouseButton::Left,
        ElementState::Pressed(0),
    );
    let _ = ui.input_window(win, &press, now);
    events.lock().unwrap().clear();

    assert_eq!(
        ui.window_event(win, &WindowEvent::Focus(false)),
        Some(Dirty::RENDER)
    );
    assert!(events.lock().unwrap().contains(&WidgetEvent::FocusChanged {
        presence: Presence::None,
        reason: FocusReason::Programmatic,
    }));

    events.lock().unwrap().clear();
    assert_eq!(
        ui.window_event(win, &WindowEvent::Focus(true)),
        Some(Dirty::RENDER)
    );
    assert_eq!(
        *events.lock().unwrap(),
        vec![WidgetEvent::FocusChanged {
            presence: Presence::Direct,
            reason: FocusReason::Pointer,
        }]
    );
}
