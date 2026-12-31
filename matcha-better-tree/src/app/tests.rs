use std::sync::{Arc, Mutex, mpsc};

use gpu_utils::gpu::{Gpu, GpuDescriptor};
use matcha_window::adapter::{Adapter, EventLoop};
use matcha_window::event::device_event::{DeviceEvent, DeviceEventData, MouseInput};
use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy};

use super::{App, RedrawHandle};
use crate::component::{Component, ComponentView, EventSender};
use crate::context::Context;
use crate::metrics::{Bounds, Constraints};
use crate::tests::WindowList;
use crate::widget::{
    AppLifecycle, Children, Dirty, Draw, HitPolicy, InputEffect, InputPolicy, LayoutEffect,
    MeasureChildren, TreeContext, View, Widget, WidgetEvent, WidgetInput, WidgetRender,
};
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};

mod polling;
mod presence;

fn noop_gpu() -> Gpu {
    futures::executor::block_on(Gpu::new(GpuDescriptor::noop())).unwrap()
}

#[derive(Debug, PartialEq, Eq)]
enum Observed {
    Evaluated(usize),
    Built(usize),
    Updated(usize),
    Rendered(usize),
    CloseRequested,
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
type ButtonInput = dyn Fn() + Send + Sync;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
type ButtonInput = dyn Fn();

#[derive(Clone)]
struct Button {
    value: usize,
    on_input: Arc<ButtonInput>,
    observed: mpsc::Sender<Observed>,
}

impl View for Button {
    type W = Self;
    type ChildData = ();

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        if let Some(mut widget) = widget {
            let cx = &mut ctx.context();
            (*widget).clone_from(self);
            cx.resource::<mpsc::Sender<Observed>>()
                .expect("app preserves resources across passes")
                .send(Observed::Updated(widget.value))
                .unwrap();
            (widget, Dirty::RENDER)
        } else {
            ctx.context()
                .insert_resource(self.observed.clone())
                .send(Observed::Built(self.value))
                .unwrap();
            (Box::new(self.clone()), Dirty::empty())
        }
    }
}

impl Widget for Button {
    type V = Self;

    fn measure(
        &self,
        _: Constraints,
        _: MeasureChildren<'_>,
        _: &mut Context,
    ) -> crate::metrics::Measured {
        crate::metrics::Measured::default()
    }
}

impl WidgetInput for Button {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            ..Default::default()
        }
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
        (self.on_input)();
        InputEffect::default()
    }
}

impl WidgetRender for Button {
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.observed.send(Observed::Rendered(self.value)).unwrap();
        Draw::default()
    }
}

enum Action {
    Increment,
    Close,
}

struct CounterProps {
    observed: mpsc::Sender<Observed>,
}

struct Counter {
    value: usize,
    open: bool,
    observed: mpsc::Sender<Observed>,
}

impl Counter {
    fn view_and_events() -> (ComponentView<Self>, mpsc::Receiver<Observed>) {
        let (observed, events) = mpsc::channel();
        (ComponentView::new(CounterProps { observed }), events)
    }
}

#[test]
fn app_validates_the_supplied_renderer_config() {
    let (view, _events) = Counter::view_and_events();
    let config = super::PlainRendererConfig {
        sample_count: 3,
        ..Default::default()
    };
    assert!(App::with_renderer_config(view, noop_gpu(), config).is_err());
}

#[test]
fn unsupported_window_msaa_is_resolved_once_per_change_before_frame_start() {
    use crate::tests::headless_factory;
    use std::cell::Cell;

    let events = HeadlessEventLoop::new();
    let presentation = super::Presentation::new(noop_gpu(), Default::default()).unwrap();
    let mut ui = super::WindowedUi::new();
    let calls = Cell::new(0);
    let now = web_time::Instant::now();
    for (samples, expected_calls) in [(3, 1), (3, 1), (1, 2), (3, 3)] {
        let (content, _events) = Counter::view_and_events();
        let view = Window::new(content).with_renderer_config(super::PlainRendererConfig {
            sample_count: samples,
            depth_test: true,
        });
        ui.declare(&view, now);
        let (ready, error) = ui.flush_windows_with_renderer(
            now,
            |config| {
                calls.set(calls.get() + 1);
                presentation.resolve_renderer(config)
            },
            &mut headless_factory(&events),
        );
        assert!(error.is_none());
        let id = ready.into_iter().next().unwrap();
        let env = ui.begin_frame(id, now).unwrap();
        assert_eq!(env.sample_count, 1);
        assert!(env.depth.test);
        assert_eq!(calls.get(), expected_calls);
    }
}

impl Component for Counter {
    type Props = CounterProps;
    type Message = Action;

    fn new(props: &CounterProps) -> Self {
        Self {
            value: 0,
            open: true,
            observed: props.observed.clone(),
        }
    }

    fn update(&mut self, action: Action, _: &mut Context, _: &EventSender<Action>) {
        match action {
            Action::Increment => self.value += 1,
            Action::Close => self.open = false,
        }
    }

    fn view(&mut self, _: &mut Context, events: EventSender<Action>) -> impl View {
        self.observed.send(Observed::Evaluated(self.value)).unwrap();
        if !self.open {
            return WindowList(Vec::new());
        }
        let inc_events = events.clone();
        let window = Window::new(Button {
            value: self.value,
            on_input: Arc::new(move || {
                inc_events.try_emit(Action::Increment).unwrap();
            }),
            observed: self.observed.clone(),
        })
        .with_config(WindowConfig {
            inner_size: Some(Apply::Init([64, 64].into())),
            ..WindowConfig::default()
        });
        let observed = self.observed.clone();
        WindowList(vec![window.on_close_requested(move || {
            observed.send(Observed::CloseRequested).unwrap();
            let _ = events.try_emit(Action::Close);
        })])
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[tokio::test]
async fn lifecycle_uses_app_runtime_mounts_in_init_and_reaches_window_widgets() {
    use tokio::runtime::{Handle, Id};

    #[derive(Clone)]
    struct ChildProbe(mpsc::Sender<(&'static str, Id)>);

    impl View for ChildProbe {
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            (widget.unwrap_or_else(|| Box::new(self.clone())), Dirty::empty())
        }
    }

    impl Widget for ChildProbe {
        type V = Self;

        fn measure(
            &self,
            _: Constraints,
            _: MeasureChildren<'_>,
            _: &mut Context,
        ) -> crate::metrics::Measured {
            crate::metrics::Measured::default()
        }

        fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for ChildProbe {
        fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context) -> Dirty {
            if let WidgetEvent::AppLifecycle(event) = event {
                let tag = match event {
                    AppLifecycle::Resumed => "child:resumed",
                    AppLifecycle::Suspended => "child:suspended",
                    AppLifecycle::Exiting => "child:exiting",
                };
                self.0.send((tag, Handle::current().id())).unwrap();
            }
            Dirty::empty()
        }
    }

    impl WidgetRender for ChildProbe {}

    struct RootProbe {
        tx: mpsc::Sender<(&'static str, Id)>,
    }

    impl RootProbe {
        fn record(&self, event: &'static str) {
            self.tx.send((event, Handle::current().id())).unwrap();
        }
    }

    impl Component for RootProbe {
        type Props = mpsc::Sender<(&'static str, Id)>;
        type Message = ();

        fn new(props: &Self::Props) -> Self {
            Self { tx: props.clone() }
        }

        fn init(&mut self, ctx: &mut Context, _: &EventSender<()>) {
            self.record("root:init");
            ctx.request_redraw();
        }

        fn lifecycle(&mut self, event: AppLifecycle, ctx: &mut Context, _: &EventSender<()>) {
            let tag = match event {
                AppLifecycle::Resumed => "root:resumed",
                AppLifecycle::Suspended => "root:suspended",
                AppLifecycle::Exiting => "root:exiting",
            };
            self.record(tag);
            ctx.request_redraw();
        }

        fn update(&mut self, (): (), _: &mut Context, _: &EventSender<()>) {}

        fn view(&mut self, _: &mut Context, _: EventSender<()>) -> impl View {
            self.record("root:view");
            Window::new(ChildProbe(self.tx.clone()))
        }
    }

    let outer = Handle::current().id();
    let (events, observed) = mpsc::channel();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(ComponentView::<RootProbe>::new(events), noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    let (first, app) = observed.try_recv().unwrap();
    assert_eq!(first, "root:init");
    assert_ne!(app, outer);
    assert_eq!(Handle::current().id(), outer);
    assert_eq!(proxy.drain_commands(), [()]);
    assert!(event_loop.created_window_ids().is_empty());

    let expect = |event| {
        assert_eq!(observed.try_recv().unwrap(), (event, app));
        assert_eq!(Handle::current().id(), outer);
    };
    adapter.resumed(&event_loop);
    expect("root:resumed");
    assert!(observed.try_recv().is_err());
    assert!(proxy.drain_commands().is_empty());

    adapter.create_surface(&event_loop);
    expect("root:view");
    assert!(observed.try_recv().is_err());
    let [window]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    adapter.render(window);

    adapter.destroy_surface(&event_loop);
    adapter.suspended(&event_loop);
    expect("root:suspended");
    expect("child:suspended");
    assert!(observed.try_recv().is_err());
    assert_eq!(proxy.drain_commands(), [()]);
    adapter.ui_command(&event_loop, ());
    assert!(observed.try_recv().is_err());

    adapter.resumed(&event_loop);
    expect("root:resumed");
    expect("child:resumed");
    assert!(observed.try_recv().is_err());
    assert!(proxy.drain_commands().is_empty());

    adapter.create_surface(&event_loop);
    assert!(observed.try_recv().is_err());

    adapter.exiting(&event_loop);
    expect("root:exiting");
    expect("child:exiting");
    assert!(observed.try_recv().is_err());
    assert!(proxy.drain_commands().is_empty());
}

#[test]
fn close_requests_reach_the_component_until_it_removes_the_window() {
    let (view, observed) = Counter::view_and_events();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(view, noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    let [window]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(0)]
    );
    for _ in 0..2 {
        adapter.window_event(&event_loop, window, WindowEvent::CloseRequested);
    }
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::CloseRequested, Observed::CloseRequested]
    );
    assert!(!event_loop.exiting());
    assert_eq!(proxy.drain_commands(), [()]);

    adapter.ui_command(&event_loop, ());
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(0)]
    );
    adapter.window_event(&event_loop, window, WindowEvent::CloseRequested);
    assert!(proxy.drain_commands().is_empty());
    assert_eq!(observed.try_iter().count(), 0);
}

#[test]
fn widget_input_batches_messages_and_updates_the_mounted_widget() {
    let (view, observed) = Counter::view_and_events();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(view, noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    assert_eq!(observed.try_iter().count(), 0);
    assert!(proxy.drain_commands().is_empty());
    assert!(event_loop.created_window_ids().is_empty());

    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(0)]
    );
    let [window]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    adapter.render(window);
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Built(0), Observed::Rendered(0)]
    );
    for x in [1.0, 2.0, 3.0] {
        let event = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: [x, 1.0] }),
        });
        adapter.device_event(&event_loop, window, event);
    }
    assert_eq!(observed.try_iter().count(), 0);
    assert_eq!(proxy.drain_commands(), [()]);
    adapter.ui_command(&event_loop, ());
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(3)]
    );
    adapter.render(window);
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Updated(3), Observed::Rendered(3)]
    );
    assert!(proxy.drain_commands().is_empty());
    adapter.ui_command(&event_loop, ());
    assert_eq!(observed.try_iter().count(), 0);
    adapter.destroy_surface(&event_loop);
    adapter.suspended(&event_loop);
    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    adapter.create_surface(&event_loop);
    assert_eq!(event_loop.created_window_ids(), [window]);
    // No new messages arrived while suspended, so the retained Component does not re-evaluate.
    assert_eq!(observed.try_iter().count(), 0);
    adapter.render(window);
    assert_eq!(observed.try_iter().count(), 0);
}

#[test]
fn surface_creation_and_resume_request_one_redraw_per_window() {
    let (view, _observed) = Counter::view_and_events();
    let event_loop = HeadlessEventLoop::new();
    let mut adapter = Adapter::new(App::new(view, noop_gpu()));
    adapter.init(Box::new(HeadlessEventLoopProxy::new()), &event_loop);
    adapter.create_surface(&event_loop);
    let id = event_loop.created_window_ids()[0];
    let redraws = || event_loop.redraw_request_count(id);
    assert_eq!(redraws(), Some(1));

    adapter.destroy_surface(&event_loop);
    adapter.create_surface(&event_loop);
    assert_eq!(redraws(), Some(2));

    // Headless windows stay surfaceless, so attachment alone also needs a frame.
    adapter.create_surface(&event_loop);
    assert_eq!(redraws(), Some(3));
}

#[test]
fn a_recreated_native_window_has_a_fresh_input_route_and_viewport() {
    let (view, _observed) = Counter::view_and_events();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(view, noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    adapter.create_surface(&event_loop);
    let old = event_loop.created_window_ids()[0];
    adapter
        .app()
        .ui
        .window(old)
        .unwrap()
        .request_inner_size(8, 8);
    adapter.window_event(
        &event_loop,
        old,
        WindowEvent::Resized {
            inner_size: [16.0; 2],
            outer_size: [16.0; 2],
        },
    );
    let config = adapter
        .app()
        .ui
        .window(old)
        .unwrap()
        .surface()
        .surface_config();
    assert_eq!([config.width, config.height], [8, 8]);
    adapter.render(old);
    adapter.window_destroyed(&event_loop, old);
    assert_eq!(proxy.drain_commands(), [()]);
    adapter.ui_command(&event_loop, ());
    let [_, new]: [_; 2] = event_loop.created_window_ids().try_into().unwrap();
    let mouse = DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Moved {
            position: [40.0; 2],
        }),
    });
    adapter.device_event(&event_loop, old, mouse.clone());
    assert!(proxy.drain_commands().is_empty());
    adapter.device_event(&event_loop, new, mouse.clone());
    assert!(
        proxy.drain_commands().is_empty(),
        "no input before the first frame"
    );
    adapter.render(new);
    adapter.device_event(&event_loop, new, mouse);
    assert_eq!(proxy.drain_commands(), [()]);
}

#[test]
fn requests_during_view_are_delivered_on_the_next_dispatch() {
    struct RequestTwiceProps {
        observed: mpsc::Sender<Observed>,
        sender: mpsc::Sender<(EventSender<()>, RedrawHandle)>,
    }

    struct RequestTwice {
        observed: mpsc::Sender<Observed>,
        requests_left: usize,
        sender: mpsc::Sender<(EventSender<()>, RedrawHandle)>,
    }

    impl Component for RequestTwice {
        type Props = RequestTwiceProps;
        type Message = ();

        fn new(props: &RequestTwiceProps) -> Self {
            Self {
                observed: props.observed.clone(),
                requests_left: 2,
                sender: props.sender.clone(),
            }
        }

        fn init(&mut self, ctx: &mut Context, events: &EventSender<()>) {
            self.sender
                .send((events.clone(), ctx.redraw_handle()))
                .expect("send handles");
        }

        fn update(&mut self, (): (), _: &mut Context, _: &EventSender<()>) {}

        fn view(&mut self, _: &mut Context, events: EventSender<()>) -> impl View {
            self.observed.send(Observed::Evaluated(0)).unwrap();
            if self.requests_left > 0 {
                self.requests_left -= 1;
                events.try_emit(()).unwrap();
            }
            Window::new(WindowList::<Button>(Vec::new()))
        }
    }

    let (observed_tx, observed) = mpsc::channel();
    let (sender, handle_rx) = mpsc::channel();
    let view = ComponentView::<RequestTwice>::new(RequestTwiceProps {
        observed: observed_tx,
        sender,
    });
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(view, noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    let (events, handle) = handle_rx.try_recv().expect("init supplied handles");
    adapter.create_surface(&event_loop);
    for _ in 0..2 {
        assert_eq!(proxy.drain_commands(), [()]);
        adapter.ui_command(&event_loop, ());
    }
    assert!(proxy.drain_commands().is_empty());
    adapter.destroy_surface(&event_loop);
    adapter.suspended(&event_loop);
    for _ in 0..3 {
        events.try_emit(()).unwrap();
    }
    assert_eq!(proxy.drain_commands(), [()]);
    adapter.ui_command(&event_loop, ());
    assert_eq!(
        observed
            .try_iter()
            .filter(|o| matches!(o, Observed::Evaluated(_)))
            .count(),
        3
    );
    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(0)]
    );
    assert_eq!(event_loop.created_window_ids().len(), 1);
    assert!(proxy.drain_commands().is_empty());
    adapter.exiting(&event_loop);
    handle.request();
    assert!(proxy.drain_commands().is_empty());
    drop(adapter);
    handle.request();
    assert!(proxy.drain_commands().is_empty());
}

#[test]
fn window_factory_runs_only_on_the_first_draw_of_each_declaration() {
    let (sent, received) = mpsc::channel();
    let view = Window::new_with(move || {
        sent.send(()).unwrap();
        crate::tests::WindowList::<Button>(Vec::new())
    });
    let mut adapter = Adapter::new(App::new(view, noop_gpu()));
    let event_loop = HeadlessEventLoop::new();
    adapter.init(Box::new(HeadlessEventLoopProxy::new()), &event_loop);
    adapter.create_surface(&event_loop);
    let id = event_loop.created_window_ids()[0];
    assert!(received.try_recv().is_err());
    adapter.render(id);
    adapter.render(id);
    assert_eq!(received.try_iter().count(), 1);
}
