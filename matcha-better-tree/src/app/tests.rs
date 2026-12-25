use std::sync::{Arc, Mutex, mpsc};

use gpu_utils::gpu::{Gpu, GpuDescriptor};
use matcha_window::adapter::{Adapter, EventLoop};
use matcha_window::event::device_event::{DeviceEvent, DeviceEventData, MouseInput};
use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy};

use super::App;
use super::model::{Model, ModelContext, ViewUpdateHandle};
use crate::context::{BuildContext, Context};
use crate::metrics::{Bounds, Constraints};
use crate::tests::WindowList;
use crate::tree::reconcile::DeclContext;
use crate::widget::{
    Children, Dirty, Draw, HitPolicy, InputEffect, LayoutEffect, MeasureChildren, View, Widget,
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
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext) -> impl Widget<V = Self> {
        ctx.context()
            .insert_resource(self.observed.clone())
            .send(Observed::Built(self.value))
            .unwrap();
        self.clone()
    }
}

impl Widget for Button {
    type V = Self;

    fn update(&mut self, view: &Self, ctx: &mut Context) -> Dirty {
        self.clone_from(view);
        ctx.resource::<mpsc::Sender<Observed>>()
            .expect("app preserves resources across passes")
            .send(Observed::Updated(self.value))
            .unwrap();
        Dirty::RENDER
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
        (self.on_input)();
        InputEffect::default()
    }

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

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.observed.send(Observed::Rendered(self.value)).unwrap();
        Draw::default()
    }
}

enum Action {
    Increment,
    Close,
}

struct Counter {
    value: usize,
    open: bool,
    sender: mpsc::Sender<Action>,
    pending: Mutex<mpsc::Receiver<Action>>,
    observed: mpsc::Sender<Observed>,
}

impl Counter {
    fn new() -> (Self, mpsc::Receiver<Observed>) {
        let (sender, pending) = mpsc::channel();
        let (observed, events) = mpsc::channel();
        (
            Self {
                value: 0,
                open: true,
                sender,
                pending: Mutex::new(pending),
                observed,
            },
            events,
        )
    }
}

#[test]
fn app_validates_the_supplied_renderer_config() {
    let (model, _events) = Counter::new();
    let config = super::PlainRendererConfig { sample_count: 3 };
    assert!(App::with_renderer_config(model, noop_gpu(), config).is_err());
}

impl Model for Counter {
    fn view(&mut self, ctx: &ModelContext<'_>) -> impl View {
        for action in self.pending.get_mut().unwrap().try_iter() {
            match action {
                Action::Increment => self.value += 1,
                Action::Close => self.open = false,
            }
        }
        self.observed.send(Observed::Evaluated(self.value)).unwrap();
        if !self.open {
            return WindowList(Vec::new());
        }
        let sender = self.sender.clone();
        let button_update = ctx.view_update_handle().clone();
        let window = Window::new(Button {
            value: self.value,
            on_input: Arc::new(move || {
                sender.send(Action::Increment).unwrap();
                button_update.request();
            }),
            observed: self.observed.clone(),
        })
        .with_config(WindowConfig {
            inner_size: Some(Apply::Init([64, 64].into())),
            ..WindowConfig::default()
        });
        let sender = self.sender.clone();
        let view_update_handle = ctx.view_update_handle().clone();
        let observed = self.observed.clone();
        WindowList(vec![window.on_close_requested(move || {
            observed.send(Observed::CloseRequested).unwrap();
            sender.send(Action::Close).unwrap();
            view_update_handle.request();
        })])
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[tokio::test]
async fn root_lifecycle_uses_the_model_runtime_and_defers_view_until_surfaces_are_allowed() {
    use tokio::runtime::{Handle, Id};

    struct Probe(mpsc::Sender<(&'static str, Id)>);

    impl Probe {
        fn record(&self, event: &'static str) {
            self.0.send((event, Handle::current().id())).unwrap();
        }

        fn notify(&self, event: &'static str, ctx: &ModelContext<'_>) {
            self.record(event);
            ctx.view_update_handle().request();
        }
    }

    impl Model for Probe {
        fn init(&mut self, ctx: &ModelContext<'_>) {
            self.notify("init", ctx);
        }

        fn resumed(&mut self, ctx: &ModelContext<'_>) {
            self.notify("resumed", ctx);
        }

        fn suspended(&mut self, ctx: &ModelContext<'_>) {
            self.notify("suspended", ctx);
        }

        fn exiting(&mut self, ctx: &ModelContext<'_>) {
            self.notify("exiting", ctx);
        }

        fn view(&mut self, _: &ModelContext<'_>) -> impl View {
            self.record("view");
            WindowList::<Button>(Vec::new())
        }
    }

    let outer = Handle::current().id();
    let (events, observed) = mpsc::channel();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(Probe(events), noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    let (first, app) = observed.try_recv().unwrap();
    assert_eq!(first, "init");
    assert_ne!(app, outer);
    assert_eq!(Handle::current().id(), outer);
    assert_eq!(proxy.drain_commands(), [()]);

    let expect = |event| {
        assert_eq!(observed.try_recv().unwrap(), (event, app));
        assert!(observed.try_recv().is_err());
        assert_eq!(Handle::current().id(), outer);
    };
    adapter.resumed(&event_loop);
    expect("resumed");
    assert!(proxy.drain_commands().is_empty());
    adapter.create_surface(&event_loop);
    expect("view");

    adapter.destroy_surface(&event_loop);
    adapter.suspended(&event_loop);
    expect("suspended");
    assert_eq!(proxy.drain_commands(), [()]);
    adapter.ui_command(&event_loop, ());
    assert!(observed.try_recv().is_err());
    adapter.resumed(&event_loop);
    expect("resumed");
    assert!(proxy.drain_commands().is_empty());
    adapter.create_surface(&event_loop);
    expect("view");

    adapter.exiting(&event_loop);
    expect("exiting");
    assert!(proxy.drain_commands().is_empty());
}

#[test]
fn close_requests_reach_the_model_until_it_removes_the_window() {
    let (model, observed) = Counter::new();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(model, noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    let [window]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(0), Observed::Built(0)]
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
    let (counter, observed) = Counter::new();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(counter, noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    assert_eq!(observed.try_iter().count(), 0);
    assert!(proxy.drain_commands().is_empty());
    assert!(event_loop.created_window_ids().is_empty());

    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(0), Observed::Built(0)]
    );
    let [window]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    adapter.render(window);
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Rendered(0)]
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
        [Observed::Evaluated(3), Observed::Updated(3)]
    );
    adapter.render(window);
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Rendered(3)]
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
    assert_eq!(
        observed.try_iter().collect::<Vec<_>>(),
        [Observed::Evaluated(3), Observed::Updated(3)]
    );
}

#[test]
fn surface_creation_and_resume_request_one_redraw_per_window() {
    let (counter, _observed) = Counter::new();
    let event_loop = HeadlessEventLoop::new();
    let mut adapter = Adapter::new(App::new(counter, noop_gpu()));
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
    let (counter, _observed) = Counter::new();
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(counter, noop_gpu()));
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
    adapter.device_event(&event_loop, new, mouse);
    assert_eq!(proxy.drain_commands(), [()]);
}

#[test]
fn requests_during_view_are_delivered_on_the_next_dispatch() {
    struct RequestTwice {
        counter: Counter,
        requests_left: usize,
        first_handle: Option<mpsc::Sender<ViewUpdateHandle>>,
    }

    impl Model for RequestTwice {
        fn view(&mut self, ctx: &ModelContext<'_>) -> impl View {
            if let Some(sender) = self.first_handle.take() {
                sender.send(ctx.view_update_handle().clone()).expect("send handle");
            }
            if self.requests_left > 0 {
                self.requests_left -= 1;
                ctx.view_update_handle().request();
            }
            self.counter.view(ctx)
        }
    }

    let (counter, observed) = Counter::new();
    let (sender, handle) = mpsc::channel();
    let model = RequestTwice {
        counter,
        requests_left: 2,
        first_handle: Some(sender),
    };
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    let mut adapter = Adapter::new(App::new(model, noop_gpu()));
    adapter.init(Box::new(proxy.clone()), &event_loop);
    adapter.create_surface(&event_loop);
    for _ in 0..2 {
        assert_eq!(proxy.drain_commands(), [()]);
        adapter.ui_command(&event_loop, ());
    }
    assert!(proxy.drain_commands().is_empty());
    adapter.destroy_surface(&event_loop);
    adapter.suspended(&event_loop);
    let handle = handle.try_recv().expect("initial view supplied the handle");
    for _ in 0..3 {
        handle.request();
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
        [Observed::Evaluated(0), Observed::Updated(0)]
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
