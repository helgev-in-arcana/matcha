use std::num::NonZeroUsize;
use std::sync::mpsc;

use futures::FutureExt;
use futures::executor::LocalPool;
use futures::future::RemoteHandle;
use futures::task::LocalSpawnExt;
use matcha_window::adapter::Adapter;
use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy};

use gpu_utils::gpu::{Gpu, GpuDescriptor};

use super::{Component, ComponentView, EmitError, EventSender, TryEmitError};
use crate::app::App;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::metrics::{Bounds, Constraints};
use crate::widget::{
    AppLifecycle, Children, Dirty, Draw, LayoutEffect, MeasureChildren, TreeContext, View, Widget,
};
use crate::window::Window;

struct Empty;

impl View for Empty {
    type W = Self;
    type ChildData = ();
    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(Empty));
        (widget, Dirty::empty())
    }
}

impl Widget for Empty {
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
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

struct Host<V: View> {
    adapter: Adapter<App<V>>,
    event_loop: HeadlessEventLoop,
    proxy: HeadlessEventLoopProxy<App<V>>,
}

impl<V: View> Host<V> {
    fn init(view: V) -> Self {
        let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop())).unwrap();
        let mut adapter = Adapter::new(App::new(view, gpu));
        let event_loop = HeadlessEventLoop::new();
        let proxy = HeadlessEventLoopProxy::new();
        adapter.init(Box::new(proxy.clone()), &event_loop);
        Self {
            adapter,
            event_loop,
            proxy,
        }
    }

    fn mount(view: V) -> Self {
        let mut host = Self::init(view);
        host.adapter.create_surface(&host.event_loop);
        host
    }

    fn dispatch(&mut self) {
        assert_eq!(self.proxy.drain_commands(), [()]);
        self.adapter.ui_command(&self.event_loop, ());
    }
}

#[derive(Debug)]
enum Edit {
    Append(u32),
    AppendLater(u32),
    Hold(mpsc::Sender<()>),
}

#[derive(Clone)]
struct TabProps {
    initialized: mpsc::Sender<EventSender<Edit>>,
    values: mpsc::Sender<u32>,
}

struct Tab {
    value: u32,
    initialized: mpsc::Sender<EventSender<Edit>>,
    values: mpsc::Sender<u32>,
}

struct TabProbe {
    initialized: mpsc::Receiver<EventSender<Edit>>,
    values: mpsc::Receiver<u32>,
}

fn tab() -> (TabProps, TabProbe) {
    let (init_tx, initialized) = mpsc::channel();
    let (value_tx, values) = mpsc::channel();
    let props = TabProps {
        initialized: init_tx,
        values: value_tx,
    };
    (
        props,
        TabProbe {
            initialized,
            values,
        },
    )
}

impl Component for Tab {
    type Props = TabProps;
    type Message = Edit;

    fn new(props: &TabProps) -> Self {
        Self {
            value: 0,
            initialized: props.initialized.clone(),
            values: props.values.clone(),
        }
    }

    fn init(&mut self, _: &mut Context, events: &EventSender<Edit>) {
        events.try_emit(Edit::Append(5)).unwrap();
        self.initialized.send(events.clone()).unwrap();
    }

    fn update(&mut self, edit: Edit, _: &mut Context, events: &EventSender<Edit>) {
        match edit {
            Edit::Append(digit) => self.value = self.value * 10 + digit,
            Edit::AppendLater(digit) => events.try_emit(Edit::Append(digit)).unwrap(),
            Edit::Hold(sender) => drop(sender),
        }
    }

    fn view(&mut self, _: &mut Context, events: EventSender<Edit>) -> impl View {
        self.values.send(self.value).unwrap();
        Window::new(Empty).on_close_requested(move || events.try_emit(Edit::Append(1)).unwrap())
    }
}

#[test]
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn widget_and_task_messages_are_batched_in_order_and_self_sends_wait() {
    let (tab, probe) = tab();
    let mut host = Host::mount(ComponentView::<Tab>::new(tab));
    let events = probe.initialized.try_recv().unwrap();
    // `init` ran during `App::init` and queued `Append(5)`, processed on the first poll.
    assert_eq!(probe.values.try_recv().unwrap(), 5);
    assert_eq!(host.proxy.drain_commands(), [()]);
    let [window] = host.event_loop.created_window_ids().try_into().unwrap();
    host.adapter
        .window_event(&host.event_loop, window, WindowEvent::CloseRequested);
    std::thread::spawn(move || {
        events.try_emit(Edit::Append(2)).unwrap();
        events.try_emit(Edit::AppendLater(4)).unwrap();
        events.try_emit(Edit::Append(3)).unwrap();
    })
    .join()
    .unwrap();
    assert!(probe.values.try_recv().is_err());

    host.dispatch();
    assert_eq!(probe.values.try_iter().collect::<Vec<_>>(), [5123]);
    host.dispatch();
    assert_eq!(probe.values.try_iter().collect::<Vec<_>>(), [51234]);
    assert!(host.proxy.drain_commands().is_empty());
    assert!(probe.initialized.try_recv().is_err());
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[tokio::test]
async fn child_init_spawns_on_the_app_runtime_and_wakes_its_component() {
    use std::time::Duration;
    use tokio::runtime::{Handle, Id};

    #[derive(Clone)]
    struct ChildProps {
        evaluations: mpsc::Sender<Id>,
        sent: mpsc::Sender<()>,
        updates: mpsc::Sender<(Id, Id)>,
    }

    struct Child {
        evaluations: mpsc::Sender<Id>,
        sent: mpsc::Sender<()>,
        updates: mpsc::Sender<(Id, Id)>,
    }

    impl Component for Child {
        type Props = ChildProps;
        type Message = Id;

        fn new(props: &ChildProps) -> Self {
            Self {
                evaluations: props.evaluations.clone(),
                sent: props.sent.clone(),
                updates: props.updates.clone(),
            }
        }

        fn init(&mut self, ctx: &mut Context, events: &EventSender<Id>) {
            self.evaluations.send(Handle::current().id()).unwrap();
            let task = || {
                let events = events.clone();
                let sent = self.sent.clone();
                async move {
                    tokio::time::sleep(Duration::ZERO).await;
                    events.emit_async(Handle::current().id()).await.unwrap();
                    sent.send(()).unwrap();
                }
            };
            ctx.spawn(task());
            tokio::spawn(task());
        }

        fn update(&mut self, task_id: Id, _: &mut Context, _: &EventSender<Id>) {
            self.updates
                .send((task_id, Handle::current().id()))
                .unwrap();
        }

        fn view(&mut self, _: &mut Context, _: EventSender<Id>) -> impl View {
            Empty
        }
    }

    let outer = Handle::current().id();
    let (sent, completed) = mpsc::channel();
    let (updates, received) = mpsc::channel();
    let (evaluations, evaluated) = mpsc::channel();
    let mut host = Host::init(ComponentView::<Child>::new(ChildProps {
        sent,
        updates,
        evaluations,
    }));
    let app = evaluated.try_recv().unwrap();
    assert_ne!(app, outer);
    assert_eq!(Handle::current().id(), outer);
    for _ in 0..2 {
        completed.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    assert!(received.try_recv().is_err());

    host.adapter.create_surface(&host.event_loop);
    assert!(evaluated.try_recv().is_err());
    assert_eq!(received.try_iter().collect::<Vec<_>>(), [(app, app); 2]);
    assert_eq!(Handle::current().id(), outer);
}

fn start_waiting_send(
    pool: &mut LocalPool,
    events: &EventSender<Edit>,
    edit: Edit,
) -> RemoteHandle<Result<(), EmitError<Edit>>> {
    let events = events.clone();
    let mut result = pool
        .spawner()
        .spawn_local_with_handle(async move { events.emit_async(edit).await })
        .unwrap();
    pool.run_until_stalled();
    assert!((&mut result).now_or_never().is_none());
    result
}

#[test]
fn receiving_a_message_frees_a_slot_and_wakes_a_waiting_sender() {
    let (tab, probe) = tab();
    let mut host = Host::init(ComponentView::<Tab>::new(tab).with_capacity(NonZeroUsize::MIN));
    let events = probe.initialized.try_recv().unwrap();
    let Err(TryEmitError::Full(edit)) = events.try_emit(Edit::Append(8)) else {
        panic!("the init message occupies the only slot");
    };
    let mut pool = LocalPool::new();
    let result = start_waiting_send(&mut pool, &events, edit);

    // First surface poll drains the init message, freeing the slot and waking the async sender.
    host.adapter.create_surface(&host.event_loop);
    assert_eq!(probe.values.try_recv().unwrap(), 5);
    assert_eq!(host.proxy.drain_commands(), [()]);
    pool.run_until_stalled();
    assert!(matches!(result.now_or_never(), Some(Ok(()))));
    host.dispatch();
    assert_eq!(probe.values.try_recv().unwrap(), 58);
    assert!(host.proxy.drain_commands().is_empty());
}

#[derive(Debug)]
enum TabAction {
    Select(usize),
    RemoveFirst,
}

#[derive(Clone)]
struct TabsProps {
    children: Vec<ComponentView<Tab>>,
    initialized: mpsc::Sender<EventSender<TabAction>>,
}

struct Tabs {
    children: Vec<ComponentView<Tab>>,
    selected: usize,
    initialized: mpsc::Sender<EventSender<TabAction>>,
}

impl Component for Tabs {
    type Props = TabsProps;
    type Message = TabAction;

    fn new(props: &TabsProps) -> Self {
        Self {
            children: props.children.clone(),
            selected: 0,
            initialized: props.initialized.clone(),
        }
    }

    fn init(&mut self, _: &mut Context, events: &EventSender<TabAction>) {
        self.initialized.send(events.clone()).unwrap();
    }

    fn update(&mut self, action: TabAction, _: &mut Context, _: &EventSender<TabAction>) {
        match action {
            TabAction::Select(index) => self.selected = index,
            TabAction::RemoveFirst => {
                self.children.remove(0);
                self.selected = 0;
            }
        }
    }

    fn view(&mut self, _: &mut Context, _: EventSender<TabAction>) -> impl View {
        self.children[self.selected].clone()
    }
}

#[test]
fn unmount_drops_the_queue_and_remount_creates_fresh_state() {
    use crate::component::TryEmitError::Closed;

    let (left, left_probe) = tab();
    let (right, right_probe) = tab();
    let (initialized, control) = mpsc::channel();
    let mut host = Host::init(ComponentView::<Tabs>::new(TabsProps {
        children: vec![
            ComponentView::<Tab>::new(left)
                .with_key(1)
                .with_capacity(NonZeroUsize::MIN),
            ComponentView::<Tab>::new(right).with_key(2),
        ],
        initialized,
    }));
    // Root Tabs::init ran during App::init, before resumed and before any child view is mounted.
    let tabs = control.try_recv().unwrap();
    assert!(left_probe.initialized.try_recv().is_err());
    host.adapter.resumed(&host.event_loop);
    assert!(left_probe.initialized.try_recv().is_err());

    host.adapter.create_surface(&host.event_loop);
    let left = left_probe.initialized.try_recv().unwrap();
    assert_eq!(left_probe.values.try_recv().unwrap(), 5);
    assert!(right_probe.initialized.try_recv().is_err());
    // Dispatch the coalesced command sent when `left::init` emitted before `left::poll` ran.
    host.dispatch();

    tabs.try_emit(TabAction::Select(1)).unwrap();
    host.dispatch();
    let right = right_probe.initialized.try_recv().unwrap();
    assert_eq!(right_probe.values.try_recv().unwrap(), 5);
    host.dispatch();

    assert!(matches!(left.try_emit(Edit::Append(7)), Err(Closed(_))));
    right.try_emit(Edit::Append(9)).unwrap();
    host.dispatch();
    assert_eq!(right_probe.values.try_recv().unwrap(), 59);

    tabs.try_emit(TabAction::Select(0)).unwrap();
    host.dispatch();
    let left = left_probe.initialized.try_recv().unwrap();
    assert_eq!(left_probe.values.try_recv().unwrap(), 5);
    host.dispatch();

    let (queued_payload, payload_lifetime) = mpsc::channel();
    left.try_emit(Edit::Hold(queued_payload)).unwrap();
    let mut pool = LocalPool::new();
    let result = start_waiting_send(&mut pool, &left, Edit::Append(3));
    tabs.try_emit(TabAction::RemoveFirst).unwrap();
    host.dispatch();
    assert!(matches!(
        payload_lifetime.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
    pool.run_until_stalled();
    assert!(matches!(
        result.now_or_never(),
        Some(Err(EmitError::Closed(Edit::Append(3))))
    ));
    assert!(matches!(left.try_emit(Edit::Append(4)), Err(Closed(_))));
    assert_eq!(right_probe.values.try_recv().unwrap(), 5);
    host.dispatch();
    assert!(host.proxy.drain_commands().is_empty());
}

#[derive(Clone)]
struct CounterProps {
    initial: usize,
    override_value: Option<usize>,
    ready: mpsc::Sender<(EventSender<usize>, crate::app::RedrawHandle)>,
    views: mpsc::Sender<usize>,
}

struct Counter {
    value: usize,
    ready: mpsc::Sender<(EventSender<usize>, crate::app::RedrawHandle)>,
    views: mpsc::Sender<usize>,
}

impl Component for Counter {
    type Props = CounterProps;
    type Message = usize;

    fn new(props: &CounterProps) -> Self {
        Self {
            value: props.initial,
            ready: props.ready.clone(),
            views: props.views.clone(),
        }
    }

    fn update_props(&mut self, props: &CounterProps) -> bool {
        if let Some(value) = props.override_value {
            self.value = value;
            true
        } else {
            false
        }
    }

    fn init(&mut self, ctx: &mut Context, events: &EventSender<usize>) {
        self.ready
            .send((events.clone(), ctx.redraw_handle()))
            .unwrap();
    }

    fn update(&mut self, n: usize, _: &mut Context, _: &EventSender<usize>) {
        self.value += n;
    }

    fn view(&mut self, _: &mut Context, _: EventSender<usize>) -> impl View {
        self.views.send(self.value).unwrap();
        Empty
    }
}

#[test]
fn one_declaration_has_independent_queues_and_only_wakes_the_owning_window() {
    let (ready, handles) = mpsc::channel();
    let (views, values) = mpsc::channel();
    let component = ComponentView::<Counter>::new(CounterProps {
        initial: 0,
        override_value: None,
        ready,
        views,
    });
    let mut host = Host::mount(crate::tests::WindowList(vec![
        Window::new(component.clone()),
        Window::new(component),
    ]));
    let [left, right]: [_; 2] = host.event_loop.created_window_ids().try_into().unwrap();
    assert!(handles.try_recv().is_err());
    host.adapter.render(left);
    host.adapter.render(right);
    let (first, handle) = handles.try_recv().unwrap();
    let (second, _) = handles.try_recv().unwrap();
    assert_eq!(values.try_iter().collect::<Vec<_>>(), [0, 0]);
    let counts = || [left, right].map(|id| host.event_loop.redraw_request_count(id).unwrap());
    assert_eq!(counts(), [1, 1]);
    first.try_emit(2).unwrap();
    first.try_emit(3).unwrap();
    host.dispatch();
    assert_eq!(host.event_loop.redraw_request_count(left), Some(2));
    assert_eq!(host.event_loop.redraw_request_count(right), Some(1));
    host.adapter.render(right);
    assert!(values.try_recv().is_err());
    host.adapter.render(left);
    assert_eq!(values.try_recv().unwrap(), 5);
    // Plain RedrawHandle wakes the window without forcing a Component::view re-evaluation.
    handle.request();
    host.dispatch();
    assert_eq!(host.event_loop.redraw_request_count(left), Some(3));
    host.adapter.render(left);
    assert!(values.try_recv().is_err());
    second.try_emit(1).unwrap();
    host.dispatch();
    host.adapter.render(right);
    assert_eq!(values.try_recv().unwrap(), 1);
}

#[test]
fn parent_props_update_and_messages_share_one_child_evaluation() {
    let (ready, handles) = mpsc::channel();
    let (views, values) = mpsc::channel();
    let declaration = |override_value: Option<usize>| {
        ComponentView::<Counter>::new(CounterProps {
            initial: 1,
            override_value,
            ready: ready.clone(),
            views: views.clone(),
        })
        .with_label("counter")
    };
    let env = FrameEnv::default();
    let mut ui = crate::StandaloneUi::new();
    let view = declaration(None);
    assert_eq!(View::label(&view), Some("counter"));
    ui.update(&view, env);
    let (events, stale) = handles.try_recv().unwrap();
    assert!(!ui.take_redraw_requested());
    let _ = ui.poll(env);
    assert_eq!(values.try_recv().unwrap(), 1);
    ui.update(&declaration(None), env);
    let _ = ui.poll(env);
    assert!(values.try_recv().is_err());
    events.try_emit(2).unwrap();
    assert!(ui.take_redraw_requested());
    assert!(!ui.take_redraw_requested());
    ui.update(&declaration(Some(10)), env);
    let _ = ui.poll(env);
    assert_eq!(values.try_iter().collect::<Vec<_>>(), [12]);
    ui.clear();
    stale.request();
    assert!(!ui.take_redraw_requested());
    assert!(matches!(events.try_emit(1), Err(TryEmitError::Closed(1))));
}

#[test]
fn component_lifecycle_runs_after_init_and_can_deliver_events() {
    #[derive(Default)]
    struct LifecycleLog {
        events: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    struct LifecycleComponent {
        events: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    impl Component for LifecycleComponent {
        type Props = LifecycleLog;
        type Message = &'static str;

        fn new(props: &LifecycleLog) -> Self {
            Self {
                events: std::sync::Arc::clone(&props.events),
            }
        }

        fn init(&mut self, _: &mut Context, _: &EventSender<&'static str>) {
            self.events.lock().unwrap().push("init");
        }

        fn lifecycle(
            &mut self,
            event: AppLifecycle,
            _: &mut Context,
            events: &EventSender<&'static str>,
        ) {
            let name = match event {
                AppLifecycle::Resumed => {
                    let _ = events.try_emit("from_resumed");
                    "resumed"
                }
                AppLifecycle::Suspended => "suspended",
                AppLifecycle::Exiting => "exiting",
            };
            self.events.lock().unwrap().push(name);
        }

        fn update(&mut self, msg: &'static str, _: &mut Context, _: &EventSender<&'static str>) {
            self.events.lock().unwrap().push(msg);
        }

        fn view(&mut self, _: &mut Context, _: EventSender<&'static str>) -> impl View {
            self.events.lock().unwrap().push("view");
            Empty
        }
    }

    let view = ComponentView::<LifecycleComponent>::default();
    let log = std::sync::Arc::clone(&view.props.events);
    let env = FrameEnv::default();
    let mut ui = crate::StandaloneUi::new();
    ui.update(&view, env);
    assert_eq!(*log.lock().unwrap(), ["init"]);
    ui.lifecycle(AppLifecycle::Resumed, env);
    assert!(ui.take_redraw_requested());
    assert_eq!(*log.lock().unwrap(), ["init", "resumed"]);
    let _ = ui.poll(env);
    assert_eq!(
        *log.lock().unwrap(),
        ["init", "resumed", "from_resumed", "view"]
    );
    ui.lifecycle(AppLifecycle::Suspended, env);
    ui.lifecycle(AppLifecycle::Exiting, env);
    assert_eq!(
        *log.lock().unwrap(),
        ["init", "resumed", "from_resumed", "view", "suspended", "exiting"]
    );
}

#[test]
fn a_stale_handle_cannot_wake_a_replacement_at_the_same_position() {
    #[derive(Clone)]
    struct ParentProps {
        switch: mpsc::Sender<EventSender<()>>,
        child: ComponentView<Counter>,
    }

    struct Parent {
        switch: mpsc::Sender<EventSender<()>>,
        child: ComponentView<Counter>,
        key: u64,
    }

    impl Component for Parent {
        type Props = ParentProps;
        type Message = ();

        fn new(props: &ParentProps) -> Self {
            Self {
                switch: props.switch.clone(),
                child: props.child.clone(),
                key: 1,
            }
        }

        fn init(&mut self, _: &mut Context, events: &EventSender<()>) {
            self.switch.send(events.clone()).unwrap();
        }

        fn update(&mut self, _: (), _: &mut Context, _: &EventSender<()>) {
            self.key += 1;
        }

        fn view(&mut self, _: &mut Context, _: EventSender<()>) -> impl View {
            let child = self.child.clone().with_key(self.key);
            Window::new(child)
        }
    }

    let (ready, handles) = mpsc::channel();
    let (views, values) = mpsc::channel();
    let (switch, control) = mpsc::channel();
    let child = ComponentView::<Counter>::new(CounterProps {
        initial: 1,
        override_value: None,
        ready,
        views,
    });
    let mut host = Host::mount(ComponentView::<Parent>::new(ParentProps { switch, child }));
    let id = host.event_loop.created_window_ids()[0];
    host.adapter.render(id);
    let (old, stale) = handles.try_recv().unwrap();
    control.try_recv().unwrap().try_emit(()).unwrap();
    host.dispatch();
    old.try_emit(5).unwrap();
    host.dispatch();
    // Old content remains live until the scheduled window pass.
    host.adapter.render(id);
    assert!(matches!(old.try_emit(1), Err(TryEmitError::Closed(1))));
    assert_eq!(values.try_iter().collect::<Vec<_>>(), [1, 1]);
    let before = host.event_loop.redraw_request_count(id);
    stale.request();
    host.dispatch();
    assert_eq!(host.event_loop.redraw_request_count(id), before);
}
