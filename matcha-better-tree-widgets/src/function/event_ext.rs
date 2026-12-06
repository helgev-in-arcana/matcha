//! Ergonomic callback builders on [`EventSender`].
//!
//! Widget callbacks in `matcha-better-tree-widgets` take `Fn(T) + MaybeSendSync + 'static`
//! closures rather than component channels directly. [`EventSenderExt`] bridges
//! [`EventSender`] to those callbacks with uniform error handling: full queues emit a
//! `log::warn!` diagnostic instead of panicking, and closed channels (after a component pod
//! is dropped during teardown) are ignored silently.

use matcha_better_tree::component::{EventSender, TryEmitError};
use utils::{MaybeSend, MaybeSendSync};

fn try_emit_with_warn<M>(sender: &EventSender<M>, message: M) {
    match sender.try_emit(message) {
        Ok(()) => {}
        Err(TryEmitError::Full(_)) => {
            log::warn!(
                "EventSender queue is full; dropping message of type {}",
                std::any::type_name::<M>()
            );
        }
        Err(TryEmitError::Closed(_)) => {}
    }
}

/// Extension methods turning an [`EventSender`] into reusable widget callbacks.
pub trait EventSenderExt<M> {
    /// Returns a zero-argument callback that clones and emits `message`.
    ///
    /// Logs a warning if the component's message queue is full and ignores closed channels.
    fn emit(&self, message: M) -> impl Fn() + MaybeSendSync + 'static + use<Self, M>
    where
        M: Clone + MaybeSendSync + 'static;

    /// Returns a single-argument callback that ignores its argument `T` and emits `message`.
    ///
    /// Logs a warning if the component's message queue is full and ignores closed channels.
    fn emit_any<T>(&self, message: M) -> impl Fn(T) + MaybeSendSync + 'static + use<Self, M, T>
    where
        M: Clone + MaybeSendSync + 'static;

    /// Returns a single-argument callback that transforms `T` into `M` via `map` and emits it.
    ///
    /// Unlike [`Self::emit`] and [`Self::emit_any`], `M` only needs [`MaybeSend`] (not `Clone`
    /// or `Sync`). Logs a warning if the queue is full and ignores closed channels.
    fn map<T, F>(&self, map: F) -> impl Fn(T) + MaybeSendSync + 'static + use<Self, M, T, F>
    where
        F: Fn(T) -> M + MaybeSendSync + 'static,
        M: MaybeSend + 'static;
}

impl<M> EventSenderExt<M> for EventSender<M> {
    fn emit(&self, message: M) -> impl Fn() + MaybeSendSync + 'static + use<M>
    where
        M: Clone + MaybeSendSync + 'static,
    {
        let sender = self.clone();
        move || try_emit_with_warn(&sender, message.clone())
    }

    fn emit_any<T>(&self, message: M) -> impl Fn(T) + MaybeSendSync + 'static + use<M, T>
    where
        M: Clone + MaybeSendSync + 'static,
    {
        let sender = self.clone();
        move |_arg: T| try_emit_with_warn(&sender, message.clone())
    }

    fn map<T, F>(&self, map: F) -> impl Fn(T) + MaybeSendSync + 'static + use<M, T, F>
    where
        F: Fn(T) -> M + MaybeSendSync + 'static,
        M: MaybeSend + 'static,
    {
        let sender = self.clone();
        move |arg: T| try_emit_with_warn(&sender, map(arg))
    }
}

#[cfg(all(test, not(all(target_arch = "wasm32", target_os = "unknown"))))]
mod tests {
    use std::cell::Cell;
    use std::num::NonZeroUsize;
    use std::sync::{Arc, Mutex, mpsc};

    use gpu_utils::gpu::{Gpu, GpuDescriptor};
    use matcha_better_tree::app::App;
    use matcha_better_tree::app::model::{Model, ModelContext};
    use matcha_better_tree::component::{Component, ComponentPod, EventSender};
    use matcha_better_tree::context::{BuildContext, Context};
    use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
    use matcha_better_tree::widget::{
        Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget,
    };
    use matcha_window::adapter::Adapter;
    use matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy};

    use super::EventSenderExt;

    struct DummyView;

    impl View for DummyView {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            DummyWidget
        }
    }

    struct DummyWidget;

    impl Widget for DummyWidget {
        type V = DummyView;

        fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            Dirty::empty()
        }

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::default()
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    struct Host<M: Model + utils::MaybeSendSync + 'static> {
        adapter: Adapter<App<M>>,
        event_loop: HeadlessEventLoop,
        proxy: HeadlessEventLoopProxy<App<M>>,
    }

    impl<M: Model + utils::MaybeSendSync + 'static> Host<M> {
        fn mount(model: M) -> Self {
            let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
                .expect("noop gpu initializes");
            let mut adapter = Adapter::new(App::new(model, gpu));
            let event_loop = HeadlessEventLoop::new();
            let proxy = HeadlessEventLoopProxy::new();
            adapter.init(Box::new(proxy.clone()), &event_loop);
            adapter.create_surface(&event_loop);
            Self {
                adapter,
                event_loop,
                proxy,
            }
        }

        fn dispatch(&mut self) {
            let commands = self.proxy.drain_commands();
            assert_eq!(commands, [()]);
            self.adapter.ui_command(&self.event_loop, ());
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Msg {
        Ping,
        Tagged(u32),
        Payload(String),
    }

    struct Collector {
        sender_out: mpsc::Sender<EventSender<Msg>>,
        received: Arc<Mutex<Vec<Msg>>>,
    }

    impl Component for Collector {
        type Message = Msg;

        fn init(&mut self, _ctx: &ModelContext<'_>, events: &EventSender<Msg>) {
            self.sender_out
                .send(events.clone())
                .expect("test probe receives sender");
        }

        fn update(&mut self, message: Msg, _ctx: &ModelContext<'_>, _events: &EventSender<Msg>) {
            self.received
                .lock()
                .expect("collector lock")
                .push(message);
        }

        fn view(&mut self, _ctx: &ModelContext<'_>, _events: EventSender<Msg>) -> impl View {
            DummyView
        }
    }

    fn mount_collector(
        capacity: usize,
    ) -> (
        Host<ComponentPod<Collector>>,
        EventSender<Msg>,
        Arc<Mutex<Vec<Msg>>>,
    ) {
        let (tx, rx) = mpsc::channel();
        let received = Arc::new(Mutex::new(Vec::new()));
        let pod = ComponentPod::with_capacity(
            Collector {
                sender_out: tx,
                received: Arc::clone(&received),
            },
            NonZeroUsize::new(capacity).expect("capacity must be non-zero"),
        );
        let host = Host::mount(pod);
        let sender = rx.try_recv().expect("init captured EventSender");
        (host, sender, received)
    }

    fn assert_callback_bounds<F: utils::MaybeSendSync + 'static>(_f: &F) {}

    #[test]
    fn emit_emit_any_and_map_deliver_messages_after_sender_is_dropped() {
        let (mut host, sender, received) = mount_collector(8);

        let on_ping = sender.emit(Msg::Ping);
        let on_any = sender.emit_any::<(&str, usize)>(Msg::Tagged(7));
        let on_map = sender.map(|n: u32| Msg::Payload(format!("v={n}")));
        // Dropping `sender` verifies none of the returned closures borrow `&self`.
        drop(sender);

        assert_callback_bounds(&on_ping);
        assert_callback_bounds(&on_any);
        assert_callback_bounds(&on_map);

        on_ping();
        on_any(("ignored", 99));
        on_map(42);

        host.dispatch();
        assert_eq!(
            *received.lock().expect("collector lock"),
            vec![
                Msg::Ping,
                Msg::Tagged(7),
                Msg::Payload(String::from("v=42")),
            ]
        );
    }

    #[test]
    fn full_queue_and_closed_channel_do_not_panic() {
        let (mut host, sender, received) = mount_collector(1);

        let on_first = sender.emit(Msg::Tagged(1));
        let on_overflow_emit = sender.emit(Msg::Tagged(2));
        let on_overflow_any = sender.emit_any::<u8>(Msg::Tagged(3));
        let on_overflow_map = sender.map(Msg::Tagged);

        // First fills capacity=1; subsequent emits hit TryEmitError::Full and log a warning.
        on_first();
        on_overflow_emit();
        on_overflow_any(0);
        on_overflow_map(4);

        host.dispatch();
        assert_eq!(
            *received.lock().expect("collector lock"),
            vec![Msg::Tagged(1)]
        );

        // Drop the host/pod to close the channel; callbacks must remain no-ops without panicking.
        drop(host);
        on_first();
        on_overflow_any(1);
        on_overflow_map(5);
        drop(sender);
    }

    #[test]
    fn map_accepts_non_clone_non_sync_message_type() {
        struct SendOnlyMsg(Cell<u32>);

        struct SendOnlyComponent {
            sender_out: mpsc::Sender<EventSender<SendOnlyMsg>>,
            values: Arc<Mutex<Vec<u32>>>,
        }

        impl Component for SendOnlyComponent {
            type Message = SendOnlyMsg;

            fn init(&mut self, _ctx: &ModelContext<'_>, events: &EventSender<SendOnlyMsg>) {
                self.sender_out
                    .send(events.clone())
                    .expect("test probe receives sender");
            }

            fn update(
                &mut self,
                message: SendOnlyMsg,
                _ctx: &ModelContext<'_>,
                _events: &EventSender<SendOnlyMsg>,
            ) {
                self.values
                    .lock()
                    .expect("values lock")
                    .push(message.0.get());
            }

            fn view(
                &mut self,
                _ctx: &ModelContext<'_>,
                _events: EventSender<SendOnlyMsg>,
            ) -> impl View {
                DummyView
            }
        }

        let (tx, rx) = mpsc::channel();
        let values = Arc::new(Mutex::new(Vec::new()));
        let mut host = Host::mount(ComponentPod::new(SendOnlyComponent {
            sender_out: tx,
            values: Arc::clone(&values),
        }));
        let sender = rx.try_recv().expect("init captured EventSender");
        let on_value = sender.map(|v: u32| SendOnlyMsg(Cell::new(v)));
        drop(sender);

        assert_callback_bounds(&on_value);
        on_value(123);

        host.dispatch();
        assert_eq!(*values.lock().expect("values lock"), vec![123]);
    }
}
