use super::*;
use crate::metrics::Position;
use crate::widget::{NextPoll, PollEffect, WidgetState};
use matcha_window::adapter::ControlFlow;
use matcha_window::application::Application;
use std::{marker::PhantomData, time::Duration};
use web_time::Instant;

// Reuse the same container inside and outside a Window: each one would request a
// delayed exit if asked. Only the branch inside the Window has a polling driver.
struct Branch<V> {
    key: Option<u64>,
    child: Option<V>,
    enter_at: Option<Instant>,
    exit_at: Instant,
    layout_counts: Option<Arc<Mutex<Vec<usize>>>>,
}

impl<V: View> View for Branch<V> {
    type W = BranchWidget<V>;
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let mut widget = widget.unwrap_or_else(|| {
            Box::new(BranchWidget::<V> {
                enter_at: self.enter_at,
                exit_at: self.exit_at,
                layout_counts: self.layout_counts.clone(),
                child_type: PhantomData,
            })
        });
        widget.enter_at = self.enter_at;
        ctx.children(|ctx| {
            if let Some(child) = &self.child {
                ctx.child(child);
            }
        });
        (widget, Dirty::empty())
    }
}

struct BranchWidget<V> {
    enter_at: Option<Instant>,
    exit_at: Instant,
    layout_counts: Option<Arc<Mutex<Vec<usize>>>>,
    child_type: PhantomData<fn() -> V>,
}

impl<V: View> Widget for BranchWidget<V> {
    type V = Branch<V>;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        let ctx = &mut pass.context();
        let now = ctx.frame_time();
        if !state.declared && now < self.exit_at {
            return PollEffect {
                active: true,
                next_poll: NextPoll::WaitUntil(self.exit_at),
                dirty: Dirty::empty(),
            };
        }
        if let Some(enter) = self.enter_at
            && now < enter
        {
            return state
                .effect(Dirty::empty(), NextPoll::WaitUntil(enter))
                .active_if(false);
        }
        state.default_effect()
    }

    fn measure(
        &self,
        _: Constraints,
        _: MeasureChildren<'_>,
        _: &mut Context,
    ) -> crate::metrics::Measured {
        crate::metrics::Measured::default()
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        if let Some(counts) = &self.layout_counts {
            counts.lock().unwrap().push(children.len());
        }
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds,
                    ..Default::default()
                },
                ctx,
            )
        });
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for BranchWidget<V> {}

impl<V: View> WidgetRender for BranchWidget<V> {}

enum DemoMsg {
    HideItem,
    HideHost,
}

struct DemoProps {
    enter: Instant,
    exit: Instant,
    layout_counts: Arc<Mutex<Vec<usize>>>,
    control: mpsc::Sender<EventSender<DemoMsg>>,
}

struct Demo {
    enter: Instant,
    exit: Instant,
    show_item: bool,
    show_host: bool,
    layout_counts: Arc<Mutex<Vec<usize>>>,
    control: mpsc::Sender<EventSender<DemoMsg>>,
}

impl Component for Demo {
    type Props = DemoProps;
    type Message = DemoMsg;

    fn new(props: &DemoProps) -> Self {
        Self {
            enter: props.enter,
            exit: props.exit,
            show_item: true,
            show_host: true,
            layout_counts: Arc::clone(&props.layout_counts),
            control: props.control.clone(),
        }
    }

    fn init(&mut self, _: &mut Context, events: &EventSender<DemoMsg>) {
        self.control.send(events.clone()).unwrap();
    }

    fn update(&mut self, msg: DemoMsg, _: &mut Context, _: &EventSender<DemoMsg>) {
        match msg {
            DemoMsg::HideItem => self.show_item = false,
            DemoMsg::HideHost => self.show_host = false,
        }
    }

    fn view(&mut self, _: &mut Context, _: EventSender<DemoMsg>) -> impl View {
        let leaf = Branch::<Button> {
            key: None,
            child: None,
            enter_at: Some(self.enter),
            exit_at: self.exit,
            layout_counts: None,
        };
        let window = Window::new(Branch {
            key: None,
            child: self.show_item.then_some(leaf),
            enter_at: None,
            exit_at: self.exit,
            layout_counts: Some(self.layout_counts.clone()),
        });
        let host = Branch {
            key: None,
            child: Some(window),
            enter_at: None,
            exit_at: self.exit,
            layout_counts: None,
        };
        Branch {
            key: None,
            child: self.show_host.then_some(host),
            enter_at: None,
            exit_at: self.exit,
            layout_counts: None,
        }
    }
}

#[test]
fn presence_wakes_and_reflows_its_window_and_app_removes_undriven_hosts() {
    let hour = Duration::from_secs(3_600);
    let enter = Instant::now() + hour;
    let exit = enter + hour;
    let counts: Arc<Mutex<Vec<usize>>> = Arc::default();
    let (tx, rx) = mpsc::channel();
    let mut app = App::new(
        ComponentView::<Demo>::new(DemoProps {
            enter,
            exit,
            layout_counts: counts.clone(),
            control: tx,
        }),
        noop_gpu(),
    );
    let event_loop = HeadlessEventLoop::new();
    app.init(Box::new(HeadlessEventLoopProxy::new()), &event_loop);
    let control = rx.try_recv().unwrap();
    app.create_surface(&event_loop);
    let [id]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    let redraws = || event_loop.redraw_request_count(id).unwrap();
    app.render(id);
    app.about_to_wait(&event_loop);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(enter));
    assert_eq!(*counts.lock().unwrap(), [0]);

    let before = redraws();
    app.poll_ready(&event_loop, enter);
    assert_eq!(redraws(), before + 1);
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);
    app.render_at(id, enter);
    assert_eq!(counts.lock().unwrap().last(), Some(&1));

    control.try_emit(DemoMsg::HideItem).unwrap();
    app.ui_command(&event_loop, ());
    app.render_at(id, enter);
    app.about_to_wait(&event_loop);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(exit));
    let before = redraws();
    app.poll_ready(&event_loop, exit);
    assert_eq!(redraws(), before + 1);
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);
    app.render_at(id, exit);
    assert_eq!(counts.lock().unwrap().last(), Some(&0));

    control.try_emit(DemoMsg::HideHost).unwrap();
    app.ui_command(&event_loop, ());
    assert!(
        app.ui.window_ids().is_empty(),
        "Windowless hosts are removed without a visual exit"
    );
}

#[test]
fn a_default_exit_keeps_the_presented_widget_alive_until_redraw() {
    struct ButtonsProps {
        button: Button,
        control: mpsc::Sender<EventSender<()>>,
    }

    struct Buttons {
        button: Option<Button>,
        control: mpsc::Sender<EventSender<()>>,
    }

    impl Component for Buttons {
        type Props = ButtonsProps;
        type Message = ();

        fn new(props: &ButtonsProps) -> Self {
            Self {
                button: Some(props.button.clone()),
                control: props.control.clone(),
            }
        }

        fn init(&mut self, _: &mut Context, events: &EventSender<()>) {
            self.control.send(events.clone()).unwrap();
        }

        fn update(&mut self, (): (), _: &mut Context, _: &EventSender<()>) {
            self.button = None;
        }

        fn view(&mut self, _: &mut Context, _: EventSender<()>) -> impl View {
            Window::new(Branch {
                key: None,
                child: self.button.clone(),
                enter_at: None,
                exit_at: Instant::now(),
                layout_counts: None,
            })
        }
    }

    let (observed, _events) = mpsc::channel();
    let on_input: Arc<ButtonInput> = Arc::new(|| {});
    let mounted = Arc::downgrade(&on_input);
    let button = Button {
        value: 0,
        on_input,
        observed,
    };
    let (tx, rx) = mpsc::channel();
    let mut app = App::new(
        ComponentView::<Buttons>::new(ButtonsProps {
            button,
            control: tx,
        }),
        noop_gpu(),
    );
    let event_loop = HeadlessEventLoop::new();
    app.init(Box::new(HeadlessEventLoopProxy::new()), &event_loop);
    let control = rx.try_recv().unwrap();
    app.create_surface(&event_loop);

    let id = event_loop.created_window_ids()[0];
    app.render(id);
    assert!(
        mounted.upgrade().is_some(),
        "the mounted widget still owns the callback"
    );
    control.try_emit(()).unwrap();
    app.ui_command(&event_loop, ());
    // The Component dropped its copy of Button, while the presented widget stays alive until redraw.
    assert!(mounted.upgrade().is_some());
    app.render(id);
    assert!(
        mounted.upgrade().is_none(),
        "the update's poll finished the exit"
    );
}

#[test]
fn hiding_window_content_leaves_its_nested_window_running() {
    use crate::app::window_ui::WindowedUi;

    let events = HeadlessEventLoop::new();
    let mut open = crate::tests::headless_factory(&events);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let wake = now + Duration::from_secs(1);
    let view = |enter_at| {
        Window::new(Branch {
            key: None,
            child: Some(Window::new(Branch::<Button> {
                key: None,
                child: None,
                enter_at: Some(wake),
                exit_at: now,
                layout_counts: None,
            })),
            enter_at,
            exit_at: now,
            layout_counts: None,
        })
    };
    ui.try_update(&view(None), now, &mut open).unwrap();
    let outer = ui
        .windows()
        .window_for_node(ui.tree().root().unwrap())
        .unwrap()
        .id();
    let inner = ui.window_ids().into_iter().find(|id| *id != outer).unwrap();
    assert_eq!(
        ui.poll_window(outer, now).unwrap().next_poll,
        NextPoll::Wait
    );
    assert_eq!(
        ui.poll_window(inner, now).unwrap().next_poll,
        NextPoll::WaitUntil(wake)
    );

    ui.try_update(&view(Some(wake + Duration::from_secs(1))), now, &mut open)
        .unwrap();
    assert!(
        ui.poll_window(outer, now)
            .unwrap()
            .dirty
            .contains(Dirty::LAYOUT)
    );
    assert!(
        ui.poll_window(inner, wake)
            .unwrap()
            .dirty
            .contains(Dirty::LAYOUT)
    );
    assert!(ui.layout_window(inner, wake));
}

#[test]
fn a_retiring_ancestor_defers_new_window_declarations_until_keyed_revival() {
    use crate::app::window_ui::WindowedUi;

    struct Child(mpsc::Sender<EventSender<()>>, u64);
    impl Component for Child {
        type Props = mpsc::Sender<EventSender<()>>;
        type Message = ();
        fn new(tx: &Self::Props) -> Self {
            Self(tx.clone(), 0)
        }
        fn update(&mut self, _: (), _: &mut Context, _: &EventSender<()>) {
            self.1 += 1;
        }
        fn view(&mut self, _: &mut Context, events: EventSender<()>) -> impl View {
            self.0.send(events).unwrap();
            Window::new(WindowList::<Button>(vec![])).with_key(self.1)
        }
    }
    let events = HeadlessEventLoop::new();
    let mut open = crate::tests::headless_factory(&events);
    let (tx, rx) = mpsc::channel();
    let now = Instant::now();
    let view = |show: bool| {
        Window::new(Branch {
            key: None,
            child: show.then(|| Branch {
                key: Some(1),
                child: Some(ComponentView::<Child>::new(tx.clone())),
                enter_at: None,
                exit_at: now + Duration::from_secs(1),
                layout_counts: None,
            }),
            enter_at: None,
            exit_at: now,
            layout_counts: None,
        })
    };
    let mut ui = WindowedUi::new();
    ui.try_update(&view(true), now, &mut open).unwrap();
    let outer = ui.window_ids()[0];
    let _ = ui.poll_window(outer, now);
    let child = rx.try_recv().unwrap();
    let inner = ui.flush_windows(now, &mut open).0.into_iter().next().unwrap();
    let _ = ui.poll_window(inner, now);

    ui.try_update(&view(false), now, &mut open).unwrap();
    child.try_emit(()).unwrap();
    let _ = ui.poll_window(outer, now);
    rx.try_recv().unwrap();
    assert_eq!(ui.window_ids(), [outer]);
    assert!(!ui.has_pending_windows(now));
    // An unrelated dispatch must also skip the deferred declaration.
    assert!(ui.flush_windows(now, &mut open).0.is_empty());
    child.try_emit(()).unwrap();
    let _ = ui.poll_window(outer, now);
    rx.try_recv().unwrap();
    assert!(!ui.has_pending_windows(now));

    ui.try_update(&view(true), now, &mut open).unwrap();
    let _ = ui.poll_window(outer, now);
    assert!(rx.try_recv().is_err(), "retained child should skip view");
    let ready = ui.flush_windows(now, &mut open).0;
    assert_eq!(ready.len(), 1);
    assert!(!ready.contains(&inner));
    assert_eq!(events.created_window_ids().len(), 3);

    // On a completed exit there is no declaration to revive.
    ui.try_update(&view(false), now, &mut open).unwrap();
    let _ = ui.poll_window(outer, now);
    let _ = ui.poll_window(outer, now + Duration::from_secs(1));
    assert!(child.try_emit(()).is_err());
    assert!(!ui.has_pending_windows(now));
    assert_eq!(ui.window_ids(), [outer]);
}

#[test]
fn retiring_an_ordinary_branch_closes_its_nested_os_window_on_omission() {
    struct NestedProps {
        inner_wake: Instant,
        exit: Instant,
        counts: Arc<Mutex<Vec<usize>>>,
        control: mpsc::Sender<EventSender<()>>,
    }

    struct Nested {
        show_branch: bool,
        inner_wake: Instant,
        exit: Instant,
        counts: Arc<Mutex<Vec<usize>>>,
        control: mpsc::Sender<EventSender<()>>,
    }

    impl Component for Nested {
        type Props = NestedProps;
        type Message = ();

        fn new(props: &NestedProps) -> Self {
            Self {
                show_branch: true,
                inner_wake: props.inner_wake,
                exit: props.exit,
                counts: Arc::clone(&props.counts),
                control: props.control.clone(),
            }
        }

        fn init(&mut self, _: &mut Context, events: &EventSender<()>) {
            self.control.send(events.clone()).unwrap();
        }

        fn update(&mut self, (): (), _: &mut Context, _: &EventSender<()>) {
            self.show_branch = false;
        }

        fn view(&mut self, _: &mut Context, _: EventSender<()>) -> impl View {
            let inner = Window::new(Branch::<Button> {
                key: None,
                child: None,
                enter_at: Some(self.inner_wake),
                exit_at: self.exit,
                layout_counts: None,
            });
            let retiring = Branch {
                key: None,
                child: Some(inner),
                enter_at: None,
                exit_at: self.exit,
                layout_counts: Some(self.counts.clone()),
            };
            Window::new(Branch {
                key: None,
                child: self.show_branch.then_some(retiring),
                enter_at: None,
                exit_at: self.exit,
                layout_counts: None,
            })
        }
    }

    let inner_wake = Instant::now() + Duration::from_secs(3_600);
    let exit = inner_wake + Duration::from_secs(3_600);
    let counts = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::channel();
    let mut app = App::new(
        ComponentView::<Nested>::new(NestedProps {
            inner_wake,
            exit,
            counts: counts.clone(),
            control: tx,
        }),
        noop_gpu(),
    );
    let event_loop = HeadlessEventLoop::new();
    app.init(Box::new(HeadlessEventLoopProxy::new()), &event_loop);
    let control = rx.try_recv().unwrap();
    app.create_surface(&event_loop);
    let [outer]: [_; 1] = event_loop.created_window_ids().try_into().unwrap();
    app.render(outer);
    app.ui_command(&event_loop, ());
    let inner = event_loop.created_window_ids()[1];
    app.render(inner);
    app.about_to_wait(&event_loop);
    assert_eq!(
        event_loop.control_flow(),
        ControlFlow::WaitUntil(inner_wake)
    );
    assert_eq!(*counts.lock().unwrap(), [1]);

    control.try_emit(()).unwrap();
    app.ui_command(&event_loop, ());
    assert!(app.ui.window(inner).is_some());
    app.render(outer);
    app.about_to_wait(&event_loop);
    assert!(app.ui.window(inner).is_none());
    assert_eq!(app.ui.window_ids(), [outer]);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(exit));
    app.render(outer);
    assert_eq!(
        *counts.lock().unwrap(),
        [1, 0],
        "the retiring parent remains and relays out without the closed window"
    );
}
