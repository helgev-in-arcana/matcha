use std::time::Duration;

use matcha_window::adapter::ControlFlow;
use matcha_window::application::Application;
use web_time::Instant;

use super::*;
use crate::widget::{NextPoll, PollEffect, WidgetState};

type SharedState = Arc<Mutex<State>>;

struct State {
    animation: Option<(Instant, f32)>,
    next_poll: NextPoll,
    expire_timer_during_build: bool,
    deadline_update: Dirty,
    update: Dirty,
    input_request: Option<NextPoll>,
    polls: Vec<Instant>,
    layouts: Vec<Instant>,
    layouts_at_input: Vec<usize>,
    toggle_hit_on_hover: bool,
    hover_changes: usize,
    renders: Vec<Instant>,
}

impl State {
    fn new(next_poll: NextPoll) -> SharedState {
        Arc::new(Mutex::new(Self {
            next_poll,
            animation: None,
            expire_timer_during_build: false,
            deadline_update: Dirty::RENDER,
            update: Dirty::empty(),
            input_request: None,
            polls: Vec::new(),
            layouts: Vec::new(),
            layouts_at_input: Vec::new(),
            toggle_hit_on_hover: false,
            hover_changes: 0,
            renders: Vec::new(),
        }))
    }
}

#[derive(Clone)]
struct Probe(SharedState);

impl View for Probe {
    type W = Self;
    type ChildData = ();

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            (*widget).clone_from(self);
            widget
        } else {
            let mut state = self.0.lock().unwrap();
            if state.expire_timer_during_build {
                let deadline = ctx.context().frame_time() + Duration::from_nanos(1);
                state.next_poll = NextPoll::WaitUntil(deadline);
                // Ensure the deadline has elapsed even on a coarse monotonic clock.
                while Instant::now() < deadline {
                    std::hint::spin_loop();
                }
            }
            Box::new(self.clone())
        };
        (widget, Dirty::empty())
    }
}

impl Widget for Probe {
    type V = Self;

    fn poll(&mut self, widget: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        let ctx = &mut pass.context();
        if !widget.declared {
            return widget.default_effect();
        }
        let now = ctx.frame_time();
        let mut state = self.0.lock().unwrap();
        state.polls.push(now);
        let mut update = std::mem::take(&mut state.update);
        if matches!(state.next_poll, NextPoll::WaitUntil(deadline) if deadline <= now) {
            state.next_poll = NextPoll::Wait;
            update |= state.deadline_update;
        }
        widget.effect(update, state.next_poll)
    }

    fn measure(
        &self,
        _: Constraints,
        _: MeasureChildren<'_>,
        _: &mut Context,
    ) -> crate::metrics::Measured {
        crate::metrics::Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        self.0.lock().unwrap().layouts.push(ctx.frame_time());
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for Probe {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            ..Default::default()
        }
    }

    fn hit_test(
        &self,
        bounds: Bounds,
        ray: crate::widget::MouseRay,
        _: &mut Context,
    ) -> Option<f32> {
        let state = self.0.lock().unwrap();
        if state.toggle_hit_on_hover && state.hover_changes % 2 == 1 {
            return None;
        }
        ray.hit_xy(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
    }

    fn notify(&mut self, event: crate::widget::WidgetEvent, _: &mut Context) -> Dirty {
        let mut state = self.0.lock().unwrap();
        if state.toggle_hit_on_hover && matches!(event, crate::widget::WidgetEvent::HoverChanged(_))
        {
            state.hover_changes += 1;
            return Dirty::LAYOUT;
        }
        Dirty::empty()
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        let mut state = self.0.lock().unwrap();
        let layouts = state.layouts.len();
        state.layouts_at_input.push(layouts);
        if let Some(next) = state.input_request.take() {
            state.next_poll = next;
            ctx.request_redraw();
        }
        InputEffect::default()
    }
}

impl WidgetRender for Probe {
    fn paint_bounds(&self, _: Bounds) -> crate::metrics::Extent {
        use crate::metrics::Extent;
        self.0
            .lock()
            .unwrap()
            .animation
            .map_or(Extent::Unbounded, |(_, x)| {
                Extent::new([x, 0., 0.], [x + 1., 1., 0.])
            })
    }

    fn animate(
        &self,
        _: Bounds,
        _: Instant,
        paints: &mut [crate::widget::PaintParams],
    ) -> NextPoll {
        let (deadline, x) = self.0.lock().unwrap().animation.unwrap();
        paints[0].transform[(0, 3)] = x;
        NextPoll::WaitUntil(deadline)
    }

    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        let mut state = self.0.lock().unwrap();
        state.renders.push(ctx.frame_time());
        let mut draw = Draw::default();
        if state.animation.is_some() {
            draw.color.push(crate::widget::Paint {
                mesh: render_interface::unit_quad(),
                texture: render_interface::TextureSource::new(
                    render_interface::TextureDescriptor::fixed(
                        [1, 1],
                        wgpu::TextureFormat::Rgba8Unorm,
                    ),
                    |mut c| render_interface::upload_texture(&mut c.gpu, &c.target, &[255; 4]),
                ),
                transform: nalgebra::Matrix4::identity(),
                opacity: 1.,
                mask: None,
                render_mode: Default::default(),
                reads_backdrop: false,
            });
            draw.animated = 0..1;
        }
        draw
    }
}

enum ProbeMsg {
    Clear,
    ReplaceFirst(SharedState),
}

#[derive(Clone)]
struct ProbeRoot {
    states: Vec<SharedState>,
    control: mpsc::Sender<EventSender<ProbeMsg>>,
}

impl Component for ProbeRoot {
    type Props = Self;
    type Message = ProbeMsg;

    fn new(props: &Self) -> Self {
        props.clone()
    }

    fn init(&mut self, _: &mut Context, events: &EventSender<ProbeMsg>) {
        self.control.send(events.clone()).unwrap();
    }

    fn update(&mut self, msg: ProbeMsg, _: &mut Context, _: &EventSender<ProbeMsg>) {
        match msg {
            ProbeMsg::Clear => self.states.clear(),
            ProbeMsg::ReplaceFirst(state) => self.states[0] = state,
        }
    }

    fn view(&mut self, _: &mut Context, _: EventSender<ProbeMsg>) -> impl View {
        WindowList(
            self.states
                .iter()
                .enumerate()
                .map(|(index, state)| {
                    Window::new(Probe(Arc::clone(state)))
                        .with_key(index as u64)
                        .with_config(WindowConfig {
                            inner_size: Apply::Init([64, 64].into()),
                            ..WindowConfig::default()
                        })
                })
                .collect(),
        )
    }
}

fn setup<const N: usize>(
    states: [&SharedState; N],
) -> (
    App<ComponentView<ProbeRoot>>,
    HeadlessEventLoop,
    EventSender<ProbeMsg>,
) {
    let event_loop = HeadlessEventLoop::new();
    let (tx, rx) = mpsc::channel();
    let mut app = App::new(
        ComponentView::<ProbeRoot>::new(ProbeRoot {
            states: states.into_iter().cloned().collect(),
            control: tx,
        }),
        noop_gpu(),
    );
    app.init(Box::new(HeadlessEventLoopProxy::new()), &event_loop);
    let control = rx.try_recv().unwrap();
    app.create_surface(&event_loop);
    (app, event_loop, control)
}

#[test]
fn expired_during_build_wakes_one_more_frame_without_reentering_poll() {
    let first = State::new(NextPoll::Wait);
    let second = State::new(NextPoll::Wait);
    second.lock().unwrap().expire_timer_during_build = true;
    let (mut app, event_loop, _) = setup([&first, &second]);
    let id = event_loop.created_window_ids()[1];
    assert!(second.lock().unwrap().polls.is_empty());
    app.render(id);
    assert!(first.lock().unwrap().polls.is_empty());
    let count = event_loop.redraw_request_count(id).unwrap();
    app.poll_ready(&event_loop, Instant::now());
    assert_eq!(event_loop.redraw_request_count(id), Some(count + 1));
    assert_eq!(second.lock().unwrap().polls.len(), 1);
    app.render(id);
    assert_eq!(second.lock().unwrap().next_poll, NextPoll::Wait);
}

#[test]
fn early_resize_and_redraw_keep_the_absolute_deadline() {
    let deadline = Instant::now() + Duration::from_secs(3_600);
    let state = State::new(NextPoll::WaitUntil(deadline));
    let (mut app, event_loop, _) = setup([&state]);
    let window = event_loop.created_window_ids()[0];
    app.window_event(
        &event_loop,
        window,
        WindowEvent::Resized {
            inner_size: [64.0; 2],
            outer_size: [64.0; 2],
        },
    );
    app.render(window);
    app.render(window);
    app.about_to_wait(&event_loop);
    let state = state.lock().unwrap();
    assert_eq!(state.polls.len(), 2);
    assert!(state.polls.iter().all(|now| *now < deadline));
    assert_eq!(state.layouts.len(), 1);
    assert_eq!(state.renders.len(), 1);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(deadline));
}

#[test]
fn offscreen_animation_releases_its_deadline_without_losing_logic_timers() {
    let now = Instant::now();
    let animation = now + Duration::from_secs(60);
    let logic = now + Duration::from_secs(120);
    let state = State::new(NextPoll::WaitUntil(logic));
    state.lock().unwrap().animation = Some((animation, 0.));
    let (mut app, event_loop, _) = setup([&state]);
    let id = event_loop.created_window_ids()[0];
    for (x, deadline) in [(0., animation), (200., logic), (0., animation)] {
        {
            let mut state = state.lock().unwrap();
            state.animation = Some((animation, x));
            state.update = Dirty::BOUNDS;
        }
        app.render_at(id, now);
        app.about_to_wait(&event_loop);
        assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(deadline));
    }
    assert_eq!(state.lock().unwrap().renders.len(), 1);
}

#[test]
fn deadlines_are_replaced_and_only_due_windows_are_polled() {
    let now = Instant::now();
    let first_deadline = now + Duration::from_secs(3_600);
    let second_deadline = now + Duration::from_secs(7_200);
    let later = now + Duration::from_secs(10_800);
    let first = State::new(NextPoll::WaitUntil(first_deadline));
    let second = State::new(NextPoll::WaitUntil(second_deadline));
    let (mut app, event_loop, _) = setup([&first, &second]);
    let windows = event_loop.created_window_ids();
    for &id in &windows {
        app.render_at(id, now);
    }
    app.about_to_wait(&event_loop);
    assert_eq!(
        event_loop.control_flow(),
        ControlFlow::WaitUntil(first_deadline)
    );

    first.lock().unwrap().next_poll = NextPoll::WaitUntil(later);
    app.render_at(windows[0], now);
    app.about_to_wait(&event_loop);
    assert_eq!(
        event_loop.control_flow(),
        ControlFlow::WaitUntil(second_deadline)
    );
    let first_count = first.lock().unwrap().polls.len();
    app.poll_ready(&event_loop, second_deadline);
    assert_eq!(first.lock().unwrap().polls.len(), first_count);
    assert_eq!(second.lock().unwrap().polls.len(), 1);
    assert_eq!(event_loop.redraw_request_count(windows[1]), Some(2));
    app.render_at(windows[1], second_deadline);
    assert_eq!(second.lock().unwrap().polls.last(), Some(&second_deadline));
    app.about_to_wait(&event_loop);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(later));

    first.lock().unwrap().next_poll = NextPoll::Wait;
    app.render_at(windows[0], now);
    app.about_to_wait(&event_loop);
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);
}

#[test]
fn shared_deadline_wakes_both_windows_and_only_changed_widgets_repaint() {
    let deadline = Instant::now() + Duration::from_secs(3_600);
    let changed = State::new(NextPoll::WaitUntil(deadline));
    let unchanged = State::new(NextPoll::WaitUntil(deadline));
    unchanged.lock().unwrap().deadline_update = Dirty::empty();
    let (mut app, event_loop, _) = setup([&changed, &unchanged]);
    let windows: [_; 2] = event_loop.created_window_ids().try_into().unwrap();
    let redraw_counts = || windows.map(|id| event_loop.redraw_request_count(id).unwrap());

    // Service initial redraws so both windows start with a cached frame.
    for id in windows {
        app.render(id);
    }
    app.about_to_wait(&event_loop);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(deadline));
    let [first, second] = redraw_counts();

    app.poll_ready(&event_loop, deadline);
    for state in [&changed, &unchanged] {
        let state = state.lock().unwrap();
        assert_eq!(state.polls.len(), 1);
        assert_eq!(state.renders.len(), 1, "waking must not render inline");
    }
    assert_eq!(redraw_counts(), [first + 1, second + 1]);
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);

    for id in windows {
        app.render_at(id, deadline);
    }
    app.about_to_wait(&event_loop);
    assert_eq!(changed.lock().unwrap().renders.len(), 2);
    assert_eq!(unchanged.lock().unwrap().renders.len(), 1);
    assert_eq!(redraw_counts(), [first + 1, second + 1]);
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);
}

#[test]
fn event_loop_wakes_coalesce_until_a_render_callback() {
    let state = State::new(NextPoll::Poll);
    let (mut app, event_loop, _) = setup([&state]);
    let id = event_loop.created_window_ids()[0];
    app.render(id);
    app.about_to_wait(&event_loop);
    assert_eq!(event_loop.control_flow(), ControlFlow::Poll);
    app.poll(&event_loop);
    let now = Instant::now();
    app.resume_time_reached(&event_loop, now, now);
    app.wait_cancelled(&event_loop, now, None);
    assert_eq!(state.lock().unwrap().polls.len(), 1);
    assert_eq!(event_loop.redraw_request_count(id), Some(2));
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);
}

#[test]
fn poll_invalidation_is_applied_before_layout_and_render_with_one_timestamp() {
    let state = State::new(NextPoll::Wait);
    let (mut app, event_loop, _) = setup([&state]);
    let window = event_loop.created_window_ids()[0];
    app.render(window);
    state.lock().unwrap().update = Dirty::LAYOUT | Dirty::RENDER;
    app.render(window);
    let state = state.lock().unwrap();
    assert_eq!(state.layouts.len(), 2);
    assert_eq!(state.renders.len(), 2);
    assert_eq!(state.polls.last(), state.layouts.last());
    assert_eq!(state.polls.last(), state.renders.last());
}

#[test]
fn input_uses_presented_layout_and_schedules_its_deadline_on_redraw() {
    let state = State::new(NextPoll::Wait);
    let (mut app, event_loop, _) = setup([&state]);
    let window = event_loop.created_window_ids()[0];
    app.render(window);
    let deadline = Instant::now() + Duration::from_secs(3_600);
    {
        let mut state = state.lock().unwrap();
        assert_eq!(state.layouts.len(), 1);
        state.update = Dirty::LAYOUT;
        state.input_request = Some(NextPoll::WaitUntil(deadline));
    }
    app.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: [1.0; 2] }),
        }),
    );
    assert_eq!(state.lock().unwrap().polls.len(), 1);
    app.ui_command(&event_loop, ());
    assert_eq!(event_loop.redraw_request_count(window), Some(2));
    assert_eq!(state.lock().unwrap().layouts.len(), 1);
    app.render(window);
    app.about_to_wait(&event_loop);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(deadline));
    let state = state.lock().unwrap();
    assert!(state.input_request.is_none());
    assert_eq!(state.layouts_at_input, [1]);
    assert_eq!(state.layouts.len(), 2);
    assert_eq!(state.polls.len(), 2);
    assert_eq!(state.layouts.last(), state.polls.last());
    assert_eq!(state.renders.len(), 1);
}

#[test]
fn suspension_and_window_removal_discard_requests_and_resume_rediscovers_them() {
    let deadline = Instant::now() + Duration::from_secs(3_600);
    let state = State::new(NextPoll::WaitUntil(deadline));
    let (mut app, event_loop, control) = setup([&state]);
    let id = event_loop.created_window_ids()[0];
    app.render(id);
    app.destroy_surface(&event_loop);
    app.poll_ready(&event_loop, deadline);
    app.about_to_wait(&event_loop);
    assert_eq!(state.lock().unwrap().polls.len(), 1);
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);

    app.create_surface(&event_loop);
    assert_eq!(state.lock().unwrap().polls.len(), 1);
    app.render(id);
    app.about_to_wait(&event_loop);
    assert_eq!(state.lock().unwrap().polls.len(), 2);
    assert_eq!(event_loop.control_flow(), ControlFlow::WaitUntil(deadline));
    control.try_emit(ProbeMsg::Clear).unwrap();
    app.ui_command(&event_loop, ());
    app.about_to_wait(&event_loop);
    assert!(app.ui.window_ids().is_empty());
    assert_eq!(event_loop.control_flow(), ControlFlow::Wait);
}

#[test]
fn failed_open_retries_on_its_own_deadline_and_stops_after_success() {
    use matcha_window::window::WindowError;

    let events = HeadlessEventLoop::new();
    let view = || Window::new(Probe(State::new(NextPoll::Wait)));
    let mut app = App::new(view(), noop_gpu());
    app.init(Box::new(HeadlessEventLoopProxy::new()), &events);

    let mut fail = |_: &WindowConfig| Err(WindowError::BackendError("temporary failure".into()));
    let now = Instant::now() + Duration::from_secs(10);
    assert!(app.ui.flush_windows(now, &mut fail).1.is_some());
    app.create_surface(&events);
    let first = now + crate::app::RETRY_DELAY;
    assert_eq!(events.control_flow(), ControlFlow::WaitUntil(first));

    // Neither an updated declaration nor a spurious wake should bypass the delay.
    let early = first - Duration::from_millis(1);
    app.ui.declare(&view(), early);
    app.finish_windows(&events, early);
    app.poll_ready(&events, early);
    assert!(events.created_window_ids().is_empty());
    assert!(app.ui.flush_windows(first, &mut fail).1.is_some());
    app.about_to_wait(&events);
    let second = first + crate::app::RETRY_DELAY;
    assert_eq!(events.control_flow(), ControlFlow::WaitUntil(second));

    app.poll_ready(&events, second);
    let [id]: [_; 1] = events.created_window_ids().try_into().unwrap();
    assert_eq!(events.redraw_request_count(id), Some(1));
    assert_eq!(events.control_flow(), ControlFlow::Wait);
    app.poll_ready(&events, second + crate::app::RETRY_DELAY);
    assert_eq!(events.created_window_ids(), [id]);
}

#[test]
fn failed_attachment_retries_before_consuming_the_declaration_or_accepting_input() {
    let state = State::new(NextPoll::Wait);
    let (mut app, events, _) = setup([&state]);
    let id = events.created_window_ids()[0];
    let now = Instant::now();
    app.presentation.fail_next_attach = true;
    app.render_at(id, now);
    app.device_event(&events, id, movement());
    assert!(!app.ui.has_frame(id));
    assert!(state.lock().unwrap().polls.is_empty());
    assert!(state.lock().unwrap().layouts_at_input.is_empty());
    let retry = now + crate::app::RETRY_DELAY;
    app.about_to_wait(&events);
    assert_eq!(events.control_flow(), ControlFlow::WaitUntil(retry));
    app.poll_ready(&events, retry);
    assert_eq!(events.redraw_request_count(id), Some(2));
    app.render_at(id, retry);
    assert_eq!(state.lock().unwrap().polls, [retry]);
    assert!(app.ui.has_frame(id));
    app.destroy_surface(&events);
    app.create_surface(&events);
    assert!(!app.ui.has_frame(id));
    app.render(id);
    assert!(app.ui.has_frame(id));
}

#[test]
fn hidden_and_zero_size_windows_wait_for_a_drawable_frame() {
    let state = State::new(NextPoll::Wait);
    let (mut app, events, _) = setup([&state]);
    let id = events.created_window_ids()[0];
    app.window_event(&events, id, WindowEvent::Occluded(true));
    app.render(id);
    assert!(state.lock().unwrap().polls.is_empty());
    app.window_event(&events, id, WindowEvent::Occluded(false));
    assert_eq!(events.redraw_request_count(id), Some(2));
    app.ui.window(id).unwrap().request_inner_size(0, 0);
    app.render(id);
    assert!(state.lock().unwrap().polls.is_empty());
    app.ui.window(id).unwrap().request_inner_size(64, 64);
    app.render(id);
    assert_eq!(state.lock().unwrap().polls.len(), 1);
}

#[test]
fn windowless_deadlines_drive_only_the_root() {
    let now = Instant::now();
    let deadline = now + Duration::from_secs(60);
    let state = State::new(NextPoll::WaitUntil(deadline));
    let mut app = App::new(Probe(state.clone()), noop_gpu());
    let events = HeadlessEventLoop::new();
    app.init(Box::new(HeadlessEventLoopProxy::new()), &events);
    app.create_surface(&events);
    assert_eq!(events.control_flow(), ControlFlow::WaitUntil(deadline));
    app.poll_ready(&events, now);
    assert_eq!(state.lock().unwrap().polls.len(), 1);
    app.poll_ready(&events, deadline);
    assert_eq!(state.lock().unwrap().polls.len(), 2);
    assert_eq!(events.control_flow(), ControlFlow::Wait);
    assert!(events.created_window_ids().is_empty());
}

fn movement() -> DeviceEvent {
    DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Moved {
            position: [1.0, 1.0],
        }),
    })
}

#[test]
fn input_between_declaration_and_redraw_reaches_the_presented_widget() {
    let old = State::new(NextPoll::Wait);
    let new = State::new(NextPoll::Wait);
    let (mut app, events, control) = setup([&old]);
    let id = events.created_window_ids()[0];
    app.render(id);
    control.try_emit(ProbeMsg::ReplaceFirst(new.clone())).unwrap();
    app.ui_command(&events, ());
    app.device_event(&events, id, movement());
    assert_eq!(old.lock().unwrap().layouts_at_input, [1]);
    assert!(new.lock().unwrap().layouts_at_input.is_empty());
    assert!(new.lock().unwrap().polls.is_empty());
    new.lock().unwrap().update = Dirty::LAYOUT | Dirty::RENDER;
    app.render(id);
    app.device_event(&events, id, movement());
    assert_eq!(new.lock().unwrap().layouts_at_input, [1]);
    assert_eq!(old.lock().unwrap().layouts_at_input, [1]);
}

#[test]
fn oscillating_hover_only_advances_once_per_presented_frame() {
    let probe = State::new(NextPoll::Wait);
    probe.lock().unwrap().toggle_hit_on_hover = true;
    let (mut app, events, _) = setup([&probe]);
    let id = events.created_window_ids()[0];
    app.render(id);
    app.device_event(&events, id, movement());
    assert_eq!(probe.lock().unwrap().hover_changes, 1);
    for frame in 2..=5 {
        let before = events.redraw_request_count(id).unwrap();
        app.render(id);
        let state = probe.lock().unwrap();
        assert_eq!(state.hover_changes, frame);
        assert_eq!(state.polls.len(), frame);
        assert_eq!(state.layouts.len(), frame);
        assert_eq!(events.redraw_request_count(id), Some(before + 1));
    }
}
