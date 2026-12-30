use std::sync::{Arc, Mutex};

use matcha_window::event::device_event::{
    Code, DeviceEvent, DeviceEventData, DeviceEventState, ElementState, ImeEvent, Key, KeyInput,
    KeyboardState, Location, Modifiers, NamedKey, mouse_input::PhysicalMouseButton,
};
use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::HeadlessEventLoop;
use web_time::Instant;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::layer::{Background, Overlay};
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};

fn key_press_mods(logical_key: Key, modifiers: Modifiers) -> DeviceEvent {
    let physical_key = match &logical_key {
        Key::Named(NamedKey::Tab) => Code::Tab,
        Key::Named(NamedKey::Enter) => Code::Enter,
        Key::Named(NamedKey::Escape) => Code::Escape,
        _ => Code::KeyA,
    };
    let mut machine = DeviceEventState::default();
    if !modifiers.is_empty() {
        let _ = machine.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            modifiers,
        )));
    }
    machine
        .process(DeviceEvent::stateless(DeviceEventData::Keyboard(
            KeyInput {
                physical_key,
                logical_key,
                text: None,
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            },
        )))
        .unwrap()
}

fn tab_event(shift: bool) -> DeviceEvent {
    key_press_mods(
        Key::Named(NamedKey::Tab),
        if shift {
            Modifiers::SHIFT
        } else {
            Modifiers::empty()
        },
    )
}

fn primary_press(x: f32, y: f32) -> DeviceEvent {
    mouse_click_event(x, y, PhysicalMouseButton::Left, ElementState::Pressed(1))
}

fn ime_event(ime: ImeEvent) -> DeviceEvent {
    DeviceEventState::default()
        .process(DeviceEvent::stateless(DeviceEventData::Ime(ime)))
        .unwrap()
}

type CtxHook = Arc<dyn Fn(&mut Context) + Send + Sync>;

#[derive(Default)]
struct FocusLog {
    focus_changes: Vec<(u64, Presence, FocusReason, Option<UiId>)>,
    keys_received: Vec<u64>,
    node_ids: Vec<(u64, &'static str, Option<UiId>, Option<UiId>)>,
}

impl FocusLog {
    fn direct_keys(&self) -> Vec<(u64, FocusReason)> {
        self.focus_changes
            .iter()
            .filter_map(|&(k, p, r, _)| (p == Presence::Direct).then_some((k, r)))
            .collect()
    }

    fn clear(&mut self) {
        self.focus_changes.clear();
        self.keys_received.clear();
        self.node_ids.clear();
    }
}

struct FocusNode {
    key: u64,
    pos: Position,
    hit_policy: HitPolicy,
    focus_policy: FocusPolicy,
    focus_scope: FocusScope,
    focus_handle: Option<FocusHandle>,
    retain_on_exit: bool,
    children: Vec<(FocusNode, i32)>,
    overlays: Vec<Overlay<FocusNode>>,
    backgrounds: Vec<Background<FocusNode>>,
    order: Vec<(u8, usize)>,
    on_build: Option<CtxHook>,
    on_update: Option<CtxHook>,
    on_layout: Option<CtxHook>,
    on_render: Option<CtxHook>,
    on_hit_test: Option<CtxHook>,
    log: Arc<Mutex<FocusLog>>,
    record_ids: bool,
}

impl FocusNode {
    fn new(key: u64, log: &Arc<Mutex<FocusLog>>) -> Self {
        Self {
            key,
            pos: Position {
                bounds: Bounds::xy(100.0, 100.0),
                affine: Matrix4::identity(),
            },
            hit_policy: HitPolicy::OPAQUE,
            focus_policy: FocusPolicy::None,
            focus_scope: FocusScope::NONE,
            focus_handle: None,
            retain_on_exit: false,
            children: Vec::new(),
            overlays: Vec::new(),
            backgrounds: Vec::new(),
            order: Vec::new(),
            on_build: None,
            on_update: None,
            on_layout: None,
            on_render: None,
            on_hit_test: None,
            log: Arc::clone(log),
            record_ids: false,
        }
    }

    fn with_bounds(mut self, x: f32, y: f32) -> Self {
        self.pos.bounds = Bounds::xy(x, y);
        self
    }

    fn with_offset(mut self, x: f32, y: f32) -> Self {
        self.pos.affine = translation(x, y, 0.0);
        self
    }

    fn with_hit_policy(mut self, policy: HitPolicy) -> Self {
        self.hit_policy = policy;
        self
    }

    fn with_focus_policy(mut self, policy: FocusPolicy) -> Self {
        self.focus_policy = policy;
        self
    }

    fn with_focus_scope(mut self, scope: FocusScope) -> Self {
        self.focus_scope = scope;
        self
    }

    fn with_focus_handle(mut self, handle: FocusHandle) -> Self {
        self.focus_handle = Some(handle);
        self
    }

    fn with_retain_on_exit(mut self) -> Self {
        self.retain_on_exit = true;
        self
    }

    fn with_record_ids(mut self) -> Self {
        self.record_ids = true;
        self
    }

    fn with_on_build(mut self, f: impl Fn(&mut Context) + Send + Sync + 'static) -> Self {
        self.on_build = Some(Arc::new(f));
        self
    }

    fn with_on_update(mut self, f: impl Fn(&mut Context) + Send + Sync + 'static) -> Self {
        self.on_update = Some(Arc::new(f));
        self
    }

    fn with_on_layout(mut self, f: impl Fn(&mut Context) + Send + Sync + 'static) -> Self {
        self.on_layout = Some(Arc::new(f));
        self
    }

    fn with_on_render(mut self, f: impl Fn(&mut Context) + Send + Sync + 'static) -> Self {
        self.on_render = Some(Arc::new(f));
        self
    }

    fn with_on_hit_test(mut self, f: impl Fn(&mut Context) + Send + Sync + 'static) -> Self {
        self.on_hit_test = Some(Arc::new(f));
        self
    }

    fn with_child(self, child: FocusNode) -> Self {
        self.with_child_z(child, 0)
    }

    fn with_child_z(mut self, child: FocusNode, z: i32) -> Self {
        let idx = self.children.len();
        self.children.push((child, z));
        self.order.push((0, idx));
        self
    }

    fn with_overlay(mut self, key: u64, child: FocusNode) -> Self {
        let idx = self.overlays.len();
        self.overlays.push(Overlay::new(child).with_key(key));
        self.order.push((1, idx));
        self
    }

    fn with_background(mut self, key: u64, child: FocusNode) -> Self {
        let idx = self.backgrounds.len();
        self.backgrounds.push(Background::new(child).with_key(key));
        self.order.push((2, idx));
        self
    }
}

struct FocusWidget {
    key: u64,
    hit_policy: HitPolicy,
    focus_policy: FocusPolicy,
    focus_scope: FocusScope,
    focus_handle: Option<FocusHandle>,
    retain_on_exit: bool,
    on_update: Option<CtxHook>,
    on_layout: Option<CtxHook>,
    on_render: Option<CtxHook>,
    on_hit_test: Option<CtxHook>,
    log: Arc<Mutex<FocusLog>>,
    record_ids: bool,
}

impl View for FocusNode {
    type W = FocusWidget;
    type ChildData = Position;

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_, Position>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            let cx = &mut ctx.context();
            widget.hit_policy = self.hit_policy;
            widget.focus_policy = self.focus_policy;
            widget.focus_scope = self.focus_scope;
            widget.focus_handle = self.focus_handle;
            widget.retain_on_exit = self.retain_on_exit;
            widget.on_update = self.on_update.clone();
            widget.on_layout = self.on_layout.clone();
            widget.on_render = self.on_render.clone();
            widget.on_hit_test = self.on_hit_test.clone();
            widget.log = Arc::clone(&self.log);
            widget.record_ids = self.record_ids;
            if widget.record_ids {
                widget.log.lock().unwrap().node_ids.push((
                    widget.key,
                    "update",
                    cx.node_id(),
                    cx.focused_id(),
                ));
            }
            if let Some(f) = &widget.on_update {
                f(cx);
            }
            widget
        } else {
            let c = &mut ctx.context();
            if self.record_ids {
                self.log.lock().unwrap().node_ids.push((
                    self.key,
                    "build",
                    c.node_id(),
                    c.focused_id(),
                ));
            }
            if let Some(f) = &self.on_build {
                f(c);
            }
            Box::new(FocusWidget {
                key: self.key,
                hit_policy: self.hit_policy,
                focus_policy: self.focus_policy,
                focus_scope: self.focus_scope,
                focus_handle: self.focus_handle,
                retain_on_exit: self.retain_on_exit,
                on_update: self.on_update.clone(),
                on_layout: self.on_layout.clone(),
                on_render: self.on_render.clone(),
                on_hit_test: self.on_hit_test.clone(),
                log: Arc::clone(&self.log),
                record_ids: self.record_ids,
            })
        };
        ctx.children(|ctx| {
            for &(kind, idx) in &self.order {
                match kind {
                    0 => {
                        let (child, z) = &self.children[idx];
                        ctx.child_with_z_index(child, child.pos, *z);
                    }
                    1 => ctx.child_with(&self.overlays[idx], Position::default()),
                    2 => ctx.child_with(&self.backgrounds[idx], Position::default()),
                    _ => unreachable!(),
                }
            }
        });
        (widget, Dirty::empty())
    }
}

impl Widget for FocusWidget {
    type V = FocusNode;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_, Position>) -> PollEffect {
        let ctx = &mut pass.context();
        if self.record_ids {
            self.log.lock().unwrap().node_ids.push((
                self.key,
                "poll",
                ctx.node_id(),
                ctx.focused_id(),
            ));
        }
        if !state.declared && self.retain_on_exit {
            PollEffect {
                active: true,
                ..state.default_effect()
            }
        } else {
            state.default_effect()
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, Position>,
        ctx: &mut Context,
    ) -> Measured {
        children.for_each(|_, mut c| {
            let _ = c.measure(constraints, ctx);
        });
        Measured::exact(bounds())
    }

    fn layout(
        &mut self,
        _: Bounds,
        mut children: Children<'_, Position>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        if self.record_ids {
            self.log
                .lock()
                .unwrap()
                .node_ids
                .push((self.key, "layout", ctx.node_id(), ctx.focused_id()));
        }
        if let Some(f) = &self.on_layout {
            f(ctx);
        }
        children.for_each(|pos, mut child| child.layout(*pos, ctx));
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for FocusWidget {
    fn input(&mut self, _: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        if matches!(event.event(), DeviceEventData::Keyboard(_)) {
            self.log.lock().unwrap().keys_received.push(self.key);
        }
        if self.record_ids {
            self.log.lock().unwrap().node_ids.push((
                self.key,
                "input",
                ctx.node_id(),
                ctx.focused_id(),
            ));
        }
        InputEffect::default()
    }

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
        if let WidgetEvent::FocusChanged { presence, reason } = event {
            self.log.lock().unwrap().focus_changes.push((
                self.key,
                presence,
                reason,
                ctx.focused_id(),
            ));
        }
        Dirty::empty()
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: self.hit_policy,
            focus: self.focus_policy,
            scope: self.focus_scope,
            handle: self.focus_handle,
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context) -> Option<f32> {
        if let Some(f) = &self.on_hit_test {
            f(ctx);
        }
        if bounds.z.is_nan() || bounds.z < 0.0 {
            return None;
        }
        ray.hit_xy(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
    }
}

impl WidgetRender for FocusWidget {
    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        if self.record_ids {
            self.log.lock().unwrap().node_ids.push((
                self.key,
                "render",
                ctx.node_id(),
                ctx.focused_id(),
            ));
        }
        if let Some(f) = &self.on_render {
            f(ctx);
        }
        Draw::default()
    }
}

fn mount_and_layout(view: &FocusNode) -> (StandaloneUi, FrameEnv) {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([400.0, 400.0]);
    update_and_sync(&mut ui, view, env);
    (ui, env)
}

fn update_and_sync(ui: &mut StandaloneUi, view: &FocusNode, env: FrameEnv) {
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(400.0, 400.0), env);
    let _ = ui.sync_input_state(env);
}

#[test]
fn lifecycle_focus_requests_wait_for_sync_and_stay_in_their_own_window() {
    #[derive(Clone, Default)]
    struct Probe(Arc<Mutex<Vec<Presence>>>);

    impl View for Probe {
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self>>, _: TreeContext<'_>) -> (Box<Self>, Dirty) {
            (
                widget.unwrap_or_else(|| Box::new(self.clone())),
                Dirty::empty(),
            )
        }
    }

    impl Widget for Probe {
        type V = Self;
    }

    impl WidgetRender for Probe {}

    impl WidgetInput for Probe {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                focus: FocusPolicy::Focusable,
                ..InputPolicy::default()
            }
        }

        fn notify(&mut self, event: WidgetEvent, ctx: &mut Context) -> Dirty {
            match event {
                WidgetEvent::AppLifecycle(AppLifecycle::Resumed) => ctx.request_focus(),
                WidgetEvent::AppLifecycle(AppLifecycle::Suspended) => {
                    assert_eq!(ctx.focused_id(), ctx.node_id());
                    ctx.release_focus();
                }
                WidgetEvent::FocusChanged { presence, reason } => {
                    assert_eq!(reason, FocusReason::Programmatic);
                    self.0.lock().unwrap().push(presence);
                }
                _ => {}
            }
            Dirty::empty()
        }
    }

    let env = FrameEnv::default();
    let probe = Probe::default();
    let mut standalone = StandaloneUi::new();
    standalone.update(&probe, env);
    let _ = standalone.poll(env);
    standalone.layout(bounds(), env);
    standalone.lifecycle(AppLifecycle::Resumed, env);
    assert!(probe.0.lock().unwrap().is_empty());
    let _ = standalone.sync_input_state(env);
    assert_eq!(*probe.0.lock().unwrap(), [Presence::Direct]);
    standalone.lifecycle(AppLifecycle::Suspended, env);
    let _ = standalone.sync_input_state(env);
    assert_eq!(*probe.0.lock().unwrap(), [Presence::Direct, Presence::None]);

    let events = HeadlessEventLoop::new();
    let mut ui = WindowedUi::new();
    let now = env.frame_time;
    let a = Probe::default();
    let b = Probe::default();
    let list = WindowList(vec![
        Window::new(a.clone()).with_key(1),
        Window::new(b.clone()).with_key(2),
    ]);
    ui.try_update(&list, now, &mut headless_factory(&events))
        .unwrap();
    let root = ui.tree().root().unwrap();
    let first = windows::native_id(&ui, child_at(ui.tree(), root, 0));
    let second = windows::native_id(&ui, child_at(ui.tree(), root, 1));
    windows::present(&mut ui, first, now);
    windows::present(&mut ui, second, now);
    ui.lifecycle(AppLifecycle::Resumed, now);
    let _ = ui.sync_input_state_window(first, now);
    assert_eq!(*a.0.lock().unwrap(), [Presence::Direct]);
    assert!(b.0.lock().unwrap().is_empty());
    let _ = ui.sync_input_state_window(second, now);
    assert_eq!(*b.0.lock().unwrap(), [Presence::Direct]);
}

#[test]
fn clearing_widgets_preserves_host_focus_and_accepts_focus_events_while_empty() {
    let env = FrameEnv::default();
    let log = Arc::default();
    let field = FocusNode::new(1, &log)
        .with_focus_policy(FocusPolicy::TabStop)
        .with_on_build(|ctx| ctx.request_focus());
    let mut ui = StandaloneUi::new();
    let _ = ui.window_focus(false, env);
    for _ in 0..2 {
        update_and_sync(&mut ui, &field, env);
        assert!(log.lock().unwrap().focus_changes.is_empty());
        ui.clear();
    }
    let _ = ui.window_focus(true, env);
    update_and_sync(&mut ui, &field, env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        [(1, FocusReason::Programmatic)]
    );
}

#[test]
fn focus_types_constants_and_uniqueness_invariants() {
    assert_eq!(FocusScope::default(), FocusScope::NONE);
    assert_eq!(FocusScope::NONE, FocusScope::new(false, false));
    assert_eq!(FocusScope::TRAP, FocusScope::new(true, false));
    assert_eq!(FocusScope::RESTORE, FocusScope::new(false, true));
    assert_eq!(FocusScope::MODAL, FocusScope::new(true, true));

    assert!(!FocusPolicy::None.is_focusable());
    assert!(!FocusPolicy::None.is_tab_stop());
    assert!(!FocusPolicy::None.is_delegate());

    assert!(FocusPolicy::Focusable.is_focusable());
    assert!(!FocusPolicy::Focusable.is_tab_stop());
    assert!(!FocusPolicy::Focusable.is_delegate());

    assert!(FocusPolicy::TabStop.is_focusable());
    assert!(FocusPolicy::TabStop.is_tab_stop());
    assert!(!FocusPolicy::TabStop.is_delegate());

    assert!(!FocusPolicy::Delegate.is_focusable());
    assert!(!FocusPolicy::Delegate.is_tab_stop());
    assert!(FocusPolicy::Delegate.is_delegate());

    let h1 = FocusHandle::new();
    let h2 = FocusHandle::new();
    assert_ne!(h1, h2);
    assert_eq!(h1, h1);
}

#[test]
fn context_node_id_and_focused_id_track_live_focus_across_passes_and_windows() {
    let log = Arc::default();
    let a = FocusNode::new(2, &log)
        .with_bounds(40.0, 20.0)
        .with_focus_policy(FocusPolicy::TabStop)
        .with_record_ids();
    let b = FocusNode::new(3, &log)
        .with_bounds(40.0, 20.0)
        .with_offset(60.0, 0.0)
        .with_focus_policy(FocusPolicy::TabStop)
        .with_record_ids();
    let root = FocusNode::new(1, &log)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_child(a)
        .with_child(b);

    let (mut ui, env) = mount_and_layout(&root);
    let _ = ui.render(env).unwrap();

    // Extract node IDs observed during build and verify layout/render observe None.
    let (id_a, id_b) = {
        let locked = log.lock().unwrap();
        let build_a = locked
            .node_ids
            .iter()
            .find(|e| e.0 == 2 && e.1 == "build")
            .unwrap();
        let build_b = locked
            .node_ids
            .iter()
            .find(|e| e.0 == 3 && e.1 == "build")
            .unwrap();
        assert!(build_a.2.is_some());
        assert!(build_b.2.is_some());
        assert_ne!(build_a.2, build_b.2);
        assert_eq!(build_a.3, None);
        assert_eq!(build_b.3, None);
        for &stage in &["layout", "render"] {
            let entry = locked
                .node_ids
                .iter()
                .find(|e| e.0 == 2 && e.1 == stage)
                .unwrap();
            assert_eq!(entry.2, None, "{stage} must not expose node_id");
            assert_eq!(entry.3, None, "{stage} must not expose focused_id");
        }
        (build_a.2.unwrap(), build_b.2.unwrap())
    };

    // Click A: notify(FocusChanged) and input() on the SAME click must already observe focused_id == Some(id_a).
    log.lock().unwrap().clear();
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    {
        let locked = log.lock().unwrap();
        assert!(
            locked
                .focus_changes
                .iter()
                .any(|&(k, p, _, fid)| k == 2 && p == Presence::Direct && fid == Some(id_a))
        );
        assert!(
            locked
                .node_ids
                .iter()
                .any(|&(k, stage, nid, fid)| k == 2
                    && stage == "input"
                    && nid == Some(id_a)
                    && fid == Some(id_a))
        );
    }

    // Subsequent update() and poll() observe focused_id == Some(id_a).
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &root, env);
    {
        let locked = log.lock().unwrap();
        assert!(
            locked
                .node_ids
                .iter()
                .any(|&(k, stage, _, fid)| k == 3 && stage == "update" && fid == Some(id_a))
        );
        assert!(
            locked
                .node_ids
                .iter()
                .any(|&(k, stage, _, fid)| k == 3 && stage == "poll" && fid == Some(id_a))
        );
    }

    // WindowedUi: focused_id is isolated per window, and request_focus_for(handle_in_w2)
    // from Window 1 cannot cross window boundaries.
    let event_loop = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&event_loop);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let w1_log = Arc::default();
    let w2_log = Arc::default();
    let w2_handle = FocusHandle::new();
    let w1_view = Window::new(
        FocusNode::new(10, &w1_log)
            .with_bounds(100.0, 100.0)
            .with_focus_policy(FocusPolicy::TabStop)
            .with_record_ids()
            .with_on_build(|ctx| ctx.request_focus())
            .with_on_update(move |ctx| ctx.request_focus_for(w2_handle)),
    )
    .with_config(WindowConfig {
        inner_size: Some(Apply::Init([100, 100].into())),
        ..WindowConfig::default()
    });
    let w2_view = Window::new(
        FocusNode::new(20, &w2_log)
            .with_bounds(100.0, 100.0)
            .with_focus_policy(FocusPolicy::TabStop)
            .with_focus_handle(w2_handle)
            .with_record_ids(),
    )
    .with_config(WindowConfig {
        inner_size: Some(Apply::Init([100, 100].into())),
        ..WindowConfig::default()
    });
    let list = WindowList(vec![w1_view, w2_view]);
    ui.try_update(&list, now, &mut open).unwrap();
    let ids = ui.window_ids();
    for &wid in &ids {
        let _ = ui.poll_window(wid, now);
        assert!(ui.layout_window(wid, now));
        let _ = ui.sync_input_state_window(wid, now);
    }
    w1_log.lock().unwrap().clear();
    w2_log.lock().unwrap().clear();
    ui.try_update(&list, now, &mut open).unwrap();
    for &wid in &ids {
        let _ = ui.sync_input_state_window(wid, now);
    }
    let w1_update = w1_log
        .lock()
        .unwrap()
        .node_ids
        .iter()
        .find(|e| e.0 == 10 && e.1 == "update")
        .copied()
        .unwrap();
    let w2_update = w2_log
        .lock()
        .unwrap()
        .node_ids
        .iter()
        .find(|e| e.0 == 20 && e.1 == "update")
        .copied()
        .unwrap();
    assert_eq!(w1_update.3, w1_update.2);
    assert_eq!(w2_update.3, None);
    assert!(
        w2_log.lock().unwrap().focus_changes.is_empty(),
        "Window 1 calling request_focus_for(w2_handle) must not focus Window 2"
    );
    let _ = id_b;
}

#[test]
fn delegate_pointer_press_avoids_blur_and_ime_reset_prefers_tab_stop_and_falls_back_when_disabled() {
    let log = Arc::default();

    // TextField wrapper (Delegate, OPAQUE) containing:
    // - non-focusable icon (0..10)
    // - Focusable helper (15..25)
    // - TabStop text_input (30..60)
    // - TabStop clear_btn (70..90)
    // - detached Overlay tooltip with TabStop (must be skipped by Delegate!)
    let build_tree = |input_enabled: bool| {
        let icon = FocusNode::new(10, &log)
            .with_bounds(10.0, 20.0)
            .with_offset(0.0, 0.0);
        let focusable_helper = FocusNode::new(11, &log)
            .with_bounds(10.0, 20.0)
            .with_offset(15.0, 0.0)
            .with_focus_policy(if input_enabled {
                FocusPolicy::Focusable
            } else {
                FocusPolicy::None
            });
        let text_input = FocusNode::new(12, &log)
            .with_bounds(30.0, 20.0)
            .with_offset(30.0, 0.0)
            .with_focus_policy(if input_enabled {
                FocusPolicy::TabStop
            } else {
                FocusPolicy::None
            });
        let clear_btn = FocusNode::new(13, &log)
            .with_bounds(20.0, 20.0)
            .with_offset(70.0, 0.0)
            .with_focus_policy(if input_enabled {
                FocusPolicy::TabStop
            } else {
                FocusPolicy::None
            });
        let tooltip_tab = FocusNode::new(98, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(
                FocusNode::new(99, &log)
                    .with_bounds(20.0, 20.0)
                    .with_offset(200.0, 200.0)
                    .with_focus_policy(FocusPolicy::TabStop),
            );

        let text_field = FocusNode::new(2, &log)
            .with_bounds(100.0, 40.0)
            .with_offset(0.0, 0.0)
            .with_hit_policy(HitPolicy::OPAQUE)
            .with_focus_policy(FocusPolicy::Delegate)
            .with_overlay(900, tooltip_tab)
            .with_child(icon)
            .with_child(focusable_helper)
            .with_child(text_input)
            .with_child(clear_btn);

        let outer_focusable = FocusNode::new(1, &log)
            .with_bounds(200.0, 100.0)
            .with_hit_policy(HitPolicy::OPAQUE)
            .with_focus_policy(FocusPolicy::Focusable)
            .with_child(text_field);
        FocusNode::new(0, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(outer_focusable)
    };

    let (mut ui, env) = mount_and_layout(&build_tree(true));

    // 1. Click padding of text_field at (5, 30) -> delegates to first TabStop (text_input = 12),
    // skipping the Overlay tooltip (99) and preferring TabStop (12) over Focusable (11).
    let _ = ui.input(&primary_press(5.0, 30.0), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(12, FocusReason::Pointer)]
    );

    // 2. Start IME composition on text_input (12), then click text_field padding again and click
    // the non-focusable icon (10) -> ZERO FocusChanged events and IME composition stays intact!
    let _ = ui.input(
        &ime_event(ImeEvent::Preedit {
            text: "かな".into(),
            cursor: Some((0, 6)),
        }),
        env,
    );
    log.lock().unwrap().clear();
    let _ = ui.input(&primary_press(5.0, 30.0), env);
    let _ = ui.input(&primary_press(5.0, 5.0), env);
    assert!(
        log.lock().unwrap().focus_changes.is_empty(),
        "clicking Delegate padding or non-focusable child must produce zero blur/refocus"
    );
    // KeyDown must still be suppressed because is_composing was NOT reset!
    let _ = ui.input(
        &key_press_mods(Key::Character("a".into()), Modifiers::empty()),
        env,
    );
    assert!(
        log.lock().unwrap().keys_received.is_empty(),
        "IME composition must survive clicking Delegate padding"
    );

    // 3. Clicking clear_btn (13) directly focuses clear_btn (13), not text_input (12).
    log.lock().unwrap().clear();
    let _ = ui.input(&primary_press(75.0, 10.0), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(13, FocusReason::Pointer)]
    );

    // 4. Disable all focusable descendants inside text_field -> clicking padding falls through
    // Delegate to outer_focusable (1)!
    update_and_sync(&mut ui, &build_tree(false), env);
    log.lock().unwrap().clear();
    let _ = ui.input(&primary_press(5.0, 30.0), env);
    // Note: outer_focusable (1) already became Direct on sync fallback; click outside first to clear,
    // then click text_field padding to confirm fallback directly from None -> outer_focusable (1).
    let _ = ui.input(&primary_press(350.0, 350.0), env);
    log.lock().unwrap().clear();
    let _ = ui.input(&primary_press(5.0, 30.0), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(1, FocusReason::Pointer)]
    );
}

#[test]
fn request_focus_within_handle_and_id_resolve_direct_delegate_and_descendants_and_respect_window_bounds()
{
    let log = Arc::default();
    let h_direct = FocusHandle::new();
    let h_wrapper = FocusHandle::new();
    let h_overlay = FocusHandle::new();

    // Action flags for triggering requests from update.
    #[derive(Clone, Copy)]
    enum ReqAction {
        None,
        SelfDelegate,
        WithinPreferTab,
        WithinFallbackSelf,
        ForHandle(FocusHandle),
        ById(UiId),
        InLayoutRenderHitTest,
    }
    let action = Arc::new(Mutex::new(ReqAction::None));
    let recorded_ids = Arc::new(Mutex::new(std::collections::HashMap::<u64, UiId>::new()));

    let capture_id = |key: u64, map: &Arc<Mutex<std::collections::HashMap<u64, UiId>>>| {
        let map = Arc::clone(map);
        move |ctx: &mut Context| {
            if let Some(id) = ctx.node_id() {
                map.lock().unwrap().insert(key, id);
            }
        }
    };

    let build = |act: &Arc<Mutex<ReqAction>>| {
        let act_u = Arc::clone(act);
        let act_l = Arc::clone(act);
        let act_r = Arc::clone(act);
        let act_h = Arc::clone(act);

        let direct_target = FocusNode::new(10, &log)
            .with_focus_policy(FocusPolicy::Focusable)
            .with_focus_handle(h_direct)
            .with_on_build(capture_id(10, &recorded_ids));

        // Wrapper with FocusPolicy::None + FocusHandle -> request_focus_for finds inner TabStop (21).
        let wrapped_tab = FocusNode::new(21, &log)
            .with_focus_policy(FocusPolicy::TabStop)
            .with_on_build(capture_id(21, &recorded_ids));
        let wrapped_focusable = FocusNode::new(22, &log)
            .with_focus_policy(FocusPolicy::Focusable);
        let wrapper = FocusNode::new(20, &log)
            .with_focus_policy(FocusPolicy::None)
            .with_focus_handle(h_wrapper)
            .with_on_build(capture_id(20, &recorded_ids))
            .with_child(wrapped_focusable)
            .with_child(wrapped_tab);

        // Nested Delegate -> None -> Focusable (31).
        let del_leaf = FocusNode::new(31, &log).with_focus_policy(FocusPolicy::Focusable);
        let del_mid = FocusNode::new(32, &log)
            .with_focus_policy(FocusPolicy::None)
            .with_child(del_leaf);
        let del_inner = FocusNode::new(33, &log)
            .with_focus_policy(FocusPolicy::Delegate)
            .with_child(del_mid);
        let act_del = Arc::clone(act);
        let delegate_box = FocusNode::new(30, &log)
            .with_focus_policy(FocusPolicy::Delegate)
            .with_on_build(capture_id(30, &recorded_ids))
            .with_on_update(move |ctx| {
                if matches!(*act_del.lock().unwrap(), ReqAction::SelfDelegate) {
                    ctx.request_focus();
                }
            })
            .with_child(del_inner);

        // Self-fallback container for request_focus_within (Focusable with only FocusPolicy::None child).
        let act_fb = Arc::clone(act);
        let fallback_self = FocusNode::new(40, &log)
            .with_focus_policy(FocusPolicy::Focusable)
            .with_on_update(move |ctx| {
                if matches!(*act_fb.lock().unwrap(), ReqAction::WithinFallbackSelf) {
                    ctx.request_focus_within();
                }
            })
            .with_child(FocusNode::new(41, &log));

        // Container with Overlay child + Focusable + TabStop for request_focus_within.
        let overlay_target = FocusNode::new(50, &log)
            .with_focus_policy(FocusPolicy::TabStop)
            .with_focus_handle(h_overlay);
        let act_within = Arc::clone(act);
        let within_box = FocusNode::new(60, &log)
            .with_on_update(move |ctx| {
                if matches!(*act_within.lock().unwrap(), ReqAction::WithinPreferTab) {
                    ctx.request_focus_within();
                }
            })
            .with_overlay(600, overlay_target)
            .with_child(FocusNode::new(61, &log).with_focus_policy(FocusPolicy::Focusable))
            .with_child(FocusNode::new(62, &log).with_focus_policy(FocusPolicy::TabStop));

        FocusNode::new(1, &log)
            .with_bounds(200.0, 200.0)
            .with_on_update(move |ctx| match *act_u.lock().unwrap() {
                ReqAction::ForHandle(h) => ctx.request_focus_for(h),
                ReqAction::ById(id) => ctx.request_focus_id(id),
                _ => {}
            })
            .with_on_layout(move |ctx| {
                if matches!(*act_l.lock().unwrap(), ReqAction::InLayoutRenderHitTest) {
                    ctx.request_focus_for(h_direct);
                }
            })
            .with_on_render(move |ctx| {
                if matches!(*act_r.lock().unwrap(), ReqAction::InLayoutRenderHitTest) {
                    ctx.request_focus_for(h_direct);
                }
            })
            .with_on_hit_test(move |ctx| {
                if matches!(*act_h.lock().unwrap(), ReqAction::InLayoutRenderHitTest) {
                    ctx.request_focus_for(h_direct);
                }
            })
            .with_child(direct_target)
            .with_child(wrapper)
            .with_child(delegate_box)
            .with_child(fallback_self)
            .with_child(within_box)
    };

    let (mut ui, env) = mount_and_layout(&build(&action));
    let id_direct = recorded_ids.lock().unwrap()[&10];
    let id_none_wrapper = recorded_ids.lock().unwrap()[&20];
    let id_delegate = recorded_ids.lock().unwrap()[&30];

    // 1. layout / render / hit_test focus requests must all be no-ops.
    *action.lock().unwrap() = ReqAction::InLayoutRenderHitTest;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    let _ = ui.render(env).unwrap();
    let _ = ui.input(&mouse_event(5.0, 5.0), env);
    let _ = ui.sync_input_state(env);
    assert!(log.lock().unwrap().focus_changes.is_empty());

    // 2. request_focus() on Delegate recurses through nested Delegate/None -> focuses 31.
    *action.lock().unwrap() = ReqAction::SelfDelegate;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(31, FocusReason::Programmatic)]
    );

    // 3. request_focus_within() skips detached Overlay (50), prefers TabStop (62) over Focusable (61).
    *action.lock().unwrap() = ReqAction::WithinPreferTab;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(62, FocusReason::Programmatic)]
    );

    // 4. request_focus_within() falls back to self (40) when no descendant is focusable.
    *action.lock().unwrap() = ReqAction::WithinFallbackSelf;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(40, FocusReason::Programmatic)]
    );

    // 5. request_focus_for(h_direct) focuses direct target (10).
    *action.lock().unwrap() = ReqAction::ForHandle(h_direct);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // 6. request_focus_for(h_wrapper) on FocusPolicy::None container focuses first TabStop descendant (21).
    *action.lock().unwrap() = ReqAction::ForHandle(h_wrapper);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(21, FocusReason::Programmatic)]
    );

    // 7. request_focus_for(h_overlay) finds node inside active Overlay portal (50)!
    *action.lock().unwrap() = ReqAction::ForHandle(h_overlay);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(50, FocusReason::Programmatic)]
    );

    // 8. request_focus_id: direct (10), Delegate (30 -> 31), None (20 -> no-op!).
    *action.lock().unwrap() = ReqAction::ById(id_direct);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    *action.lock().unwrap() = ReqAction::ById(id_delegate);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(31, FocusReason::Programmatic)]
    );

    *action.lock().unwrap() = ReqAction::ById(id_none_wrapper);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&action), env);
    assert!(
        log.lock().unwrap().focus_changes.is_empty(),
        "request_focus_id on FocusPolicy::None must be a no-op"
    );
}

#[test]
fn owner_only_release_and_transfer_work_for_direct_or_descendant_across_portals_and_noop_for_non_owners()
{
    let log = Arc::default();
    let h_target = FocusHandle::new();
    let target_id_slot = Arc::new(Mutex::new(None::<UiId>));
    let stale_id_slot = Arc::new(Mutex::new(None::<UiId>));

    #[derive(Clone, Copy)]
    enum Cmd {
        None,
        SiblingRelease,
        SiblingTransferId,
        SiblingTransferHandle,
        OwnerAncestorRelease,
        OwnerAncestorTransferId,
        OwnerAncestorTransferHandle,
        OwnerTransferInvalidId,
    }
    let cmd = Arc::new(Mutex::new(Cmd::None));

    let build = |cmd: &Arc<Mutex<Cmd>>, include_ephemeral: bool| {
        let tid_w = Arc::clone(&target_id_slot);
        let target_btn = FocusNode::new(10, &log)
            .with_bounds(30.0, 20.0)
            .with_offset(0.0, 0.0)
            .with_focus_policy(FocusPolicy::TabStop)
            .with_focus_handle(h_target)
            .with_on_build(move |ctx| {
                *tid_w.lock().unwrap() = ctx.node_id();
            });

        let c_sib = Arc::clone(cmd);
        let tid_sib = Arc::clone(&target_id_slot);
        let sibling_bystander = FocusNode::new(20, &log)
            .with_bounds(30.0, 20.0)
            .with_offset(40.0, 0.0)
            .with_focus_policy(FocusPolicy::TabStop)
            .with_on_update(move |ctx| match *c_sib.lock().unwrap() {
                Cmd::SiblingRelease => ctx.release_focus(),
                Cmd::SiblingTransferId => {
                    if let Some(id) = *tid_sib.lock().unwrap() {
                        ctx.transfer_focus_id(id);
                    }
                }
                Cmd::SiblingTransferHandle => ctx.transfer_focus_for(h_target),
                _ => {}
            });

        let overlay_leaf = FocusNode::new(31, &log)
            .with_bounds(30.0, 20.0)
            .with_offset(100.0, 0.0)
            .with_focus_policy(FocusPolicy::TabStop);

        let c_own = Arc::clone(cmd);
        let tid_own = Arc::clone(&target_id_slot);
        let sid_own = Arc::clone(&stale_id_slot);
        // Logical ancestor of `overlay_leaf` across a detached Overlay portal!
        let portal_host = FocusNode::new(30, &log)
            .with_bounds(30.0, 20.0)
            .with_offset(200.0, 0.0)
            .with_overlay(300, overlay_leaf)
            .with_on_update(move |ctx| match *c_own.lock().unwrap() {
                Cmd::OwnerAncestorRelease => ctx.release_focus(),
                Cmd::OwnerAncestorTransferId => {
                    if let Some(id) = *tid_own.lock().unwrap() {
                        ctx.transfer_focus_id(id);
                    }
                }
                Cmd::OwnerAncestorTransferHandle => ctx.transfer_focus_for(h_target),
                Cmd::OwnerTransferInvalidId => {
                    if let Some(stale) = *sid_own.lock().unwrap() {
                        ctx.transfer_focus_id(stale);
                    }
                }
                _ => {}
            });

        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(target_btn)
            .with_child(sibling_bystander)
            .with_child(portal_host);

        if include_ephemeral {
            let sid_w = Arc::clone(&stale_id_slot);
            root = root.with_child(
                FocusNode::new(99, &log)
                    .with_focus_policy(FocusPolicy::TabStop)
                    .with_on_build(move |ctx| {
                        *sid_w.lock().unwrap() = ctx.node_id();
                    }),
            );
        }
        root
    };

    let (mut ui, env) = mount_and_layout(&build(&cmd, true));
    // Remove ephemeral node (99) so `stale_id_slot` holds a dead UiId.
    update_and_sync(&mut ui, &build(&cmd, false), env);

    // Focus overlay_leaf (31) at (110, 10).
    let _ = ui.input(&primary_press(110.0, 10.0), env);
    assert_eq!(
        log.lock().unwrap().direct_keys().last(),
        Some(&(31, FocusReason::Pointer))
    );

    // Non-owner sibling cannot release or transfer focus!
    for non_owner_cmd in [
        Cmd::SiblingRelease,
        Cmd::SiblingTransferId,
        Cmd::SiblingTransferHandle,
    ] {
        *cmd.lock().unwrap() = non_owner_cmd;
        log.lock().unwrap().clear();
        update_and_sync(&mut ui, &build(&cmd, false), env);
        assert!(
            log.lock().unwrap().focus_changes.is_empty(),
            "non-owner must not release or steal focus"
        );
    }

    // Owner ancestor (portal_host 30) transferring to a stale UiId is a safe no-op (keeps focus on 31).
    *cmd.lock().unwrap() = Cmd::OwnerTransferInvalidId;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&cmd, false), env);
    assert!(log.lock().unwrap().focus_changes.is_empty());

    // Owner ancestor (portal_host 30) CAN transfer_focus_id across portal -> moves focus to 10!
    *cmd.lock().unwrap() = Cmd::OwnerAncestorTransferId;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&cmd, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // Re-focus overlay_leaf (31), then owner ancestor calls transfer_focus_for(h_target) -> 10!
    *cmd.lock().unwrap() = Cmd::None;
    let _ = ui.input(&primary_press(110.0, 10.0), env);
    *cmd.lock().unwrap() = Cmd::OwnerAncestorTransferHandle;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&cmd, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // Re-focus overlay_leaf (31), then owner ancestor calls release_focus() -> clears focus!
    *cmd.lock().unwrap() = Cmd::None;
    let _ = ui.input(&primary_press(110.0, 10.0), env);
    *cmd.lock().unwrap() = Cmd::OwnerAncestorRelease;
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(&cmd, false), env);
    assert!(
        log.lock()
            .unwrap()
            .focus_changes
            .iter()
            .any(|&(k, p, r, fid)| k == 31
                && p == Presence::None
                && r == FocusReason::Programmatic
                && fid.is_none())
    );
}

#[test]
fn focus_scope_trap_cycles_inside_modal_respects_paint_order_nested_traps_empty_trap_and_exit() {
    let log = Arc::default();

    let build = |show_modal1: bool, show_modal2: bool, modal1_retain_exit: bool, empty_trap: bool| {
        let bg_btn = FocusNode::new(90, &log)
            .with_bounds(20.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let default_btn = FocusNode::new(10, &log)
            .with_bounds(20.0, 20.0)
            .with_offset(0.0, 0.0)
            .with_focus_policy(FocusPolicy::TabStop);

        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_background(900, bg_btn)
            .with_child(default_btn);

        if show_modal1 {
            let mut modal1 = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_scope(FocusScope::TRAP);
            if modal1_retain_exit {
                modal1 = modal1.with_retain_on_exit();
            }
            if !empty_trap {
                modal1 = modal1
                    .with_child(
                        FocusNode::new(21, &log)
                            .with_bounds(20.0, 20.0)
                            .with_offset(50.0, 0.0)
                            .with_focus_policy(FocusPolicy::TabStop),
                    )
                    .with_child(
                        FocusNode::new(22, &log)
                            .with_bounds(20.0, 20.0)
                            .with_offset(80.0, 0.0)
                            .with_focus_policy(FocusPolicy::TabStop),
                    );
            }
            if show_modal2 {
                let modal2 = FocusNode::new(30, &log)
                    .with_hit_policy(HitPolicy::PASSTHROUGH)
                    .with_focus_scope(FocusScope::TRAP)
                    .with_child(
                        FocusNode::new(31, &log)
                            .with_bounds(20.0, 20.0)
                            .with_offset(120.0, 0.0)
                            .with_focus_policy(FocusPolicy::TabStop),
                    )
                    .with_child(
                        FocusNode::new(32, &log)
                            .with_bounds(20.0, 20.0)
                            .with_offset(150.0, 0.0)
                            .with_focus_policy(FocusPolicy::TabStop),
                    );
                modal1 = modal1.with_overlay(300, modal2);
            }
            root = root.with_overlay(200, modal1);
        }
        root
    };

    // 1. Two stacked modal traps (modal1 < modal2), logical == None -> Tab enters frontmost modal2!
    let (mut ui, env) = mount_and_layout(&build(true, true, true, false));
    let _ = ui.input(&tab_event(false), env);
    let _ = ui.input(&tab_event(false), env);
    let _ = ui.input(&tab_event(false), env);
    let _ = ui.input(&tab_event(true), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![
            (31, FocusReason::Keyboard),
            (32, FocusReason::Keyboard),
            (31, FocusReason::Keyboard),
            (32, FocusReason::Keyboard),
        ]
    );

    // 2. Close modal2; focus default_btn (10) outside modal1 -> pressing Tab jumps into modal1
    // and cycles strictly between 21 and 22 (never escaping to 10 or 90).
    update_and_sync(&mut ui, &build(true, false, true, false), env);
    let _ = ui.input(&primary_press(5.0, 5.0), env);
    log.lock().unwrap().clear();
    let _ = ui.input(&tab_event(false), env);
    let _ = ui.input(&tab_event(false), env);
    let _ = ui.input(&tab_event(false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![
            (21, FocusReason::Keyboard),
            (22, FocusReason::Keyboard),
            (21, FocusReason::Keyboard),
        ]
    );

    // 3. Omit modal1 while it retains on exit (Exiting phase) -> trap immediately deactivates!
    update_and_sync(&mut ui, &build(false, false, true, false), env);
    log.lock().unwrap().clear();
    let _ = ui.input(&tab_event(false), env);
    let _ = ui.input(&tab_event(false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(90, FocusReason::Keyboard), (10, FocusReason::Keyboard)]
    );

    // 4. Empty trap (no TabStops inside modal) traps Tab without escaping to default_btn (10)!
    let (mut empty_ui, env) = mount_and_layout(&build(true, false, false, true));
    log.lock().unwrap().clear();
    let _ = empty_ui.input(&tab_event(false), env);
    let _ = empty_ui.input(&tab_event(true), env);
    assert!(
        log.lock().unwrap().focus_changes.is_empty(),
        "empty trap must not allow Tab to escape behind modal"
    );
}

#[test]
fn focus_scope_restore_handles_modal_exiting_voluntary_blur_multistep_inline_nested_and_window_focus()
{
    let log = Arc::default();

    // --- Part A: Modal Dialog in Overlay (immediate restore on Exiting) + voluntary click-outside drop ---
    let build_modal = |open: bool, focus_on_build: bool, retain_exit: bool, scope: FocusScope| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_offset(0.0, 0.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let outside_btn = FocusNode::new(11, &log)
            .with_bounds(40.0, 20.0)
            .with_offset(60.0, 0.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(trigger)
            .with_child(outside_btn);
        if open {
            let ok_btn = FocusNode::new(21, &log)
                .with_bounds(40.0, 20.0)
                .with_offset(150.0, 0.0)
                .with_focus_policy(FocusPolicy::TabStop);
            let mut dialog = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_scope(scope)
                .with_child(ok_btn);
            if focus_on_build {
                dialog = dialog.with_on_build(|ctx| ctx.request_focus_within());
            }
            if retain_exit {
                dialog = dialog.with_retain_on_exit();
            }
            root = root.with_overlay(200, dialog);
        }
        root
    };

    // A1: Focus trigger (10) -> open modal (focuses 21) -> close modal (retained in Exiting) ->
    // trigger (10) restores IMMEDIATELY on Exiting without waiting for exit animation!
    let (mut ui, env) = mount_and_layout(&build_modal(false, false, true, FocusScope::MODAL));
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    log.lock().unwrap().clear();
    update_and_sync(
        &mut ui,
        &build_modal(true, true, true, FocusScope::MODAL),
        env,
    );
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(21, FocusReason::Programmatic)]
    );

    log.lock().unwrap().clear();
    // Omit modal -> enters Exiting (retained on exit), sync_input_state restores trigger (10) immediately!
    update_and_sync(
        &mut ui,
        &build_modal(false, false, true, FocusScope::MODAL),
        env,
    );
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // A2: Non-modal popover (FocusScope::RESTORE) + voluntary click on outside_btn (11) ->
    // drops restore entry so closing popover NEVER steals focus back to trigger (10)!
    let (mut ui, env) = mount_and_layout(&build_modal(false, false, false, FocusScope::RESTORE));
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    update_and_sync(
        &mut ui,
        &build_modal(true, true, false, FocusScope::RESTORE),
        env,
    );
    // Voluntarily click outside_btn (11) at (70, 10).
    let _ = ui.input(&primary_press(70.0, 10.0), env);
    log.lock().unwrap().clear();
    // Now close popover -> focus MUST remain on outside_btn (11), zero focus changes!
    update_and_sync(
        &mut ui,
        &build_modal(false, false, false, FocusScope::RESTORE),
        env,
    );
    assert!(log.lock().unwrap().focus_changes.is_empty());

    // A3: Opened when logical == None -> closing leaves focus None.
    let (mut ui, env) = mount_and_layout(&build_modal(true, true, false, FocusScope::MODAL));
    log.lock().unwrap().clear();
    update_and_sync(
        &mut ui,
        &build_modal(false, false, false, FocusScope::MODAL),
        env,
    );
    assert!(log.lock().unwrap().direct_keys().is_empty());

    // A4: Window focus lost & regained preserves restore_stack (both stay-open and close-while-unfocused).
    let (mut ui, env) = mount_and_layout(&build_modal(false, false, false, FocusScope::MODAL));
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    update_and_sync(
        &mut ui,
        &build_modal(true, true, false, FocusScope::MODAL),
        env,
    );
    let _ = ui.window_focus(false, env);
    let _ = ui.window_focus(true, env);
    log.lock().unwrap().clear();
    update_and_sync(
        &mut ui,
        &build_modal(false, false, false, FocusScope::MODAL),
        env,
    );
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // Close modal while window is unfocused -> regain focus restores trigger (10)!
    update_and_sync(
        &mut ui,
        &build_modal(true, true, false, FocusScope::MODAL),
        env,
    );
    let _ = ui.window_focus(false, env);
    ui.update(&build_modal(false, false, false, FocusScope::MODAL), env);
    let _ = ui.poll(env);
    log.lock().unwrap().clear();
    let _ = ui.window_focus(true, env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // --- Part B: Multi-step non-focusable Dialog preserves restore_stack across logical == None ---
    let build_multistep = |open: bool, has_step1: bool| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(trigger);
        if open {
            let mut dialog = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_policy(FocusPolicy::None)
                .with_focus_scope(FocusScope::MODAL)
                .with_on_build(|ctx| ctx.request_focus_within());
            if has_step1 {
                dialog = dialog.with_child(
                    FocusNode::new(21, &log)
                        .with_bounds(40.0, 20.0)
                        .with_focus_policy(FocusPolicy::TabStop),
                );
            }
            root = root.with_overlay(200, dialog);
        }
        root
    };
    let (mut ui, env) = mount_and_layout(&build_multistep(false, false));
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    update_and_sync(&mut ui, &build_multistep(true, true), env);
    // Remove step1 while non-focusable dialog stays open -> focus drops to None (must NOT restore 10 yet!).
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build_multistep(true, false), env);
    assert!(log.lock().unwrap().direct_keys().is_empty());
    // Now close dialog while logical == None -> STILL restores trigger (10)!
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build_multistep(false, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // --- Part C: Inline (non-portal) FocusScope::RESTORE under a Focusable Panel ---
    let build_inline = |drawer_open: bool| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut panel = FocusNode::new(2, &log)
            .with_bounds(200.0, 100.0)
            .with_focus_policy(FocusPolicy::Focusable)
            .with_child(trigger);
        if drawer_open {
            let drawer = FocusNode::new(20, &log)
                .with_focus_scope(FocusScope::RESTORE)
                .with_on_build(|ctx| ctx.request_focus_within())
                .with_child(
                    FocusNode::new(21, &log)
                        .with_bounds(40.0, 20.0)
                        .with_offset(60.0, 0.0)
                        .with_focus_policy(FocusPolicy::TabStop),
                );
            panel = panel.with_child(drawer);
        }
        FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(panel)
    };
    let (mut ui, env) = mount_and_layout(&build_inline(false));
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    update_and_sync(&mut ui, &build_inline(true), env);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build_inline(false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)],
        "closing inline restore scope must restore trigger (10), not focusable parent panel (2)"
    );

    // --- Part D: Nested Dialog + Select (separate close AND same-frame close) ---
    let build_nested = |dialog_open: bool, select_open: bool| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(trigger);
        if dialog_open {
            let mut select_trigger = FocusNode::new(21, &log)
                .with_bounds(40.0, 20.0)
                .with_offset(50.0, 0.0)
                .with_focus_policy(FocusPolicy::TabStop);
            if select_open {
                let select_popup = FocusNode::new(30, &log)
                    .with_hit_policy(HitPolicy::PASSTHROUGH)
                    .with_focus_scope(FocusScope::MODAL)
                    .with_on_build(|ctx| ctx.request_focus_within())
                    .with_child(
                        FocusNode::new(31, &log)
                            .with_bounds(40.0, 20.0)
                            .with_offset(100.0, 0.0)
                            .with_focus_policy(FocusPolicy::TabStop),
                    );
                select_trigger = select_trigger.with_overlay(300, select_popup);
            }
            let dialog = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_scope(FocusScope::MODAL)
                .with_on_build(|ctx| ctx.request_focus_within())
                .with_child(select_trigger);
            root = root.with_overlay(200, dialog);
        }
        root
    };

    // D1: Close Select alone -> restores SelectTrigger (21); then close Dialog -> restores Trigger (10).
    let (mut ui, env) = mount_and_layout(&build_nested(false, false));
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    update_and_sync(&mut ui, &build_nested(true, false), env);
    update_and_sync(&mut ui, &build_nested(true, true), env);
    assert_eq!(
        log.lock().unwrap().direct_keys().last(),
        Some(&(31, FocusReason::Programmatic))
    );

    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build_nested(true, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(21, FocusReason::Programmatic)]
    );

    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build_nested(false, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // D2: Close BOTH Dialog and Select in the SAME frame -> unwinds both and restores Trigger (10)!
    update_and_sync(&mut ui, &build_nested(true, false), env);
    update_and_sync(&mut ui, &build_nested(true, true), env);
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build_nested(false, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );
}

#[test]
fn disabling_restore_focus_dynamically_drops_entry_without_restoring() {
    let log = Arc::default();

    let build = |open: bool, has_child: bool, restore_enabled: bool| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(trigger);
        if open {
            let mut scope_node = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_scope(FocusScope::new(false, restore_enabled))
                .with_on_build(|ctx| ctx.request_focus_within());
            if has_child {
                scope_node = scope_node.with_child(
                    FocusNode::new(21, &log)
                        .with_bounds(40.0, 20.0)
                        .with_focus_policy(FocusPolicy::TabStop),
                );
            }
            root = root.with_overlay(200, scope_node);
        }
        root
    };

    let (mut ui, env) = mount_and_layout(&build(false, false, true));
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    update_and_sync(&mut ui, &build(true, true, true), env);

    // Disable restore_focus while removing focused child in the same update -> must NOT restore 10!
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(true, false, false), env);
    assert!(log.lock().unwrap().direct_keys().is_empty());

    // Closing the scope afterwards also must NOT restore 10.
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(false, false, false), env);
    assert!(log.lock().unwrap().direct_keys().is_empty());
}

#[test]
fn window_event_focus_preserves_restore_stack_in_windowed_ui() {
    let event_loop = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&event_loop);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let log = Arc::default();

    let build_win = |dialog_open: bool| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut content = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(trigger);
        if dialog_open {
            let dialog = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_scope(FocusScope::MODAL)
                .with_on_build(|ctx| ctx.request_focus_within())
                .with_child(
                    FocusNode::new(21, &log)
                        .with_bounds(40.0, 20.0)
                        .with_focus_policy(FocusPolicy::TabStop),
                );
            content = content.with_overlay(200, dialog);
        }
        Window::new(content).with_config(WindowConfig {
            inner_size: Some(Apply::Init([200, 200].into())),
            ..WindowConfig::default()
        })
    };

    ui.try_update(&build_win(false), now, &mut open).unwrap();
    let wid = ui.window_ids()[0];
    let _ = ui.poll_window(wid, now);
    assert!(ui.layout_window(wid, now));
    let _ = ui.input_window(wid, &primary_press(10.0, 10.0), now);

    ui.try_update(&build_win(true), now, &mut open).unwrap();
    let _ = ui.poll_window(wid, now);
    assert!(ui.layout_window(wid, now));
    let _ = ui.sync_input_state_window(wid, now);

    // Lose and regain OS window focus while modal is open.
    assert!(ui.window_event(wid, &WindowEvent::Focus(false)).is_some());
    assert!(ui.window_event(wid, &WindowEvent::Focus(true)).is_some());

    // Close modal -> restores trigger (10).
    log.lock().unwrap().clear();
    ui.try_update(&build_win(false), now, &mut open).unwrap();
    let _ = ui.poll_window(wid, now);
    assert!(ui.layout_window(wid, now));
    let _ = ui.sync_input_state_window(wid, now);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );
}

#[test]
fn pop_restore_target_unwinds_dead_outer_scope_past_empty_inner_return_path() {
    let log = Arc::default();

    // Trigger (10) -> non-focusable Dialog (20, MODAL) focuses Step1 (21)
    // -> Step1 disappears (logical == None, Dialog remains on restore_stack with [root, 10])
    // -> Select (30, MODAL) opens inside Dialog (pushed with empty return_path [])
    // -> BOTH Dialog and Select close in the same frame -> must unwind past Select and restore Trigger (10)!
    let build = |dialog_open: bool, has_step1: bool, select_open: bool| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(trigger);
        if dialog_open {
            let mut dialog = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_policy(FocusPolicy::None)
                .with_focus_scope(FocusScope::MODAL)
                .with_on_build(|ctx| ctx.request_focus_within());
            if has_step1 {
                dialog = dialog.with_child(
                    FocusNode::new(21, &log)
                        .with_bounds(40.0, 20.0)
                        .with_focus_policy(FocusPolicy::TabStop),
                );
            }
            if select_open {
                let select = FocusNode::new(30, &log)
                    .with_hit_policy(HitPolicy::PASSTHROUGH)
                    .with_focus_policy(FocusPolicy::None)
                    .with_focus_scope(FocusScope::MODAL)
                    .with_on_build(|ctx| ctx.request_focus_within())
                    .with_child(
                        FocusNode::new(31, &log)
                            .with_bounds(40.0, 20.0)
                            .with_offset(80.0, 0.0)
                            .with_focus_policy(FocusPolicy::TabStop),
                    );
                dialog = dialog.with_overlay(300, select);
            }
            root = root.with_overlay(200, dialog);
        }
        root
    };

    let (mut ui, env) = mount_and_layout(&build(false, false, false));
    // 1. Focus trigger (10).
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    // 2. Open Dialog with Step1 (21) -> restore_stack = [{20, [1, 10]}].
    update_and_sync(&mut ui, &build(true, true, false), env);
    // 3. Remove Step1 -> logical == None, Dialog (20) preserved on restore_stack.
    update_and_sync(&mut ui, &build(true, false, false), env);
    // 4. Open Select (30) while logical == None -> restore_stack = [{20, [1, 10]}, {30, []}].
    update_and_sync(&mut ui, &build(true, false, true), env);
    assert_eq!(
        log.lock().unwrap().direct_keys().last(),
        Some(&(31, FocusReason::Programmatic))
    );

    // 5. Close BOTH Dialog and Select in the SAME frame -> must unwind Select([]) AND Dialog([1, 10]) -> restore 10!
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(false, false, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );

    // 6. Repeat where Select's focused child (31) also vanished beforehand (so logical == None when both close):
    // must STILL unwind both immediately with no stranded entry!
    let build_empty_select = |dialog_open: bool, has_step1: bool, select_open: bool, has_opt: bool| {
        let trigger = FocusNode::new(10, &log)
            .with_bounds(40.0, 20.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut root = FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(trigger);
        if dialog_open {
            let mut dialog = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_policy(FocusPolicy::None)
                .with_focus_scope(FocusScope::MODAL)
                .with_on_build(|ctx| ctx.request_focus_within());
            if has_step1 {
                dialog = dialog.with_child(
                    FocusNode::new(21, &log)
                        .with_bounds(40.0, 20.0)
                        .with_focus_policy(FocusPolicy::TabStop),
                );
            }
            if select_open {
                let mut select = FocusNode::new(30, &log)
                    .with_hit_policy(HitPolicy::PASSTHROUGH)
                    .with_focus_policy(FocusPolicy::None)
                    .with_focus_scope(FocusScope::MODAL)
                    .with_on_build(|ctx| ctx.request_focus_within());
                if has_opt {
                    select = select.with_child(
                        FocusNode::new(31, &log)
                            .with_bounds(40.0, 20.0)
                            .with_offset(80.0, 0.0)
                            .with_focus_policy(FocusPolicy::TabStop),
                    );
                }
                dialog = dialog.with_overlay(300, select);
            }
            root = root.with_overlay(200, dialog);
        }
        root
    };
    update_and_sync(&mut ui, &build_empty_select(true, true, false, false), env);
    update_and_sync(&mut ui, &build_empty_select(true, false, false, false), env);
    update_and_sync(&mut ui, &build_empty_select(true, false, true, true), env);
    update_and_sync(&mut ui, &build_empty_select(true, false, true, false), env);
    log.lock().unwrap().clear();
    update_and_sync(
        &mut ui,
        &build_empty_select(false, false, false, false),
        env,
    );
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );
}

#[test]
fn same_frame_close_of_nested_inline_middle_and_inner_restores_inside_live_outer_scope() {
    let log = Arc::default();

    // Panel (2, Focusable) -> [OutsideTrigger (10), Outer (20, RESTORE, FocusPolicy::None) ->
    //   [BtnA (21), Middle (30, RESTORE) -> [BtnB (31), Inner (40, RESTORE) -> [BtnC (41)]]]]
    let build = |outer_open: bool, middle_open: bool, inner_open: bool| {
        let outside_trigger = FocusNode::new(10, &log)
            .with_bounds(30.0, 20.0)
            .with_offset(0.0, 0.0)
            .with_focus_policy(FocusPolicy::TabStop);
        let mut panel = FocusNode::new(2, &log)
            .with_bounds(300.0, 100.0)
            .with_focus_policy(FocusPolicy::Focusable)
            .with_child(outside_trigger);
        if outer_open {
            let btn_a = FocusNode::new(21, &log)
                .with_bounds(30.0, 20.0)
                .with_offset(40.0, 0.0)
                .with_focus_policy(FocusPolicy::TabStop);
            let mut outer = FocusNode::new(20, &log)
                .with_hit_policy(HitPolicy::PASSTHROUGH)
                .with_focus_policy(FocusPolicy::None)
                .with_focus_scope(FocusScope::RESTORE)
                .with_on_build(|ctx| ctx.request_focus_within())
                .with_child(btn_a);
            if middle_open {
                let btn_b = FocusNode::new(31, &log)
                    .with_bounds(30.0, 20.0)
                    .with_offset(80.0, 0.0)
                    .with_focus_policy(FocusPolicy::TabStop);
                let mut middle = FocusNode::new(30, &log)
                    .with_hit_policy(HitPolicy::PASSTHROUGH)
                    .with_focus_policy(FocusPolicy::None)
                    .with_focus_scope(FocusScope::RESTORE)
                    .with_on_build(|ctx| ctx.request_focus_within())
                    .with_child(btn_b);
                if inner_open {
                    let btn_c = FocusNode::new(41, &log)
                        .with_bounds(30.0, 20.0)
                        .with_offset(120.0, 0.0)
                        .with_focus_policy(FocusPolicy::TabStop);
                    let inner = FocusNode::new(40, &log)
                        .with_hit_policy(HitPolicy::PASSTHROUGH)
                        .with_focus_policy(FocusPolicy::None)
                        .with_focus_scope(FocusScope::RESTORE)
                        .with_on_build(|ctx| ctx.request_focus_within())
                        .with_child(btn_c);
                    middle = middle.with_child(inner);
                }
                outer = outer.with_child(middle);
            }
            panel = panel.with_child(outer);
        }
        FocusNode::new(1, &log)
            .with_hit_policy(HitPolicy::PASSTHROUGH)
            .with_child(panel)
    };

    let (mut ui, env) = mount_and_layout(&build(false, false, false));
    // Focus outside_trigger (10) -> open Outer (focuses BtnA=21) -> open Middle (focuses BtnB=31) -> open Inner (focuses BtnC=41).
    let _ = ui.input(&primary_press(10.0, 10.0), env);
    update_and_sync(&mut ui, &build(true, false, false), env);
    update_and_sync(&mut ui, &build(true, true, false), env);
    update_and_sync(&mut ui, &build(true, true, true), env);
    assert_eq!(
        log.lock().unwrap().direct_keys().last(),
        Some(&(41, FocusReason::Programmatic))
    );

    // Close BOTH Middle (30) and Inner (40) in the same frame while Outer (20) stays live:
    // must unwind both dead scopes and restore BtnA (21) inside Outer (NOT escape to Panel=2!).
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(true, false, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(21, FocusReason::Programmatic)]
    );

    // Outer (20) must still be on restore_stack: closing Outer now restores outside_trigger (10)!
    log.lock().unwrap().clear();
    update_and_sync(&mut ui, &build(false, false, false), env);
    assert_eq!(
        log.lock().unwrap().direct_keys(),
        vec![(10, FocusReason::Programmatic)]
    );
}
