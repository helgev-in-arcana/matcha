use std::path::Path;
use std::sync::Mutex;

use matcha_better_tree::StandaloneUi;
use matcha_better_tree::context::Context;
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    DeviceEvent, Dirty, MeasureChildren, TreeContext, View, Widget, WidgetInput, WidgetRender,
};
use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
use matcha_window::event::device_event::{
    Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState, Location,
    Modifiers, MouseInput,
};

use crate::model::{GenericFamily, TextEngine};

pub(crate) fn setup_ui<V: View>(view: &V, bounds: Bounds) -> (StandaloneUi, FrameEnv) {
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(bounds, env);
    let _ = ui.sync_input_state(env);
    (ui, env)
}

pub(crate) fn test_ui() -> StandaloneUi {
    let mut ui = StandaloneUi::new();
    let font_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
    let engine = if let Ok(bytes) = std::fs::read(&font_path) {
        let engine = TextEngine::empty();
        let count = engine.register_font_bytes(bytes);
        assert!(count > 0);
        assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
        engine
    } else {
        TextEngine::new()
    };
    ui.resources_mut().insert_resource(engine);
    ui
}

pub(crate) fn run_layout_and_render(view: &impl View, bounds: Bounds) -> render_interface::Scene {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([bounds.x, bounds.y]);
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(bounds, env);
    ui.render(env).expect("render succeeds")
}

pub(crate) fn key_event(logical_key: Key, state: ElementState, mods: Modifiers) -> DeviceEvent {
    let mut snapshot = KeyboardState::new();
    snapshot.modifiers_changed(mods);
    DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
        physical_key: Code::Unidentified,
        logical_key,
        text: None,
        location: Location::Standard,
        state,
        repeat: false,
        snapshot,
    }))
}

pub(crate) fn move_mouse(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    env: FrameEnv,
) {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: pos }),
        }))
        .expect("move");
    let _ = ui.input(&ev, env);
}

pub(crate) fn press_mouse(device: &mut DeviceEventState, ui: &mut StandaloneUi, env: FrameEnv) {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            }),
        }))
        .expect("press");
    let _ = ui.input(&ev, env);
}

pub(crate) fn release_mouse(device: &mut DeviceEventState, ui: &mut StandaloneUi, env: FrameEnv) {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            }),
        }))
        .expect("release");
    let _ = ui.input(&ev, env);
}

pub(crate) fn click_at(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    env: FrameEnv,
) {
    move_mouse(device, ui, pos, env);
    press_mouse(device, ui, env);
    release_mouse(device, ui, env);
}

pub(crate) fn run_with_context(f: impl FnOnce(&mut Context<'_>) + utils::MaybeSendSync + 'static) {
    with_tree_context(&mut StandaloneUi::new(), move |mut ctx| {
        f(&mut ctx.context())
    });
}

pub(crate) fn with_tree_context(
    ui: &mut StandaloneUi,
    f: impl FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static,
) {
    let probe = Probe(Mutex::new(Some(f)));
    ui.update(&probe, FrameEnv::default());
    assert!(
        probe.0.into_inner().expect("probe lock").is_none(),
        "probe must run"
    );
}

struct Probe<F>(Mutex<Option<F>>);

impl<F: FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static> View for Probe<F> {
    type W = Self;
    type ChildData = ();

    fn apply(&self, _: Option<Box<Self>>, ctx: TreeContext<'_>) -> (Box<Self>, Dirty) {
        let callback = self
            .0
            .lock()
            .expect("probe lock")
            .take()
            .expect("run probe once");
        callback(ctx);
        (Box::new(Probe(Mutex::new(None))), Dirty::empty())
    }
}

impl<F: FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static> Widget for Probe<F> {
    type V = Self;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }
}

impl<F: FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static> WidgetInput for Probe<F> {}

impl<F: FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static> WidgetRender for Probe<F> {}
