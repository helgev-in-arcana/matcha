mod box_leaf;
mod measure;

pub(crate) use box_leaf::BoxLeaf;
pub(crate) use measure::{FixedLeaf, MeasureLog, MeasureProbe, ProbeState, ResizableLeaf};

use std::path::Path;
use std::sync::{Arc, Mutex};

use matcha_better_tree::StandaloneUi;
use matcha_better_tree::context::Context;
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    DeviceEvent, Dirty, Draw, InputEffect, MeasureChildren, Paint, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
};
use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
use matcha_window::event::device_event::{
    Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState, Location,
    Modifiers, MouseInput,
};

use nalgebra::Matrix4;
use render_interface::{
    MeshDescriptor, MeshSource, Scene, TextureDescriptor, TextureExtent, TextureSource,
};

use crate::model::{GenericFamily, TextEngine};

pub(crate) fn pointer_ray(position: [f32; 2]) -> matcha_better_tree::widget::MouseRay {
    let mut ray = matcha_better_tree::widget::MouseRay::from_screen(position);
    ray.origin.z = -10000.;
    ray.max_t = 20000.;
    ray
}

pub(crate) fn setup_ui<V: View>(view: &V, bounds: Bounds) -> (StandaloneUi, FrameEnv) {
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(bounds, env);
    let _ = ui.sync_input_state(env);
    (ui, env)
}

pub(crate) fn load_noto_sans_jp_bytes() -> Option<Arc<[u8]>> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
    std::fs::read(&path).ok().map(Arc::from)
}

pub(crate) fn test_engine() -> TextEngine {
    if let Some(bytes) = load_noto_sans_jp_bytes() {
        let engine = TextEngine::empty();
        let faces = engine.register_font_bytes(bytes);
        assert!(
            faces >= 1,
            "expected NotoSansJP-VF.ttf to register >= 1 face"
        );
        assert!(
            engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"),
            "expected Noto Sans JP family to be registered"
        );
        engine
    } else {
        TextEngine::new()
    }
}

pub(crate) fn test_ui() -> StandaloneUi {
    let mut ui = StandaloneUi::new();
    ui.resources_mut().insert_resource(test_engine());
    ui
}

pub(crate) fn setup_with_font(view: &impl View, bounds: Bounds) -> (StandaloneUi, FrameEnv) {
    let env = FrameEnv::default();
    let mut ui = test_ui();
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(bounds, env);
    (ui, env)
}

pub(crate) fn setup_text_input(view: &impl View, bounds: Bounds) -> (StandaloneUi, FrameEnv) {
    let (mut ui, env) = setup_with_font(view, bounds);
    let _ = ui.sync_input_state(env);
    (ui, env)
}

pub(crate) fn run_layout_and_render(view: &impl View, bounds: Bounds) -> render_interface::Scene {
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([bounds.x, bounds.y]);
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(bounds, env);
    ui.render(env).expect("render succeeds")
}

pub(crate) fn measure_and_render(
    child: impl View,
    constraints: Constraints,
    bounds: Bounds,
) -> (Measured, Scene) {
    let probe = MeasureProbe::new(child, constraints);
    let scene = run_layout_and_render(&probe, bounds);
    (probe.measured(), scene)
}

/// Encode the test leaf's key in the texture width so the scene records paint order.
pub(crate) fn probe_draw(key: u64) -> Draw {
    let tag = u32::try_from(key).expect("small test key").max(1);
    let mut draw = Draw::default();
    draw.color.push(Paint {
        mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
        texture: TextureSource::new(
            TextureDescriptor::fixed([tag, 1], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        ),
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        render_mode: Default::default(),
        reads_backdrop: false,
    });
    draw
}

pub(crate) fn object_xy(scene: &Scene, index: usize) -> (f32, f32, u64) {
    let obj = &scene.phases[0].objects[index];
    let TextureExtent::Fixed([tag, _]) = scene
        .resources
        .texture(obj.texture)
        .expect("texture registered in scene")
        .descriptor()
        .size
    else {
        panic!("expected fixed texture extent");
    };
    (obj.transform[(0, 3)], obj.transform[(1, 3)], u64::from(tag))
}

pub(crate) fn opaque_object_xy(scene: &Scene, index: usize) -> (f32, f32, u64) {
    assert!((scene.phases[0].objects[index].opacity - 1.0).abs() < 1e-6);
    object_xy(scene, index)
}

pub(crate) fn scene_textures(scene: &render_interface::Scene) -> Vec<render_interface::TextureId> {
    scene
        .phases
        .iter()
        .flat_map(|p| p.objects.iter().map(|o| o.texture))
        .collect()
}

pub(crate) fn first_phase_textures(
    scene: &render_interface::Scene,
) -> Vec<render_interface::TextureId> {
    scene.phases[0].objects.iter().map(|o| o.texture).collect()
}

pub(crate) fn plain_key_event(logical_key: Key, state: ElementState) -> DeviceEvent {
    key_event(logical_key, state, Modifiers::empty())
}

pub(crate) fn key_event(logical_key: Key, state: ElementState, mods: Modifiers) -> DeviceEvent {
    key_event_with_repeat(logical_key, state, false, mods)
}

pub(crate) fn key_event_with_repeat(
    logical_key: Key,
    state: ElementState,
    repeat: bool,
    modifiers: Modifiers,
) -> DeviceEvent {
    let mut snapshot = KeyboardState::new();
    snapshot.modifiers_changed(modifiers);
    DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
        physical_key: Code::Unidentified,
        logical_key,
        text: None,
        location: Location::Standard,
        state,
        repeat,
        snapshot,
    }))
}

pub(crate) fn tap_key(
    ui: &mut StandaloneUi,
    logical_key: Key,
    modifiers: Modifiers,
    env: FrameEnv,
) -> InputEffect {
    let down = key_event(logical_key.clone(), ElementState::Pressed(1), modifiers);
    let eff = ui.input(&down, env);
    let up = key_event(logical_key, ElementState::Released(1), modifiers);
    let _ = ui.input(&up, env);
    eff
}

pub(crate) fn press_key(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    code: Code,
    logical_key: Key,
    env: FrameEnv,
) -> InputEffect {
    press_key_with_text(device, ui, code, logical_key, None, env)
}

pub(crate) fn press_key_with_text(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    code: Code,
    logical_key: Key,
    text: Option<&str>,
    env: FrameEnv,
) -> InputEffect {
    let ev = process_key(device, code, logical_key, ElementState::Pressed(0), text);
    ui.input(&ev, env)
}

pub(crate) fn device_key_event(
    device: &mut DeviceEventState,
    code: Code,
    logical_key: Key,
    state: ElementState,
) -> DeviceEvent {
    process_key(device, code, logical_key, state, None)
}

fn process_key(
    device: &mut DeviceEventState,
    code: Code,
    logical_key: Key,
    state: ElementState,
    text: Option<&str>,
) -> DeviceEvent {
    device
        .process(DeviceEvent::stateless(DeviceEventData::Keyboard(
            KeyInput {
                physical_key: code,
                logical_key,
                text: text.map(str::to_owned),
                location: Location::Standard,
                state,
                repeat: false,
                snapshot: KeyboardState::default(),
            },
        )))
        .expect("keyboard event")
}

pub(crate) fn mouse_event(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    sub: MouseInput,
    env: FrameEnv,
) -> InputEffect {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(sub),
        }))
        .expect("mouse event");
    ui.input(&ev, env)
}

pub(crate) fn move_mouse(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    env: FrameEnv,
) {
    let _ = mouse_event(device, ui, MouseInput::Moved { position: pos }, env);
}

fn left_button(state: ElementState) -> MouseInput {
    MouseInput::ButtonInput {
        state,
        button: PhysicalMouseButton::Left,
    }
}

pub(crate) fn press_mouse(device: &mut DeviceEventState, ui: &mut StandaloneUi, env: FrameEnv) {
    let _ = mouse_event(device, ui, left_button(ElementState::Pressed(0)), env);
}

pub(crate) fn release_mouse(device: &mut DeviceEventState, ui: &mut StandaloneUi, env: FrameEnv) {
    let _ = mouse_event(device, ui, left_button(ElementState::Released(0)), env);
}

pub(crate) fn click_at(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    env: FrameEnv,
) {
    let _ = click_effect(device, ui, pos, env);
}

/// Dispatch the complete click and return the effect of releasing the button.
pub(crate) fn click_effect(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    env: FrameEnv,
) -> InputEffect {
    move_mouse(device, ui, pos, env);
    press_mouse(device, ui, env);
    mouse_event(device, ui, left_button(ElementState::Released(0)), env)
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
