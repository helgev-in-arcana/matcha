//! Public integration tests for `TextInput`, `TextState`, and `TextSelection` in
//! `matcha_better_tree_widgets`, covering reentrancy, value synchronization modes,
//! IME lifecycle, single-line & multiline editing, outer `ScrollView` handoff,
//! pointer/keyboard/Tab/read-only/disabled semantics, caret blinking, `PlainRenderer`
//! (Atlas & Dedicated), and `ComponentView` + `EventSenderExt` + `prelude::*` E2E.

use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use {
    gpu_utils::gpu::{Gpu, GpuDescriptor},
    matcha_better_tree::app::App,
    matcha_better_tree::component::{Component, ComponentView, EventSender},
    matcha_better_tree::window::Window,
    matcha_window::adapter::Adapter,
    matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy},
};

use matcha_better_tree::StandaloneUi;
use matcha_better_tree::context::Context;
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusReason, InputEffect, LayoutEffect,
    MeasureChildren, NextPoll, Presence, Propagation, TreeContext, View, Widget,
};
use matcha_better_tree_widgets::model::TextEngine;
use matcha_better_tree_widgets::prelude::*;
use matcha_window::event::device_event::mouse_input::{PhysicalMouseButton, ScrollDelta};
use matcha_window::event::device_event::{
    Code, DeviceEventData, DeviceEventState, ElementState, ImeEvent, Key, KeyInput, KeyboardState,
    Location, Modifiers, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use plain_renderer::{PlacementMode, PlainRenderer, PlainTarget};
use render_interface::TextureRegion;

fn engine_with_noto_sans_jp() -> TextEngine {
    let font_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
    if let Ok(bytes) = std::fs::read(&font_path) {
        let engine = TextEngine::empty();
        let faces = engine.register_font_bytes(Arc::<[u8]>::from(bytes));
        assert!(faces >= 1, "NotoSansJP-VF.ttf must register at least 1 face");
        assert!(
            engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"),
            "Noto Sans JP must bind to GenericFamily::SansSerif"
        );
        engine
    } else {
        TextEngine::new()
    }
}

fn setup_ui<V: View>(view: &V, bounds: Bounds, env: FrameEnv) -> StandaloneUi {
    let mut ui = StandaloneUi::new();
    ui.resources_mut()
        .insert_resource(engine_with_noto_sans_jp());
    ui.update(view, env);
    let _ = ui.poll(env);
    ui.layout(bounds, env);
    let _ = ui.sync_input_state(env);
    ui
}

fn primary_mod() -> Modifiers {
    if cfg!(target_os = "macos") {
        Modifiers::META
    } else {
        Modifiers::CONTROL
    }
}

fn key_event(
    code: Code,
    logical_key: Key,
    text: Option<&str>,
    mods: Modifiers,
    state: ElementState,
) -> DeviceEvent {
    let mut device = DeviceEventState::default();
    if !mods.is_empty() {
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            mods,
        )));
    }
    device
        .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: code,
            logical_key,
            text: text.map(str::to_owned),
            location: Location::Standard,
            state,
            repeat: false,
            snapshot: KeyboardState::new(),
        })))
        .expect("keyboard event")
}

fn key_press(code: Code, logical_key: Key, text: Option<&str>, mods: Modifiers) -> DeviceEvent {
    key_event(code, logical_key, text, mods, ElementState::Pressed(0))
}

fn ascii_to_code(ch: char) -> Code {
    match ch.to_ascii_lowercase() {
        'a' => Code::KeyA,
        'b' => Code::KeyB,
        'c' => Code::KeyC,
        'd' => Code::KeyD,
        'e' => Code::KeyE,
        'f' => Code::KeyF,
        'g' => Code::KeyG,
        'h' => Code::KeyH,
        'i' => Code::KeyI,
        'j' => Code::KeyJ,
        'k' => Code::KeyK,
        'l' => Code::KeyL,
        'm' => Code::KeyM,
        'n' => Code::KeyN,
        'o' => Code::KeyO,
        'p' => Code::KeyP,
        'q' => Code::KeyQ,
        'r' => Code::KeyR,
        's' => Code::KeyS,
        't' => Code::KeyT,
        'u' => Code::KeyU,
        'v' => Code::KeyV,
        'w' => Code::KeyW,
        'x' => Code::KeyX,
        'y' => Code::KeyY,
        'z' => Code::KeyZ,
        '0' => Code::Digit0,
        '1' => Code::Digit1,
        '2' => Code::Digit2,
        '3' => Code::Digit3,
        '4' => Code::Digit4,
        '5' => Code::Digit5,
        '6' => Code::Digit6,
        '7' => Code::Digit7,
        '8' => Code::Digit8,
        '9' => Code::Digit9,
        ' ' => Code::Space,
        _ => Code::Digit1,
    }
}

fn type_ascii(ui: &mut StandaloneUi, s: &str, env: FrameEnv) -> InputEffect {
    let mut last = InputEffect::default();
    for ch in s.chars() {
        let text = ch.to_string();
        let ev = key_press(
            ascii_to_code(ch),
            Key::Character(text.clone()),
            Some(&text),
            Modifiers::empty(),
        );
        last = ui.input(&ev, env);
    }
    last
}

fn move_mouse(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    env: FrameEnv,
) -> InputEffect {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: pos }),
        }))
        .expect("mouse move");
    ui.input(&ev, env)
}

fn press_mouse(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    button: PhysicalMouseButton,
    env: FrameEnv,
) -> InputEffect {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button,
            }),
        }))
        .expect("mouse press");
    ui.input(&ev, env)
}

fn release_mouse(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    button: PhysicalMouseButton,
    env: FrameEnv,
) -> InputEffect {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button,
            }),
        }))
        .expect("mouse release");
    ui.input(&ev, env)
}

fn dispatch_wheel(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    delta: ScrollDelta,
    env: FrameEnv,
) -> InputEffect {
    let _ = move_mouse(device, ui, pos, env);
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw { delta }),
        }))
        .expect("wheel event");
    ui.input(&ev, env)
}

fn click_with_count(
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    count: u32,
    env: FrameEnv,
) -> InputEffect {
    let press = DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Click {
            click_state: ElementState::Pressed(count),
            button: MouseLogicalButton::Primary,
        }),
    })
    .transform(Matrix4::new_translation(&Vector3::new(-pos[0], -pos[1], 0.0)));
    let eff = ui.input(&press, env);

    let release = DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Click {
            click_state: ElementState::Released(count),
            button: MouseLogicalButton::Primary,
        }),
    })
    .transform(Matrix4::new_translation(&Vector3::new(-pos[0], -pos[1], 0.0)));
    let _ = ui.input(&release, env);
    eff
}

fn create_noop_device_and_queue() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions { enable: true },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    futures::executor::block_on(async {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .expect("noop wgpu adapter");
        adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("noop wgpu device")
    })
}

/// Counting wrapper that records how many times its child subtree runs `layout`.
struct LayoutCounter<V: View> {
    layouts: Arc<AtomicUsize>,
    child: V,
}

impl<V: View> View for LayoutCounter<V> {
    type W = LayoutCounterWidget<V>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            widget.layouts = Arc::clone(&self.layouts);
            (widget, Dirty::empty())
        } else {
            (
                Box::new(LayoutCounterWidget::<V> {
                    layouts: Arc::clone(&self.layouts),
                    _marker: std::marker::PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

struct LayoutCounterWidget<V: View> {
    layouts: Arc<AtomicUsize>,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for LayoutCounterWidget<V> {
    type V = LayoutCounter<V>;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut out = Measured::default();
        children.for_each(|_, mut child| {
            out = child.measure(constraints, ctx);
        });
        out
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        self.layouts.fetch_add(1, Ordering::Relaxed);
        children.for_each(|_, mut child| {
            let _ = child.measure(Constraints::from_max_bounds(bounds), ctx);
            child.layout(
                Position {
                    bounds,
                    affine: Matrix4::identity(),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

#[test]
fn shared_state_reentrancy_in_on_change_and_on_submit_never_deadlocks_and_stays_consistent() {
    let env = FrameEnv::default();
    let state = TextState::new();
    let submitted = Arc::new(Mutex::new(Vec::<(String, TextSelection)>::new()));
    let observed_sel = Arc::new(Mutex::new(Vec::<TextSelection>::new()));

    // Digit-and-uppercase sanitizer inside `on_change` + clear-on-submit inside `on_submit`.
    let s_change = state.clone();
    let sel_log = Arc::clone(&observed_sel);
    let s_submit = state.clone();
    let sub_log = Arc::clone(&submitted);

    let view = TextInput::with_state(state.clone())
        .auto_focus(true)
        .on_change(move |raw| {
            // Reentrant read of both text & selection plus reentrant `set_text` must NOT deadlock.
            assert_eq!(s_change.text(), raw);
            sel_log.lock().expect("sel lock").push(s_change.selection());
            let sanitized: String = raw
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_uppercase())
                .collect();
            s_change.set_text(sanitized);
        })
        .on_submit(move |val| {
            let cur = s_submit.text();
            let sel = s_submit.selection();
            assert_eq!(cur, val);
            sub_log.lock().expect("sub lock").push((val, sel));
            s_submit.clear();
        });

    let mut ui = setup_ui(&view, Bounds::xy(240.0, 32.0), env);

    // Type mixed lowercase, symbols, and digits without polling between characters.
    let _ = type_ascii(&mut ui, "a!b2", env);
    assert_eq!(state.text(), "AB2");
    assert_eq!(observed_sel.lock().expect("sel lock").len(), 4);

    // Next update & poll keep buffer and TextState consistent.
    ui.update(&view, env);
    let _ = ui.poll(env);
    assert_eq!(state.text(), "AB2");

    // Press Enter -> `on_submit` sees sanitized "AB2" and calls `state.clear()`.
    let enter = key_press(
        Code::Enter,
        Key::Named(NamedKey::Enter),
        Some("\n"),
        Modifiers::empty(),
    );
    let eff = ui.input(&enter, env);
    assert_eq!(eff.propagation, Propagation::Stop);
    assert!(
        eff.dirty.contains(Dirty::LAYOUT | Dirty::RENDER),
        "reentrant state.clear() inside on_submit should dirty LAYOUT | RENDER"
    );
    assert_eq!(state.text(), "");
    assert_eq!(state.selection(), TextSelection::collapsed(0));
    assert_eq!(
        *submitted.lock().expect("sub lock"),
        vec![("AB2".to_owned(), TextSelection::collapsed(3))]
    );

    // Next poll/update + subsequent typing operates on the cleared buffer (not stale "AB2").
    let _ = ui.poll(env);
    let _ = type_ascii(&mut ui, "z", env);
    assert_eq!(state.text(), "Z");
}

#[test]
fn always_value_echo_preserves_selection_caret_and_preedit_while_diff_updates_and_clamps() {
    let env = FrameEnv::default();
    let changes = Arc::new(Mutex::new(Vec::<String>::new()));

    let make_view = |val: &str| {
        let c = Arc::clone(&changes);
        TextInput::new("")
            .value(val)
            .auto_focus(true)
            .on_change(move |s| c.lock().expect("changes lock").push(s))
    };

    let view0 = make_view("hello");
    let mut ui = setup_ui(&view0, Bounds::xy(220.0, 32.0), env);

    // Move left twice and select two chars ("ll" -> bytes 2..4, focus at 2, anchor at 4? Wait:
    // caret starts at 5: Left -> 4, Shift+Left x2 -> selection anchor=4, focus=2, range=2..4).
    let left = key_press(
        Code::ArrowLeft,
        Key::Named(NamedKey::ArrowLeft),
        None,
        Modifiers::empty(),
    );
    let shift_left = key_press(
        Code::ArrowLeft,
        Key::Named(NamedKey::ArrowLeft),
        None,
        Modifiers::SHIFT,
    );
    let _ = ui.input(&left, env);
    let _ = ui.input(&shift_left, env);
    let _ = ui.input(&shift_left, env);

    // Echo update with identical `.value("hello")` MUST preserve selection (2..4) and caret!
    ui.update(&make_view("hello"), env);
    let _ = type_ascii(&mut ui, "X", env);
    assert_eq!(
        changes.lock().expect("changes lock").last().map(String::as_str),
        Some("heXo"),
        "echo update must preserve selection so typing 'X' replaces only 'll'"
    );

    // Echo the new controlled value "heXo" -> caret stays at byte 3 ("heX|o").
    ui.update(&make_view("heXo"), env);

    // Start IME preedit at byte 3, then send an echo update with same value "heXo".
    let preedit = DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
        text: "にほん".to_owned(),
        cursor: Some((0, 6)),
    }));
    let _ = ui.input(&preedit, env);
    ui.layout(Bounds::xy(220.0, 32.0), env);
    let scene_before_echo = ui.render(env).expect("render preedit");
    assert!(
        scene_before_echo.phases[0].objects.len() >= 2,
        "preedit should render clause highlight + text"
    );

    // Same `.value("heXo")` must NOT clobber active IME preedit!
    ui.update(&make_view("heXo"), env);
    ui.layout(Bounds::xy(220.0, 32.0), env);
    let scene_after_echo = ui.render(env).expect("render after echo");
    assert_eq!(
        scene_after_echo.phases[0].objects.len(),
        scene_before_echo.phases[0].objects.len(),
        "echo update must preserve active IME preedit and clause highlight"
    );

    // Different `.value("あ")` (3 bytes, shorter than previous caret/length) updates text,
    // clears preedit, and clamps selection cleanly to a valid UTF-8 boundary (3).
    ui.update(&make_view("あ"), env);
    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Disabled)),
        env,
    );
    let _ = type_ascii(&mut ui, "!", env);
    assert_eq!(
        changes.lock().expect("changes lock").last().map(String::as_str),
        Some("あ!"),
        "diverging Always value must update cleanly and clamp caret to valid UTF-8 boundary"
    );
}

#[test]
fn init_preserves_local_edits_and_shared_syncs_in_o1_without_self_invalidation_loop() {
    let env = FrameEnv::default();

    // 1. Init mode retains widget-side edits across updates.
    let init_changes = Arc::new(Mutex::new(Vec::<String>::new()));
    let ic1 = Arc::clone(&init_changes);
    let init_view = TextInput::new("seed")
        .auto_focus(true)
        .on_change(move |s| ic1.lock().expect("lock").push(s));
    let mut init_ui = setup_ui(&init_view, Bounds::xy(200.0, 32.0), env);
    let _ = type_ascii(&mut init_ui, "1", env);
    assert_eq!(
        init_changes.lock().expect("lock").last().map(String::as_str),
        Some("seed1")
    );

    let ic2 = Arc::clone(&init_changes);
    init_ui.update(
        &TextInput::new("ignored_new_initial")
            .auto_focus(true)
            .on_change(move |s| ic2.lock().expect("lock").push(s)),
        env,
    );
    let _ = type_ascii(&mut init_ui, "2", env);
    assert_eq!(
        init_changes.lock().expect("lock").last().map(String::as_str),
        Some("seed12")
    );

    // 2. Shared mode: widget's own edit causes ZERO redundant self-invalidation on poll/update.
    let state = TextState::with_text("base");
    let layouts = Arc::new(AtomicUsize::new(0));
    let view = LayoutCounter {
        layouts: Arc::clone(&layouts),
        child: TextInput::with_state(state.clone()).auto_focus(true),
    };
    let mut ui = setup_ui(&view, Bounds::xy(200.0, 32.0), env);
    let _ = type_ascii(&mut ui, "!", env);
    assert_eq!(state.text(), "base!");
    ui.layout(Bounds::xy(200.0, 32.0), env);
    let count_after_edit = layouts.load(Ordering::Relaxed);

    // Neither `poll` (at same frame_time) nor `tree.update(&view)` should invalidate after own edit.
    let self_poll = ui.poll(env);
    assert!(
        self_poll.dirty.is_empty(),
        "widget's own edit must not self-invalidate on poll, got {:?}",
        self_poll.dirty
    );
    ui.update(&view, env);
    ui.layout(Bounds::xy(200.0, 32.0), env);
    assert_eq!(
        layouts.load(Ordering::Relaxed),
        count_after_edit,
        "widget's own edit must not trigger redundant relayout on update"
    );

    // External `set_text` detected by `poll` alone.
    state.set_text("via_poll");
    let p_text = ui.poll(env);
    assert!(p_text.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
    ui.layout(Bounds::xy(200.0, 32.0), env);

    // External `set_selection` detected by `poll` alone (RENDER only, no LAYOUT).
    state.set_selection(TextSelection::new(0, 3));
    let p_sel = ui.poll(env);
    assert!(p_sel.dirty.contains(Dirty::RENDER));
    assert!(!p_sel.dirty.contains(Dirty::LAYOUT));

    // External `clear` detected by `poll` alone.
    state.clear();
    let p_clear = ui.poll(env);
    assert!(p_clear.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
    ui.layout(Bounds::xy(200.0, 32.0), env);

    // External `set_text` detected by `update` alone (without calling `poll` first!).
    let before_update_sync = layouts.load(Ordering::Relaxed);
    state.set_text("via_update");
    ui.update(&view, env);
    ui.layout(Bounds::xy(200.0, 32.0), env);
    assert!(
        layouts.load(Ordering::Relaxed) > before_update_sync,
        "update must detect external TextState::set_text in O(1) and trigger relayout"
    );
    // Subsequent poll sees already-synced revision -> no duplicate LAYOUT invalidation.
    let after_update_poll = ui.poll(env);
    assert!(!after_update_poll.dirty.contains(Dirty::LAYOUT));

    // Verify buffer matches "via_update" by typing at clamped end (byte 0 from clear).
    state.set_selection(TextSelection::collapsed("via_update".len()));
    ui.update(&view, env);
    let _ = type_ascii(&mut ui, "!", env);
    assert_eq!(state.text(), "via_update!");
}

#[test]
fn ime_lifecycle_preedit_commit_disabled_and_focus_loss() {
    let env = FrameEnv::default();
    let state = TextState::with_text("前");
    let changes = Arc::new(Mutex::new(Vec::<String>::new()));
    let submits = Arc::new(Mutex::new(Vec::<String>::new()));

    let c_cb = Arc::clone(&changes);
    let s_cb = Arc::clone(&submits);
    // Put TextInput next to a non-IME ClickArea inside a row so clicking outside drops focus cleanly.
    let root = row()
        .child(
            TextInput::with_state(state.clone())
                .auto_focus(true)
                .font_size(16.0)
                .on_change(move |s| c_cb.lock().expect("lock").push(s))
                .on_submit(move |s| s_cb.lock().expect("lock").push(s))
                .sized_px(180.0, 32.0),
        )
        .child(Empty::new().sized_px(60.0, 32.0));

    let mut ui = setup_ui(&root, Bounds::xy(240.0, 32.0), env);

    // Focused TextInput enables IME and provides a valid in-bounds ImeConfig rect.
    assert!(ui.is_ime_allowed());
    let initial_area = ui.ime_cursor_area().expect("ime area while focused");
    assert!(initial_area.position[0] >= 0.0 && initial_area.position[0] <= 180.0);
    assert!(initial_area.size[1] > 0.0);

    // 1. Enabled -> Preedit -> single-line Enter during composition must NOT fire on_submit.
    let eff_en = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Enabled)),
        env,
    );
    assert_eq!(eff_en.propagation, Propagation::Stop);

    let eff_pre = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "にほん".to_owned(),
            cursor: Some((0, 6)),
        })),
        env,
    );
    assert_eq!(eff_pre.propagation, Propagation::Stop);
    assert!(eff_pre.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
    assert_eq!(state.text(), "前", "preedit must not mutate committed TextState");
    assert!(changes.lock().expect("lock").is_empty());

    // Valid ImeConfig rect updates during composition.
    ui.layout(Bounds::xy(240.0, 32.0), env);
    let _ = ui.sync_input_state(env);
    let preedit_area = ui.ime_cursor_area().expect("ime area during preedit");
    assert!(
        preedit_area.position[0] >= initial_area.position[0],
        "IME cursor area x should advance during preedit: {} vs {}",
        preedit_area.position[0],
        initial_area.position[0]
    );

    let scene_pre = ui.render(env).expect("render preedit");
    // Clause highlight + underlined preedit text paint.
    assert!(scene_pre.phases[0].objects.len() >= 2);

    // Enter while composing must NOT trigger `on_submit`.
    let enter = key_press(
        Code::Enter,
        Key::Named(NamedKey::Enter),
        Some("\n"),
        Modifiers::empty(),
    );
    let _ = ui.input(&enter, env);
    assert!(
        submits.lock().expect("lock").is_empty(),
        "single-line Enter must not fire on_submit while composing"
    );

    // 2. Commit inserts text, clears preedit, and fires on_change.
    let eff_com = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Commit {
            text: "日本".to_owned(),
        })),
        env,
    );
    assert_eq!(eff_com.propagation, Propagation::Stop);
    assert_eq!(state.text(), "前日本");
    assert_eq!(*changes.lock().expect("lock"), vec!["前日本".to_owned()]);

    // 3. ImeEvent::Disabled cleanly discards active preedit.
    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "仮".to_owned(),
            cursor: Some((0, 3)),
        })),
        env,
    );
    let eff_dis = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Disabled)),
        env,
    );
    assert_eq!(eff_dis.propagation, Propagation::Stop);
    assert!(eff_dis.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
    assert_eq!(state.text(), "前日本");

    // 4. Focus loss cleanly discards active preedit and drops ImeConfig to None.
    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "途中".to_owned(),
            cursor: Some((0, 6)),
        })),
        env,
    );
    let mut device = DeviceEventState::default();
    // Click on the non-focusable sibling area at x=210 to blur the TextInput.
    let _ = move_mouse(&mut device, &mut ui, [210.0, 16.0], env);
    let _ = press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
    let _ = release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
    assert!(!ui.is_ime_allowed(), "focus loss must disable IME");
    assert!(
        ui.ime_cursor_area().is_none(),
        "focus loss must drop ImeConfig to None"
    );
    assert_eq!(state.text(), "前日本");
    ui.layout(Bounds::xy(240.0, 32.0), env);
    let scene_blurred = ui.render(env).expect("render blurred");
    // Only committed text paint remains (no clause highlight, no caret).
    assert_eq!(scene_blurred.phases[0].objects.len(), 1);
}

#[test]
fn single_line_vs_multiline_newlines_desired_x_and_outer_scroll_view_handoff() {
    let env = FrameEnv::default();

    // 1. Single-line strips newlines on insert (key text & IME commit) and fires on_submit on Enter.
    let sl_state = TextState::new();
    let sl_submits = Arc::new(Mutex::new(Vec::<String>::new()));
    let sl_sub_cb = Arc::clone(&sl_submits);
    let sl_view = TextInput::with_state(sl_state.clone())
        .auto_focus(true)
        .on_submit(move |s| sl_sub_cb.lock().expect("lock").push(s));
    let mut sl_ui = setup_ui(&sl_view, Bounds::xy(200.0, 32.0), env);

    let multi_text_key = key_press(
        Code::KeyV,
        Key::Character("line1\r\nline2\nline3".into()),
        Some("line1\r\nline2\nline3"),
        Modifiers::empty(),
    );
    let _ = sl_ui.input(&multi_text_key, env);
    assert_eq!(sl_state.text(), "line1line2line3");

    let _ = sl_ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Commit {
            text: "\r\n!end\n".to_owned(),
        })),
        env,
    );
    assert_eq!(sl_state.text(), "line1line2line3!end");

    let enter = key_press(
        Code::Enter,
        Key::Named(NamedKey::Enter),
        Some("\n"),
        Modifiers::empty(),
    );
    let _ = sl_ui.input(&enter, env);
    assert_eq!(
        *sl_submits.lock().expect("lock"),
        vec!["line1line2line3!end".to_owned()]
    );

    // 2. Multiline Enter inserts '\n', and Up/Down preserves desired_x across an empty line.
    let ml_state = TextState::with_text("Hello world!\n\nHello world!");
    // Place caret near end of line 0 ("Hello world|!").
    ml_state.set_selection(TextSelection::collapsed("Hello world".len()));
    let ml_view = TextInput::with_state(ml_state.clone())
        .multiline(true)
        .auto_focus(true)
        .font_size(16.0);
    let mut ml_ui = setup_ui(&ml_view, Bounds::xy(300.0, 120.0), env);

    let down = key_press(
        Code::ArrowDown,
        Key::Named(NamedKey::ArrowDown),
        None,
        Modifiers::empty(),
    );
    let up = key_press(
        Code::ArrowUp,
        Key::Named(NamedKey::ArrowUp),
        None,
        Modifiers::empty(),
    );

    // Down onto empty middle line (byte 13), then Down onto line 2 -> restores horizontal column!
    let _ = ml_ui.input(&down, env);
    assert_eq!(ml_state.selection().focus, "Hello world!\n".len());
    let _ = ml_ui.input(&down, env);
    let line2_start = "Hello world!\n\n".len();
    assert!(
        ml_state.selection().focus >= line2_start + 8,
        "desired_x must restore near end of line 2, got focus={} (line2_start={})",
        ml_state.selection().focus,
        line2_start
    );

    // Up back across empty line restores column on line 0.
    let _ = ml_ui.input(&up, env);
    assert_eq!(ml_state.selection().focus, "Hello world!\n".len());
    let _ = ml_ui.input(&up, env);
    assert!(ml_state.selection().focus >= 8 && ml_state.selection().focus <= "Hello world!".len());

    // Enter inserts '\n' in multiline mode.
    let before_len = ml_state.len();
    let _ = ml_ui.input(&enter, env);
    assert_eq!(ml_state.len(), before_len + 1);
    assert!(ml_state.text().contains("\n\n"));

    // 3. Multiline TextInput inside an outer vertical ScrollView hands off wheel at scroll edges.
    let outer_scroll = ScrollState::new();
    let many_lines = (0..25)
        .map(|i| format!("editor line {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let nested = ScrollView::new(
        column()
            .child(
                TextInput::new(many_lines)
                    .multiline(true)
                    .font_size(16.0)
                    .sized_px(180.0, 60.0),
            )
            .child(Empty::new().sized_px(180.0, 200.0)),
    )
    .axis(ScrollAxis::Vertical)
    .state(outer_scroll.clone());

    let mut sv_ui = setup_ui(&nested, Bounds::xy(180.0, 120.0), env);
    let mut device = DeviceEventState::default();

    // Wheel down over the multiline TextInput (y=30): TextInput consumes while it has room.
    let eff1 = dispatch_wheel(
        &mut device,
        &mut sv_ui,
        [40.0, 30.0],
        ScrollDelta::PixelDelta([0.0, -40.0]),
        env,
    );
    assert_eq!(eff1.propagation, Propagation::Stop);
    assert!(
        outer_scroll.offset().y.abs() < 1e-3,
        "outer ScrollView must not scroll while inner TextInput consumes wheel"
    );

    // Scroll inner TextInput all the way to the bottom, then one more wheel down bubbles to outer!
    let _ = dispatch_wheel(
        &mut device,
        &mut sv_ui,
        [40.0, 30.0],
        ScrollDelta::PixelDelta([0.0, -5000.0]),
        env,
    );
    assert!(outer_scroll.offset().y.abs() < 1e-3);

    let eff_bubble = dispatch_wheel(
        &mut device,
        &mut sv_ui,
        [40.0, 30.0],
        ScrollDelta::PixelDelta([0.0, -50.0]),
        env,
    );
    assert_eq!(eff_bubble.propagation, Propagation::Stop);
    assert!(
        outer_scroll.offset().y > 40.0,
        "at inner scroll edge, wheel must bubble to outer ScrollView (got offset.y={})",
        outer_scroll.offset().y
    );
}

#[test]
fn pointer_selection_tab_traversal_read_only_and_disabled_semantics() {
    let env = FrameEnv::default();

    let state_a = TextState::with_text("hello world\nsecond line");
    let state_b = TextState::with_text("readonly text");
    let state_c = TextState::with_text("disabled text");
    let focus_a = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
    let focus_b = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
    let focus_c = Arc::new(Mutex::new(Vec::<FocusChange>::new()));

    let fa = Arc::clone(&focus_a);
    let fb = Arc::clone(&focus_b);
    let fc = Arc::clone(&focus_c);

    let root = column()
        .child(
            TextInput::with_state(state_a.clone())
                .multiline(true)
                .font_size(16.0)
                .on_focus_change(move |fc| fa.lock().expect("lock").push(fc))
                .sized_px(240.0, 60.0),
        )
        .child(
            TextInput::with_state(state_b.clone())
                .read_only(true)
                .font_size(16.0)
                .on_focus_change(move |fc| fb.lock().expect("lock").push(fc))
                .sized_px(240.0, 32.0),
        )
        .child(
            TextInput::with_state(state_c.clone())
                .disabled(true)
                .font_size(16.0)
                .on_focus_change(move |ev| fc.lock().expect("lock").push(ev))
                .sized_px(240.0, 32.0),
        );

    let mut ui = setup_ui(&root, Bounds::xy(240.0, 140.0), env);
    let mut device = DeviceEventState::default();

    // Hover over enabled input -> CursorIcon::Text; hover over disabled -> CursorIcon::Default.
    let _ = move_mouse(&mut device, &mut ui, [10.0, 10.0], env);
    assert_eq!(ui.cursor_icon(), CursorIcon::Text);

    let _ = move_mouse(&mut device, &mut ui, [10.0, 108.0], env);
    assert_eq!(ui.cursor_icon(), CursorIcon::Default);

    // Clicking disabled input does NOT focus it.
    let _ = press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
    let _ = release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
    assert!(focus_c.lock().expect("lock").is_empty());

    // Click and drag on input A (fresh DeviceEventState so click count starts at 1;
    // dragging past right bound uses Exclusive capture).
    let mut device = DeviceEventState::default();
    let _ = move_mouse(&mut device, &mut ui, [4.0, 10.0], env);
    let _ = press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
    assert!(state_a.selection().is_collapsed());
    let _ = move_mouse(&mut device, &mut ui, [320.0, 10.0], env);
    assert!(!state_a.selection().is_collapsed());
    assert!(state_a.selection().end() >= "hello world".len());
    let _ = release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);

    // Double-click selects word "hello"; triple-click selects line 0 "hello world".
    let _ = click_with_count(&mut ui, [8.0, 10.0], 2, env);
    assert_eq!(state_a.selection(), TextSelection::new(0, 5));

    let _ = click_with_count(&mut ui, [8.0, 10.0], 3, env);
    assert_eq!(state_a.selection(), TextSelection::new(0, "hello world".len()));

    // Tab moves focus from A to read-only B (skipping disabled C on next Tab!).
    let tab = key_press(Code::Tab, Key::Named(NamedKey::Tab), None, Modifiers::empty());
    let _ = ui.input(&tab, env);
    assert_eq!(
        focus_b.lock().expect("lock").last().copied(),
        Some(FocusChange::new(Presence::Direct, FocusReason::Keyboard))
    );
    assert!(
        focus_b
            .lock()
            .expect("lock")
            .last()
            .expect("focus_b")
            .is_focus_visible()
    );
    assert!(!ui.is_ime_allowed(), "read_only must disable IME");

    // Read-only B allows Ctrl+A selection while blocking typing, Backspace, Delete, Ctrl+X, Ctrl+V, and IME.
    let select_all = key_press(Code::KeyA, Key::Character("a".into()), None, primary_mod());
    let cut = key_press(Code::KeyX, Key::Character("x".into()), None, primary_mod());
    let paste = key_press(Code::KeyV, Key::Character("v".into()), None, primary_mod());
    let bs = key_press(
        Code::Backspace,
        Key::Named(NamedKey::Backspace),
        None,
        Modifiers::empty(),
    );
    let del = key_press(
        Code::Delete,
        Key::Named(NamedKey::Delete),
        None,
        Modifiers::empty(),
    );
    let _ = ui.input(&select_all, env);
    assert_eq!(state_b.selection(), TextSelection::new(0, "readonly text".len()));

    let _ = ui.input(&cut, env);
    let _ = ui.input(&bs, env);
    let _ = ui.input(&del, env);
    let _ = type_ascii(&mut ui, "nope", env);
    let _ = ui.input(&paste, env);
    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Commit {
            text: "日本語".to_owned(),
        })),
        env,
    );
    assert_eq!(state_b.text(), "readonly text");

    // Tab again wraps back to A, skipping disabled C completely!
    let _ = ui.input(&tab, env);
    assert!(focus_c.lock().expect("lock").is_empty());
    assert_eq!(
        focus_a.lock().expect("lock").last().copied(),
        Some(FocusChange::new(Presence::Direct, FocusReason::Keyboard))
    );
}

#[test]
fn caret_blinking_toggles_every_500ms_and_stops_when_suppressed() {
    let t0 = FrameEnv::default().frame_time;
    let env_at = |ms: u64| FrameEnv::default().with_frame_time(t0 + Duration::from_millis(ms));

    let state = TextState::with_text("abc");
    let view = TextInput::with_state(state.clone()).auto_focus(true);
    let mut ui = setup_ui(&view, Bounds::xy(200.0, 32.0), env_at(0));

    // 1. Focused + collapsed + editable + not composing -> WaitUntil(t0 + 500ms) & caret visible.
    let p0 = ui.poll(env_at(0));
    assert_eq!(p0.next_poll, NextPoll::WaitUntil(t0 + Duration::from_millis(500)));
    let scene_0 = ui.render(env_at(0)).expect("render 0ms");
    let with_caret_count = scene_0.phases[0].objects.len();

    // At +500ms -> caret turns OFF, schedules +1000ms.
    let p500 = ui.poll(env_at(500));
    assert!(p500.dirty.contains(Dirty::RENDER));
    assert_eq!(
        p500.next_poll,
        NextPoll::WaitUntil(t0 + Duration::from_millis(1000))
    );
    let scene_500 = ui.render(env_at(500)).expect("render 500ms");
    assert_eq!(scene_500.phases[0].objects.len() + 1, with_caret_count);

    // At +1000ms -> caret turns ON again, schedules +1500ms.
    let p1000 = ui.poll(env_at(1000));
    assert!(p1000.dirty.contains(Dirty::RENDER));
    assert_eq!(
        p1000.next_poll,
        NextPoll::WaitUntil(t0 + Duration::from_millis(1500))
    );
    let scene_1000 = ui.render(env_at(1000)).expect("render 1000ms");
    assert_eq!(scene_1000.phases[0].objects.len(), with_caret_count);

    // 2. Non-collapsed selection stops blinking (`NextPoll::Wait`).
    state.set_selection(TextSelection::new(0, 3));
    let p_sel = ui.poll(env_at(1100));
    assert_eq!(p_sel.next_poll, NextPoll::Wait);

    // Collapsing selection externally on an odd 500ms step restarts blink immediately visible!
    state.set_selection(TextSelection::collapsed(3));
    let p_collapsed = ui.poll(env_at(1600));
    assert_eq!(
        p_collapsed.next_poll,
        NextPoll::WaitUntil(t0 + Duration::from_millis(2100))
    );
    let scene_collapsed = ui.render(env_at(1600)).expect("render collapsed");
    assert_eq!(
        scene_collapsed.phases[0].objects.len(),
        with_caret_count,
        "caret must reappear immediately when blink resumes after selection collapse"
    );

    // 3. Composing (active IME preedit) stops blinking (`NextPoll::Wait`).
    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "あ".to_owned(),
            cursor: Some((0, 3)),
        })),
        env_at(1700),
    );
    let p_ime = ui.poll(env_at(1700));
    assert_eq!(p_ime.next_poll, NextPoll::Wait);

    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Disabled)),
        env_at(1750),
    );

    // 4. read_only(true) stops blinking (`NextPoll::Wait`).
    ui.update(
        &TextInput::with_state(state.clone()).read_only(true),
        env_at(1800),
    );
    let p_ro = ui.poll(env_at(1800));
    assert_eq!(p_ro.next_poll, NextPoll::Wait);

    // 5. disabled(true) stops blinking (`NextPoll::Wait`).
    ui.update(
        &TextInput::with_state(state.clone()).disabled(true),
        env_at(1850),
    );
    let _ = ui.sync_input_state(env_at(1850));
    let p_dis = ui.poll(env_at(1850));
    assert_eq!(p_dis.next_poll, NextPoll::Wait);

    // 6. Unfocused stops blinking (`NextPoll::Wait`).
    let unfocused = TextInput::new("abc");
    let mut unfocused_ui = setup_ui(&unfocused, Bounds::xy(200.0, 32.0), env_at(0));
    let p_unfocused = unfocused_ui.poll(env_at(0));
    assert_eq!(p_unfocused.next_poll, NextPoll::Wait);
}

#[test]
fn plain_renderer_renders_text_input_states_and_zero_area_in_atlas_and_dedicated_modes() {
    let (device, queue) = create_noop_device_and_queue();
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("text_input integration test target"),
        size: wgpu::Extent3d {
            width: 320,
            height: 240,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let env = FrameEnv::default();

    // 1. Zero-area TextInput emits 0 objects and 0 pixel masks and never panics.
    let zero_view = TextInput::new("Zero Area").auto_focus(true).font_size(16.0);
    let mut zero_ui = setup_ui(&zero_view, Bounds::xy(0.0, 0.0), env);
    let zero_scene = zero_ui.render(env).expect("render zero-area");
    let zero_objs: usize = zero_scene.phases.iter().map(|p| p.objects.len()).sum();
    assert_eq!(zero_objs, 0, "zero-area TextInput must emit 0 objects");
    assert!(
        zero_scene.pixel_masks.is_empty(),
        "zero-area leaf TextInput must emit 0 pixel masks"
    );

    // 2. Composed scene with placeholder, focused caret, focused selection, and focused IME preedit.
    let caret_state = TextState::with_text("Caret 日本語");
    let caret_box = TextInput::with_state(caret_state)
        .auto_focus(true)
        .font_size(16.0)
        .caret_color(Color::from_hex(0x1E_88_E5))
        .padding_xy(8.0, 6.0)
        .surface(ShapeStyle::rounded(6.0).fill(Color::from_hex(0x22_25_2A)))
        .sized_px(280.0, 36.0);

    let placeholder_box = TextInput::new("")
        .placeholder("Type to search...")
        .placeholder_color(Color::rgba(0.6, 0.6, 0.6, 1.0))
        .font_size(14.0)
        .padding_xy(8.0, 6.0)
        .surface(ShapeStyle::rounded(6.0).fill(Color::from_hex(0x1B_1D_22)))
        .sized_px(280.0, 36.0);

    let root = column().gap(8.0).child(caret_box).child(placeholder_box);
    let mut ui = setup_ui(&root, Bounds::xy(320.0, 240.0), env);
    let scene_caret = ui.render(env).expect("render caret+placeholder");
    assert!(scene_caret.phases[0].objects.len() >= 4);

    // Separate focused trees for selection highlight and IME preedit clause highlight.
    let sel_state = TextState::with_text("Selected 日本語");
    sel_state.set_selection(TextSelection::new(0, "Selected ".len()));
    let sel_view = TextInput::with_state(sel_state)
        .auto_focus(true)
        .font_size(16.0)
        .selection_color(Color::rgba(0.2, 0.5, 0.95, 0.4));
    let mut sel_ui = setup_ui(&sel_view, Bounds::xy(240.0, 40.0), env);
    let scene_sel = sel_ui.render(env).expect("render selection");
    assert!(scene_sel.phases[0].objects.len() >= 2);

    let ime_view = TextInput::new("漢字").auto_focus(true).font_size(16.0);
    let mut ime_ui = setup_ui(&ime_view, Bounds::xy(240.0, 40.0), env);
    let _ = ime_ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "へんかん".to_owned(),
            cursor: Some((0, 6)),
        })),
        env,
    );
    ime_ui.layout(Bounds::xy(240.0, 40.0), env);
    let scene_ime = ime_ui.render(env).expect("render ime");
    assert!(scene_ime.phases[0].objects.len() >= 2);

    for mode in [PlacementMode::Atlas, PlacementMode::Dedicated] {
        let mut renderer = PlainRenderer::new(&device, &queue);
        renderer.set_placement_mode(mode);

        let make_target = || PlainTarget {
            region: TextureRegion::whole(&target_view, target_tex.format())
                .expect("whole target region"),
            logical_size: [320.0, 240.0],
            clear: wgpu::Color::TRANSPARENT,
            initial: None,
        };

        // Zero-area scene renders cleanly.
        renderer
            .render(&zero_scene, make_target())
            .expect("zero-area render succeeds");

        // Cold + warm render on composed caret + placeholder scene.
        renderer
            .render(&scene_caret, make_target())
            .expect("cold caret+placeholder render succeeds");
        let cold = renderer.stats();
        assert!(cold.prepared > 0, "{mode:?}: expected prepared resources");
        assert!(cold.draw_calls > 0, "{mode:?}: expected draw calls");

        renderer
            .render(&scene_caret, make_target())
            .expect("warm caret+placeholder render succeeds");
        let warm = renderer.stats();
        assert!(warm.cache_hits > 0, "{mode:?}: expected warm cache hits");
        assert_eq!(warm.prepared, 0, "{mode:?}: no redundant re-preparation");

        // Selection and IME preedit scenes render cleanly.
        renderer
            .render(&scene_sel, make_target())
            .expect("selection scene render succeeds");
        renderer
            .render(&scene_ime, make_target())
            .expect("IME preedit scene render succeeds");
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[test]
fn component_view_search_box_e2e_with_event_sender_ext_and_prelude() {
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum SearchMsg {
        QueryChanged(String),
        Submitted(String),
        Clear,
    }

    #[derive(Clone)]
    struct SearchBoxApp {
        query: TextState,
        log: Arc<Mutex<Vec<SearchMsg>>>,
    }

    impl Component for SearchBoxApp {
        type Message = SearchMsg;
        type Props = Self;

        fn new(props: &Self) -> Self {
            props.clone()
        }

        fn update(
            &mut self,
            message: SearchMsg,
            _ctx: &mut Context<'_>,
            _events: &EventSender<SearchMsg>,
        ) {
            if matches!(message, SearchMsg::Clear) {
                self.query.clear();
            }
            self.log.lock().expect("log lock").push(message);
        }

        fn view(&mut self, _ctx: &mut Context<'_>, events: EventSender<SearchMsg>) -> impl View {
            let input_field = TextInput::with_state(self.query.clone())
                .placeholder("Search...")
                .font_size(14.0)
                .on_change(events.map(SearchMsg::QueryChanged))
                .on_submit(events.map(SearchMsg::Submitted))
                .padding_xy(8.0, 6.0)
                .surface(ShapeStyle::rounded(6.0).fill(Color::from_hex(0x20_24_2B)))
                .sized_px(180.0, 36.0);

            let clear_button = Text::new("Clear")
                .font_size(14.0)
                .padding_xy(10.0, 6.0)
                .surface(ShapeStyle::rounded(6.0).fill(Color::from_hex(0x3A_3F_4B)))
                .on_click(events.emit_any(SearchMsg::Clear))
                .sized_px(70.0, 36.0);

            row()
                .gap(8.0)
                .child(input_field)
                .child(clear_button)
                .padding_all(8.0)
        }
    }

    let query = TextState::new();
    let log = Arc::new(Mutex::new(Vec::new()));
    let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
        .expect("noop gpu initializes");
    let mut adapter = Adapter::new(App::new(
        Window::new(ComponentView::<SearchBoxApp>::new(SearchBoxApp {
            query: query.clone(),
            log: Arc::clone(&log),
        })),
        gpu,
    ));
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();

    adapter.init(Box::new(proxy.clone()), &event_loop);
    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    let [window]: [_; 1] = event_loop
        .created_window_ids()
        .try_into()
        .expect("single window created");
    adapter.render(window);

    // 1. Click inside the search input (at [30, 24]) to focus it.
    adapter.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved {
                position: [30.0, 24.0],
            }),
        }),
    );
    adapter.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            }),
        }),
    );
    adapter.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            }),
        }),
    );

    // 2. Type "hi" and press Enter.
    for (code, ch) in [(Code::KeyH, "h"), (Code::KeyI, "i")] {
        adapter.device_event(
            &event_loop,
            window,
            DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key: Key::Character(ch.into()),
                text: Some(ch.into()),
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::new(),
            })),
        );
    }
    adapter.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: Code::Enter,
            logical_key: Key::Named(NamedKey::Enter),
            text: Some("\n".into()),
            location: Location::Standard,
            state: ElementState::Pressed(0),
            repeat: false,
            snapshot: KeyboardState::new(),
        })),
    );

    for cmd in proxy.drain_commands() {
        adapter.ui_command(&event_loop, cmd);
    }
    adapter.render(window);
    assert_eq!(query.text(), "hi");
    {
        let msgs = log.lock().expect("log lock");
        assert!(msgs.contains(&SearchMsg::QueryChanged("h".to_owned())));
        assert!(msgs.contains(&SearchMsg::QueryChanged("hi".to_owned())));
        assert!(msgs.contains(&SearchMsg::Submitted("hi".to_owned())));
    }

    // 3. Click the Clear button (padding 8 + input 180 + gap 8 = 196..266, y 8..44).
    adapter.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved {
                position: [220.0, 24.0],
            }),
        }),
    );
    adapter.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            }),
        }),
    );
    adapter.device_event(
        &event_loop,
        window,
        DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            }),
        }),
    );

    for cmd in proxy.drain_commands() {
        adapter.ui_command(&event_loop, cmd);
    }
    adapter.render(window);

    assert_eq!(query.text(), "", "Clear button must clear shared TextState");
    assert!(log.lock().expect("log lock").contains(&SearchMsg::Clear));
}

#[test]
fn preview_key_down_clearing_shared_state_before_typing_produces_only_new_char() {
    let env = FrameEnv::default();
    let state = TextState::with_text("A");
    let preview_state = state.clone();

    let view = KeyArea::new(TextInput::with_state(state.clone()).auto_focus(true))
        .on_preview_key_down(move |_| {
            preview_state.clear();
            Propagation::Continue
        });

    let mut ui = setup_ui(&view, Bounds::xy(200.0, 32.0), env);
    let _ = type_ascii(&mut ui, "x", env);

    assert_eq!(
        state.text(),
        "x",
        "child TextInput must sync shared state cleared in parent preview before inserting 'x'"
    );
    assert_eq!(state.selection(), TextSelection::collapsed(1));
}

#[test]
fn collapsed_ime_preedit_paints_steady_caret_and_zero_area_guards_hit_ime_and_blink() {
    // 1. Collapsed IME preedit cursor `Some((3, 3))` paints a steady composition caret (Text-M10).
    let t0 = FrameEnv::default().frame_time;
    let env_at = |ms: u64| FrameEnv::default().with_frame_time(t0 + Duration::from_millis(ms));

    let view = TextInput::new("").auto_focus(true).font_size(16.0);
    let bounds = Bounds::xy(200.0, 32.0);
    let mut ui = setup_ui(&view, bounds, env_at(0));

    // Baseline: preedit with `cursor: None` paints text only (1 object).
    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "あ".to_owned(),
            cursor: None,
        })),
        env_at(0),
    );
    ui.layout(bounds, env_at(0));
    let scene_no_cursor = ui.render(env_at(0)).expect("render none");
    assert_eq!(
        scene_no_cursor.phases[0].objects.len(),
        1,
        "preedit with cursor=None should paint only the preedit text"
    );

    // Collapsed preedit cursor `Some((3, 3))` paints preedit text + steady composition caret (2 objects).
    let _ = ui.input(
        &DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "あ".to_owned(),
            cursor: Some((3, 3)),
        })),
        env_at(0),
    );
    ui.layout(bounds, env_at(0));
    let scene_collapsed = ui.render(env_at(0)).expect("render collapsed preedit");
    assert_eq!(
        scene_collapsed.phases[0].objects.len(),
        2,
        "collapsed IME preedit cursor Some((3, 3)) must paint a composition caret"
    );

    // Caret stays steady (does not blink off or schedule blink timers while composing).
    let p_later = ui.poll(env_at(600));
    assert_eq!(p_later.next_poll, NextPoll::Wait);
    let scene_later = ui.render(env_at(600)).expect("render later");
    assert_eq!(scene_later.phases[0].objects.len(), 2);

    // 2. Zero-area (0x0) TextInput rejects hits, returns ime() == None, and schedules no blink (Text-M9).
    let behind_clicks = Arc::new(AtomicUsize::new(0));
    let behind_cb = Arc::clone(&behind_clicks);
    let zero_view = Stack::new()
        .child(
            Empty::new()
                .sized_px(100.0, 40.0)
                .click_area()
                .on_click(move |_| {
                    behind_cb.fetch_add(1, Ordering::Relaxed);
                }),
        )
        .positioned(
            TextInput::new("hidden").auto_focus(true).sized_px(0.0, 0.0),
            Some(0.0),
            Some(0.0),
            None,
            None,
        );

    let mut z_ui = setup_ui(&zero_view, Bounds::xy(100.0, 40.0), env_at(0));
    assert!(
        z_ui.ime_cursor_area().is_none(),
        "0x0 TextInput must return ime() == None"
    );
    let z_poll = z_ui.poll(env_at(0));
    assert_eq!(
        z_poll.next_poll,
        NextPoll::Wait,
        "0x0 TextInput must not schedule caret blink deadlines"
    );

    // Pointer press at [0, 0] passes through the 0x0 TextInput to the ClickArea behind it.
    let mut device = DeviceEventState::default();
    let _ = move_mouse(&mut device, &mut z_ui, [0.0, 0.0], env_at(10));
    let _ = press_mouse(
        &mut device,
        &mut z_ui,
        PhysicalMouseButton::Left,
        env_at(10),
    );
    let _ = release_mouse(
        &mut device,
        &mut z_ui,
        PhysicalMouseButton::Left,
        env_at(10),
    );
    assert_eq!(
        behind_clicks.load(Ordering::Relaxed),
        1,
        "0x0 TextInput must reject pointer hits at [0, 0]"
    );
}

#[test]
fn multiline_text_input_scrolls_horizontally_for_long_unbroken_token() {
    let env = FrameEnv::default();
    let long_token = "W".repeat(60);
    let state = TextState::with_text(long_token);
    let view = TextInput::with_state(state.clone())
        .multiline(true)
        .auto_focus(true)
        .font_size(16.0);

    let viewport = Bounds::xy(80.0, 60.0);
    let mut ui = setup_ui(&view, viewport, env);
    ui.layout(viewport, env);
    let _ = ui.sync_input_state(env);

    // Caret starts at the end of the long unbroken token -> must scroll horizontally so caret is visible.
    let ime_end = ui
        .ime_cursor_area()
        .expect("focused multiline TextInput reports IME area");
    assert!(
        ime_end.position[0] >= 0.0 && ime_end.position[0] <= viewport.x,
        "IME cursor X must be kept inside viewport [0, {}], got {}",
        viewport.x,
        ime_end.position[0]
    );

    let scene_end = ui.render(env).expect("render scrolled end");
    let text_tx_x = scene_end.phases[0].objects[0].transform[(0, 3)];
    assert!(
        text_tx_x < -20.0,
        "multiline TextInput must scroll horizontally for long unbroken token, got tx_x={text_tx_x}"
    );

    // Moving caret back to Home scrolls horizontal offset back to 0.
    let home = key_press(Code::Home, Key::Named(NamedKey::Home), None, Modifiers::empty());
    let _ = ui.input(&home, env);
    let _ = ui.sync_input_state(env);
    let ime_home = ui
        .ime_cursor_area()
        .expect("focused multiline TextInput reports IME area after Home");
    assert!(
        ime_home.position[0] < 2.0,
        "Home key must place IME cursor near x=0, got {}",
        ime_home.position[0]
    );
    let scene_home = ui.render(env).expect("render after Home");
    let home_tx_x = scene_home.phases[0].objects[0].transform[(0, 3)];
    assert!(
        home_tx_x - text_tx_x > 20.0,
        "Home key must scroll back right from scrolled end (end={text_tx_x}, home={home_tx_x})"
    );
}
