//! Public integration tests for `matcha_better_tree_widgets::function`,
//! `matcha_better_tree_widgets::prelude::*`, layout/model composition,
//! `PlainRenderer`, and `ComponentPod` + `EventSenderExt` integration.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gpu_utils::gpu::{Gpu, GpuDescriptor};
use matcha_better_tree::app::App;
use matcha_better_tree::app::model::ModelContext;
use matcha_better_tree::component::{Component, ComponentPod, EventSender};
use matcha_better_tree::context::Context;
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::pass::{input, layout, poll, render};
use matcha_better_tree::services::Services;
use matcha_better_tree::tree::Tree;
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, FocusPolicy, FocusReason, HitPolicy, InputEffect, Mask,
    MouseRay, Presence, Propagation, View,
};
use matcha_better_tree::window::Window;
use matcha_better_tree_widgets::model::PaintSink;
use matcha_better_tree_widgets::prelude::*;
use matcha_window::adapter::Adapter;
use matcha_window::event::device_event::mouse_input::{PhysicalMouseButton, ScrollDelta};
use matcha_window::event::device_event::{
    Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState, Location,
    Modifiers, MouseInput, NamedKey,
};
use matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy};
use plain_renderer::{PlacementMode, PlainRenderer, PlainTarget};
use render_interface::TextureRegion;

fn setup_tree<V: View>(view: &V, bounds: Bounds) -> (Tree, Services, FrameEnv) {
    let env = FrameEnv::default();
    let mut services = Services::new();
    let mut tree = Tree::new();
    tree.update(view, env, &mut services);
    let _ = poll::poll(&mut tree, env, &mut services);
    layout::layout(&mut tree, bounds, env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    (tree, services, env)
}

fn move_mouse(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    pos: [f32; 2],
    env: FrameEnv,
    services: &mut Services,
) {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: pos }),
        }))
        .expect("mouse move event");
    let _ = input::input(tree, &ev, env, services);
}

fn press_mouse(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    button: PhysicalMouseButton,
    env: FrameEnv,
    services: &mut Services,
) {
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
        .expect("mouse press event");
    let _ = input::input(tree, &ev, env, services);
}

fn release_mouse(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    button: PhysicalMouseButton,
    env: FrameEnv,
    services: &mut Services,
) {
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
        .expect("mouse release event");
    let _ = input::input(tree, &ev, env, services);
}

fn dispatch_wheel(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    pos: [f32; 2],
    delta: ScrollDelta,
    env: FrameEnv,
    services: &mut Services,
) -> matcha_better_tree::widget::InputEffect {
    move_mouse(device, tree, pos, env, services);
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw { delta }),
        }))
        .expect("wheel event");
    input::input(tree, &ev, env, services)
}

struct KeySpec {
    code: Code,
    logical_key: Key,
    state: ElementState,
    repeat: bool,
    modifiers: Modifiers,
}

fn dispatch_key(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    spec: KeySpec,
    env: FrameEnv,
    services: &mut Services,
) -> matcha_better_tree::widget::InputEffect {
    let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
        spec.modifiers,
    )));
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: spec.code,
            logical_key: spec.logical_key,
            text: None,
            location: Location::Standard,
            state: spec.state,
            repeat: spec.repeat,
            snapshot: KeyboardState::new(),
        })))
        .expect("keyboard event");
    input::input(tree, &ev, env, services)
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

fn assert_approx(actual: [f32; 2], expected: [f32; 2], label: &str) {
    assert!(
        (actual[0] - expected[0]).abs() < 1e-3 && (actual[1] - expected[1]).abs() < 1e-3,
        "{label}: expected {expected:?}, got {actual:?}"
    );
}

#[test]
fn prelude_postfix_chaining_surface_clip_and_single_sized_box() {
    // 1. `.width(...).height(...)` resolves to a SINGLE `SizedBox`, not nested `SizedBox<SizedBox<_>>`.
    let single_sized: SizedBox<Empty> = Empty::new()
        .width(Length::px(120.0))
        .height(Length::px(48.0));
    assert_eq!(single_sized, SizedBox::fixed(120.0, 48.0, Empty::new()));

    // 2. `Surface::clip(bool)` does not collide with `ModelExt::clip_with` / `clip_rect` / `clip_rounded`.
    let surface_clipped: Surface<Padding<Empty>, ShapeStyle> = Empty::new()
        .padding_all(6.0)
        .surface(ShapeStyle::rounded(8.0).fill(Color::from_hex(0x22_66_CC)))
        .clip(true);
    let _clip_with: Clip<Surface<Padding<Empty>, ShapeStyle>, ShapeStyle> =
        surface_clipped.clone().clip_with(ShapeStyle::circle());
    let _clip_rect: Clip<Empty, ShapeStyle> = Empty::new().clip_rect();
    let _clip_rounded: Clip<Empty, ShapeStyle> = Empty::new().clip_rounded(10.0);

    // 3. `.click_area().on_click(...)` resolves to a SINGLE `ClickArea`, not nested `ClickArea<ClickArea<_>>`.
    let clicks = Arc::new(Mutex::new(Vec::<ClickEvent>::new()));
    let clicks_cb = Arc::clone(&clicks);
    let single_click: ClickArea<Empty, ShapeStyle> = Empty::new()
        .click_area()
        .on_click(move |ev| clicks_cb.lock().expect("clicks lock").push(ev));

    // 4. Full postfix chain combining LayoutExt + ModelExt + FunctionExt via `prelude::*`.
    let button_clicks = Arc::new(Mutex::new(0usize));
    let button_clicks_cb = Arc::clone(&button_clicks);
    let button_hovers = Arc::new(Mutex::new(Vec::<Presence>::new()));
    let button_hovers_cb = Arc::clone(&button_hovers);

    let button = Text::new("Play")
        .padding_xy(12.0, 6.0)
        .surface(ShapeStyle::rounded(6.0).fill(Color::from_hex(0x33_77_DD)))
        .clip(true)
        .clip_rounded(6.0)
        .width(Length::px(100.0))
        .height(Length::px(40.0))
        .hover_area()
        .cursor(CursorIcon::Grab)
        .on_hover_change(move |p| button_hovers_cb.lock().expect("hovers lock").push(p))
        .on_click(move |_| *button_clicks_cb.lock().expect("clicks lock") += 1)
        .center();

    let root = column()
        .cross_align(CrossAlign::Stretch)
        .child(single_click.sized_px(40.0, 20.0))
        .child(button);

    let (mut tree, mut services, env) = setup_tree(&root, Bounds::xy(200.0, 120.0));
    let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
    assert!(!scene.phases[0].objects.is_empty());
    assert!(
        scene.pixel_masks.len() >= 2,
        "expected both Surface::clip(true) and clip_rounded masks"
    );

    let mut device = DeviceEventState::default();
    // Click inside the top `single_click` widget (40x20 at top-left of column).
    move_mouse(&mut device, &mut tree, [15.0, 10.0], env, &mut services);
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert_eq!(clicks.lock().expect("clicks lock").len(), 1);

    // Hover and click inside the centered 100x40 button inside the remaining 200x100 slot:
    // x in [50, 150], y in [20 + 30, 20 + 70] = [50, 90].
    move_mouse(&mut device, &mut tree, [100.0, 70.0], env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Grab);
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert_eq!(*button_clicks.lock().expect("clicks lock"), 1);
    assert!(
        button_hovers
            .lock()
            .expect("hovers lock")
            .iter()
            .any(|p| p.is_within())
    );
}

#[test]
fn timeline_clip_stack_drag_click_and_inner_mute_button() {
    #[derive(Default)]
    struct Log {
        mute_clicks: usize,
        clip_selects: usize,
        drag_starts: Vec<DragEvent>,
        drag_moves: Vec<DragEvent>,
        drag_ends: Vec<DragEvent>,
        drag_cancels: Vec<DragEvent>,
    }

    let log = Arc::new(Mutex::new(Log::default()));
    let clip_x = Arc::new(Mutex::new(20.0_f32));

    let make_timeline = |x: f32| {
        let log_mute = Arc::clone(&log);
        let log_select = Arc::clone(&log);
        let log_start = Arc::clone(&log);
        let log_move = Arc::clone(&log);
        let log_end = Arc::clone(&log);
        let log_cancel = Arc::clone(&log);
        let clip_x_move = Arc::clone(&clip_x);

        let mute_btn = Graphic::new(ShapeStyle::rounded(4.0).fill(Color::from_hex(0xDD_44_44)))
            .sized_px(24.0, 24.0)
            .click_area()
            .on_click(move |_| log_mute.lock().expect("log lock").mute_clicks += 1)
            .label("mute-btn");

        let clip_content = Stack::new()
            .child(
                Graphic::new(ShapeStyle::rounded(6.0).fill(Color::from_hex(0x33_88_CC)))
                    .sized_px(160.0, 48.0),
            )
            .positioned(mute_btn, Some(130.0), Some(12.0), None, None)
            .sized_px(160.0, 48.0);

        let clip = clip_content
            .drag_area()
            .threshold(4.0)
            .cursor(Some(CursorIcon::Grab))
            .dragging_cursor(Some(CursorIcon::Grabbing))
            .on_drag_start(move |ev| log_start.lock().expect("log lock").drag_starts.push(ev))
            .on_drag_move(move |ev| {
                *clip_x_move.lock().expect("clip_x lock") += ev.delta[0];
                log_move.lock().expect("log lock").drag_moves.push(ev);
            })
            .on_drag_end(move |ev| log_end.lock().expect("log lock").drag_ends.push(ev))
            .on_drag_cancel(move |ev| log_cancel.lock().expect("log lock").drag_cancels.push(ev))
            .click_area()
            .on_click(move |_| log_select.lock().expect("log lock").clip_selects += 1)
            .label("timeline-clip");

        Stack::new()
            .positioned(clip, Some(x), Some(10.0), None, None)
            .sized_px(400.0, 100.0)
    };

    let root_bounds = Bounds::xy(400.0, 100.0);
    let (mut tree, mut services, env) = setup_tree(&make_timeline(20.0), root_bounds);
    let mut device = DeviceEventState::default();

    // (a) Clicking inner mute button (world rect [20 + 130, 10 + 12] .. [174, 46]) fires ONLY mute.
    move_mouse(&mut device, &mut tree, [160.0, 30.0], env, &mut services);
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    {
        let g = log.lock().expect("log lock");
        assert_eq!(g.mute_clicks, 1);
        assert_eq!(g.clip_selects, 0);
        assert!(g.drag_starts.is_empty());
        assert!(g.drag_moves.is_empty());
        assert!(g.drag_ends.is_empty());
        assert!(g.drag_cancels.is_empty());
    }

    // (b) <4px movement click on clip body (world [50, 30]) fires ONLY clip select and zero drag.
    move_mouse(&mut device, &mut tree, [50.0, 30.0], env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Grab);
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    move_mouse(&mut device, &mut tree, [52.5, 31.0], env, &mut services);
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    {
        let g = log.lock().expect("log lock");
        assert_eq!(g.mute_clicks, 1);
        assert_eq!(g.clip_selects, 1);
        assert!(g.drag_starts.is_empty());
        assert!(g.drag_moves.is_empty());
        assert!(g.drag_ends.is_empty());
        assert!(g.drag_cancels.is_empty());
    }

    // (c) >=4px drag upgrades Pending -> Exclusive, cancels outer ClickArea via CaptureLost,
    // and delivers oscillation-free deltas while the clip translates on every move!
    move_mouse(&mut device, &mut tree, [60.0, 30.0], env, &mut services);
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    // Below threshold (+2px): still Pending.
    move_mouse(&mut device, &mut tree, [62.0, 30.0], env, &mut services);
    assert!(log.lock().expect("log lock").drag_starts.is_empty());

    // Cross threshold (+10px from 60 -> 70): upgrades to Exclusive, fires start + first move.
    move_mouse(&mut device, &mut tree, [70.0, 30.0], env, &mut services);
    assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);
    let x_after_1 = *clip_x.lock().expect("clip_x lock");
    assert!((x_after_1 - 30.0).abs() < 1e-3, "clip moved to {x_after_1}");

    // Apply clip translation in layout, then continue dragging (+15px -> 85).
    tree.update(&make_timeline(x_after_1), env, &mut services);
    layout::layout(&mut tree, root_bounds, env, &mut services);
    move_mouse(&mut device, &mut tree, [85.0, 30.0], env, &mut services);
    let x_after_2 = *clip_x.lock().expect("clip_x lock");
    assert!((x_after_2 - 45.0).abs() < 1e-3, "clip moved to {x_after_2}");

    // Apply second clip translation, then drag +5px -> 90, translate again, and release.
    tree.update(&make_timeline(x_after_2), env, &mut services);
    layout::layout(&mut tree, root_bounds, env, &mut services);
    move_mouse(&mut device, &mut tree, [90.0, 30.0], env, &mut services);
    let x_after_3 = *clip_x.lock().expect("clip_x lock");
    assert!((x_after_3 - 50.0).abs() < 1e-3, "clip moved to {x_after_3}");

    tree.update(&make_timeline(x_after_3), env, &mut services);
    layout::layout(&mut tree, root_bounds, env, &mut services);
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );

    let g = log.lock().expect("log lock");
    assert_eq!(g.mute_clicks, 1);
    assert_eq!(
        g.clip_selects, 1,
        "drag upgrade must cancel outer ClickArea via CaptureLost"
    );
    assert_eq!(g.drag_starts.len(), 1);
    assert_approx(g.drag_starts[0].delta, [0.0, 0.0], "drag_start delta");
    assert_approx(
        g.drag_starts[0].total_delta,
        [0.0, 0.0],
        "drag_start total_delta",
    );

    assert_eq!(g.drag_moves.len(), 3);
    assert_approx(g.drag_moves[0].delta, [10.0, 0.0], "move 0 delta");
    assert_approx(
        g.drag_moves[0].total_delta,
        [10.0, 0.0],
        "move 0 total_delta",
    );
    assert_approx(g.drag_moves[1].delta, [15.0, 0.0], "move 1 delta");
    assert_approx(
        g.drag_moves[1].total_delta,
        [25.0, 0.0],
        "move 1 total_delta",
    );
    assert_approx(g.drag_moves[2].delta, [5.0, 0.0], "move 2 delta");
    assert_approx(
        g.drag_moves[2].total_delta,
        [30.0, 0.0],
        "move 2 total_delta",
    );

    assert_eq!(g.drag_ends.len(), 1);
    assert_approx(g.drag_ends[0].delta, [0.0, 0.0], "drag_end delta");
    assert_approx(
        g.drag_ends[0].total_delta,
        [30.0, 0.0],
        "drag_end total_delta",
    );
    assert!(g.drag_cancels.is_empty());
}

#[test]
fn click_and_drag_edge_cases_non_target_button_disabled_and_capture_lost() {
    // 1. ClickArea: non-target mouse button while pressed preserves Shared lease;
    //    disabled false -> true mid-press resets cleanly.
    let click_count = Arc::new(Mutex::new(0usize));
    let make_btn = |disabled: bool| {
        let cc = Arc::clone(&click_count);
        Empty::new()
            .sized_px(100.0, 60.0)
            .click_area()
            .disabled(disabled)
            .on_click(move |_| *cc.lock().expect("click lock") += 1)
    };

    let bounds = Bounds::xy(100.0, 60.0);
    let (mut tree, mut services, env) = setup_tree(&make_btn(false), bounds);
    let mut device = DeviceEventState::default();

    move_mouse(&mut device, &mut tree, [40.0, 30.0], env, &mut services);
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    // Secondary (non-target) press & release while Primary is held must NOT drop Primary lease.
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Right,
        env,
        &mut services,
    );
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Right,
        env,
        &mut services,
    );
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert_eq!(*click_count.lock().expect("click lock"), 1);

    // disabled: false -> true mid-press must cancel without firing on_click.
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    tree.update(&make_btn(true), env, &mut services);
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert_eq!(*click_count.lock().expect("click lock"), 1);

    // 2. DragArea: CaptureLost cancels active Dragging and fires on_drag_cancel (never on_drag_end).
    let cancels = Arc::new(Mutex::new(Vec::<DragEvent>::new()));
    let ends = Arc::new(Mutex::new(Vec::<DragEvent>::new()));
    let cancels_cb = Arc::clone(&cancels);
    let ends_cb = Arc::clone(&ends);

    let drag_view = Empty::new()
        .sized_px(100.0, 60.0)
        .drag_area()
        .threshold(2.0)
        .on_drag_cancel(move |ev| cancels_cb.lock().expect("cancels lock").push(ev))
        .on_drag_end(move |ev| ends_cb.lock().expect("ends lock").push(ev));

    let (mut drag_tree, mut drag_services, drag_env) = setup_tree(&drag_view, bounds);
    let mut drag_dev = DeviceEventState::default();

    move_mouse(
        &mut drag_dev,
        &mut drag_tree,
        [10.0, 10.0],
        drag_env,
        &mut drag_services,
    );
    press_mouse(
        &mut drag_dev,
        &mut drag_tree,
        PhysicalMouseButton::Left,
        drag_env,
        &mut drag_services,
    );
    move_mouse(
        &mut drag_dev,
        &mut drag_tree,
        [30.0, 20.0],
        drag_env,
        &mut drag_services,
    );
    // Window focus loss triggers CaptureLost on the active drag holder.
    let _ = input::window_focus_lost(&mut drag_tree, drag_env, &mut drag_services);
    let _ = input::window_focus_gained(&mut drag_tree, drag_env, &mut drag_services);
    release_mouse(
        &mut drag_dev,
        &mut drag_tree,
        PhysicalMouseButton::Left,
        drag_env,
        &mut drag_services,
    );

    let cancel_list = cancels.lock().expect("cancels lock");
    assert_eq!(cancel_list.len(), 1);
    assert_approx(cancel_list[0].delta, [0.0, 0.0], "cancel delta");
    assert_approx(cancel_list[0].total_delta, [20.0, 10.0], "cancel total");
    assert!(ends.lock().expect("ends lock").is_empty());
}

#[test]
fn nested_scroll_views_shared_state_reentrant_callback_and_plain_renderer() {
    // 1. Nested ScrollView edge propagation + Shared ScrollState external update via poll & update
    //    + reentrant `state.offset()` and `state.set_offset(...)` inside `on_scroll` (deadlock-free).
    let inner_state = ScrollState::new();
    let outer_state = ScrollState::new();
    let reentrant_seen = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
    let reentrant_snap_to_bottom = Arc::new(Mutex::new(false));

    let make_nested = || {
        let inner_cb_state = inner_state.clone();
        let seen_cb = Arc::clone(&reentrant_seen);
        let snap_cb = Arc::clone(&reentrant_snap_to_bottom);

        let inner_content = Graphic::new(ShapeStyle::rect().fill(Color::from_hex(0x33_AA_77)))
            .sized_px(120.0, 200.0);
        let inner_scroll = inner_content
            .scroll_vertical()
            .state(inner_state.clone())
            .on_scroll(move |metrics| {
                // Deadlock safety: reading AND writing ScrollState inside on_scroll must never deadlock.
                let cur = inner_cb_state.offset();
                assert_eq!(cur, metrics.offset);
                seen_cb.lock().expect("seen lock").push(cur);
                if *snap_cb.lock().expect("snap lock") {
                    inner_cb_state.set_offset(ScrollOffset::new(0.0, 100.0));
                }
            })
            .sized_px(120.0, 100.0);

        let outer_content = column()
            .child(inner_scroll)
            .child(
                Graphic::new(ShapeStyle::rect().fill(Color::from_hex(0x44_55_AA)))
                    .sized_px(120.0, 260.0),
            );

        outer_content
            .scroll_vertical()
            .state(outer_state.clone())
            .sized_px(120.0, 120.0)
    };

    let viewport = Bounds::xy(120.0, 120.0);
    let (mut tree, mut services, env) = setup_tree(&make_nested(), viewport);
    let mut device = DeviceEventState::default();

    // Inner max_offset = 200 - 100 = 100; outer max_offset = 360 - 120 = 240.
    assert_eq!(
        inner_state.metrics().max_offset(),
        ScrollOffset::new(0.0, 100.0)
    );
    assert_eq!(
        outer_state.metrics().max_offset(),
        ScrollOffset::new(0.0, 240.0)
    );

    // Scroll down by 40px over inner viewport -> inner consumes it, outer stays at 0.
    let eff1 = dispatch_wheel(
        &mut device,
        &mut tree,
        [40.0, 40.0],
        ScrollDelta::PixelDelta([0.0, -40.0]),
        env,
        &mut services,
    );
    assert_eq!(eff1.propagation, Propagation::Stop);
    assert_eq!(inner_state.offset(), ScrollOffset::new(0.0, 40.0));
    assert_eq!(outer_state.offset(), ScrollOffset::ZERO);
    layout::layout(&mut tree, viewport, env, &mut services);

    // Enable reentrant `set_offset(100.0)` inside `on_scroll` on the next scroll event!
    *reentrant_snap_to_bottom.lock().expect("snap lock") = true;
    let eff2 = dispatch_wheel(
        &mut device,
        &mut tree,
        [40.0, 40.0],
        ScrollDelta::PixelDelta([0.0, -10.0]),
        env,
        &mut services,
    );
    assert_eq!(eff2.propagation, Propagation::Stop);
    // Callback observed 50.0, then reentrantly snapped inner_state to 100.0 without deadlocking!
    assert_eq!(
        *reentrant_seen.lock().expect("seen lock"),
        vec![ScrollOffset::new(0.0, 40.0), ScrollOffset::new(0.0, 50.0)]
    );
    assert_eq!(inner_state.offset(), ScrollOffset::new(0.0, 100.0));
    *reentrant_snap_to_bottom.lock().expect("snap lock") = false;
    layout::layout(&mut tree, viewport, env, &mut services);

    // Inner is now at bottom edge (100.0): scrolling down further propagates to outer!
    let eff3 = dispatch_wheel(
        &mut device,
        &mut tree,
        [40.0, 40.0],
        ScrollDelta::PixelDelta([0.0, -35.0]),
        env,
        &mut services,
    );
    assert_eq!(eff3.propagation, Propagation::Stop);
    assert_eq!(inner_state.offset(), ScrollOffset::new(0.0, 100.0));
    assert_eq!(outer_state.offset(), ScrollOffset::new(0.0, 35.0));

    // External ScrollState update via `poll` marks Dirty::LAYOUT without needing `tree.update`.
    outer_state.scroll_by(0.0, 25.0);
    let poll_summary = poll::poll(&mut tree, env, &mut services);
    assert!(poll_summary.dirty.contains(Dirty::LAYOUT));
    layout::layout(&mut tree, viewport, env, &mut services);
    assert_eq!(outer_state.offset(), ScrollOffset::new(0.0, 60.0));

    // External ScrollState update before `tree.update` is also picked up cleanly.
    inner_state.set_offset(ScrollOffset::new(0.0, 20.0));
    tree.update(&make_nested(), env, &mut services);
    layout::layout(&mut tree, viewport, env, &mut services);
    assert_eq!(inner_state.offset(), ScrollOffset::new(0.0, 20.0));

    // 2. Controlled (Always) vs Uncontrolled (Init) verification.
    let proposed = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
    let proposed_cb = Arc::clone(&proposed);
    let controlled = Empty::new()
        .sized_px(80.0, 300.0)
        .scroll_vertical()
        .offset(ScrollOffset::new(0.0, 25.0))
        .on_scroll(move |m| proposed_cb.lock().expect("proposed lock").push(m.offset));
    let (mut ctrl_tree, mut ctrl_services, ctrl_env) =
        setup_tree(&controlled, Bounds::xy(80.0, 100.0));
    let mut ctrl_dev = DeviceEventState::default();
    let ctrl_eff = dispatch_wheel(
        &mut ctrl_dev,
        &mut ctrl_tree,
        [20.0, 20.0],
        ScrollDelta::PixelDelta([0.0, -30.0]),
        ctrl_env,
        &mut ctrl_services,
    );
    assert_eq!(ctrl_eff.propagation, Propagation::Stop);
    assert_eq!(ctrl_eff.dirty, Dirty::empty());
    assert_eq!(
        *proposed.lock().expect("proposed lock"),
        vec![ScrollOffset::new(0.0, 55.0)]
    );

    let init_log = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
    let make_uncontrolled = || {
        let il = Arc::clone(&init_log);
        Empty::new()
            .sized_px(80.0, 300.0)
            .scroll_vertical()
            .initial_offset(ScrollOffset::new(0.0, 10.0))
            .on_scroll(move |m| il.lock().expect("init lock").push(m.offset))
    };
    let (mut init_tree, mut init_services, init_env) =
        setup_tree(&make_uncontrolled(), Bounds::xy(80.0, 100.0));
    let mut init_dev = DeviceEventState::default();
    let _ = dispatch_wheel(
        &mut init_dev,
        &mut init_tree,
        [20.0, 20.0],
        ScrollDelta::PixelDelta([0.0, -20.0]),
        init_env,
        &mut init_services,
    );
    // Rebuilding view with same `initial_offset(10.0)` preserves scrolled offset (30.0).
    init_tree.update(&make_uncontrolled(), init_env, &mut init_services);
    layout::layout(&mut init_tree, Bounds::xy(80.0, 100.0), init_env, &mut init_services);
    let _ = dispatch_wheel(
        &mut init_dev,
        &mut init_tree,
        [20.0, 20.0],
        ScrollDelta::PixelDelta([0.0, -15.0]),
        init_env,
        &mut init_services,
    );
    assert_eq!(
        *init_log.lock().expect("init lock"),
        vec![ScrollOffset::new(0.0, 30.0), ScrollOffset::new(0.0, 45.0)]
    );

    // 3. End-to-end PlainRenderer::render on normal nested ScrollViews AND zero-area ScrollView.
    let normal_scene = render::render(&mut tree, env, &mut services).expect("normal scroll render");
    assert!(
        normal_scene.pixel_masks.len() >= 2,
        "expected nested ScrollView clip masks, got {}",
        normal_scene.pixel_masks.len()
    );
    assert!(!normal_scene.phases[0].objects.is_empty());

    let zero_area_view = Graphic::new(ShapeStyle::rect().fill(Color::WHITE))
        .sized_px(80.0, 200.0)
        .scroll_vertical();
    let (mut zero_tree, mut zero_services, zero_env) =
        setup_tree(&zero_area_view, Bounds::xy(0.0, 0.0));
    let zero_scene = render::render(&mut zero_tree, zero_env, &mut zero_services)
        .expect("zero-area scroll render");
    assert_eq!(
        zero_scene.pixel_masks.len(),
        1,
        "zero-area ScrollView must emit explicit empty clip mask"
    );

    let (device_gpu, queue) = create_noop_device_and_queue();
    let target_tex = device_gpu.create_texture(&wgpu::TextureDescriptor {
        label: Some("function scroll integration test target"),
        size: wgpu::Extent3d {
            width: 128,
            height: 128,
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

    for mode in [PlacementMode::Atlas, PlacementMode::Dedicated] {
        let mut renderer = PlainRenderer::new(&device_gpu, &queue);
        renderer.set_placement_mode(mode);

        let make_target = || PlainTarget {
            region: TextureRegion::whole(&target_view, target_tex.format())
                .expect("whole target region"),
            logical_size: [128.0, 128.0],
            clear: wgpu::Color::TRANSPARENT,
            initial: None,
        };

        renderer
            .render(&normal_scene, make_target())
            .expect("PlainRenderer renders nested ScrollViews");
        let stats = renderer.stats();
        assert!(stats.mask_passes > 0, "{mode:?}: expected scroll mask passes");
        assert!(stats.draw_calls > 0, "{mode:?}: expected scroll draw calls");

        renderer
            .render(&zero_scene, make_target())
            .expect("PlainRenderer renders zero-area ScrollView cleanly");
    }
}

#[test]
fn key_area_preview_shortcut_tab_traversal_and_click_area_keyboard_activation() {
    let shortcuts = Arc::new(Mutex::new(0usize));
    let btn_a_clicks = Arc::new(Mutex::new(Vec::<ClickEvent>::new()));
    let btn_b_clicks = Arc::new(Mutex::new(Vec::<ClickEvent>::new()));
    let btn_a_focus = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
    let btn_b_focus = Arc::new(Mutex::new(Vec::<FocusChange>::new()));

    let shortcuts_cb = Arc::clone(&shortcuts);
    let a_clicks_cb = Arc::clone(&btn_a_clicks);
    let b_clicks_cb = Arc::clone(&btn_b_clicks);
    let a_focus_cb = Arc::clone(&btn_a_focus);
    let b_focus_cb = Arc::clone(&btn_b_focus);

    let btn_a = Empty::new()
        .sized_px(80.0, 40.0)
        .click_area()
        .focus_policy(FocusPolicy::TabStop)
        .on_click(move |ev| a_clicks_cb.lock().expect("a clicks").push(ev))
        .on_focus_change(move |fc| a_focus_cb.lock().expect("a focus").push(fc))
        .label("btn-a");

    let btn_b = Empty::new()
        .sized_px(80.0, 40.0)
        .click_area()
        .focus_policy(FocusPolicy::TabStop)
        .on_click(move |ev| b_clicks_cb.lock().expect("b clicks").push(ev))
        .on_focus_change(move |fc| b_focus_cb.lock().expect("b focus").push(fc))
        .label("btn-b");

    let root = row()
        .child(btn_a)
        .child(btn_b)
        .key_area()
        .focus_policy(FocusPolicy::Focusable)
        .auto_focus(true)
        .on_preview_key_down(move |key| {
            // Intercept Ctrl+K in capture phase; let Tab, Enter, Space, etc. continue.
            if key.ctrl_held() && matches!(key.logical_key(), Key::Character(c) if c == "k") {
                *shortcuts_cb.lock().expect("shortcuts lock") += 1;
                Propagation::Stop
            } else {
                Propagation::Continue
            }
        });

    let (mut tree, mut services, env) = setup_tree(&root, Bounds::xy(200.0, 60.0));
    let mut device = DeviceEventState::default();

    // 1. Ctrl+K is intercepted by root KeyArea preview handler.
    let eff = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::KeyK,
            logical_key: Key::Character("k".into()),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::CONTROL,
        },
        env,
        &mut services,
    );
    assert_eq!(eff.propagation, Propagation::Stop);
    assert_eq!(*shortcuts.lock().expect("shortcuts lock"), 1);

    // 2. Tab continues through KeyArea and moves focus to btn_a with Keyboard reason.
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Released(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert_eq!(
        *btn_a_focus.lock().expect("a focus"),
        vec![FocusChange::new(Presence::Direct, FocusReason::Keyboard)]
    );
    assert!(btn_a_focus.lock().expect("a focus")[0].is_focus_visible());

    // 3. Ctrl+K still intercepts even when focus is on descendant btn_a!
    let eff_desc = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::KeyK,
            logical_key: Key::Character("k".into()),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::CONTROL,
        },
        env,
        &mut services,
    );
    assert_eq!(eff_desc.propagation, Propagation::Stop);
    assert_eq!(*shortcuts.lock().expect("shortcuts lock"), 2);

    // 4. Enter activates btn_a once; repeated Enter is suppressed.
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Enter,
            logical_key: Key::Named(NamedKey::Enter),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Enter,
            logical_key: Key::Named(NamedKey::Enter),
            state: ElementState::Pressed(0),
            repeat: true,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Enter,
            logical_key: Key::Named(NamedKey::Enter),
            state: ElementState::Released(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert_eq!(btn_a_clicks.lock().expect("a clicks").len(), 1);
    assert_eq!(btn_a_clicks.lock().expect("a clicks")[0].position, None);

    // 5. Space press + repeat + release activates btn_a on release.
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Space,
            logical_key: Key::Character(" ".into()),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let repeat_eff = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Space,
            logical_key: Key::Character(" ".into()),
            state: ElementState::Pressed(0),
            repeat: true,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert_eq!(repeat_eff.propagation, Propagation::Stop);
    assert_eq!(btn_a_clicks.lock().expect("a clicks").len(), 1);
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Space,
            logical_key: Key::Character(" ".into()),
            state: ElementState::Released(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert_eq!(btn_a_clicks.lock().expect("a clicks").len(), 2);

    // 6. Space press on btn_a, then Tab moves focus to btn_b, then Space release cancels btn_a!
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Space,
            logical_key: Key::Character(" ".into()),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Released(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Space,
            logical_key: Key::Character(" ".into()),
            state: ElementState::Released(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert_eq!(
        btn_a_clicks.lock().expect("a clicks").len(),
        2,
        "Space must cancel when btn_a loses focus before release"
    );
    assert!(btn_b_clicks.lock().expect("b clicks").is_empty());
    assert_eq!(
        *btn_b_focus.lock().expect("b focus"),
        vec![FocusChange::new(Presence::Direct, FocusReason::Keyboard)]
    );

    // 7. Enter now activates btn_b.
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Enter,
            logical_key: Key::Named(NamedKey::Enter),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert_eq!(btn_b_clicks.lock().expect("b clicks").len(), 1);
}

#[test]
fn event_sender_ext_wired_into_click_and_hover_inside_component_pod() {
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Msg {
        Hovered(Presence),
        PointerMoved,
        Clicked,
        SideEffectZeroArg,
    }

    struct InteractiveComponent {
        received: Arc<Mutex<Vec<Msg>>>,
    }

    impl Component for InteractiveComponent {
        type Message = Msg;

        fn update(&mut self, message: Msg, _ctx: &ModelContext<'_>, _events: &EventSender<Msg>) {
            self.received.lock().expect("received lock").push(message);
        }

        fn view(&mut self, _ctx: &ModelContext<'_>, events: EventSender<Msg>) -> impl View {
            // Wire `emit`, `emit_any`, and `map` directly into HoverArea & ClickArea callbacks.
            let emit_zero_arg = events.emit(Msg::SideEffectZeroArg);
            let on_click_any = events.emit_any::<ClickEvent>(Msg::Clicked);

            let interactive_box = Empty::new()
                .sized_px(120.0, 80.0)
                .hover_area()
                .on_hover_change(events.map(Msg::Hovered))
                .on_pointer_move(events.emit_any(Msg::PointerMoved))
                .click_area()
                .on_click(move |ev| {
                    on_click_any(ev);
                    emit_zero_arg();
                });

            Window::new(interactive_box)
        }
    }

    let received = Arc::new(Mutex::new(Vec::new()));
    let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
        .expect("noop gpu initializes");
    let mut adapter = Adapter::new(App::new(
        ComponentPod::new(InteractiveComponent {
            received: Arc::clone(&received),
        }),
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

    // Adapter::device_event runs its own DeviceEventState internally, so pass raw stateless events.
    let moved = DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::Moved {
            position: [30.0, 30.0],
        }),
    });
    adapter.device_event(&event_loop, window, moved);

    let pressed = DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::ButtonInput {
            state: ElementState::Pressed(0),
            button: PhysicalMouseButton::Left,
        }),
    });
    adapter.device_event(&event_loop, window, pressed);

    let released = DeviceEvent::stateless(DeviceEventData::MouseInput {
        dragging_from_primary: None,
        dragging_from_secondary: None,
        dragging_from_middle: None,
        event: Some(MouseInput::ButtonInput {
            state: ElementState::Released(0),
            button: PhysicalMouseButton::Left,
        }),
    });
    adapter.device_event(&event_loop, window, released);

    assert_eq!(proxy.drain_commands(), [()]);
    adapter.ui_command(&event_loop, ());

    let msgs = received.lock().expect("received lock");
    assert!(
        msgs.contains(&Msg::Hovered(Presence::Direct)),
        "expected HoverArea map(Msg::Hovered(Direct)), got {msgs:?}"
    );
    assert!(
        msgs.contains(&Msg::PointerMoved),
        "expected HoverArea emit_any(Msg::PointerMoved), got {msgs:?}"
    );
    assert!(
        msgs.contains(&Msg::Clicked),
        "expected ClickArea emit_any(Msg::Clicked), got {msgs:?}"
    );
    assert!(
        msgs.contains(&Msg::SideEffectZeroArg),
        "expected emit(Msg::SideEffectZeroArg), got {msgs:?}"
    );
}

fn move_mouse_eff(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    pos: [f32; 2],
    env: FrameEnv,
    services: &mut Services,
) -> InputEffect {
    let ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: pos }),
        }))
        .expect("mouse move event");
    input::input(tree, &ev, env, services)
}

fn press_mouse_eff(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    button: PhysicalMouseButton,
    env: FrameEnv,
    services: &mut Services,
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
        .expect("mouse press event");
    input::input(tree, &ev, env, services)
}

fn release_mouse_eff(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    button: PhysicalMouseButton,
    env: FrameEnv,
    services: &mut Services,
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
        .expect("mouse release event");
    input::input(tree, &ev, env, services)
}

/// Custom [`Visual`] delegating geometry/painting to a [`ShapeStyle`] while recording
/// every `paint()` invocation along with the resolved state snapshot and version tag.
#[derive(Clone)]
struct RecordingVisual<S: Copy + PartialEq + 'static> {
    state: S,
    tag: u32,
    shape: ShapeStyle,
    paints: Arc<Mutex<Vec<(S, u32)>>>,
}

impl<S: Copy + PartialEq + 'static> PartialEq for RecordingVisual<S> {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state && self.tag == other.tag && self.shape == other.shape
    }
}

impl<S: Copy + PartialEq + Send + Sync + 'static> Visual for RecordingVisual<S> {
    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
        self.paints
            .lock()
            .expect("paints lock")
            .push((self.state, self.tag));
        self.shape.paint(bounds, ctx, sink);
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.shape.hit_test(bounds, ray, ctx)
    }

    fn clip_mask(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Option<Mask> {
        self.shape.clip_mask(bounds, ctx)
    }
}

#[test]
fn prelude_visual_and_clip_chaining_with_hit_shape_override() {
    // 1. All 4 state types + `.visual(...)` + `.clip(bool)` compose via `prelude::*`
    //    alongside `ModelExt::clip_with` / `clip_rect` / `clip_rounded` with zero ambiguity.
    let click_v: ClickArea<Empty, ShapeStyle, ShapeStyle> = Empty::new()
        .click_area()
        .visual(|s: ClickState| {
            let color = if s.pressed {
                Color::from_hex(0x11_44_99)
            } else if s.hovered {
                Color::from_hex(0x33_77_DD)
            } else {
                Color::from_hex(0x22_55_BB)
            };
            ShapeStyle::rounded(20.0).fill(color)
        })
        .clip(true);
    let _click_clip_with: Clip<ClickArea<Empty, ShapeStyle, ShapeStyle>, ShapeStyle> =
        click_v.clone().clip_with(ShapeStyle::circle());
    let _click_clip_rect: Clip<ClickArea<Empty, ShapeStyle, ShapeStyle>, ShapeStyle> =
        click_v.clone().clip_rect();
    let _click_clip_rounded: Clip<ClickArea<Empty, ShapeStyle, ShapeStyle>, ShapeStyle> =
        click_v.clip_rounded(12.0);

    let hover_v: HoverArea<Empty, ShapeStyle, ShapeStyle> = Empty::new()
        .hover_area()
        .visual(|s: HoverState| {
            ShapeStyle::rounded(16.0).fill(if s.hovered { Color::WHITE } else { Color::BLACK })
        })
        .clip(true);
    let _hover_clip_rounded: Clip<HoverArea<Empty, ShapeStyle, ShapeStyle>, ShapeStyle> =
        hover_v.clip_rounded(8.0);

    let drag_v: DragArea<Empty, ShapeStyle, ShapeStyle> = Empty::new()
        .drag_area()
        .visual(|s: DragState| {
            ShapeStyle::rounded(12.0).fill(if s.dragging { Color::WHITE } else { Color::BLACK })
        })
        .clip(true);
    let _drag_clip_rect: Clip<DragArea<Empty, ShapeStyle, ShapeStyle>, ShapeStyle> =
        drag_v.clip_rect();

    let key_v: KeyArea<Empty, ShapeStyle> = Empty::new()
        .key_area()
        .visual(|s: KeyState| {
            ShapeStyle::rounded(10.0).fill(if s.focus_visible {
                Color::WHITE
            } else {
                Color::BLACK
            })
        })
        .clip(true);
    let _key_clip_with: Clip<KeyArea<Empty, ShapeStyle>, ShapeStyle> =
        key_v.clip_with(ShapeStyle::rect());

    // 2. Default `.visual(|_| ShapeStyle::rounded(20.0)...)` + `.clip(true)`:
    //    corner (2, 2) outside the 20px radius fails hit_test AND render emits a clip mask.
    let default_clicks = Arc::new(Mutex::new(0usize));
    let dc = Arc::clone(&default_clicks);
    let rounded_default = Empty::new()
        .sized_px(100.0, 100.0)
        .click_area()
        .visual(|s: ClickState| {
            ShapeStyle::rounded(20.0).fill(if s.pressed { Color::BLACK } else { Color::WHITE })
        })
        .clip(true)
        .on_click(move |_| *dc.lock().expect("dc lock") += 1);

    let bounds = Bounds::xy(100.0, 100.0);
    let (mut tree, mut services, env) = setup_tree(&rounded_default, bounds);
    let scene = render::render(&mut tree, env, &mut services).expect("rounded render");
    assert_eq!(scene.phases[0].objects.len(), 1);
    assert_eq!(scene.pixel_masks.len(), 1);

    let mut device = DeviceEventState::default();
    move_mouse(&mut device, &mut tree, [2.0, 2.0], env, &mut services);
    press_mouse(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    release_mouse(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    assert_eq!(
        *default_clicks.lock().expect("dc lock"),
        0,
        "corner outside rounded(20.0) visual must fail hit_test"
    );

    move_mouse(&mut device, &mut tree, [50.0, 50.0], env, &mut services);
    press_mouse(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    release_mouse(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    assert_eq!(*default_clicks.lock().expect("dc lock"), 1);

    // 3. Explicit `with_hit_shape` overrides BOTH hit_test and clip mask over `.visual(...)`:
    //    (a) rect hit_shape over rounded(20.0) visual -> corner (2, 2) succeeds!
    let rect_override_clicks = Arc::new(Mutex::new(0usize));
    let roc = Arc::clone(&rect_override_clicks);
    let rect_override = ClickArea::with_hit_shape(Empty::new().sized_px(100.0, 100.0), ShapeStyle::rect())
        .visual(|_: ClickState| ShapeStyle::rounded(20.0).fill(Color::WHITE))
        .clip(true)
        .on_click(move |_| *roc.lock().expect("roc lock") += 1);
    let (mut tree2, mut services2, env2) = setup_tree(&rect_override, bounds);
    let scene2 = render::render(&mut tree2, env2, &mut services2).expect("override render");
    assert_eq!(scene2.pixel_masks.len(), 1);

    let mut device2 = DeviceEventState::default();
    move_mouse(&mut device2, &mut tree2, [2.0, 2.0], env2, &mut services2);
    press_mouse(&mut device2, &mut tree2, PhysicalMouseButton::Left, env2, &mut services2);
    release_mouse(&mut device2, &mut tree2, PhysicalMouseButton::Left, env2, &mut services2);
    assert_eq!(
        *rect_override_clicks.lock().expect("roc lock"),
        1,
        "explicit rect hit_shape must override rounded visual hit_test"
    );

    //    (b) circle hit_shape over rect visual -> clips child click at corner (2, 2)!
    let child_clicks = Arc::new(Mutex::new(0usize));
    let cc = Arc::clone(&child_clicks);
    let circle_override = ClickArea::with_hit_shape(
        Empty::new()
            .sized_px(100.0, 100.0)
            .click_area()
            .on_click(move |_| *cc.lock().expect("cc lock") += 1),
        ShapeStyle::circle(),
    )
    .visual(|_: ClickState| ShapeStyle::rect().fill(Color::WHITE))
    .clip(true);
    let (mut tree3, mut services3, env3) = setup_tree(&circle_override, bounds);
    let mut device3 = DeviceEventState::default();
    move_mouse(&mut device3, &mut tree3, [2.0, 2.0], env3, &mut services3);
    press_mouse(&mut device3, &mut tree3, PhysicalMouseButton::Left, env3, &mut services3);
    release_mouse(&mut device3, &mut tree3, PhysicalMouseButton::Left, env3, &mut services3);
    assert_eq!(
        *child_clicks.lock().expect("cc lock"),
        0,
        "explicit circle hit_shape with clip(true) must clip corner hits to child"
    );
    move_mouse(&mut device3, &mut tree3, [50.0, 50.0], env3, &mut services3);
    press_mouse(&mut device3, &mut tree3, PhysicalMouseButton::Left, env3, &mut services3);
    release_mouse(&mut device3, &mut tree3, PhysicalMouseButton::Left, env3, &mut services3);
    assert_eq!(*child_clicks.lock().expect("cc lock"), 1);
}

#[test]
fn click_area_visual_state_transitions_and_zero_component_rebuild() {
    // Part A: Exact Dirty::RENDER transitions, drag-out/drag-in while pressed, Space + focus loss,
    // PartialEq closure cache hit, and disabled(true) flag clearing.
    let paints = Arc::new(Mutex::new(Vec::<(ClickState, u32)>::new()));
    let make_pair = |disabled_a: bool, tag_a: u32| {
        let paints_a = Arc::clone(&paints);
        let btn_a = Empty::new()
            .sized_px(80.0, 60.0)
            .click_area()
            .disabled(disabled_a)
            .visual(move |state: ClickState| RecordingVisual {
                state,
                tag: tag_a,
                shape: ShapeStyle::rounded(8.0).fill(Color::from_hex(0x33_77_DD)),
                paints: Arc::clone(&paints_a),
            })
            .label("btn-a");
        let btn_b = Empty::new()
            .sized_px(80.0, 60.0)
            .click_area()
            .label("btn-b");
        row().child(btn_a).child(btn_b)
    };

    let bounds = Bounds::xy(200.0, 100.0);
    let (mut tree, mut services, env) = setup_tree(&make_pair(false, 1), bounds);
    let _ = render::render(&mut tree, env, &mut services).expect("initial render");
    assert_eq!(*paints.lock().expect("paints"), vec![(ClickState::default(), 1)]);

    // Brand-new closure producing an `==` Visual returns Dirty::empty() (no redundant redraw).
    tree.update(&make_pair(false, 1), env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("equal update render");
    assert_eq!(paints.lock().expect("paints").len(), 1);

    let mut device = DeviceEventState::default();

    // 1. Hover enter -> Dirty::RENDER; hover leave -> Dirty::RENDER (no tree.update needed!).
    let enter_eff = move_mouse_eff(&mut device, &mut tree, [40.0, 30.0], env, &mut services);
    assert!(enter_eff.dirty.contains(Dirty::RENDER));
    assert!(!enter_eff.dirty.contains(Dirty::LAYOUT));
    let _ = render::render(&mut tree, env, &mut services).expect("hover enter render");
    assert_eq!(
        paints.lock().expect("paints").last().copied(),
        Some((
            ClickState {
                hovered: true,
                ..ClickState::default()
            },
            1
        ))
    );

    let leave_eff = move_mouse_eff(&mut device, &mut tree, [180.0, 90.0], env, &mut services);
    assert!(leave_eff.dirty.contains(Dirty::RENDER));
    assert!(!leave_eff.dirty.contains(Dirty::LAYOUT));
    let _ = render::render(&mut tree, env, &mut services).expect("hover leave render");
    assert_eq!(
        paints.lock().expect("paints").last().copied(),
        Some((ClickState::default(), 1))
    );

    // 2. Press inside -> pressed = true; drag outside -> pressed = false (Dirty::RENDER);
    //    drag back inside -> pressed = true (Dirty::RENDER); release -> pressed = false.
    let _ = move_mouse_eff(&mut device, &mut tree, [40.0, 30.0], env, &mut services);
    let press_eff = press_mouse_eff(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert!(press_eff.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut tree, env, &mut services).expect("press render");
    let st_pressed = paints.lock().expect("paints").last().copied().expect("state").0;
    assert!(st_pressed.pressed);
    assert!(st_pressed.hovered);
    assert!(st_pressed.focused);
    assert!(!st_pressed.focus_visible);

    let drag_out_eff = move_mouse_eff(&mut device, &mut tree, [190.0, 90.0], env, &mut services);
    assert!(drag_out_eff.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut tree, env, &mut services).expect("drag out render");
    assert!(!paints.lock().expect("paints").last().copied().expect("state").0.pressed);

    let drag_in_eff = move_mouse_eff(&mut device, &mut tree, [35.0, 25.0], env, &mut services);
    assert!(drag_in_eff.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut tree, env, &mut services).expect("drag in render");
    assert!(paints.lock().expect("paints").last().copied().expect("state").0.pressed);

    let rel_eff = release_mouse_eff(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert!(rel_eff.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut tree, env, &mut services).expect("release render");
    assert!(!paints.lock().expect("paints").last().copied().expect("state").0.pressed);

    // 3. Space press while focused -> pressed = true; focus loss (Tab to btn_b) -> pressed = false.
    let _ = move_mouse_eff(&mut device, &mut tree, [195.0, 95.0], env, &mut services);
    let _ = press_mouse_eff(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    let _ = release_mouse_eff(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("blur render");

    let tab_to_a = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert!(tab_to_a.dirty.contains(Dirty::RENDER));
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Released(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let _ = render::render(&mut tree, env, &mut services).expect("tab focus render");
    assert_eq!(
        paints.lock().expect("paints").last().copied(),
        Some((
            ClickState {
                focused: true,
                focus_visible: true,
                ..ClickState::default()
            },
            1
        ))
    );

    let space_down = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Space,
            logical_key: Key::Character(" ".into()),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert!(space_down.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut tree, env, &mut services).expect("space down render");
    assert_eq!(
        paints.lock().expect("paints").last().copied(),
        Some((
            ClickState {
                pressed: true,
                focused: true,
                focus_visible: true,
                ..ClickState::default()
            },
            1
        ))
    );

    // Tab moves focus to btn_b while Space is still held -> btn_a loses focus and clears pressed!
    let tab_to_b = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    assert!(tab_to_b.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut tree, env, &mut services).expect("focus loss render");
    assert_eq!(
        paints.lock().expect("paints").last().copied(),
        Some((ClickState::default(), 1))
    );

    // 4. Hover + press btn_a, then set disabled(true) -> forces all other ClickState flags to false.
    let _ = move_mouse_eff(&mut device, &mut tree, [40.0, 30.0], env, &mut services);
    let _ = press_mouse_eff(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    tree.update(&make_pair(true, 1), env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("disabled render");
    assert_eq!(
        paints.lock().expect("paints").last().copied(),
        Some((
            ClickState {
                hovered: false,
                pressed: false,
                focused: false,
                focus_visible: false,
                disabled: true,
            },
            1
        ))
    );

    // Part B: Inside ComponentPod + Adapter, hover enter/leave and press/release repaint visuals
    // with ZERO `Component::view` rebuilds.
    struct StatefulButtonComponent {
        view_calls: Arc<AtomicUsize>,
        paints: Arc<Mutex<Vec<(ClickState, u32)>>>,
    }

    impl Component for StatefulButtonComponent {
        type Message = ();

        fn update(&mut self, _msg: (), _ctx: &ModelContext<'_>, _events: &EventSender<()>) {}

        fn view(&mut self, _ctx: &ModelContext<'_>, _events: EventSender<()>) -> impl View {
            self.view_calls.fetch_add(1, Ordering::Relaxed);
            let paints = Arc::clone(&self.paints);
            Window::new(Stack::new().positioned(
                Empty::new()
                    .sized_px(100.0, 60.0)
                    .click_area()
                    .visual(move |state: ClickState| RecordingVisual {
                        state,
                        tag: 1,
                        shape: ShapeStyle::rounded(6.0).fill(if state.hovered {
                            Color::WHITE
                        } else {
                            Color::BLACK
                        }),
                        paints: Arc::clone(&paints),
                    }),
                Some(0.0),
                Some(0.0),
                None,
                None,
            ))
        }
    }

    let view_calls = Arc::new(AtomicUsize::new(0));
    let comp_paints = Arc::new(Mutex::new(Vec::new()));
    let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
        .expect("noop gpu initializes");
    let mut adapter = Adapter::new(App::new(
        ComponentPod::new(StatefulButtonComponent {
            view_calls: Arc::clone(&view_calls),
            paints: Arc::clone(&comp_paints),
        }),
        gpu,
    ));
    let event_loop = HeadlessEventLoop::new();
    let proxy = HeadlessEventLoopProxy::new();
    adapter.init(Box::new(proxy), &event_loop);
    adapter.resumed(&event_loop);
    adapter.create_surface(&event_loop);
    let [window]: [_; 1] = event_loop
        .created_window_ids()
        .try_into()
        .expect("single window");
    adapter.render(window);
    assert_eq!(view_calls.load(Ordering::Relaxed), 1);

    let send_move = |adapter: &mut Adapter<_>, pos: [f32; 2]| {
        adapter.device_event(
            &event_loop,
            window,
            DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }),
        );
        adapter.render(window);
    };

    send_move(&mut adapter, [40.0, 30.0]);
    send_move(&mut adapter, [500.0, 500.0]);

    assert_eq!(
        view_calls.load(Ordering::Relaxed),
        1,
        "hover enter/leave visual updates must require zero Component::view rebuilds"
    );
    let states: Vec<bool> = comp_paints
        .lock()
        .expect("comp_paints")
        .iter()
        .map(|(s, _)| s.hovered)
        .collect();
    assert_eq!(states, vec![false, true, false]);
}

#[test]
fn click_area_wrapping_drag_area_capture_upgrade_updates_both_visuals() {
    let click_paints = Arc::new(Mutex::new(Vec::<(ClickState, u32)>::new()));
    let drag_paints = Arc::new(Mutex::new(Vec::<(DragState, u32)>::new()));
    let clicks = Arc::new(Mutex::new(0usize));

    let make_view = |drag_disabled: bool| {
        let cp = Arc::clone(&click_paints);
        let dp = Arc::clone(&drag_paints);
        let cl = Arc::clone(&clicks);
        Empty::new()
            .sized_px(120.0, 80.0)
            .drag_area()
            .threshold(6.0)
            .disabled(drag_disabled)
            .visual(move |state: DragState| RecordingVisual {
                state,
                tag: 1,
                shape: ShapeStyle::rounded(8.0).fill(Color::from_hex(0x44_AA_66)),
                paints: Arc::clone(&dp),
            })
            .click_area()
            .visual(move |state: ClickState| RecordingVisual {
                state,
                tag: 1,
                shape: ShapeStyle::rounded(8.0).fill(Color::from_hex(0x22_55_AA)),
                paints: Arc::clone(&cp),
            })
            .on_click(move |_| *cl.lock().expect("clicks lock") += 1)
    };

    let bounds = Bounds::xy(120.0, 80.0);
    let (mut tree, mut services, env) = setup_tree(&make_view(false), bounds);
    let _ = render::render(&mut tree, env, &mut services).expect("initial render");
    assert_eq!(
        click_paints.lock().expect("cp").last().copied(),
        Some((ClickState::default(), 1))
    );
    assert_eq!(
        drag_paints.lock().expect("dp").last().copied(),
        Some((DragState::default(), 1))
    );

    let mut device = DeviceEventState::default();

    // 1. Hover inside -> both hovered.
    let _ = move_mouse_eff(&mut device, &mut tree, [40.0, 40.0], env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("hover render");
    assert!(click_paints.lock().expect("cp").last().expect("c").0.hovered);
    assert!(drag_paints.lock().expect("dp").last().expect("d").0.hovered);

    // 2. Press inside -> DragArea becomes pending, outer ClickArea becomes pressed!
    let _ = press_mouse_eff(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("press render");
    assert!(
        click_paints.lock().expect("cp").last().expect("c").0.pressed,
        "ClickArea must show pressed while DragArea is pending"
    );
    let ds_pending = drag_paints.lock().expect("dp").last().expect("d").0;
    assert!(ds_pending.pending);
    assert!(!ds_pending.dragging);

    // 3. Move past threshold (6px -> +15px): DragArea upgrades to Exclusive ->
    //    CaptureLost clears ClickArea's pressed visual AND upgrades DragArea pending -> dragging!
    let upgrade_eff = move_mouse_eff(&mut device, &mut tree, [55.0, 40.0], env, &mut services);
    assert!(upgrade_eff.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut tree, env, &mut services).expect("upgrade render");
    assert!(
        !click_paints.lock().expect("cp").last().expect("c").0.pressed,
        "CaptureLost must clear outer ClickArea's pressed visual"
    );
    let ds_dragging = drag_paints.lock().expect("dp").last().expect("d").0;
    assert!(!ds_dragging.pending);
    assert!(ds_dragging.dragging);

    // 4. Disable DragArea mid-drag -> forces all other DragState flags to false.
    tree.update(&make_view(true), env, &mut services);
    let _ = render::render(&mut tree, env, &mut services).expect("disabled drag render");
    assert_eq!(
        drag_paints.lock().expect("dp").last().copied(),
        Some((
            DragState {
                hovered: false,
                pending: false,
                dragging: false,
                disabled: true,
            },
            1
        ))
    );

    // Release must not fire on_click on outer ClickArea.
    let _ = release_mouse_eff(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    assert_eq!(*clicks.lock().expect("clicks lock"), 0);
}

#[test]
fn hover_and_key_area_visual_focus_visible_hit_policy_and_clip() {
    // 1. KeyArea with `clip(true)` preserves `hit_policy.hits_self()` for BOTH
    //    PASSTHROUGH (hits_self = false) and OPAQUE (hits_self = true), while clipping children.
    let passthrough_focus = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
    let pf = Arc::clone(&passthrough_focus);
    let inner_clicks = Arc::new(Mutex::new(0usize));
    let ic = Arc::clone(&inner_clicks);

    let passthrough_key = KeyArea::new(
        Empty::new()
            .sized_px(100.0, 100.0)
            .click_area()
            .on_click(move |_| *ic.lock().expect("ic") += 1),
    )
    .hit_policy(HitPolicy::PASSTHROUGH)
    .focus_policy(FocusPolicy::Focusable)
    .visual(|s: KeyState| {
        ShapeStyle::circle().fill(if s.focused { Color::WHITE } else { Color::BLACK })
    })
    .clip(true)
    .on_focus_change(move |fc| pf.lock().expect("pf").push(fc));

    let bounds = Bounds::xy(100.0, 100.0);
    let (mut ptree, mut pservices, penv) = setup_tree(&passthrough_key, bounds);
    let pscene = render::render(&mut ptree, penv, &mut pservices).expect("passthrough render");
    assert_eq!(pscene.pixel_masks.len(), 1);
    let mut pdev = DeviceEventState::default();

    // Corner (2, 2) outside circle is clipped away from child ClickArea.
    move_mouse(&mut pdev, &mut ptree, [2.0, 2.0], penv, &mut pservices);
    press_mouse(&mut pdev, &mut ptree, PhysicalMouseButton::Left, penv, &mut pservices);
    release_mouse(&mut pdev, &mut ptree, PhysicalMouseButton::Left, penv, &mut pservices);
    assert_eq!(*inner_clicks.lock().expect("ic"), 0);

    // Center (50, 50) reaches child ClickArea.
    move_mouse(&mut pdev, &mut ptree, [50.0, 50.0], penv, &mut pservices);
    press_mouse(&mut pdev, &mut ptree, PhysicalMouseButton::Left, penv, &mut pservices);
    release_mouse(&mut pdev, &mut ptree, PhysicalMouseButton::Left, penv, &mut pservices);
    assert_eq!(*inner_clicks.lock().expect("ic"), 1);

    // Passthrough KeyArea wrapping a non-hitting Empty leaf: clicking center does NOT directly
    // focus KeyArea because `clip(true)` preserved `hits_self() == false`!
    let direct_focus = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
    let df = Arc::clone(&direct_focus);
    let passthrough_empty = KeyArea::new(Empty::new().sized_px(100.0, 100.0))
        .hit_policy(HitPolicy::PASSTHROUGH)
        .focus_policy(FocusPolicy::Focusable)
        .visual(|_: KeyState| ShapeStyle::circle().fill(Color::WHITE))
        .clip(true)
        .on_focus_change(move |fc| df.lock().expect("df").push(fc));
    let (mut petree, mut peservices, peenv) = setup_tree(&passthrough_empty, bounds);
    let mut pedev = DeviceEventState::default();
    move_mouse(&mut pedev, &mut petree, [50.0, 50.0], peenv, &mut peservices);
    press_mouse(&mut pedev, &mut petree, PhysicalMouseButton::Left, peenv, &mut peservices);
    release_mouse(&mut pedev, &mut petree, PhysicalMouseButton::Left, peenv, &mut peservices);
    assert!(
        direct_focus.lock().expect("df").is_empty(),
        "PASSTHROUGH KeyArea with clip(true) must preserve hits_self() == false"
    );

    // 2. OPAQUE KeyArea with `clip(true)` + `FocusPolicy::TabStop`:
    //    pointer click -> focused=true, focus_visible=false;
    //    Tab -> focused=true, focus_visible=true;
    //    disabled(true) -> focused=false, focus_visible=false, disabled=true.
    let key_paints = Arc::new(Mutex::new(Vec::<(KeyState, u32)>::new()));
    let make_opaque_key = |disabled: bool| {
        let kp = Arc::clone(&key_paints);
        Stack::new()
            .positioned(
                Empty::new()
                    .sized_px(100.0, 100.0)
                    .key_area()
                    .focus_policy(FocusPolicy::TabStop)
                    .disabled(disabled)
                    .visual(move |state: KeyState| RecordingVisual {
                        state,
                        tag: 1,
                        shape: ShapeStyle::rounded(20.0).fill(Color::from_hex(0x44_66_CC)),
                        paints: Arc::clone(&kp),
                    })
                    .clip(true),
                Some(0.0),
                Some(0.0),
                None,
                None,
            )
            .sized_px(140.0, 140.0)
    };

    let (mut ktree, mut kservices, kenv) = setup_tree(&make_opaque_key(false), Bounds::xy(140.0, 140.0));
    let _ = render::render(&mut ktree, kenv, &mut kservices).expect("key initial render");
    assert_eq!(
        key_paints.lock().expect("kp").last().copied(),
        Some((KeyState::default(), 1))
    );

    let mut kdev = DeviceEventState::default();
    // Pointer click inside -> focused=true, focus_visible=false (Pointer, NOT Keyboard).
    move_mouse(&mut kdev, &mut ktree, [50.0, 50.0], kenv, &mut kservices);
    let ptr_focus_eff = press_mouse_eff(
        &mut kdev,
        &mut ktree,
        PhysicalMouseButton::Left,
        kenv,
        &mut kservices,
    );
    assert!(ptr_focus_eff.dirty.contains(Dirty::RENDER));
    release_mouse(&mut kdev, &mut ktree, PhysicalMouseButton::Left, kenv, &mut kservices);
    let _ = render::render(&mut ktree, kenv, &mut kservices).expect("pointer focus render");
    assert_eq!(
        key_paints.lock().expect("kp").last().copied(),
        Some((
            KeyState {
                focused: true,
                focus_visible: false,
                disabled: false,
            },
            1
        ))
    );

    // Click empty area outside widget (120, 120) to blur, then Tab to focus via Keyboard.
    move_mouse(&mut kdev, &mut ktree, [120.0, 120.0], kenv, &mut kservices);
    press_mouse(&mut kdev, &mut ktree, PhysicalMouseButton::Left, kenv, &mut kservices);
    release_mouse(&mut kdev, &mut ktree, PhysicalMouseButton::Left, kenv, &mut kservices);
    let _ = render::render(&mut ktree, kenv, &mut kservices).expect("blur key render");

    let tab_eff = dispatch_key(
        &mut kdev,
        &mut ktree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        kenv,
        &mut kservices,
    );
    assert!(tab_eff.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut ktree, kenv, &mut kservices).expect("kb focus render");
    assert_eq!(
        key_paints.lock().expect("kp").last().copied(),
        Some((
            KeyState {
                focused: true,
                focus_visible: true,
                disabled: false,
            },
            1
        ))
    );

    // Disable KeyArea -> clears focused and focus_visible, sets disabled = true.
    ktree.update(&make_opaque_key(true), kenv, &mut kservices);
    let _ = render::render(&mut ktree, kenv, &mut kservices).expect("disabled key render");
    assert_eq!(
        key_paints.lock().expect("kp").last().copied(),
        Some((
            KeyState {
                focused: false,
                focus_visible: false,
                disabled: true,
            },
            1
        ))
    );

    // 3. HoverArea with visual + clip(true) + PartialEq cache hit.
    let hover_paints = Arc::new(Mutex::new(Vec::<(HoverState, u32)>::new()));
    let make_hover = || {
        let hp = Arc::clone(&hover_paints);
        Empty::new()
            .sized_px(80.0, 80.0)
            .hover_area()
            .visual(move |state: HoverState| RecordingVisual {
                state,
                tag: 1,
                shape: ShapeStyle::rounded(20.0).fill(Color::from_hex(0x22_AA_88)),
                paints: Arc::clone(&hp),
            })
            .clip(true)
    };
    let (mut htree, mut hservices, henv) = setup_tree(&make_hover(), Bounds::xy(80.0, 80.0));
    let _ = render::render(&mut htree, henv, &mut hservices).expect("hover init render");
    assert_eq!(hover_paints.lock().expect("hp").len(), 1);
    htree.update(&make_hover(), henv, &mut hservices);
    let _ = render::render(&mut htree, henv, &mut hservices).expect("hover cached render");
    assert_eq!(hover_paints.lock().expect("hp").len(), 1);

    let mut hdev = DeviceEventState::default();
    // Corner (2, 2) outside rounded(20.0) does not trigger hover.
    let corner_eff = move_mouse_eff(&mut hdev, &mut htree, [2.0, 2.0], henv, &mut hservices);
    assert!(!corner_eff.dirty.contains(Dirty::RENDER));
    // Center (40, 40) enters hover -> Dirty::RENDER.
    let inside_eff = move_mouse_eff(&mut hdev, &mut htree, [40.0, 40.0], henv, &mut hservices);
    assert!(inside_eff.dirty.contains(Dirty::RENDER));
    let _ = render::render(&mut htree, henv, &mut hservices).expect("hover active render");
    assert_eq!(
        hover_paints.lock().expect("hp").last().copied(),
        Some((HoverState { hovered: true }, 1))
    );
}

#[test]
fn stateful_interactive_visuals_and_zero_area_clip_plain_renderer() {
    let build_scene_view = || {
        let click_w = Text::new("Click")
            .padding_all(4.0)
            .sized_px(60.0, 40.0)
            .click_area()
            .visual(|s: ClickState| {
                let c = if s.pressed {
                    Color::from_hex(0x11_44_88)
                } else if s.hovered {
                    Color::from_hex(0x33_77_CC)
                } else {
                    Color::from_hex(0x22_55_AA)
                };
                ShapeStyle::rounded(10.0)
                    .fill(c)
                    .border(Border::new(1.0, Color::WHITE))
            })
            .clip(true);

        let hover_w = Graphic::new(ShapeStyle::rect().fill(Color::from_hex(0x88_CC_FF)))
            .sized_px(60.0, 40.0)
            .hover_area()
            .visual(|s: HoverState| {
                ShapeStyle::rounded(12.0).fill(if s.hovered {
                    Color::from_hex(0x44_BB_77)
                } else {
                    Color::from_hex(0x22_66_44)
                })
            })
            .clip(true);

        let drag_w = Graphic::new(ShapeStyle::circle().fill(Color::from_hex(0xEE_AA_33)))
            .sized_px(60.0, 40.0)
            .drag_area()
            .threshold(4.0)
            .visual(|s: DragState| {
                ShapeStyle::rounded(8.0).fill(if s.dragging {
                    Color::from_hex(0xCC_44_22)
                } else if s.pending {
                    Color::from_hex(0xAA_77_22)
                } else {
                    Color::from_hex(0x55_44_33)
                })
            })
            .clip(true);

        let key_w = Graphic::new(ShapeStyle::rect().fill(Color::from_hex(0xAA_88_EE)))
            .sized_px(60.0, 40.0)
            .key_area()
            .focus_policy(FocusPolicy::TabStop)
            .visual(|s: KeyState| {
                let border = if s.focus_visible {
                    Border::new(2.0, Color::WHITE)
                } else {
                    Border::new(1.0, Color::from_hex(0x66_66_66))
                };
                ShapeStyle::rounded(6.0)
                    .fill(Color::from_hex(0x33_22_55))
                    .border(border)
            })
            .clip(true);

        column()
            .child(row().child(click_w).child(hover_w))
            .child(row().child(drag_w).child(key_w))
    };

    // 1. Active non-zero scene with interactive state transitions before rendering.
    let (mut tree, mut services, env) = setup_tree(&build_scene_view(), Bounds::xy(128.0, 128.0));
    let mut device = DeviceEventState::default();
    // Hover & press click_w at (20, 20), then drag drag_w at (20, 60) -> (40, 60), then Tab to key_w.
    move_mouse(&mut device, &mut tree, [20.0, 60.0], env, &mut services);
    press_mouse(&mut device, &mut tree, PhysicalMouseButton::Left, env, &mut services);
    move_mouse(&mut device, &mut tree, [40.0, 60.0], env, &mut services);
    let _ = dispatch_key(
        &mut device,
        &mut tree,
        KeySpec {
            code: Code::Tab,
            logical_key: Key::Named(NamedKey::Tab),
            state: ElementState::Pressed(0),
            repeat: false,
            modifiers: Modifiers::empty(),
        },
        env,
        &mut services,
    );
    let active_scene = render::render(&mut tree, env, &mut services).expect("active visual render");
    assert!(
        active_scene.pixel_masks.len() >= 4,
        "expected clip masks from all 4 interactive wrappers, got {}",
        active_scene.pixel_masks.len()
    );
    assert!(!active_scene.phases[0].objects.is_empty());

    // 2. Zero-area bounds with `.clip(true)` on all 4 wrappers must emit valid empty masks.
    let zero_view = column()
        .child(
            Empty::new()
                .click_area()
                .visual(|_: ClickState| ShapeStyle::rounded(12.0).fill(Color::WHITE))
                .clip(true),
        )
        .child(
            Empty::new()
                .hover_area()
                .visual(|_: HoverState| ShapeStyle::circle().fill(Color::WHITE))
                .clip(true),
        )
        .child(
            Empty::new()
                .drag_area()
                .visual(|_: DragState| ShapeStyle::rounded(8.0).fill(Color::WHITE))
                .clip(true),
        )
        .child(
            Empty::new()
                .key_area()
                .visual(|_: KeyState| ShapeStyle::rect().fill(Color::WHITE))
                .clip(true),
        );
    let (mut ztree, mut zservices, zenv) = setup_tree(&zero_view, Bounds::xy(0.0, 0.0));
    let zero_scene = render::render(&mut ztree, zenv, &mut zservices).expect("zero-area render");
    assert_eq!(
        zero_scene.pixel_masks.len(),
        4,
        "all 4 zero-area clipped interactive wrappers must emit explicit empty clip masks"
    );

    // 3. Render both scenes through PlainRenderer in Atlas AND Dedicated modes with zero errors.
    let (device_gpu, queue) = create_noop_device_and_queue();
    let target_tex = device_gpu.create_texture(&wgpu::TextureDescriptor {
        label: Some("stateful interactive visual test target"),
        size: wgpu::Extent3d {
            width: 128,
            height: 128,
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

    for mode in [PlacementMode::Atlas, PlacementMode::Dedicated] {
        let mut renderer = PlainRenderer::new(&device_gpu, &queue);
        renderer.set_placement_mode(mode);

        let make_target = || PlainTarget {
            region: TextureRegion::whole(&target_view, target_tex.format())
                .expect("whole target region"),
            logical_size: [128.0, 128.0],
            clear: wgpu::Color::TRANSPARENT,
            initial: None,
        };

        renderer
            .render(&active_scene, make_target())
            .expect("PlainRenderer renders stateful interactive visuals");
        let stats = renderer.stats();
        assert!(stats.mask_passes > 0, "{mode:?}: expected clip mask passes");
        assert!(stats.draw_calls > 0, "{mode:?}: expected visual draw calls");

        renderer
            .render(&zero_scene, make_target())
            .expect("PlainRenderer renders zero-area clipped interactive visuals cleanly");
    }
}

#[test]
fn scroll_view_inside_align_center_stays_clamped_to_window_and_scrolls() {
    let state = ScrollState::new();
    let view = Align::center(
        Empty::new()
            .sized_px(100.0, 500.0)
            .scroll_vertical()
            .state(state.clone()),
    );

    let viewport = Bounds::xy(100.0, 100.0);
    let (mut tree, mut services, env) = setup_tree(&view, viewport);
    let metrics = state.metrics();
    assert_approx(metrics.viewport_size, [100.0, 100.0], "clamped viewport");
    assert_approx(metrics.content_size, [100.0, 500.0], "content size");
    assert_eq!(metrics.max_offset(), ScrollOffset::new(0.0, 400.0));

    let mut device = DeviceEventState::default();
    let eff = dispatch_wheel(
        &mut device,
        &mut tree,
        [50.0, 50.0],
        ScrollDelta::PixelDelta([0.0, -80.0]),
        env,
        &mut services,
    );
    assert_eq!(eff.propagation, Propagation::Stop);
    assert_eq!(state.offset(), ScrollOffset::new(0.0, 80.0));
}

#[test]
fn unclipped_circular_click_and_drag_do_not_arm_on_corner_press_outside_circle() {
    // 1. Unclipped circular ClickArea wrapping a rectangular HoverArea (100x100).
    let click_count = Arc::new(AtomicUsize::new(0));
    let click_cb = Arc::clone(&click_count);
    let click_view = ClickArea::with_hit_shape(
        Empty::new().sized_px(100.0, 100.0).hover_area(),
        ShapeStyle::circle(),
    )
    .on_click(move |_| {
        click_cb.fetch_add(1, Ordering::Relaxed);
    });

    let bounds = Bounds::xy(100.0, 100.0);
    let (mut click_tree, mut click_services, click_env) = setup_tree(&click_view, bounds);
    let mut click_dev = DeviceEventState::default();

    // Corner [4, 4] is inside the rectangular child HoverArea but outside the inscribed circle.
    move_mouse(&mut click_dev, &mut click_tree, [4.0, 4.0], click_env, &mut click_services);
    press_mouse(
        &mut click_dev,
        &mut click_tree,
        PhysicalMouseButton::Left,
        click_env,
        &mut click_services,
    );
    move_mouse(&mut click_dev, &mut click_tree, [50.0, 50.0], click_env, &mut click_services);
    release_mouse(
        &mut click_dev,
        &mut click_tree,
        PhysicalMouseButton::Left,
        click_env,
        &mut click_services,
    );
    assert_eq!(
        click_count.load(Ordering::Relaxed),
        0,
        "corner press outside circle must not arm ClickArea"
    );

    // Pressing and releasing inside the circle [50, 50] still clicks normally.
    press_mouse(
        &mut click_dev,
        &mut click_tree,
        PhysicalMouseButton::Left,
        click_env,
        &mut click_services,
    );
    release_mouse(
        &mut click_dev,
        &mut click_tree,
        PhysicalMouseButton::Left,
        click_env,
        &mut click_services,
    );
    assert_eq!(click_count.load(Ordering::Relaxed), 1);

    // 2. Unclipped circular DragArea wrapping a rectangular HoverArea (100x100).
    let drag_starts = Arc::new(AtomicUsize::new(0));
    let drag_cb = Arc::clone(&drag_starts);
    let drag_view = DragArea::with_hit_shape(
        Empty::new().sized_px(100.0, 100.0).hover_area(),
        ShapeStyle::circle(),
    )
    .threshold(2.0)
    .on_drag_start(move |_| {
        drag_cb.fetch_add(1, Ordering::Relaxed);
    });

    let (mut drag_tree, mut drag_services, drag_env) = setup_tree(&drag_view, bounds);
    let mut drag_dev = DeviceEventState::default();

    // Corner press + move across center must not arm or start a drag.
    move_mouse(&mut drag_dev, &mut drag_tree, [4.0, 4.0], drag_env, &mut drag_services);
    press_mouse(
        &mut drag_dev,
        &mut drag_tree,
        PhysicalMouseButton::Left,
        drag_env,
        &mut drag_services,
    );
    move_mouse(&mut drag_dev, &mut drag_tree, [50.0, 50.0], drag_env, &mut drag_services);
    release_mouse(
        &mut drag_dev,
        &mut drag_tree,
        PhysicalMouseButton::Left,
        drag_env,
        &mut drag_services,
    );
    assert_eq!(
        drag_starts.load(Ordering::Relaxed),
        0,
        "corner press outside circle must not arm DragArea"
    );

    // Pressing inside the circle [50, 50] and dragging starts normally.
    press_mouse(
        &mut drag_dev,
        &mut drag_tree,
        PhysicalMouseButton::Left,
        drag_env,
        &mut drag_services,
    );
    move_mouse(&mut drag_dev, &mut drag_tree, [60.0, 50.0], drag_env, &mut drag_services);
    release_mouse(
        &mut drag_dev,
        &mut drag_tree,
        PhysicalMouseButton::Left,
        drag_env,
        &mut drag_services,
    );
    assert_eq!(drag_starts.load(Ordering::Relaxed), 1);
}

#[test]
fn active_drag_area_inside_scroll_view_allows_wheel_to_reach_ancestor() {
    let scroll_state = ScrollState::new();
    let drag_starts = Arc::new(AtomicUsize::new(0));
    let drag_ends = Arc::new(AtomicUsize::new(0));
    let ds = Arc::clone(&drag_starts);
    let de = Arc::clone(&drag_ends);

    let view = Empty::new()
        .sized_px(120.0, 400.0)
        .drag_area()
        .threshold(2.0)
        .on_drag_start(move |_| {
            ds.fetch_add(1, Ordering::Relaxed);
        })
        .on_drag_end(move |_| {
            de.fetch_add(1, Ordering::Relaxed);
        })
        .scroll_vertical()
        .state(scroll_state.clone());

    let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(120.0, 100.0));
    let mut device = DeviceEventState::default();

    // Start an active (Exclusive-captured) drag inside the ScrollView.
    move_mouse(&mut device, &mut tree, [40.0, 40.0], env, &mut services);
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    move_mouse(&mut device, &mut tree, [50.0, 40.0], env, &mut services);
    assert_eq!(drag_starts.load(Ordering::Relaxed), 1);

    // Wheel while actively dragging must pass through DragArea to ancestor ScrollView.
    let eff = dispatch_wheel(
        &mut device,
        &mut tree,
        [50.0, 40.0],
        ScrollDelta::PixelDelta([0.0, -45.0]),
        env,
        &mut services,
    );
    assert_eq!(eff.propagation, Propagation::Stop);
    assert_eq!(scroll_state.offset(), ScrollOffset::new(0.0, 45.0));

    // Releasing finishes the active drag cleanly.
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert_eq!(drag_ends.load(Ordering::Relaxed), 1);
}

#[test]
fn zero_height_scroll_view_rejects_edge_pointer_hits() {
    let zero_state = ScrollState::new();
    let behind_clicks = Arc::new(AtomicUsize::new(0));
    let behind_cb = Arc::clone(&behind_clicks);

    let view = Stack::new()
        .child(
            Empty::new()
                .sized_px(100.0, 100.0)
                .click_area()
                .on_click(move |_| {
                    behind_cb.fetch_add(1, Ordering::Relaxed);
                }),
        )
        .positioned(
            Empty::new()
                .sized_px(100.0, 300.0)
                .scroll_vertical()
                .state(zero_state.clone())
                .sized_px(100.0, 0.0),
            Some(0.0),
            Some(0.0),
            None,
            None,
        );

    let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
    let mut device = DeviceEventState::default();

    // Pointer at the top edge [50, 0] must NOT hit the 0-height ScrollView.
    let wheel_eff = dispatch_wheel(
        &mut device,
        &mut tree,
        [50.0, 0.0],
        ScrollDelta::PixelDelta([0.0, -30.0]),
        env,
        &mut services,
    );
    assert_eq!(wheel_eff.propagation, Propagation::Continue);
    assert_eq!(zero_state.offset(), ScrollOffset::ZERO);

    // Click at [50, 0] reaches the ClickArea behind the 0-height ScrollView.
    press_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    release_mouse(
        &mut device,
        &mut tree,
        PhysicalMouseButton::Left,
        env,
        &mut services,
    );
    assert_eq!(behind_clicks.load(Ordering::Relaxed), 1);
}
