use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::pass::{input, layout, poll, render};
use matcha_better_tree::services::Services;
use matcha_better_tree::tree::Tree;
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, Draw, HitPolicy, InputEffect, LayoutEffect, MeasureChildren,
    NextPoll, PointerCapture, Propagation, View, Widget,
};
use matcha_window::event::device_event::mouse_input::{PhysicalMouseButton, ScrollDelta};
use matcha_window::event::device_event::{
    Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState, Location,
    Modifiers, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::control::Button;
use crate::function::KeyArea;
use crate::layout::Stack;
use crate::metrics::sanitize_range;

/// Places a single `Select` at an explicit top-left window coordinate and optionally records
/// background clicks outside the trigger/menu to verify light-dismiss blocking.
struct SelectTestScene<V: View> {
    origin: [f32; 2],
    trigger_size: Option<Bounds>,
    child: V,
    bg_clicks: Option<Arc<AtomicUsize>>,
}

impl<V: View> SelectTestScene<V> {
    fn new(origin: [f32; 2], child: V) -> Self {
        Self {
            origin,
            trigger_size: None,
            child,
            bg_clicks: None,
        }
    }

    fn with_trigger_size(mut self, w: f32, h: f32) -> Self {
        self.trigger_size = Some(Bounds::xy(w, h));
        self
    }

    fn with_bg_clicks(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.bg_clicks = Some(counter);
        self
    }
}

impl<V: View> View for SelectTestScene<V> {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SelectTestSceneWidget::<V> {
            origin: self.origin,
            trigger_size: self.trigger_size,
            bg_clicks: self.bg_clicks.clone(),
            _marker: std::marker::PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct SelectTestSceneWidget<V: View> {
    origin: [f32; 2],
    trigger_size: Option<Bounds>,
    bg_clicks: Option<Arc<AtomicUsize>>,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for SelectTestSceneWidget<V> {
    type V = SelectTestScene<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let changed = self.origin != view.origin || self.trigger_size != view.trigger_size;
        self.origin = view.origin;
        self.trigger_size = view.trigger_size;
        self.bg_clicks = view.bg_clicks.clone();
        if changed {
            Dirty::LAYOUT
        } else {
            Dirty::empty()
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        if self.bg_clicks.is_some() {
            HitPolicy::OPAQUE
        } else {
            HitPolicy::PASSTHROUGH
        }
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        if let Some(counter) = &self.bg_clicks
            && matches!(
                event.event(),
                DeviceEventData::MouseInput {
                    event: Some(MouseInput::Click {
                        click_state: ElementState::Pressed(_),
                        button: MouseLogicalButton::Primary,
                    }),
                    ..
                }
            )
        {
            counter.fetch_add(1, Ordering::Relaxed);
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::None,
            };
        }
        InputEffect::default()
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let [x_min, x_max] = sanitize_range(constraints.x);
        let [y_min, y_max] = sanitize_range(constraints.y);
        let w = if x_max.is_finite() { x_max } else { x_min };
        let h = if y_max.is_finite() { y_max } else { y_min };
        Measured::exact(Bounds::xy(w, h))
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let child_constraints =
            Constraints::new([0.0, bounds.x], [0.0, bounds.y], [0.0, bounds.z]);
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            let size = self.trigger_size.unwrap_or(m.preferred);
            child.layout(
                Position {
                    bounds: size,
                    affine: Matrix4::new_translation(&Vector3::new(
                        self.origin[0],
                        self.origin[1],
                        0.0,
                    )),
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

fn setup_tree<V: View>(view: &V, viewport: Bounds) -> (Tree, Services, FrameEnv) {
    let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
    let mut services = Services::new();
    let mut tree = Tree::new();
    tree.update(view, env, &mut services);
    let summary = poll::poll(&mut tree, env, &mut services);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    layout::layout(&mut tree, viewport, env, &mut services);
    let _ = input::sync_input_state(&mut tree, env, &mut services);
    (tree, services, env)
}

fn settle_frame(
    tree: &mut Tree,
    viewport: Bounds,
    env: FrameEnv,
    services: &mut Services,
) -> poll::PollSummary {
    let summary = poll::poll(tree, env, services);
    layout::layout(tree, viewport, env, services);
    let _ = input::sync_input_state(tree, env, services);
    summary
}

fn click_at(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    pos: [f32; 2],
    env: FrameEnv,
    services: &mut Services,
) {
    for ev_data in [
        DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: pos }),
        },
        DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            }),
        },
        DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            }),
        },
    ] {
        let ev = device
            .process(DeviceEvent::stateless(ev_data))
            .expect("mouse event");
        let _ = input::input(tree, &ev, env, services);
    }
}

fn scroll_at(
    device: &mut DeviceEventState,
    tree: &mut Tree,
    pos: [f32; 2],
    delta: [f32; 2],
    env: FrameEnv,
    services: &mut Services,
) {
    let move_ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved { position: pos }),
        }))
        .expect("move");
    let _ = input::input(tree, &move_ev, env, services);

    let scroll_ev = device
        .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw {
                delta: ScrollDelta::PixelDelta(delta),
            }),
        }))
        .expect("scroll");
    let _ = input::input(tree, &scroll_ev, env, services);
}

fn key_event(logical_key: Key, state: ElementState, mods: Modifiers) -> DeviceEvent {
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

fn press_key(
    tree: &mut Tree,
    logical_key: Key,
    mods: Modifiers,
    env: FrameEnv,
    services: &mut Services,
) -> InputEffect {
    let down = key_event(logical_key.clone(), ElementState::Pressed(0), mods);
    let eff = input::input(tree, &down, env, services);
    let up = key_event(logical_key, ElementState::Released(0), mods);
    let _ = input::input(tree, &up, env, services);
    eff
}

#[test]
fn select_option_and_style_defaults_match_contract() {
    let from_str: SelectOption = "Alpha".into();
    assert_eq!(from_str, SelectOption::new("Alpha"));
    assert!(!from_str.disabled);

    let from_string: SelectOption = String::from("Beta").into();
    assert_eq!(from_string, SelectOption::new("Beta"));

    let disabled = SelectOption::new("Gamma").disabled(true);
    assert!(disabled.disabled);

    let dark = SelectStyle::from_palette(&ControlPalette::dark());
    let light = SelectStyle::from_palette(&ControlPalette::light());
    assert_eq!(SelectStyle::default(), dark);
    assert_ne!(dark, light);
    assert_eq!(dark.radius, 6.0);
    assert_eq!(dark.border_width, 1.0);
    assert_eq!(dark.height, 34.0);
    assert_eq!(dark.padding_x, 12.0);
    assert_eq!(dark.font_size, 13.0);
    assert_eq!(dark.min_width, 160.0);
    assert_eq!(dark.menu_radius, 8.0);
    assert_eq!(dark.menu_padding, 4.0);
    assert_eq!(dark.menu_offset, 4.0);
    assert_eq!(dark.menu_max_height, 240.0);
    assert_eq!(dark.item_height, 30.0);
    assert_eq!(dark.item_padding_x, 10.0);
    assert_eq!(dark.item_radius, 5.0);
}

#[test]
fn trigger_renders_placeholder_and_selected_label() {
    let viewport = Bounds::xy(600.0, 400.0);
    let view_placeholder = SelectTestScene::new(
        [40.0, 40.0],
        Select::new(["Apple", "Banana", "Cherry"])
            .placeholder("Choose fruit...")
            .with_key(1)
            .with_label("fruit-select"),
    );
    let (mut tree, mut services, env) = setup_tree(&view_placeholder, viewport);
    let scene_placeholder = render::render(&mut tree, env, &mut services).expect("render");
    assert!(
        scene_placeholder.phases[0].objects.len() >= 2,
        "trigger should paint box + chevron (+ text)"
    );

    let view_selected = SelectTestScene::new(
        [40.0, 40.0],
        Select::new(["Apple", "Banana", "Cherry"])
            .selected(Some(1))
            .placeholder("Choose fruit...")
            .with_key(1)
            .with_label("fruit-select"),
    );
    tree.update(&view_selected, env, &mut services);
    let summary = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    let scene_selected = render::render(&mut tree, env, &mut services).expect("render");
    assert!(scene_selected.phases[0].objects.len() >= 2);
}

#[test]
fn click_opens_anchors_width_survives_rebuild_and_selects_enabled_option() {
    let viewport = Bounds::xy(800.0, 600.0);
    let chosen = Arc::new(Mutex::new(Vec::new()));
    let make_scene = |selected: Option<usize>| {
        let chosen_c = Arc::clone(&chosen);
        SelectTestScene::new(
            [100.0, 80.0],
            Select::new([
                SelectOption::new("One"),
                SelectOption::new("Two (disabled)").disabled(true),
                SelectOption::new("Three"),
            ])
            .selected(selected)
            .on_change(move |idx| chosen_c.lock().expect("lock").push(idx)),
        )
        .with_trigger_size(240.0, 34.0)
    };

    let (mut tree, mut services, env) = setup_tree(&make_scene(None), viewport);
    let mut device = DeviceEventState::default();

    let closed_scene = render::render(&mut tree, env, &mut services).expect("closed render");
    let closed_count = closed_scene.phases[0].objects.len();

    // Click trigger center (100 + 120, 80 + 17).
    click_at(&mut device, &mut tree, [220.0, 97.0], env, &mut services);
    let summary = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(summary.next_poll, NextPoll::Wait);

    let open_scene = render::render(&mut tree, env, &mut services).expect("open render");
    assert!(
        open_scene.phases[0].objects.len() > closed_count,
        "open dropdown should render menu panel and items in overlay layer"
    );

    // First verify that rebuilding the View keeps the dropdown open.
    tree.update(&make_scene(None), env, &mut services);
    let rebuild_summary = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(rebuild_summary.next_poll, NextPoll::Wait);
    let after_rebuild_scene =
        render::render(&mut tree, env, &mut services).expect("post-rebuild render");
    assert_eq!(
        after_rebuild_scene.phases[0].objects.len(),
        open_scene.phases[0].objects.len(),
        "open state must survive View rebuilds"
    );

    // Clicking disabled option 1 (y = 118 + 4 + 30 + 15 = 167) must NOT fire on_change or close.
    click_at(&mut device, &mut tree, [200.0, 167.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert!(chosen.lock().expect("lock").is_empty());
    let still_open_scene =
        render::render(&mut tree, env, &mut services).expect("still open render");
    assert!(still_open_scene.phases[0].objects.len() > closed_count);

    // Clicking enabled option 2 near the right edge of the matched trigger width (x = 330, y = 118 + 4 + 60 + 15 = 197).
    click_at(&mut device, &mut tree, [330.0, 197.0], env, &mut services);
    let close_summary = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(close_summary.next_poll, NextPoll::Wait);
    assert_eq!(*chosen.lock().expect("lock"), vec![2]);

    let closed_again = render::render(&mut tree, env, &mut services).expect("closed again");
    assert_eq!(closed_again.phases[0].objects.len(), closed_count);
}

#[test]
fn outside_click_light_dismisses_and_blocks_underlying_widgets() {
    let viewport = Bounds::xy(800.0, 600.0);
    let bg_clicks = Arc::new(AtomicUsize::new(0));
    let chosen = Arc::new(Mutex::new(Vec::new()));
    let chosen_c = Arc::clone(&chosen);

    let scene = SelectTestScene::new(
        [100.0, 80.0],
        Select::new(["Alpha", "Beta"])
            .on_change(move |idx| chosen_c.lock().expect("lock").push(idx)),
    )
    .with_trigger_size(180.0, 34.0)
    .with_bg_clicks(Arc::clone(&bg_clicks));

    let (mut tree, mut services, env) = setup_tree(&scene, viewport);
    let mut device = DeviceEventState::default();
    let closed_count = render::render(&mut tree, env, &mut services)
        .expect("closed")
        .phases[0]
        .objects
        .len();

    // While closed, clicking outside reaches the underlying background widget.
    click_at(&mut device, &mut tree, [500.0, 400.0], env, &mut services);
    assert_eq!(bg_clicks.load(Ordering::Relaxed), 1);

    // Open the dropdown.
    click_at(&mut device, &mut tree, [150.0, 95.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert!(
        render::render(&mut tree, env, &mut services)
            .expect("open")
            .phases[0]
            .objects
            .len()
            > closed_count
    );

    // Clicking outside while open must dismiss the menu AND block the underlying background widget!
    click_at(&mut device, &mut tree, [500.0, 400.0], env, &mut services);
    let summary = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    assert_eq!(
        bg_clicks.load(Ordering::Relaxed),
        1,
        "backdrop click must not leak to underlying widgets"
    );
    assert!(chosen.lock().expect("lock").is_empty());
    assert_eq!(
        render::render(&mut tree, env, &mut services)
            .expect("dismissed")
            .phases[0]
            .objects
            .len(),
        closed_count
    );

    // After dismissal, clicking outside reaches the underlying widget again.
    click_at(&mut device, &mut tree, [500.0, 400.0], env, &mut services);
    assert_eq!(bg_clicks.load(Ordering::Relaxed), 2);
}

#[test]
fn keyboard_navigation_escape_and_command_modifier_passthrough() {
    let viewport = Bounds::xy(800.0, 600.0);
    let chosen = Arc::new(Mutex::new(Vec::new()));
    let bubbled = Arc::new(Mutex::new(Vec::new()));

    let chosen_c = Arc::clone(&chosen);
    let bubbled_c = Arc::clone(&bubbled);
    let view = KeyArea::new(SelectTestScene::new(
        [100.0, 80.0],
        Select::new([
            SelectOption::new("First"),
            SelectOption::new("Skipped").disabled(true),
            SelectOption::new("Third"),
            SelectOption::new("Fourth"),
        ])
        .on_change(move |idx| chosen_c.lock().expect("lock").push(idx)),
    ))
    .on_key_down(move |key| {
        bubbled_c
            .lock()
            .expect("lock")
            .push((key.logical_key().clone(), key.modifiers()));
        Propagation::Continue
    });

    let (mut tree, mut services, env) = setup_tree(&view, viewport);
    let closed_count = render::render(&mut tree, env, &mut services)
        .expect("closed")
        .phases[0]
        .objects
        .len();

    // Tab to focus the Select trigger.
    let _ = press_key(
        &mut tree,
        Key::Named(NamedKey::Tab),
        Modifiers::empty(),
        env,
        &mut services,
    );

    // Ctrl+ArrowDown on trigger must pass through and NOT open.
    let ctrl_down = press_key(
        &mut tree,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::CONTROL,
        env,
        &mut services,
    );
    assert_eq!(ctrl_down.propagation, Propagation::Continue);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(
        render::render(&mut tree, env, &mut services)
            .expect("still closed")
            .phases[0]
            .objects
            .len(),
        closed_count
    );
    assert!(
        bubbled
            .lock()
            .expect("lock")
            .iter()
            .any(|(k, m)| *k == Key::Named(NamedKey::ArrowDown) && *m == Modifiers::CONTROL)
    );

    // Unmodified Enter opens the dropdown with active_index = 0.
    let open_eff = press_key(
        &mut tree,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
        &mut services,
    );
    assert_eq!(open_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert!(
        render::render(&mut tree, env, &mut services)
            .expect("open")
            .phases[0]
            .objects
            .len()
            > closed_count
    );

    // Ctrl+Escape while open must pass through and NOT close.
    let ctrl_esc = press_key(
        &mut tree,
        Key::Named(NamedKey::Escape),
        Modifiers::CONTROL,
        env,
        &mut services,
    );
    assert_eq!(ctrl_esc.propagation, Propagation::Continue);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert!(
        render::render(&mut tree, env, &mut services)
            .expect("still open after ctrl+esc")
            .phases[0]
            .objects
            .len()
            > closed_count
    );

    // ArrowDown skips disabled index 1 -> lands on index 2, Enter selects index 2 & closes.
    let nav_eff = press_key(
        &mut tree,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::empty(),
        env,
        &mut services,
    );
    assert_eq!(nav_eff.propagation, Propagation::Stop);
    let confirm_eff = press_key(
        &mut tree,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
        &mut services,
    );
    assert_eq!(confirm_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![2]);
    assert_eq!(
        render::render(&mut tree, env, &mut services)
            .expect("closed after enter")
            .phases[0]
            .objects
            .len(),
        closed_count
    );

    // Focus returned to trigger: ArrowDown re-opens, End jumps to 3, Escape closes without selecting!
    let reopen_eff = press_key(
        &mut tree,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::empty(),
        env,
        &mut services,
    );
    assert_eq!(reopen_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);

    let _ = press_key(
        &mut tree,
        Key::Named(NamedKey::End),
        Modifiers::empty(),
        env,
        &mut services,
    );
    let esc_eff = press_key(
        &mut tree,
        Key::Named(NamedKey::Escape),
        Modifiers::empty(),
        env,
        &mut services,
    );
    assert_eq!(esc_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![2]);
    assert_eq!(
        render::render(&mut tree, env, &mut services)
            .expect("closed after escape")
            .phases[0]
            .objects
            .len(),
        closed_count
    );
}

#[test]
fn disabled_select_ignores_interaction_and_closes_when_disabled_while_open() {
    let viewport = Bounds::xy(800.0, 600.0);
    let chosen = Arc::new(Mutex::new(Vec::new()));
    let make = |disabled: bool| {
        let chosen_c = Arc::clone(&chosen);
        SelectTestScene::new(
            [100.0, 80.0],
            Select::new(["A", "B"])
                .disabled(disabled)
                .on_change(move |idx| chosen_c.lock().expect("lock").push(idx)),
        )
        .with_trigger_size(180.0, 34.0)
    };

    let (mut tree, mut services, env) = setup_tree(&make(true), viewport);
    let mut device = DeviceEventState::default();
    let closed_count = render::render(&mut tree, env, &mut services)
        .expect("closed")
        .phases[0]
        .objects
        .len();

    // Clicking disabled trigger does not open.
    click_at(&mut device, &mut tree, [150.0, 95.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(
        render::render(&mut tree, env, &mut services)
            .expect("still closed")
            .phases[0]
            .objects
            .len(),
        closed_count
    );

    // Enable, open, then disable while open -> dropdown closes cleanly.
    tree.update(&make(false), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    click_at(&mut device, &mut tree, [150.0, 95.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert!(
        render::render(&mut tree, env, &mut services)
            .expect("open")
            .phases[0]
            .objects
            .len()
            > closed_count
    );

    tree.update(&make(true), env, &mut services);
    let summary = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    assert_eq!(
        render::render(&mut tree, env, &mut services)
            .expect("closed after disable")
            .phases[0]
            .objects
            .len(),
        closed_count
    );
    assert!(chosen.lock().expect("lock").is_empty());
}

#[test]
fn long_option_list_scrolls_within_menu_max_height() {
    let viewport = Bounds::xy(800.0, 600.0);
    let chosen = Arc::new(Mutex::new(Vec::new()));
    let chosen_c = Arc::clone(&chosen);

    let style = SelectStyle {
        menu_max_height: 100.0, // inner height = 100 - 8 = 92px; 10 items * 30px = 300px
        ..SelectStyle::default()
    };

    let options: Vec<String> = (0..10).map(|i| format!("Option {i}")).collect();
    let view = SelectTestScene::new(
        [100.0, 50.0],
        Select::new(options)
            .style(style)
            .on_change(move |idx| chosen_c.lock().expect("lock").push(idx)),
    )
    .with_trigger_size(180.0, 34.0);

    let (mut tree, mut services, env) = setup_tree(&view, viewport);
    let mut device = DeviceEventState::default();

    // Open menu (menu top = 50 + 34 + 4 = 88, inner top = 92, height = 100 -> bottom = 188).
    click_at(&mut device, &mut tree, [150.0, 67.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);

    // Wheel scroll down by 150px (negative dy in wheel convention increases scroll_offset).
    scroll_at(
        &mut device,
        &mut tree,
        [150.0, 120.0],
        [0.0, -150.0],
        env,
        &mut services,
    );
    let summary = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(summary.next_poll, NextPoll::Wait);

    // At scroll_offset = 150px, top visible row at y = 92 + 15 = 107 is content_y = 165 -> index 5!
    click_at(&mut device, &mut tree, [150.0, 107.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![5]);
}

#[test]
fn tab_and_shift_tab_are_trapped_while_select_menu_is_open() {
    let viewport = Bounds::xy(800.0, 600.0);
    let before_clicks = Arc::new(AtomicUsize::new(0));
    let after_clicks = Arc::new(AtomicUsize::new(0));
    let chosen = Arc::new(Mutex::new(Vec::new()));

    let before_c = Arc::clone(&before_clicks);
    let after_c = Arc::clone(&after_clicks);
    let chosen_c = Arc::clone(&chosen);

    let root = Stack::new()
        .positioned(
            Button::new("Before").on_click(move || {
                before_c.fetch_add(1, Ordering::Relaxed);
            }),
            Some(20.0),
            Some(20.0),
            None,
            None,
        )
        .positioned(
            Select::new(["Alpha", "Beta"]).on_change(move |idx| {
                chosen_c.lock().expect("lock").push(idx);
            }),
            Some(20.0),
            Some(80.0),
            None,
            None,
        )
        .positioned(
            Button::new("After").on_click(move || {
                after_c.fetch_add(1, Ordering::Relaxed);
            }),
            Some(20.0),
            Some(140.0),
            None,
            None,
        );

    let (mut tree, mut services, env) = setup_tree(&root, viewport);

    // Tab -> Before, Tab -> Select trigger.
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);

    // Open Select menu via Enter.
    let open_eff = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
    assert_eq!(open_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);

    // While open, Tab and Shift+Tab must stay trapped inside the popup (never escape to Before/After).
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::SHIFT, env, &mut services);

    // Pressing Enter must still commit option 0 in the open menu, NOT activate Before or After!
    let commit_eff = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
    assert_eq!(commit_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![0]);
    assert_eq!(before_clicks.load(Ordering::Relaxed), 0);
    assert_eq!(after_clicks.load(Ordering::Relaxed), 0);

    // Now that the menu is closed, focus is back on Select trigger, so Tab moves to "After"!
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
    let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
    assert_eq!(after_clicks.load(Ordering::Relaxed), 1);
}

#[test]
fn closing_select_via_escape_enter_space_option_click_and_backdrop_click_restores_trigger_focus() {
    let viewport = Bounds::xy(800.0, 600.0);
    let chosen = Arc::new(Mutex::new(Vec::new()));
    let chosen_c = Arc::clone(&chosen);

    let scene = SelectTestScene::new(
        [100.0, 80.0],
        Select::new(["Alpha", "Beta", "Gamma"]).on_change(move |idx| {
            chosen_c.lock().expect("lock").push(idx);
        }),
    )
    .with_trigger_size(200.0, 34.0);

    let (mut tree, mut services, env) = setup_tree(&scene, viewport);
    let mut device = DeviceEventState::default();

    let closed_count = render::render(&mut tree, env, &mut services)
        .expect("closed")
        .phases[0]
        .objects
        .len();

    let assert_trigger_focused_by_reopening =
        |tree: &mut Tree, services: &mut Services, label: &str| {
            let eff = press_key(
                tree,
                Key::Named(NamedKey::ArrowDown),
                Modifiers::empty(),
                env,
                services,
            );
            assert_eq!(
                eff.propagation,
                Propagation::Stop,
                "ArrowDown should be handled by focused trigger after {label}"
            );
            let _ = settle_frame(tree, viewport, env, services);
            let open_objs = render::render(tree, env, services)
                .expect("reopen")
                .phases[0]
                .objects
                .len();
            assert!(
                open_objs > closed_count,
                "menu should reopen via keyboard after focus returned on {label}"
            );
        };

    // Focus trigger via Tab and open with ArrowDown.
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
    assert_trigger_focused_by_reopening(&mut tree, &mut services, "initial Tab");

    // 1. Escape -> closes and restores focus to trigger.
    let esc_eff = press_key(&mut tree, Key::Named(NamedKey::Escape), Modifiers::empty(), env, &mut services);
    assert_eq!(esc_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_trigger_focused_by_reopening(&mut tree, &mut services, "Escape");

    // 2. Enter commit -> selects index 0, closes, and restores focus to trigger.
    let enter_eff = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
    assert_eq!(enter_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![0]);
    assert_trigger_focused_by_reopening(&mut tree, &mut services, "Enter commit");

    // 3. Space commit -> moves to index 1, commits with Space, closes, and restores focus to trigger.
    let _ = press_key(&mut tree, Key::Named(NamedKey::ArrowDown), Modifiers::empty(), env, &mut services);
    let space_eff = press_key(
        &mut tree,
        Key::Character(" ".into()),
        Modifiers::empty(),
        env,
        &mut services,
    );
    assert_eq!(space_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![0, 1]);
    assert_trigger_focused_by_reopening(&mut tree, &mut services, "Space commit");

    // 4. Option pointer click -> selects option 2 (y = 80 + 34 + 4 + 4 + 60 + 15 = 197),
    // closes, and restores focus to trigger.
    click_at(&mut device, &mut tree, [150.0, 197.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![0, 1, 2]);
    assert_trigger_focused_by_reopening(&mut tree, &mut services, "option click");

    // 5. Backdrop outside click -> dismisses and restores focus to trigger!
    click_at(&mut device, &mut tree, [600.0, 450.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    assert_eq!(*chosen.lock().expect("lock"), vec![0, 1, 2]);
    assert_trigger_focused_by_reopening(&mut tree, &mut services, "backdrop click");
}

#[test]
fn disabling_select_while_open_closes_silently_without_stealing_focus() {
    let viewport = Bounds::xy(800.0, 600.0);
    let other_clicks = Arc::new(AtomicUsize::new(0));

    let make = |disabled: bool| {
        let other_c = Arc::clone(&other_clicks);
        Stack::new()
            .positioned(
                Select::new(["One", "Two"]).disabled(disabled),
                Some(20.0),
                Some(20.0),
                None,
                None,
            )
            .positioned(
                Button::new("Other").on_click(move || {
                    other_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(260.0),
                Some(20.0),
                None,
                None,
            )
    };

    let (mut tree, mut services, env) = setup_tree(&make(false), viewport);
    let mut device = DeviceEventState::default();

    // Open Select via click.
    click_at(&mut device, &mut tree, [80.0, 35.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);

    // Disable Select while open -> closes silently, releases Tab trap, and does not steal focus.
    tree.update(&make(true), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);

    // Pressing Tab now reaches "Other" (Select is disabled & trap is released).
    let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
    let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
    assert_eq!(other_clicks.load(Ordering::Relaxed), 1);
}

fn scene_textures(scene: &render_interface::Scene) -> Vec<render_interface::TextureId> {
    scene
        .phases
        .iter()
        .flat_map(|p| p.objects.iter().map(|o| o.texture))
        .collect()
}

#[test]
fn select_inherits_provided_palette_on_trigger_and_open_menu_with_live_switch_and_override() {
    use matcha_better_tree::provide::Provide;

    let viewport = Bounds::xy(600.0, 400.0);
    let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
    let mut services = Services::new();
    let dark = ControlPalette::dark();
    let light = ControlPalette::light();
    let probe = ControlPalette {
        surface: Color::TRANSPARENT,
        surface_hover: Color::TRANSPARENT,
        border_strong: Color::TRANSPARENT,
        focus_ring: Color::TRANSPARENT,
        ..light
    };

    let make = |palette: ControlPalette| {
        Provide::new(
            palette,
            SelectTestScene::new(
                [40.0, 40.0],
                Select::new(["Alpha", "Beta", "Gamma"])
                    .selected(Some(0))
                    .placement(AnchorPlacement::BottomStart),
            )
            .with_trigger_size(180.0, 34.0),
        )
    };

    let mut tree = Tree::new();
    let mut device = DeviceEventState::default();
    tree.update(&make(dark), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);

    // Click trigger to open popup menu under Dark palette.
    click_at(&mut device, &mut tree, [100.0, 55.0], env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    let dark_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("dark"));
    assert!(dark_tex.len() >= 6);

    // Live-switch Provide Dark -> Light while dropdown menu Overlay is STILL OPEN!
    tree.update(&make(light), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    let light_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("light"));
    assert_eq!(light_tex.len(), dark_tex.len());
    assert!(
        dark_tex.iter().zip(&light_tex).all(|(a, b)| a != b),
        "both trigger and open popup menu must re-render on live palette switch"
    );

    // Transparent probe drops trigger fill/focus-border + menu bg/border/active-ring objects.
    tree.update(&make(probe), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    let probe_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("probe"));
    assert!(probe_tex.len() + 4 <= dark_tex.len());

    // Explicit .palette(&dark) inside Provide(probe) keeps full dark trigger + open menu
    // and keeps cached textures untouched when outer Provide switches.
    let make_explicit = |outer: ControlPalette| {
        Provide::new(
            outer,
            SelectTestScene::new(
                [40.0, 40.0],
                Select::new(["Alpha", "Beta", "Gamma"])
                    .selected(Some(0))
                    .palette(&dark),
            )
            .with_trigger_size(180.0, 34.0),
        )
    };
    let mut exp_tree = Tree::new();
    let mut exp_device = DeviceEventState::default();
    exp_tree.update(&make_explicit(probe), env, &mut services);
    let _ = settle_frame(&mut exp_tree, viewport, env, &mut services);
    click_at(&mut exp_device, &mut exp_tree, [100.0, 55.0], env, &mut services);
    let _ = settle_frame(&mut exp_tree, viewport, env, &mut services);
    let exp_tex_1 = scene_textures(&render::render(&mut exp_tree, env, &mut services).expect("e1"));
    assert_eq!(exp_tex_1.len(), dark_tex.len());

    exp_tree.update(&make_explicit(light), env, &mut services);
    let _ = settle_frame(&mut exp_tree, viewport, env, &mut services);
    let exp_tex_2 = scene_textures(&render::render(&mut exp_tree, env, &mut services).expect("e2"));
    assert_eq!(exp_tex_1, exp_tex_2);
}

#[test]
fn select_nested_inside_dialog_inherits_provided_palette_across_both_overlays() {
    use crate::control::Dialog;
    use matcha_better_tree::provide::Provide;

    let viewport = Bounds::xy(800.0, 600.0);
    let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
    let mut services = Services::new();
    let dark = ControlPalette::dark();
    let light = ControlPalette::light();
    let probe = ControlPalette {
        surface: Color::TRANSPARENT,
        surface_hover: Color::TRANSPARENT,
        border_strong: Color::TRANSPARENT,
        focus_ring: Color::TRANSPARENT,
        ..light
    };

    let make = |palette: ControlPalette| {
        Provide::new(
            palette,
            Dialog::new(
                true,
                Select::new(["Staging", "Canary", "Production"]).selected(Some(0)),
            )
            .title("Deploy"),
        )
    };

    let mut tree = Tree::new();
    tree.update(&make(dark), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);

    // Dialog focuses the Select inside it; press ArrowDown to open the nested Select menu Overlay.
    let _ = press_key(&mut tree, Key::Named(NamedKey::ArrowDown), Modifiers::empty(), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    let dark_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("dark nested"));
    assert!(dark_tex.len() >= 10);

    // Switch Provide Dark -> Light while Dialog + nested Select menu are BOTH open!
    tree.update(&make(light), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    let light_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("light nested"));
    assert_eq!(light_tex.len(), dark_tex.len());
    assert!(
        dark_tex.iter().zip(&light_tex).all(|(a, b)| a != b),
        "dialog, select trigger, and nested select menu must all re-render on live switch"
    );

    // Probe confirms Dialog + Select trigger + Select menu all read the inherited palette.
    tree.update(&make(probe), env, &mut services);
    let _ = settle_frame(&mut tree, viewport, env, &mut services);
    let probe_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("probe nested"));
    assert!(probe_tex.len() + 6 <= dark_tex.len());
}
