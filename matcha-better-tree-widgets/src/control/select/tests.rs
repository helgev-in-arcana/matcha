use super::*;
use crate::test_support::{click_at, key_event, mouse_event, move_mouse, scene_textures};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use matcha_better_tree::StandaloneUi;
use matcha_better_tree::context::Context;
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::pass::poll::PollSummary;
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, HitPolicy, InputEffect, InputPolicy, LayoutEffect,
    MeasureChildren, NextPoll, PointerCapture, Propagation, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use matcha_window::event::device_event::mouse_input::ScrollDelta;
use matcha_window::event::device_event::{
    DeviceEventData, DeviceEventState, ElementState, Key, Modifiers, MouseInput,
    MouseLogicalButton, NamedKey,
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
    type W = SelectTestSceneWidget<V>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let changed = widget.origin != self.origin || widget.trigger_size != self.trigger_size;
            widget.origin = self.origin;
            widget.trigger_size = self.trigger_size;
            widget.bg_clicks = self.bg_clicks.clone();
            let dirty = if changed {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            (widget, dirty)
        } else {
            (
                Box::new(SelectTestSceneWidget::<V> {
                    origin: self.origin,
                    trigger_size: self.trigger_size,
                    bg_clicks: self.bg_clicks.clone(),
                    _marker: std::marker::PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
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
}

impl<V: View> WidgetInput for SelectTestSceneWidget<V> {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: if self.bg_clicks.is_some() {
                HitPolicy::OPAQUE
            } else {
                HitPolicy::PASSTHROUGH
            },
            ..Default::default()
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
}

impl<V: View> WidgetRender for SelectTestSceneWidget<V> {
    fn paint_bounds(&self, _bounds: matcha_better_tree::metrics::Bounds) -> matcha_better_tree::metrics::Extent {
        matcha_better_tree::metrics::Extent::Empty
    }
}

fn setup_ui<V: View>(view: &V, viewport: Bounds) -> (StandaloneUi, FrameEnv) {
    let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
    let mut ui = StandaloneUi::new();
    ui.update(view, env);
    let summary = ui.poll(env);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    ui.layout(viewport, env);
    let _ = ui.sync_input_state(env);
    (ui, env)
}

fn settle_frame(ui: &mut StandaloneUi, viewport: Bounds, env: FrameEnv) -> PollSummary {
    let summary = ui.poll(env);
    ui.layout(viewport, env);
    let _ = ui.sync_input_state(env);
    summary
}

fn scroll_at(
    device: &mut DeviceEventState,
    ui: &mut StandaloneUi,
    pos: [f32; 2],
    delta: [f32; 2],
    env: FrameEnv,
) {
    move_mouse(device, ui, pos, env);
    let _ = mouse_event(
        device,
        ui,
        MouseInput::ScrollRaw {
            delta: ScrollDelta::PixelDelta(delta),
        },
        env,
    );
}

fn press_key(
    ui: &mut StandaloneUi,
    logical_key: Key,
    mods: Modifiers,
    env: FrameEnv,
) -> InputEffect {
    let down = key_event(logical_key.clone(), ElementState::Pressed(0), mods);
    let eff = ui.input(&down, env);
    let up = key_event(logical_key, ElementState::Released(0), mods);
    let _ = ui.input(&up, env);
    eff
}

#[test]
fn select_style_defaults_match_contract() {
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
    let (mut ui, env) = setup_ui(&view_placeholder, viewport);
    let scene_placeholder = ui.render(env).expect("render");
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
    ui.update(&view_selected, env);
    let summary = settle_frame(&mut ui, viewport, env);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    let scene_selected = ui.render(env).expect("render");
    assert!(scene_selected.phases[0].objects.len() >= 2);
}

#[test]
fn opening_a_menu_only_affects_its_own_mount() {
    let view = SelectTestScene::new([100.0, 80.0], Select::new(["One", "Two"]));
    let viewport = Bounds::xy(800.0, 600.0);
    let (mut a, env) = setup_ui(&view, viewport);
    let (mut b, _) = setup_ui(&view, viewport);
    let closed = b.render(env).expect("closed menu").phases[0].objects.len();
    click_at(&mut DeviceEventState::default(), &mut a, [120.0, 95.0], env);
    let _ = settle_frame(&mut a, viewport, env);
    let _ = settle_frame(&mut b, viewport, env);
    assert!(a.render(env).expect("opened menu").phases[0].objects.len() > closed);
    assert_eq!(b.render(env).expect("other mount").phases[0].objects.len(), closed);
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
                ChoiceOption::new("One"),
                ChoiceOption::new("Two (disabled)").disabled(true),
                ChoiceOption::new("Three"),
            ])
            .selected(selected)
            .on_change(move |idx| chosen_c.lock().expect("lock").push(idx)),
        )
        .with_trigger_size(240.0, 34.0)
    };

    let (mut ui, env) = setup_ui(&make_scene(None), viewport);
    let mut device = DeviceEventState::default();

    let closed_scene = ui.render(env).expect("closed render");
    let closed_count = closed_scene.phases[0].objects.len();

    // Click trigger center (100 + 120, 80 + 17).
    click_at(&mut device, &mut ui, [220.0, 97.0], env);
    let summary = settle_frame(&mut ui, viewport, env);
    assert_eq!(summary.next_poll, NextPoll::Wait);

    let open_scene = ui.render(env).expect("open render");
    assert!(
        open_scene.phases[0].objects.len() > closed_count,
        "open dropdown should render menu panel and items in overlay layer"
    );

    // First verify that rebuilding the View keeps the dropdown open.
    ui.update(&make_scene(None), env);
    let rebuild_summary = settle_frame(&mut ui, viewport, env);
    assert_eq!(rebuild_summary.next_poll, NextPoll::Wait);
    let after_rebuild_scene = ui.render(env).expect("post-rebuild render");
    assert_eq!(
        after_rebuild_scene.phases[0].objects.len(),
        open_scene.phases[0].objects.len(),
        "open state must survive View rebuilds"
    );

    // Clicking disabled option 1 (y = 118 + 4 + 30 + 15 = 167) must NOT fire on_change or close.
    click_at(&mut device, &mut ui, [200.0, 167.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
    assert!(chosen.lock().expect("lock").is_empty());
    let still_open_scene = ui.render(env).expect("still open render");
    assert!(still_open_scene.phases[0].objects.len() > closed_count);

    // Clicking enabled option 2 near the right edge of the matched trigger width (x = 330, y = 118 + 4 + 60 + 15 = 197).
    click_at(&mut device, &mut ui, [330.0, 197.0], env);
    let close_summary = settle_frame(&mut ui, viewport, env);
    assert_eq!(close_summary.next_poll, NextPoll::Wait);
    assert_eq!(*chosen.lock().expect("lock"), vec![2]);

    let closed_again = ui.render(env).expect("closed again");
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

    let (mut ui, env) = setup_ui(&scene, viewport);
    let mut device = DeviceEventState::default();
    let closed_count = ui.render(env).expect("closed").phases[0].objects.len();

    // While closed, clicking outside reaches the underlying background widget.
    click_at(&mut device, &mut ui, [500.0, 400.0], env);
    assert_eq!(bg_clicks.load(Ordering::Relaxed), 1);

    // Open the dropdown.
    click_at(&mut device, &mut ui, [150.0, 95.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
    assert!(ui.render(env).expect("open").phases[0].objects.len() > closed_count);

    // Clicking outside while open must dismiss the menu AND block the underlying background widget!
    click_at(&mut device, &mut ui, [500.0, 400.0], env);
    let summary = settle_frame(&mut ui, viewport, env);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    assert_eq!(
        bg_clicks.load(Ordering::Relaxed),
        1,
        "backdrop click must not leak to underlying widgets"
    );
    assert!(chosen.lock().expect("lock").is_empty());
    assert_eq!(
        ui.render(env).expect("dismissed").phases[0].objects.len(),
        closed_count
    );

    // After dismissal, clicking outside reaches the underlying widget again.
    click_at(&mut device, &mut ui, [500.0, 400.0], env);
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
            ChoiceOption::new("First"),
            ChoiceOption::new("Skipped").disabled(true),
            ChoiceOption::new("Third"),
            ChoiceOption::new("Fourth"),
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

    let (mut ui, env) = setup_ui(&view, viewport);
    let closed_count = ui.render(env).expect("closed").phases[0].objects.len();

    // Tab to focus the Select trigger.
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);

    // Ctrl+ArrowDown on trigger must pass through and NOT open.
    let ctrl_down = press_key(
        &mut ui,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::CONTROL,
        env,
    );
    assert_eq!(ctrl_down.propagation, Propagation::Continue);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(
        ui.render(env).expect("still closed").phases[0]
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
        &mut ui,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
    );
    assert_eq!(open_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);
    assert!(ui.render(env).expect("open").phases[0].objects.len() > closed_count);

    // Ctrl+Escape while open must pass through and NOT close.
    let ctrl_esc = press_key(
        &mut ui,
        Key::Named(NamedKey::Escape),
        Modifiers::CONTROL,
        env,
    );
    assert_eq!(ctrl_esc.propagation, Propagation::Continue);
    let _ = settle_frame(&mut ui, viewport, env);
    assert!(
        ui.render(env).expect("still open after ctrl+esc").phases[0]
            .objects
            .len()
            > closed_count
    );

    // ArrowDown skips disabled index 1 -> lands on index 2, Enter selects index 2 & closes.
    let nav_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::empty(),
        env,
    );
    assert_eq!(nav_eff.propagation, Propagation::Stop);
    let confirm_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
    );
    assert_eq!(confirm_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(*chosen.lock().expect("lock"), vec![2]);
    assert_eq!(
        ui.render(env).expect("closed after enter").phases[0]
            .objects
            .len(),
        closed_count
    );

    // Focus returned to trigger: ArrowDown re-opens, End jumps to 3, Escape closes without selecting!
    let reopen_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::empty(),
        env,
    );
    assert_eq!(reopen_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);

    let _ = press_key(&mut ui, Key::Named(NamedKey::End), Modifiers::empty(), env);
    let esc_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::Escape),
        Modifiers::empty(),
        env,
    );
    assert_eq!(esc_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(*chosen.lock().expect("lock"), vec![2]);
    assert_eq!(
        ui.render(env).expect("closed after escape").phases[0]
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

    let (mut ui, env) = setup_ui(&make(true), viewport);
    let mut device = DeviceEventState::default();
    let closed_count = ui.render(env).expect("closed").phases[0].objects.len();

    // Clicking disabled trigger does not open.
    click_at(&mut device, &mut ui, [150.0, 95.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(
        ui.render(env).expect("still closed").phases[0]
            .objects
            .len(),
        closed_count
    );

    // Enable, open, then disable while open -> dropdown closes cleanly.
    ui.update(&make(false), env);
    let _ = settle_frame(&mut ui, viewport, env);
    click_at(&mut device, &mut ui, [150.0, 95.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
    assert!(ui.render(env).expect("open").phases[0].objects.len() > closed_count);

    ui.update(&make(true), env);
    let summary = settle_frame(&mut ui, viewport, env);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    assert_eq!(
        ui.render(env).expect("closed after disable").phases[0]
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

    let (mut ui, env) = setup_ui(&view, viewport);
    let mut device = DeviceEventState::default();

    // Open menu (menu top = 50 + 34 + 4 = 88, inner top = 92, height = 100 -> bottom = 188).
    click_at(&mut device, &mut ui, [150.0, 67.0], env);
    let _ = settle_frame(&mut ui, viewport, env);

    // Wheel scroll down by 150px (negative dy in wheel convention increases scroll_offset).
    scroll_at(&mut device, &mut ui, [150.0, 120.0], [0.0, -150.0], env);
    let summary = settle_frame(&mut ui, viewport, env);
    assert_eq!(summary.next_poll, NextPoll::Wait);

    // At scroll_offset = 150px, top visible row at y = 92 + 15 = 107 is content_y = 165 -> index 5!
    click_at(&mut device, &mut ui, [150.0, 107.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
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

    let (mut ui, env) = setup_ui(&root, viewport);

    // Tab -> Before, Tab -> Select trigger.
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);

    // Open Select menu via Enter.
    let open_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
    );
    assert_eq!(open_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);

    // While open, Tab and Shift+Tab must stay trapped inside the popup (never escape to Before/After).
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::SHIFT, env);

    // Pressing Enter must still commit option 0 in the open menu, NOT activate Before or After!
    let commit_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
    );
    assert_eq!(commit_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(*chosen.lock().expect("lock"), vec![0]);
    assert_eq!(before_clicks.load(Ordering::Relaxed), 0);
    assert_eq!(after_clicks.load(Ordering::Relaxed), 0);

    // Now that the menu is closed, focus is back on Select trigger, so Tab moves to "After"!
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);
    let _ = press_key(
        &mut ui,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
    );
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

    let (mut ui, env) = setup_ui(&scene, viewport);
    let mut device = DeviceEventState::default();

    let closed_count = ui.render(env).expect("closed").phases[0].objects.len();

    let assert_trigger_focused_by_reopening = |ui: &mut StandaloneUi, label: &str| {
        let eff = press_key(ui, Key::Named(NamedKey::ArrowDown), Modifiers::empty(), env);
        assert_eq!(
            eff.propagation,
            Propagation::Stop,
            "ArrowDown should be handled by focused trigger after {label}"
        );
        let _ = settle_frame(ui, viewport, env);
        let open_objs = ui.render(env).expect("reopen").phases[0].objects.len();
        assert!(
            open_objs > closed_count,
            "menu should reopen via keyboard after focus returned on {label}"
        );
    };

    // Focus trigger via Tab and open with ArrowDown.
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);
    assert_trigger_focused_by_reopening(&mut ui, "initial Tab");

    // 1. Escape -> closes and restores focus to trigger.
    let esc_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::Escape),
        Modifiers::empty(),
        env,
    );
    assert_eq!(esc_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_trigger_focused_by_reopening(&mut ui, "Escape");

    // 2. Enter commit -> selects index 0, closes, and restores focus to trigger.
    let enter_eff = press_key(
        &mut ui,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
    );
    assert_eq!(enter_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(*chosen.lock().expect("lock"), vec![0]);
    assert_trigger_focused_by_reopening(&mut ui, "Enter commit");

    // 3. Space commit -> moves to index 1, commits with Space, closes, and restores focus to trigger.
    let _ = press_key(
        &mut ui,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::empty(),
        env,
    );
    let space_eff = press_key(&mut ui, Key::Character(" ".into()), Modifiers::empty(), env);
    assert_eq!(space_eff.propagation, Propagation::Stop);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(*chosen.lock().expect("lock"), vec![0, 1]);
    assert_trigger_focused_by_reopening(&mut ui, "Space commit");

    // 4. Option pointer click -> selects option 2 (y = 80 + 34 + 4 + 4 + 60 + 15 = 197),
    // closes, and restores focus to trigger.
    click_at(&mut device, &mut ui, [150.0, 197.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(*chosen.lock().expect("lock"), vec![0, 1, 2]);
    assert_trigger_focused_by_reopening(&mut ui, "option click");

    // 5. Backdrop outside click -> dismisses and restores focus to trigger!
    click_at(&mut device, &mut ui, [600.0, 450.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
    assert_eq!(*chosen.lock().expect("lock"), vec![0, 1, 2]);
    assert_trigger_focused_by_reopening(&mut ui, "backdrop click");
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

    let (mut ui, env) = setup_ui(&make(false), viewport);
    let mut device = DeviceEventState::default();

    // Open Select via click.
    click_at(&mut device, &mut ui, [80.0, 35.0], env);
    let _ = settle_frame(&mut ui, viewport, env);

    // Disable Select while open -> closes silently, releases Tab trap, and does not steal focus.
    ui.update(&make(true), env);
    let _ = settle_frame(&mut ui, viewport, env);

    // Pressing Tab now reaches "Other" (Select is disabled & trap is released).
    let _ = press_key(&mut ui, Key::Named(NamedKey::Tab), Modifiers::empty(), env);
    let _ = press_key(
        &mut ui,
        Key::Named(NamedKey::Enter),
        Modifiers::empty(),
        env,
    );
    assert_eq!(other_clicks.load(Ordering::Relaxed), 1);
}

#[test]
fn select_inherits_provided_palette_on_trigger_and_open_menu_with_live_switch_and_override() {
    use matcha_better_tree::provide::Provide;

    let viewport = Bounds::xy(600.0, 400.0);
    let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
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

    let mut ui = StandaloneUi::new();
    let mut device = DeviceEventState::default();
    ui.update(&make(dark), env);
    let _ = settle_frame(&mut ui, viewport, env);

    // Click trigger to open popup menu under Dark palette.
    click_at(&mut device, &mut ui, [100.0, 55.0], env);
    let _ = settle_frame(&mut ui, viewport, env);
    let dark_tex = scene_textures(&ui.render(env).expect("dark"));
    assert!(dark_tex.len() >= 6);

    // Live-switch Provide Dark -> Light while dropdown menu Overlay is STILL OPEN!
    ui.update(&make(light), env);
    let _ = settle_frame(&mut ui, viewport, env);
    let light_tex = scene_textures(&ui.render(env).expect("light"));
    assert_eq!(light_tex.len(), dark_tex.len());
    assert!(
        dark_tex.iter().zip(&light_tex).all(|(a, b)| a != b),
        "both trigger and open popup menu must re-render on live palette switch"
    );

    // Transparent probe drops trigger fill/focus-border + menu bg/border/active-ring objects.
    ui.update(&make(probe), env);
    let _ = settle_frame(&mut ui, viewport, env);
    let probe_tex = scene_textures(&ui.render(env).expect("probe"));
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
    let mut exp_ui = StandaloneUi::new();
    let mut exp_device = DeviceEventState::default();
    exp_ui.update(&make_explicit(probe), env);
    let _ = settle_frame(&mut exp_ui, viewport, env);
    click_at(&mut exp_device, &mut exp_ui, [100.0, 55.0], env);
    let _ = settle_frame(&mut exp_ui, viewport, env);
    let exp_tex_1 = scene_textures(&exp_ui.render(env).expect("e1"));
    assert_eq!(exp_tex_1.len(), dark_tex.len());

    exp_ui.update(&make_explicit(light), env);
    let _ = settle_frame(&mut exp_ui, viewport, env);
    let exp_tex_2 = scene_textures(&exp_ui.render(env).expect("e2"));
    assert_eq!(exp_tex_1, exp_tex_2);
}

#[test]
fn select_nested_inside_dialog_inherits_provided_palette_across_both_overlays() {
    use crate::control::Dialog;
    use matcha_better_tree::provide::Provide;

    let viewport = Bounds::xy(800.0, 600.0);
    let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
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

    let mut ui = StandaloneUi::new();
    ui.update(&make(dark), env);
    let _ = settle_frame(&mut ui, viewport, env);

    // Dialog focuses the Select inside it; press ArrowDown to open the nested Select menu Overlay.
    let _ = press_key(
        &mut ui,
        Key::Named(NamedKey::ArrowDown),
        Modifiers::empty(),
        env,
    );
    let _ = settle_frame(&mut ui, viewport, env);
    let dark_tex = scene_textures(&ui.render(env).expect("dark nested"));
    assert!(dark_tex.len() >= 10);

    // Switch Provide Dark -> Light while Dialog + nested Select menu are BOTH open!
    ui.update(&make(light), env);
    let _ = settle_frame(&mut ui, viewport, env);
    let light_tex = scene_textures(&ui.render(env).expect("light nested"));
    assert_eq!(light_tex.len(), dark_tex.len());
    assert!(
        dark_tex.iter().zip(&light_tex).all(|(a, b)| a != b),
        "dialog, select trigger, and nested select menu must all re-render on live switch"
    );

    // Probe confirms Dialog + Select trigger + Select menu all read the inherited palette.
    ui.update(&make(probe), env);
    let _ = settle_frame(&mut ui, viewport, env);
    let probe_tex = scene_textures(&ui.render(env).expect("probe nested"));
    assert!(probe_tex.len() + 6 <= dark_tex.len());
}

#[test]
fn select_menu_smooth_scrolls_line_delta_updates_hover_and_respects_overrides() {
    use crate::function::SmoothScroll;
    use matcha_better_tree::provide::Provide;
    use std::time::Duration;
    use web_time::Instant;

    let viewport = Bounds::xy(800.0, 600.0);
    let style = SelectStyle {
        menu_padding: 4.0,
        menu_max_height: 108.0, // inner height = 100px
        item_height: 30.0,      // 12 options = 360px -> max_scroll = 260px
        ..SelectStyle::default()
    };
    let options: Vec<String> = (0..12).map(|i| format!("Option {i}")).collect();
    let t0 = Instant::now();
    let env0 = FrameEnv::default().with_frame_time(t0);

    // 1. Default smooth scroll interpolates LineDelta across poll frames and selects scrolled row.
    let chosen = Arc::new(Mutex::new(Vec::new()));
    let chosen_c = Arc::clone(&chosen);
    let view = SelectTestScene::new(
        [100.0, 50.0],
        Select::new(options.clone())
            .style(style)
            .on_change(move |idx| chosen_c.lock().expect("lock").push(idx)),
    )
    .with_trigger_size(180.0, 34.0);

    let (mut ui, _) = setup_ui(&view, viewport);
    let mut device = DeviceEventState::default();
    click_at(&mut device, &mut ui, [150.0, 67.0], env0);
    let _ = settle_frame(&mut ui, viewport, env0);

    // Menu inner top = 92. Hover row at y = 107 (initially Option 0), then scroll -3 lines (120px).
    move_mouse(&mut device, &mut ui, [150.0, 107.0], env0);
    let before_textures = scene_textures(&ui.render(env0).expect("render before"));
    let _ = mouse_event(
        &mut device,
        &mut ui,
        MouseInput::ScrollRaw {
            delta: ScrollDelta::LineDelta(0.0, -3.0),
        },
        env0,
    );

    let s1 = settle_frame(&mut ui, viewport, FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60)));
    assert_eq!(s1.next_poll, NextPoll::Poll);
    let mid_textures = scene_textures(&ui.render(env0).expect("render mid"));
    assert_ne!(mid_textures, before_textures);

    let s_done = settle_frame(&mut ui, viewport, FrameEnv::default().with_frame_time(t0 + Duration::from_secs(2)));
    assert_eq!(s_done.next_poll, NextPoll::Wait);

    // At scroll_offset = 120px, clicking y = 107 hits content_y = 135 -> Option 4.
    click_at(&mut device, &mut ui, [150.0, 107.0], env0);
    let _ = settle_frame(&mut ui, viewport, env0);
    assert_eq!(*chosen.lock().expect("lock"), vec![4]);

    // 2. Closing menu / pressing ArrowDown cancels an active smooth animation.
    click_at(&mut device, &mut ui, [150.0, 67.0], env0);
    let _ = settle_frame(&mut ui, viewport, env0);
    move_mouse(&mut device, &mut ui, [150.0, 107.0], env0);
    let _ = mouse_event(
        &mut device,
        &mut ui,
        MouseInput::ScrollRaw {
            delta: ScrollDelta::LineDelta(0.0, -3.0),
        },
        env0,
    );
    let _ = press_key(&mut ui, Key::Named(NamedKey::ArrowDown), Modifiers::empty(), env0);
    let s_kb = settle_frame(&mut ui, viewport, FrameEnv::default().with_frame_time(t0 + Duration::from_millis(60)));
    assert_eq!(s_kb.next_poll, NextPoll::Wait);

    // 3. Explicit .smooth_scroll(false) applies LineDelta immediately.
    let chosen_off = Arc::new(Mutex::new(Vec::new()));
    let chosen_off_c = Arc::clone(&chosen_off);
    let view_off = SelectTestScene::new(
        [100.0, 50.0],
        Select::new(options.clone())
            .style(style)
            .smooth_scroll(false)
            .on_change(move |idx| chosen_off_c.lock().expect("lock").push(idx)),
    )
    .with_trigger_size(180.0, 34.0);
    let mut ui_off = StandaloneUi::new();
    ui_off.update(&view_off, env0);
    let _ = settle_frame(&mut ui_off, viewport, env0);
    let mut dev_off = DeviceEventState::default();
    click_at(&mut dev_off, &mut ui_off, [150.0, 67.0], env0);
    let _ = settle_frame(&mut ui_off, viewport, env0);
    move_mouse(&mut dev_off, &mut ui_off, [150.0, 107.0], env0);
    let _ = mouse_event(
        &mut dev_off,
        &mut ui_off,
        MouseInput::ScrollRaw {
            delta: ScrollDelta::LineDelta(0.0, -3.0),
        },
        env0,
    );
    let s_off = settle_frame(&mut ui_off, viewport, env0);
    assert_eq!(s_off.next_poll, NextPoll::Wait);
    click_at(&mut dev_off, &mut ui_off, [150.0, 107.0], env0);
    let _ = settle_frame(&mut ui_off, viewport, env0);
    assert_eq!(*chosen_off.lock().expect("lock"), vec![4]);

    // 4. Provide<SmoothScroll::DISABLED> propagates into the Select Overlay portal.
    let chosen_prov = Arc::new(Mutex::new(Vec::new()));
    let chosen_prov_c = Arc::clone(&chosen_prov);
    let view_prov = Provide::new(
        SmoothScroll::DISABLED,
        SelectTestScene::new(
            [100.0, 50.0],
            Select::new(options)
                .style(style)
                .on_change(move |idx| chosen_prov_c.lock().expect("lock").push(idx)),
        )
        .with_trigger_size(180.0, 34.0),
    );
    let mut ui_prov = StandaloneUi::new();
    ui_prov.update(&view_prov, env0);
    let _ = settle_frame(&mut ui_prov, viewport, env0);
    let mut dev_prov = DeviceEventState::default();
    click_at(&mut dev_prov, &mut ui_prov, [150.0, 67.0], env0);
    let _ = settle_frame(&mut ui_prov, viewport, env0);
    move_mouse(&mut dev_prov, &mut ui_prov, [150.0, 107.0], env0);
    let _ = mouse_event(
        &mut dev_prov,
        &mut ui_prov,
        MouseInput::ScrollRaw {
            delta: ScrollDelta::LineDelta(0.0, -3.0),
        },
        env0,
    );
    let s_prov = settle_frame(&mut ui_prov, viewport, env0);
    assert_eq!(s_prov.next_poll, NextPoll::Wait);
    click_at(&mut dev_prov, &mut ui_prov, [150.0, 107.0], env0);
    let _ = settle_frame(&mut ui_prov, viewport, env0);
    assert_eq!(*chosen_prov.lock().expect("lock"), vec![4]);
}
