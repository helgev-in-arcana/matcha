//! Pointer and keyboard activation of controls.
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, FocusPolicy, HitPolicy, InputEffect, InputPolicy, MouseRay,
    PointerCapture, Propagation, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};

use crate::function::{ClickState, FocusChange, SharedCallback};

// Forward the common WidgetInput hooks. Each control owns hit testing
// and supplies its activation value and callback in input().
macro_rules! delegate_pressable {
    ($field:ident) => {
        fn notify(
            &mut self,
            event: matcha_better_tree::widget::WidgetEvent,
            _: &mut matcha_better_tree::context::Context<'_>,
        ) -> matcha_better_tree::widget::Dirty {
            self.$field.handle_notify(event)
        }

        fn input_policy(&self) -> matcha_better_tree::widget::InputPolicy {
            self.$field.input_policy()
        }

        fn cursor(
            &self,
            _: matcha_better_tree::metrics::Bounds,
            _: matcha_better_tree::widget::MouseRay,
            _: &mut matcha_better_tree::context::Context<'_>,
        ) -> Option<matcha_better_tree::widget::CursorIcon> {
            self.$field.cursor()
        }
    };
}
pub(super) use delegate_pressable;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum PointerPress {
    #[default]
    Idle,
    Inside,
    Outside,
}

/// Shared retained press, hover, focus, and keyboard (`Enter`/`Space`) state machine for
/// action and toggle controls ([`super::Button`], [`super::Checkbox`], [`super::Switch`]).
#[derive(Debug, Default)]
pub(super) struct PressableState {
    disabled: bool,
    hovered: bool,
    pointer: PointerPress,
    focus: Option<FocusChange>,
    space_pressed: bool,
}

impl PressableState {
    /// Creates a new state machine with the given initial `disabled` flag.
    #[must_use]
    pub fn new(disabled: bool) -> Self {
        Self {
            disabled,
            ..Self::default()
        }
    }

    /// Computes the current [`ClickState`] snapshot for visual styling.
    #[must_use]
    pub fn click_state(&self) -> ClickState {
        if self.disabled {
            return ClickState {
                disabled: true,
                ..ClickState::default()
            };
        }
        ClickState {
            hovered: self.hovered,
            pressed: self.space_pressed || self.pointer == PointerPress::Inside,
            focused: self.focus.is_some(),
            focus_visible: self.focus.is_some_and(FocusChange::is_focus_visible),
            disabled: false,
        }
    }

    /// Updates `disabled`, clearing active press state when transitioning to disabled.
    pub fn set_disabled(&mut self, disabled: bool) -> Dirty {
        let prev = self.click_state();
        if !self.disabled && disabled {
            self.pointer = PointerPress::Idle;
            self.space_pressed = false;
        }
        self.disabled = disabled;
        self.dirty_since(prev)
    }

    /// Disabled controls still block hits but are skipped by focus traversal.
    #[must_use]
    pub fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            focus: if self.disabled {
                FocusPolicy::None
            } else {
                FocusPolicy::TabStop
            },
            ..Default::default()
        }
    }

    /// Returns [`CursorIcon::Pointer`] while enabled and `None` when disabled.
    #[must_use]
    pub fn cursor(&self) -> Option<CursorIcon> {
        if self.disabled {
            None
        } else {
            Some(CursorIcon::Pointer)
        }
    }

    /// Handles framework hover, focus, and pointer-capture-loss notifications.
    pub fn handle_notify(&mut self, event: WidgetEvent) -> Dirty {
        let prev = self.click_state();
        match event {
            WidgetEvent::AppLifecycle(_) => return Dirty::empty(),
            WidgetEvent::HoverChanged(presence) => {
                self.hovered = presence.is_within();
            }
            WidgetEvent::PressedChanged(_) => {}
            WidgetEvent::FocusChanged { presence, reason } => {
                let change = FocusChange::new(presence, reason);
                self.focus = change.is_focused().then_some(change);
                if !presence.is_direct() {
                    self.space_pressed = false;
                }
            }
            WidgetEvent::CaptureLost => {
                self.pointer = PointerPress::Idle;
            }
        }
        self.dirty_since(prev)
    }

    /// Processes pointer press/move/release and keyboard `Enter`/`Space` activation.
    pub fn handle_input<T>(
        &mut self,
        event: &DeviceEvent,
        hit_test: impl FnOnce(MouseRay) -> bool,
        callback: Option<&SharedCallback<T>>,
        value: T,
    ) -> InputEffect {
        let on_activate = || {
            if let Some(callback) = callback {
                callback(value);
            }
        };
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(event, *mouse_event, hit_test, on_activate),
            DeviceEventData::Keyboard(key) => {
                self.handle_keyboard(key, &[NamedKey::Enter], on_activate)
            }
            _ => InputEffect::default(),
        }
    }

    fn handle_mouse(
        &mut self,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
        hit_test: impl FnOnce(MouseRay) -> bool,
        on_activate: impl FnOnce(),
    ) -> InputEffect {
        let prev = self.click_state();
        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.disabled || !event.mouse_ray().is_some_and(hit_test) {
                    return InputEffect::default();
                }
                self.pointer = PointerPress::Inside;
                InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.disabled || self.pointer == PointerPress::Idle {
                    return InputEffect::default();
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if std::mem::take(&mut self.pointer) == PointerPress::Idle {
                    return InputEffect::default();
                }
                let hit = !self.disabled && event.mouse_ray().is_some_and(hit_test);
                let dirty = self.dirty_since(prev);
                if hit {
                    on_activate();
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            _ => {
                if self.pointer != PointerPress::Idle && !self.disabled {
                    if matches!(mouse_event, None | Some(MouseInput::Moved { .. })) {
                        self.pointer = if event.mouse_ray().is_some_and(hit_test) {
                            PointerPress::Inside
                        } else {
                            PointerPress::Outside
                        };
                    }
                    InputEffect {
                        dirty: self.dirty_since(prev),
                        propagation: Propagation::Continue,
                        capture: PointerCapture::Shared,
                    }
                } else {
                    InputEffect::default()
                }
            }
        }
    }

    fn handle_keyboard(
        &mut self,
        key: &KeyInput,
        activation_keys: &[NamedKey],
        on_activate: impl FnOnce(),
    ) -> InputEffect {
        if self.disabled || !self.focus.is_some_and(FocusChange::is_direct) {
            return InputEffect::default();
        }
        let prev = self.click_state();
        let no_cmd_mods = !super::has_command_modifier(key);
        match key.logical_key() {
            Key::Named(named) if activation_keys.contains(named) => {
                if matches!(key.state(), ElementState::Pressed(_)) && no_cmd_mods {
                    if !key.is_repeat() {
                        on_activate();
                    }
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
            }
            Key::Character(text) if text == " " => match key.state() {
                ElementState::Pressed(_) => {
                    if !key.is_repeat() && no_cmd_mods {
                        self.space_pressed = true;
                        return InputEffect {
                            dirty: self.dirty_since(prev),
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        };
                    } else if self.space_pressed {
                        return InputEffect {
                            dirty: Dirty::empty(),
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        };
                    }
                }
                ElementState::Released(_) if self.space_pressed => {
                    self.space_pressed = false;
                    let dirty = self.dirty_since(prev);
                    on_activate();
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
                _ => {}
            },
            _ => {}
        }
        InputEffect::default()
    }

    #[inline]
    fn dirty_since(&self, prev: ClickState) -> Dirty {
        if self.click_state() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }
}

#[derive(Default, PartialEq, Eq)]
pub(super) struct CloseVisual {
    pub close_highlighted: bool,
    pub focus_visible: bool,
}

/// The containing widget owns focus, but only its close icon responds to clicks.
pub(super) struct CloseButton {
    action: Option<SharedCallback<()>>,
    press: PressableState,
}

impl CloseButton {
    pub fn new(action: Option<SharedCallback<()>>) -> Self {
        Self {
            action,
            press: PressableState::default(),
        }
    }

    pub fn visible(&self) -> bool {
        self.action.is_some()
    }

    pub fn update(&mut self, action: Option<SharedCallback<()>>) {
        if action.is_none() {
            self.press.hovered = false;
            self.press.pointer = PointerPress::Idle;
            self.press.space_pressed = false;
        }
        self.action = action;
    }

    pub fn visual(&self) -> CloseVisual {
        if !self.visible() {
            return CloseVisual::default();
        }
        let state = self.press.click_state();
        CloseVisual {
            close_highlighted: state.hovered || state.pressed,
            focus_visible: state.focus_visible,
        }
    }

    fn dirty_since(&self, prev: CloseVisual) -> Dirty {
        if self.visual() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    pub fn notify(&mut self, event: WidgetEvent) -> Dirty {
        // Entering the parent alone does not imply hovering its close icon.
        if matches!(event, WidgetEvent::HoverChanged(presence) if presence.is_within()) {
            return Dirty::empty();
        }
        let prev = self.visual();
        let _ = self.press.handle_notify(event);
        self.dirty_since(prev)
    }

    pub fn input_policy(&self) -> InputPolicy {
        if !self.visible() {
            return InputPolicy::default();
        }
        self.press.input_policy()
    }

    pub fn input(
        &mut self,
        event: &DeviceEvent,
        hit: bool,
        activation_keys: &[NamedKey],
    ) -> InputEffect {
        let Some(action) = &self.action else {
            return InputEffect::default();
        };
        let prev = self.visual();
        let mut effect = match event.event() {
            DeviceEventData::MouseInput { event: mouse, .. } => {
                match mouse {
                    None | Some(MouseInput::Moved { .. }) => self.press.hovered = hit,
                    Some(MouseInput::Click {
                        button: MouseLogicalButton::Primary,
                        click_state: ElementState::Pressed(_),
                    }) if hit => self.press.hovered = true,
                    Some(MouseInput::Click {
                        button: MouseLogicalButton::Primary,
                        click_state: ElementState::Released(_),
                    }) if self.press.pointer != PointerPress::Idle => self.press.hovered = hit,
                    _ => {}
                }
                self.press
                    .handle_mouse(event, *mouse, |_| hit, || action(()))
            }
            DeviceEventData::Keyboard(key) if !super::has_command_modifier(key) => self
                .press
                .handle_keyboard(key, activation_keys, || action(())),
            _ => return InputEffect::default(),
        };
        // A press and a hover have the same appearance here.
        effect.dirty = self.dirty_since(prev);
        effect
    }
}
