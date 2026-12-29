//! Pointer and keyboard activation of controls.
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, FocusPolicy, FocusReason, InputEffect, MouseRay,
    PointerCapture, Presence, Propagation, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};

use crate::function::ClickState;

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
    focus_presence: Presence,
    focus_visible: bool,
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
                hovered: false,
                pressed: false,
                focused: false,
                focus_visible: false,
                disabled: true,
            };
        }
        ClickState {
            hovered: self.hovered,
            pressed: self.space_pressed || self.pointer == PointerPress::Inside,
            focused: self.focus_presence.is_within(),
            focus_visible: self.focus_visible,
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

    /// Returns [`FocusPolicy::TabStop`] while enabled and [`FocusPolicy::None`] when disabled.
    #[must_use]
    pub fn focus_policy(&self) -> FocusPolicy {
        if self.disabled {
            FocusPolicy::None
        } else {
            FocusPolicy::TabStop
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
                self.focus_presence = presence;
                self.focus_visible = presence.is_within() && reason == FocusReason::Keyboard;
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
    pub fn handle_input(
        &mut self,
        event: &DeviceEvent,
        hit_test: impl FnOnce(MouseRay) -> bool,
        on_activate: impl FnOnce(),
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(event, *mouse_event, hit_test, on_activate),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key, on_activate),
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

    fn handle_keyboard(&mut self, key: &KeyInput, on_activate: impl FnOnce()) -> InputEffect {
        if self.disabled || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        let prev = self.click_state();
        let no_cmd_mods = !key.ctrl_held() && !key.alt_held() && !key.super_held();
        match key.logical_key() {
            Key::Named(NamedKey::Enter) => {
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
