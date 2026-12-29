//! Shared input for the headers of tabs and accordion sections.
use matcha_better_tree::widget::{Dirty, InputEffect, PointerCapture, Propagation, WidgetEvent};
use matcha_window::event::device_event::{
    ElementState, Key, MouseInput, MouseLogicalButton, NamedKey,
};

use crate::metrics::Axis;

/// Movement wraps across enabled headers, including the current one
/// when all the other headers are disabled.
pub(super) fn navigation_target(
    key: &Key,
    axis: Axis,
    current: usize,
    len: usize,
    enabled: impl Fn(usize) -> bool,
) -> Option<usize> {
    let Key::Named(key) = key else {
        return None;
    };
    let start = current.min(len.checked_sub(1)?);
    match (axis, *key) {
        (_, NamedKey::Home) => (0..len).find(|&i| enabled(i)),
        (_, NamedKey::End) => (0..len).rfind(|&i| enabled(i)),
        (Axis::Horizontal, NamedKey::ArrowRight) | (Axis::Vertical, NamedKey::ArrowDown) => {
            (start + 1..len).chain(0..=start).find(|&i| enabled(i))
        }
        (Axis::Horizontal, NamedKey::ArrowLeft) | (Axis::Vertical, NamedKey::ArrowUp) => (0..start)
            .rev()
            .chain((start..len).rev())
            .find(|&i| enabled(i)),
        _ => None,
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct HeaderPointer {
    pub hovered: Option<usize>,
    pressed: Option<HeaderPress>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeaderPress {
    index: usize,
    // Hover notifications may clear the highlight between pointer moves.
    inside: bool,
}

pub(super) enum HeaderAction {
    Press(usize),
    Activate(usize),
}

impl HeaderPointer {
    pub fn pressed_inside(self, index: usize) -> bool {
        self.pressed.is_some_and(|p| p.index == index && p.inside)
    }

    pub fn capture(self) -> PointerCapture {
        if self.pressed.is_some() {
            PointerCapture::Shared
        } else {
            PointerCapture::None
        }
    }

    pub fn retain_enabled(mut self, enabled: impl Fn(usize) -> bool) -> Self {
        self.pressed = self.pressed.filter(|p| enabled(p.index));
        self.hovered = self.hovered.filter(|&index| enabled(index));
        self
    }

    fn dirty_since(self, previous: Self) -> Dirty {
        if self == previous {
            Dirty::empty()
        } else {
            Dirty::RENDER
        }
    }

    pub fn notify(&mut self, event: WidgetEvent) -> Dirty {
        let previous = *self;
        match event {
            WidgetEvent::HoverChanged(presence) if !presence.is_direct() => self.hovered = None,
            WidgetEvent::CaptureLost => self.pressed = None,
            _ => {}
        }
        self.dirty_since(previous)
    }

    pub fn mouse(
        &mut self,
        mouse: Option<MouseInput>,
        hit: impl FnOnce() -> Option<usize>,
    ) -> (InputEffect, Option<HeaderAction>) {
        let previous = *self;
        let mut effect = InputEffect::default();
        let mut action = None;
        match mouse {
            Some(MouseInput::Click {
                click_state,
                button: MouseLogicalButton::Primary,
            }) => {
                match click_state {
                    ElementState::Pressed(_) => {
                        let Some(index) = hit() else {
                            return (effect, None);
                        };
                        self.hovered = Some(index);
                        self.pressed = Some(HeaderPress {
                            index,
                            inside: true,
                        });
                        action = Some(HeaderAction::Press(index));
                    }
                    ElementState::Released(_) => {
                        let Some(pressed) = self.pressed.take() else {
                            return (effect, None);
                        };
                        self.hovered = hit();
                        if self.hovered == Some(pressed.index) {
                            action = Some(HeaderAction::Activate(pressed.index));
                        }
                    }
                    ElementState::LongPressed(_) if self.pressed.is_none() => {
                        return (effect, None);
                    }
                    ElementState::LongPressed(_) => {}
                }
                effect.propagation = Propagation::Stop;
            }
            None | Some(MouseInput::Moved { .. }) => {
                self.hovered = hit();
                if let Some(pressed) = &mut self.pressed {
                    pressed.inside = self.hovered == Some(pressed.index);
                }
            }
            _ => {}
        }
        effect.dirty = self.dirty_since(previous);
        effect.capture = self.capture();
        (effect, action)
    }
}
