//! Interaction shared by single- and dual-thumb sliders.

use matcha_better_tree::widget::{
    CursorIcon, Dirty, FocusPolicy, FocusReason, HitPolicy, InputEffect, InputPolicy,
    PointerCapture, Propagation, WidgetEvent,
};

use crate::function::SharedCallback;

/// The pressed thumb stays fixed until release, even if keyboard focus switches thumbs.
/// Compare moves with the last proposal because a controlled value can lag behind input.
struct Drag<Value, Thumb> {
    thumb: Thumb,
    last: Value,
    changed: bool,
}

impl<Value: Copy + PartialEq, Thumb> Drag<Value, Thumb> {
    fn update(&mut self, next: Value, callback: &Option<SharedCallback<Value>>) {
        if self.last != next {
            self.last = next;
            self.changed = true;
            if let Some(change) = callback {
                change(next);
            }
        }
    }
}

pub(super) struct SliderInput<Value, Thumb = ()> {
    pub on_change: Option<SharedCallback<Value>>,
    pub on_commit: Option<SharedCallback<Value>>,
    pub hovered: bool,
    pub hovered_thumb: Option<Thumb>,
    focus: Option<FocusReason>,
    drag: Option<Drag<Value, Thumb>>,
}

impl<Value: Copy + PartialEq, Thumb: Copy> SliderInput<Value, Thumb> {
    pub fn new(
        on_change: Option<SharedCallback<Value>>,
        on_commit: Option<SharedCallback<Value>>,
    ) -> Self {
        Self {
            on_change,
            on_commit,
            hovered: false,
            hovered_thumb: None,
            focus: None,
            drag: None,
        }
    }

    pub fn disable(&mut self) {
        self.drag = None;
        self.hovered_thumb = None;
    }

    pub fn focused(&self) -> bool {
        self.focus.is_some()
    }

    pub fn focus_visible(&self, disabled: bool) -> bool {
        !disabled && self.focus == Some(FocusReason::Keyboard)
    }

    pub fn dragged_thumb(&self) -> Option<Thumb> {
        self.drag.as_ref().map(|drag| drag.thumb)
    }

    pub fn cursor(&self, disabled: bool) -> Option<CursorIcon> {
        if disabled {
            None
        } else if self.drag.is_some() {
            Some(CursorIcon::Grabbing)
        } else {
            Some(CursorIcon::Pointer)
        }
    }

    pub fn notify(&mut self, event: WidgetEvent, disabled: bool) -> Dirty {
        let redraw = match event {
            WidgetEvent::HoverChanged(presence) if self.hovered != presence.is_within() => {
                self.hovered = presence.is_within();
                if !self.hovered {
                    self.hovered_thumb = None;
                }
                !disabled
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                let previous = self.focus_visible(disabled);
                self.focus = presence.is_direct().then_some(reason);
                self.focus_visible(disabled) != previous
            }
            WidgetEvent::CaptureLost => self.drag.take().is_some(),
            _ => false,
        };
        if redraw {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    pub fn pass(&self) -> InputEffect {
        InputEffect {
            capture: if self.drag.is_some() {
                PointerCapture::Exclusive
            } else {
                PointerCapture::None
            },
            ..InputEffect::default()
        }
    }

    pub fn handled(&self, dirty: Dirty) -> InputEffect {
        InputEffect {
            dirty,
            propagation: Propagation::Stop,
            ..self.pass()
        }
    }

    pub fn begin(&mut self, thumb: Thumb, current: Value, next: Value) -> InputEffect {
        self.hovered_thumb = Some(thumb);
        self.drag = Some(Drag {
            thumb,
            last: current,
            changed: false,
        });
        self.drag_to(next);
        self.handled(Dirty::RENDER)
    }

    pub fn drag_to(&mut self, next: Value) {
        if let Some(drag) = &mut self.drag {
            drag.update(next, &self.on_change);
        }
    }

    pub fn release(&mut self, next: Option<Value>) -> InputEffect {
        let Some(mut drag) = self.drag.take() else {
            return InputEffect::default();
        };
        if let Some(next) = next {
            drag.update(next, &self.on_change);
        }
        if drag.changed
            && let Some(commit) = &self.on_commit
        {
            commit(drag.last);
        }
        self.handled(Dirty::RENDER)
    }

    pub fn key_change(&self, current: Value, next: Value) -> InputEffect {
        if current != next {
            if let Some(change) = &self.on_change {
                change(next);
            }
            if let Some(commit) = &self.on_commit {
                commit(next);
            }
        }
        self.handled(Dirty::empty())
    }
}

pub(super) fn slider_input_policy(disabled: bool) -> InputPolicy {
    InputPolicy {
        hit: HitPolicy::OPAQUE,
        focus: if disabled {
            FocusPolicy::None
        } else {
            FocusPolicy::TabStop
        },
        ..Default::default()
    }
}
