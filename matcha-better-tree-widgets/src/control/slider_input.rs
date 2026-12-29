//! Interaction shared by single- and dual-thumb sliders.

use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, FocusPolicy, FocusReason, HitPolicy, InputEffect, InputPolicy,
    PointerCapture, Propagation, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, KeyInput, MouseInput, MouseLogicalButton,
};

use crate::function::SharedCallback;
use crate::metrics::rect_hit_test;

/// Slider-specific work remaining after input routing. Coordinates are local.
pub(super) enum SliderAction<'a, Thumb> {
    Press(f32),
    Drag(Thumb, f32),
    Release(Thumb, Option<f32>),
    Hover(Option<f32>),
    Key(&'a KeyInput),
    Done(InputEffect),
}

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
    on_change: Option<SharedCallback<Value>>,
    on_commit: Option<SharedCallback<Value>>,
    pub disabled: bool,
    pub hovered: bool,
    pub hovered_thumb: Option<Thumb>,
    focus: Option<FocusReason>,
    drag: Option<Drag<Value, Thumb>>,
}

impl<Value: Copy + PartialEq, Thumb: Copy> SliderInput<Value, Thumb> {
    pub fn new(
        disabled: bool,
        on_change: Option<SharedCallback<Value>>,
        on_commit: Option<SharedCallback<Value>>,
    ) -> Self {
        Self {
            disabled,
            on_change,
            on_commit,
            hovered: false,
            hovered_thumb: None,
            focus: None,
            drag: None,
        }
    }

    pub fn update(
        &mut self,
        disabled: bool,
        on_change: Option<SharedCallback<Value>>,
        on_commit: Option<SharedCallback<Value>>,
    ) {
        if !self.disabled && disabled {
            self.drag = None;
            self.hovered_thumb = None;
        }
        self.disabled = disabled;
        self.on_change = on_change;
        self.on_commit = on_commit;
    }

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

    pub fn action<'a>(&self, bounds: Bounds, event: &'a DeviceEvent) -> SliderAction<'a, Thumb> {
        use SliderAction::{Done, Drag, Hover, Key, Press, Release};

        if self.disabled {
            return Done(InputEffect::default());
        }
        let mouse = match event.event() {
            DeviceEventData::Keyboard(key)
                if self.focus.is_some() && matches!(key.state(), ElementState::Pressed(_)) =>
            {
                return if key.ctrl_held() || key.alt_held() || key.super_held() {
                    Done(self.pass())
                } else {
                    Key(key)
                };
            }
            DeviceEventData::MouseInput { event, .. } => event,
            _ => return Done(InputEffect::default()),
        };
        let x = || event.mouse_position().map(|[x, _]| x);
        match mouse {
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. }) => Done(self.pass()),
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if event
                    .mouse_ray()
                    .is_some_and(|ray| rect_hit_test(bounds, ray))
                    && let Some(x) = x()
                {
                    Press(x)
                } else {
                    Done(InputEffect::default())
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => match self.dragged_thumb() {
                Some(thumb) => Release(thumb, x()),
                None => Done(InputEffect::default()),
            },
            None | Some(MouseInput::Moved { .. }) => match self.dragged_thumb() {
                Some(thumb) => {
                    x().map_or_else(|| Done(self.handled(Dirty::empty())), |x| Drag(thumb, x))
                }
                None => Hover(if self.hovered { x() } else { None }),
            },
            _ if self.drag.is_some() => Done(self.handled(Dirty::empty())),
            _ => Done(InputEffect::default()),
        }
    }

    pub fn focus_visible(&self) -> bool {
        !self.disabled && self.focus == Some(FocusReason::Keyboard)
    }

    pub fn dragged_thumb(&self) -> Option<Thumb> {
        self.drag.as_ref().map(|drag| drag.thumb)
    }

    pub fn cursor(&self) -> Option<CursorIcon> {
        if self.disabled {
            None
        } else if self.drag.is_some() {
            Some(CursorIcon::Grabbing)
        } else {
            Some(CursorIcon::Pointer)
        }
    }

    pub fn notify(&mut self, event: WidgetEvent) -> Dirty {
        let redraw = match event {
            WidgetEvent::HoverChanged(presence) if self.hovered != presence.is_within() => {
                self.hovered = presence.is_within();
                if !self.hovered {
                    self.hovered_thumb = None;
                }
                !self.disabled
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                let previous = self.focus_visible();
                self.focus = presence.is_direct().then_some(reason);
                self.focus_visible() != previous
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
