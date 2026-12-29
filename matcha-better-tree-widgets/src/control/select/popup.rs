//! Full-viewport light-dismiss overlay backdrop wrapping the anchored [`SelectMenu`].

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, FocusPolicy, FocusScope, HitPolicy, InputEffect, InputPolicy,
    LayoutEffect, MeasureChildren, MouseRay, NextPoll, PointerCapture, PollEffect, Propagation,
    TreeContext, View, Widget, WidgetEvent, WidgetInput, WidgetRender, WidgetState,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::Matrix4;

use crate::layout::Anchored;
use crate::metrics::{rect_hit_test, sanitize_bounds, sanitize_measured, sanitize_range};

use super::super::has_command_modifier;
use super::menu::SelectMenu;
use super::state::PopupState;

pub struct SelectPopupBackdrop {
    popup: PopupState,
    anchored: Anchored<SelectMenu>,
}

impl SelectPopupBackdrop {
    #[must_use]
    pub fn new(popup: PopupState, anchored: Anchored<SelectMenu>) -> Self {
        Self { popup, anchored }
    }
}

impl View for SelectPopupBackdrop {
    type W = SelectPopupBackdropWidget;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| {
            Box::new(SelectPopupBackdropWidget {
                popup: self.popup.clone(),
                last_open: false,
                pressed_backdrop: false,
            })
        });
        ctx.children(|children| children.child(&self.anchored));
        (widget, Dirty::empty())
    }
}

pub struct SelectPopupBackdropWidget {
    popup: PopupState,
    last_open: bool,
    pressed_backdrop: bool,
}

impl SelectPopupBackdropWidget {
    #[inline]
    fn active_capture(&self) -> PointerCapture {
        if self.pressed_backdrop {
            PointerCapture::Shared
        } else {
            PointerCapture::None
        }
    }

    fn handle_mouse(
        &mut self,
        mouse_event: Option<MouseInput>,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                self.pressed_backdrop = true;
                self.popup.dismiss(ctx);
                InputEffect {
                    dirty: Dirty::RENDER,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(_),
                button: MouseLogicalButton::Primary,
            }) => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: self.active_capture(),
            },
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                self.pressed_backdrop = false;
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Some(
                MouseInput::Click { .. }
                | MouseInput::Scroll { .. }
                | MouseInput::ScrollRaw { .. },
            ) => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: self.active_capture(),
            },
            _ if self.pressed_backdrop => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::Shared,
            },
            _ => InputEffect::default(),
        }
    }
}

impl Widget for SelectPopupBackdropWidget {
    type V = SelectPopupBackdrop;

    fn poll(&mut self, state: WidgetState, _: TreeContext<'_>) -> PollEffect {
        let open = self.popup.is_open();
        let mut extra_dirty = Dirty::empty();
        if open != self.last_open {
            self.last_open = open;
            if !open {
                self.pressed_backdrop = false;
            }
            extra_dirty |= Dirty::LAYOUT | Dirty::RENDER;
        }
        state.effect(extra_dirty, NextPoll::Wait)
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let [x_min, x_max] = sanitize_range(constraints.x);
        let [y_min, y_max] = sanitize_range(constraints.y);
        let [z_min, z_max] = sanitize_range(constraints.z);
        let pref_x = if x_max.is_finite() { x_max } else { x_min };
        let pref_y = if y_max.is_finite() { y_max } else { y_min };
        let pref_z = if z_max.is_finite() { z_max } else { z_min };
        sanitize_measured(
            Bounds::new(x_min, y_min, z_min),
            Bounds::new(pref_x, pref_y, pref_z),
            Bounds::new(x_max, y_max, z_max),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let child_bounds = if self.last_open {
            sanitize_bounds(bounds)
        } else {
            Bounds::default()
        };
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: child_bounds,
                    affine: Matrix4::identity(),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for SelectPopupBackdropWidget {
    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        if !self.last_open {
            return InputEffect::default();
        }
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(*mouse_event, ctx),
            DeviceEventData::Keyboard(key) => {
                if has_command_modifier(key) {
                    return InputEffect::default();
                }
                if matches!(key.logical_key(), Key::Named(NamedKey::Escape))
                    && matches!(key.state(), ElementState::Pressed(_))
                {
                    if !key.is_repeat() {
                        self.popup.dismiss(ctx);
                    }
                    return InputEffect {
                        dirty: Dirty::RENDER,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
                InputEffect::default()
            }
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        if matches!(event, WidgetEvent::CaptureLost) {
            self.pressed_backdrop = false;
        }
        Dirty::empty()
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: if self.last_open {
                HitPolicy::OPAQUE
            } else {
                HitPolicy::PASSTHROUGH
            },
            focus: if self.last_open {
                FocusPolicy::Focusable
            } else {
                FocusPolicy::None
            },
            scope: if self.last_open {
                FocusScope::TRAP
            } else {
                FocusScope::NONE
            },
            ..Default::default()
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        self.last_open && rect_hit_test(bounds, ray)
    }
}

impl WidgetRender for SelectPopupBackdropWidget {}
