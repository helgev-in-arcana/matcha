//! Shared focus, hover and border rules for plain and numeric input fields.

use matcha_better_tree::widget::{Dirty, WidgetEvent};

use crate::metrics::sanitize_non_negative;
use crate::model::{Color, CornerRadius, ShapeStyle};

#[derive(Clone, Copy, Default)]
pub(super) struct InputPresence {
    pub hovered: bool,
    pub focused: bool,
}

impl InputPresence {
    pub fn notify(&mut self, event: WidgetEvent, disabled: bool) -> Dirty {
        let (flag, presence) = match event {
            WidgetEvent::HoverChanged(presence) => (&mut self.hovered, presence),
            WidgetEvent::FocusChanged { presence, .. } => (&mut self.focused, presence),
            _ => return Dirty::empty(),
        };
        let next = presence.is_within();
        if *flag == next {
            return Dirty::empty();
        }
        *flag = next;
        super::dirty_flags(false, !disabled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct InputChrome {
    pub background: Color,
    pub disabled_background: Color,
    pub border_color: Color,
    pub hover_border_color: Color,
    pub focused_border_color: Color,
    pub error_border_color: Color,
    pub border_width: f32,
    pub focused_border_width: f32,
    pub radius: CornerRadius,
    pub disabled: bool,
    pub invalid: bool,
}

impl InputChrome {
    #[must_use]
    pub fn active_border_width(&self, focused: bool) -> f32 {
        if !self.disabled && focused {
            sanitize_non_negative(self.focused_border_width)
        } else {
            sanitize_non_negative(self.border_width)
        }
    }

    #[must_use]
    pub fn shape(&self, presence: InputPresence) -> ShapeStyle {
        let InputPresence { hovered, focused } = presence;
        let bg = if self.disabled {
            self.disabled_background
        } else {
            self.background
        };
        let border_color = if self.disabled {
            self.border_color
        } else if self.invalid {
            self.error_border_color
        } else if focused {
            self.focused_border_color
        } else if hovered {
            self.hover_border_color
        } else {
            self.border_color
        };
        let border_width = self.active_border_width(focused);
        let mut shape = ShapeStyle::rounded_corners(self.radius).fill(bg);
        if border_width > 0.0 {
            shape = shape.stroke(border_width, border_color);
        }
        shape
    }
}
