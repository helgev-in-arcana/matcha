//! Value mapping, dimensions and painting shared by the two slider controls.

use std::ops::RangeInclusive;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::Draw;
use matcha_window::event::device_event::{Key, NamedKey};

use crate::metrics::{has_positive_xy, sanitize_finite, sanitize_measured, sanitize_non_negative};
use crate::model::{Color, ShapeStyle};

use super::style::{ControlPalette, FOCUS_RING_WIDTH, paint_visual_at};

const THUMB_BORDER_WIDTH: f32 = 2.0;
const FOCUS_RING_OUTSET: f32 = 3.0;

const KEYBOARD_PAGE_MULTIPLIER: f32 = 10.0;
const DEFAULT_KEYBOARD_DIVISIONS: f32 = 100.0;

/// Shared value mapping. Each slider applies its own snapping and endpoint rules.
#[derive(Clone, Copy)]
pub(super) struct SliderScale {
    pub min: f32,
    pub max: f32,
    pub step: Option<f32>,
}

impl SliderScale {
    pub fn new(range: RangeInclusive<f32>) -> Self {
        let start = sanitize_finite(*range.start(), 0.0);
        let end = sanitize_finite(*range.end(), start);
        let (min, max) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        Self {
            min,
            max,
            step: None,
        }
    }

    pub fn set_step(&mut self, step: f32) {
        self.step = (step.is_finite() && step > 0.0).then_some(step);
    }

    fn span(self) -> Option<f32> {
        let span = self.max - self.min;
        (span > 0.0 && span.is_finite()).then_some(span)
    }

    pub fn fraction(self, value: f32) -> f32 {
        self.span()
            .map_or(0.0, |span| ((value - self.min) / span).clamp(0.0, 1.0))
    }

    pub fn value_at(self, bounds: Bounds, style: &SliderStyle, local_x: f32) -> Option<f32> {
        let Some(span) = self.span() else {
            return Some(self.min);
        };
        let track = SliderTrack::new(bounds, style)?;
        Some(self.min + track.fraction_at(local_x) * span)
    }

    pub fn keyboard_target(self, current: f32, key: &Key) -> Option<f32> {
        let inc = self.step.unwrap_or_else(|| {
            self.span()
                .map_or(1.0, |span| span / DEFAULT_KEYBOARD_DIVISIONS)
        });
        Some(match key {
            Key::Named(NamedKey::ArrowLeft | NamedKey::ArrowDown) => current - inc,
            Key::Named(NamedKey::ArrowRight | NamedKey::ArrowUp) => current + inc,
            Key::Named(NamedKey::PageDown) => current - inc * KEYBOARD_PAGE_MULTIPLIER,
            Key::Named(NamedKey::PageUp) => current + inc * KEYBOARD_PAGE_MULTIPLIER,
            Key::Named(NamedKey::Home) => self.min,
            Key::Named(NamedKey::End) => self.max,
            _ => return None,
        })
    }
}

/// Visual and dimensional styling for [`Slider`](super::Slider) and [`RangeSlider`](super::RangeSlider).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliderStyle {
    /// Fixed control height in logical pixels (also the pointer hit height).
    pub height: f32,
    /// Minimum negotiated width in logical pixels.
    pub min_width: f32,
    /// Preferred negotiated width in logical pixels.
    pub preferred_width: f32,
    /// Thickness of the horizontal track bar in logical pixels.
    pub track_height: f32,
    /// Diameter of the circular thumb handle in logical pixels.
    pub thumb_size: f32,
    /// Background color of the unfilled track.
    pub track_color: Color,
    /// Color of the active filled portion of the track when enabled.
    pub fill_color: Color,
    /// Fill color of the thumb at rest.
    pub thumb_color: Color,
    /// Fill color of the thumb when hovered.
    pub thumb_hover_color: Color,
    /// Fill color of the thumb while actively dragged.
    pub thumb_active_color: Color,
    /// Stroke color of the circular thumb border when enabled.
    pub thumb_border_color: Color,
    /// Stroke color of the keyboard focus-visible ring drawn around the thumb.
    pub focus_ring_color: Color,
    /// Color of the active filled portion of the track when disabled.
    pub disabled_fill_color: Color,
    /// Fill color of the thumb when disabled.
    pub disabled_thumb_color: Color,
}

impl SliderStyle {
    /// Constructs a [`SliderStyle`] derived from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            height: 28.0,
            min_width: 80.0,
            preferred_width: 200.0,
            track_height: 6.0,
            thumb_size: 18.0,
            track_color: palette.well,
            fill_color: palette.accent,
            thumb_color: palette.text_on_accent,
            thumb_hover_color: palette.accent_hover,
            thumb_active_color: palette.accent_pressed,
            thumb_border_color: palette.accent,
            focus_ring_color: palette.focus_ring,
            disabled_fill_color: palette.disabled_fg,
            disabled_thumb_color: palette.disabled_bg,
        }
    }
}

impl Default for SliderStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

impl SliderStyle {
    pub(super) fn resolve(explicit: Option<Self>, ctx: &mut Context<'_>) -> Self {
        explicit.unwrap_or_else(|| Self::from_palette(&ControlPalette::inherited(ctx)))
    }

    pub(super) fn measure(&self) -> Measured {
        let height = sanitize_non_negative(self.height);
        let min_w = sanitize_non_negative(self.min_width);
        let pref_w = sanitize_non_negative(self.preferred_width).max(min_w);
        sanitize_measured(
            Bounds::xy(min_w, height),
            Bounds::xy(pref_w, height),
            Bounds::xy(Constraints::UNBOUNDED, height),
        )
    }

    pub(super) fn same_layout(&self, other: &Self) -> bool {
        self.height == other.height
            && self.min_width == other.min_width
            && self.preferred_width == other.preferred_width
    }
}

pub(super) enum TrackFill {
    Value(f32),
    Range { low: f32, high: f32 },
}

pub(super) struct Thumb {
    pub x: f32,
    pub dragged: bool,
    pub hovered: bool,
}

pub(super) struct SliderTrack<'a> {
    style: &'a SliderStyle,
    thumb_y: f32,
    thumb_diameter: f32,
    thumb_radius: f32,
    travel: f32,
    track_x: f32,
    track_w: f32,
    track_y: f32,
    track_h: f32,
}

impl<'a> SliderTrack<'a> {
    #[must_use]
    pub fn new(bounds: Bounds, style: &'a SliderStyle) -> Option<Self> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let thumb_diameter = sanitize_non_negative(style.thumb_size)
            .min(bounds.y)
            .min(bounds.x);
        let thumb_radius = thumb_diameter * 0.5;
        let travel = (bounds.x - thumb_diameter).max(0.0);
        let track_h = sanitize_non_negative(style.track_height).min(bounds.y);
        let track_y = (bounds.y - track_h) * 0.5;
        let track_x = (thumb_radius - track_h * 0.5).max(0.0);
        let track_w = (bounds.x - 2.0 * track_x).max(0.0);
        Some(Self {
            style,
            thumb_y: bounds.y * 0.5,
            thumb_diameter,
            thumb_radius,
            travel,
            track_x,
            track_w,
            track_y,
            track_h,
        })
    }

    pub fn thumb_x(&self, fraction: f32) -> f32 {
        self.thumb_radius + fraction.clamp(0.0, 1.0) * self.travel
    }

    pub fn local_x(&self, x: f32) -> f32 {
        sanitize_finite(x, self.thumb_radius)
    }

    pub fn fraction_at(&self, local_x: f32) -> f32 {
        let x = self.local_x(local_x);
        if self.travel > 0.0 {
            ((x - self.thumb_radius) / self.travel).clamp(0.0, 1.0)
        } else if x >= self.thumb_radius {
            1.0
        } else {
            0.0
        }
    }

    pub fn paint(
        &self,
        fill: TrackFill,
        disabled: bool,
        focus: Option<f32>,
        thumbs: &[Thumb],
        ctx: &mut Context<'_>,
    ) -> Draw {
        let mut draw = Draw::default();
        let style = self.style;
        let track_radius = self.track_h * 0.5;
        paint_visual_at(
            &ShapeStyle::rounded(track_radius).fill(style.track_color),
            Bounds::xy(self.track_w, self.track_h),
            [self.track_x, self.track_y],
            ctx,
            &mut draw,
        );

        let (start, width) = match fill {
            TrackFill::Value(fraction) => (
                self.track_x,
                if fraction > 0.0 {
                    (self.thumb_x(fraction) - self.track_x).clamp(0.0, self.track_w)
                } else {
                    0.0
                },
            ),
            TrackFill::Range { low, high } => {
                let end = self.track_x + self.track_w;
                let start = low.clamp(self.track_x, end);
                (start, (high.clamp(self.track_x, end) - start).max(0.0))
            }
        };
        if width > 0.0 {
            let color = if disabled {
                style.disabled_fill_color
            } else {
                style.fill_color
            };
            paint_visual_at(
                &ShapeStyle::rounded(track_radius).fill(color),
                Bounds::xy(width, self.track_h),
                [start, self.track_y],
                ctx,
                &mut draw,
            );
        }
        if self.thumb_diameter <= 0.0 {
            return draw;
        }
        if let Some(x) = focus {
            let d = self.thumb_diameter + 2.0 * FOCUS_RING_OUTSET;
            paint_visual_at(
                &ShapeStyle::circle().stroke(FOCUS_RING_WIDTH, style.focus_ring_color),
                Bounds::xy(d, d),
                [x - d * 0.5, self.thumb_y - d * 0.5],
                ctx,
                &mut draw,
            );
        }
        for thumb in thumbs {
            let (fill, border) = if disabled {
                (style.disabled_thumb_color, style.disabled_fill_color)
            } else if thumb.dragged {
                (style.thumb_active_color, style.thumb_border_color)
            } else if thumb.hovered {
                (style.thumb_hover_color, style.thumb_border_color)
            } else {
                (style.thumb_color, style.thumb_border_color)
            };
            paint_visual_at(
                &ShapeStyle::circle()
                    .fill(fill)
                    .stroke(THUMB_BORDER_WIDTH, border),
                Bounds::xy(self.thumb_diameter, self.thumb_diameter),
                [
                    thumb.x - self.thumb_radius,
                    self.thumb_y - self.thumb_radius,
                ],
                ctx,
                &mut draw,
            );
        }
        draw
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::widget::View;
    use matcha_window::event::device_event::{ElementState, Key, Modifiers, NamedKey};

    use super::Bounds;
    use crate::control::{RangeSlider, Slider};
    use crate::test_support::{key_event, setup_ui};

    #[test]
    fn end_reaches_the_single_limit_but_respects_the_range_grid_and_gap() {
        fn press_end(view: &impl View) {
            let (mut ui, env) = setup_ui(view, Bounds::xy(218.0, 28.0));
            for key in [NamedKey::Tab, NamedKey::End] {
                let event = key_event(
                    Key::Named(key),
                    ElementState::Pressed(0),
                    Modifiers::empty(),
                );
                let _ = ui.input(&event, env);
            }
        }

        let commits = Arc::new(Mutex::new(Vec::new()));
        let single = Arc::clone(&commits);
        let range = Arc::clone(&commits);
        press_end(
            &Slider::new(0.0, 0.0..=10.0)
                .step(3.0)
                .on_commit(move |value| single.lock().expect("single").push(value)),
        );
        press_end(
            &RangeSlider::new(0.0, 10.0, 0.0..=10.0)
                .step(3.0)
                .min_gap(2.0)
                .on_commit(move |lo, _| range.lock().expect("range").push(lo)),
        );
        assert_eq!(*commits.lock().expect("values"), [10.0, 6.0]);
    }
}
