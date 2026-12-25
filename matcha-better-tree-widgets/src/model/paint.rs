//! Paint descriptors: solid/gradient [`Brush`], [`LinearGradient`], [`ColorStop`], and [`Border`].
//!
//! Separating paint appearance from geometry (`Shape2D`) and GPU caching (`resources`) lets
//! shapes share one fill/stroke model while gradient sampling stays pure and testable on the CPU.

use crate::metrics::{sanitize_finite, sanitize_non_negative};

use super::color::{Color, sanitize_unit};

/// A color stop along a [`LinearGradient`] with its offset sanitized to `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorStop {
    offset: f32,
    color: Color,
}

impl ColorStop {
    /// Creates a color stop with `offset` clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn new(offset: f32, color: Color) -> Self {
        Self {
            offset: sanitize_unit(offset),
            color,
        }
    }

    /// Returns the normalized stop offset in `[0.0, 1.0]`.
    #[must_use]
    pub const fn offset(self) -> f32 {
        self.offset
    }

    /// Returns the stop color.
    #[must_use]
    pub const fn color(self) -> Color {
        self.color
    }
}

/// Linear color gradient defined by normalized `[0, 1]` start/end points and sorted color stops.
///
/// Interpolation happens in premultiplied linear RGBA space when baked into a 1D LUT.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearGradient {
    start: [f32; 2],
    end: [f32; 2],
    stops: Vec<ColorStop>,
}

impl LinearGradient {
    /// Creates a linear gradient between normalized `start` and `end` coordinates.
    ///
    /// Non-finite coordinates fall back to `0.0`. `stops` are stably sorted by offset so
    /// coincident hard stops preserve their declaration order.
    #[must_use]
    pub fn new(start: [f32; 2], end: [f32; 2], stops: impl Into<Vec<ColorStop>>) -> Self {
        let mut stops = stops.into();
        stops.sort_by(|a, b| a.offset().total_cmp(&b.offset()));
        Self {
            start: [sanitize_finite(start[0], 0.0), sanitize_finite(start[1], 0.0)],
            end: [sanitize_finite(end[0], 0.0), sanitize_finite(end[1], 0.0)],
            stops,
        }
    }

    /// Creates a left-to-right horizontal gradient (`[0.0, 0.0]` -> `[1.0, 0.0]`).
    #[must_use]
    pub fn horizontal(start: Color, end: Color) -> Self {
        Self::new(
            [0.0, 0.0],
            [1.0, 0.0],
            vec![ColorStop::new(0.0, start), ColorStop::new(1.0, end)],
        )
    }

    /// Creates a top-to-bottom vertical gradient (`[0.0, 0.0]` -> `[0.0, 1.0]`).
    #[must_use]
    pub fn vertical(start: Color, end: Color) -> Self {
        Self::new(
            [0.0, 0.0],
            [0.0, 1.0],
            vec![ColorStop::new(0.0, start), ColorStop::new(1.0, end)],
        )
    }

    /// Returns the normalized start point `[x, y]`.
    #[must_use]
    pub const fn start(&self) -> [f32; 2] {
        self.start
    }

    /// Returns the normalized end point `[x, y]`.
    #[must_use]
    pub const fn end(&self) -> [f32; 2] {
        self.end
    }

    /// Returns the sorted slice of color stops.
    #[must_use]
    pub fn stops(&self) -> &[ColorStop] {
        &self.stops
    }

    /// Returns `true` when the gradient has no stops or every stop is fully transparent.
    #[must_use]
    pub fn is_transparent(&self) -> bool {
        self.stops.is_empty() || self.stops.iter().all(|s| s.color().is_transparent())
    }

    /// Evaluates the gradient at normalized position `t` in premultiplied linear RGBA.
    ///
    /// Empty stop lists yield transparent black, single stops yield a constant color,
    /// values outside `[first.offset, last.offset]` clamp to the endpoints, and coincident
    /// hard stops transition discontinuously without dividing by zero.
    #[must_use]
    pub(crate) fn sample_premultiplied_linear(&self, t: f32) -> [f32; 4] {
        let Some(first) = self.stops.first() else {
            return [0.0, 0.0, 0.0, 0.0];
        };
        let Some(last) = self.stops.last() else {
            return [0.0, 0.0, 0.0, 0.0];
        };

        let t = sanitize_unit(t);
        if self.stops.len() == 1 || t <= first.offset() {
            return first.color().to_premultiplied_linear_f32();
        }
        if t >= last.offset() {
            return last.color().to_premultiplied_linear_f32();
        }

        for pair in self.stops.windows(2) {
            let left = pair[0];
            let right = pair[1];
            if t <= right.offset() {
                let span = right.offset() - left.offset();
                if span <= 0.0 {
                    return right.color().to_premultiplied_linear_f32();
                }
                let local_t = ((t - left.offset()) / span).clamp(0.0, 1.0);
                let inv = 1.0 - local_t;
                let a = left.color().to_premultiplied_linear_f32();
                let b = right.color().to_premultiplied_linear_f32();
                return [
                    a[0] * inv + b[0] * local_t,
                    a[1] * inv + b[1] * local_t,
                    a[2] * inv + b[2] * local_t,
                    a[3] * inv + b[3] * local_t,
                ];
            }
        }

        last.color().to_premultiplied_linear_f32()
    }
}

/// Fill paint applied to a 2D shape.
#[derive(Debug, Clone, PartialEq)]
pub enum Brush {
    /// Uniform solid color fill.
    Solid(Color),
    /// Linear gradient fill across the shape's bounds.
    LinearGradient(LinearGradient),
}

impl Brush {
    /// Returns `true` when painting with this brush would produce no visible pixels.
    #[must_use]
    pub fn is_transparent(&self) -> bool {
        match self {
            Self::Solid(color) => color.is_transparent(),
            Self::LinearGradient(gradient) => gradient.is_transparent(),
        }
    }
}

impl From<Color> for Brush {
    fn from(color: Color) -> Self {
        Self::Solid(color)
    }
}

impl From<LinearGradient> for Brush {
    fn from(gradient: LinearGradient) -> Self {
        Self::LinearGradient(gradient)
    }
}

/// Inner stroke border drawn along the inside perimeter of a shape using CSS inset-box
/// semantics (inset by `width` along each axis, with inner corner radii `max(0, r - width)`).
///
/// Borders are always inset so stroking never overflows the widget's allocated layout bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Border {
    width: f32,
    color: Color,
}

impl Border {
    /// Creates an inner border with `width` sanitized to a finite non-negative value.
    #[must_use]
    pub fn new(width: f32, color: Color) -> Self {
        Self {
            width: sanitize_non_negative(width),
            color,
        }
    }

    /// Returns the border stroke width in logical pixels.
    #[must_use]
    pub const fn width(self) -> f32 {
        self.width
    }

    /// Returns the border color.
    #[must_use]
    pub const fn color(self) -> Color {
        self.color
    }

    /// Returns `true` when the border has positive width and non-zero alpha.
    #[must_use]
    pub const fn is_visible(self) -> bool {
        self.width > 0.0 && !self.color.is_transparent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_stop_sanitizes_offset() {
        let low = ColorStop::new(-0.5, Color::BLACK);
        assert_eq!(low.offset(), 0.0);
        assert_eq!(low.color(), Color::BLACK);

        let high = ColorStop::new(2.0, Color::WHITE);
        assert_eq!(high.offset(), 1.0);

        let nan = ColorStop::new(f32::NAN, Color::WHITE);
        assert_eq!(nan.offset(), 0.0);
    }

    #[test]
    fn linear_gradient_sorts_stably_and_sanitizes_endpoints() {
        let red = Color::rgb(1.0, 0.0, 0.0);
        let green = Color::rgb(0.0, 1.0, 0.0);
        let blue = Color::rgb(0.0, 0.0, 1.0);

        let grad = LinearGradient::new(
            [f32::NAN, -0.0],
            [f32::INFINITY, 1.0],
            [
                ColorStop::new(1.0, blue),
                ColorStop::new(0.5, red),
                ColorStop::new(0.5, green),
                ColorStop::new(0.0, Color::BLACK),
            ],
        );

        assert_eq!(grad.start(), [0.0, 0.0]);
        assert!(grad.start()[1].is_sign_positive());
        assert_eq!(grad.end(), [0.0, 1.0]);
        assert_eq!(
            grad.stops(),
            &[
                ColorStop::new(0.0, Color::BLACK),
                ColorStop::new(0.5, red),
                ColorStop::new(0.5, green),
                ColorStop::new(1.0, blue),
            ]
        );
    }

    #[test]
    fn linear_gradient_sampling_handles_empty_single_clamping_and_hard_stops() {
        // Empty gradient.
        let empty = LinearGradient::new([0.0, 0.0], [1.0, 0.0], Vec::new());
        assert!(empty.is_transparent());
        assert_eq!(empty.sample_premultiplied_linear(0.5), [0.0, 0.0, 0.0, 0.0]);

        // Single stop.
        let single = LinearGradient::new([0.0, 0.0], [1.0, 0.0], [ColorStop::new(0.5, Color::WHITE)]);
        assert!(!single.is_transparent());
        assert_eq!(single.sample_premultiplied_linear(0.0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(single.sample_premultiplied_linear(1.0), [1.0, 1.0, 1.0, 1.0]);

        // Clamping outside inner stop range.
        let clamped = LinearGradient::new(
            [0.0, 0.0],
            [1.0, 0.0],
            [
                ColorStop::new(0.25, Color::BLACK),
                ColorStop::new(0.75, Color::WHITE),
            ],
        );
        assert_eq!(clamped.sample_premultiplied_linear(0.0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(clamped.sample_premultiplied_linear(0.5), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(clamped.sample_premultiplied_linear(1.0), [1.0, 1.0, 1.0, 1.0]);

        // Hard stop at 0.5: red on [0.0, 0.5], blue on (0.5, 1.0].
        let red = Color::rgb(1.0, 0.0, 0.0);
        let blue = Color::rgb(0.0, 0.0, 1.0);
        let hard = LinearGradient::new(
            [0.0, 0.0],
            [1.0, 0.0],
            [
                ColorStop::new(0.0, red),
                ColorStop::new(0.5, red),
                ColorStop::new(0.5, blue),
                ColorStop::new(1.0, blue),
            ],
        );
        assert_eq!(hard.sample_premultiplied_linear(0.5), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(hard.sample_premultiplied_linear(0.501), [0.0, 0.0, 1.0, 1.0]);

        // All stops transparent.
        let trans = LinearGradient::horizontal(Color::TRANSPARENT, Color::WHITE.with_alpha(0.0));
        assert!(trans.is_transparent());

        // Vertical helper coordinates.
        let vert = LinearGradient::vertical(Color::BLACK, Color::WHITE);
        assert_eq!(vert.start(), [0.0, 0.0]);
        assert_eq!(vert.end(), [0.0, 1.0]);
    }

    #[test]
    fn brush_and_border_helpers() {
        let solid: Brush = Color::WHITE.into();
        assert!(!solid.is_transparent());
        assert!(Brush::from(Color::TRANSPARENT).is_transparent());

        let grad_brush: Brush = LinearGradient::horizontal(Color::BLACK, Color::WHITE).into();
        assert!(!grad_brush.is_transparent());

        let visible = Border::new(2.0, Color::BLACK);
        assert_eq!(visible.width(), 2.0);
        assert_eq!(visible.color(), Color::BLACK);
        assert!(visible.is_visible());

        assert!(!Border::new(0.0, Color::BLACK).is_visible());
        assert!(!Border::new(-5.0, Color::BLACK).is_visible());
        assert!(!Border::new(f32::NAN, Color::BLACK).is_visible());
        assert!(!Border::new(f32::INFINITY, Color::BLACK).is_visible());
        assert!(!Border::new(2.0, Color::TRANSPARENT).is_visible());
    }
}
