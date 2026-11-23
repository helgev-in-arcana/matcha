//! CSS-style box sizing vocabulary and resolution helpers: [`Length`], [`AlignItems`], and [`Sizing`].

use crate::metrics::{Bounds, Constraints, Measured, clamp_to_range, sanitize_range};

/// Cross-axis alignment of children inside a container or line. Default matches CSS `stretch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignItems {
    #[default]
    Stretch,
    Start,
    End,
    Center,
}

/// One CSS-style box length along an axis.
///
/// `Percent` and `Fill` resolve against the parent's offered `available` size on that axis.
/// When `available` is non-finite (e.g. [`Constraints::UNBOUNDED`] on a scroll axis) or negative,
/// they have no basis to resolve against and fall back to `Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Length {
    /// Content-driven: resolved from the widget's own content measurement.
    #[default]
    Auto,
    /// Fixed size in logical pixels.
    Px(f32),
    /// Percentage of the parent's offered size (`Percent(50.0)` = 50%).
    Percent(f32),
    /// Fill all of the space offered on this axis.
    Fill,
}

impl Length {
    /// Resolve this length against `available`, returning `None` when it is content-driven.
    pub fn definite(self, available: f32) -> Option<f32> {
        let indefinite = !available.is_finite() || available < 0.0;
        match self {
            Self::Auto => None,
            Self::Px(v) => v.is_finite().then(|| v.max(0.0)),
            Self::Percent(p) if !indefinite && p.is_finite() => {
                Some((available * p / 100.0).max(0.0))
            }
            Self::Percent(_) => None,
            Self::Fill if !indefinite => Some(available),
            Self::Fill => None,
        }
    }
}

/// Intrinsic and flex sizing hints reported by a widget via [`Widget::sizing`](crate::widget::Widget::sizing).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sizing {
    pub width: Length,
    pub height: Length,
    /// `Auto` means no explicit lower bound (`0` for min-content resolution on containers).
    pub min_width: Length,
    pub min_height: Length,
    /// `Auto` means no explicit upper bound (CSS `max-width: none`).
    pub max_width: Length,
    pub max_height: Length,
    /// CSS `aspect-ratio` (`width / height`), applied when exactly one of X/Y is definite.
    pub aspect_ratio: Option<f32>,
    /// Share of leftover main-axis space absorbed when distributing (`flex-grow`, default `0.0`).
    pub grow: f32,
    /// Share of main-axis overflow surrendered when shrinking (`flex-shrink`, default `1.0`).
    pub shrink: f32,
    /// Per-child override of container alignment (`align-self`).
    pub align_self: Option<AlignItems>,
    /// Layout order among siblings, sorted low to high before declaration-order ties.
    pub order: i32,
}

impl Default for Sizing {
    fn default() -> Self {
        Self {
            width: Length::Auto,
            height: Length::Auto,
            min_width: Length::Auto,
            min_height: Length::Auto,
            max_width: Length::Auto,
            max_height: Length::Auto,
            aspect_ratio: None,
            grow: 0.0,
            shrink: 1.0,
            align_self: None,
            order: 0,
        }
    }
}

impl Sizing {
    pub fn width(mut self, width: Length) -> Self {
        self.width = width;
        self
    }

    pub fn height(mut self, height: Length) -> Self {
        self.height = height;
        self
    }

    pub fn min_width(mut self, min_width: Length) -> Self {
        self.min_width = min_width;
        self
    }

    pub fn min_height(mut self, min_height: Length) -> Self {
        self.min_height = min_height;
        self
    }

    pub fn max_width(mut self, max_width: Length) -> Self {
        self.max_width = max_width;
        self
    }

    pub fn max_height(mut self, max_height: Length) -> Self {
        self.max_height = max_height;
        self
    }

    pub fn aspect_ratio(mut self, ratio: f32) -> Self {
        self.aspect_ratio = Some(ratio);
        self
    }

    pub fn grow(mut self, weight: f32) -> Self {
        self.grow = weight;
        self
    }

    pub fn shrink(mut self, weight: f32) -> Self {
        self.shrink = weight;
        self
    }

    pub fn align_self(mut self, align: AlignItems) -> Self {
        self.align_self = Some(align);
        self
    }

    pub fn order(mut self, order: i32) -> Self {
        self.order = order;
        self
    }

    fn definite(&self, c: Constraints) -> [Option<f32>; 2] {
        let mut w = self.width.definite(c.max_x());
        let mut h = self.height.definite(c.max_y());
        if let Some(ratio) = self.aspect_ratio.filter(|r| r.is_finite() && *r > 0.0) {
            match (w, h) {
                (Some(w), None) => h = Some(w / ratio),
                (None, Some(h)) => w = Some(h * ratio),
                _ => {}
            }
        }
        [w, h]
    }

    /// Declared lower bound on `axis` (`0` = X, `1` = Y), or `None` when `Auto`.
    pub fn min_bound(&self, axis: usize, available: f32) -> Option<f32> {
        match axis {
            0 => self.min_width.definite(available),
            1 => self.min_height.definite(available),
            _ => None,
        }
    }

    /// Declared upper bound on `axis` (`0` = X, `1` = Y), or `None` when `Auto`.
    pub fn max_bound(&self, axis: usize, available: f32) -> Option<f32> {
        match axis {
            0 => self.max_width.definite(available),
            1 => self.max_height.definite(available),
            _ => None,
        }
    }

    fn own_bounds(&self, c: Constraints) -> ([f32; 2], [f32; 2]) {
        let lo = [
            self.min_width.definite(c.max_x()).unwrap_or(0.0),
            self.min_height.definite(c.max_y()).unwrap_or(0.0),
        ];
        let hi = [
            self.max_width
                .definite(c.max_x())
                .unwrap_or(f32::INFINITY)
                .max(lo[0]),
            self.max_height
                .definite(c.max_y())
                .unwrap_or(f32::INFINITY)
                .max(lo[1]),
        ];
        (lo, hi)
    }

    /// Constraints passed to a box's inner content when measuring inside [`Constraints`].
    /// Definite X/Y axes cap the content's available maximum; minimums are dropped so a box's own
    /// size does not force its children to stretch during intrinsic measurement.
    pub fn content_constraints(&self, c: Constraints) -> Constraints {
        let definite = self.definite(c);
        let (_, max_x) = sanitize_range(c.x);
        let (_, max_y) = sanitize_range(c.y);
        let (_, max_z) = sanitize_range(c.z);
        Constraints {
            x: [0.0, definite[0].unwrap_or(max_x)],
            y: [0.0, definite[1].unwrap_or(max_y)],
            z: [0.0, max_z],
        }
    }

    /// Apply this box's X/Y sizing rules onto `content` (measured under [`Self::content_constraints`]),
    /// passing Z through within `c.z`.
    pub fn measured(&self, c: Constraints, content: Measured) -> Measured {
        let definite = self.definite(c);
        let (own_lo, own_hi) = self.own_bounds(c);

        let resolve_xy = |axis: usize,
                          incoming: [f32; 2],
                          c_min: f32,
                          c_pref: f32,
                          c_max: f32|
         -> (f32, f32, f32) {
            let (mut lo, mut pref, mut hi) = match definite[axis] {
                Some(size) => (c_min.min(size), size, size),
                None => (c_min, c_pref, c_max),
            };
            let own_range = [own_lo[axis], own_hi[axis]];
            lo = clamp_to_range(lo, own_range);
            pref = clamp_to_range(pref, own_range);
            hi = clamp_to_range(hi, own_range);

            // Definite axes overflow incoming bounds; content-driven axes honor them.
            if definite[axis].is_none() {
                lo = clamp_to_range(lo, incoming);
                pref = clamp_to_range(pref, incoming);
                hi = clamp_to_range(hi, incoming);
            }

            (lo.min(pref), pref, hi.max(pref))
        };

        let (min_x, pref_x, max_x) = resolve_xy(
            0,
            c.x,
            content.min.x,
            content.preferred.x,
            content.max.x,
        );
        let (min_y, pref_y, max_y) = resolve_xy(
            1,
            c.y,
            content.min.y,
            content.preferred.y,
            content.max.y,
        );

        let pref_z = clamp_to_range(content.preferred.z, c.z);
        let min_z = clamp_to_range(content.min.z, c.z).min(pref_z);
        let max_z = clamp_to_range(content.max.z, c.z).max(pref_z);

        Measured::new(
            Bounds::new(min_x, min_y, min_z),
            Bounds::new(pref_x, pref_y, pref_z),
            Bounds::new(max_x, max_y, max_z),
        )
    }

    /// Convenience wrapper over [`Self::measured`] returning only [`Measured::preferred`].
    pub fn resolve(&self, c: Constraints, content: Bounds) -> Bounds {
        self.measured(c, Measured::exact(content)).preferred
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offered(x: f32, y: f32) -> Constraints {
        Constraints::from_max_size([x, y])
    }

    #[test]
    fn all_auto_is_exact_content_size() {
        let s = Sizing::default();
        assert_eq!(
            s.resolve(offered(800.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(50.0, 20.0)
        );
    }

    #[test]
    fn auto_clamps_to_offered_constraints() {
        let s = Sizing::default();
        assert_eq!(
            s.resolve(offered(40.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(40.0, 20.0)
        );
    }

    #[test]
    fn fill_takes_offered_axis_when_finite() {
        let s = Sizing::default().height(Length::Fill);
        assert_eq!(
            s.resolve(offered(800.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(50.0, 600.0)
        );
    }

    #[test]
    fn sized_box_reports_content_minimum_as_min() {
        for length in [Length::Fill, Length::Px(600.0)] {
            let s = Sizing::default().height(length);
            let m = s.measured(offered(800.0, 600.0), Measured::exact(Bounds::xy(50.0, 20.0)));
            assert_eq!(m.min.y, 20.0, "{length:?}");
            assert_eq!(m.preferred.y, 600.0, "{length:?}");
            assert_eq!(m.max.y, 600.0, "{length:?}");
        }
    }

    #[test]
    fn fill_and_percent_fall_back_to_content_on_unbounded_axis() {
        let fill = Sizing::default().height(Length::Fill);
        let pct = Sizing::default().height(Length::Percent(50.0));
        let c = Constraints::new([0.0, 800.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]);
        assert_eq!(
            fill.resolve(c, Bounds::xy(50.0, 20.0)),
            Bounds::xy(50.0, 20.0)
        );
        assert_eq!(
            pct.resolve(c, Bounds::xy(50.0, 20.0)),
            Bounds::xy(50.0, 20.0)
        );
    }

    #[test]
    fn percent_resolves_fraction_of_offered_space() {
        let s = Sizing::default().width(Length::Percent(25.0));
        assert_eq!(
            s.resolve(offered(800.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(200.0, 20.0)
        );
    }

    #[test]
    fn explicit_size_overflows_incoming_max_and_tight_min() {
        let s = Sizing::default().width(Length::Px(500.0));
        assert_eq!(
            s.resolve(offered(100.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(500.0, 20.0)
        );
        let small = Sizing::default().width(Length::Px(30.0));
        let tight = Constraints::new([200.0, 200.0], [0.0, 600.0], [0.0, 0.0]);
        assert_eq!(
            small.resolve(tight, Bounds::xy(50.0, 20.0)).x,
            30.0
        );
    }

    #[test]
    fn min_and_max_clamp_resolved_size() {
        let s = Sizing::default()
            .min_width(Length::Px(80.0))
            .max_height(Length::Px(10.0));
        assert_eq!(
            s.resolve(offered(800.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(80.0, 10.0)
        );
    }

    #[test]
    fn aspect_ratio_derives_single_auto_axis_and_ignores_two_definite_axes() {
        let one_definite = Sizing::default()
            .width(Length::Px(300.0))
            .aspect_ratio(3.0 / 2.0);
        assert_eq!(
            one_definite.resolve(offered(800.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(300.0, 200.0)
        );

        let both_definite = one_definite.height(Length::Px(300.0));
        assert_eq!(
            both_definite.resolve(offered(800.0, 600.0), Bounds::xy(50.0, 20.0)),
            Bounds::xy(300.0, 300.0)
        );
    }

    #[test]
    fn content_constraints_use_resolved_definite_max_without_min_floor() {
        let s = Sizing::default().width(Length::Px(300.0));
        let inner = s.content_constraints(Constraints::new([100.0, 800.0], [50.0, 600.0], [2.0, 10.0]));
        assert_eq!(inner.x, [0.0, 300.0]);
        assert_eq!(inner.y, [0.0, 600.0]);
        assert_eq!(inner.z, [0.0, 10.0]);
    }

    #[test]
    fn non_finite_inputs_and_z_axis_preserve_consistent_measured_bounds() {
        let weird = Sizing::default()
            .width(Length::Px(f32::NAN))
            .height(Length::Px(-5.0))
            .aspect_ratio(f32::NAN);
        let m = weird.measured(
            Constraints::new([0.0, 100.0], [0.0, 100.0], [1.0, 5.0]),
            Measured::new(
                Bounds::new(10.0, 4.0, 2.0),
                Bounds::new(30.0, 10.0, 3.0),
                Bounds::new(50.0, 20.0, 8.0),
            ),
        );
        assert_eq!(m.min, Bounds::new(10.0, 0.0, 2.0));
        assert_eq!(m.preferred, Bounds::new(30.0, 0.0, 3.0));
        assert_eq!(m.max, Bounds::new(50.0, 0.0, 5.0));
    }
}
