//! Sanitization helpers and single-axis measurement invariants.
//!
//! `matcha-better-tree`'s `Measured::new` enforces `min <= preferred <= max` via
//! `debug_assert!`. Incoming user parameters or child outputs can contain `NaN`,
//! negative values, or inverted ranges, so boundary helpers normalize values once
//! into valid non-negative ranges while preserving `Constraints::UNBOUNDED` on `max`.

use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::MouseRay;

/// Returns `true` when `bounds` has finite, strictly positive X and Y dimensions.
#[inline]
#[must_use]
pub(crate) fn has_positive_xy(bounds: Bounds) -> bool {
    bounds.x.is_finite() && bounds.y.is_finite() && bounds.x > 0.0 && bounds.y > 0.0
}

#[inline]
#[must_use]
pub(crate) fn rect_hit_test(bounds: Bounds, ray: MouseRay) -> bool {
    has_positive_xy(bounds)
        && bounds.z >= 0.0
        && ray
            .intersect_xy()
            .is_some_and(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
}

/// Returns `v` if finite (canonicalizing `-0.0` to `0.0`), otherwise `fallback`.
#[inline]
#[must_use]
pub fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// Clamps `v` to a finite non-negative number (`0.0` for `NaN`, negative, or `±inf`).
#[inline]
#[must_use]
pub fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// Sanitizes a constraint or upper limit, mapping `NaN` and negative values to `0.0`
/// while preserving `+INFINITY` (`Constraints::UNBOUNDED`).
#[inline]
#[must_use]
pub fn sanitize_limit(v: f32) -> f32 {
    if v.is_nan() || v <= 0.0 {
        0.0
    } else {
        v
    }
}

/// Sanitizes a `[min, max]` constraint range into a valid non-negative ordered pair.
///
/// Maps non-finite or negative `min` to `0.0`, preserves `Constraints::UNBOUNDED` on
/// `max`, and raises `max` to at least `min` so `lo <= hi` always holds.
#[inline]
#[must_use]
pub fn sanitize_range(range: [f32; 2]) -> [f32; 2] {
    let lo = sanitize_non_negative(range[0]);
    let hi = sanitize_limit(range[1]).max(lo);
    [lo, hi]
}

/// Single-axis measurement triple obeying `0.0 <= min <= preferred <= max`,
/// with finite `min` and `preferred` (`max` may be `Constraints::UNBOUNDED`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AxisMeasured {
    pub min: f32,
    pub preferred: f32,
    pub max: f32,
}

impl AxisMeasured {
    /// Constructs an `AxisMeasured`, asserting the range invariants in debug builds.
    #[must_use]
    pub fn new(min: f32, preferred: f32, max: f32) -> Self {
        debug_assert!(
            min.is_finite()
                && min >= 0.0
                && preferred.is_finite()
                && preferred >= min
                && !max.is_nan()
                && max >= preferred,
            "AxisMeasured invariant violated: min={min}, preferred={preferred}, max={max}"
        );
        Self {
            min,
            preferred,
            max,
        }
    }

    /// Fixed-size single-axis measurement where `min == preferred == max`, sanitized.
    #[must_use]
    pub fn exact(v: f32) -> Self {
        let v = sanitize_non_negative(v);
        Self {
            min: v,
            preferred: v,
            max: v,
        }
    }

    /// Normalizes arbitrary floats into a valid `AxisMeasured`.
    #[must_use]
    pub fn sanitized(min: f32, preferred: f32, max: f32) -> Self {
        let min = sanitize_non_negative(min);
        let preferred = sanitize_non_negative(preferred).max(min);
        let max = sanitize_limit(max).max(preferred);
        Self {
            min,
            preferred,
            max,
        }
    }
}

/// Sanitizes three `Bounds` into a `Measured` guaranteed to satisfy `Measured::new`.
#[must_use]
pub fn sanitize_measured(min: Bounds, preferred: Bounds, max: Bounds) -> Measured {
    let x = AxisMeasured::sanitized(min.x, preferred.x, max.x);
    let y = AxisMeasured::sanitized(min.y, preferred.y, max.y);
    let z = AxisMeasured::sanitized(min.z, preferred.z, max.z);
    measured_from_axes(x, y, z)
}

/// Fill each bounded axis, falling back to its minimum for an unbounded offer.
pub(crate) fn measure_viewport(c: Constraints) -> Measured {
    let [x, y, z] = [c.x, c.y, c.z].map(|range| {
        let [min, max] = sanitize_range(range);
        AxisMeasured::new(min, if max.is_finite() { max } else { min }, max)
    });
    measured_from_axes(x, y, z)
}

/// Anchored overlays prefer the viewport size but allow any final extent.
pub(crate) fn measure_flexible_viewport(c: Constraints) -> Measured {
    let unbounded = Constraints::UNBOUNDED;
    Measured::new(
        Bounds::default(),
        measure_viewport(c).preferred,
        Bounds::new(unbounded, unbounded, unbounded),
    )
}

fn measured_from_axes(x: AxisMeasured, y: AxisMeasured, z: AxisMeasured) -> Measured {
    Measured::new(
        Bounds::new(x.min, y.min, z.min),
        Bounds::new(x.preferred, y.preferred, z.preferred),
        Bounds::new(x.max, y.max, z.max),
    )
}

/// Sanitizes each component of `bounds` to a finite non-negative `f32`.
#[must_use]
pub fn sanitize_bounds(bounds: Bounds) -> Bounds {
    Bounds::new(
        sanitize_non_negative(bounds.x),
        sanitize_non_negative(bounds.y),
        sanitize_non_negative(bounds.z),
    )
}

/// Relaxes minimum X/Y constraints to `0.0` and sanitizes X/Y maximums, preserving Z.
#[must_use]
pub fn loosen_xy(c: Constraints) -> Constraints {
    Constraints::new(
        [0.0, sanitize_limit(c.x[1])],
        [0.0, sanitize_limit(c.y[1])],
        c.z,
    )
}
