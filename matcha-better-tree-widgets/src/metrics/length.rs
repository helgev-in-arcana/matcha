//! Single-axis sizing specifications and proposal-based resolution.
//!
//! `Length` separates constraint propagation (`child_constraint`) from parent
//! measurement resolution (`resolve`) so fixed sizes do not clamp to incoming
//! limits and fractional sizes fall back cleanly under unbounded constraints.

use matcha_better_tree::metrics::Constraints;

use super::geometry::{AxisMeasured, sanitize_limit, sanitize_non_negative, sanitize_range};

/// Sizing directive along a single layout axis.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Length {
    /// Adopt the child's intrinsic measurement within incoming constraints.
    #[default]
    Fit,
    /// Fixed logical-pixel size, independent of incoming bounds.
    Px(f32),
    /// Fraction of the incoming finite maximum constraint (`1.0` = full available space).
    Fraction(f32),
}

impl Length {
    /// Convenience constant for `Length::Fraction(1.0)`.
    pub const FULL: Self = Self::Fraction(1.0);

    /// Creates a sanitized non-negative finite `Length::Px`.
    #[must_use]
    pub fn px(v: f32) -> Self {
        Self::Px(sanitize_non_negative(v))
    }

    /// Creates a sanitized non-negative finite `Length::Fraction`.
    #[must_use]
    pub fn fraction(v: f32) -> Self {
        Self::Fraction(sanitize_non_negative(v))
    }

    /// Computes the `[min, max]` constraint range to pass to a child on this axis.
    #[must_use]
    pub fn child_constraint(self, incoming: [f32; 2]) -> [f32; 2] {
        match self {
            Self::Fit => sanitize_range(incoming),
            Self::Px(v) => {
                let v = sanitize_non_negative(v);
                [v, v]
            }
            Self::Fraction(r) => {
                let max = sanitize_limit(incoming[1]);
                if max.is_finite() {
                    [0.0, max * sanitize_non_negative(r)]
                } else {
                    [0.0, Constraints::UNBOUNDED]
                }
            }
        }
    }

    /// Resolves this node's `AxisMeasured` given the incoming constraint and child measurement.
    #[must_use]
    pub fn resolve(self, incoming: [f32; 2], child: AxisMeasured) -> AxisMeasured {
        match self {
            Self::Fit => AxisMeasured::sanitized(child.min, child.preferred, child.max),
            Self::Px(v) => AxisMeasured::exact(sanitize_non_negative(v)),
            Self::Fraction(r) => {
                let max = sanitize_limit(incoming[1]);
                if max.is_finite() {
                    let target = max * sanitize_non_negative(r);
                    AxisMeasured::sanitized(
                        sanitize_non_negative(child.min).min(target),
                        target,
                        Constraints::UNBOUNDED,
                    )
                } else {
                    AxisMeasured::sanitized(child.min, child.preferred, Constraints::UNBOUNDED)
                }
            }
        }
    }
}
