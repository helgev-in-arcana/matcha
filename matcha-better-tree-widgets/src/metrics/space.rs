//! Axis projections, edge insets, and 1D/2D alignment distributions.
//!
//! Having `Axis` project between `(main, cross)` and `(x, y)` lets row and column
//! layouts share one implementation without duplicating branch logic.

use matcha_better_tree::metrics::{Bounds, Constraints, Measured};

use super::geometry::{
    AxisMeasured, sanitize_limit, sanitize_measured, sanitize_non_negative,
};

/// Primary layout axis for 1D containers (`Row` / `Column`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    Horizontal,
    Vertical,
}

impl Axis {
    /// Returns the orthogonal axis.
    #[must_use]
    pub const fn cross(self) -> Self {
        match self {
            Self::Horizontal => Self::Vertical,
            Self::Vertical => Self::Horizontal,
        }
    }

    /// Extracts the component along `self` from `bounds`.
    #[must_use]
    pub const fn main_of(self, bounds: Bounds) -> f32 {
        match self {
            Self::Horizontal => bounds.x,
            Self::Vertical => bounds.y,
        }
    }

    /// Extracts the component orthogonal to `self` from `bounds`.
    #[must_use]
    pub const fn cross_of(self, bounds: Bounds) -> f32 {
        match self {
            Self::Horizontal => bounds.y,
            Self::Vertical => bounds.x,
        }
    }

    /// Reconstructs `Bounds` from `(main, cross, z)` components.
    #[must_use]
    pub const fn bounds(self, main: f32, cross: f32, z: f32) -> Bounds {
        match self {
            Self::Horizontal => Bounds::new(main, cross, z),
            Self::Vertical => Bounds::new(cross, main, z),
        }
    }

    /// Extracts the `[min, max]` constraint range along `self`.
    #[must_use]
    pub const fn main_range(self, c: Constraints) -> [f32; 2] {
        match self {
            Self::Horizontal => c.x,
            Self::Vertical => c.y,
        }
    }

    /// Extracts the `[min, max]` constraint range orthogonal to `self`.
    #[must_use]
    pub const fn cross_range(self, c: Constraints) -> [f32; 2] {
        match self {
            Self::Horizontal => c.y,
            Self::Vertical => c.x,
        }
    }

    /// Reconstructs `Constraints` from `(main, cross, z)` ranges.
    #[must_use]
    pub const fn constraints(self, main: [f32; 2], cross: [f32; 2], z: [f32; 2]) -> Constraints {
        match self {
            Self::Horizontal => Constraints::new(main, cross, z),
            Self::Vertical => Constraints::new(cross, main, z),
        }
    }

    /// Extracts the `AxisMeasured` projection along `self`.
    #[must_use]
    pub const fn main_measured(self, m: Measured) -> AxisMeasured {
        AxisMeasured {
            min: self.main_of(m.min),
            preferred: self.main_of(m.preferred),
            max: self.main_of(m.max),
        }
    }

    /// Extracts the `AxisMeasured` projection orthogonal to `self`.
    #[must_use]
    pub const fn cross_measured(self, m: Measured) -> AxisMeasured {
        AxisMeasured {
            min: self.cross_of(m.min),
            preferred: self.cross_of(m.preferred),
            max: self.cross_of(m.max),
        }
    }

    /// Reconstructs a sanitized `Measured` from `(main, cross, z)` axis measurements.
    #[must_use]
    pub fn measured(self, main: AxisMeasured, cross: AxisMeasured, z: AxisMeasured) -> Measured {
        sanitize_measured(
            self.bounds(main.min, cross.min, z.min),
            self.bounds(main.preferred, cross.preferred, z.preferred),
            self.bounds(main.max, cross.max, z.max),
        )
    }
}

/// Non-negative finite padding around a child box. XY constructors leave both Z insets at zero.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EdgeInsets {
    top: f32,
    right: f32,
    bottom: f32,
    left: f32,
    front: f32,
    back: f32,
}

impl EdgeInsets {
    /// Zero insets on all sides.
    pub const ZERO: Self = Self {
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
        left: 0.0,
        front: 0.0,
        back: 0.0,
    };

    /// Uniform inset on all four sides.
    #[must_use]
    pub fn all(v: f32) -> Self {
        let v = sanitize_non_negative(v);
        Self {
            top: v,
            right: v,
            bottom: v,
            left: v,
            ..Self::ZERO
        }
    }

    /// Symmetric horizontal (`left`/`right`) and vertical (`top`/`bottom`) insets.
    #[must_use]
    pub fn symmetric(horizontal: f32, vertical: f32) -> Self {
        let h = sanitize_non_negative(horizontal);
        let v = sanitize_non_negative(vertical);
        Self {
            top: v,
            right: h,
            bottom: v,
            left: h,
            ..Self::ZERO
        }
    }

    /// Individual insets in CSS order (`top`, `right`, `bottom`, `left`).
    #[must_use]
    pub fn only(top: f32, right: f32, bottom: f32, left: f32) -> Self {
        Self {
            top: sanitize_non_negative(top),
            right: sanitize_non_negative(right),
            bottom: sanitize_non_negative(bottom),
            left: sanitize_non_negative(left),
            ..Self::ZERO
        }
    }

    /// Sets padding on the front (low Z) and back (high Z) faces.
    #[must_use]
    pub fn with_depth(mut self, front: f32, back: f32) -> Self {
        self.front = sanitize_non_negative(front);
        self.back = sanitize_non_negative(back);
        self
    }

    #[must_use]
    pub const fn front(self) -> f32 {
        self.front
    }

    #[must_use]
    pub const fn back(self) -> f32 {
        self.back
    }

    #[must_use]
    pub fn depth(self) -> f32 {
        self.front + self.back
    }

    #[must_use]
    pub const fn top(self) -> f32 {
        self.top
    }

    #[must_use]
    pub const fn right(self) -> f32 {
        self.right
    }

    #[must_use]
    pub const fn bottom(self) -> f32 {
        self.bottom
    }

    #[must_use]
    pub const fn left(self) -> f32 {
        self.left
    }

    #[must_use]
    pub fn horizontal(self) -> f32 {
        self.left + self.right
    }

    #[must_use]
    pub fn vertical(self) -> f32 {
        self.top + self.bottom
    }

    /// Reduces each axis by its opposing insets, preserving unbounded maxima.
    #[must_use]
    pub fn deflate_constraints(self, c: Constraints) -> Constraints {
        Constraints::new(
            deflate_range(c.x, self.horizontal()),
            deflate_range(c.y, self.vertical()),
            deflate_range(c.z, self.depth()),
        )
    }

    /// Adds XYZ insets to a child's `Measured`, preserving `UNBOUNDED` on `max`.
    #[must_use]
    pub fn inflate_measured(self, m: Measured) -> Measured {
        let h = self.horizontal();
        let v = self.vertical();
        let d = self.depth();
        let inflate_max = |val: f32, add: f32| -> f32 {
            let val = sanitize_limit(val);
            if val.is_finite() {
                val + add
            } else {
                Constraints::UNBOUNDED
            }
        };
        sanitize_measured(
            Bounds::new(
                sanitize_non_negative(m.min.x) + h,
                sanitize_non_negative(m.min.y) + v,
                sanitize_non_negative(m.min.z) + d,
            ),
            Bounds::new(
                sanitize_non_negative(m.preferred.x) + h,
                sanitize_non_negative(m.preferred.y) + v,
                sanitize_non_negative(m.preferred.z) + d,
            ),
            Bounds::new(
                inflate_max(m.max.x, h),
                inflate_max(m.max.y, v),
                inflate_max(m.max.z, d),
            ),
        )
    }

    /// Subtracts insets from each axis, clamping the result at zero.
    #[must_use]
    pub fn deflate_bounds(self, bounds: Bounds) -> Bounds {
        Bounds::new(
            (sanitize_non_negative(bounds.x) - self.horizontal()).max(0.0),
            (sanitize_non_negative(bounds.y) - self.vertical()).max(0.0),
            (sanitize_non_negative(bounds.z) - self.depth()).max(0.0),
        )
    }
}

#[must_use]
pub(crate) fn deflate_range(range: [f32; 2], inset: f32) -> [f32; 2] {
    let lo = (sanitize_non_negative(range[0]) - inset).max(0.0);
    let hi_raw = sanitize_limit(range[1]);
    let hi = if hi_raw.is_finite() {
        (hi_raw - inset).max(0.0).max(lo)
    } else {
        Constraints::UNBOUNDED
    };
    [lo, hi]
}

/// Normalized 1D alignment factor in `[0.0, 1.0]` (`0.0` = start, `0.5` = center, `1.0` = end).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AxisAlign(f32);

impl AxisAlign {
    pub const START: Self = Self(0.0);
    pub const CENTER: Self = Self(0.5);
    pub const END: Self = Self(1.0);

    /// Creates an `AxisAlign` clamped to `[0.0, 1.0]` (`0.0` if non-finite).
    #[must_use]
    pub fn fraction(v: f32) -> Self {
        Self(sanitize_non_negative(v).min(1.0))
    }

    #[must_use]
    pub const fn value(self) -> f32 {
        self.0
    }

    /// Computes the child's offset inside `container` along a single axis.
    #[must_use]
    pub fn offset(self, container: f32, child: f32) -> f32 {
        (sanitize_non_negative(container) - sanitize_non_negative(child)) * self.0
    }
}

/// 2D XY alignment within a parent box.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Alignment {
    pub x: AxisAlign,
    pub y: AxisAlign,
}

impl Alignment {
    pub const TOP_LEFT: Self = Self::new(AxisAlign::START, AxisAlign::START);
    pub const TOP_CENTER: Self = Self::new(AxisAlign::CENTER, AxisAlign::START);
    pub const TOP_RIGHT: Self = Self::new(AxisAlign::END, AxisAlign::START);
    pub const CENTER_LEFT: Self = Self::new(AxisAlign::START, AxisAlign::CENTER);
    pub const CENTER: Self = Self::new(AxisAlign::CENTER, AxisAlign::CENTER);
    pub const CENTER_RIGHT: Self = Self::new(AxisAlign::END, AxisAlign::CENTER);
    pub const BOTTOM_LEFT: Self = Self::new(AxisAlign::START, AxisAlign::END);
    pub const BOTTOM_CENTER: Self = Self::new(AxisAlign::CENTER, AxisAlign::END);
    pub const BOTTOM_RIGHT: Self = Self::new(AxisAlign::END, AxisAlign::END);

    #[must_use]
    pub const fn new(x: AxisAlign, y: AxisAlign) -> Self {
        Self { x, y }
    }

    /// Computes the offset on all three axes with a separate depth alignment.
    #[must_use]
    pub fn offset_xyz(self, container: Bounds, child: Bounds, z: AxisAlign) -> [f32; 3] {
        let [x, y] = self.offset(container, child);
        [x, y, z.offset(container.z, child.z)]
    }

    /// Computes `[x, y]` placement offset for `child` inside `container`.
    #[must_use]
    pub fn offset(self, container: Bounds, child: Bounds) -> [f32; 2] {
        [
            self.x.offset(container.x, child.x),
            self.y.offset(container.y, child.y),
        ]
    }
}

/// Result of distributing children along a container's main axis.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MainDistribution {
    pub start_offset: f32,
    pub gap: f32,
}

/// Main-axis spacing and alignment mode for linear containers (`Flex` / `Row` / `Column`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MainAlign {
    #[default]
    Start,
    Center,
    End,
    SpaceBetween,
    SpaceAround,
    SpaceEvenly,
}

impl MainAlign {
    /// Distributes free main-axis space into an initial offset and inter-child gap.
    #[must_use]
    pub fn distribute(
        self,
        available: f32,
        total_children: f32,
        count: usize,
        gap: f32,
    ) -> MainDistribution {
        let gap = sanitize_non_negative(gap);
        if count == 0 {
            return MainDistribution {
                start_offset: 0.0,
                gap: 0.0,
            };
        }

        let available = sanitize_non_negative(available);
        let total_children = sanitize_non_negative(total_children);
        let used = total_children + gap * (count - 1) as f32;
        let free = available - used;

        match self {
            Self::Start => MainDistribution {
                start_offset: 0.0,
                gap,
            },
            Self::Center => MainDistribution {
                start_offset: free * 0.5,
                gap,
            },
            Self::End => MainDistribution {
                start_offset: free,
                gap,
            },
            Self::SpaceBetween => {
                if free <= 0.0 || count == 1 {
                    MainDistribution {
                        start_offset: 0.0,
                        gap,
                    }
                } else {
                    MainDistribution {
                        start_offset: 0.0,
                        gap: gap + free / (count - 1) as f32,
                    }
                }
            }
            Self::SpaceAround => {
                if free <= 0.0 {
                    MainDistribution {
                        start_offset: 0.0,
                        gap,
                    }
                } else {
                    let slot = free / count as f32;
                    MainDistribution {
                        start_offset: slot * 0.5,
                        gap: if count == 1 { gap } else { gap + slot },
                    }
                }
            }
            Self::SpaceEvenly => {
                if free <= 0.0 {
                    MainDistribution {
                        start_offset: 0.0,
                        gap,
                    }
                } else {
                    let slot = free / (count as f32 + 1.0);
                    MainDistribution {
                        start_offset: slot,
                        gap: if count == 1 { gap } else { gap + slot },
                    }
                }
            }
        }
    }
}

/// Cross-axis alignment mode for linear and stacked containers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CrossAlign {
    #[default]
    Start,
    Center,
    End,
    Stretch,
}
