use nalgebra::Matrix4;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl From<Bounds> for Point {
    fn from(bounds: Bounds) -> Self {
        Self {
            x: bounds.x,
            y: bounds.y,
            z: bounds.z,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bounds {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Bounds {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub const fn xy(x: f32, y: f32) -> Self {
        Self { x, y, z: 0.0 }
    }
}

impl From<Point> for Bounds {
    fn from(point: Point) -> Self {
        Self {
            x: point.x,
            y: point.y,
            z: point.z,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    /// Size in the widget's local coordinate system.
    pub bounds: Bounds,
    /// Affine mapping from this widget's local coordinates to its parent's local coordinates.
    /// This is a relative transform, with homogeneous last row `[0, 0, 0, 1]`.
    pub affine: Matrix4<f32>,
}

impl Default for Position {
    fn default() -> Self {
        Self {
            bounds: Bounds::default(),
            affine: Matrix4::identity(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Constraints {
    pub x: [f32; 2],
    pub y: [f32; 2],
    pub z: [f32; 2],
}

impl Constraints {
    /// Sentinel max indicating an unbounded axis (e.g. along a scroll axis).
    /// Percentage and [`Length::Fill`](crate::sizing::Length::Fill) sizes fall back to
    /// content sizing on non-finite axes.
    pub const UNBOUNDED: f32 = f32::INFINITY;

    pub const fn new(x: [f32; 2], y: [f32; 2], z: [f32; 2]) -> Self {
        Self { x, y, z }
    }

    /// `[0.0, max]` on each axis.
    pub const fn from_max_bounds(max: Bounds) -> Self {
        Self {
            x: [0.0, max.x],
            y: [0.0, max.y],
            z: [0.0, max.z],
        }
    }

    /// `[0.0, size]` on X/Y and `[0.0, 0.0]` on Z.
    pub const fn from_max_size(size: [f32; 2]) -> Self {
        Self {
            x: [0.0, size[0]],
            y: [0.0, size[1]],
            z: [0.0, 0.0],
        }
    }

    pub const fn unbounded() -> Self {
        Self {
            x: [0.0, Self::UNBOUNDED],
            y: [0.0, Self::UNBOUNDED],
            z: [0.0, Self::UNBOUNDED],
        }
    }

    pub const fn min_x(self) -> f32 {
        self.x[0]
    }

    pub const fn max_x(self) -> f32 {
        self.x[1]
    }

    pub const fn min_y(self) -> f32 {
        self.y[0]
    }

    pub const fn max_y(self) -> f32 {
        self.y[1]
    }

    pub const fn min_z(self) -> f32 {
        self.z[0]
    }

    pub const fn max_z(self) -> f32 {
        self.z[1]
    }

    /// Clamp `bounds` into each axis range, normalizing inverted or `NaN` limits safely.
    pub fn clamp(self, bounds: Bounds) -> Bounds {
        Bounds {
            x: clamp_to_range(bounds.x, self.x),
            y: clamp_to_range(bounds.y, self.y),
            z: clamp_to_range(bounds.z, self.z),
        }
    }
}

pub(crate) fn sanitize_range(range: [f32; 2]) -> (f32, f32) {
    let lo = if range[0].is_nan() { 0.0 } else { range[0] };
    let hi = if range[1].is_nan() {
        lo
    } else {
        range[1].max(lo)
    };
    (lo, hi)
}

pub(crate) fn clamp_to_range(value: f32, range: [f32; 2]) -> f32 {
    let (lo, hi) = sanitize_range(range);
    let value = if value.is_nan() { lo } else { value };
    value.clamp(lo, hi)
}

/// What a child reports to its parent: the range of sizes it accepts (`min`..=`max`)
/// together with the `preferred` size it wants within the incoming constraints.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Measured {
    /// Smallest size this widget can accept without overflowing its intrinsic minimum.
    pub min: Bounds,
    /// Preferred size within the offered constraints.
    pub preferred: Bounds,
    /// Largest size this widget can meaningfully use.
    pub max: Bounds,
    /// Reserved for baseline alignment (`None` until implemented).
    pub baseline: Option<f32>,
}

impl Measured {
    /// Fixed/exact measurement where `min == preferred == max`.
    pub const fn exact(bounds: Bounds) -> Self {
        Self {
            min: bounds,
            preferred: bounds,
            max: bounds,
            baseline: None,
        }
    }

    pub fn new(min: Bounds, preferred: Bounds, max: Bounds) -> Self {
        debug_assert!(
            min.x <= preferred.x
                && preferred.x <= max.x
                && min.y <= preferred.y
                && preferred.y <= max.y
                && min.z <= preferred.z
                && preferred.z <= max.z,
            "Measured range is inconsistent: min={min:?}, preferred={preferred:?}, max={max:?}"
        );
        Self {
            min,
            preferred,
            max,
            baseline: None,
        }
    }
}
