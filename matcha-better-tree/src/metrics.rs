//! Layout uses logical pixels on all axes. X points right, Y down and Z into
//! the screen at the window root. Local axes follow the placement transform.
//! Bounds describe extents, including thickness on Z. Translation belongs to
//! Position. Sibling z-index orders painting independently of both.
//! Layout does not normalize Z to the renderer's depth range.

pub use crate::spatial::{Aabb, Extent};
use nalgebra::{Matrix4, Point3, Vector3};

/// A local rectangular region on any plane. The two edge vectors include their lengths.
/// Zero-length edges can anchor a popup to a point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect3 {
    pub origin: [f32; 3],
    pub u: [f32; 3],
    pub v: [f32; 3],
}

/// Axis-aligned projected bounds in window coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenRect {
    pub position: [f32; 2],
    pub size: [f32; 2],
}

impl Rect3 {
    /// A rectangle on the local XY plane.
    pub const fn xy([x, y]: [f32; 2], [width, height]: [f32; 2]) -> Self {
        Self {
            origin: [x, y, 0.0],
            u: [width, 0.0, 0.0],
            v: [0.0, height, 0.0],
        }
    }

    /// Clip each edge against the near and far planes before dividing by W.
    pub(crate) fn project_camera(
        self,
        world: &Matrix4<f32>,
        camera: &render_interface::CameraTransform,
        map: impl Fn([f32; 2]) -> Option<[f32; 2]>,
    ) -> Option<ScreenRect> {
        let [w, h] = camera.viewport();
        self.project_edges(&camera.object_to_clip(*world), [0., 1.], |[x, y]| {
            map([(1. + x) * w * 0.5, (1. - y) * h * 0.5])
        })
    }

    /// Keep exact logical XY coordinates on the default orthographic path.
    pub(crate) fn project_in_range(
        self,
        world: &Matrix4<f32>,
        range: render_interface::DepthRange,
    ) -> Option<ScreenRect> {
        self.project_edges(world, [range.near(), range.far()], Some)
    }

    fn project_edges(
        self,
        m: &Matrix4<f32>,
        [near, far]: [f32; 2],
        map: impl Fn([f32; 2]) -> Option<[f32; 2]>,
    ) -> Option<ScreenRect> {
        let origin = m * Point3::from(self.origin).to_homogeneous();
        let u = m * Vector3::from(self.u).to_homogeneous();
        let v = m * Vector3::from(self.v).to_homogeneous();
        let points = [origin, origin + u, origin + u + v, origin + v];
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        for i in 0..4 {
            let a = points[i];
            let b = points[(i + 1) % 4];
            let (mut start, mut end) = (0_f32, 1_f32);
            for (p, q) in [
                (a.z - near * a.w, b.z - near * b.w),
                (far * a.w - a.z, far * b.w - b.z),
            ] {
                if p < 0. && q < 0. {
                    end = -1.;
                    break;
                }
                if p < 0. {
                    start = start.max(p / (p - q));
                }
                if q < 0. {
                    end = end.min(p / (p - q));
                }
            }
            if start > end {
                continue;
            }
            for t in [start, end] {
                let p = a + (b - a) * t;
                if p.w <= 0. {
                    return None;
                }
                let xy = map([p.x / p.w, p.y / p.w])?;
                for j in 0..2 {
                    if !xy[j].is_finite() {
                        return None;
                    }
                    min[j] = min[j].min(xy[j]);
                    max[j] = max[j].max(xy[j]);
                }
            }
        }
        let size = [max[0] - min[0], max[1] - min[1]];
        size.iter().all(|v| v.is_finite()).then_some(ScreenRect {
            position: min,
            size,
        })
    }

    /// Orthographic bounds after an affine local-to-window transform.
    pub fn project(self, affine: &Matrix4<f32>) -> Option<ScreenRect> {
        let origin = affine.transform_point(&Point3::from(self.origin));
        let u = affine.transform_vector(&Vector3::from(self.u));
        let v = affine.transform_vector(&Vector3::from(self.v));
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        for p in [origin, origin + u, origin + v, origin + u + v] {
            if !p.coords.iter().all(|c| c.is_finite()) {
                return None;
            }
            for i in 0..2 {
                min[i] = min[i].min(p[i]);
                max[i] = max[i].max(p[i]);
            }
        }
        let size = [max[0] - min[0], max[1] - min[1]];
        size.iter().all(|s| s.is_finite()).then_some(ScreenRect {
            position: min,
            size,
        })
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

    /// Take the larger extent on each axis independently.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self::new(
            self.x.max(other.x),
            self.y.max(other.y),
            self.z.max(other.z),
        )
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
        Self::from_max_bounds(Bounds::xy(size[0], size[1]))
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
}

impl Measured {
    /// Combine children sharing an origin. Each extent is the largest reported
    /// on that axis, including the largest size any child can use.
    #[must_use]
    pub fn overlay(self, other: Self) -> Self {
        Self {
            min: self.min.max(other.min),
            preferred: self.preferred.max(other.preferred),
            max: self.max.max(other.max),
        }
    }

    /// Fixed/exact measurement where `min == preferred == max`.
    pub const fn exact(bounds: Bounds) -> Self {
        Self {
            min: bounds,
            preferred: bounds,
            max: bounds,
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
        }
    }
}
