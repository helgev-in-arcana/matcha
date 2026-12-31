//! Conservative widget-local bounds. The two trees share placement, not geometry.
use crate::{metrics::Bounds, widget::MouseRay};
use nalgebra::Matrix4;

/// Closed axis-aligned box. A zero thickness on any axis is valid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Coverage over all possible states until the next bounds invalidation.
/// Unknown or invalid bounds always disable pruning.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Extent {
    Empty,
    Bounded(Aabb),
    #[default]
    Unbounded,
}

impl Extent {
    pub fn xy(size: Bounds) -> Self {
        Self::new([0.; 3], [size.x, size.y, 0.])
    }

    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self::Bounded(Aabb { min, max }).checked()
    }

    pub(crate) fn checked(self) -> Self {
        if let Self::Bounded(b) = self
            && (0..3).any(|i| !b.min[i].is_finite() || !b.max[i].is_finite() || b.min[i] > b.max[i])
        {
            return Self::Unbounded;
        }
        self
    }

    #[must_use]
    pub fn union(self, other: Self) -> Self {
        match (self.checked(), other.checked()) {
            (Self::Empty, b) | (b, Self::Empty) => b,
            (Self::Bounded(a), Self::Bounded(b)) => Self::Bounded(Aabb {
                min: std::array::from_fn(|i| a.min[i].min(b.min[i])),
                max: std::array::from_fn(|i| a.max[i].max(b.max[i])),
            }),
            _ => Self::Unbounded,
        }
    }

    /// Enclose the affine image in the parent's axes, including reflections and shear.
    #[must_use]
    pub fn transformed(self, m: &Matrix4<f32>) -> Self {
        let Self::Bounded(b) = self.checked() else {
            return self.checked();
        };
        if m.row(3) != nalgebra::RowVector4::new(0., 0., 0., 1.) {
            return Self::Unbounded;
        }
        let mut min = [0.; 3];
        let mut max = [0.; 3];
        for i in 0..3 {
            min[i] = m[(i, 3)];
            max[i] = min[i];
            for j in 0..3 {
                let a = m[(i, j)] * b.min[j];
                let c = m[(i, j)] * b.max[j];
                min[i] += a.min(c);
                max[i] += a.max(c);
            }
        }
        Self::new(min, max)
    }

    /// Slab test with the original ray parameterization. Round outwards to keep
    /// inclusive edges after the inverse transforms in the exact test.
    pub(crate) fn intersects(self, ray: MouseRay, limit: f32) -> bool {
        let b = match self {
            Self::Empty => return false,
            Self::Unbounded => return true,
            Self::Bounded(b) => b,
        };
        let (mut near, mut far) = (ray.min_t, ray.max_t.min(limit));
        for i in 0..3 {
            let o = ray.origin[i];
            let d = ray.direction[i];
            let pad = 32. * f32::EPSILON * (1. + o.abs().max(b.min[i].abs()).max(b.max[i].abs()));
            let lo = b.min[i] - o - pad;
            let hi = b.max[i] - o + pad;
            if d == 0. {
                if lo > 0. || hi < 0. {
                    return false;
                }
            } else {
                let (a, c) = (lo / d, hi / d);
                near = near.max(a.min(c));
                far = far.min(a.max(c));
                if near > far {
                    return false;
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Spatial {
    pub own: Extent,
    pub paint: Extent,
    pub hit: Extent,
    pub has_portals: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point3, Vector3};
    #[test]
    fn transforms_and_unions_are_conservative() {
        let a = Extent::new([-1., 1., 0.], [2., 3., 1.]);
        let m = Matrix4::new(
            0., -2., 0., 1., 1., 0., 2., 0., 0., 0., -1., 2., 0., 0., 0., 1.,
        );
        assert_eq!(
            a.transformed(&m),
            Extent::new([-5., -1., 1.], [-1., 4., 2.])
        );
        assert_eq!(a.union(Extent::Empty), a);
        assert_eq!(
            a.union(Extent::new([f32::NAN; 3], [0.; 3])),
            Extent::Unbounded
        );
        assert_eq!(
            a.union(a.transformed(&m)),
            Extent::new([-5., -1., 0.], [2., 4., 2.])
        );
    }
    #[test]
    fn ray_keeps_inclusive_edges_and_original_depth() {
        let a = Extent::xy(Bounds::xy(10., 20.));
        let ray = MouseRay::new(Point3::new(10., 20., 6.), -Vector3::z() * 2.);
        assert!(a.intersects(ray, 3.));
        assert!(!a.intersects(ray, 2.));
        assert!(!a.intersects(MouseRay { min_t: 4., ..ray }, 10.));
        assert!(!a.intersects(MouseRay::from_screen([11., 0.]), 100.));
    }
}
