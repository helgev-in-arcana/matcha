use nalgebra::{Matrix4, Point3, Vector3};

/// A mouse ray in the receiving coordinate system. Its direction need not be a
/// unit vector. Affine transforms preserve the parameter in `origin + t * direction`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MouseRay {
    pub origin: Point3<f32>,
    pub direction: Vector3<f32>,
    /// Inclusive parameter limits. A projected clip can extend behind the origin.
    pub min_t: f32,
    pub max_t: f32,
}

impl MouseRay {
    /// An unrestricted forward half-line.
    pub fn new(origin: Point3<f32>, direction: Vector3<f32>) -> Self {
        Self {
            origin,
            direction,
            min_t: 0.0,
            max_t: f32::INFINITY,
        }
    }

    /// Start at the mouse position on the screen plane and point into the screen.
    pub fn from_screen([x, y]: [f32; 2]) -> Self {
        Self::new(Point3::new(x, y, 0.0), Vector3::z())
    }

    /// Check a shape intersection before reporting it as a hit.
    pub fn contains_t(&self, t: f32) -> bool {
        t.is_finite() && self.min_t <= t && t <= self.max_t
    }

    /// Map the ray by a source-to-destination affine. Translating the origin
    /// leaves the direction unchanged. Non-uniform scale preserves the same `t`.
    pub fn transformed(&self, affine: &Matrix4<f32>) -> Option<Self> {
        let origin = affine.transform_point(&self.origin);
        let direction = affine.transform_vector(&self.direction);
        (origin
            .coords
            .iter()
            .chain(direction.iter())
            .all(|v| v.is_finite())
            && direction != Vector3::zeros())
        .then_some(Self {
            origin,
            direction,
            ..*self
        })
    }

    /// A point on this ray. Affine transforms preserve the parameter t.
    pub fn point_at(&self, t: f32) -> Point3<f32> {
        self.origin + self.direction * t
    }

    /// Intersection with a plane within the ray limits. The normal need not be
    /// normalized. Parallel and coplanar rays have no unique intersection.
    pub fn intersect_plane(
        &self,
        origin: Point3<f32>,
        normal: Vector3<f32>,
    ) -> Option<Point3<f32>> {
        let normal = normal.cast::<f64>();
        let direction = self.direction.cast::<f64>();
        let start = self.origin.cast::<f64>();
        let t = (origin.cast::<f64>() - start).dot(&normal) / direction.dot(&normal);
        // Compare at the ray's parameter precision, as in intersect_xy_t.
        if !self.contains_t(t as f32) {
            return None;
        }
        let point = (start + t * direction).cast::<f32>();
        point.coords.iter().all(|v| v.is_finite()).then_some(point)
    }

    /// Point on the infinite axis closest to the bounded ray, including its
    /// endpoints. Returns None for parallel or degenerate directions.
    pub fn closest_point_on_axis(
        &self,
        origin: Point3<f32>,
        axis: Vector3<f32>,
    ) -> Option<Point3<f32>> {
        if self.min_t.is_nan() || self.max_t.is_nan() || self.min_t > self.max_t {
            return None;
        }
        // Solve perpendicular to the axis first. Use f64 for products of
        // cross products so non-unit directions can span the f32 scale range.
        let axis = axis.cast::<f64>();
        let origin = origin.cast::<f64>();
        let direction = self.direction.cast::<f64>();
        let offset = self.origin.cast::<f64>() - origin;
        let cross = direction.cross(&axis);
        let t = -offset.cross(&axis).dot(&cross) / cross.norm_squared();
        if !t.is_finite() {
            return None;
        }
        let t = t.clamp(self.min_t as f64, self.max_t as f64);
        let s = (offset + t * direction).dot(&axis) / axis.norm_squared();
        let point = (origin + s * axis).cast::<f32>();
        point.coords.iter().all(|v| v.is_finite()).then_some(point)
    }

    /// Parameter of the intersection with the local XY plane within the ray limits.
    /// Parallel rays (including coplanar rays) have no unique intersection.
    pub fn intersect_xy_t(&self) -> Option<f32> {
        if self.direction.z == 0.0 || !self.direction.z.is_finite() {
            return None;
        }
        let t = -self.origin.z / self.direction.z;
        self.contains_t(t).then_some(t)
    }

    /// Test the finite XY intersection against a planar shape, preserving t.
    pub fn hit_xy(&self, contains: impl FnOnce([f32; 2]) -> bool) -> Option<f32> {
        let t = self.intersect_xy_t()?;
        contains(self.xy_at(t)?).then_some(t)
    }

    fn xy_at(&self, t: f32) -> Option<[f32; 2]> {
        let x = self.origin.x + t * self.direction.x;
        let y = self.origin.y + t * self.direction.y;
        (x.is_finite() && y.is_finite()).then_some([x, y])
    }

    /// Intersection with the local XY plane (z = 0) within the ray limits.
    pub fn intersect_xy(&self) -> Option<[f32; 2]> {
        self.xy_at(self.intersect_xy_t()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::device_event::{DeviceEvent, DeviceEventData, MouseLogicalButton};

    #[test]
    fn plane_intersection_respects_non_unit_directions_and_inclusive_limits() {
        let ray = MouseRay {
            origin: Point3::new(1., 2., 3.),
            direction: Vector3::new(2., 0., 4.),
            min_t: -1.,
            max_t: 2.,
        };
        let normal = Vector3::new(2., 0., 2.);
        for t in [-1., 0., 2.] {
            let point = ray.point_at(t);
            assert_eq!(
                ray.intersect_plane(point + Vector3::y(), normal),
                Some(point)
            );
        }
        for t in [-2., 3.] {
            assert_eq!(ray.intersect_plane(ray.point_at(t), normal), None);
        }
        assert_eq!(ray.intersect_plane(ray.origin, Vector3::y()), None);
        assert_eq!(ray.intersect_plane(ray.origin, Vector3::zeros()), None);
    }

    #[test]
    fn plane_and_xy_agree_at_rounded_ray_endpoint() {
        let ray = MouseRay {
            origin: Point3::new(0., 0., -1.),
            direction: Vector3::new(0., 0., 25.),
            min_t: 0.,
            max_t: 0.04,
        };
        assert_eq!(ray.intersect_xy_t(), Some(ray.max_t));
        assert_eq!(
            ray.intersect_plane(Point3::origin(), Vector3::z()),
            Some(ray.point_at(ray.max_t))
        );
    }

    #[test]
    fn closest_point_projects_the_nearest_part_of_the_ray_onto_the_axis() {
        let ray = MouseRay {
            origin: Point3::new(1., 5., -4.),
            direction: Vector3::new(3., 0., 2.),
            min_t: 0.,
            max_t: 3.,
        };
        let axis = Vector3::new(-2., 0., 0.);
        // Skew lines: the closest points are separated by five units on Y.
        assert_eq!(
            ray.closest_point_on_axis(Point3::origin(), axis),
            Some(Point3::new(7., 0., 0.))
        );
        for (z, x) in [(-8., 1.), (8., 10.)] {
            let origin = Point3::new(4., 0., z);
            assert_eq!(
                ray.closest_point_on_axis(origin, axis),
                Some(Point3::new(x, 0., z))
            );
        }
        assert_eq!(ray.closest_point_on_axis(ray.origin, ray.direction), None);
        assert_eq!(
            ray.closest_point_on_axis(ray.origin, Vector3::zeros()),
            None
        );
    }

    #[test]
    fn planar_hits_preserve_t_under_nonuniform_scale() {
        let ray = MouseRay::from_screen([4., 6.]);
        let local = ray
            .transformed(
                &(nalgebra::Matrix4::new_nonuniform_scaling(&Vector3::new(2., 1., 0.5))
                    * nalgebra::Matrix4::new_translation(&Vector3::new(0., 0., -8.))),
            )
            .unwrap();
        assert_eq!(local.hit_xy(|p| p == [8., 6.]), Some(8.));
        assert_eq!(local.point_at(8.), Point3::new(8., 6., 0.));
        assert_eq!(local.hit_xy(|_| false), None);
    }

    #[test]
    fn nested_coordinates_keep_drag_and_current_rays_through_an_edge_on_parent() {
        let raw = DeviceEventData::MouseInput {
            dragging_from_primary: Some([105., 10.]),
            dragging_from_secondary: Some([106., 10.]),
            dragging_from_middle: None,
            event: None,
        };
        let event = DeviceEvent::from_viewport(raw.clone(), [115., 10.]);
        // Parent local X maps into screen depth. A child rotates back to face the screen.
        let turn = Matrix4::new(
            0., 0., 1., 100., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 1.,
        );
        let parent = event.transform(turn);
        assert_eq!(parent.mouse_position(), None);
        assert_eq!(parent.on_drag(|_, _| ()), None);
        let (ray, button) = parent.drag_start_ray().unwrap();
        assert_eq!(ray.direction, -Vector3::x());
        assert_eq!(button, MouseLogicalButton::Primary);
        let child_to_screen = Matrix4::new_translation(&Vector3::new(100., 0., 3.));
        let child = parent.transform(turn.try_inverse().unwrap() * child_to_screen);
        assert_eq!(child.mouse_position(), Some([15., 10.]));
        assert_eq!(child.on_drag(|point, _| point), Some([5., 10.]));
        assert_eq!(
            child.event().drag_points(),
            [Some([5., 10.]), Some([6., 10.]), None]
        );
        assert_eq!(child.raw_event(), &raw);
        assert!(child.transform(Matrix4::zeros()).mouse_ray().is_none());
    }

    #[test]
    fn intersection_respects_the_forward_half_line_and_direction_under_scale() {
        let ray = MouseRay::new(Point3::new(1., 2., -2.), Vector3::new(1., 0., 1.));
        let scaled = ray
            .transformed(&Matrix4::new_nonuniform_scaling(&Vector3::new(2., 1., 3.)))
            .unwrap();
        assert_eq!(scaled.direction, Vector3::new(2., 0., 3.));
        assert_eq!(scaled.intersect_xy(), Some([6., 2.]));
        assert_eq!(
            MouseRay {
                direction: -ray.direction,
                ..ray
            }
            .intersect_xy(),
            None
        );
    }
}
