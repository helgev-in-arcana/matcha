//! Projection shared by renderers and input. Logical X is right, Y down, Z forward.
use crate::{DepthRange, Matrix4};
use nalgebra::{Vector3, Vector4};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Projection {
    #[default]
    Orthographic,
    /// Vertical field of view in radians. Requires a positive near distance.
    Perspective { fov_y: f32 },
    /// Camera to WebGPU clip coordinates. Defines its own depth interval.
    Custom(Matrix4<f32>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// World to camera space.
    pub view: Matrix4<f32>,
    pub projection: Projection,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            view: Matrix4::identity(),
            projection: Projection::Orthographic,
        }
    }
}

impl Camera {
    /// Keep Z=0 at its original logical pixel coordinates. Recreate on resize.
    /// Set a positive camera depth range containing `distance`.
    pub fn perspective_ui([w, h]: [f32; 2], distance: f32) -> Self {
        assert!([w, h, distance].iter().all(|x| x.is_finite() && *x > 0.));
        Self {
            view: Matrix4::new_translation(&Vector3::new(-w * 0.5, -h * 0.5, distance)),
            projection: Projection::Perspective {
                fov_y: 2. * (h * 0.5 / distance).atan(),
            },
        }
    }
}

/// Switch before an object (flat index across phases). Always starts a new
/// depth comparison group, even inside a phase. Does not change its snapshot.
#[derive(Debug, Clone, Copy)]
pub struct CameraChange {
    pub before: usize,
    pub camera: Camera,
    pub depth_range: Option<DepthRange>,
}

/// A projection resolved for one logical viewport. Screen coordinates are
/// logical pixels and projected depth is in [0,1].
#[derive(Debug, Clone)]
pub struct CameraTransform {
    viewport: [f32; 2],
    camera: Camera,
    range: Option<DepthRange>,
    depth_test: bool,
    matrix: Matrix4<f32>,
    inverse: Option<Matrix4<f32>>,
    inverse_view: Matrix4<f32>,
}

impl CameraTransform {
    pub fn new(
        camera: Camera,
        viewport: [f32; 2],
        range: Option<DepthRange>,
        depth_test: bool,
    ) -> Result<Self, &'static str> {
        if !viewport.iter().all(|v| v.is_finite() && *v > 0.)
            || camera.view.row(3).iter().copied().ne([0., 0., 0., 1.])
        {
            return Err("expected a positive viewport and affine view");
        }
        if let Projection::Perspective { fov_y } = camera.projection {
            let r = range.ok_or("perspective requires a depth range")?;
            if r.near() <= 0. || !(0. < fov_y && fov_y < std::f32::consts::PI) {
                return Err("perspective requires positive near and 0 < fov_y < pi");
            }
        }
        let matrix = Self::compose(camera, viewport, range, depth_test, Matrix4::identity());
        if !matrix.iter().all(|v| v.is_finite()) {
            return Err("nonfinite camera transform");
        }
        let inverse = matrix
            .try_inverse()
            .filter(|m| m.iter().all(|v| v.is_finite()));
        if inverse.is_none()
            && !(camera.projection == Projection::Orthographic && range.is_none() && !depth_test)
        {
            return Err("singular camera transform");
        }
        Ok(Self {
            viewport,
            camera,
            range,
            depth_test,
            matrix,
            inverse,
            inverse_view: camera.view.try_inverse().ok_or("singular camera view")?,
        })
    }

    pub fn world_to_clip(&self) -> &Matrix4<f32> {
        &self.matrix
    }
    pub fn clip_to_world(&self) -> Option<&Matrix4<f32>> {
        self.inverse.as_ref()
    }
    pub fn view(&self) -> &Matrix4<f32> {
        &self.camera.view
    }
    pub fn viewport(&self) -> [f32; 2] {
        self.viewport
    }

    fn compose(
        camera: Camera,
        viewport: [f32; 2],
        range: Option<DepthRange>,
        depth_test: bool,
        transform: Matrix4<f32>,
    ) -> Matrix4<f32> {
        if let Projection::Custom(m) = camera.projection {
            return m * camera.view * transform;
        }
        let mut result = if camera.view == Matrix4::identity() {
            transform
        } else {
            camera.view * transform
        };
        // Subtract before division so translations onto either boundary stay inclusive.
        let [w, h] = viewport;
        if let Projection::Perspective { fov_y } = camera.projection {
            let r = range.expect("validated perspective range");
            let s = 1. / (fov_y * 0.5).tan();
            for mut p in result.column_iter_mut() {
                p.x *= s * h / w;
                p.y *= -s;
                let z = p.z;
                p.z = (z - r.near() * p.w) / (r.far() - r.near()) * r.far();
                p.w = z;
            }
            return result;
        }
        for mut p in result.column_iter_mut() {
            p.x = 2. * p.x / w - p.w;
            p.y = p.w - 2. * p.y / h;
            p.z = match range {
                Some(r) => (p.z - r.near() * p.w) / (r.far() - r.near()),
                None if depth_test => p.z,
                None => 0.,
            };
        }
        result
    }

    pub fn object_to_clip(&self, transform: Matrix4<f32>) -> Matrix4<f32> {
        Self::compose(
            self.camera,
            self.viewport,
            self.range,
            self.depth_test,
            transform,
        )
    }
    pub fn project(&self, [x, y, z]: [f32; 3]) -> Option<[f32; 3]> {
        let p = self
            .object_to_clip(Matrix4::new_translation(&Vector3::new(x, y, z)))
            .column(3)
            .into_owned();
        if p.w <= 0. || p.z < 0. || p.z > p.w {
            return None;
        }
        let [w, h] = self.viewport;
        let out = [
            (p.x / p.w + 1.) * w * 0.5,
            (1. - p.y / p.w) * h * 0.5,
            p.z / p.w,
        ];
        out.iter().all(|v| v.is_finite()).then_some(out)
    }

    /// World point at camera-space Z and direction per unit of camera depth.
    /// Transform the direction directly to avoid cancellation for narrow ranges.
    /// Custom matrices define their own depth convention via unproject_homogeneous.
    pub fn ray_at_depth(
        &self,
        [x, y]: [f32; 2],
        z: f32,
    ) -> Option<(nalgebra::Point3<f32>, Vector3<f32>)> {
        let [w, h] = self.viewport;
        let (point, direction) = match self.camera.projection {
            Projection::Orthographic => (nalgebra::Point3::new(x, y, z), Vector3::z()),
            Projection::Perspective { fov_y } => {
                let scale = (fov_y * 0.5).tan() * 2. / h;
                let direction = Vector3::new((x - w * 0.5) * scale, (y - h * 0.5) * scale, 1.);
                (nalgebra::Point3::from(direction * z), direction)
            }
            Projection::Custom(_) => return None,
        };
        let point = self.inverse_view.transform_point(&point);
        let direction = self.inverse_view.transform_vector(&direction);
        point
            .iter()
            .chain(direction.iter())
            .all(|v| v.is_finite())
            .then_some((point, direction))
    }

    /// Inverse projection before the homogeneous divide. A point at infinity
    /// (e.g. the far endpoint of an infinite perspective) has W = 0.
    pub fn unproject_homogeneous(&self, [x, y, z]: [f32; 3]) -> Option<Vector4<f32>> {
        let [w, h] = self.viewport;
        let p = self.inverse.as_ref()? * Vector4::new(2. * x / w - 1., 1. - 2. * y / h, z, 1.);
        p.iter().all(|v| v.is_finite()).then_some(p)
    }

    pub fn unproject(&self, screen: [f32; 3]) -> Option<[f32; 3]> {
        let p = self.unproject_homogeneous(screen)?;
        let out = [p.x / p.w, p.y / p.w, p.z / p.w];
        (p.w > 0. && out.iter().all(|v| v.is_finite())).then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_plane_and_camera_depth_round_trip() {
        let viewport = [800., 600.];
        let camera = Camera::perspective_ui(viewport, 400.);
        assert!(
            CameraTransform::new(camera, viewport, Some(DepthRange::new(-1., 1.)), false).is_err()
        );
        let transform =
            CameraTransform::new(camera, viewport, Some(DepthRange::new(100., 800.)), false)
                .unwrap();
        for (point, screen) in [
            ([600., 200., 0.], [600., 200.]),
            ([600., 200., 400.], [500., 250.]),
        ] {
            let p = transform.project(point).unwrap();
            for i in 0..2 {
                assert!((p[i] - screen[i]).abs() < 0.001);
            }
            let world = transform.unproject(p).unwrap();
            for i in 0..3 {
                assert!((point[i] - world[i]).abs() < 0.001);
            }
        }
        assert!(transform.project([0., 0., -401.]).is_none());
    }
}
