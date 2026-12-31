//! Conservative projected clips. Color geometry observes the camera's Z range,
//! while masks supply screen coverage even outside that range.
use crate::metrics::Extent;
use crate::widget::Mask;
use nalgebra::{Matrix4, Vector4};
use render_interface::CameraTransform;

#[derive(Clone, Copy)]
pub(super) struct Visibility<'a> {
    camera: Option<&'a CameraTransform>,
    min: [f32; 2],
    max: [f32; 2],
}

impl<'a> Visibility<'a> {
    pub fn new(camera: Option<&'a CameraTransform>) -> Self {
        Self {
            camera,
            min: [-1.; 2],
            max: [1.; 2],
        }
    }

    pub fn visible(self, extent: Extent, world: Matrix4<f32>) -> bool {
        self.intersect(extent, world, true).is_some()
    }

    pub fn clipped(self, mask: Option<&Mask>, world: Matrix4<f32>) -> Option<Self> {
        let Some(mask) = mask else { return Some(self) };
        let Some([min, max]) = mask.mesh.descriptor().bounds else {
            return Some(self);
        };
        self.intersect(Extent::new(min, max), world * mask.transform, false)
    }

    fn intersect(mut self, extent: Extent, world: Matrix4<f32>, depth: bool) -> Option<Self> {
        let b = match extent {
            Extent::Empty => return None,
            Extent::Unbounded => return Some(self),
            Extent::Bounded(b) => b,
        };
        let Some(camera) = self.camera else {
            return Some(self);
        };
        let m = camera.object_to_clip(world);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        // With positive W the extrema of X/W, Y/W and Z/W occur at corners.
        // A box crossing the eye plane is deliberately left unpruned.
        for i in 0..if b.min[2] == b.max[2] { 4 } else { 8 } {
            let point = |axis: usize| {
                if i & (1 << axis) == 0 {
                    b.min[axis]
                } else {
                    b.max[axis]
                }
            };
            let p = m * Vector4::new(point(0), point(1), point(2), 1.);
            if !p.iter().all(|v| v.is_finite()) {
                return Some(self);
            }
            if p.w <= 0. {
                // Reject only when even the corner with greatest W is behind the eye.
                let mut max_w = m[(3, 3)];
                for j in 0..3 {
                    let k = m[(3, j)];
                    max_w += k * if k < 0. { b.min[j] } else { b.max[j] };
                }
                return if max_w.is_finite() && max_w < -1e-5 {
                    None
                } else {
                    Some(self)
                };
            }
            for j in 0..3 {
                let v = p[j] / p.w;
                if !v.is_finite() {
                    return Some(self);
                }
                min[j] = min[j].min(v);
                max[j] = max[j].max(v);
            }
        }
        if depth && (max[2] < -1e-5 || min[2] > 1.00001) {
            return None;
        }
        for (j, size) in camera.viewport().into_iter().enumerate() {
            let margin = 2. / size + 1e-5;
            self.min[j] = self.min[j].max(min[j] - margin);
            self.max[j] = self.max[j].min(max[j] + margin);
            if self.min[j] > self.max[j] {
                return None;
            }
        }
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Bounds;
    use nalgebra::Vector3;
    use render_interface::{Camera, DepthRange};

    #[test]
    fn behind_the_eye_is_hidden_but_crossing_the_eye_is_conservative() {
        let cam = CameraTransform::new(
            Camera::perspective_ui([100.; 2], 100.),
            [100.; 2],
            Some(DepthRange::new(1., 200.)),
            true,
        )
        .unwrap();
        let view = Visibility::new(Some(&cam));
        let world = Matrix4::identity();
        assert!(!view.visible(Extent::new([0., 0., -200.], [100., 100., -150.]), world));
        assert!(view.visible(Extent::new([0., 0., -200.], [100., 100., 0.]), world));
    }

    #[test]
    fn viewport_masks_and_depth_are_independent() {
        let cam = CameraTransform::new(
            Camera::default(),
            [100.; 2],
            Some(DepthRange::new(-10., 10.)),
            true,
        )
        .unwrap();
        let view = Visibility::new(Some(&cam));
        let plane = Extent::xy(Bounds::xy(10., 10.));
        let at = |x, z| Matrix4::new_translation(&Vector3::new(x, 0., z));
        assert!(!view.visible(plane, at(-30., 0.)));
        assert!(view.visible(plane, at(-9., 0.)));
        assert!(!view.visible(plane, at(0., 100.)));
        let clip = view.intersect(plane, at(0., 100.), false).unwrap();
        assert!(!clip.visible(plane, at(30., 0.)));
        assert!(clip.visible(plane, at(2., 5.)));
        assert!(clip.visible(Extent::Unbounded, at(500., 0.)));
    }
}
