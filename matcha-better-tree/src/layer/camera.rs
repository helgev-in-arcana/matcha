use super::{DepthLoad, DepthSettings, Layer, MouseRay};
use render_interface::{Camera, CameraTransform, DepthRange, Projection};
use std::sync::Arc;

use crate::shared::Shared;

#[cfg(not(web))]
type CameraFn = dyn Fn([f32; 2]) -> Camera + Send + Sync;
#[cfg(web)]
type CameraFn = dyn Fn([f32; 2]) -> Camera;

#[derive(Clone)]
pub(crate) enum WindowCamera {
    Fixed(Camera),
    ForViewport(Shared<CameraFn>),
}

impl Default for WindowCamera {
    fn default() -> Self {
        Self::Fixed(Camera::default())
    }
}

impl WindowCamera {
    pub fn resolve(&self, viewport: [f32; 2]) -> Camera {
        match self {
            Self::Fixed(camera) => *camera,
            Self::ForViewport(make) => make(viewport),
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct CameraSettings {
    pub default: WindowCamera,
    pub background: Option<(Camera, DepthRange)>,
    pub overlay: Option<(Camera, DepthRange)>,
}

pub(crate) struct LayerCamera {
    pub camera: Camera,
    pub range: DepthRange,
    pub transform: CameraTransform,
    hit: DepthRange,
}

impl LayerCamera {
    pub fn ray(&self, screen: MouseRay) -> Option<MouseRay> {
        self.ray_in_range([screen.origin.x, screen.origin.y], self.hit)
    }

    pub fn layout_xy(&self, xy: [f32; 2]) -> Option<[f32; 2]> {
        let mut ray = self.ray_in_range(xy, self.range)?;
        ray.min_t = f32::NEG_INFINITY;
        ray.max_t = f32::INFINITY;
        ray.intersect_xy()
    }

    fn ray_in_range(&self, [x, y]: [f32; 2], range: DepthRange) -> Option<MouseRay> {
        if matches!(self.camera.projection, Projection::Custom(_)) {
            let near = nalgebra::Point3::from(self.transform.unproject([x, y, 0.])?);
            let far = self.transform.unproject_homogeneous([x, y, 1.])?;
            // Subtract in homogeneous space so a far endpoint on or beyond
            // W = 0 still gives the direction of the visible half-line.
            let delta = far.xyz() - near.coords * far.w;
            let length = delta.norm();
            if !length.is_finite() || length == 0. {
                return None;
            }
            let mut ray = MouseRay::new(near, delta / length);
            if far.w > 0. {
                ray.max_t = length / far.w;
            }
            return Some(ray);
        }
        let (origin, direction) = self.transform.ray_at_depth([x, y], range.near())?;
        Some(MouseRay {
            origin,
            direction,
            min_t: 0.,
            max_t: range.far() - range.near(),
        })
    }

    /// Projected masks ignore near/far, but only positive homogeneous W
    /// contributes coverage. Keep the same t interval through local affines.
    pub fn clip_limits(&self, ray: MouseRay) -> [f32; 2] {
        let full = [f32::NEG_INFINITY, f32::INFINITY];
        match self.camera.projection {
            Projection::Orthographic => full,
            Projection::Perspective { .. } => [-self.hit.near(), f32::INFINITY],
            Projection::Custom(_) => {
                let m = self.transform.world_to_clip();
                let w = (m * ray.origin.to_homogeneous()).w;
                let slope = (m * ray.direction.to_homogeneous()).w;
                if slope > 0. {
                    [-w / slope, f32::INFINITY]
                } else if slope < 0. {
                    [f32::NEG_INFINITY, -w / slope]
                } else {
                    full
                }
            }
        }
    }
}

pub(crate) struct Cameras {
    default: LayerCamera,
    background: Option<LayerCamera>,
    overlay: Option<LayerCamera>,
}

impl Cameras {
    pub fn resolve(
        settings: Option<&CameraSettings>,
        viewport: [f32; 2],
        depth: DepthSettings,
    ) -> Option<Arc<Self>> {
        let settings = settings?;
        if viewport.iter().any(|&v| v <= 0.) {
            return None;
        }
        let default = (settings.default.resolve(viewport), depth.range);
        let background = settings.background.filter(|pair| *pair != default);
        let overlay = settings.overlay.filter(|pair| *pair != default);
        assert!(
            background.is_none() || depth.load(Layer::Default) == DepthLoad::Clear,
            "cannot load depth from a different Background camera"
        );
        assert!(
            overlay.is_none() || depth.load(Layer::Overlay) == DepthLoad::Clear,
            "cannot load depth into a different Overlay camera"
        );
        let prepare = |(camera, range)| {
            let transform = CameraTransform::new(camera, viewport, Some(range), depth.test)
                .unwrap_or_else(|msg| panic!("invalid layer camera: {msg}"));
            let hit = depth.hit_range.unwrap_or(range);
            assert!(
                !matches!(camera.projection, Projection::Perspective { .. }) || hit.near() > 0.,
                "perspective hit range requires a positive near distance"
            );
            LayerCamera {
                camera,
                range,
                transform,
                hit,
            }
        };
        Some(Arc::new(Self {
            default: prepare(default),
            background: background.map(prepare),
            overlay: overlay.map(prepare),
        }))
    }
    pub fn has_overrides(&self) -> bool {
        self.background.is_some() || self.overlay.is_some()
    }

    pub fn get(&self, layer: Layer) -> &LayerCamera {
        match layer {
            Layer::Default => &self.default,
            Layer::Background => self.background.as_ref().unwrap_or(&self.default),
            Layer::Overlay => self.overlay.as_ref().unwrap_or(&self.default),
        }
    }
}
