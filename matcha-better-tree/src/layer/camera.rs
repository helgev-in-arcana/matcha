use super::{DepthLoad, DepthSettings, Layer, MouseRay};
use render_interface::{Camera, CameraTransform, DepthRange, Projection};
use std::sync::Arc;

#[derive(Clone, Default)]
pub(crate) struct CameraSettings {
    pub default: Camera,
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
        let [x, y] = [screen.origin.x, screen.origin.y];
        let (near, delta, span) = if matches!(self.camera.projection, Projection::Custom(_)) {
            let near = nalgebra::Point3::from(self.transform.unproject([x, y, 0.])?);
            let far = nalgebra::Point3::from(self.transform.unproject([x, y, 1.])?);
            (near, far - near, (far - near).norm())
        } else {
            let near = self.transform.at_depth([x, y], self.hit.near())?;
            let far = self.transform.at_depth([x, y], self.hit.far())?;
            (near, far - near, self.hit.far() - self.hit.near())
        };
        (span > 0. && span.is_finite()).then(|| MouseRay {
            origin: near,
            direction: delta / span,
            min_t: 0.,
            max_t: span,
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
        let default = (settings.default, depth.range);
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
        if viewport.iter().any(|&v| v <= 0.) {
            return None;
        }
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
    pub fn get(&self, layer: Layer) -> &LayerCamera {
        match layer {
            Layer::Default => &self.default,
            Layer::Background => self.background.as_ref().unwrap_or(&self.default),
            Layer::Overlay => self.overlay.as_ref().unwrap_or(&self.default),
        }
    }
}
