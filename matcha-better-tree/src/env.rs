//! Environment metrics, dependency bitflags, and local geometry cache keys.

use web_time::Instant;

use crate::metrics::Bounds;

bitflags::bitflags! {
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct EnvMask: u8 {
        const DPI = 1 << 0;
        const VIEWPORT_SIZE = 1 << 1;
        const FRAME_TIME = 1 << 2;
    }
}

/// Frame-level environment metrics supplied by a host or window pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameEnv {
    pub viewport_size: [f32; 2],
    pub dpi: f64,
    pub frame_time: Instant,
}

impl Default for FrameEnv {
    fn default() -> Self {
        Self {
            viewport_size: [0.0, 0.0],
            dpi: 1.0,
            frame_time: Instant::now(),
        }
    }
}

impl FrameEnv {
    pub fn with_viewport_size(mut self, viewport_size: [f32; 2]) -> Self {
        self.viewport_size = viewport_size;
        self
    }

    pub fn with_dpi(mut self, dpi: f64) -> Self {
        self.dpi = dpi;
        self
    }

    pub fn with_frame_time(mut self, frame_time: Instant) -> Self {
        self.frame_time = frame_time;
        self
    }

    pub(crate) fn bounds(self) -> Bounds {
        Bounds {
            x: self.viewport_size[0],
            y: self.viewport_size[1],
            z: 0.0,
        }
    }
}

/// Geometry cache inputs that distinguish local widget overrides from the pass environment.
/// Ordinary pass metrics are invalidated by the owner of the tree or native window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GeometryEnvironment {
    overridden: EnvMask,
    dpi_bits: u64,
    viewport_bits: [u32; 2],
    frame_time: Instant,
}

impl GeometryEnvironment {
    pub fn from_env(env: FrameEnv, overridden: EnvMask) -> Self {
        Self {
            overridden,
            dpi_bits: env.dpi.to_bits(),
            viewport_bits: env.viewport_size.map(f32::to_bits),
            frame_time: env.frame_time,
        }
    }

    pub fn matches(&self, other: &Self, dependencies: EnvMask) -> bool {
        // The pass owner handles inherited changes. Compare the effective values of
        // inputs supplied locally on either call, if this result actually used them.
        let local = (self.overridden | other.overridden) & dependencies;
        (!local.contains(EnvMask::DPI) || self.dpi_bits == other.dpi_bits)
            && (!local.contains(EnvMask::VIEWPORT_SIZE)
                || self.viewport_bits == other.viewport_bits)
            && (!local.contains(EnvMask::FRAME_TIME) || self.frame_time == other.frame_time)
    }
}
