//! Environment metrics, dependency bitflags, and local geometry cache keys.

use web_time::Instant;

use crate::metrics::{Bounds, Position};

bitflags::bitflags! {
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct EnvMask: u8 {
        const VIEWPORT_SIZE = 1 << 0;
        const FRAME_TIME = 1 << 1;
        const ANCHOR = 1 << 2;
    }
}

/// Bit-exact representation of [`Position`] for cache key comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PositionBits {
    bounds: [u32; 3],
    affine: [u32; 16],
}

impl PositionBits {
    pub fn from_position(position: Position) -> Self {
        let mut affine = [0_u32; 16];
        for (dst, &src) in affine.iter_mut().zip(position.affine.as_slice()) {
            *dst = src.to_bits();
        }
        Self {
            bounds: [
                position.bounds.x.to_bits(),
                position.bounds.y.to_bits(),
                position.bounds.z.to_bits(),
            ],
            affine,
        }
    }
}

/// Frame-level environment metrics supplied by a host or window pass (all sizes in logical px).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameEnv {
    pub viewport_size: [f32; 2],
    pub frame_time: Instant,
}

impl Default for FrameEnv {
    fn default() -> Self {
        Self {
            viewport_size: [0.0, 0.0],
            frame_time: Instant::now(),
        }
    }
}

impl FrameEnv {
    pub fn with_viewport_size(mut self, viewport_size: [f32; 2]) -> Self {
        self.viewport_size = viewport_size;
        self
    }

    pub fn with_frame_time(mut self, frame_time: Instant) -> Self {
        self.frame_time = frame_time;
        self
    }

    pub(crate) fn bounds(self) -> Bounds {
        Bounds::xy(self.viewport_size[0], self.viewport_size[1])
    }
}

/// Geometry cache inputs that distinguish local widget overrides from the pass environment.
/// Ordinary pass metrics are invalidated by the owner of the tree or native window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GeometryEnvironment {
    overridden: EnvMask,
    viewport_bits: [u32; 2],
    frame_time: Instant,
    anchor_bits: Option<PositionBits>,
}

impl GeometryEnvironment {
    pub fn from_env(env: FrameEnv, anchor: Option<Position>, overridden: EnvMask) -> Self {
        Self {
            overridden,
            viewport_bits: env.viewport_size.map(f32::to_bits),
            frame_time: env.frame_time,
            anchor_bits: anchor.map(PositionBits::from_position),
        }
    }

    pub fn matches(&self, other: &Self, dependencies: EnvMask) -> bool {
        // The pass owner handles inherited changes. Compare the effective values of
        // inputs supplied locally on either call, if this result actually used them.
        let local = (self.overridden | other.overridden) & dependencies;
        (!local.contains(EnvMask::VIEWPORT_SIZE) || self.viewport_bits == other.viewport_bits)
            && (!local.contains(EnvMask::FRAME_TIME) || self.frame_time == other.frame_time)
            && (!dependencies.contains(EnvMask::ANCHOR) || self.anchor_bits == other.anchor_bits)
    }
}
