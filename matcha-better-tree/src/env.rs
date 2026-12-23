//! Environment metrics, dependency tracking, and local geometry cache keys.

use std::any::TypeId;

use smallvec::SmallVec;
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

/// Immutable dependencies of one cached measurement, layout, or draw.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ReadDeps {
    env: EnvMask,
    // The ANCHOR bit distinguishes reading None from never reading the anchor.
    anchor: Option<Box<PositionBits>>,
    inherited: Option<Box<[TypeId]>>,
}

impl ReadDeps {
    pub fn env(&self) -> EnvMask {
        self.env
    }

    pub fn matches_anchor(&self, anchor: Option<PositionBits>) -> bool {
        !self.env.contains(EnvMask::ANCHOR) || self.anchor.as_deref() == anchor.as_ref()
    }

    pub fn contains_inherited(&self, ty: TypeId) -> bool {
        self.inherited.as_deref().is_some_and(|tys| tys.contains(&ty))
    }

    pub fn inherited_types(&self) -> &[TypeId] {
        self.inherited.as_deref().unwrap_or(&[])
    }
}

/// Stack-friendly accumulator for environment and inherited reads during a single callback.
#[derive(Debug, Default, Clone)]
pub(crate) struct ReadRecorder {
    env: EnvMask,
    inherited: SmallVec<[TypeId; 4]>,
}

impl ReadRecorder {
    #[cfg(test)]
    pub fn env(&self) -> EnvMask {
        self.env
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.env.is_empty() && self.inherited.is_empty()
    }

    pub fn record_env(&mut self, mask: EnvMask) {
        self.env |= mask;
    }

    pub fn record_inherited(&mut self, ty: TypeId) {
        if !self.inherited.contains(&ty) {
            self.inherited.push(ty);
        }
    }

    pub fn merge_recorder(&mut self, other: &Self) {
        self.env |= other.env;
        for &ty in &other.inherited {
            self.record_inherited(ty);
        }
    }

    pub fn merge_deps(&mut self, deps: &ReadDeps) {
        self.env |= deps.env;
        for &ty in deps.inherited_types() {
            self.record_inherited(ty);
        }
    }

    pub fn remove_inherited(&mut self, ty: TypeId) {
        self.inherited.retain(|existing| *existing != ty);
    }

    pub fn into_deps(mut self, anchor: Option<PositionBits>) -> ReadDeps {
        let inherited = if self.inherited.is_empty() {
            None
        } else {
            self.inherited.sort_unstable();
            self.inherited.dedup();
            Some(self.inherited.into_vec().into_boxed_slice())
        };
        ReadDeps {
            env: self.env,
            anchor: anchor
                .filter(|_| self.env.contains(EnvMask::ANCHOR))
                .map(Box::new),
            inherited,
        }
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
}

impl GeometryEnvironment {
    pub fn from_env(env: FrameEnv, overridden: EnvMask) -> Self {
        Self {
            overridden,
            viewport_bits: env.viewport_size.map(f32::to_bits),
            frame_time: env.frame_time,
        }
    }

    pub fn matches(&self, other: &Self, dependencies: EnvMask) -> bool {
        // The pass owner handles inherited changes. Compare the effective values of
        // inputs supplied locally on either call, if this result actually used them.
        let local = (self.overridden | other.overridden) & dependencies;
        (!local.contains(EnvMask::VIEWPORT_SIZE) || self.viewport_bits == other.viewport_bits)
            && (!local.contains(EnvMask::FRAME_TIME) || self.frame_time == other.frame_time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_cache_distinguishes_unread_absent_and_present() {
        let anchor = PositionBits::from_position(Position::default());
        let mut reads = ReadRecorder::default();
        let unread = reads.clone().into_deps(Some(anchor));
        assert!(unread.anchor.is_none());
        assert!(unread.matches_anchor(None));
        assert!(unread.matches_anchor(Some(anchor)));

        reads.record_env(EnvMask::ANCHOR);
        let absent = reads.clone().into_deps(None);
        assert!(absent.anchor.is_none());
        assert!(absent.matches_anchor(None));
        assert!(!absent.matches_anchor(Some(anchor)));

        let present = reads.into_deps(Some(anchor));
        assert!(!present.matches_anchor(None));
        assert!(present.matches_anchor(Some(anchor)));
    }
}
