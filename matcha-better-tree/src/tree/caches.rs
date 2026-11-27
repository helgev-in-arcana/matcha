//! Per-node measurement, layout, and render caches and environment invalidation tracking.

use crate::cache::Cache;
use crate::env::{EnvMask, GeometryEnvironment};
use crate::metrics::{Bounds, Constraints, Measured};
use crate::widget::draw::Draw;
use crate::widget::lifecycle::UpdateResult;

bitflags::bitflags! {
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct InvalidatedCaches: u8 {
        const MEASURE = 1 << 0;
        const LAYOUT = 1 << 1;
        const RENDER = 1 << 2;
    }
}

impl InvalidatedCaches {
    pub fn update_result(self) -> UpdateResult {
        let mut update = UpdateResult::empty();
        update.set(
            UpdateResult::LAYOUT,
            self.intersects(Self::MEASURE | Self::LAYOUT),
        );
        update.set(UpdateResult::RENDER, self.contains(Self::RENDER));
        update
    }
}

#[derive(Default)]
pub struct NodeCaches {
    measure: Cache<(Constraints, GeometryEnvironment), (Measured, EnvMask)>,
    layout: Cache<(Bounds, GeometryEnvironment), EnvMask>,
    render: Cache<(), (Draw, EnvMask)>,
}

impl NodeCaches {
    pub fn cached_measure(
        &self,
        constraints: Constraints,
        env: &GeometryEnvironment,
    ) -> Option<(Measured, EnvMask)> {
        self.measure
            .get_if(|(stored_constraints, stored_env), (_, reads)| {
                *stored_constraints == constraints && stored_env.matches(env, *reads)
            })
            .copied()
    }

    pub fn store_measure(
        &mut self,
        constraints: Constraints,
        env: GeometryEnvironment,
        measured: Measured,
        mut dependencies: EnvMask,
        placed_children: bool,
    ) -> EnvMask {
        if placed_children {
            // Measurement wrote descendant placement. After a metric change the parent can
            // replay layout and measurement in a different order, or omit either call.
            let metrics = EnvMask::VIEWPORT_SIZE;
            dependencies |= metrics;
            if let Some(layout_dependencies) = self.layout.value_mut() {
                *layout_dependencies |= metrics;
            }
        }
        self.measure
            .store((constraints, env), (measured, dependencies));
        dependencies
    }

    pub fn cached_layout(&self, bounds: Bounds, env: &GeometryEnvironment) -> Option<EnvMask> {
        self.layout
            .get_if(|(stored_bounds, stored_env), reads| {
                *stored_bounds == bounds && stored_env.matches(env, *reads)
            })
            .copied()
    }

    pub fn store_layout(
        &mut self,
        bounds: Bounds,
        env: GeometryEnvironment,
        dependencies: EnvMask,
    ) {
        self.layout.store((bounds, env), dependencies);
    }

    pub fn has_layout_for(&self, bounds: Bounds) -> bool {
        self.layout
            .key()
            .is_some_and(|(laid_out_bounds, _)| *laid_out_bounds == bounds)
    }

    pub fn cached_or_render<E>(
        &mut self,
        render: impl FnOnce() -> Result<(Draw, EnvMask), E>,
    ) -> Result<&Draw, E> {
        self.render
            .get_or_try_insert_with((), false, render)
            .map(|(draw, _)| draw)
    }

    pub fn invalidate(&mut self, flags: UpdateResult) {
        if flags.contains(UpdateResult::LAYOUT) {
            self.measure.invalidate();
            self.layout.invalidate();
        }
        if flags.contains(UpdateResult::RENDER) {
            self.render.invalidate();
        }
    }

    pub fn invalidate_render(&mut self) {
        self.render.invalidate();
    }

    /// Each entry records the environment used to compute that particular result.
    pub fn invalidate_env(&mut self, changed: EnvMask, affected: &mut InvalidatedCaches) {
        if changed.is_empty() {
            return;
        }
        if self
            .measure
            .invalidate_if(|(_, reads)| reads.intersects(changed))
        {
            affected.insert(InvalidatedCaches::MEASURE);
        }
        // A child's current placement can survive a more recent parent layout that did not
        // place it. Reopen the layout path even when that parent observed no dependency.
        if self.layout.invalidate_if(|reads| {
            affected.contains(InvalidatedCaches::LAYOUT) || reads.intersects(changed)
        }) {
            affected.insert(InvalidatedCaches::LAYOUT);
        }
        if self
            .render
            .invalidate_if(|(_, reads)| reads.intersects(changed))
        {
            affected.insert(InvalidatedCaches::RENDER);
        }
    }

    #[cfg(test)]
    pub fn has_measure(&self) -> bool {
        self.measure.value().is_some()
    }

    #[cfg(test)]
    pub fn has_layout(&self) -> bool {
        self.layout.value().is_some()
    }

    #[cfg(test)]
    pub fn has_render(&self) -> bool {
        self.render.get(&()).is_some()
    }

    #[cfg(test)]
    pub fn measure_deps(&self) -> Option<EnvMask> {
        self.measure.value().map(|(_, deps)| *deps)
    }

    #[cfg(test)]
    pub fn layout_deps(&self) -> Option<EnvMask> {
        self.layout.value().copied()
    }

    #[cfg(test)]
    pub fn render_draw(&self) -> Option<&Draw> {
        self.render.get(&()).map(|(draw, _)| draw)
    }

    #[cfg(test)]
    pub fn render_deps(&self) -> Option<EnvMask> {
        self.render.get(&()).map(|(_, deps)| *deps)
    }
}
