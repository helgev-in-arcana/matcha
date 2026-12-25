//! Per-node measurement, layout, and render caches and environment/inherited invalidation tracking.

use std::any::TypeId;

use nalgebra::Matrix4;
use render_interface::{MeshSource, TextureSource};

use crate::env::{EnvMask, GeometryEnvironment, PositionBits, ReadDeps};
use crate::metrics::{Bounds, Constraints, Measured};
use crate::widget::LayoutEffect;
use crate::widget::draw::{Draw, Mask};
use crate::widget::lifecycle::Dirty;

bitflags::bitflags! {
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct InvalidatedCaches: u8 {
        const MEASURE = 1 << 0;
        const LAYOUT = 1 << 1;
        const RENDER = 1 << 2;
    }
}

impl InvalidatedCaches {
    pub fn update_result(self) -> Dirty {
        let mut update = Dirty::empty();
        update.set(
            Dirty::LAYOUT,
            self.intersects(Self::MEASURE | Self::LAYOUT),
        );
        update.set(Dirty::RENDER, self.contains(Self::RENDER));
        update
    }
}

struct GeometryInputs<T> {
    input: T,
    env: GeometryEnvironment,
    reads: ReadDeps,
}

impl<T: PartialEq> GeometryInputs<T> {
    fn matches(&self, input: T, env: &GeometryEnvironment, anchor: Option<PositionBits>) -> bool {
        self.input == input
            && self.env.matches(env, self.reads.env())
            && self.reads.matches_anchor(anchor)
    }
}

/// Retain only the colors and masks a widget returned. An empty draw still
/// has cache dependencies, but needs no heap storage for drawing data.
pub struct CompactDraw {
    pub color: Box<[CompactPaint]>,
    pub mask: Option<Box<Mask>>,
}

pub struct CompactPaint {
    pub mesh: MeshSource,
    pub texture: TextureSource,
    pub transform: Matrix4<f32>,
    pub opacity: f32,
    pub mask: Option<Box<Mask>>,
    pub reads_backdrop: bool,
}

impl From<Draw> for CompactDraw {
    fn from(draw: Draw) -> Self {
        // Reserve the final length so a short color list needs no shrink on boxing.
        let mut color = Vec::with_capacity(draw.color.len());
        for paint in draw.color {
            color.push(CompactPaint {
                mesh: paint.mesh,
                texture: paint.texture,
                transform: paint.transform,
                opacity: paint.opacity,
                mask: paint.mask.map(Box::new),
                reads_backdrop: paint.reads_backdrop,
            });
        }
        Self {
            color: color.into_boxed_slice(),
            mask: draw.mask.map(Box::new),
        }
    }
}

struct CachedRender {
    draw: CompactDraw,
    reads: ReadDeps,
}

#[derive(Default)]
pub struct NodeCaches {
    measure: Option<(GeometryInputs<Constraints>, Measured)>,
    layout: Option<GeometryInputs<Bounds>>,
    render: Option<CachedRender>,
}

impl NodeCaches {
    pub fn cached_measure(
        &self,
        constraints: Constraints,
        env: &GeometryEnvironment,
        anchor: Option<PositionBits>,
    ) -> Option<(Measured, &ReadDeps)> {
        let (inputs, measured) = self.measure.as_ref()?;
        inputs
            .matches(constraints, env, anchor)
            .then_some((*measured, &inputs.reads))
    }

    pub fn store_measure(
        &mut self,
        constraints: Constraints,
        env: GeometryEnvironment,
        measured: Measured,
        dependencies: ReadDeps,
    ) {
        let inputs = GeometryInputs {
            input: constraints,
            env,
            reads: dependencies,
        };
        self.measure = Some((inputs, measured));
    }

    pub fn cached_layout(
        &self,
        bounds: Bounds,
        env: &GeometryEnvironment,
        anchor: Option<PositionBits>,
    ) -> Option<&ReadDeps> {
        let inputs = self.layout.as_ref()?;
        inputs.matches(bounds, env, anchor).then_some(&inputs.reads)
    }

    pub fn store_layout(
        &mut self,
        bounds: Bounds,
        env: GeometryEnvironment,
        dependencies: ReadDeps,
        result: LayoutEffect,
    ) {
        self.layout = Some(GeometryInputs {
            input: bounds,
            env,
            reads: dependencies,
        });
        if result == LayoutEffect::RenderChanged {
            self.render = None;
        }
    }

    pub fn has_layout_for(&self, bounds: Bounds) -> bool {
        self.layout
            .as_ref()
            .is_some_and(|layout| layout.input == bounds)
    }

    pub fn cached_or_render<E>(
        &mut self,
        anchor_bits: Option<PositionBits>,
        render: impl FnOnce() -> Result<(Draw, ReadDeps), E>,
    ) -> Result<&CompactDraw, E> {
        if self
            .render
            .as_ref()
            .is_some_and(|cached| !cached.reads.matches_anchor(anchor_bits))
        {
            self.render = None;
        }
        let cached = match &mut self.render {
            Some(cached) => cached,
            empty @ None => {
                let (draw, reads) = render()?;
                empty.insert(CachedRender {
                    draw: draw.into(),
                    reads,
                })
            }
        };
        Ok(&cached.draw)
    }

    pub fn invalidate(&mut self, flags: Dirty) {
        if flags.contains(Dirty::LAYOUT) {
            self.measure = None;
            self.layout = None;
        }
        if flags.contains(Dirty::RENDER) {
            self.render = None;
        }
    }

    /// Reopen only the layout cache so the next layout pass visits descendants while
    /// preserving valid measurement and render caches.
    pub fn reopen_layout(&mut self) {
        self.layout = None;
    }

    /// Each entry records the environment used to compute that particular result.
    pub fn invalidate_env(&mut self, changed: EnvMask, affected: &mut InvalidatedCaches) {
        if changed.is_empty() {
            return;
        }
        if self
            .measure
            .take_if(|(inputs, _)| inputs.reads.env().intersects(changed))
            .is_some()
        {
            affected.insert(InvalidatedCaches::MEASURE);
        }
        // A child's current placement can survive a more recent parent layout that did not
        // place it. Reopen the layout path even when that parent observed no dependency.
        if self
            .layout
            .take_if(|layout| {
                affected.contains(InvalidatedCaches::LAYOUT)
                    || layout.reads.env().intersects(changed)
            })
            .is_some()
        {
            affected.insert(InvalidatedCaches::LAYOUT);
        }
        if self
            .render
            .take_if(|cached| cached.reads.env().intersects(changed))
            .is_some()
        {
            affected.insert(InvalidatedCaches::RENDER);
        }
    }

    /// Selectively invalidate entries whose recorded inherited dependencies contain `ty`.
    pub fn invalidate_inherited(&mut self, ty: TypeId, affected: &mut InvalidatedCaches) {
        if self
            .measure
            .take_if(|(inputs, _)| inputs.reads.contains_inherited(ty))
            .is_some()
        {
            affected.insert(InvalidatedCaches::MEASURE);
        }
        if self
            .layout
            .take_if(|layout| {
                affected.contains(InvalidatedCaches::LAYOUT)
                    || layout.reads.contains_inherited(ty)
            })
            .is_some()
        {
            affected.insert(InvalidatedCaches::LAYOUT);
        }
        if self
            .render
            .take_if(|cached| cached.reads.contains_inherited(ty))
            .is_some()
        {
            affected.insert(InvalidatedCaches::RENDER);
        }
    }

    #[cfg(test)]
    pub fn has_measure(&self) -> bool {
        self.measure.is_some()
    }

    #[cfg(test)]
    pub fn has_layout(&self) -> bool {
        self.layout.is_some()
    }

    #[cfg(test)]
    pub fn has_render(&self) -> bool {
        self.render.is_some()
    }

    #[cfg(test)]
    pub fn measure_deps(&self) -> Option<EnvMask> {
        self.measure.as_ref().map(|(inputs, _)| inputs.reads.env())
    }

    #[cfg(test)]
    pub fn layout_deps(&self) -> Option<EnvMask> {
        self.layout.as_ref().map(|inputs| inputs.reads.env())
    }

    #[cfg(test)]
    pub fn render_deps(&self) -> Option<EnvMask> {
        self.render.as_ref().map(|cached| cached.reads.env())
    }

    #[cfg(test)]
    pub fn measure_inherited_deps(&self) -> Option<&[TypeId]> {
        self.measure
            .as_ref()
            .map(|(inputs, _)| inputs.reads.inherited_types())
    }

    #[cfg(test)]
    pub fn layout_inherited_deps(&self) -> Option<&[TypeId]> {
        self.layout
            .as_ref()
            .map(|inputs| inputs.reads.inherited_types())
    }

    #[cfg(test)]
    pub fn render_inherited_deps(&self) -> Option<&[TypeId]> {
        self.render
            .as_ref()
            .map(|cached| cached.reads.inherited_types())
    }
}

#[test]
fn retained_draws_and_paints_are_smaller_than_widget_output() {
    assert!(size_of::<CompactDraw>() < size_of::<Draw>());
    assert!(size_of::<CompactPaint>() < size_of::<crate::widget::Paint>());
}
