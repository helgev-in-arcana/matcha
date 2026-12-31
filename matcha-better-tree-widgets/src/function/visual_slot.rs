//! Internal state-driven [`Visual`] resolution, diff caching, hit-testing, and clipping
//! shared by interactive wrappers in [`crate::function`].
//!
//! Keeping resolver evaluation and `PartialEq`-based dirty suppression in one helper ensures
//! `ClickArea`, `HoverArea`, `DragArea`, and `KeyArea` stay zero-cost when headless
//! (`resolver == None`) and follow identical priority rules (`hit_shape` -> resolved visual
//! -> default rectangle) for pointer hit-testing and clipping.

use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Extent};
use matcha_better_tree::widget::{Dirty, Draw, MouseRay};

use crate::model::resources::empty_clip_mask;
use crate::model::{PaintSink, ShapeStyle, Visual};

/// Shared reference-counted state-to-[`Visual`] resolver used internally by interactive wrappers.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) type VisualResolver<S, R> = Arc<dyn Fn(S) -> R + Send + Sync + 'static>;

/// Shared reference-counted state-to-[`Visual`] resolver used internally by interactive wrappers.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(super) type VisualResolver<S, R> = Arc<dyn Fn(S) -> R + 'static>;

/// Retained slot holding an optional [`VisualResolver`] and its last resolved [`Visual`].
pub(super) enum VisualSlot<S, R: Visual> {
    Headless,
    Resolved {
        resolver: VisualResolver<S, R>,
        visual: R,
    },
}

impl<S, R: Visual> VisualSlot<S, R> {
    /// Constructs a slot and eagerly resolves `initial_state` if `resolver` is present.
    #[must_use]
    pub(super) fn build(resolver: Option<VisualResolver<S, R>>, initial_state: S) -> Self {
        let Some(resolver) = resolver else {
            return Self::Headless;
        };
        let visual = resolver(initial_state);
        Self::Resolved { resolver, visual }
    }

    /// Replaces the stored resolver and re-evaluates `current_state`.
    ///
    /// Always updates the cached visual so equal-value replacements with updated internal
    /// closures are retained; returns [`Dirty::RENDER`] only when the newly resolved visual
    /// differs (`!=`) from the previously cached visual.
    pub(super) fn sync_resolver(
        &mut self,
        resolver: Option<VisualResolver<S, R>>,
        current_state: S,
    ) -> Dirty {
        let next = Self::build(resolver, current_state);
        let previous = match std::mem::replace(self, next) {
            Self::Headless => None,
            Self::Resolved { visual, .. } => Some(visual),
        };
        if previous.as_ref() != self.resolved() {
            Dirty::RENDER | Dirty::BOUNDS
        } else {
            Dirty::empty()
        }
    }

    /// Re-evaluates the stored resolver (if any) for `current_state`.
    ///
    /// Returns [`Dirty::RENDER`] only when the resolved visual changes (`!=`); returns
    /// [`Dirty::empty()`] immediately when no resolver is installed.
    pub(super) fn sync_state(&mut self, current_state: S) -> Dirty {
        let Self::Resolved { resolver, visual } = self else {
            return Dirty::empty();
        };
        let next = resolver(current_state);
        if *visual != next {
            *visual = next;
            Dirty::RENDER | Dirty::BOUNDS
        } else {
            Dirty::empty()
        }
    }

    /// Returns the most recently resolved visual, if a resolver is installed.
    #[inline]
    #[must_use]
    pub(super) fn resolved(&self) -> Option<&R> {
        match self {
            Self::Headless => None,
            Self::Resolved { visual, .. } => Some(visual),
        }
    }

    pub(super) fn paint_bounds(&self, bounds: Bounds) -> Extent {
        self.resolved().map_or(Extent::Empty, |v| v.paint_bounds(bounds))
    }

    pub(super) fn hit_bounds<M: Visual>(&self, shape: Option<&M>, bounds: Bounds) -> Extent {
        if let Some(shape) = shape {
            shape.hit_bounds(bounds)
        } else if let Some(visual) = self.resolved() {
            visual.hit_bounds(bounds)
        } else {
            Extent::xy(bounds)
        }
    }

    /// Hit-tests `ray` against `hit_shape` if provided, otherwise the resolved visual,
    /// otherwise a default axis-aligned rectangle ([`ShapeStyle::rect`]).
    #[must_use]
    pub(super) fn hit_test_with<M: Visual>(
        &self,
        hit_shape: Option<&M>,
        bounds: Bounds,
        ray: MouseRay,
        ctx: &mut Context<'_>,
    ) -> Option<f32> {
        let t = if let Some(hit_shape) = hit_shape {
            hit_shape.hit_test(bounds, ray, ctx)
        } else if let Some(resolved) = self.resolved() {
            resolved.hit_test(bounds, ray, ctx)
        } else {
            ShapeStyle::rect().hit_test(bounds, ray, ctx)
        }?;
        ray.contains_t(t).then_some(t)
    }

    /// Paints the resolved visual (if any) and optionally attaches a clip mask using the
    /// same priority (`hit_shape` -> resolved visual -> [`ShapeStyle::rect`]), falling back
    /// to an empty zero-coverage clip mask when the chosen shape yields `None`.
    #[must_use]
    pub(super) fn render_with<M: Visual>(
        &self,
        hit_shape: Option<&M>,
        clip: bool,
        bounds: Bounds,
        ctx: &mut Context<'_>,
    ) -> Draw {
        let mut draw = Draw::default();
        if let Some(resolved) = self.resolved() {
            resolved.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        }
        if clip {
            let mask = if let Some(hit_shape) = hit_shape {
                hit_shape.clip_mask(bounds, ctx)
            } else if let Some(resolved) = self.resolved() {
                resolved.clip_mask(bounds, ctx)
            } else {
                ShapeStyle::rect().clip_mask(bounds, ctx)
            };
            draw.mask = Some(mask.unwrap_or_else(empty_clip_mask));
        }
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::run_with_context;
    use matcha_better_tree::widget::Mask;
    use nalgebra::{Matrix4, Vector3};

    use crate::model::{Color, EmptyVisual};

    #[derive(Clone, PartialEq)]
    struct ScaledMaskVisual {
        scale: f32,
    }

    impl Visual for ScaledMaskVisual {
        fn paint(&self, _bounds: Bounds, _ctx: &mut Context<'_>, _sink: &mut PaintSink<'_>) {}

        fn clip_mask(&self, bounds: Bounds, _ctx: &mut Context<'_>) -> Option<Mask> {
            crate::model::resources::rect_mask(Bounds::xy(
                bounds.x * self.scale,
                bounds.y * self.scale,
            ))
        }
    }

    #[test]
    fn none_resolver_is_zero_cost_and_headless() {
        let mut slot = VisualSlot::<bool, ShapeStyle>::build(None, false);
        assert!(slot.resolved().is_none());
        assert_eq!(slot.sync_state(true), Dirty::empty());
        assert_eq!(slot.sync_resolver(None, true), Dirty::empty());
        assert!(slot.resolved().is_none());

        run_with_context(move |ctx| {
            let bounds = Bounds::xy(100.0, 50.0);
            let draw = slot.render_with::<ShapeStyle>(None, false, bounds, ctx);
            assert!(draw.color.is_empty());
            assert!(draw.mask.is_none());

            // Fallback hit-test uses bounding rectangle.
            assert!(
                slot.hit_test_with::<ShapeStyle>(
                    None,
                    bounds,
                    MouseRay::from_screen([2.0, 2.0]),
                    ctx
                )
                .is_some()
            );
            assert!(
                slot.hit_test_with::<ShapeStyle>(
                    None,
                    bounds,
                    MouseRay::from_screen([120.0, 25.0]),
                    ctx
                )
                .is_none()
            );
        });
    }

    #[test]
    fn partial_eq_diff_caching_on_sync_state_and_sync_resolver() {
        let resolver_a: VisualResolver<bool, ShapeStyle> = Arc::new(|active| {
            if active {
                ShapeStyle::rect().fill(Color::WHITE)
            } else {
                ShapeStyle::rect().fill(Color::BLACK)
            }
        });

        let mut slot = VisualSlot::build(Some(resolver_a), false);
        assert_eq!(slot.resolved(), Some(&ShapeStyle::rect().fill(Color::BLACK)));

        // Same resolved visual -> Dirty::empty().
        assert_eq!(slot.sync_state(false), Dirty::empty());

        // Different resolved visual -> Dirty::RENDER and updated cache.
        assert_eq!(slot.sync_state(true), Dirty::RENDER | Dirty::BOUNDS);
        assert_eq!(slot.resolved(), Some(&ShapeStyle::rect().fill(Color::WHITE)));

        // Re-evaluating unchanged state -> Dirty::empty().
        assert_eq!(slot.sync_state(true), Dirty::empty());

        // New resolver producing equal visual for current state (true -> WHITE) -> Dirty::empty(),
        // yet the new closure is installed for subsequent state transitions (false -> RED).
        let red = Color::rgb(1.0, 0.0, 0.0);
        let resolver_b: VisualResolver<bool, ShapeStyle> = Arc::new(move |active| {
            if active {
                ShapeStyle::rect().fill(Color::WHITE)
            } else {
                ShapeStyle::rect().fill(red)
            }
        });
        assert_eq!(slot.sync_resolver(Some(resolver_b), true), Dirty::empty());
        assert_eq!(slot.sync_state(false), Dirty::RENDER | Dirty::BOUNDS);
        assert_eq!(slot.resolved(), Some(&ShapeStyle::rect().fill(red)));

        // Replacing with a resolver that immediately yields a different visual -> Dirty::RENDER.
        let resolver_c: VisualResolver<bool, ShapeStyle> =
            Arc::new(|_| ShapeStyle::rounded(8.0).fill(Color::WHITE));
        assert_eq!(slot.sync_resolver(Some(resolver_c), false), Dirty::RENDER | Dirty::BOUNDS);
        assert_eq!(
            slot.resolved(),
            Some(&ShapeStyle::rounded(8.0).fill(Color::WHITE))
        );

        // Clearing resolver -> Dirty::RENDER once, then Dirty::empty().
        assert_eq!(slot.sync_resolver(None, false), Dirty::RENDER | Dirty::BOUNDS);
        assert!(slot.resolved().is_none());
        assert_eq!(slot.sync_resolver(None, false), Dirty::empty());
    }

    #[test]
    fn sync_resolver_stores_equal_visual_replacement_without_dirtying_render() {
        #[derive(Clone)]
        struct RevisionedVisual {
            revision: u64,
            payload: u32,
        }

        impl PartialEq for RevisionedVisual {
            fn eq(&self, other: &Self) -> bool {
                self.revision == other.revision
            }
        }

        impl Visual for RevisionedVisual {
            fn paint(&self, _bounds: Bounds, _ctx: &mut Context<'_>, _sink: &mut PaintSink<'_>) {}
        }

        let mut slot = VisualSlot::build(
            Some(Arc::new(|()| RevisionedVisual {
                revision: 7,
                payload: 1,
            })),
            (),
        );
        assert_eq!(slot.resolved().map(|v| v.payload), Some(1));

        // Equal revision returns Dirty::empty(), yet still stores the updated payload/closure.
        let dirty = slot.sync_resolver(
            Some(Arc::new(|()| RevisionedVisual {
                revision: 7,
                payload: 2,
            })),
            (),
        );
        assert_eq!(dirty, Dirty::empty());
        assert_eq!(slot.resolved().map(|v| v.payload), Some(2));
    }

    #[test]
    fn hit_test_priority_prefers_hit_shape_then_resolved_then_rect() {
        run_with_context(|ctx| {
            let bounds = Bounds::xy(100.0, 100.0);
            let corner = MouseRay::from_screen([2.0, 2.0]);
            let center = MouseRay::from_screen([50.0, 50.0]);
            let circle = ShapeStyle::circle();

            // 1. Explicit hit_shape overrides resolved rect visual.
            let rect_slot = VisualSlot::build(
                Some(Arc::new(|()| ShapeStyle::rect().fill(Color::WHITE))),
                (),
            );
            assert!(
                rect_slot
                    .hit_test_with::<ShapeStyle>(None, bounds, corner, ctx)
                    .is_some()
            );
            assert!(
                rect_slot
                    .hit_test_with(Some(&circle), bounds, corner, ctx)
                    .is_none()
            );
            assert!(
                rect_slot
                    .hit_test_with(Some(&circle), bounds, center, ctx)
                    .is_some()
            );

            // 2. Without hit_shape, resolved circle visual drives hit-testing.
            let circle_slot = VisualSlot::build(
                Some(Arc::new(|()| ShapeStyle::circle().fill(Color::WHITE))),
                (),
            );
            assert!(
                circle_slot
                    .hit_test_with::<ShapeStyle>(None, bounds, corner, ctx)
                    .is_none()
            );
            assert!(
                circle_slot
                    .hit_test_with::<ShapeStyle>(None, bounds, center, ctx)
                    .is_some()
            );

            // 3. Explicit rect hit_shape overrides resolved circle visual.
            let rect_shape = ShapeStyle::rect();
            assert!(
                circle_slot
                    .hit_test_with(Some(&rect_shape), bounds, corner, ctx)
                    .is_some()
            );

            // 4. Without hit_shape or resolved visual, falls back to ShapeStyle::rect().
            let empty_slot = VisualSlot::<(), ShapeStyle>::build(None, ());
            assert!(
                empty_slot
                    .hit_test_with::<ShapeStyle>(None, bounds, corner, ctx)
                    .is_some()
            );
        });
    }

    #[test]
    fn render_paints_resolved_visual_and_applies_clip_priority_with_empty_mask_fallback() {
        run_with_context(|ctx| {
            let bounds = Bounds::xy(40.0, 20.0);
            let slot = VisualSlot::build(
                Some(Arc::new(|()| ShapeStyle::rect().fill(Color::WHITE))),
                (),
            );

            // Unclipped: paints resolved visual, no mask.
            let unclipped = slot.render_with::<ShapeStyle>(None, false, bounds, ctx);
            assert_eq!(unclipped.color.len(), 1);
            assert!(unclipped.mask.is_none());

            // Clipped with explicit hit_shape: mask comes from hit_shape, paint still from resolved.
            let half_shape = ScaledMaskVisual { scale: 0.5 };
            let clipped_hit = slot.render_with(Some(&half_shape), true, bounds, ctx);
            assert_eq!(clipped_hit.color.len(), 1);
            let mask_hit = clipped_hit.mask.expect("clipped draw must include mask");
            assert_eq!(
                mask_hit.transform,
                Matrix4::new_nonuniform_scaling(&Vector3::new(20.0, 10.0, 1.0))
            );

            // Clipped without hit_shape: mask comes from resolved visual.
            let quarter_slot =
                VisualSlot::build(Some(Arc::new(|()| ScaledMaskVisual { scale: 0.25 })), ());
            let clipped_resolved =
                quarter_slot.render_with::<ScaledMaskVisual>(None, true, bounds, ctx);
            let mask_resolved = clipped_resolved
                .mask
                .expect("resolved visual clip mask must be attached");
            assert_eq!(
                mask_resolved.transform,
                Matrix4::new_nonuniform_scaling(&Vector3::new(10.0, 5.0, 1.0))
            );

            // Clipped with neither hit_shape nor resolved visual: falls back to ShapeStyle::rect().
            let headless = VisualSlot::<(), ShapeStyle>::build(None, ());
            let clipped_rect = headless.render_with::<ShapeStyle>(None, true, bounds, ctx);
            assert!(clipped_rect.color.is_empty());
            let mask_rect = clipped_rect
                .mask
                .expect("headless clip must fall back to rect mask");
            assert_eq!(
                mask_rect.transform,
                Matrix4::new_nonuniform_scaling(&Vector3::new(40.0, 20.0, 1.0))
            );

            // Explicit EmptyVisual hit_shape yields None clip_mask -> falls back to empty_clip_mask.
            let clipped_empty = slot.render_with(Some(&EmptyVisual), true, bounds, ctx);
            let mask_empty = clipped_empty
                .mask
                .expect("clip=true must always produce a mask");
            assert_eq!(mask_empty.mask.id(), empty_clip_mask().mask.id());

            // Zero-area bounds also fall back to empty_clip_mask.
            let clipped_zero = headless.render_with::<ShapeStyle>(
                None,
                true,
                Bounds::xy(0.0, 20.0),
                ctx,
            );
            let mask_zero = clipped_zero
                .mask
                .expect("zero-area clip must produce empty_clip_mask");
            assert_eq!(mask_zero.mask.id(), empty_clip_mask().mask.id());
        });
    }
}
