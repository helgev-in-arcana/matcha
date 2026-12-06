//! Internal state-driven [`Visual`] resolution, diff caching, hit-testing, and clipping
//! shared by interactive wrappers in [`crate::function`].
//!
//! Keeping resolver evaluation and `PartialEq`-based dirty suppression in one helper ensures
//! `ClickArea`, `HoverArea`, `DragArea`, and `KeyArea` stay zero-cost when headless
//! (`resolver == None`) and follow identical priority rules (`hit_shape` -> resolved visual
//! -> default rectangle) for pointer hit-testing and clipping.

use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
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
pub(super) struct VisualSlot<S, R: Visual> {
    resolver: Option<VisualResolver<S, R>>,
    resolved: Option<R>,
}

impl<S, R: Visual> VisualSlot<S, R> {
    /// Constructs a slot and eagerly resolves `initial_state` if `resolver` is present.
    #[must_use]
    pub(super) fn build(resolver: Option<VisualResolver<S, R>>, initial_state: S) -> Self {
        let resolved = resolver.as_ref().map(|f| f(initial_state));
        Self { resolver, resolved }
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
        let next = resolver.as_ref().map(|f| f(current_state));
        self.resolver = resolver;
        let changed = self.resolved != next;
        self.resolved = next;
        if changed {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    /// Re-evaluates the stored resolver (if any) for `current_state`.
    ///
    /// Returns [`Dirty::RENDER`] only when the resolved visual changes (`!=`); returns
    /// [`Dirty::empty()`] immediately when no resolver is installed.
    pub(super) fn sync_state(&mut self, current_state: S) -> Dirty {
        let Some(resolver) = &self.resolver else {
            return Dirty::empty();
        };
        let next = resolver(current_state);
        if self.resolved.as_ref() != Some(&next) {
            self.resolved = Some(next);
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    /// Returns the most recently resolved visual, if a resolver is installed.
    #[inline]
    #[must_use]
    pub(super) fn resolved(&self) -> Option<&R> {
        self.resolved.as_ref()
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
    ) -> bool {
        if let Some(hit_shape) = hit_shape {
            hit_shape.hit_test(bounds, ray, ctx)
        } else if let Some(resolved) = self.resolved() {
            resolved.hit_test(bounds, ray, ctx)
        } else {
            ShapeStyle::rect().hit_test(bounds, ray, ctx)
        }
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
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use matcha_better_tree::context::BuildContext;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Constraints, Measured};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{
        Children, LayoutEffect, Mask, MeasureChildren, View, Widget,
    };
    use nalgebra::{Matrix4, Vector3};

    use crate::model::{Color, EmptyVisual};

    fn run_with_context(f: impl FnOnce(&mut Context<'_>) + utils::MaybeSendSync + 'static) {
        struct ProbeView<F>(Mutex<Option<F>>);
        struct ProbeWidget<F>(std::marker::PhantomData<fn() -> F>);

        impl<F: FnOnce(&mut Context<'_>) + utils::MaybeSendSync + 'static> View for ProbeView<F> {
            type ChildData = ();

            fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                if let Some(callback) = self.0.lock().expect("probe lock").take() {
                    callback(ctx.context());
                }
                ProbeWidget(std::marker::PhantomData)
            }
        }

        impl<F: FnOnce(&mut Context<'_>) + utils::MaybeSendSync + 'static> Widget for ProbeWidget<F> {
            type V = ProbeView<F>;

            fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
                Dirty::empty()
            }

            fn measure(
                &self,
                _constraints: Constraints,
                _children: MeasureChildren<'_, ()>,
                _ctx: &mut Context<'_>,
            ) -> Measured {
                Measured::default()
            }

            fn layout(
                &mut self,
                _bounds: Bounds,
                _children: Children<'_, ()>,
                _ctx: &mut Context<'_>,
            ) -> LayoutEffect {
                LayoutEffect::Unchanged
            }

            fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
                Draw::default()
            }
        }

        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = Arc::clone(&ran);
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(
            &ProbeView(Mutex::new(Some(move |ctx: &mut Context<'_>| {
                ran_clone.store(true, Ordering::Relaxed);
                f(ctx);
            }))),
            FrameEnv::default(),
            &mut services,
        );
        assert!(ran.load(Ordering::Relaxed), "probe callback must execute");
    }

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
            assert!(slot.hit_test_with::<ShapeStyle>(
                None,
                bounds,
                MouseRay::from_screen([2.0, 2.0]),
                ctx
            ));
            assert!(!slot.hit_test_with::<ShapeStyle>(
                None,
                bounds,
                MouseRay::from_screen([120.0, 25.0]),
                ctx
            ));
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
        assert_eq!(slot.sync_state(true), Dirty::RENDER);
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
        assert_eq!(slot.sync_state(false), Dirty::RENDER);
        assert_eq!(slot.resolved(), Some(&ShapeStyle::rect().fill(red)));

        // Replacing with a resolver that immediately yields a different visual -> Dirty::RENDER.
        let resolver_c: VisualResolver<bool, ShapeStyle> =
            Arc::new(|_| ShapeStyle::rounded(8.0).fill(Color::WHITE));
        assert_eq!(slot.sync_resolver(Some(resolver_c), false), Dirty::RENDER);
        assert_eq!(
            slot.resolved(),
            Some(&ShapeStyle::rounded(8.0).fill(Color::WHITE))
        );

        // Clearing resolver -> Dirty::RENDER once, then Dirty::empty().
        assert_eq!(slot.sync_resolver(None, false), Dirty::RENDER);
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
            let rect_slot =
                VisualSlot::build(Some(Arc::new(|()| ShapeStyle::rect().fill(Color::WHITE))), ());
            assert!(rect_slot.hit_test_with::<ShapeStyle>(None, bounds, corner, ctx));
            assert!(!rect_slot.hit_test_with(Some(&circle), bounds, corner, ctx));
            assert!(rect_slot.hit_test_with(Some(&circle), bounds, center, ctx));

            // 2. Without hit_shape, resolved circle visual drives hit-testing.
            let circle_slot = VisualSlot::build(
                Some(Arc::new(|()| ShapeStyle::circle().fill(Color::WHITE))),
                (),
            );
            assert!(!circle_slot.hit_test_with::<ShapeStyle>(None, bounds, corner, ctx));
            assert!(circle_slot.hit_test_with::<ShapeStyle>(None, bounds, center, ctx));

            // 3. Explicit rect hit_shape overrides resolved circle visual.
            let rect_shape = ShapeStyle::rect();
            assert!(circle_slot.hit_test_with(Some(&rect_shape), bounds, corner, ctx));

            // 4. Without hit_shape or resolved visual, falls back to ShapeStyle::rect().
            let empty_slot = VisualSlot::<(), ShapeStyle>::build(None, ());
            assert!(empty_slot.hit_test_with::<ShapeStyle>(None, bounds, corner, ctx));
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
