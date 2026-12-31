//! Core [`Visual`] trait, write-only [`PaintSink`], and composable visual combinators.
//!
//! Separating pure visual description (`paint`, `hit_test`, `clip_mask`) from widget state
//! and tree reconciliation lets shapes, images, canvases, and layered tuple visuals plug
//! uniformly into `Surface`, `Clip`, and `Graphic` widgets.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Extent};
use matcha_better_tree::widget::{Draw, Mask, MouseRay, Paint};

use super::resources;
use crate::metrics::rect_hit_test;

/// Write-only sink appending [`Paint`] commands into a widget's [`Draw`] record.
///
/// Restricting [`Visual::paint`] to [`PaintSink`] prevents visuals from mutating the
/// enclosing widget's clip mask directly; clip ownership stays explicit in [`Visual::clip_mask`].
pub struct PaintSink<'a> {
    draw: &'a mut Draw,
}

impl<'a> PaintSink<'a> {
    /// Creates a sink backed by `draw`.
    #[must_use]
    pub(crate) fn new(draw: &'a mut Draw) -> Self {
        Self { draw }
    }

    /// Appends a [`Paint`] operation in back-to-front paint order.
    pub fn push(&mut self, paint: Paint) {
        self.draw.color.push(paint);
    }
}

/// Pure, reusable description of a widget's appearance, hit-test shape, and clip mask.
pub trait Visual: Clone + PartialEq + Send + Sync + 'static {
    /// Conservative local coverage including all paint transforms.
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Unbounded
    }

    /// Conservative local target region, independent of painting and clipping.
    fn hit_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Unbounded
    }

    /// Appends paint commands covering `bounds` into `sink`.
    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>);

    /// Return a finite parameter accepted by [`MouseRay::contains_t`]. Prefer the
    /// nearest forward hit. Projected clips also accept hits behind the origin.
    ///
    /// Defaults to the inclusive axis-aligned rectangle `[0, bounds.x] x [0, bounds.y]`
    /// on the local XY plane when `bounds` has finite positive X/Y and `bounds.z >= 0.0`.
    #[must_use]
    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<f32> {
        rect_hit_test(bounds, ray)
    }

    /// Builds a coverage [`Mask`] matching this visual's shape within `bounds`.
    ///
    /// Defaults to an axis-aligned rectangular mask when `bounds` has finite positive X/Y.
    #[must_use]
    fn clip_mask(&self, bounds: Bounds, _ctx: &mut Context<'_>) -> Option<Mask> {
        resources::rect_mask(bounds)
    }
}

/// A no-op [`Visual`] that paints nothing, never hits, and produces no clip mask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmptyVisual;

impl Visual for EmptyVisual {
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }

    fn hit_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }

    fn paint(&self, _bounds: Bounds, _ctx: &mut Context<'_>, _sink: &mut PaintSink<'_>) {}

    fn hit_test(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> Option<f32> {
        None
    }

    fn clip_mask(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Option<Mask> {
        None
    }
}

/// Layers two visuals in order: `A` is painted behind `B`.
///
/// - `paint`: paints `self.0` then `self.1`.
/// - `hit_test`: succeeds if either `self.0` or `self.1` hits (union of both layers).
/// - `clip_mask`: `self.0` is the primary clip shape; `self.1` is consulted only if
///   `self.0.clip_mask(...)` returns `None`.
///
/// Because `hit_test` is the union while `clip_mask` selects a single layer, ensure `B`
/// lies within `A` (or wrap with an explicit `Clip`) when using a tuple as a clip mask.
impl<A: Visual, B: Visual> Visual for (A, B) {
    fn paint_bounds(&self, bounds: Bounds) -> Extent {
        self.0.paint_bounds(bounds).union(self.1.paint_bounds(bounds))
    }

    fn hit_bounds(&self, bounds: Bounds) -> Extent {
        self.0.hit_bounds(bounds).union(self.1.hit_bounds(bounds))
    }

    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
        self.0.paint(bounds, ctx, sink);
        self.1.paint(bounds, ctx, sink);
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> Option<f32> {
        let first = self.0.hit_test(bounds, ray, ctx);
        if first == Some(0.0) {
            return first;
        }
        match (first, self.1.hit_test(bounds, ray, ctx)) {
            // A projected clip may also have hits behind the near plane.
            (Some(a), Some(b)) if a < 0.0 || b < 0.0 => Some(a.max(b)),
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn clip_mask(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Option<Mask> {
        self.0
            .clip_mask(bounds, ctx)
            .or_else(|| self.1.clip_mask(bounds, ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::run_with_context;
    use nalgebra::{Matrix4, Point3, Vector3};

    use super::super::color::Color;

    #[derive(Clone, PartialEq)]
    struct TagVisual {
        color: Color,
        opacity: f32,
        scale_mask: f32,
    }

    impl Visual for TagVisual {
        fn paint(&self, _bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
            sink.push(Paint {
                mesh: render_interface::unit_quad(),
                texture: resources::solid_texture(self.color, ctx),
                transform: Matrix4::identity(),
                opacity: self.opacity,
                mask: None,
                render_mode: Default::default(),
                reads_backdrop: false,
            });
        }

        fn clip_mask(&self, bounds: Bounds, _ctx: &mut Context<'_>) -> Option<Mask> {
            resources::rect_mask(Bounds::xy(
                bounds.x * self.scale_mask,
                bounds.y * self.scale_mask,
            ))
        }
    }

    #[derive(Clone, PartialEq)]
    struct DefaultRectVisual;

    impl Visual for DefaultRectVisual {
        fn paint(&self, _bounds: Bounds, _ctx: &mut Context<'_>, _sink: &mut PaintSink<'_>) {}
    }

    #[test]
    fn empty_visual_is_a_noop_and_never_hits_or_clips() {
        run_with_context(|ctx| {
            let bounds = Bounds::xy(100.0, 50.0);
            let mut draw = Draw::default();
            EmptyVisual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
            assert!(draw.color.is_empty());
            assert!(
                EmptyVisual
                    .hit_test(bounds, MouseRay::from_screen([10.0, 10.0]), ctx)
                    .is_none()
            );
            assert!(EmptyVisual.clip_mask(bounds, ctx).is_none());
        });
    }

    #[test]
    fn default_visual_hit_test_and_clip_mask_handle_bounds_and_rays() {
        run_with_context(|ctx| {
            let bounds = Bounds::xy(100.0, 50.0);
            assert!(
                DefaultRectVisual
                    .hit_test(bounds, MouseRay::from_screen([0.0, 0.0]), ctx)
                    .is_some()
            );
            assert!(
                DefaultRectVisual
                    .hit_test(bounds, MouseRay::from_screen([100.0, 50.0]), ctx)
                    .is_some()
            );
            assert!(
                DefaultRectVisual
                    .hit_test(bounds, MouseRay::from_screen([100.1, 25.0]), ctx)
                    .is_none()
            );
            assert!(
                DefaultRectVisual
                    .hit_test(bounds, MouseRay::from_screen([-0.1, 25.0]), ctx)
                    .is_none()
            );

            // Degenerate bounds and negative z fail hit_test.
            assert!(
                DefaultRectVisual
                    .hit_test(
                        Bounds::xy(0.0, 50.0),
                        MouseRay::from_screen([0.0, 0.0]),
                        ctx
                    )
                    .is_none()
            );
            assert!(
                DefaultRectVisual
                    .hit_test(
                        Bounds::new(100.0, 50.0, -1.0),
                        MouseRay::from_screen([10.0, 10.0]),
                        ctx
                    )
                    .is_none()
            );
            assert!(
                DefaultRectVisual
                    .hit_test(
                        Bounds::xy(f32::NAN, 50.0),
                        MouseRay::from_screen([10.0, 10.0]),
                        ctx
                    )
                    .is_none()
            );

            // Parallel ray without XY intersection fails hit_test.
            let parallel = MouseRay::new(Point3::new(10.0, 10.0, 0.0), Vector3::x());
            assert!(DefaultRectVisual.hit_test(bounds, parallel, ctx).is_none());

            // Clip mask exists iff bounds have positive XY.
            assert!(DefaultRectVisual.clip_mask(bounds, ctx).is_some());
            assert!(
                DefaultRectVisual
                    .clip_mask(Bounds::xy(0.0, 50.0), ctx)
                    .is_none()
            );
        });
    }

    #[test]
    fn tuple_visual_layers_paint_unions_hits_and_prefers_first_clip_mask() {
        run_with_context(|ctx| {
            let bounds = Bounds::xy(40.0, 20.0);
            let first = TagVisual {
                color: Color::BLACK,
                opacity: 0.25,
                scale_mask: 0.5,
            };
            let second = TagVisual {
                color: Color::WHITE,
                opacity: 0.75,
                scale_mask: 1.0,
            };

            let pair = (first.clone(), second.clone());
            let mut draw = Draw::default();
            pair.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
            assert_eq!(draw.color.len(), 2);
            assert_eq!(draw.color[0].opacity, 0.25);
            assert_eq!(draw.color[1].opacity, 0.75);

            // Primary clip mask comes from A (`scale_mask = 0.5`).
            let mask = pair
                .clip_mask(bounds, ctx)
                .expect("tuple with non-empty A produces A's mask");
            assert_eq!(
                mask.transform,
                Matrix4::new_nonuniform_scaling(&Vector3::new(20.0, 10.0, 1.0))
            );

            // Fallback to B when A produces None.
            let fallback_pair = (EmptyVisual, second);
            assert!(
                fallback_pair
                    .hit_test(bounds, MouseRay::from_screen([5.0, 5.0]), ctx)
                    .is_some()
            );
            let fallback_mask = fallback_pair
                .clip_mask(bounds, ctx)
                .expect("falls back to B's clip mask");
            assert_eq!(
                fallback_mask.transform,
                Matrix4::new_nonuniform_scaling(&Vector3::new(40.0, 20.0, 1.0))
            );
        });
    }
}
