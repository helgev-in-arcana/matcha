//! Core [`Visual`] trait, write-only [`PaintSink`], and composable visual combinators.
//!
//! Separating pure visual description (`paint`, `hit_test`, `clip_mask`) from widget state
//! and tree reconciliation lets shapes, images, canvases, and layered tuple visuals plug
//! uniformly into `Surface`, `Clip`, and `Graphic` widgets.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::{Draw, Mask, MouseRay, Paint};

use super::resources;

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
    /// Appends paint commands covering `bounds` into `sink`.
    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>);

    /// Tests whether a local `ray` hits this visual's shape within `bounds`.
    ///
    /// Defaults to the inclusive axis-aligned rectangle `[0, bounds.x] x [0, bounds.y]`
    /// on the local XY plane when `bounds` has finite positive X/Y and `bounds.z >= 0.0`.
    #[must_use]
    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        resources::has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray.intersect_xy().is_some_and(|[x, y]| {
                (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y)
            })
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
    fn paint(&self, _bounds: Bounds, _ctx: &mut Context<'_>, _sink: &mut PaintSink<'_>) {}

    fn hit_test(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        false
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
    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
        self.0.paint(bounds, ctx, sink);
        self.1.paint(bounds, ctx, sink);
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.0.hit_test(bounds, ray, ctx) || self.1.hit_test(bounds, ray, ctx)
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
    use std::sync::Mutex;

    use matcha_better_tree::context::BuildContext;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Constraints, Measured};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{Children, Dirty, LayoutEffect, MeasureChildren, View, Widget};
    use nalgebra::{Matrix4, Point3, Vector3};

    use super::super::color::Color;

    fn run_with_context(f: impl FnOnce(&mut Context<'_>) + Send + Sync + 'static) {
        struct ProbeView<F>(Mutex<Option<F>>);
        struct ProbeWidget<F>(std::marker::PhantomData<fn() -> F>);

        impl<F: FnOnce(&mut Context<'_>) + Send + Sync + 'static> View for ProbeView<F> {
            type ChildData = ();

            fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                if let Some(callback) = self.0.lock().expect("probe lock").take() {
                    callback(ctx.context());
                }
                ProbeWidget(std::marker::PhantomData)
            }
        }

        impl<F: FnOnce(&mut Context<'_>) + Send + Sync + 'static> Widget for ProbeWidget<F> {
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

        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ran_clone = std::sync::Arc::clone(&ran);
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(
            &ProbeView(Mutex::new(Some(move |ctx: &mut Context<'_>| {
                ran_clone.store(true, std::sync::atomic::Ordering::Relaxed);
                f(ctx);
            }))),
            FrameEnv::default(),
            &mut services,
        );
        assert!(
            ran.load(std::sync::atomic::Ordering::Relaxed),
            "probe callback must execute"
        );
    }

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
            assert!(!EmptyVisual.hit_test(bounds, MouseRay::from_screen([10.0, 10.0]), ctx));
            assert!(EmptyVisual.clip_mask(bounds, ctx).is_none());
        });
    }

    #[test]
    fn default_visual_hit_test_and_clip_mask_handle_bounds_and_rays() {
        run_with_context(|ctx| {
            let bounds = Bounds::xy(100.0, 50.0);
            assert!(DefaultRectVisual.hit_test(bounds, MouseRay::from_screen([0.0, 0.0]), ctx));
            assert!(DefaultRectVisual.hit_test(bounds, MouseRay::from_screen([100.0, 50.0]), ctx));
            assert!(!DefaultRectVisual.hit_test(bounds, MouseRay::from_screen([100.1, 25.0]), ctx));
            assert!(!DefaultRectVisual.hit_test(bounds, MouseRay::from_screen([-0.1, 25.0]), ctx));

            // Degenerate bounds and negative z fail hit_test.
            assert!(!DefaultRectVisual.hit_test(
                Bounds::xy(0.0, 50.0),
                MouseRay::from_screen([0.0, 0.0]),
                ctx
            ));
            assert!(!DefaultRectVisual.hit_test(
                Bounds::new(100.0, 50.0, -1.0),
                MouseRay::from_screen([10.0, 10.0]),
                ctx
            ));
            assert!(!DefaultRectVisual.hit_test(
                Bounds::xy(f32::NAN, 50.0),
                MouseRay::from_screen([10.0, 10.0]),
                ctx
            ));

            // Parallel ray without XY intersection fails hit_test.
            let parallel = MouseRay {
                origin: Point3::new(10.0, 10.0, 0.0),
                direction: Vector3::x(),
            };
            assert!(!DefaultRectVisual.hit_test(bounds, parallel, ctx));

            // Clip mask exists iff bounds have positive XY.
            assert!(DefaultRectVisual.clip_mask(bounds, ctx).is_some());
            assert!(DefaultRectVisual.clip_mask(Bounds::xy(0.0, 50.0), ctx).is_none());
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
            assert!(fallback_pair.hit_test(bounds, MouseRay::from_screen([5.0, 5.0]), ctx));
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
