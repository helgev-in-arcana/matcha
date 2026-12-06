//! Procedural [`Visual`] and leaf [`View`] escape hatches (`CanvasVisual` and `Canvas`).
//!
//! When declarative shape or image primitives are not expressive enough, `CanvasVisual`
//! lets callers push custom [`Paint`](matcha_better_tree::widget::Paint) records directly
//! into a [`PaintSink`]. Callers choose between per-instance unique identity
//! ([`CanvasVisual::new`]) or an explicit cache revision ([`CanvasVisual::with_revision`])
//! so the retained tree can skip redundant re-renders when the revision is unchanged.

use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, MouseRay, View, Widget,
};

use super::resources::{has_positive_xy, next_visual_id};
use super::visual::{PaintSink, Visual};

type CanvasPainter =
    Arc<dyn Fn(Bounds, &mut Context<'_>, &mut PaintSink<'_>) + Send + Sync + 'static>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CanvasIdentity {
    Unique(u64),
    Revision(u64),
}

/// Low-level [`Visual`] escape hatch backed by a user-supplied paint callback.
///
/// Equality is determined by identity: instances created with [`Self::new`] carry a
/// fresh unique ID (clones compare equal, newly constructed instances compare unequal),
/// whereas instances created with [`Self::with_revision`] compare equal whenever their
/// revision numbers match.
#[derive(Clone)]
pub struct CanvasVisual {
    identity: CanvasIdentity,
    painter: CanvasPainter,
}

impl CanvasVisual {
    /// Creates a `CanvasVisual` with a fresh unique identity.
    ///
    /// Rebuilding a view with a new `CanvasVisual::new(...)` invalidates the retained
    /// draw cache; cloning an existing `CanvasVisual` preserves its identity.
    #[must_use]
    pub fn new(
        painter: impl Fn(Bounds, &mut Context<'_>, &mut PaintSink<'_>) + Send + Sync + 'static,
    ) -> Self {
        Self {
            identity: CanvasIdentity::Unique(next_visual_id()),
            painter: Arc::new(painter),
        }
    }

    /// Creates a `CanvasVisual` keyed by an explicit `revision`.
    ///
    /// While `revision` remains unchanged between updates, the retained widget treats
    /// the visual as equal and skips re-invoking `painter`.
    #[must_use]
    pub fn with_revision(
        revision: u64,
        painter: impl Fn(Bounds, &mut Context<'_>, &mut PaintSink<'_>) + Send + Sync + 'static,
    ) -> Self {
        Self {
            identity: CanvasIdentity::Revision(revision),
            painter: Arc::new(painter),
        }
    }
}

impl PartialEq for CanvasVisual {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
}

impl Eq for CanvasVisual {}

impl fmt::Debug for CanvasVisual {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CanvasVisual")
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

impl Visual for CanvasVisual {
    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
        if !has_positive_xy(bounds) {
            return;
        }
        (self.painter)(bounds, ctx, sink);
    }
}

/// Zero-child leaf view that delegates rendering to a [`CanvasVisual`].
///
/// Reports a flexible size range from `0` up to [`Constraints::UNBOUNDED`] on X/Y
/// (and `0` on Z), and uses [`HitPolicy::PASSTHROUGH`].
#[derive(Debug, Clone, PartialEq)]
pub struct Canvas {
    visual: CanvasVisual,
    key: Option<u64>,
    label: Option<String>,
}

impl Canvas {
    /// Creates a `Canvas` view with a fresh unique visual identity.
    #[must_use]
    pub fn new(
        painter: impl Fn(Bounds, &mut Context<'_>, &mut PaintSink<'_>) + Send + Sync + 'static,
    ) -> Self {
        Self::from_visual(CanvasVisual::new(painter))
    }

    /// Creates a `Canvas` view keyed by an explicit `revision`.
    #[must_use]
    pub fn with_revision(
        revision: u64,
        painter: impl Fn(Bounds, &mut Context<'_>, &mut PaintSink<'_>) + Send + Sync + 'static,
    ) -> Self {
        Self::from_visual(CanvasVisual::with_revision(revision, painter))
    }

    /// Wraps an existing [`CanvasVisual`] into a leaf `Canvas` view.
    #[must_use]
    pub fn from_visual(visual: CanvasVisual) -> Self {
        Self {
            visual,
            key: None,
            label: None,
        }
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl View for Canvas {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        CanvasWidget {
            visual: self.visual.clone(),
        }
    }
}

struct CanvasWidget {
    visual: CanvasVisual,
}

impl Widget for CanvasWidget {
    type V = Canvas;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.visual != view.visual {
            self.visual = view.visual.clone();
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.visual.hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        Measured::new(
            Bounds::xy(0.0, 0.0),
            Bounds::xy(0.0, 0.0),
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0),
        )
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        self.visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::color::Color;
    use crate::model::resources::solid_texture;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::tree::reconcile::DeclContext;
    use matcha_better_tree::widget::Paint;
    use nalgebra::{Matrix4, Vector3};
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn canvas_visual_identity_equality_and_debug() {
        let a = CanvasVisual::new(|_, _, _| {});
        let b = CanvasVisual::new(|_, _, _| {});
        assert_eq!(a, a.clone());
        assert_ne!(a, b);

        let r1 = CanvasVisual::with_revision(7, |_, _, _| {});
        let r1_dup = CanvasVisual::with_revision(7, |_, _, _| {});
        let r2 = CanvasVisual::with_revision(8, |_, _, _| {});
        assert_eq!(r1, r1_dup);
        assert_ne!(r1, r2);
        assert_ne!(a, r1);

        let dbg = format!("{r1:?}");
        assert!(dbg.contains("CanvasVisual"));
        assert!(dbg.contains("Revision(7)"));
    }

    #[test]
    fn canvas_skips_callback_on_zero_or_non_finite_bounds() {
        struct DirectPaintProbe {
            visual: CanvasVisual,
            bounds_list: Vec<Bounds>,
        }

        impl View for DirectPaintProbe {
            type ChildData = ();

            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                DirectPaintProbeWidget {
                    visual: self.visual.clone(),
                    bounds_list: self.bounds_list.clone(),
                }
            }
        }

        struct DirectPaintProbeWidget {
            visual: CanvasVisual,
            bounds_list: Vec<Bounds>,
        }

        impl Widget for DirectPaintProbeWidget {
            type V = DirectPaintProbe;

            fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
                self.visual = view.visual.clone();
                self.bounds_list = view.bounds_list.clone();
                Dirty::RENDER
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

            fn render(&self, _bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
                let mut draw = Draw::default();
                for &bounds in &self.bounds_list {
                    self.visual
                        .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
                }
                draw
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let visual = CanvasVisual::with_revision(1, move |_, _, _| {
            calls_ref.fetch_add(1, Ordering::Relaxed);
        });
        let canvas = Canvas::from_visual(visual.clone());

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&canvas, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);

        // Non-NaN invalid bounds go through the full layout + render pipeline.
        for invalid in [
            Bounds::xy(0.0, 0.0),
            Bounds::xy(0.0, 50.0),
            Bounds::xy(50.0, 0.0),
            Bounds::xy(-10.0, 50.0),
            Bounds::xy(f32::INFINITY, 50.0),
        ] {
            layout::layout(&mut tree, invalid, env, &mut services);
            let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
            assert!(scene.phases[0].objects.is_empty());
        }

        // NaN bounds are tested directly via CanvasVisual::paint (since Tree layout
        // checks `has_current_layout` with `==`, where `NaN != NaN`).
        let probe = DirectPaintProbe {
            visual,
            bounds_list: vec![
                Bounds::xy(f32::NAN, 50.0),
                Bounds::xy(50.0, f32::NAN),
                Bounds::xy(f32::NEG_INFINITY, 50.0),
            ],
        };
        let mut probe_tree = Tree::new();
        probe_tree.update(&probe, env, &mut services);
        let _ = poll::poll(&mut probe_tree, env, &mut services);
        layout::layout(&mut probe_tree, Bounds::xy(10.0, 10.0), env, &mut services);
        let scene = render::render(&mut probe_tree, env, &mut services).expect("probe render");
        assert!(scene.phases[0].objects.is_empty());

        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn canvas_revision_caching_skips_redraw_until_revision_changes() {
        let calls = Arc::new(AtomicUsize::new(0));
        let make_canvas = |rev: u64| {
            let calls_ref = Arc::clone(&calls);
            Canvas::with_revision(rev, move |bounds, ctx, sink| {
                calls_ref.fetch_add(1, Ordering::Relaxed);
                sink.push(Paint {
                    mesh: render_interface::unit_quad(),
                    texture: solid_texture(Color::WHITE, ctx),
                    transform: Matrix4::new_nonuniform_scaling(&Vector3::new(
                        bounds.x, bounds.y, 1.0,
                    )),
                    opacity: 1.0,
                    mask: None,
                    reads_backdrop: false,
                });
            })
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        tree.update(&make_canvas(1), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(80.0, 40.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render 1");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(scene.phases[0].objects.len(), 1);

        // Same revision: widget update returns Dirty::empty(), draw cache is reused.
        tree.update(&make_canvas(1), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render 2");
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Incremented revision: widget update returns Dirty::RENDER, callback runs again.
        tree.update(&make_canvas(2), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render 3");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn canvas_measures_zero_to_unbounded_and_preserves_metadata() {
        struct ProbeParent {
            measured: Arc<Mutex<Vec<Measured>>>,
            child: Canvas,
        }

        impl View for ProbeParent {
            type ChildData = ();

            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                ProbeParentWidget {
                    measured: Arc::clone(&self.measured),
                }
            }

            fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
                children.child(&self.child);
            }
        }

        struct ProbeParentWidget {
            measured: Arc<Mutex<Vec<Measured>>>,
        }

        impl Widget for ProbeParentWidget {
            type V = ProbeParent;

            fn update(&mut self, _: &Self::V, _: &mut Context<'_>) -> Dirty {
                Dirty::empty()
            }

            fn measure(
                &self,
                constraints: Constraints,
                mut children: MeasureChildren<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> Measured {
                let mut out = Measured::default();
                children.for_each(|_, mut child| {
                    out = child.measure(constraints, ctx);
                });
                out
            }

            fn layout(
                &mut self,
                bounds: Bounds,
                mut children: Children<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> LayoutEffect {
                children.for_each(|_, mut child| {
                    let m = child.measure(Constraints::from_max_bounds(bounds), ctx);
                    self.measured.lock().expect("lock").push(m);
                    child.layout(
                        Position {
                            bounds,
                            affine: Matrix4::identity(),
                        },
                        ctx,
                    );
                });
                LayoutEffect::Unchanged
            }

            fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
                Draw::default()
            }
        }

        let canvas = Canvas::new(|_, _, _| {}).key(99).label("custom-canvas");
        assert_eq!(View::key(&canvas), Some(99));
        assert_eq!(View::label(&canvas), Some("custom-canvas"));

        let measured = Arc::new(Mutex::new(Vec::new()));
        let parent = ProbeParent {
            measured: Arc::clone(&measured),
            child: canvas,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&parent, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 50.0), env, &mut services);

        assert_eq!(
            *measured.lock().expect("lock"),
            vec![Measured::new(
                Bounds::xy(0.0, 0.0),
                Bounds::xy(0.0, 0.0),
                Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0),
            )]
        );
    }
}
