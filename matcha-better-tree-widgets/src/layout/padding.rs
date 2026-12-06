//! Single-child XY inset wrapper (`Padding`).
//!
//! `PaddingWidget` is hidden behind `View::build -> impl Widget<V = Self>` so callers work
//! strictly with declarative `Padding` views without touching retained node state. Measure
//! deflates incoming XY constraints and inflates the child's `Measured` (preserving
//! `Constraints::UNBOUNDED` and Z bounds), while layout places the child inside the deflated
//! bounds translated by `(left, top, 0.0)`. No raw tuples appear in the public API.

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::EdgeInsets;

/// Wraps a single child with XY [`EdgeInsets`], preserving Z constraints and child Z bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct Padding<V: View> {
    insets: EdgeInsets,
    key: Option<u64>,
    label: Option<String>,
    child: V,
}

impl<V: View> Padding<V> {
    /// Creates a `Padding` wrapper with the given [`EdgeInsets`].
    #[must_use]
    pub fn new(insets: EdgeInsets, child: V) -> Self {
        Self {
            insets,
            key: None,
            label: None,
            child,
        }
    }

    /// Creates a `Padding` wrapper with uniform inset `v` on all four sides.
    #[must_use]
    pub fn all(v: f32, child: V) -> Self {
        Self::new(EdgeInsets::all(v), child)
    }

    /// Creates a `Padding` wrapper with symmetric horizontal (`h`) and vertical (`v`) insets.
    #[must_use]
    pub fn symmetric(h: f32, v: f32, child: V) -> Self {
        Self::new(EdgeInsets::symmetric(h, v), child)
    }

    /// Creates a `Padding` wrapper with individual CSS-ordered insets (`top`, `right`, `bottom`, `left`).
    #[must_use]
    pub fn only(top: f32, right: f32, bottom: f32, left: f32, child: V) -> Self {
        Self::new(EdgeInsets::only(top, right, bottom, left), child)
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

impl<V: View> View for Padding<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        PaddingWidget::<V> {
            insets: self.insets,
            _marker: std::marker::PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct PaddingWidget<V: View> {
    insets: EdgeInsets,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for PaddingWidget<V> {
    type V = Padding<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.insets != view.insets {
            self.insets = view.insets;
            Dirty::LAYOUT
        } else {
            Dirty::empty()
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let inner_constraints = self.insets.deflate_constraints(constraints);
        let mut active_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(inner_constraints, ctx);
            if active_m.is_none() {
                active_m = Some(m);
            }
        });
        self.insets.inflate_measured(active_m.unwrap_or_default())
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let inner_bounds = self.insets.deflate_bounds(bounds);
        let affine =
            Matrix4::new_translation(&Vector3::new(self.insets.left(), self.insets.top(), 0.0));
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: inner_bounds,
                    affine,
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::Paint;
    use render_interface::{MeshDescriptor, MeshSource, TextureDescriptor, TextureSource};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct ProbeState {
        measured_constraints: Vec<Constraints>,
        layout_bounds: Vec<Bounds>,
        parent_measured: Vec<Measured>,
    }

    #[derive(Clone)]
    struct ProbeLeaf {
        reported: Measured,
        state: Arc<Mutex<ProbeState>>,
    }

    impl View for ProbeLeaf {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.clone()
        }
    }

    impl Widget for ProbeLeaf {
        type V = Self;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.reported = view.reported;
            self.state = Arc::clone(&view.state);
            Dirty::empty()
        }

        fn measure(
            &self,
            constraints: Constraints,
            _: MeasureChildren<'_, ()>,
            _: &mut Context<'_>,
        ) -> Measured {
            self.state
                .lock()
                .expect("probe lock")
                .measured_constraints
                .push(constraints);
            self.reported
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _: Children<'_, ()>,
            _: &mut Context<'_>,
        ) -> LayoutEffect {
            self.state
                .lock()
                .expect("probe lock")
                .layout_bounds
                .push(bounds);
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            let mut draw = Draw::default();
            draw.color.push(Paint {
                mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
                texture: TextureSource::new(
                    TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
                    |_| Ok(()),
                ),
                transform: Matrix4::identity(),
                opacity: 1.0,
                mask: None,
                reads_backdrop: false,
            });
            draw
        }
    }

    struct MeasureDriver<V: View> {
        constraints: Constraints,
        state: Arc<Mutex<ProbeState>>,
        child: V,
    }

    impl<V: View> View for MeasureDriver<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureDriverWidget::<V> {
                constraints: self.constraints,
                state: Arc::clone(&self.state),
                _marker: std::marker::PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureDriverWidget<V: View> {
        constraints: Constraints,
        state: Arc<Mutex<ProbeState>>,
        _marker: std::marker::PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureDriverWidget<V> {
        type V = MeasureDriver<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.constraints = view.constraints;
            Dirty::LAYOUT
        }

        fn measure(
            &self,
            _: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(self.constraints, ctx);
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
                let m = child.measure(self.constraints, ctx);
                self.state
                    .lock()
                    .expect("probe lock")
                    .parent_measured
                    .push(m);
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

    #[test]
    fn padding_deflates_constraints_inflates_measured_and_translates_child() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(30.0, 40.0, 2.0),
            Bounds::new(50.0, Constraints::UNBOUNDED, 3.0),
        );
        let pad = Padding::only(
            5.0,
            10.0,
            15.0,
            20.0,
            ProbeLeaf {
                reported: child_m,
                state: Arc::clone(&state),
            },
        )
        .key(9)
        .label("card-pad");
        assert_eq!(View::key(&pad), Some(9));
        assert_eq!(View::label(&pad), Some("card-pad"));

        let driver = MeasureDriver {
            constraints: Constraints::new(
                [40.0, 100.0],
                [10.0, Constraints::UNBOUNDED],
                [2.0, 8.0],
            ),
            state: Arc::clone(&state),
            child: pad,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(120.0, 80.0, 6.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

        let guard = state.lock().expect("probe lock");
        assert_eq!(
            guard.measured_constraints,
            vec![Constraints::new(
                [10.0, 70.0],
                [0.0, Constraints::UNBOUNDED],
                [2.0, 8.0],
            )]
        );
        let m = guard.parent_measured[0];
        assert_eq!(m.min, Bounds::new(40.0, 40.0, 1.0));
        assert_eq!(m.preferred, Bounds::new(60.0, 60.0, 2.0));
        assert_eq!(
            m.max,
            Bounds::new(80.0, Constraints::UNBOUNDED, 3.0)
        );
        assert_eq!(guard.layout_bounds, vec![Bounds::new(90.0, 60.0, 6.0)]);
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert_eq!(
            scene.phases[0].objects[0].transform,
            Matrix4::new_translation(&Vector3::new(20.0, 5.0, 0.0))
        );
    }

    #[test]
    fn padding_clamps_small_bounds_to_zero_and_updates_insets() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let leaf = ProbeLeaf {
            reported: Measured::exact(Bounds::xy(10.0, 10.0)),
            state: Arc::clone(&state),
        };
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let p1 = Padding::all(25.0, leaf.clone());
        tree.update(&p1, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(30.0, 40.0, 4.0), env, &mut services);
        assert_eq!(
            state.lock().expect("lock").layout_bounds,
            vec![Bounds::new(0.0, 0.0, 4.0)]
        );

        // Unchanged update does not re-run layout.
        tree.update(&p1, env, &mut services);
        layout::layout(&mut tree, Bounds::new(30.0, 40.0, 4.0), env, &mut services);
        assert_eq!(state.lock().expect("lock").layout_bounds.len(), 1);

        // Changed symmetric padding updates placement.
        let p2 = Padding::symmetric(5.0, 10.0, leaf);
        tree.update(&p2, env, &mut services);
        layout::layout(&mut tree, Bounds::new(30.0, 40.0, 4.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(
            state.lock().expect("lock").layout_bounds,
            vec![Bounds::new(0.0, 0.0, 4.0), Bounds::new(20.0, 20.0, 4.0)]
        );
        assert_eq!(
            scene.phases[0].objects[0].transform,
            Matrix4::new_translation(&Vector3::new(5.0, 10.0, 0.0))
        );
    }
}
