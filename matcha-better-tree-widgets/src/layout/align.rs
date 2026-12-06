//! Single-child 2D XY alignment wrapper (`Align`).
//!
//! `AlignWidget` is hidden behind `View::build -> impl Widget<V = Self>` so retained widget
//! state stays encapsulated. During `measure`, `Align` loosens XY minimum constraints to let
//! the child report its natural size, prefers finite incoming XY maximums (or the child's
//! preferred size when unbounded), and reports `UNBOUNDED` max on XY while preserving Z.
//! During `layout`, it measures the child against `[0, bounds]` (including Z) and positions
//! the child's preferred bounds via [`Alignment::offset`]. No raw tuples appear in the public API.

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{Alignment, loosen_xy, sanitize_bounds, sanitize_limit, sanitize_measured};

/// Positions a single child within its own bounds according to an XY [`Alignment`].
#[derive(Debug, Clone, PartialEq)]
pub struct Align<V: View> {
    alignment: Alignment,
    key: Option<u64>,
    label: Option<String>,
    child: V,
}

impl<V: View> Align<V> {
    /// Creates an `Align` wrapper with the given [`Alignment`].
    #[must_use]
    pub fn new(alignment: Alignment, child: V) -> Self {
        Self {
            alignment,
            key: None,
            label: None,
            child,
        }
    }

    /// Creates an `Align` wrapper centered on both XY axes (`Alignment::CENTER`).
    #[must_use]
    pub fn center(child: V) -> Self {
        Self::new(Alignment::CENTER, child)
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

impl<V: View> View for Align<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        AlignWidget::<V> {
            alignment: self.alignment,
            _marker: std::marker::PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct AlignWidget<V: View> {
    alignment: Alignment,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for AlignWidget<V> {
    type V = Align<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.alignment != view.alignment {
            self.alignment = view.alignment;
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
        let child_constraints = loosen_xy(constraints);
        let mut active_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if active_m.is_none() {
                active_m = Some(m);
            }
        });
        let raw = active_m.unwrap_or_default();
        let child_m = sanitize_measured(raw.min, raw.preferred, raw.max);

        let max_x = sanitize_limit(constraints.max_x());
        let max_y = sanitize_limit(constraints.max_y());
        let pref_x = if max_x.is_finite() {
            max_x.max(child_m.min.x)
        } else {
            child_m.preferred.x
        };
        let pref_y = if max_y.is_finite() {
            max_y.max(child_m.min.y)
        } else {
            child_m.preferred.y
        };

        sanitize_measured(
            child_m.min,
            Bounds::new(pref_x, pref_y, child_m.preferred.z),
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, child_m.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe_bounds = sanitize_bounds(bounds);
        let child_constraints = Constraints::from_max_bounds(safe_bounds);
        children.for_each(|_, mut child| {
            let raw = child.measure(child_constraints, ctx);
            let child_m = sanitize_measured(raw.min, raw.preferred, raw.max);
            let [ox, oy] = self.alignment.offset(safe_bounds, child_m.preferred);
            child.layout(
                Position {
                    bounds: child_m.preferred,
                    affine: Matrix4::new_translation(&Vector3::new(ox, oy, 0.0)),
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
    fn align_loosens_measure_prefers_finite_max_and_centers_child() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(40.0, 20.0, 3.0),
            Bounds::new(80.0, 60.0, 5.0),
        );
        let align = Align::center(ProbeLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        })
        .key(3)
        .label("center");
        assert_eq!(View::key(&align), Some(3));
        assert_eq!(View::label(&align), Some("center"));

        let driver = MeasureDriver {
            constraints: Constraints::new([50.0, 100.0], [30.0, 80.0], [2.0, 9.0]),
            state: Arc::clone(&state),
            child: align,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(100.0, 80.0, 7.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

        let guard = state.lock().expect("probe lock");
        // First measure comes from MeasureDriver with loosened incoming constraints;
        // second measure comes from Align::layout with from_max_bounds(100, 80, 7).
        assert_eq!(
            guard.measured_constraints,
            vec![
                Constraints::new([0.0, 100.0], [0.0, 80.0], [2.0, 9.0]),
                Constraints::from_max_bounds(Bounds::new(100.0, 80.0, 7.0)),
            ]
        );
        let m = guard.parent_measured[0];
        assert_eq!(m.min, child_m.min);
        assert_eq!(m.preferred, Bounds::new(100.0, 80.0, 3.0));
        assert_eq!(
            m.max,
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 5.0)
        );
        assert_eq!(guard.layout_bounds, vec![child_m.preferred]);
        assert_eq!(
            scene.phases[0].objects[0].transform,
            Matrix4::new_translation(&Vector3::new(30.0, 30.0, 0.0))
        );
    }

    #[test]
    fn align_unbounded_shrink_wraps_preferred_and_updates_alignment() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 10.0, 0.0),
            Bounds::new(40.0, 20.0, 2.0),
            Bounds::new(60.0, 30.0, 4.0),
        );
        let leaf = ProbeLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        };
        let driver = MeasureDriver {
            constraints: Constraints::new(
                [0.0, Constraints::UNBOUNDED],
                [0.0, Constraints::UNBOUNDED],
                [0.0, 4.0],
            ),
            state: Arc::clone(&state),
            child: Align::new(Alignment::BOTTOM_RIGHT, leaf.clone()),
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(100.0, 50.0, 4.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

        {
            let guard = state.lock().expect("probe lock");
            let m = guard.parent_measured[0];
            assert_eq!(m.preferred, Bounds::new(40.0, 20.0, 2.0));
            assert_eq!(
                scene.phases[0].objects[0].transform,
                Matrix4::new_translation(&Vector3::new(60.0, 30.0, 0.0))
            );
        }

        // Switching alignment triggers relayout to TOP_LEFT.
        let driver_tl = MeasureDriver {
            constraints: Constraints::unbounded(),
            state: Arc::clone(&state),
            child: Align::new(Alignment::TOP_LEFT, leaf),
        };
        tree.update(&driver_tl, env, &mut services);
        layout::layout(&mut tree, Bounds::new(100.0, 50.0, 4.0), env, &mut services);
        let scene2 = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(scene2.phases[0].objects[0].transform, Matrix4::identity());
    }

    #[test]
    fn align_sanitizes_malformed_child_measured_in_measure_and_layout() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let malformed = Measured {
            min: Bounds::new(f32::INFINITY, -10.0, f32::NAN),
            preferred: Bounds::new(f32::NAN, f32::INFINITY, -3.0),
            max: Bounds::new(-5.0, f32::NAN, f32::NEG_INFINITY),
        };
        let align = Align::center(ProbeLeaf {
            reported: malformed,
            state: Arc::clone(&state),
        });
        let driver = MeasureDriver {
            constraints: Constraints::new([0.0, 120.0], [0.0, 80.0], [0.0, 10.0]),
            state: Arc::clone(&state),
            child: align,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(120.0, 80.0, 4.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

        let guard = state.lock().expect("probe lock");
        let m = guard.parent_measured[0];
        // Malformed min/preferred/max sanitize to 0.0; finite incoming max (120, 80) wins over sanitized min (0, 0).
        assert_eq!(m.min, Bounds::new(0.0, 0.0, 0.0));
        assert_eq!(m.preferred, Bounds::new(120.0, 80.0, 0.0));
        assert_eq!(
            m.max,
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0)
        );
        // Layout passes sanitized preferred bounds (0, 0, 0) and centers them at (60, 40, 0).
        assert_eq!(guard.layout_bounds, vec![Bounds::new(0.0, 0.0, 0.0)]);
        assert_eq!(
            scene.phases[0].objects[0].transform,
            Matrix4::new_translation(&Vector3::new(60.0, 40.0, 0.0))
        );
    }
}
