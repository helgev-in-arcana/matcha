//! Single-child explicit sizing and min/max constraint wrapper (`SizedBox`).
//!
//! `SizedBoxWidget` is kept private behind `View::build -> impl Widget<V = Self>` so callers
//! construct declarative views without depending on retained widget state. Following the
//! non-clamping `Measured` contract, `Length::Px` and explicit `min_*`/`max_*` overrides
//! express the node's own sizing proposal without clamping to incoming parent `Constraints`,
//! while preserving incoming `constraints.z` and child Z bounds. No raw tuples appear in the
//! public API.

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget};
use nalgebra::Matrix4;

use super::empty::Empty;
use crate::metrics::{
    AxisMeasured, Length, sanitize_bounds, sanitize_limit, sanitize_measured,
    sanitize_non_negative,
};

fn sanitize_length(length: Length) -> Length {
    match length {
        Length::Fit => Length::Fit,
        Length::Px(v) => Length::px(v),
        Length::Fraction(r) => Length::fraction(r),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AxisSpec {
    length: Length,
    min: Option<f32>,
    max: Option<f32>,
}

impl AxisSpec {
    fn child_constraint(self, incoming: [f32; 2]) -> [f32; 2] {
        let [mut lo, mut hi] = self.length.child_constraint(incoming);
        if let Some(max_o) = self.max {
            hi = hi.min(max_o);
            lo = lo.min(hi);
        }
        if let Some(min_o) = self.min {
            lo = lo.max(min_o);
            hi = hi.max(lo);
        }
        hi = hi.max(lo);
        [lo, hi]
    }

    fn resolve(self, incoming: [f32; 2], child: AxisMeasured) -> AxisMeasured {
        let mut m = self.length.resolve(incoming, child);
        if let Some(min_o) = self.min {
            m.min = m.min.max(min_o);
            m.preferred = m.preferred.max(min_o);
            m.max = m.max.max(min_o);
        }
        if let Some(max_o) = self.max {
            // Explicit min_override wins over max_override when both are set.
            let effective_max = self.min.map_or(max_o, |min_o| max_o.max(min_o));
            m.max = m.max.min(effective_max);
            m.min = m.min.min(effective_max);
            m.preferred = m.preferred.min(m.max.max(m.min)).max(m.min);
        }
        AxisMeasured::sanitized(m.min, m.preferred, m.max)
    }
}

/// Constrains and sizes a single child via [`Length`] and optional min/max overrides.
///
/// Explicit `min_*` bounds are sanitized to finite non-negative logical pixels via
/// [`sanitize_non_negative`] (`NaN`, negative, and non-finite inputs become `0.0`).
/// Explicit `max_*` bounds are sanitized via [`sanitize_limit`], where finite non-negative
/// values set an upper cap, `NaN` and negative values become `0.0`, and
/// [`Constraints::UNBOUNDED`] (`+INFINITY`) clears the upper bound. When both `min` and `max`
/// are specified with `min > max`, `min` wins.
#[derive(Debug, Clone, PartialEq)]
pub struct SizedBox<V: View> {
    width: Length,
    height: Length,
    min_width: Option<f32>,
    max_width: Option<f32>,
    min_height: Option<f32>,
    max_height: Option<f32>,
    key: Option<u64>,
    label: Option<String>,
    child: V,
}

impl<V: View> SizedBox<V> {
    /// Creates a `SizedBox` wrapper with `Length::Fit` on both axes and no min/max overrides.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            width: Length::Fit,
            height: Length::Fit,
            min_width: None,
            max_width: None,
            min_height: None,
            max_height: None,
            key: None,
            label: None,
            child,
        }
    }

    /// Creates a `SizedBox` wrapper with fixed logical-pixel `width` and `height`.
    #[must_use]
    pub fn fixed(width: f32, height: f32, child: V) -> Self {
        Self::new(child)
            .width(Length::px(width))
            .height(Length::px(height))
    }

    /// Creates a `SizedBox` wrapper expanding to `Length::FULL` on both axes.
    #[must_use]
    pub fn full(child: V) -> Self {
        Self::new(child).width(Length::FULL).height(Length::FULL)
    }

    /// Sets the width sizing directive.
    #[must_use]
    pub fn width(mut self, width: Length) -> Self {
        self.width = sanitize_length(width);
        self
    }

    /// Sets the height sizing directive.
    #[must_use]
    pub fn height(mut self, height: Length) -> Self {
        self.height = sanitize_length(height);
        self
    }

    /// Sets a finite non-negative minimum width override (sanitized via `sanitize_non_negative`).
    #[must_use]
    pub fn min_width(mut self, min_width: f32) -> Self {
        self.min_width = Some(sanitize_non_negative(min_width));
        self
    }

    /// Sets a maximum width override via [`sanitize_limit`].
    ///
    /// Passing [`Constraints::UNBOUNDED`] (`f32::INFINITY`) clears the upper width bound.
    #[must_use]
    pub fn max_width(mut self, max_width: f32) -> Self {
        let v = sanitize_limit(max_width);
        self.max_width = v.is_finite().then_some(v);
        self
    }

    /// Sets a finite non-negative minimum height override (sanitized via `sanitize_non_negative`).
    #[must_use]
    pub fn min_height(mut self, min_height: f32) -> Self {
        self.min_height = Some(sanitize_non_negative(min_height));
        self
    }

    /// Sets a maximum height override via [`sanitize_limit`].
    ///
    /// Passing [`Constraints::UNBOUNDED`] (`f32::INFINITY`) clears the upper height bound.
    #[must_use]
    pub fn max_height(mut self, max_height: f32) -> Self {
        let v = sanitize_limit(max_height);
        self.max_height = v.is_finite().then_some(v);
        self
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

    fn x_spec(&self) -> AxisSpec {
        AxisSpec {
            length: self.width,
            min: self.min_width,
            max: self.max_width,
        }
    }

    fn y_spec(&self) -> AxisSpec {
        AxisSpec {
            length: self.height,
            min: self.min_height,
            max: self.max_height,
        }
    }
}

impl SizedBox<Empty> {
    /// Creates an empty fixed-size spacer of `width` x `height` logical pixels.
    #[must_use]
    pub fn spacer(width: f32, height: f32) -> Self {
        Self::fixed(width, height, Empty::new())
    }
}

impl<V: View> View for SizedBox<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SizedBoxWidget::<V> {
            x_spec: self.x_spec(),
            y_spec: self.y_spec(),
            _marker: std::marker::PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct SizedBoxWidget<V: View> {
    x_spec: AxisSpec,
    y_spec: AxisSpec,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for SizedBoxWidget<V> {
    type V = SizedBox<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next_x = view.x_spec();
        let next_y = view.y_spec();
        if self.x_spec != next_x || self.y_spec != next_y {
            self.x_spec = next_x;
            self.y_spec = next_y;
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
        let child_constraints = Constraints::new(
            self.x_spec.child_constraint(constraints.x),
            self.y_spec.child_constraint(constraints.y),
            constraints.z,
        );
        let mut active_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if active_m.is_none() {
                active_m = Some(m);
            }
        });
        let child_m = active_m.unwrap_or_default();

        let x = self.x_spec.resolve(
            constraints.x,
            AxisMeasured::sanitized(child_m.min.x, child_m.preferred.x, child_m.max.x),
        );
        let y = self.y_spec.resolve(
            constraints.y,
            AxisMeasured::sanitized(child_m.min.y, child_m.preferred.y, child_m.max.y),
        );

        sanitize_measured(
            Bounds::new(x.min, y.min, child_m.min.z),
            Bounds::new(x.preferred, y.preferred, child_m.preferred.z),
            Bounds::new(x.max, y.max, child_m.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe_bounds = sanitize_bounds(bounds);
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: safe_bounds,
                    affine: Matrix4::identity(),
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
            let dirty = if self.reported != view.reported {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            self.reported = view.reported;
            self.state = Arc::clone(&view.state);
            dirty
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

    fn run_driver<V: View>(
        view: &MeasureDriver<V>,
        root_bounds: Bounds,
    ) -> (Measured, Vec<Constraints>, Vec<Bounds>, render_interface::Scene) {
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, root_bounds, env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        let guard = view.state.lock().expect("probe lock");
        let m = *guard.parent_measured.last().expect("measured recorded");
        (
            m,
            guard.measured_constraints.clone(),
            guard.layout_bounds.clone(),
            scene,
        )
    }

    #[test]
    fn fixed_and_spacer_non_clamping_and_z_preservation() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 2.0),
            Bounds::new(30.0, 40.0, 5.0),
            Bounds::new(50.0, 60.0, 9.0),
        );
        let sized = SizedBox::fixed(
            200.0,
            150.0,
            ProbeLeaf {
                reported: child_m,
                state: Arc::clone(&state),
            },
        )
        .key(11)
        .label("fixed-box");
        assert_eq!(View::key(&sized), Some(11));
        assert_eq!(View::label(&sized), Some("fixed-box"));

        let incoming = Constraints::new([0.0, 100.0], [0.0, 80.0], [1.0, 12.0]);
        let driver = MeasureDriver {
            constraints: incoming,
            state: Arc::clone(&state),
            child: sized,
        };
        let (measured, child_cs, child_bounds, scene) =
            run_driver(&driver, Bounds::new(200.0, 150.0, 7.0));

        assert_eq!(
            child_cs,
            vec![Constraints::new([200.0, 200.0], [150.0, 150.0], [1.0, 12.0])]
        );
        // Non-clamping: 200x150 is NOT clamped to incoming max 100x80; child Z preserved.
        assert_eq!(measured.min, Bounds::new(200.0, 150.0, 2.0));
        assert_eq!(measured.preferred, Bounds::new(200.0, 150.0, 5.0));
        assert_eq!(measured.max, Bounds::new(200.0, 150.0, 9.0));
        assert_eq!(child_bounds, vec![Bounds::new(200.0, 150.0, 7.0)]);
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert_eq!(scene.phases[0].objects[0].transform, Matrix4::identity());

        // Spacer compiles cleanly as SizedBox<Empty> and measures exact size.
        let spacer = SizedBox::spacer(24.0, 12.0);
        let spacer_state = Arc::new(Mutex::new(ProbeState::default()));
        let (spacer_m, _, _, spacer_scene) = run_driver(
            &MeasureDriver {
                constraints: Constraints::new([0.0, 10.0], [0.0, 10.0], [0.0, 0.0]),
                state: spacer_state,
                child: spacer,
            },
            Bounds::xy(24.0, 12.0),
        );
        assert_eq!(spacer_m, Measured::exact(Bounds::xy(24.0, 12.0)));
        assert!(spacer_scene.phases[0].objects.is_empty());
    }

    #[test]
    fn min_max_overrides_intersect_constraints_and_min_wins_over_max() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 30.0, 0.0),
            Bounds::new(40.0, 50.0, 0.0),
            Bounds::new(100.0, 120.0, 0.0),
        );
        // min_width(80) > max_width(60) -> min wins (80).
        // max_height(45) caps preferred(50)->45 and max(120)->45, keeping min(30).
        let sized = SizedBox::new(ProbeLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        })
        .min_width(80.0)
        .max_width(60.0)
        .max_height(45.0);

        let driver = MeasureDriver {
            constraints: Constraints::new([0.0, 200.0], [20.0, 200.0], [0.0, 0.0]),
            state: Arc::clone(&state),
            child: sized,
        };
        let (measured, child_cs, _, _) = run_driver(&driver, Bounds::xy(80.0, 45.0));

        assert_eq!(
            child_cs,
            vec![Constraints::new([80.0, 80.0], [20.0, 45.0], [0.0, 0.0])]
        );
        assert_eq!(measured.min, Bounds::xy(80.0, 30.0));
        assert_eq!(measured.preferred, Bounds::xy(80.0, 45.0));
        assert_eq!(measured.max, Bounds::xy(80.0, 45.0));
    }

    #[test]
    fn full_and_max_override_under_finite_and_unbounded_constraints() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::xy(30.0, 50.0),
            Bounds::xy(60.0, 70.0),
            Bounds::xy(90.0, 100.0),
        );

        let full_capped = SizedBox::full(ProbeLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        })
        .max_width(80.0)
        .max_height(40.0);

        // Finite incoming [0, 120] x [0, 120]
        let (m_fin, cs_fin, _, _) = run_driver(
            &MeasureDriver {
                constraints: Constraints::new([0.0, 120.0], [0.0, 120.0], [0.0, 0.0]),
                state: Arc::clone(&state),
                child: full_capped,
            },
            Bounds::xy(80.0, 40.0),
        );
        assert_eq!(
            cs_fin,
            vec![Constraints::new([0.0, 80.0], [0.0, 40.0], [0.0, 0.0])]
        );
        // X: FULL -> (30, 120, inf) then max_width(80) -> (30, 80, 80).
        // Y: FULL -> (50, 120, inf) then max_height(40) -> (40, 40, 40).
        assert_eq!(m_fin.min, Bounds::xy(30.0, 40.0));
        assert_eq!(m_fin.preferred, Bounds::xy(80.0, 40.0));
        assert_eq!(m_fin.max, Bounds::xy(80.0, 40.0));

        // Unbounded incoming + sanitized NaN/negative inputs
        let state2 = Arc::new(Mutex::new(ProbeState::default()));
        let sanitized_view = SizedBox::full(ProbeLeaf {
            reported: child_m,
            state: Arc::clone(&state2),
        })
        .min_width(-10.0)
        .min_height(f32::NAN);

        let (m_unb, _, _, _) = run_driver(
            &MeasureDriver {
                constraints: Constraints::unbounded(),
                state: state2,
                child: sanitized_view,
            },
            Bounds::xy(60.0, 70.0),
        );
        assert_eq!(m_unb.min, Bounds::xy(30.0, 50.0));
        assert_eq!(m_unb.preferred, Bounds::xy(60.0, 70.0));
        assert_eq!(
            m_unb.max,
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0)
        );
    }

    #[test]
    fn unbounded_max_overrides_leave_caps_unbounded_and_layout_sanitizes_bounds() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::xy(20.0, 30.0),
            Bounds::xy(60.0, 70.0),
            Bounds::xy(Constraints::UNBOUNDED, 140.0),
        );
        // Setting a finite cap and then clearing it with UNBOUNDED / INFINITY restores unboundedness.
        let view = SizedBox::new(ProbeLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        })
        .max_width(50.0)
        .max_width(Constraints::UNBOUNDED)
        .max_height(40.0)
        .max_height(f32::INFINITY);

        let (measured, child_cs, child_bounds, _) = run_driver(
            &MeasureDriver {
                constraints: Constraints::new(
                    [10.0, Constraints::UNBOUNDED],
                    [15.0, 200.0],
                    [0.0, 0.0],
                ),
                state: Arc::clone(&state),
                child: view,
            },
            Bounds::xy(60.0, 70.0),
        );

        assert_eq!(
            child_cs,
            vec![Constraints::new(
                [10.0, Constraints::UNBOUNDED],
                [15.0, 200.0],
                [0.0, 0.0],
            )]
        );
        assert_eq!(measured, child_m);
        assert_eq!(child_bounds, vec![Bounds::xy(60.0, 70.0)]);

        // Layout sanitizes negative/non-finite bounds before forwarding to the child.
        let malformed_state = Arc::new(Mutex::new(ProbeState::default()));
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        let boxed = SizedBox::new(ProbeLeaf {
            reported: child_m,
            state: Arc::clone(&malformed_state),
        });
        tree.update(&boxed, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(
            &mut tree,
            Bounds::new(-10.0, f32::NAN, f32::INFINITY),
            env,
            &mut services,
        );
        assert_eq!(
            malformed_state.lock().expect("probe lock").layout_bounds,
            vec![Bounds::new(0.0, 0.0, 0.0)]
        );
    }

    #[test]
    fn update_reports_layout_dirty_only_on_spec_change() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let leaf = ProbeLeaf {
            reported: Measured::exact(Bounds::xy(10.0, 10.0)),
            state: Arc::clone(&state),
        };
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let v1 = MeasureDriver {
            constraints: Constraints::new([0.0, 100.0], [0.0, 100.0], [0.0, 0.0]),
            state: Arc::clone(&state),
            child: SizedBox::fixed(20.0, 30.0, leaf.clone()),
        };
        tree.update(&v1, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        assert_eq!(state.lock().expect("lock").measured_constraints.len(), 1);

        // Same dimensions: SizedBox::update returns Dirty::empty() so leaf is not re-measured.
        let mut tree_s = Tree::new();
        let s1 = SizedBox::fixed(20.0, 30.0, leaf.clone());
        tree_s.update(&s1, env, &mut services);
        let _ = poll::poll(&mut tree_s, env, &mut services);
        layout::layout(&mut tree_s, Bounds::xy(100.0, 100.0), env, &mut services);
        let count_after_first = state.lock().expect("lock").measured_constraints.len();

        tree_s.update(&s1, env, &mut services);
        layout::layout(&mut tree_s, Bounds::xy(100.0, 100.0), env, &mut services);
        assert_eq!(
            state.lock().expect("lock").measured_constraints.len(),
            count_after_first
        );

        // Changing min_width marks SizedBox dirty with Dirty::LAYOUT and changes resolved measure.
        let s2 = SizedBox::fixed(20.0, 30.0, leaf).min_width(40.0);
        let mut tree_u = Tree::new();
        let d1 = MeasureDriver {
            constraints: Constraints::new([0.0, 100.0], [0.0, 100.0], [0.0, 0.0]),
            state: Arc::clone(&state),
            child: s1,
        };
        tree_u.update(&d1, env, &mut services);
        let _ = poll::poll(&mut tree_u, env, &mut services);
        layout::layout(&mut tree_u, Bounds::xy(100.0, 100.0), env, &mut services);
        let before = state.lock().expect("lock").parent_measured.len();

        let d2 = MeasureDriver {
            constraints: Constraints::new([0.0, 100.0], [0.0, 100.0], [0.0, 0.0]),
            state: Arc::clone(&state),
            child: s2,
        };
        tree_u.update(&d2, env, &mut services);
        layout::layout(&mut tree_u, Bounds::xy(100.0, 100.0), env, &mut services);
        let guard = state.lock().expect("lock");
        assert_eq!(guard.parent_measured.len(), before + 1);
        assert_eq!(
            guard.parent_measured[before],
            Measured::exact(Bounds::xy(40.0, 30.0))
        );
    }
}
