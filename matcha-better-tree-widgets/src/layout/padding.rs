//! Single-child inset wrapper. Opposite insets reduce the available size
//! on each axis. The child's origin shifts by (left, top, front).

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::EdgeInsets;

/// Wraps a single child with [`EdgeInsets`]. Set front and back via [`EdgeInsets::with_depth`].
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

    view_builders!(key, label);
}

impl<V: View> View for Padding<V> {
    type W = PaddingWidget<V>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let next = PaddingWidget::<V> {
            insets: self.insets,
            _marker: std::marker::PhantomData,
        };
        let result = super::apply_settings(widget, next, |w| w.insets);
        ctx.children(|children| children.child(&self.child));
        result
    }
}

pub struct PaddingWidget<V: View> {
    insets: EdgeInsets,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for PaddingWidget<V> {
    type V = Padding<V>;

    fn measure(
        &self,
        constraints: Constraints,
        children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        measure_padded(self.insets, constraints, children, ctx)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        layout_padded(self.insets, bounds, children, ctx)
    }
}

pub(crate) fn measure_padded(
    insets: EdgeInsets,
    constraints: Constraints,
    children: MeasureChildren<'_>,
    ctx: &mut Context<'_>,
) -> Measured {
    let inner = insets.deflate_constraints(constraints);
    insets.inflate_measured(children.measure_passthrough(inner, ctx))
}

pub(crate) fn layout_padded(
    insets: EdgeInsets,
    bounds: Bounds,
    mut children: Children<'_>,
    ctx: &mut Context<'_>,
) -> LayoutEffect {
    let position = Position {
        bounds: insets.deflate_bounds(bounds),
        affine: Matrix4::new_translation(&Vector3::new(
            insets.left(),
            insets.top(),
            insets.front(),
        )),
    };
    children.for_each(|_, mut child| child.layout(position, ctx));
    LayoutEffect::Unchanged
}

impl<V: View> WidgetInput for PaddingWidget<V> {}

impl<V: View> WidgetRender for PaddingWidget<V> {
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{FixedLeaf, MeasureProbe, ProbeState};
    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use std::sync::{Arc, Mutex};

    #[test]
    fn front_and_back_affect_measurement_but_only_front_moves_the_child() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let insets = EdgeInsets::all(2.).with_depth(3., 7.);
        let driver = MeasureProbe {
            constraints: Constraints::new([0., 24.], [0., 14.], [12., Constraints::UNBOUNDED]),
            observed: state.clone(),
            child: Padding::new(
                insets,
                FixedLeaf {
                    reported: Measured::exact(Bounds::new(20., 10., 4.)),
                    state: state.clone(),
                },
            ),
        };
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(24., 14., 8.), env);
        let scene = ui.render(env).unwrap();
        let log = state.lock().unwrap();
        assert_eq!(log.measured_constraints[0].z, [2., Constraints::UNBOUNDED]);
        assert_eq!(
            log.parent_measured[0],
            Measured::exact(Bounds::new(24., 14., 14.))
        );
        assert_eq!(log.layout_bounds[0], Bounds::xy(20., 10.));
        assert_eq!(
            scene.phases[0].objects[0].transform,
            Matrix4::new_translation(&Vector3::new(2., 2., 3.))
        );
        assert_eq!(insets.with_depth(-1., f32::NAN), EdgeInsets::all(2.));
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
            FixedLeaf {
                reported: child_m,
                state: Arc::clone(&state),
            },
        )
        .key(9)
        .label("card-pad");
        assert_eq!(View::key(&pad), Some(9));
        assert_eq!(View::label(&pad), Some("card-pad"));

        let driver = MeasureProbe {
            constraints: Constraints::new(
                [40.0, 100.0],
                [10.0, Constraints::UNBOUNDED],
                [2.0, 8.0],
            ),
            observed: Arc::clone(&state),
            child: pad,
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(120.0, 80.0, 6.0), env);
        let scene = ui.render(env).expect("render succeeds");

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
        let leaf = FixedLeaf {
            reported: Measured::exact(Bounds::xy(10.0, 10.0)),
            state: Arc::clone(&state),
        };
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();

        let p1 = Padding::all(25.0, leaf.clone());
        ui.update(&p1, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(30.0, 40.0, 4.0), env);
        assert_eq!(
            state.lock().expect("lock").layout_bounds,
            vec![Bounds::new(0.0, 0.0, 4.0)]
        );

        // Unchanged update does not re-run layout.
        ui.update(&p1, env);
        ui.layout(Bounds::new(30.0, 40.0, 4.0), env);
        assert_eq!(state.lock().expect("lock").layout_bounds.len(), 1);

        // Changed symmetric padding updates placement.
        let p2 = Padding::symmetric(5.0, 10.0, leaf);
        ui.update(&p2, env);
        ui.layout(Bounds::new(30.0, 40.0, 4.0), env);
        let scene = ui.render(env).expect("render succeeds");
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
