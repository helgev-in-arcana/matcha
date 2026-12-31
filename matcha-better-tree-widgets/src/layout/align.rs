//! Single-child alignment. On aligned axes the child measures with a zero
//! minimum and the wrapper prefers the available space if finite, or the
//! child's preferred extent otherwise. Z is opt-in.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    Alignment, AxisAlign, loosen_xy, sanitize_bounds, sanitize_limit, sanitize_measured,
};

/// Positions a single child with XY [`Alignment`] and optional [`Self::align_z`].
#[derive(Debug, Clone, PartialEq)]
pub struct Align<V: View> {
    alignment: Alignment,
    z: Option<AxisAlign>,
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
            z: None,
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

    /// Aligns the child in depth using the same sizing rules as X and Y.
    /// Omit this to preserve the child's depth proposal and place it at Z = 0.
    #[must_use]
    pub fn align_z(mut self, alignment: AxisAlign) -> Self {
        self.z = Some(alignment);
        self
    }

    view_builders!(key, label);
}

impl<V: View> View for Align<V> {
    type W = AlignWidget<V>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let next = AlignWidget::<V> {
            alignment: self.alignment,
            z: self.z,
            _marker: std::marker::PhantomData,
        };
        let result = super::apply_settings(widget, next, |w| (w.alignment, w.z));
        ctx.children(|children| children.child(&self.child));
        result
    }
}

pub struct AlignWidget<V: View> {
    alignment: Alignment,
    z: Option<AxisAlign>,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for AlignWidget<V> {
    type V = Align<V>;

    fn measure(
        &self,
        constraints: Constraints,
        children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut child_constraints = loosen_xy(constraints);
        if self.z.is_some() {
            child_constraints.z = [0., sanitize_limit(constraints.max_z())];
        }
        let raw = children.measure_passthrough(child_constraints, ctx);
        let child_m = sanitize_measured(raw.min, raw.preferred, raw.max);

        let preferred = |max: f32, min: f32, natural: f32| {
            if max.is_finite() {
                max.max(min)
            } else {
                natural
            }
        };
        let mut pref = child_m.preferred;
        pref.x = preferred(child_constraints.max_x(), child_m.min.x, pref.x);
        pref.y = preferred(child_constraints.max_y(), child_m.min.y, pref.y);
        let mut max = Bounds::new(
            Constraints::UNBOUNDED,
            Constraints::UNBOUNDED,
            child_m.max.z,
        );
        if self.z.is_some() {
            pref.z = preferred(child_constraints.max_z(), child_m.min.z, pref.z);
            max.z = Constraints::UNBOUNDED;
        }
        sanitize_measured(child_m.min, pref, max)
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
            let offset = self.alignment.offset_xyz(
                safe_bounds,
                child_m.preferred,
                self.z.unwrap_or_default(),
            );
            child.layout(
                Position {
                    bounds: child_m.preferred,
                    affine: Matrix4::new_translation(&Vector3::from(offset)),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for AlignWidget<V> {}

impl<V: View> WidgetRender for AlignWidget<V> {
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
    fn explicit_depth_alignment_expands_only_with_a_finite_depth_offer() {
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        let bounds = Bounds::new(40., 30., 20.);
        let leaf = FixedLeaf {
            reported: Measured::exact(Bounds::new(10., 10., 4.)),
            state: Arc::default(),
        };
        for (z, limit, preferred, offset) in [
            (AxisAlign::CENTER, 20., 20., 8.),
            (AxisAlign::END, Constraints::UNBOUNDED, 4., 16.),
        ] {
            let driver = MeasureProbe::new(
                Align::center(leaf.clone()).align_z(z),
                Constraints::new([0., 40.], [0., 30.], [6., limit]),
            );
            ui.update(&driver, env);
            let _ = ui.poll(env);
            ui.layout(bounds, env);
            let m = driver.measured();
            assert_eq!(
                [m.min.z, m.preferred.z, m.max.z],
                [4., preferred, Constraints::UNBOUNDED]
            );
            let scene = ui.render(env).unwrap();
            assert_eq!(
                scene.phases[0].objects[0].transform,
                Matrix4::new_translation(&Vector3::new(15., 10., offset))
            );
        }
        assert_eq!(
            leaf.state.lock().unwrap().measured_constraints[0].z,
            [0., 20.]
        );
    }

    #[test]
    fn align_loosens_measure_prefers_finite_max_and_centers_child() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(40.0, 20.0, 3.0),
            Bounds::new(80.0, 60.0, 5.0),
        );
        let align = Align::center(FixedLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        })
        .key(3)
        .label("center");
        assert_eq!(View::key(&align), Some(3));
        assert_eq!(View::label(&align), Some("center"));

        let driver = MeasureProbe {
            constraints: Constraints::new([50.0, 100.0], [30.0, 80.0], [2.0, 9.0]),
            observed: Arc::clone(&state),
            child: align,
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(100.0, 80.0, 7.0), env);
        let scene = ui.render(env).expect("render succeeds");

        let guard = state.lock().expect("probe lock");
        // First measure comes from MeasureProbe with loosened incoming constraints;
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
        let leaf = FixedLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        };
        let driver = MeasureProbe {
            constraints: Constraints::new(
                [0.0, Constraints::UNBOUNDED],
                [0.0, Constraints::UNBOUNDED],
                [0.0, 4.0],
            ),
            observed: Arc::clone(&state),
            child: Align::new(Alignment::BOTTOM_RIGHT, leaf.clone()),
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(100.0, 50.0, 4.0), env);
        let scene = ui.render(env).expect("render succeeds");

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
        let driver_tl = MeasureProbe {
            constraints: Constraints::unbounded(),
            observed: Arc::clone(&state),
            child: Align::new(Alignment::TOP_LEFT, leaf),
        };
        ui.update(&driver_tl, env);
        ui.layout(Bounds::new(100.0, 50.0, 4.0), env);
        let scene2 = ui.render(env).expect("render succeeds");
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
        let align = Align::center(FixedLeaf {
            reported: malformed,
            state: Arc::clone(&state),
        });
        let driver = MeasureProbe {
            constraints: Constraints::new([0.0, 120.0], [0.0, 80.0], [0.0, 10.0]),
            observed: Arc::clone(&state),
            child: align,
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(120.0, 80.0, 4.0), env);
        let scene = ui.render(env).expect("render succeeds");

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
