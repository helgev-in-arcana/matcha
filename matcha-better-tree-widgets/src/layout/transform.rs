//! Layout-neutral affine transform. Scale about the pivot, rotate around
//! X, Y, then Z, and finally translate, regardless of builder call order.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{Alignment, AxisAlign, sanitize_bounds, sanitize_finite, sanitize_measured};

#[derive(Debug, Clone, Copy, PartialEq)]
struct TransformSettings {
    translate: Vector3<f32>,
    scale: Vector3<f32>,
    rotate: Vector3<f32>,
    origin: Alignment,
    origin_z: AxisAlign,
}

/// Applies a layout-neutral XYZ translation, scale, and rotation around a bounds-relative pivot.
/// Rotations apply in X, Y, Z order, after scaling and before translation.
///
/// Non-finite inputs are sanitized (`translate` and `rotate` fall back to `0.0`; `scale` falls
/// back to `1.0`). Defaults to identity transform with `Alignment::CENTER` origin.
#[derive(Debug, Clone, PartialEq)]
pub struct Transform<V: View> {
    settings: TransformSettings,
    key: Option<u64>,
    label: Option<String>,
    child: V,
}

impl<V: View> Transform<V> {
    /// Creates an identity `Transform` wrapper with `Alignment::CENTER` pivot.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            settings: TransformSettings {
                translate: Vector3::zeros(),
                scale: Vector3::repeat(1.0),
                rotate: Vector3::zeros(),
                origin: Alignment::CENTER,
                origin_z: AxisAlign::START,
            },
            key: None,
            label: None,
            child,
        }
    }

    /// Sets the post-rotation/scale XY translation in logical pixels.
    #[must_use]
    pub fn translate(mut self, x: f32, y: f32) -> Self {
        self.settings.translate.x = sanitize_finite(x, 0.0);
        self.settings.translate.y = sanitize_finite(y, 0.0);
        self
    }

    /// Sets the XYZ translation in logical pixels. Positive Z moves away from the viewer
    /// in the default camera.
    #[must_use]
    pub fn translate_xyz(self, x: f32, y: f32, z: f32) -> Self {
        self.translate(x, y).translate_z(z)
    }

    /// Sets the Z translation without changing X or Y.
    #[must_use]
    pub fn translate_z(mut self, z: f32) -> Self {
        self.settings.translate.z = sanitize_finite(z, 0.0);
        self
    }

    /// Sets the XY scale factors around the pivot (non-finite inputs fall back to `1.0`).
    #[must_use]
    pub fn scale(mut self, sx: f32, sy: f32) -> Self {
        self.settings.scale.x = sanitize_finite(sx, 1.0);
        self.settings.scale.y = sanitize_finite(sy, 1.0);
        self
    }

    /// Sets all three scale factors around the pivot.
    #[must_use]
    pub fn scale_xyz(mut self, sx: f32, sy: f32, sz: f32) -> Self {
        self.settings.scale.z = sanitize_finite(sz, 1.0);
        self.scale(sx, sy)
    }

    /// Sets the X rotation in radians (positive Y rotates toward positive Z).
    #[must_use]
    pub fn rotate_x(mut self, radians: f32) -> Self {
        self.settings.rotate.x = sanitize_finite(radians, 0.0);
        self
    }

    /// Sets the Y rotation in radians (positive Z rotates toward positive X).
    #[must_use]
    pub fn rotate_y(mut self, radians: f32) -> Self {
        self.settings.rotate.y = sanitize_finite(radians, 0.0);
        self
    }

    /// Sets the clockwise rotation around the Z axis in radians (Y-down screen coordinates).
    #[must_use]
    pub fn rotate(mut self, radians: f32) -> Self {
        self.settings.rotate.z = sanitize_finite(radians, 0.0);
        self
    }

    /// Sets the pivot origin as an [`Alignment`] relative to the widget's bounds.
    #[must_use]
    pub fn origin(mut self, origin: Alignment) -> Self {
        self.settings.origin = origin;
        self
    }

    /// Sets the pivot along Z, from the front (default) to the back of the box.
    #[must_use]
    pub fn origin_z(mut self, origin: AxisAlign) -> Self {
        self.settings.origin_z = origin;
        self
    }

    view_builders!(key, label);
}

impl<V: View> View for Transform<V> {
    type W = TransformWidget<V>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let next = TransformWidget::<V> {
            settings: self.settings,
            _marker: std::marker::PhantomData,
        };
        let result = super::apply_settings(widget, next, |w| w.settings);
        ctx.children(|children| children.child(&self.child));
        result
    }
}

pub struct TransformWidget<V: View> {
    settings: TransformSettings,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for TransformWidget<V> {
    type V = Transform<V>;

    fn measure(
        &self,
        constraints: Constraints,
        children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let raw = children.measure_passthrough(constraints, ctx);
        sanitize_measured(raw.min, raw.preferred, raw.max)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe_bounds = sanitize_bounds(bounds);
        let s = self.settings;
        let pivot = Vector3::from(
            s.origin
                .offset_xyz(safe_bounds, Bounds::default(), s.origin_z),
        );
        let affine = Matrix4::new_translation(&(pivot + s.translate))
            * Matrix4::from_euler_angles(s.rotate.x, s.rotate.y, s.rotate.z)
            * Matrix4::new_nonuniform_scaling(&s.scale)
            * Matrix4::new_translation(&-pivot);

        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: safe_bounds,
                    affine,
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for TransformWidget<V> {}

impl<V: View> WidgetRender for TransformWidget<V> {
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
    use nalgebra::Point3;
    use std::f32::consts::FRAC_PI_2;
    use std::sync::{Arc, Mutex};

    fn assert_point_close(actual: Point3<f32>, expected: Point3<f32>) {
        assert!(
            (actual.x - expected.x).abs() < 1e-4
                && (actual.y - expected.y).abs() < 1e-4
                && (actual.z - expected.z).abs() < 1e-4,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn xyz_pivot_scale_and_rotation_order_survive_depth_only_updates() {
        let bounds = Bounds::new(20., 30., 40.);
        let view = Transform::new(FixedLeaf {
            reported: Measured::exact(bounds),
            state: Arc::default(),
        })
        .origin_z(AxisAlign::CENTER)
        .translate_xyz(1., 2., 3.)
        .scale_xyz(2., 3., 4.)
        .rotate_y(FRAC_PI_2)
        .rotate_x(FRAC_PI_2);
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        for z in [3., -9.] {
            ui.update(&view.clone().translate_z(z), env);
            let _ = ui.poll(env);
            ui.layout(bounds, env);
            let scene = ui.render(env).unwrap();
            let world = scene.phases[0].objects[0].transform;
            // Relative (1,2,3) scales to (2,6,12), then X and Y yield (6,-12,-2).
            assert_point_close(
                world.transform_point(&Point3::new(11., 17., 23.)),
                Point3::new(17., 5., 18. + z),
            );
        }
    }

    #[test]
    fn transform_measure_is_passthrough_and_pivot_affine_composes_correctly() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(40.0, 30.0, 4.0),
            Bounds::new(Constraints::UNBOUNDED, 80.0, 9.0),
        );
        let t = Transform::new(FixedLeaf {
            reported: child_m,
            state: Arc::clone(&state),
        })
        .translate(15.0, -5.0)
        .scale(2.0, 0.5)
        .rotate(FRAC_PI_2)
        .key(42)
        .label("spin");
        assert_eq!(View::key(&t), Some(42));
        assert_eq!(View::label(&t), Some("spin"));

        let incoming = Constraints::new([12.0, 120.0], [8.0, 90.0], [1.0, 10.0]);
        let driver = MeasureProbe {
            constraints: incoming,
            observed: Arc::clone(&state),
            child: t,
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        // Box is 100 x 60 x 5 -> default CENTER pivot = (50, 30).
        ui.layout(Bounds::new(100.0, 60.0, 5.0), env);
        let scene = ui.render(env).expect("render succeeds");

        let guard = state.lock().expect("probe lock");
        assert_eq!(guard.measured_constraints, vec![incoming]);
        assert_eq!(guard.parent_measured[0], child_m);
        assert_eq!(guard.layout_bounds, vec![Bounds::new(100.0, 60.0, 5.0)]);

        let world = scene.phases[0].objects[0].transform;
        // Pivot (50, 30, 5) maps to pivot + translate = (65, 25, 5).
        assert_point_close(
            world.transform_point(&Point3::new(50.0, 30.0, 5.0)),
            Point3::new(65.0, 25.0, 5.0),
        );
        // Top-left (0, 0, 2):
        //   rel = (-50, -30) -> scale(2, 0.5) = (-100, -15)
        //   -> rotate(+90 deg) = (15, -100)
        //   -> + (50 + 15, 30 - 5) = (80, -75, 2).
        assert_point_close(
            world.transform_point(&Point3::new(0.0, 0.0, 2.0)),
            Point3::new(80.0, -75.0, 2.0),
        );
    }

    #[test]
    fn transform_top_left_origin_sanitizes_non_finite_and_updates_dirty() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let leaf = FixedLeaf {
            reported: Measured::exact(Bounds::xy(20.0, 20.0)),
            state: Arc::clone(&state),
        };
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();

        let t1 = Transform::new(leaf.clone())
            .origin(Alignment::TOP_LEFT)
            .translate(f32::NAN, f32::INFINITY)
            .scale(f32::NEG_INFINITY, 3.0)
            .rotate(f32::NAN);

        ui.update(&t1, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(20.0, 20.0), env);
        let scene = ui.render(env).expect("render succeeds");
        assert_point_close(
            scene.phases[0].objects[0]
                .transform
                .transform_point(&Point3::new(4.0, 5.0, 0.0)),
            Point3::new(4.0, 15.0, 0.0),
        );

        // Unchanged transform keeps child layout cached and preserves Scene transform.
        ui.update(&t1, env);
        ui.layout(Bounds::xy(20.0, 20.0), env);
        assert_eq!(state.lock().expect("lock").layout_bounds.len(), 1);

        // Changing translation invalidates Transform's placement without re-running the
        // child's cached local layout (same bounds), updating the Scene transform.
        let t2 = Transform::new(leaf).translate(10.0, 20.0);
        ui.update(&t2, env);
        ui.layout(Bounds::xy(20.0, 20.0), env);
        let scene2 = ui.render(env).expect("render succeeds");
        assert_eq!(state.lock().expect("lock").layout_bounds.len(), 1);
        assert_point_close(
            scene2.phases[0].objects[0]
                .transform
                .transform_point(&Point3::new(0.0, 0.0, 0.0)),
            Point3::new(10.0, 20.0, 0.0),
        );
    }

    #[test]
    fn transform_sanitizes_malformed_child_measured_and_layout_bounds() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let malformed = Measured {
            min: Bounds::new(50.0, -5.0, f32::NAN),
            preferred: Bounds::new(20.0, f32::INFINITY, 3.0),
            max: Bounds::new(10.0, Constraints::UNBOUNDED, -1.0),
        };
        let driver = MeasureProbe {
            constraints: Constraints::new([0.0, 100.0], [0.0, 100.0], [0.0, 10.0]),
            observed: Arc::clone(&state),
            child: Transform::new(FixedLeaf {
                reported: malformed,
                state: Arc::clone(&state),
            })
            .translate(5.0, 10.0),
        };

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(&driver, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::new(-20.0, f32::NAN, f32::INFINITY), env);

        let guard = state.lock().expect("probe lock");
        let m = guard.parent_measured[0];
        assert_eq!(m.min, Bounds::new(50.0, 0.0, 0.0));
        assert_eq!(m.preferred, Bounds::new(50.0, 0.0, 3.0));
        assert_eq!(m.max, Bounds::new(50.0, Constraints::UNBOUNDED, 3.0));
        assert_eq!(guard.layout_bounds, vec![Bounds::new(0.0, 0.0, 0.0)]);
    }
}
