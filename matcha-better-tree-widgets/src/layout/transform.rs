//! Single-child 2D affine transform wrapper (`Transform`).
//!
//! Measurement passes through to the child. During `layout`, the transform
//! places the child at the same `bounds` with a pivot-centered affine matrix:
//! `T(pivot + translate) * R_z(rotate) * S(sx, sy, 1.0) * T(-pivot)`.
//! No raw tuples appear in the public API.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{Alignment, sanitize_bounds, sanitize_finite, sanitize_measured};

/// Applies a layout-neutral 2D translation, scale, and rotation around an [`Alignment`] pivot.
///
/// Non-finite inputs are sanitized (`translate` and `rotate` fall back to `0.0`; `scale` falls
/// back to `1.0`). Defaults to identity transform with `Alignment::CENTER` origin.
#[derive(Debug, Clone, PartialEq)]
pub struct Transform<V: View> {
    translate: [f32; 2],
    scale: [f32; 2],
    rotate: f32,
    origin: Alignment,
    key: Option<u64>,
    label: Option<String>,
    child: V,
}

impl<V: View> Transform<V> {
    /// Creates an identity `Transform` wrapper with `Alignment::CENTER` pivot.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            translate: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotate: 0.0,
            origin: Alignment::CENTER,
            key: None,
            label: None,
            child,
        }
    }

    /// Sets the post-rotation/scale XY translation in logical pixels.
    #[must_use]
    pub fn translate(mut self, x: f32, y: f32) -> Self {
        self.translate = [sanitize_finite(x, 0.0), sanitize_finite(y, 0.0)];
        self
    }

    /// Sets the XY scale factors around the pivot (non-finite inputs fall back to `1.0`).
    #[must_use]
    pub fn scale(mut self, sx: f32, sy: f32) -> Self {
        self.scale = [sanitize_finite(sx, 1.0), sanitize_finite(sy, 1.0)];
        self
    }

    /// Sets the clockwise rotation around the Z axis in radians (Y-down screen coordinates).
    #[must_use]
    pub fn rotate(mut self, radians: f32) -> Self {
        self.rotate = sanitize_finite(radians, 0.0);
        self
    }

    /// Sets the pivot origin as an [`Alignment`] relative to the widget's bounds.
    #[must_use]
    pub fn origin(mut self, origin: Alignment) -> Self {
        self.origin = origin;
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
}

impl<V: View> View for Transform<V> {
    type W = TransformWidget<V>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let dirty = if widget.translate != self.translate
                || widget.scale != self.scale
                || widget.rotate != self.rotate
                || widget.origin != self.origin
            {
                widget.translate = self.translate;
                widget.scale = self.scale;
                widget.rotate = self.rotate;
                widget.origin = self.origin;
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            (widget, dirty)
        } else {
            (
                Box::new(TransformWidget::<V> {
                    translate: self.translate,
                    scale: self.scale,
                    rotate: self.rotate,
                    origin: self.origin,
                    _marker: std::marker::PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

pub struct TransformWidget<V: View> {
    translate: [f32; 2],
    scale: [f32; 2],
    rotate: f32,
    origin: Alignment,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for TransformWidget<V> {
    type V = Transform<V>;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut active_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(constraints, ctx);
            if active_m.is_none() {
                active_m = Some(m);
            }
        });
        let raw = active_m.unwrap_or_default();
        sanitize_measured(raw.min, raw.preferred, raw.max)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe_bounds = sanitize_bounds(bounds);
        let px = self.origin.x.value() * safe_bounds.x;
        let py = self.origin.y.value() * safe_bounds.y;
        let affine = Matrix4::new_translation(&Vector3::new(
            px + self.translate[0],
            py + self.translate[1],
            0.0,
        )) * Matrix4::from_axis_angle(&Vector3::z_axis(), self.rotate)
            * Matrix4::new_nonuniform_scaling(&Vector3::new(self.scale[0], self.scale[1], 1.0))
            * Matrix4::new_translation(&Vector3::new(-px, -py, 0.0));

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

impl<V: View> WidgetRender for TransformWidget<V> {}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::widget::Draw;
    use matcha_better_tree::widget::Paint;
    use nalgebra::Point3;
    use render_interface::{MeshDescriptor, MeshSource, TextureDescriptor, TextureSource};
    use std::f32::consts::FRAC_PI_2;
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
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                widget.reported = self.reported;
                widget.state = Arc::clone(&self.state);
                (widget, Dirty::empty())
            } else {
                (Box::new(self.clone()), Dirty::empty())
            }
        }
    }

    impl Widget for ProbeLeaf {
        type V = Self;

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
    }

    impl WidgetInput for ProbeLeaf {}

    impl WidgetRender for ProbeLeaf {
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
        type W = MeasureDriverWidget<V>;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let (widget, dirty) = if let Some(mut widget) = widget {
                widget.constraints = self.constraints;
                (widget, Dirty::LAYOUT)
            } else {
                (
                    Box::new(MeasureDriverWidget::<V> {
                        constraints: self.constraints,
                        state: Arc::clone(&self.state),
                        _marker: std::marker::PhantomData,
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.child));
            (widget, dirty)
        }
    }

    struct MeasureDriverWidget<V: View> {
        constraints: Constraints,
        state: Arc<Mutex<ProbeState>>,
        _marker: std::marker::PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureDriverWidget<V> {
        type V = MeasureDriver<V>;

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
    }

    impl<V: View> WidgetInput for MeasureDriverWidget<V> {}

    impl<V: View> WidgetRender for MeasureDriverWidget<V> {}

    fn assert_point_close(actual: Point3<f32>, expected: Point3<f32>) {
        assert!(
            (actual.x - expected.x).abs() < 1e-4
                && (actual.y - expected.y).abs() < 1e-4
                && (actual.z - expected.z).abs() < 1e-4,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn transform_measure_is_passthrough_and_pivot_affine_composes_correctly() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(40.0, 30.0, 4.0),
            Bounds::new(Constraints::UNBOUNDED, 80.0, 9.0),
        );
        let t = Transform::new(ProbeLeaf {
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
        let driver = MeasureDriver {
            constraints: incoming,
            state: Arc::clone(&state),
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
        let leaf = ProbeLeaf {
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
        let driver = MeasureDriver {
            constraints: Constraints::new([0.0, 100.0], [0.0, 100.0], [0.0, 10.0]),
            state: Arc::clone(&state),
            child: Transform::new(ProbeLeaf {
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
