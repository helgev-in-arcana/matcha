//! Single-child aspect-ratio layout container (`AspectRatio`) preserving `width / height == ratio`.
//!
//! During `measure`, `AspectRatio` derives a box
//! satisfying `width / height == ratio` from incoming constraints (or projects the child's
//! natural preferred size when both axes are unbounded), without inflating height under
//! `Flex::layout`'s finite re-measurement. During `layout`, it fits the largest matching box
//! inside `bounds` and centers the child.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{sanitize_bounds, sanitize_measured, sanitize_non_negative, sanitize_range};

const EPSILON: f32 = 1e-4;

#[inline]
#[must_use]
fn sanitize_ratio(ratio: f32) -> f32 {
    if ratio.is_finite() && ratio > 0.0 {
        ratio
    } else {
        1.0
    }
}

/// Computes the largest `(width, height)` fitting inside finite `max_w x max_h` with `width / height == ratio`.
#[must_use]
fn fit_box(max_w: f32, max_h: f32, ratio: f32) -> (f32, f32) {
    let max_w = sanitize_non_negative(max_w);
    let max_h = sanitize_non_negative(max_h);
    if max_w == 0.0 || max_h == 0.0 {
        return (0.0, 0.0);
    }

    let h_from_w = max_w / ratio;
    if h_from_w.is_finite() && h_from_w <= max_h {
        return (max_w, sanitize_non_negative(h_from_w));
    }

    let w_from_h = max_h * ratio;
    if w_from_h.is_finite() {
        return (sanitize_non_negative(w_from_h).min(max_w), max_h);
    }

    (0.0, 0.0)
}

/// Projects natural `(base_w, base_h)` onto the smallest enclosing box with `width / height == ratio`.
#[must_use]
fn project_enclosing(base_w: f32, base_h: f32, ratio: f32) -> (f32, f32) {
    let base_w = sanitize_non_negative(base_w);
    let base_h = sanitize_non_negative(base_h);
    let w_from_h = base_h * ratio;
    if w_from_h.is_finite() && w_from_h >= base_w {
        (sanitize_non_negative(w_from_h), base_h)
    } else {
        let h_from_w = base_w / ratio;
        if h_from_w.is_finite() {
            (base_w, sanitize_non_negative(h_from_w))
        } else {
            (0.0, 0.0)
        }
    }
}

/// Single-child layout wrapper constraining its child to a target `width / height` aspect ratio.
#[derive(Debug, Clone, PartialEq)]
pub struct AspectRatio<V: View> {
    ratio: f32,
    key: Option<u64>,
    label: Option<String>,
    child: V,
}

impl<V: View> AspectRatio<V> {
    /// Creates an [`AspectRatio`] wrapper preserving `width / height == ratio`.
    ///
    /// Non-finite or non-positive (`<= 0.0`) ratios fall back to `1.0`.
    #[must_use]
    pub fn new(ratio: f32, child: V) -> Self {
        Self {
            ratio: sanitize_ratio(ratio),
            key: None,
            label: None,
            child,
        }
    }

    /// Sets the target `width / height` ratio (non-finite or `<= 0.0` falls back to `1.0`).
    #[must_use]
    pub fn ratio(mut self, ratio: f32) -> Self {
        self.ratio = sanitize_ratio(ratio);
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

impl<V: View> View for AspectRatio<V> {
    type W = AspectRatioWidget<V>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let dirty = if widget.ratio != self.ratio {
                widget.ratio = self.ratio;
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            (widget, dirty)
        } else {
            (
                Box::new(AspectRatioWidget::<V> {
                    ratio: self.ratio,
                    _marker: std::marker::PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

pub struct AspectRatioWidget<V: View> {
    ratio: f32,
    _marker: std::marker::PhantomData<fn() -> V>,
}

fn measure_first_child(
    children: &mut MeasureChildren<'_, ()>,
    constraints: Constraints,
    ctx: &mut Context<'_>,
) -> Measured {
    let mut out = None;
    children.for_each(|_, mut child| {
        let m = child.measure(constraints, ctx);
        if out.is_none() {
            out = Some(m);
        }
    });
    let raw = out.unwrap_or_default();
    sanitize_measured(raw.min, raw.preferred, raw.max)
}

impl<V: View> Widget for AspectRatioWidget<V> {
    type V = AspectRatio<V>;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let [min_x, max_x] = sanitize_range(constraints.x);
        let [min_y, max_y] = sanitize_range(constraints.y);

        let (w, h, child_m) = match (max_x.is_finite(), max_y.is_finite()) {
            (true, true) => {
                let (w, h) = fit_box(max_x, max_y, self.ratio);
                let child_m = measure_first_child(
                    &mut children,
                    Constraints::new([w, w], [h, h], constraints.z),
                    ctx,
                );
                (w, h, child_m)
            }
            (true, false) => {
                let w = max_x;
                let h = sanitize_non_negative(w / self.ratio);
                let child_m = measure_first_child(
                    &mut children,
                    Constraints::new([w, w], [h, h], constraints.z),
                    ctx,
                );
                (w, h, child_m)
            }
            (false, true) => {
                let h = max_y;
                let w = sanitize_non_negative(h * self.ratio);
                let child_m = measure_first_child(
                    &mut children,
                    Constraints::new([w, w], [h, h], constraints.z),
                    ctx,
                );
                (w, h, child_m)
            }
            (false, false) => {
                let probe_m = measure_first_child(
                    &mut children,
                    Constraints::new(
                        [min_x, Constraints::UNBOUNDED],
                        [min_y, Constraints::UNBOUNDED],
                        constraints.z,
                    ),
                    ctx,
                );
                let (w, h) = project_enclosing(
                    probe_m.preferred.x.max(min_x),
                    probe_m.preferred.y.max(min_y),
                    self.ratio,
                );
                let final_m = if (w - probe_m.preferred.x).abs() > EPSILON
                    || (h - probe_m.preferred.y).abs() > EPSILON
                {
                    measure_first_child(
                        &mut children,
                        Constraints::new([w, w], [h, h], constraints.z),
                        ctx,
                    )
                } else {
                    probe_m
                };
                (w, h, final_m)
            }
        };

        sanitize_measured(
            Bounds::new(child_m.min.x.min(w), child_m.min.y.min(h), child_m.min.z),
            Bounds::new(w, h, child_m.preferred.z),
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, child_m.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe = sanitize_bounds(bounds);
        let (w, h) = fit_box(safe.x, safe.y, self.ratio);
        let ox = (safe.x - w) * 0.5;
        let oy = (safe.y - h) * 0.5;
        let child_constraints = Constraints::new([w, w], [h, h], [0.0, safe.z]);

        children.for_each(|_, mut child| {
            let raw = child.measure(child_constraints, ctx);
            let child_m = sanitize_measured(raw.min, raw.preferred, raw.max);
            child.layout(
                Position {
                    bounds: Bounds::new(w, h, child_m.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(ox, oy, 0.0)),
                },
                ctx,
            );
        });

        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for AspectRatioWidget<V> {}

impl<V: View> WidgetRender for AspectRatioWidget<V> {}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::context::Context;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
    use matcha_better_tree::widget::{
        Children, Dirty, Draw, LayoutEffect, MeasureChildren, Paint, TreeContext, View, Widget,
    };
    use nalgebra::Matrix4;
    use render_interface::{
        MeshDescriptor, MeshSource, TextureDescriptor, TextureExtent, TextureSource,
    };

    use super::*;
    use crate::function::ScrollView;
    use crate::layout::{Empty, column};
    use crate::metrics::CrossAlign;

    #[derive(Default)]
    struct ProbeState {
        measured_constraints: Vec<Constraints>,
        layout_bounds: Vec<Bounds>,
        parent_measured: Vec<Measured>,
    }

    #[derive(Clone)]
    struct ProbeLeaf {
        key: u64,
        reported: Measured,
        state: Arc<Mutex<ProbeState>>,
    }

    impl ProbeLeaf {
        fn new(key: u64, reported: Measured, state: Arc<Mutex<ProbeState>>) -> Self {
            Self {
                key,
                reported,
                state,
            }
        }
    }

    impl View for ProbeLeaf {
        type W = Self;
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                let changed = widget.reported != self.reported;
                widget.reported = self.reported;
                widget.state = Arc::clone(&self.state);
                let dirty = if changed {
                    Dirty::LAYOUT
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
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
            let tag = u32::try_from(self.key).expect("small test key").max(1);
            let mut draw = Draw::default();
            draw.color.push(Paint {
                mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
                texture: TextureSource::new(
                    TextureDescriptor::fixed([tag, 1], wgpu::TextureFormat::Rgba8Unorm),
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

    struct MeasureDriverWidget<V: View> {
        constraints: Constraints,
        state: Arc<Mutex<ProbeState>>,
        _marker: std::marker::PhantomData<fn() -> V>,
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
                widget.state = Arc::clone(&self.state);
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

    fn run_layout_and_render(view: &impl View, bounds: Bounds) -> render_interface::Scene {
        let mut ui = StandaloneUi::new();
        let env = FrameEnv::default().with_viewport_size([bounds.x, bounds.y]);
        ui.update(view, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        ui.render(env).expect("render succeeds")
    }

    fn object_xy(scene: &render_interface::Scene, index: usize) -> (f32, f32, u64) {
        let obj = &scene.phases[0].objects[index];
        let TextureExtent::Fixed([tag, _]) = scene
            .resources
            .texture(obj.texture)
            .expect("texture registered in scene")
            .descriptor()
            .size
        else {
            panic!("expected fixed texture extent");
        };
        (obj.transform[(0, 3)], obj.transform[(1, 3)], u64::from(tag))
    }

    #[test]
    fn sanitizes_invalid_ratios_and_preserves_key_label() {
        for bad in [0.0, -2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let ar = AspectRatio::new(bad, Empty::new());
            assert_eq!(ar, AspectRatio::new(1.0, Empty::new()));
        }
        let ar = AspectRatio::new(1.0, Empty::new())
            .ratio(16.0 / 9.0)
            .key(42)
            .label("preview");
        assert_eq!(View::key(&ar), Some(42));
        assert_eq!(View::label(&ar), Some("preview"));
    }

    #[test]
    fn finite_width_unbounded_height_and_unbounded_width_finite_height() {
        let z_reported = Measured::new(
            Bounds::new(0.0, 0.0, 1.0),
            Bounds::new(0.0, 0.0, 3.0),
            Bounds::new(0.0, 0.0, 5.0),
        );

        // Finite width 320, unbounded height, ratio 16:9 -> 320 x 180.
        let state_w = Arc::new(Mutex::new(ProbeState::default()));
        let driver_w = MeasureDriver {
            constraints: Constraints::new(
                [0.0, 320.0],
                [0.0, Constraints::UNBOUNDED],
                [0.0, 10.0],
            ),
            state: Arc::clone(&state_w),
            child: AspectRatio::new(16.0 / 9.0, ProbeLeaf::new(1, z_reported, Arc::clone(&state_w))),
        };
        let _ = run_layout_and_render(&driver_w, Bounds::new(320.0, 180.0, 10.0));
        {
            let guard = state_w.lock().expect("lock");
            let m_w = guard.parent_measured[0];
            assert!((m_w.preferred.x - 320.0).abs() < 1e-3);
            assert!((m_w.preferred.y - 180.0).abs() < 1e-3);
            assert_eq!(m_w.preferred.z, 3.0);
            assert!((guard.measured_constraints[0].x[0] - 320.0).abs() < 1e-3);
            assert!((guard.measured_constraints[0].y[0] - 180.0).abs() < 1e-3);
            assert_eq!(guard.measured_constraints[0].z, [0.0, 10.0]);
        }

        // Unbounded width, finite height 180, ratio 16:9 -> 320 x 180.
        let state_h = Arc::new(Mutex::new(ProbeState::default()));
        let driver_h = MeasureDriver {
            constraints: Constraints::new(
                [0.0, Constraints::UNBOUNDED],
                [0.0, 180.0],
                [0.0, 10.0],
            ),
            state: Arc::clone(&state_h),
            child: AspectRatio::new(16.0 / 9.0, ProbeLeaf::new(2, z_reported, Arc::clone(&state_h))),
        };
        let _ = run_layout_and_render(&driver_h, Bounds::new(320.0, 180.0, 10.0));
        let m_h = state_h.lock().expect("lock").parent_measured[0];
        assert!((m_h.preferred.x - 320.0).abs() < 1e-3);
        assert!((m_h.preferred.y - 180.0).abs() < 1e-3);
        assert_eq!(m_h.preferred.z, 3.0);
    }

    #[test]
    fn tight_bounds_fits_largest_ratio_box_and_centers_child() {
        // 320 x 200 container with 16:9 ratio -> 320 x 180 centered at (0, 10).
        let state_a = Arc::new(Mutex::new(ProbeState::default()));
        let driver_a = MeasureDriver {
            constraints: Constraints::new([320.0, 320.0], [200.0, 200.0], [0.0, 0.0]),
            state: Arc::clone(&state_a),
            child: AspectRatio::new(
                16.0 / 9.0,
                ProbeLeaf::new(1, Measured::default(), Arc::clone(&state_a)),
            ),
        };
        let scene_a = run_layout_and_render(&driver_a, Bounds::xy(320.0, 200.0));
        {
            let guard = state_a.lock().expect("lock");
            assert!((guard.parent_measured[0].preferred.x - 320.0).abs() < 1e-3);
            assert!((guard.parent_measured[0].preferred.y - 180.0).abs() < 1e-3);
            assert!((guard.layout_bounds[0].x - 320.0).abs() < 1e-3);
            assert!((guard.layout_bounds[0].y - 180.0).abs() < 1e-3);
        }
        let (x_a, y_a, _) = object_xy(&scene_a, 0);
        assert!((x_a - 0.0).abs() < 1e-3);
        assert!((y_a - 10.0).abs() < 1e-3);

        // 400 x 100 container with 2:1 ratio -> 200 x 100 centered at (100, 0).
        let state_b = Arc::new(Mutex::new(ProbeState::default()));
        let driver_b = MeasureDriver {
            constraints: Constraints::new([400.0, 400.0], [100.0, 100.0], [0.0, 0.0]),
            state: Arc::clone(&state_b),
            child: AspectRatio::new(
                2.0,
                ProbeLeaf::new(2, Measured::default(), Arc::clone(&state_b)),
            ),
        };
        let scene_b = run_layout_and_render(&driver_b, Bounds::xy(400.0, 100.0));
        {
            let guard = state_b.lock().expect("lock");
            assert!((guard.layout_bounds[0].x - 200.0).abs() < 1e-3);
            assert!((guard.layout_bounds[0].y - 100.0).abs() < 1e-3);
        }
        let (x_b, y_b, _) = object_xy(&scene_b, 0);
        assert!((x_b - 100.0).abs() < 1e-3);
        assert!((y_b - 0.0).abs() < 1e-3);
    }

    #[test]
    fn unbounded_both_axes_projects_child_preferred_onto_ratio() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let driver = MeasureDriver {
            constraints: Constraints::unbounded(),
            state: Arc::clone(&state),
            child: AspectRatio::new(
                2.0,
                ProbeLeaf::new(
                    1,
                    Measured::exact(Bounds::xy(100.0, 80.0)),
                    Arc::clone(&state),
                ),
            ),
        };
        // Child prefers 100x80; smallest enclosing 2:1 box is 160x80.
        let _ = run_layout_and_render(&driver, Bounds::xy(160.0, 80.0));
        let m = state.lock().expect("lock").parent_measured[0];
        assert!((m.preferred.x - 160.0).abs() < 1e-3);
        assert!((m.preferred.y - 80.0).abs() < 1e-3);
    }

    #[test]
    fn inside_column_under_scroll_view_does_not_explode_height() {
        let state_card1 = Arc::new(Mutex::new(ProbeState::default()));
        let state_card2 = Arc::new(Mutex::new(ProbeState::default()));
        let state_footer = Arc::new(Mutex::new(ProbeState::default()));

        // Viewport width = 320, viewport height = 250.
        // Card 1 (16:9): 320 x 180 at y = 0.
        // Card 2 (2:1):  320 x 160 at y = 180 + 10 = 190.
        // Footer (fixed 320 x 100): at y = 190 + 160 + 10 = 360.
        // Flex::layout re-measures all children with y = [0, 440], and neither
        // AspectRatio may explode to 440!
        let scroll = ScrollView::new(
            column()
                .cross_align(CrossAlign::Stretch)
                .gap(10.0)
                .child(AspectRatio::new(
                    16.0 / 9.0,
                    ProbeLeaf::new(1, Measured::default(), Arc::clone(&state_card1)),
                ))
                .child(AspectRatio::new(
                    2.0,
                    ProbeLeaf::new(2, Measured::default(), Arc::clone(&state_card2)),
                ))
                .child(ProbeLeaf::new(
                    3,
                    Measured::exact(Bounds::xy(320.0, 100.0)),
                    Arc::clone(&state_footer),
                )),
        );

        let scene = run_layout_and_render(&scroll, Bounds::xy(320.0, 250.0));

        let b1 = *state_card1.lock().expect("lock").layout_bounds.last().expect("card1 layout");
        let b2 = *state_card2.lock().expect("lock").layout_bounds.last().expect("card2 layout");
        assert!((b1.x - 320.0).abs() < 1e-3 && (b1.y - 180.0).abs() < 1e-3);
        assert!((b2.x - 320.0).abs() < 1e-3 && (b2.y - 160.0).abs() < 1e-3);

        let (x0, y0, t0) = object_xy(&scene, 0);
        let (x1, y1, t1) = object_xy(&scene, 1);
        let (x2, y2, t2) = object_xy(&scene, 2);
        assert_eq!((t0, t1, t2), (1, 2, 3));
        assert!((x0 - 0.0).abs() < 1e-3 && (y0 - 0.0).abs() < 1e-3);
        assert!((x1 - 0.0).abs() < 1e-3 && (y1 - 190.0).abs() < 1e-3);
        assert!((x2 - 0.0).abs() < 1e-3 && (y2 - 360.0).abs() < 1e-3);
    }

    #[test]
    fn update_marks_dirty_only_when_ratio_changes() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let leaf = ProbeLeaf::new(1, Measured::default(), Arc::clone(&state));
        let mut ui = StandaloneUi::new();
        let env = FrameEnv::default().with_viewport_size([200.0, 200.0]);

        let v1 = AspectRatio::new(2.0, leaf.clone());
        ui.update(&v1, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(200.0, 200.0), env);
        let layouts_after_v1 = state.lock().expect("lock").layout_bounds.len();
        assert_eq!(layouts_after_v1, 1);
        assert_eq!(state.lock().expect("lock").layout_bounds[0], Bounds::xy(200.0, 100.0));

        // Same ratio -> Dirty::empty(), no re-layout needed.
        ui.update(&v1, env);
        ui.layout(Bounds::xy(200.0, 200.0), env);
        assert_eq!(state.lock().expect("lock").layout_bounds.len(), layouts_after_v1);

        // Changed ratio -> Dirty::LAYOUT triggers new layout at 100 x 200.
        let v2 = AspectRatio::new(0.5, leaf);
        ui.update(&v2, env);
        ui.layout(Bounds::xy(200.0, 200.0), env);
        let guard = state.lock().expect("lock");
        assert_eq!(guard.layout_bounds.len(), layouts_after_v1 + 1);
        assert_eq!(guard.layout_bounds[layouts_after_v1], Bounds::xy(100.0, 200.0));
    }
}
