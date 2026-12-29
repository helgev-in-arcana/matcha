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

    view_builders!(key, label);
}

impl<V: View> View for AspectRatio<V> {
    type W = AspectRatioWidget<V>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let next = AspectRatioWidget::<V> {
            ratio: self.ratio,
            _marker: std::marker::PhantomData,
        };
        let result = super::apply_settings(widget, next, |w| w.ratio);
        ctx.children(|children| children.child(&self.child));
        result
    }
}

pub struct AspectRatioWidget<V: View> {
    ratio: f32,
    _marker: std::marker::PhantomData<fn() -> V>,
}

fn measure_content(
    children: &mut MeasureChildren<'_, ()>,
    constraints: Constraints,
    ctx: &mut Context<'_>,
) -> Measured {
    let mut raw = Measured::default();
    children.for_each(|_, mut child| {
        raw = raw.overlay(child.measure(constraints, ctx));
    });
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

        let ((w, h), probe) = match (max_x.is_finite(), max_y.is_finite()) {
            (true, true) => (fit_box(max_x, max_y, self.ratio), None),
            (true, false) => ((max_x, sanitize_non_negative(max_x / self.ratio)), None),
            (false, true) => ((sanitize_non_negative(max_y * self.ratio), max_y), None),
            (false, false) => {
                let natural = measure_content(
                    &mut children,
                    Constraints::new([min_x, max_x], [min_y, max_y], constraints.z),
                    ctx,
                );
                let size = project_enclosing(
                    natural.preferred.x.max(min_x),
                    natural.preferred.y.max(min_y),
                    self.ratio,
                );
                (size, Some(natural))
            }
        };

        // Reuse the natural measurement only when the ratio left its size unchanged.
        let child_m = match probe {
            Some(m)
                if (w - m.preferred.x).abs() <= EPSILON && (h - m.preferred.y).abs() <= EPSILON =>
            {
                m
            }
            _ => measure_content(
                &mut children,
                Constraints::new([w, w], [h, h], constraints.z),
                ctx,
            ),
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
    use crate::test_support::{BoxLeaf, measure_and_render, object_xy, run_layout_and_render};
    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Bounds, Constraints};
    use matcha_better_tree::widget::View;

    use super::*;
    use crate::function::ScrollView;
    use crate::layout::{Empty, column};
    use crate::metrics::CrossAlign;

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
        let z_leaf = |key| {
            BoxLeaf::ranged(
                key,
                Bounds::new(0.0, 0.0, 1.0),
                Bounds::new(0.0, 0.0, 3.0),
                Bounds::new(0.0, 0.0, 5.0),
            )
        };

        // Finite width 320, unbounded height, ratio 16:9 -> 320 x 180.
        let (leaf, log) = z_leaf(1);
        let (m_w, _) = measure_and_render(
            AspectRatio::new(16.0 / 9.0, leaf),
            Constraints::new([0.0, 320.0], [0.0, Constraints::UNBOUNDED], [0.0, 10.0]),
            Bounds::new(320.0, 180.0, 10.0),
        );
        {
            let guard = log.lock().expect("lock");
            assert!((m_w.preferred.x - 320.0).abs() < 1e-3);
            assert!((m_w.preferred.y - 180.0).abs() < 1e-3);
            assert_eq!(m_w.preferred.z, 3.0);
            assert!((guard.measures[0].x[0] - 320.0).abs() < 1e-3);
            assert!((guard.measures[0].y[0] - 180.0).abs() < 1e-3);
            assert_eq!(guard.measures[0].z, [0.0, 10.0]);
        }

        // Unbounded width, finite height 180, ratio 16:9 -> 320 x 180.
        let (leaf, _) = z_leaf(2);
        let (m_h, _) = measure_and_render(
            AspectRatio::new(16.0 / 9.0, leaf),
            Constraints::new([0.0, Constraints::UNBOUNDED], [0.0, 180.0], [0.0, 10.0]),
            Bounds::new(320.0, 180.0, 10.0),
        );
        assert!((m_h.preferred.x - 320.0).abs() < 1e-3);
        assert!((m_h.preferred.y - 180.0).abs() < 1e-3);
        assert_eq!(m_h.preferred.z, 3.0);
    }

    #[test]
    fn tight_bounds_fits_largest_ratio_box_and_centers_child() {
        // 320 x 200 container with 16:9 ratio -> 320 x 180 centered at (0, 10).
        let (leaf, log) = BoxLeaf::fixed(1, 0.0, 0.0);
        let (measured, scene_a) = measure_and_render(
            AspectRatio::new(16.0 / 9.0, leaf),
            Constraints::new([320.0, 320.0], [200.0, 200.0], [0.0, 0.0]),
            Bounds::xy(320.0, 200.0),
        );
        {
            let guard = log.lock().expect("lock");
            assert!((measured.preferred.x - 320.0).abs() < 1e-3);
            assert!((measured.preferred.y - 180.0).abs() < 1e-3);
            assert!((guard.layouts[0].x - 320.0).abs() < 1e-3);
            assert!((guard.layouts[0].y - 180.0).abs() < 1e-3);
        }
        let (x_a, y_a, _) = object_xy(&scene_a, 0);
        assert!((x_a - 0.0).abs() < 1e-3);
        assert!((y_a - 10.0).abs() < 1e-3);

        // 400 x 100 container with 2:1 ratio -> 200 x 100 centered at (100, 0).
        let (leaf, log) = BoxLeaf::fixed(2, 0.0, 0.0);
        let (_, scene_b) = measure_and_render(
            AspectRatio::new(2.0, leaf),
            Constraints::new([400.0, 400.0], [100.0, 100.0], [0.0, 0.0]),
            Bounds::xy(400.0, 100.0),
        );
        {
            let guard = log.lock().expect("lock");
            assert!((guard.layouts[0].x - 200.0).abs() < 1e-3);
            assert!((guard.layouts[0].y - 100.0).abs() < 1e-3);
        }
        let (x_b, y_b, _) = object_xy(&scene_b, 0);
        assert!((x_b - 100.0).abs() < 1e-3);
        assert!((y_b - 0.0).abs() < 1e-3);
    }

    #[test]
    fn unbounded_both_axes_projects_child_preferred_onto_ratio() {
        // Child prefers 100x80; smallest enclosing 2:1 box is 160x80.
        let (leaf, _) = BoxLeaf::fixed(1, 100.0, 80.0);
        let (m, _) = measure_and_render(
            AspectRatio::new(2.0, leaf),
            Constraints::unbounded(),
            Bounds::xy(160.0, 80.0),
        );
        assert!((m.preferred.x - 160.0).abs() < 1e-3);
        assert!((m.preferred.y - 80.0).abs() < 1e-3);
    }

    #[test]
    fn inside_column_under_scroll_view_does_not_explode_height() {
        let (card1, state_card1) = BoxLeaf::fixed(1, 0.0, 0.0);
        let (card2, state_card2) = BoxLeaf::fixed(2, 0.0, 0.0);
        let (footer, _) = BoxLeaf::fixed(3, 320.0, 100.0);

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
                .child(AspectRatio::new(16.0 / 9.0, card1))
                .child(AspectRatio::new(2.0, card2))
                .child(footer),
        );

        let scene = run_layout_and_render(&scroll, Bounds::xy(320.0, 250.0));

        let b1 = *state_card1
            .lock()
            .expect("lock")
            .layouts
            .last()
            .expect("card1 layout");
        let b2 = *state_card2
            .lock()
            .expect("lock")
            .layouts
            .last()
            .expect("card2 layout");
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
        let (leaf, state) = BoxLeaf::fixed(1, 0.0, 0.0);
        let mut ui = StandaloneUi::new();
        let env = FrameEnv::default().with_viewport_size([200.0, 200.0]);

        let v1 = AspectRatio::new(2.0, leaf.clone());
        ui.update(&v1, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(200.0, 200.0), env);
        let layouts_after_v1 = state.lock().expect("lock").layouts.len();
        assert_eq!(layouts_after_v1, 1);
        assert_eq!(
            state.lock().expect("lock").layouts[0],
            Bounds::xy(200.0, 100.0)
        );

        // Same ratio -> Dirty::empty(), no re-layout needed.
        ui.update(&v1, env);
        ui.layout(Bounds::xy(200.0, 200.0), env);
        assert_eq!(state.lock().expect("lock").layouts.len(), layouts_after_v1);

        // Changed ratio -> Dirty::LAYOUT triggers new layout at 100 x 200.
        let v2 = AspectRatio::new(0.5, leaf);
        ui.update(&v2, env);
        ui.layout(Bounds::xy(200.0, 200.0), env);
        let guard = state.lock().expect("lock");
        assert_eq!(guard.layouts.len(), layouts_after_v1 + 1);
        assert_eq!(guard.layouts[layouts_after_v1], Bounds::xy(100.0, 200.0));
    }
}
