//! Fit a centered box to a ratio on two or three axes.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured, Position};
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

// A zero component leaves that axis unconstrained. Only the constructors
// below create ratios, and at least two components are always positive.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Ratio([f32; 3]);

impl Ratio {
    // Finite offers use the largest fitting box. With no finite offer,
    // enclose the child's natural size instead. Use f64 for extreme ratios.
    fn fit(self, c: Constraints, natural: Option<Bounds>) -> Constraints {
        let ranges = [c.x, c.y, c.z];
        let mut scale = if natural.is_some() {
            0.0
        } else {
            f64::INFINITY
        };
        for (i, weight) in self.0.into_iter().enumerate() {
            if weight == 0. {
                continue;
            }
            let [min, max] = sanitize_range(ranges[i]);
            scale = if let Some(size) = natural {
                let extent = [size.x, size.y, size.z][i].max(min);
                scale.max(f64::from(extent) / f64::from(weight))
            } else {
                scale.min(f64::from(max) / f64::from(weight))
            };
        }
        let [x, y, z] = std::array::from_fn(|i| {
            if self.0[i] == 0. {
                ranges[i]
            } else {
                [sanitize_non_negative((scale * f64::from(self.0[i])) as f32); 2]
            }
        });
        Constraints::new(x, y, z)
    }

    fn size(self, fitted: Constraints, natural: Bounds) -> Bounds {
        let mut size = [natural.x, natural.y, natural.z];
        for (i, range) in [fitted.x, fitted.y, fitted.z].into_iter().enumerate() {
            if self.0[i] > 0. {
                size[i] = range[0];
            }
        }
        Bounds::new(size[0], size[1], size[2])
    }
}

/// Centers a child at a fixed ratio on the selected axes. The remaining
/// axis keeps its natural size and starts at zero.
#[derive(Debug, Clone, PartialEq)]
pub struct AspectRatio<V: View> {
    ratio: Ratio,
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
            ratio: Ratio([sanitize_ratio(ratio), 1., 0.]),
            key: None,
            label: None,
            child,
        }
    }

    /// Fit width and depth, preserving the child's height.
    #[must_use]
    pub fn xz(x: f32, z: f32, child: V) -> Self {
        Self {
            ratio: Ratio([sanitize_ratio(x), 0., sanitize_ratio(z)]),
            ..Self::new(1., child)
        }
    }

    /// Fit height and depth, preserving the child's width.
    #[must_use]
    pub fn yz(y: f32, z: f32, child: V) -> Self {
        Self {
            ratio: Ratio([0., sanitize_ratio(y), sanitize_ratio(z)]),
            ..Self::new(1., child)
        }
    }

    /// Fit all three axes. Zero available depth collapses the entire box.
    /// Non-positive or non-finite weights are replaced with one.
    #[must_use]
    pub fn xyz(x: f32, y: f32, z: f32, child: V) -> Self {
        Self {
            ratio: Ratio([x, y, z].map(sanitize_ratio)),
            ..Self::new(1., child)
        }
    }

    /// Switches to XY and sets the target `width / height` ratio (non-finite or `<= 0.0` falls back to `1.0`).
    #[must_use]
    pub fn ratio(mut self, ratio: f32) -> Self {
        self.ratio = Ratio([sanitize_ratio(ratio), 1., 0.]);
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
    ratio: Ratio,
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
        let weights = self.ratio.0;
        let unbounded = [constraints.x, constraints.y, constraints.z]
            .iter()
            .enumerate()
            .all(|(i, c)| weights[i] == 0. || sanitize_range(*c)[1].is_infinite());
        let probe = unbounded.then(|| measure_content(&mut children, constraints, ctx));
        let fitted = self.ratio.fit(constraints, probe.map(|m| m.preferred));
        let mut m = probe
            .filter(|m| {
                let s = self.ratio.size(fitted, m.preferred);
                (s.x - m.preferred.x).abs() <= EPSILON
                    && (s.y - m.preferred.y).abs() <= EPSILON
                    && (s.z - m.preferred.z).abs() <= EPSILON
            })
            .unwrap_or_else(|| measure_content(&mut children, fitted, ctx));
        m.preferred = self.ratio.size(fitted, m.preferred);
        for (weight, min, pref, max) in [
            (weights[0], &mut m.min.x, m.preferred.x, &mut m.max.x),
            (weights[1], &mut m.min.y, m.preferred.y, &mut m.max.y),
            (weights[2], &mut m.min.z, m.preferred.z, &mut m.max.z),
        ] {
            if weight > 0. {
                *min = min.min(pref);
                *max = Constraints::UNBOUNDED;
            }
        }
        m
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe = sanitize_bounds(bounds);
        let fitted = self.ratio.fit(Constraints::from_max_bounds(safe), None);
        let centered = self.ratio.size(fitted, safe);
        let offset = Vector3::new(
            safe.x - centered.x,
            safe.y - centered.y,
            safe.z - centered.z,
        ) * 0.5;
        children.for_each(|_, mut child| {
            let raw = child.measure(fitted, ctx);
            let natural = sanitize_measured(raw.min, raw.preferred, raw.max).preferred;
            child.layout(
                Position {
                    bounds: self.ratio.size(fitted, natural),
                    affine: Matrix4::new_translation(&offset),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for AspectRatioWidget<V> {}

impl<V: View> WidgetRender for AspectRatioWidget<V> {
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }
}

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
    fn spatial_ratios_fit_center_and_preserve_the_ignored_axis() {
        let s = Bounds::new(8., 6., 5.);
        let bounds = Bounds::new(40., 30., 10.);
        let (leaf, log) = BoxLeaf::ranged(1, s, s, s);
        for (view, size, offset) in [
            (AspectRatio::xz(2., 1., leaf.clone()), Bounds::new(20., 6., 10.), [10., 0., 0.]),
            (AspectRatio::yz(1., 1., leaf.clone()), Bounds::new(8., 10., 10.), [0., 10., 0.]),
            (AspectRatio::xyz(4., 2., 0.5, leaf.clone()), Bounds::new(40., 20., 5.), [0., 5., 2.5]),
        ] {
            let (m, scene) = measure_and_render(view, Constraints::from_max_bounds(bounds), bounds);
            assert_eq!(m.preferred, size);
            assert_eq!(log.lock().unwrap().layouts.last(), Some(&size));
            assert_eq!(scene.phases[0].objects[0].transform, Matrix4::new_translation(&Vector3::from(offset)));
        }
        let view = AspectRatio::xyz(1., 1., 1., leaf);
        let (m, _) = measure_and_render(view.clone(), Constraints::unbounded(), bounds);
        assert_eq!(m.preferred, Bounds::new(8., 8., 8.));
        let (m, _) = measure_and_render(view, Constraints::from_max_size([20., 30.]), bounds);
        assert_eq!(m.preferred, Bounds::default());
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
