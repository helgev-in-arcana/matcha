//! Wrap layout on ordered physical axes.

use super::flow::{Flow, flow_builders};
use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};

use super::{FlexItem, LayoutChild, declare_children};
use crate::metrics::{Axis, Axis3, CrossAlign, Distribution, ItemAlign, MainAlign};

/// Wrapping layout with fixed-size children.
pub struct Wrap {
    flow: Flow,
    children: Vec<LayoutChild<()>>,
    key: Option<u64>,
    label: Option<String>,
}

impl Default for Wrap {
    fn default() -> Self {
        Self::new()
    }
}

impl Wrap {
    /// Creates an empty horizontal [`Wrap`] container (`Axis::Horizontal`).
    #[must_use]
    pub fn new() -> Self {
        Self::axis(Axis::Horizontal)
    }

    /// Creates an empty horizontal [`Wrap`] container (`Axis::Horizontal`).
    #[must_use]
    pub fn horizontal() -> Self {
        Self::axis(Axis::Horizontal)
    }

    /// Creates an empty vertical [`Wrap`] container (`Axis::Vertical`).
    #[must_use]
    pub fn vertical() -> Self {
        Self::axis(Axis::Vertical)
    }

    /// Creates an empty [`Wrap`] container flowing along `axis`.
    #[must_use]
    pub fn axis(axis: Axis) -> Self {
        match axis {
            Axis::Horizontal => Self::axes([Axis3::X, Axis3::Y]),
            Axis::Vertical => Self::axes([Axis3::Y, Axis3::X]),
        }
    }

    flow_builders!();

    /// Flow in the given order. One axis makes a line, two wrap into runs,
    /// three wrap complete runs into planes. No axes overlays all children.
    /// Panics if an axis appears twice.
    #[must_use]
    pub fn axes<const N: usize>(axes: [Axis3; N]) -> Self {
        Self {
            flow: Flow::new(&axes),
            children: Vec::new(),
            key: None,
            label: None,
        }
    }

    /// Sets the main-axis gap between adjacent items in a run (sanitized non-negative).
    #[must_use]
    pub fn spacing(mut self, spacing: f32) -> Self {
        self.flow.set_gap(self.flow.primary(), spacing);
        self
    }

    /// Sets the cross-axis gap between adjacent wrapped runs (sanitized non-negative).
    #[must_use]
    pub fn run_spacing(mut self, run_spacing: f32) -> Self {
        self.flow.set_gap(self.flow.secondary(), run_spacing);
        self
    }

    /// Sets the gap on every active axis.
    #[must_use]
    pub fn gap(mut self, gap: f32) -> Self {
        self.flow.set_all_gaps(gap);
        self
    }

    /// Sets main-axis space distribution.
    #[must_use]
    pub fn main_align(mut self, align: MainAlign) -> Self {
        self.flow.set_distribution(self.flow.primary(), align);
        self
    }

    /// Align children along the second axis within each run.
    #[must_use]
    pub fn cross_align(mut self, align: CrossAlign) -> Self {
        self.flow.set_align(self.flow.secondary(), align);
        self
    }

    /// Appends a child with default `z_index = 0`.
    #[must_use]
    pub fn child(self, view: impl View) -> Self {
        self.child_with_z(view, 0)
    }

    /// Appends a child with explicit stacking `z_index`.
    #[must_use]
    pub fn child_with_z(mut self, view: impl View, z_index: i32) -> Self {
        self.children.push(LayoutChild::new(view, (), z_index));
        self
    }

    view_builders!(key, label);
}

impl View for Wrap {
    type W = WrapWidget;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let result = super::apply_settings(widget, WrapWidget(self.flow), |w| w.0);
        declare_children(ctx, &self.children);
        result
    }
}

pub struct WrapWidget(Flow);

impl Widget for WrapWidget {
    type V = Wrap;
    fn measure(
        &self,
        c: Constraints,
        children: MeasureChildren<'_, ()>,
        ctx: &mut Context,
    ) -> Measured {
        self.0.measure(c, children, ctx, |_| FlexItem::default())
    }
    fn layout(
        &mut self,
        bounds: Bounds,
        children: Children<'_, ()>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        self.0
            .layout(bounds, children, ctx, |_| FlexItem::default())
    }
}

impl WidgetInput for WrapWidget {}

impl WidgetRender for WrapWidget {
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }
}

#[cfg(test)]
mod tests {
    use crate::test_support::{BoxLeaf, measure_and_render, object_xy, run_layout_and_render};

    use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
    use matcha_better_tree::widget::View;

    use super::*;
    use crate::function::ScrollView;
    use crate::layout::column;

    #[test]
    fn planes_contain_whole_runs_and_share_their_largest_depth() {
        use Axis3::*;
        let leaf = |id, height, depth| {
            let s = Bounds::new(20., height, depth);
            BoxLeaf::ranged(id, s, s, s).0
        };
        let view = Wrap::axes([X, Y, Z])
            .gap_y(2.).gap_z(3.)
            .align_y(ItemAlign::End).align_z(ItemAlign::Center)
            .distribution_z(Distribution::End)
            .child(leaf(1, 5., 4.)).child(leaf(2, 10., 8.))
            .child(leaf(3, 8., 2.)).child(leaf(4, 8., 6.))
            .child(leaf(5, 7., 5.)).child(leaf(6, 9., 3.));
        let bounds = Bounds::new(40., 20., 30.);
        let (m, s) = measure_and_render(view, Constraints::from_max_bounds(bounds), bounds);
        assert_eq!(m.preferred, Bounds::new(40., 20., 16.));
        assert_eq!(object_xy(&s, 0), (0., 5., 1));
        assert_eq!(object_xy(&s, 2), (0., 12., 3));
        assert_eq!(object_xy(&s, 4), (0., 2., 5));
        let zs: Vec<_> = s.phases[0].objects.iter().map(|o| o.transform[(2, 3)]).collect();
        assert_eq!(zs, [16., 14., 17., 15., 25., 26.]);
    }

    #[test]
    fn run_axis_can_shrink_and_grow_across_planes() {
        use Axis3::*;
        let size = Bounds::new(40., 40., 10.);
        for height in [40., 82.] {
            let view = Wrap::axes([X, Y, Z])
                .gap_y(2.)
                .child(BoxLeaf::ranged(1, size, size, size).0)
                .child(BoxLeaf::ranged(2, size, size, size).0);
            let bounds = Bounds::new(40., height, 20.);
            let (m, _) = measure_and_render(view, Constraints::from_max_bounds(bounds), bounds);
            assert_eq!((m.min.y, m.preferred.y, m.max.y), (40., height, 82.));
        }
    }

    #[test]
    fn empty_wrap_measures_zero_and_sanitizes_negative_gaps() {
        let wrap = Wrap::new()
            .spacing(-4.0)
            .run_spacing(f32::NAN)
            .key(19)
            .label("empty-wrap");
        assert_eq!(View::key(&wrap), Some(19));
        assert_eq!(View::label(&wrap), Some("empty-wrap"));

        let (measured, scene) = measure_and_render(
            wrap,
            Constraints::from_max_size([200.0, 200.0]),
            Bounds::xy(200.0, 200.0),
        );
        assert_eq!(measured, Measured::exact(Bounds::default()));
        assert!(scene.phases[0].objects.is_empty());
    }

    #[test]
    fn horizontal_wrap_breaks_runs_greedily_and_places_oversized_first_item() {
        let (a, _) = BoxLeaf::layout_only(1, 60.0, 20.0);
        let (b, _) = BoxLeaf::layout_only(2, 50.0, 30.0);
        let (c, _) = BoxLeaf::layout_only(3, 150.0, 25.0); // wider than 130 limit -> alone on run 1
        let (d, _) = BoxLeaf::layout_only(4, 40.0, 15.0);

        // Limit 130, spacing 10, run_spacing 6:
        // Run 0: a(60) + 10 + b(50) = 120 <= 130 (height 30)
        // Run 1: c(150) alone (height 25)
        // Run 2: d(40) alone (height 15)
        // Total height = 30 + 6 + 25 + 6 + 15 = 82. Max run width = 150.
        let wrap = Wrap::horizontal()
            .spacing(10.0)
            .run_spacing(6.0)
            .child(a)
            .child(b)
            .child(c)
            .child(d);

        let (m, scene) = measure_and_render(
            wrap,
            Constraints::new([0.0, 130.0], [0.0, 999.0], [0.0, 0.0]),
            Bounds::xy(130.0, 82.0),
        );
        // Cross preferred must be natural 82.0, never inflated to incoming 999.0!
        assert_eq!(m.preferred, Bounds::xy(150.0, 82.0));
        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 1), (70.0, 0.0, 2));
        assert_eq!(object_xy(&scene, 2), (0.0, 36.0, 3));
        assert_eq!(object_xy(&scene, 3), (0.0, 67.0, 4));
    }

    #[test]
    fn unbounded_main_places_all_children_in_single_run() {
        let (a, _) = BoxLeaf::layout_only(1, 50.0, 20.0);
        let (b, _) = BoxLeaf::layout_only(2, 60.0, 35.0);
        let (c, _) = BoxLeaf::layout_only(3, 70.0, 25.0);

        let wrap = Wrap::new().gap(10.0).child(a).child(b).child(c);
        let (m, _) = measure_and_render(wrap, Constraints::unbounded(), Bounds::xy(200.0, 35.0));
        // Single run: 50 + 10 + 60 + 10 + 70 = 200, height = max(20, 35, 25) = 35.
        assert_eq!(m.preferred, Bounds::xy(200.0, 35.0));
    }

    #[test]
    fn vertical_wrap_and_run_alignments() {
        let (a, log_a) = BoxLeaf::layout_only(1, 30.0, 40.0);
        let (b, log_b) = BoxLeaf::layout_only(2, 50.0, 40.0);
        let (c, log_c) = BoxLeaf::layout_only(3, 40.0, 50.0);

        // Vertical limit 100, spacing 10, run_spacing 8:
        // Run 0 (col 0): a(40) + 10 + b(40) = 90 <= 100, cross_pref = 50
        // Run 1 (col 1): c(50), cross_pref = 40
        // MainAlign::Center on main_bound=100:
        //   Run 0: free = 10 -> start = 5 -> a at y=5, b at y=55
        //   Run 1: free = 50 -> start = 25 -> c at y=25
        // CrossAlign::Stretch -> a gets width 50, b gets width 50, c gets width 40 at x=58.
        let wrap = Wrap::vertical()
            .spacing(10.0)
            .run_spacing(8.0)
            .main_align(MainAlign::Center)
            .cross_align(CrossAlign::Stretch)
            .child(a)
            .child(b)
            .child(c);

        let (m, scene) = measure_and_render(
            wrap,
            Constraints::new([0.0, 500.0], [0.0, 100.0], [0.0, 0.0]),
            Bounds::xy(98.0, 100.0),
        );
        // Natural cross width = 50 + 8 + 40 = 98 (never inflated to 500).
        assert_eq!(m.preferred, Bounds::xy(98.0, 90.0));

        assert_eq!(log_a.lock().expect("lock").layouts, vec![Bounds::xy(50.0, 40.0)]);
        assert_eq!(log_b.lock().expect("lock").layouts, vec![Bounds::xy(50.0, 40.0)]);
        assert_eq!(log_c.lock().expect("lock").layouts, vec![Bounds::xy(40.0, 50.0)]);
        assert_eq!(object_xy(&scene, 0), (0.0, 5.0, 1));
        assert_eq!(object_xy(&scene, 1), (0.0, 55.0, 2));
        assert_eq!(object_xy(&scene, 2), (58.0, 25.0, 3));
    }

    #[test]
    fn wrap_inside_column_under_scroll_view_preserves_natural_height() {
        let (c1, _) = BoxLeaf::layout_only(1, 80.0, 24.0);
        let (c2, _) = BoxLeaf::layout_only(2, 80.0, 24.0);
        let (c3, _) = BoxLeaf::layout_only(3, 80.0, 24.0);
        let (footer, _) = BoxLeaf::layout_only(4, 100.0, 200.0);

        // Viewport width 200: run 0 holds c1(80)+8+c2(80)=168, run 1 holds c3(80).
        // Wrap height = 24 + 8 + 24 = 56. Footer starts at 56 + 12 = 68.
        let wrap = Wrap::horizontal().gap(8.0).child(c1).child(c2).child(c3);
        let scroll = ScrollView::new(
            column()
                .cross_align(CrossAlign::Stretch)
                .gap(12.0)
                .child(wrap)
                .child(footer),
        );

        let scene = run_layout_and_render(&scroll, Bounds::xy(200.0, 150.0));
        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 1), (88.0, 0.0, 2));
        assert_eq!(object_xy(&scene, 2), (0.0, 32.0, 3));
        assert_eq!(object_xy(&scene, 3), (0.0, 68.0, 4));
    }
}
