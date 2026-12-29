//! Wrapping flow multi-child container (`Wrap`) arranging children into sequential runs
//! along [`Axis::Horizontal`] or [`Axis::Vertical`].

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    AnyView, Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    Axis, AxisMeasured, CrossAlign, MainAlign, sanitize_limit, sanitize_measured,
    sanitize_non_negative,
};

const EPSILON: f32 = 1e-4;

struct WrapChild {
    view: Box<dyn AnyView>,
    z_index: i32,
}

/// Declarative wrapping flow container along [`Axis::Horizontal`] or [`Axis::Vertical`].
///
/// When the main-axis maximum constraint is finite, children wrap greedily into additional
/// runs along the cross axis whenever adding the next child exceeds the main-axis limit.
/// When the main-axis maximum is unbounded, all children sit in a single run.
pub struct Wrap {
    axis: Axis,
    spacing: f32,
    run_spacing: f32,
    main_align: MainAlign,
    cross_align: CrossAlign,
    children: Vec<WrapChild>,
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
        Self {
            axis,
            spacing: 0.0,
            run_spacing: 0.0,
            main_align: MainAlign::Start,
            cross_align: CrossAlign::Start,
            children: Vec::new(),
            key: None,
            label: None,
        }
    }

    /// Sets the main-axis gap between adjacent items in a run (sanitized non-negative).
    #[must_use]
    pub fn spacing(mut self, spacing: f32) -> Self {
        self.spacing = sanitize_non_negative(spacing);
        self
    }

    /// Sets the cross-axis gap between adjacent wrapped runs (sanitized non-negative).
    #[must_use]
    pub fn run_spacing(mut self, run_spacing: f32) -> Self {
        self.run_spacing = sanitize_non_negative(run_spacing);
        self
    }

    /// Sets both `spacing` and `run_spacing` uniformly (sanitized non-negative).
    #[must_use]
    pub fn gap(mut self, gap: f32) -> Self {
        let g = sanitize_non_negative(gap);
        self.spacing = g;
        self.run_spacing = g;
        self
    }

    /// Sets main-axis alignment/distribution of items within each run.
    #[must_use]
    pub fn main_align(mut self, align: MainAlign) -> Self {
        self.main_align = align;
        self
    }

    /// Sets cross-axis alignment of items within each run.
    #[must_use]
    pub fn cross_align(mut self, align: CrossAlign) -> Self {
        self.cross_align = align;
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
        self.children.push(WrapChild {
            view: Box::new(view),
            z_index,
        });
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a debug/inspection label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl View for Wrap {
    type W = WrapWidget;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let changed = widget.axis != self.axis
                || widget.spacing != self.spacing
                || widget.run_spacing != self.run_spacing
                || widget.main_align != self.main_align
                || widget.cross_align != self.cross_align;
            widget.axis = self.axis;
            widget.spacing = self.spacing;
            widget.run_spacing = self.run_spacing;
            widget.main_align = self.main_align;
            widget.cross_align = self.cross_align;
            let dirty = if changed {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            (widget, dirty)
        } else {
            (
                Box::new(WrapWidget {
                    axis: self.axis,
                    spacing: self.spacing,
                    run_spacing: self.run_spacing,
                    main_align: self.main_align,
                    cross_align: self.cross_align,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| {
            for child in &self.children {
                children.child_with_z_index(&*child.view, (), child.z_index);
            }
        });
        (widget, dirty)
    }
}

pub struct WrapWidget {
    axis: Axis,
    spacing: f32,
    run_spacing: f32,
    main_align: MainAlign,
    cross_align: CrossAlign,
}

#[derive(Clone, Copy)]
struct MeasuredChild {
    main: AxisMeasured,
    cross: AxisMeasured,
    z: AxisMeasured,
}

#[derive(Clone, Copy)]
struct Run {
    start: usize,
    end: usize,
    children_main: f32,
    total_main: f32,
    cross_min: f32,
    cross_pref: f32,
    cross_max: f32,
}

fn pack_runs(items: &[MeasuredChild], main_limit: f32, spacing: f32) -> Vec<Run> {
    if items.is_empty() {
        return Vec::new();
    }

    let mut runs = Vec::new();
    let first = items[0];
    let mut run = Run {
        start: 0,
        end: 1,
        children_main: first.main.preferred,
        total_main: first.main.preferred,
        cross_min: first.cross.min,
        cross_pref: first.cross.preferred,
        cross_max: first.cross.max,
    };

    for (idx, &item) in items.iter().enumerate().skip(1) {
        let candidate = run.total_main + spacing + item.main.preferred;
        if main_limit.is_finite() && candidate > main_limit + EPSILON {
            runs.push(run);
            run = Run {
                start: idx,
                end: idx + 1,
                children_main: item.main.preferred,
                total_main: item.main.preferred,
                cross_min: item.cross.min,
                cross_pref: item.cross.preferred,
                cross_max: item.cross.max,
            };
        } else {
            run.end = idx + 1;
            run.children_main += item.main.preferred;
            run.total_main = candidate;
            run.cross_min = run.cross_min.max(item.cross.min);
            run.cross_pref = run.cross_pref.max(item.cross.preferred);
            run.cross_max = run.cross_max.max(item.cross.max);
        }
    }

    runs.push(run);
    runs
}

impl Widget for WrapWidget {
    type V = Wrap;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let count = children.len();
        if count == 0 {
            return Measured::exact(Bounds::default());
        }

        let main_limit = sanitize_limit(self.axis.main_range(constraints)[1]);
        // Keep cross constraint unbounded so wrapped items report natural cross size
        // and never inflate `Wrap`'s preferred cross extent to incoming finite bounds.
        let child_constraints = self.axis.constraints(
            [0.0, main_limit],
            [0.0, Constraints::UNBOUNDED],
            constraints.z,
        );

        let mut items = Vec::with_capacity(count);
        children.for_each(|_, mut child| {
            let raw = child.measure(child_constraints, ctx);
            let m = sanitize_measured(raw.min, raw.preferred, raw.max);
            items.push(MeasuredChild {
                main: self.axis.main_measured(m),
                cross: self.axis.cross_measured(m),
                z: AxisMeasured::sanitized(m.min.z, m.preferred.z, m.max.z),
            });
        });

        let runs = pack_runs(&items, main_limit, self.spacing);
        let total_run_gap = self.run_spacing * runs.len().saturating_sub(1) as f32;
        let single_run_gap = self.spacing * count.saturating_sub(1) as f32;

        let main_min = items.iter().map(|it| it.main.min).fold(0.0_f32, f32::max);
        let main_pref = runs.iter().map(|r| r.total_main).fold(0.0_f32, f32::max);
        let main_max = if items.iter().any(|it| !it.main.max.is_finite()) {
            Constraints::UNBOUNDED
        } else {
            items.iter().map(|it| it.main.max).sum::<f32>() + single_run_gap
        };

        let cross_min = runs.iter().map(|r| r.cross_min).sum::<f32>() + total_run_gap;
        let cross_pref = runs.iter().map(|r| r.cross_pref).sum::<f32>() + total_run_gap;
        let cross_max = if runs.iter().any(|r| !r.cross_max.is_finite()) {
            Constraints::UNBOUNDED
        } else {
            runs.iter().map(|r| r.cross_max).sum::<f32>() + total_run_gap
        };

        let mut z_min = 0.0_f32;
        let mut z_pref = 0.0_f32;
        let mut z_max = 0.0_f32;
        for it in &items {
            z_min = z_min.max(it.z.min);
            z_pref = z_pref.max(it.z.preferred);
            z_max = z_max.max(it.z.max);
        }

        let main = AxisMeasured::sanitized(main_min, main_pref, main_max);
        let cross = AxisMeasured::sanitized(cross_min, cross_pref, cross_max);
        let z = AxisMeasured::sanitized(z_min, z_pref, z_max);
        self.axis.measured(main, cross, z)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let count = children.len();
        if count == 0 {
            return LayoutEffect::Unchanged;
        }

        let main_bound = sanitize_non_negative(self.axis.main_of(bounds));
        let z_limit = sanitize_non_negative(bounds.z);
        let child_constraints = self.axis.constraints(
            [0.0, main_bound],
            [0.0, Constraints::UNBOUNDED],
            [0.0, z_limit],
        );

        let mut items = Vec::with_capacity(count);
        children.for_each(|_, mut child| {
            let raw = child.measure(child_constraints, ctx);
            let m = sanitize_measured(raw.min, raw.preferred, raw.max);
            items.push(MeasuredChild {
                main: self.axis.main_measured(m),
                cross: self.axis.cross_measured(m),
                z: AxisMeasured::sanitized(m.min.z, m.preferred.z, m.max.z),
            });
        });

        let runs = pack_runs(&items, main_bound, self.spacing);
        let mut placements = Vec::with_capacity(count);
        let mut cross_cursor = 0.0_f32;

        for run in &runs {
            let run_count = run.end - run.start;
            let dist = self.main_align.distribute(
                main_bound,
                run.children_main,
                run_count,
                self.spacing,
            );
            let mut main_cursor = dist.start_offset;

            for item in &items[run.start..run.end] {
                let item_main = item.main.preferred;
                let item_cross = if self.cross_align == CrossAlign::Stretch {
                    run.cross_pref
                } else {
                    item.cross.preferred
                };
                let cross_offset = match self.cross_align {
                    CrossAlign::Start | CrossAlign::Stretch => 0.0,
                    CrossAlign::Center => (run.cross_pref - item_cross) * 0.5,
                    CrossAlign::End => run.cross_pref - item_cross,
                };

                let origin = self.axis.bounds(main_cursor, cross_cursor + cross_offset, 0.0);
                let child_bounds = self.axis.bounds(item_main, item_cross, item.z.preferred);
                placements.push(Position {
                    bounds: child_bounds,
                    affine: Matrix4::new_translation(&Vector3::new(origin.x, origin.y, 0.0)),
                });

                main_cursor += item_main + dist.gap;
            }

            cross_cursor += run.cross_pref + self.run_spacing;
        }

        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if let Some(&pos) = placements.get(idx) {
                child.layout(pos, ctx);
            }
            idx += 1;
        });

        LayoutEffect::Unchanged
    }
}

impl WidgetInput for WrapWidget {}

impl WidgetRender for WrapWidget {}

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
    use crate::layout::column;

    #[derive(Clone, Default)]
    struct ProbeLog {
        layouts: Vec<Bounds>,
    }

    #[derive(Clone)]
    struct BoxLeaf {
        key: u64,
        size: Bounds,
        log: Arc<Mutex<ProbeLog>>,
    }

    impl BoxLeaf {
        fn fixed(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<ProbeLog>>) {
            let log = Arc::new(Mutex::new(ProbeLog::default()));
            (
                Self {
                    key,
                    size: Bounds::xy(w, h),
                    log: Arc::clone(&log),
                },
                log,
            )
        }
    }

    struct BoxLeafWidget {
        view: BoxLeaf,
    }

    impl View for BoxLeaf {
        type W = BoxLeafWidget;
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                let changed = widget.view.size != self.size;
                widget.view = self.clone();
                let dirty = if changed {
                    Dirty::LAYOUT | Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (
                    Box::new(BoxLeafWidget { view: self.clone() }),
                    Dirty::empty(),
                )
            }
        }
    }

    impl Widget for BoxLeafWidget {
        type V = BoxLeaf;

        fn measure(
            &self,
            _c: Constraints,
            _children: MeasureChildren<'_>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(self.view.size)
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _children: Children<'_>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            self.view.log.lock().expect("lock").layouts.push(bounds);
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for BoxLeafWidget {}

    impl WidgetRender for BoxLeafWidget {
        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            let tag = u32::try_from(self.view.key).expect("small test key").max(1);
            Draw {
                color: [Paint {
                    mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
                    texture: TextureSource::new(
                        TextureDescriptor::fixed([tag, 1], wgpu::TextureFormat::Rgba8Unorm),
                        |_| Ok(()),
                    ),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: None,
                    reads_backdrop: false,
                }]
                .into_iter()
                .collect(),
                mask: None,
            }
        }
    }

    struct MeasureProbe<V: View> {
        constraints: Constraints,
        child: V,
        measured_out: Arc<Mutex<Option<Measured>>>,
    }

    struct MeasureProbeWidget<V: View> {
        constraints: Constraints,
        measured_out: Arc<Mutex<Option<Measured>>>,
        _marker: std::marker::PhantomData<fn() -> V>,
    }

    impl<V: View> View for MeasureProbe<V> {
        type W = MeasureProbeWidget<V>;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let (widget, dirty) = if let Some(mut widget) = widget {
                widget.constraints = self.constraints;
                widget.measured_out = Arc::clone(&self.measured_out);
                (widget, Dirty::LAYOUT)
            } else {
                (
                    Box::new(MeasureProbeWidget::<V> {
                        constraints: self.constraints,
                        measured_out: Arc::clone(&self.measured_out),
                        _marker: std::marker::PhantomData,
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.child));
            (widget, dirty)
        }
    }

    impl<V: View> Widget for MeasureProbeWidget<V> {
        type V = MeasureProbe<V>;

        fn measure(
            &self,
            _c: Constraints,
            mut children: MeasureChildren<'_>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut result = None;
            children.for_each(|_, mut child| {
                result = Some(child.measure(self.constraints, ctx));
            });
            let measured = result.unwrap_or_default();
            *self.measured_out.lock().expect("lock") = Some(measured);
            measured
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let measured = child.measure(self.constraints, ctx);
                *self.measured_out.lock().expect("lock") = Some(measured);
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

    impl<V: View> WidgetInput for MeasureProbeWidget<V> {}

    impl<V: View> WidgetRender for MeasureProbeWidget<V> {}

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
    fn empty_wrap_measures_zero_and_sanitizes_negative_gaps() {
        let wrap = Wrap::new()
            .spacing(-4.0)
            .run_spacing(f32::NAN)
            .key(19)
            .label("empty-wrap");
        assert_eq!(View::key(&wrap), Some(19));
        assert_eq!(View::label(&wrap), Some("empty-wrap"));

        let out = Arc::new(Mutex::new(None));
        let scene = run_layout_and_render(
            &MeasureProbe {
                constraints: Constraints::from_max_size([200.0, 200.0]),
                child: wrap,
                measured_out: Arc::clone(&out),
            },
            Bounds::xy(200.0, 200.0),
        );
        assert_eq!(
            *out.lock().expect("lock"),
            Some(Measured::exact(Bounds::default()))
        );
        assert!(scene.phases[0].objects.is_empty());
    }

    #[test]
    fn horizontal_wrap_breaks_runs_greedily_and_places_oversized_first_item() {
        let (a, _) = BoxLeaf::fixed(1, 60.0, 20.0);
        let (b, _) = BoxLeaf::fixed(2, 50.0, 30.0);
        let (c, _) = BoxLeaf::fixed(3, 150.0, 25.0); // wider than 130 limit -> alone on run 1
        let (d, _) = BoxLeaf::fixed(4, 40.0, 15.0);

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

        let out = Arc::new(Mutex::new(None));
        let scene = run_layout_and_render(
            &MeasureProbe {
                constraints: Constraints::new([0.0, 130.0], [0.0, 999.0], [0.0, 0.0]),
                child: wrap,
                measured_out: Arc::clone(&out),
            },
            Bounds::xy(130.0, 82.0),
        );

        let m = out.lock().expect("lock").expect("measured");
        // Cross preferred must be natural 82.0, never inflated to incoming 999.0!
        assert_eq!(m.preferred, Bounds::xy(150.0, 82.0));
        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 1), (70.0, 0.0, 2));
        assert_eq!(object_xy(&scene, 2), (0.0, 36.0, 3));
        assert_eq!(object_xy(&scene, 3), (0.0, 67.0, 4));
    }

    #[test]
    fn unbounded_main_places_all_children_in_single_run() {
        let (a, _) = BoxLeaf::fixed(1, 50.0, 20.0);
        let (b, _) = BoxLeaf::fixed(2, 60.0, 35.0);
        let (c, _) = BoxLeaf::fixed(3, 70.0, 25.0);

        let wrap = Wrap::new().gap(10.0).child(a).child(b).child(c);
        let out = Arc::new(Mutex::new(None));
        let _ = run_layout_and_render(
            &MeasureProbe {
                constraints: Constraints::unbounded(),
                child: wrap,
                measured_out: Arc::clone(&out),
            },
            Bounds::xy(200.0, 35.0),
        );
        let m = out.lock().expect("lock").expect("measured");
        // Single run: 50 + 10 + 60 + 10 + 70 = 200, height = max(20, 35, 25) = 35.
        assert_eq!(m.preferred, Bounds::xy(200.0, 35.0));
    }

    #[test]
    fn vertical_wrap_and_run_alignments() {
        let (a, log_a) = BoxLeaf::fixed(1, 30.0, 40.0);
        let (b, log_b) = BoxLeaf::fixed(2, 50.0, 40.0);
        let (c, log_c) = BoxLeaf::fixed(3, 40.0, 50.0);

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

        let out = Arc::new(Mutex::new(None));
        let scene = run_layout_and_render(
            &MeasureProbe {
                constraints: Constraints::new([0.0, 500.0], [0.0, 100.0], [0.0, 0.0]),
                child: wrap,
                measured_out: Arc::clone(&out),
            },
            Bounds::xy(98.0, 100.0),
        );

        let m = out.lock().expect("lock").expect("measured");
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
        let (c1, _) = BoxLeaf::fixed(1, 80.0, 24.0);
        let (c2, _) = BoxLeaf::fixed(2, 80.0, 24.0);
        let (c3, _) = BoxLeaf::fixed(3, 80.0, 24.0);
        let (footer, _) = BoxLeaf::fixed(4, 100.0, 200.0);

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
