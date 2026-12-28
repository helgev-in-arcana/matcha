//! Overlaid multi-child container aligning or positioning children within shared bounds.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    AnyView, Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{Alignment, loosen_xy, sanitize_bounds, sanitize_finite, sanitize_measured};

/// Placement mode for an individual child inside [`Stack`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StackPlacement {
    /// Aligns the child inside the stack bounds according to [`Alignment`].
    Aligned(Alignment),
    /// Pins edges relative to the stack bounds; opposite pinned edges stretch the child.
    Positioned {
        left: Option<f32>,
        top: Option<f32>,
        right: Option<f32>,
        bottom: Option<f32>,
    },
}

impl StackPlacement {
    /// Constructs a [`StackPlacement::Positioned`] with finite sanitized offsets.
    #[must_use]
    pub fn positioned(
        left: Option<f32>,
        top: Option<f32>,
        right: Option<f32>,
        bottom: Option<f32>,
    ) -> Self {
        Self::Positioned {
            left: left.map(|v| sanitize_finite(v, 0.0)),
            top: top.map(|v| sanitize_finite(v, 0.0)),
            right: right.map(|v| sanitize_finite(v, 0.0)),
            bottom: bottom.map(|v| sanitize_finite(v, 0.0)),
        }
    }
}

/// Per-child layout metadata stored by [`Stack`] on each child link.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StackItem {
    /// `None` inherits the parent [`Stack`]'s default alignment.
    pub placement: Option<StackPlacement>,
}

impl StackItem {
    /// Aligns the child using an explicit [`Alignment`].
    #[must_use]
    pub const fn aligned(alignment: Alignment) -> Self {
        Self {
            placement: Some(StackPlacement::Aligned(alignment)),
        }
    }

    /// Positions the child by optional edge insets (sanitized to finite values).
    #[must_use]
    pub fn positioned(
        left: Option<f32>,
        top: Option<f32>,
        right: Option<f32>,
        bottom: Option<f32>,
    ) -> Self {
        Self {
            placement: Some(StackPlacement::positioned(left, top, right, bottom)),
        }
    }
}

struct StackChild {
    view: Box<dyn AnyView>,
    item: StackItem,
    z_index: i32,
}

/// Declarative container overlaying children in declaration / `z_index` order.
pub struct Stack {
    alignment: Alignment,
    children: Vec<StackChild>,
    key: Option<u64>,
    label: Option<String>,
}

impl Default for Stack {
    fn default() -> Self {
        Self::new()
    }
}

impl Stack {
    /// Creates an empty [`Stack`] defaulting to [`Alignment::TOP_LEFT`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            alignment: Alignment::TOP_LEFT,
            children: Vec::new(),
            key: None,
            label: None,
        }
    }

    /// Sets the default [`Alignment`] for children without an explicit [`StackItem::placement`].
    #[must_use]
    pub fn alignment(mut self, alignment: Alignment) -> Self {
        self.alignment = alignment;
        self
    }

    /// Appends an aligned child inheriting the stack's default alignment.
    #[must_use]
    pub fn child(self, view: impl View) -> Self {
        self.child_with(view, StackItem::default())
    }

    /// Appends a child with an explicit [`Alignment`].
    #[must_use]
    pub fn aligned(self, view: impl View, alignment: Alignment) -> Self {
        self.child_with(view, StackItem::aligned(alignment))
    }

    /// Appends a positioned child anchored by optional edge offsets.
    #[must_use]
    pub fn positioned(
        self,
        view: impl View,
        left: Option<f32>,
        top: Option<f32>,
        right: Option<f32>,
        bottom: Option<f32>,
    ) -> Self {
        self.child_with(view, StackItem::positioned(left, top, right, bottom))
    }

    /// Appends a child with explicit [`StackItem`] metadata (default `z_index = 0`).
    #[must_use]
    pub fn child_with(self, view: impl View, item: StackItem) -> Self {
        self.child_with_z(view, item, 0)
    }

    /// Appends a child with explicit [`StackItem`] metadata and stacking `z_index`.
    #[must_use]
    pub fn child_with_z(mut self, view: impl View, item: StackItem, z_index: i32) -> Self {
        self.children.push(StackChild {
            view: Box::new(view),
            item,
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

impl View for Stack {
    type W = StackWidget;
    type ChildData = StackItem;

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, StackItem>,
    ) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let changed = widget.alignment != self.alignment;
            widget.alignment = self.alignment;
            let dirty = if changed {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            (widget, dirty)
        } else {
            (
                Box::new(StackWidget {
                    alignment: self.alignment,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| {
            for child in &self.children {
                children.child_with_z_index(&*child.view, child.item, child.z_index);
            }
        });
        (widget, dirty)
    }
}

pub struct StackWidget {
    alignment: Alignment,
}

fn max_bounds(a: Bounds, b: Bounds) -> Bounds {
    Bounds::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z))
}

fn positioned_axis_constraint(start: Option<f32>, end: Option<f32>, bound: f32) -> [f32; 2] {
    match (
        start.map(|v| sanitize_finite(v, 0.0)),
        end.map(|v| sanitize_finite(v, 0.0)),
    ) {
        (Some(s), Some(e)) => {
            let size = (bound - s - e).max(0.0);
            [size, size]
        }
        _ => [0.0, bound],
    }
}

fn resolve_positioned_axis(
    start: Option<f32>,
    end: Option<f32>,
    bound: f32,
    child_pref: f32,
) -> (f32, f32) {
    match (
        start.map(|v| sanitize_finite(v, 0.0)),
        end.map(|v| sanitize_finite(v, 0.0)),
    ) {
        (Some(s), Some(e)) => ((bound - s - e).max(0.0), s),
        (Some(s), None) => (child_pref, s),
        (None, Some(e)) => (child_pref, bound - e - child_pref),
        (None, None) => (child_pref, 0.0),
    }
}

impl Widget for StackWidget {
    type V = Stack;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, StackItem>,
        ctx: &mut Context,
    ) -> Measured {
        let child_constraints = loosen_xy(constraints);
        let mut has_aligned = false;
        let mut min = Bounds::default();
        let mut preferred = Bounds::default();
        let mut max = Bounds::default();

        children.for_each(|item, mut child| {
            if matches!(item.placement, Some(StackPlacement::Positioned { .. })) {
                return;
            }
            has_aligned = true;
            let raw = child.measure(child_constraints, ctx);
            let m = sanitize_measured(raw.min, raw.preferred, raw.max);
            min = max_bounds(min, m.min);
            preferred = max_bounds(preferred, m.preferred);
            max = max_bounds(max, m.max);
        });

        if !has_aligned {
            return Measured::exact(Bounds::default());
        }
        sanitize_measured(min, preferred, max)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, StackItem>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        let bounds = sanitize_bounds(bounds);
        let aligned_constraints = Constraints::from_max_bounds(bounds);

        children.for_each(|item, mut child| match item.placement {
            None | Some(StackPlacement::Aligned(_)) => {
                let align = match item.placement {
                    Some(StackPlacement::Aligned(a)) => a,
                    _ => self.alignment,
                };
                let raw = child.measure(aligned_constraints, ctx);
                let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                let child_bounds = m.preferred;
                let [ox, oy] = align.offset(bounds, child_bounds);
                child.layout(
                    Position {
                        bounds: child_bounds,
                        affine: Matrix4::new_translation(&Vector3::new(ox, oy, 0.0)),
                    },
                    ctx,
                );
            }
            Some(StackPlacement::Positioned {
                left,
                top,
                right,
                bottom,
            }) => {
                let c = Constraints::new(
                    positioned_axis_constraint(left, right, bounds.x),
                    positioned_axis_constraint(top, bottom, bounds.y),
                    [0.0, bounds.z],
                );
                let raw = child.measure(c, ctx);
                let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                let (w, ox) = resolve_positioned_axis(left, right, bounds.x, m.preferred.x);
                let (h, oy) = resolve_positioned_axis(top, bottom, bounds.y, m.preferred.y);
                child.layout(
                    Position {
                        bounds: Bounds::new(w, h, m.preferred.z),
                        affine: Matrix4::new_translation(&Vector3::new(ox, oy, 0.0)),
                    },
                    ctx,
                );
            }
        });

        LayoutEffect::Unchanged
    }
}

impl WidgetInput for StackWidget {}

impl WidgetRender for StackWidget {}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::context::Context;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
    use matcha_better_tree::widget::{
        Children, Dirty, Draw, LayoutEffect, MeasureChildren, Paint, TreeContext, View, Widget,
    };
    use nalgebra::Matrix4;
    use render_interface::{
        MeshDescriptor, MeshSource, TextureDescriptor, TextureExtent, TextureSource,
    };

    use super::*;

    #[derive(Clone, Default)]
    struct LeafLog {
        measures: Vec<Constraints>,
        layouts: Vec<Bounds>,
    }

    #[derive(Clone)]
    struct StackLeaf {
        key: u64,
        min: Bounds,
        preferred: Bounds,
        max: Bounds,
        clamp_to_constraints: bool,
        log: Arc<Mutex<LeafLog>>,
    }

    impl StackLeaf {
        fn fixed(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<LeafLog>>) {
            let log = Arc::new(Mutex::new(LeafLog::default()));
            (
                Self {
                    key,
                    min: Bounds::xy(w, h),
                    preferred: Bounds::xy(w, h),
                    max: Bounds::xy(w, h),
                    clamp_to_constraints: false,
                    log: Arc::clone(&log),
                },
                log,
            )
        }

        fn flexible(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<LeafLog>>) {
            let log = Arc::new(Mutex::new(LeafLog::default()));
            (
                Self {
                    key,
                    min: Bounds::default(),
                    preferred: Bounds::xy(w, h),
                    max: Bounds::xy(Constraints::UNBOUNDED, Constraints::UNBOUNDED),
                    clamp_to_constraints: true,
                    log: Arc::clone(&log),
                },
                log,
            )
        }
    }

    struct StackLeafWidget {
        view: StackLeaf,
    }

    impl View for StackLeaf {
        type W = StackLeafWidget;
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                let changed = widget.view.min != self.min
                    || widget.view.preferred != self.preferred
                    || widget.view.max != self.max
                    || widget.view.clamp_to_constraints != self.clamp_to_constraints;
                widget.view = self.clone();
                let dirty = if changed {
                    Dirty::LAYOUT | Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (
                    Box::new(StackLeafWidget { view: self.clone() }),
                    Dirty::empty(),
                )
            }
        }
    }

    impl Widget for StackLeafWidget {
        type V = StackLeaf;

        fn measure(
            &self,
            c: Constraints,
            _children: MeasureChildren<'_>,
            _ctx: &mut Context,
        ) -> Measured {
            self.view.log.lock().expect("lock").measures.push(c);
            if self.view.clamp_to_constraints {
                let p = c.clamp(self.view.preferred);
                return Measured::new(c.clamp(self.view.min), p, self.view.max);
            }
            Measured::new(self.view.min, self.view.preferred, self.view.max)
        }

        fn layout(&mut self, bounds: Bounds, _children: Children<'_>, _ctx: &mut Context) -> LayoutEffect {
            self.view.log.lock().expect("lock").layouts.push(bounds);
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for StackLeafWidget {}

    impl WidgetRender for StackLeafWidget {
        fn render(&self, _bounds: Bounds, _ctx: &mut Context) -> Draw {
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

    struct MeasureProbeParent {
        constraints: Constraints,
        child: Stack,
        measured_out: Arc<Mutex<Option<Measured>>>,
    }

    struct MeasureProbeWidget {
        constraints: Constraints,
        measured_out: Arc<Mutex<Option<Measured>>>,
    }

    impl View for MeasureProbeParent {
        type W = MeasureProbeWidget;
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
                    Box::new(MeasureProbeWidget {
                        constraints: self.constraints,
                        measured_out: Arc::clone(&self.measured_out),
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.child));
            (widget, dirty)
        }
    }

    impl Widget for MeasureProbeWidget {
        type V = MeasureProbeParent;

        fn measure(
            &self,
            _c: Constraints,
            mut children: MeasureChildren<'_>,
            ctx: &mut Context,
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
            ctx: &mut Context,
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

    impl WidgetInput for MeasureProbeWidget {}

    impl WidgetRender for MeasureProbeWidget {}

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
        assert!((obj.opacity - 1.0).abs() < 1e-6);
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
    fn empty_and_positioned_only_stack_measure_zero() {
        let (pos_leaf, _) = StackLeaf::fixed(1, 200.0, 200.0);

        let out_empty = Arc::new(Mutex::new(None));
        run_layout_and_render(
            &MeasureProbeParent {
                constraints: Constraints::new([50.0, 300.0], [50.0, 300.0], [0.0, 0.0]),
                child: Stack::new().key(1).label("empty"),
                measured_out: Arc::clone(&out_empty),
            },
            Bounds::xy(300.0, 300.0),
        );
        assert_eq!(*out_empty.lock().expect("lock"), Some(Measured::exact(Bounds::default())));

        // Positioned children do not inflate Stack's intrinsic measured size.
        let out_pos = Arc::new(Mutex::new(None));
        run_layout_and_render(
            &MeasureProbeParent {
                constraints: Constraints::new([50.0, 300.0], [50.0, 300.0], [0.0, 0.0]),
                child: Stack::new().positioned(pos_leaf, Some(10.0), Some(10.0), None, None),
                measured_out: Arc::clone(&out_pos),
            },
            Bounds::xy(300.0, 300.0),
        );
        assert_eq!(*out_pos.lock().expect("lock"), Some(Measured::exact(Bounds::default())));
    }

    #[test]
    fn stack_measure_loosens_xy_and_aggregates_aligned_children_only() {
        let (a, log_a) = StackLeaf::fixed(1, 40.0, 20.0);
        let (b, _) = StackLeaf::fixed(2, 25.0, 60.0);
        let (pos, log_pos) = StackLeaf::fixed(3, 500.0, 500.0);

        let out = Arc::new(Mutex::new(None));
        let view = MeasureProbeParent {
            constraints: Constraints::new([100.0, 300.0], [80.0, 200.0], [0.0, 10.0]),
            child: Stack::new()
                .child(a)
                .aligned(b, Alignment::BOTTOM_RIGHT)
                .positioned(pos, Some(0.0), Some(0.0), None, None),
            measured_out: Arc::clone(&out),
        };
        run_layout_and_render(&view, Bounds::new(300.0, 200.0, 10.0));
        assert_eq!(*out.lock().expect("lock"), Some(Measured::exact(Bounds::xy(40.0, 60.0))));
        // First measure was from Stack::measure with loosen_xy.
        assert_eq!(
            log_a.lock().expect("lock").measures[0],
            Constraints::new([0.0, 300.0], [0.0, 200.0], [0.0, 10.0])
        );
        // Positioned child was not measured during Stack::measure, only during Stack::layout.
        assert_eq!(log_pos.lock().expect("lock").measures.len(), 1);
    }

    #[test]
    fn stack_aligned_placements_respect_default_and_per_child_alignment() {
        let (a, _) = StackLeaf::fixed(1, 20.0, 10.0);
        let (b, _) = StackLeaf::fixed(2, 40.0, 20.0);
        let (c, _) = StackLeaf::fixed(3, 10.0, 10.0);

        let view = Stack::new()
            .alignment(Alignment::CENTER)
            .child(a)
            .aligned(b, Alignment::BOTTOM_RIGHT)
            .child_with(c, StackItem::aligned(Alignment::TOP_LEFT));

        let scene = run_layout_and_render(&view, Bounds::xy(100.0, 80.0));
        assert_eq!(object_xy(&scene, 0), (40.0, 35.0, 1));
        assert_eq!(object_xy(&scene, 1), (60.0, 60.0, 2));
        assert_eq!(object_xy(&scene, 2), (0.0, 0.0, 3));
    }

    #[test]
    fn stack_positioned_combinations_cover_all_axis_anchor_pairs() {
        let (both_pinned, log_both) = StackLeaf::flexible(1, 10.0, 10.0);
        let (start_only, log_start) = StackLeaf::fixed(2, 30.0, 20.0);
        let (end_only, log_end) = StackLeaf::fixed(3, 30.0, 20.0);
        let (neither, log_neither) = StackLeaf::fixed(4, 25.0, 15.0);
        let (negative_overhang, _) = StackLeaf::fixed(5, 16.0, 16.0);

        let view = Stack::new()
            .positioned(both_pinned, Some(10.0), Some(20.0), Some(15.0), Some(25.0))
            .positioned(start_only, Some(12.0), Some(8.0), None, None)
            .positioned(end_only, None, None, Some(10.0), Some(5.0))
            .positioned(neither, None, None, None, None)
            .positioned(negative_overhang, None, Some(-4.0), Some(-6.0), None);

        let scene = run_layout_and_render(&view, Bounds::xy(100.0, 100.0));
        // 1: both pinned -> size (100-10-15, 100-20-25) = (75, 55), offset (10, 20)
        assert_eq!(object_xy(&scene, 0), (10.0, 20.0, 1));
        assert_eq!(log_both.lock().expect("lock").layouts[0], Bounds::xy(75.0, 55.0));
        assert_eq!(
            log_both.lock().expect("lock").measures[0],
            Constraints::new([75.0, 75.0], [55.0, 55.0], [0.0, 0.0])
        );

        // 2: start only -> offset (12, 8), size (30, 20)
        assert_eq!(object_xy(&scene, 1), (12.0, 8.0, 2));
        assert_eq!(log_start.lock().expect("lock").layouts[0], Bounds::xy(30.0, 20.0));

        // 3: end only -> x = 100 - 10 - 30 = 60, y = 100 - 5 - 20 = 75
        assert_eq!(object_xy(&scene, 2), (60.0, 75.0, 3));
        assert_eq!(log_end.lock().expect("lock").layouts[0], Bounds::xy(30.0, 20.0));

        // 4: neither -> offset (0, 0)
        assert_eq!(object_xy(&scene, 3), (0.0, 0.0, 4));
        assert_eq!(log_neither.lock().expect("lock").layouts[0], Bounds::xy(25.0, 15.0));

        // 5: negative overhang -> x = 100 - (-6) - 16 = 90, y = -4
        assert_eq!(object_xy(&scene, 4), (90.0, -4.0, 5));
    }

    #[test]
    fn stack_z_index_orders_render_while_preserving_ties_and_sanitizing_non_finite() {
        let (a, _) = StackLeaf::fixed(1, 10.0, 10.0);
        let (b, _) = StackLeaf::fixed(2, 10.0, 10.0);
        let (c, _) = StackLeaf::fixed(3, 10.0, 10.0);

        let nan_item = StackItem::positioned(Some(f32::NAN), Some(f32::INFINITY), None, None);
        assert_eq!(
            nan_item.placement,
            Some(StackPlacement::Positioned {
                left: Some(0.0),
                top: Some(0.0),
                right: None,
                bottom: None,
            })
        );

        let view = Stack::new()
            .child_with_z(a, StackItem::aligned(Alignment::TOP_LEFT), 10)
            .child_with_z(b, nan_item, 1)
            .child_with_z(c, StackItem::aligned(Alignment::BOTTOM_RIGHT), 10);

        let scene = run_layout_and_render(&view, Bounds::xy(50.0, 50.0));
        // Paint order: b (z=1), a (z=10, first), c (z=10, second)
        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 2));
        assert_eq!(object_xy(&scene, 1), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 2), (40.0, 40.0, 3));
    }

    #[test]
    fn stack_key_label_z_propagation_and_update_invalidation() {
        let (a, log_a) = StackLeaf::flexible(1, 20.0, 20.0);
        let view = Stack::new().key(99).label("overlay").child(a.clone());
        assert_eq!(View::key(&view), Some(99));
        assert_eq!(View::label(&view), Some("overlay"));

        let mut ui = StandaloneUi::new();
        let env = FrameEnv::default().with_viewport_size([100.0, 100.0]);
        let bounds = Bounds::new(100.0, 100.0, 12.0);

        let v1 = Stack::new().alignment(Alignment::TOP_LEFT).child(a.clone());
        ui.update(&v1, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        assert_eq!(log_a.lock().expect("lock").measures.len(), 1);
        assert_eq!(log_a.lock().expect("lock").measures[0].z, [0.0, 12.0]);
        let s1 = ui.render(env).expect("render");
        assert_eq!(object_xy(&s1, 0), (0.0, 0.0, 1));

        // Identical Stack alignment -> cached layout preserved, child not re-measured.
        let v2 = Stack::new().alignment(Alignment::TOP_LEFT).child(a.clone());
        ui.update(&v2, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        assert_eq!(log_a.lock().expect("lock").measures.len(), 1);

        // Changed Stack alignment -> Dirty::LAYOUT -> re-layouts and centers child.
        let v3 = Stack::new().alignment(Alignment::CENTER).child(a);
        ui.update(&v3, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let s3 = ui.render(env).expect("render");
        assert_eq!(object_xy(&s3, 0), (40.0, 40.0, 1));
    }
}
