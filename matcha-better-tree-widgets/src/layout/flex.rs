//! Linear multi-child container (`Row` / `Column`) using [`Axis`](crate::metrics::Axis).
//!
//! The internal `Widget` state (`FlexWidget`) is kept private behind [`View::build`]
//! returning `impl Widget<V = Self>` so callers construct only declarative [`Flex`] views
//! and cannot bypass `matcha-better-tree` reconciliation, cache invalidation, or retained
//! child-link ownership.

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{AnyView, Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    Axis, AxisMeasured, CrossAlign, MainAlign, sanitize_limit, sanitize_measured,
    sanitize_non_negative,
};

const EPSILON: f32 = 1e-4;

/// Sizing strategy for a child inside [`Flex`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlexSizing {
    /// Base is child's preferred; surplus grows up to `child.max`, deficit shrinks down to `child.min`.
    Content { grow: f32, shrink: f32 },
    /// Slot-driven expansion with `basis = 0.0` and unbounded headroom (`child.max` ignored).
    ///
    /// Divides remaining main space (after non-`Expand` children take their preferred bases)
    /// by weight ratio. When mixed with [`FlexSizing::Content`] children that have `grow > 0.0`,
    /// both compete in the same surplus water-filling pass by weight: the `Content` child starts
    /// from its preferred basis (capped at `child.max`), while `Expand` starts from `0.0` with no
    /// upper cap.
    Expand(f32),
}

impl Default for FlexSizing {
    fn default() -> Self {
        Self::fixed()
    }
}

impl FlexSizing {
    /// Non-growing, non-shrinking content sizing (`grow: 0.0`, `shrink: 0.0`).
    #[must_use]
    pub const fn fixed() -> Self {
        Self::Content {
            grow: 0.0,
            shrink: 0.0,
        }
    }

    /// Content sizing that grows with weight `grow` and does not shrink.
    #[must_use]
    pub fn grow(grow: f32) -> Self {
        Self::Content {
            grow: sanitize_non_negative(grow),
            shrink: 0.0,
        }
    }

    /// Content sizing that shrinks with weight `shrink` and does not grow.
    #[must_use]
    pub fn shrink(shrink: f32) -> Self {
        Self::Content {
            grow: 0.0,
            shrink: sanitize_non_negative(shrink),
        }
    }

    /// Content sizing with both `grow` and `shrink` weights.
    #[must_use]
    pub fn flexible(grow: f32, shrink: f32) -> Self {
        Self::Content {
            grow: sanitize_non_negative(grow),
            shrink: sanitize_non_negative(shrink),
        }
    }

    /// Slot-driven expansion dividing remaining main-axis space by `weight`.
    #[must_use]
    pub fn expand(weight: f32) -> Self {
        Self::Expand(sanitize_non_negative(weight))
    }
}

/// Per-child layout metadata stored by [`Flex`] on each child link.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlexItem {
    pub sizing: FlexSizing,
    pub align: Option<CrossAlign>,
}

impl FlexItem {
    /// Sets content grow weight (preserving `shrink` if already [`FlexSizing::Content`]).
    #[must_use]
    pub fn grow(mut self, grow: f32) -> Self {
        let grow = sanitize_non_negative(grow);
        let shrink = match self.sizing {
            FlexSizing::Content { shrink, .. } => sanitize_non_negative(shrink),
            FlexSizing::Expand(_) => 0.0,
        };
        self.sizing = FlexSizing::Content { grow, shrink };
        self
    }

    /// Sets content shrink weight (preserving `grow` if already [`FlexSizing::Content`]).
    #[must_use]
    pub fn shrink(mut self, shrink: f32) -> Self {
        let shrink = sanitize_non_negative(shrink);
        let grow = match self.sizing {
            FlexSizing::Content { grow, .. } => sanitize_non_negative(grow),
            FlexSizing::Expand(_) => 0.0,
        };
        self.sizing = FlexSizing::Content { grow, shrink };
        self
    }

    /// Sets slot-driven [`FlexSizing::Expand`] weight.
    #[must_use]
    pub fn expand(mut self, weight: f32) -> Self {
        self.sizing = FlexSizing::expand(weight);
        self
    }

    /// Overrides the container's default [`CrossAlign`] for this child.
    #[must_use]
    pub fn align(mut self, align: CrossAlign) -> Self {
        self.align = Some(align);
        self
    }
}

struct FlexChild {
    view: Box<dyn AnyView>,
    item: FlexItem,
    z_index: i32,
}

/// Declarative linear container arranging children along [`Axis::Horizontal`] or [`Axis::Vertical`].
pub struct Flex {
    axis: Axis,
    gap: f32,
    main_align: MainAlign,
    cross_align: CrossAlign,
    children: Vec<FlexChild>,
    key: Option<u64>,
    label: Option<String>,
}

impl Flex {
    /// Creates an empty [`Flex`] container along `axis`.
    #[must_use]
    pub fn new(axis: Axis) -> Self {
        Self {
            axis,
            gap: 0.0,
            main_align: MainAlign::Start,
            cross_align: CrossAlign::Start,
            children: Vec::new(),
            key: None,
            label: None,
        }
    }

    /// Creates a horizontal [`Flex`] (`Axis::Horizontal`).
    #[must_use]
    pub fn row() -> Self {
        Self::new(Axis::Horizontal)
    }

    /// Creates a vertical [`Flex`] (`Axis::Vertical`).
    #[must_use]
    pub fn column() -> Self {
        Self::new(Axis::Vertical)
    }

    /// Sets the inter-child gap along the main axis (sanitized to finite non-negative).
    #[must_use]
    pub fn gap(mut self, gap: f32) -> Self {
        self.gap = sanitize_non_negative(gap);
        self
    }

    /// Sets main-axis space distribution.
    #[must_use]
    pub fn main_align(mut self, align: MainAlign) -> Self {
        self.main_align = align;
        self
    }

    /// Sets default cross-axis alignment for children without an explicit [`FlexItem::align`].
    #[must_use]
    pub fn cross_align(mut self, align: CrossAlign) -> Self {
        self.cross_align = align;
        self
    }

    /// Appends a child with default [`FlexItem`].
    #[must_use]
    pub fn child(self, view: impl View) -> Self {
        self.child_with(view, FlexItem::default())
    }

    /// Appends a child with explicit [`FlexItem`] settings.
    #[must_use]
    pub fn child_with(self, view: impl View, item: FlexItem) -> Self {
        self.child_with_z(view, item, 0)
    }

    /// Appends an expanding child with weight `weight`.
    #[must_use]
    pub fn expand(self, view: impl View, weight: f32) -> Self {
        self.child_with(view, FlexItem::default().expand(weight))
    }

    /// Appends a child with explicit [`FlexItem`] settings and stacking `z_index`.
    #[must_use]
    pub fn child_with_z(mut self, view: impl View, item: FlexItem, z_index: i32) -> Self {
        self.children.push(FlexChild {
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

/// Shorthand for [`Flex::row`].
#[must_use]
pub fn row() -> Flex {
    Flex::row()
}

/// Shorthand for [`Flex::column`].
#[must_use]
pub fn column() -> Flex {
    Flex::column()
}

impl View for Flex {
    type ChildData = FlexItem;

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        FlexWidget {
            axis: self.axis,
            gap: self.gap,
            main_align: self.main_align,
            cross_align: self.cross_align,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, Self::ChildData>) {
        for child in &self.children {
            children.child_with_z_index(&*child.view, child.item, child.z_index);
        }
    }
}

struct FlexWidget {
    axis: Axis,
    gap: f32,
    main_align: MainAlign,
    cross_align: CrossAlign,
}

struct ChildPass {
    item: FlexItem,
    eff_align: CrossAlign,
    min_main: f32,
    pref_main: f32,
    max_main: f32,
    cross: AxisMeasured,
    z: AxisMeasured,
    assigned_main: f32,
}

struct WaterSlot {
    weight: f32,
    headroom: f32,
    allocated: f32,
    frozen: bool,
}

/// Distributes `budget >= 0.0` across weighted slots capped by `headroom` via water-filling.
fn water_fill(budget: f32, slots: &mut [WaterSlot]) {
    let mut remaining = budget;
    let max_iters = slots.len() + 1;
    for _ in 0..max_iters {
        if remaining <= EPSILON {
            break;
        }
        let total_weight: f32 = slots
            .iter()
            .filter(|slot| !slot.frozen)
            .map(|slot| slot.weight)
            .sum();
        if total_weight <= 0.0 {
            break;
        }
        let mut used = 0.0;
        for slot in slots.iter_mut() {
            if slot.frozen {
                continue;
            }
            let share = remaining * (slot.weight / total_weight);
            let next = slot.allocated + share;
            if slot.headroom.is_finite() && next >= slot.headroom {
                let delta = (slot.headroom - slot.allocated).max(0.0);
                slot.allocated = slot.headroom;
                slot.frozen = true;
                used += delta;
            } else {
                slot.allocated = next;
                used += share;
            }
        }
        remaining = (remaining - used).max(0.0);
    }
}

/// Resolves `assigned_main` for every child in `passes` given `available_main` (gaps excluded).
fn allocate_main(available_main: f32, passes: &mut [ChildPass]) {
    for p in passes.iter_mut() {
        p.assigned_main = match p.item.sizing {
            FlexSizing::Content { .. } => p.pref_main,
            FlexSizing::Expand(_) => 0.0,
        };
    }

    let base_sum: f32 = passes.iter().map(|p| p.assigned_main).sum();
    let delta = available_main - base_sum;

    if delta > 0.0 {
        let mut slots: Vec<WaterSlot> = passes
            .iter()
            .map(|p| {
                let (weight, headroom) = match p.item.sizing {
                    FlexSizing::Content { grow, .. } => {
                        let w = sanitize_non_negative(grow);
                        let room = if p.max_main.is_finite() {
                            (p.max_main - p.assigned_main).max(0.0)
                        } else {
                            f32::INFINITY
                        };
                        (w, room)
                    }
                    FlexSizing::Expand(w) => (sanitize_non_negative(w), f32::INFINITY),
                };
                WaterSlot {
                    weight,
                    headroom,
                    allocated: 0.0,
                    frozen: weight <= 0.0 || headroom <= 0.0,
                }
            })
            .collect();
        water_fill(delta, &mut slots);
        for (p, slot) in passes.iter_mut().zip(slots) {
            p.assigned_main += slot.allocated;
        }
    } else if delta < 0.0 {
        let mut slots: Vec<WaterSlot> = passes
            .iter()
            .map(|p| {
                let (weight, headroom) = match p.item.sizing {
                    FlexSizing::Content { shrink, .. } => (
                        sanitize_non_negative(shrink),
                        (p.assigned_main - p.min_main).max(0.0),
                    ),
                    FlexSizing::Expand(_) => (0.0, 0.0),
                };
                WaterSlot {
                    weight,
                    headroom,
                    allocated: 0.0,
                    frozen: weight <= 0.0 || headroom <= 0.0,
                }
            })
            .collect();
        water_fill(-delta, &mut slots);
        for (p, slot) in passes.iter_mut().zip(slots) {
            p.assigned_main -= slot.allocated;
        }
    }
}

impl Widget for FlexWidget {
    type V = Flex;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let changed = self.axis != view.axis
            || self.gap != view.gap
            || self.main_align != view.main_align
            || self.cross_align != view.cross_align;
        self.axis = view.axis;
        self.gap = view.gap;
        self.main_align = view.main_align;
        self.cross_align = view.cross_align;
        if changed {
            Dirty::LAYOUT
        } else {
            Dirty::empty()
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, FlexItem>,
        ctx: &mut Context,
    ) -> Measured {
        let count = children.len();
        if count == 0 {
            return Measured::exact(Bounds::default());
        }

        let main_limit = sanitize_limit(self.axis.main_range(constraints)[1]);
        let cross_limit = sanitize_limit(self.axis.cross_range(constraints)[1]);
        let total_gap = self.gap * count.saturating_sub(1) as f32;
        let pass1_main_max = if main_limit.is_finite() {
            (main_limit - total_gap).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let child_constraints = self.axis.constraints(
            [0.0, pass1_main_max],
            [0.0, cross_limit],
            constraints.z,
        );

        let mut passes = Vec::with_capacity(count);
        let mut main_min = 0.0f32;
        let mut main_max = 0.0f32;
        let mut main_max_unbounded = false;

        children.for_each(|&item, mut child| {
            let raw = child.measure(child_constraints, ctx);
            let m = sanitize_measured(raw.min, raw.preferred, raw.max);
            let c_main = self.axis.main_measured(m);
            let c_cross = self.axis.cross_measured(m);
            let c_z = AxisMeasured::sanitized(m.min.z, m.preferred.z, m.max.z);

            match item.sizing {
                FlexSizing::Content { grow, shrink } => {
                    let grow = sanitize_non_negative(grow);
                    let shrink = sanitize_non_negative(shrink);
                    main_min += if shrink > 0.0 {
                        c_main.min
                    } else {
                        c_main.preferred
                    };
                    if grow > 0.0 {
                        if c_main.max.is_finite() {
                            main_max += c_main.max;
                        } else {
                            main_max_unbounded = true;
                        }
                    } else {
                        main_max += c_main.preferred;
                    }
                }
                FlexSizing::Expand(w) => {
                    let w = sanitize_non_negative(w);
                    if w > 0.0 {
                        main_max_unbounded = true;
                    }
                }
            }

            passes.push(ChildPass {
                item,
                eff_align: item.align.unwrap_or(self.cross_align),
                min_main: c_main.min,
                pref_main: c_main.preferred,
                max_main: c_main.max,
                cross: c_cross,
                z: c_z,
                assigned_main: 0.0,
            });
        });

        let main_pref = if main_limit.is_finite() {
            allocate_main(pass1_main_max, &mut passes);

            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let p = &mut passes[idx];
                idx += 1;
                if p.assigned_main < p.pref_main || (p.assigned_main - p.pref_main).abs() > EPSILON
                {
                    let refine_c = self.axis.constraints(
                        [p.assigned_main, p.assigned_main],
                        [0.0, cross_limit],
                        constraints.z,
                    );
                    let raw = child.measure(refine_c, ctx);
                    let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                    p.cross = self.axis.cross_measured(m);
                    p.z = AxisMeasured::sanitized(m.min.z, m.preferred.z, m.max.z);
                }
            });

            passes.iter().map(|p| p.assigned_main).sum::<f32>() + total_gap
        } else {
            let mut content_sum = 0.0f32;
            let mut expand_weight_sum = 0.0f32;
            let mut max_expand_unit = 0.0f32;
            for p in &passes {
                match p.item.sizing {
                    FlexSizing::Expand(w) => {
                        let w = sanitize_non_negative(w);
                        if w > 0.0 {
                            expand_weight_sum += w;
                            max_expand_unit = max_expand_unit.max(p.pref_main / w);
                        }
                    }
                    FlexSizing::Content { .. } => {
                        content_sum += p.pref_main;
                    }
                }
            }
            content_sum + max_expand_unit * expand_weight_sum + total_gap
        };

        let mut cross_min = 0.0f32;
        let mut cross_pref = 0.0f32;
        let mut cross_max = 0.0f32;
        let mut z_min = 0.0f32;
        let mut z_pref = 0.0f32;
        let mut z_max = 0.0f32;

        for p in &passes {
            cross_min = cross_min.max(p.cross.min);
            cross_pref = cross_pref.max(p.cross.preferred);
            cross_max = cross_max.max(p.cross.max);
            z_min = z_min.max(p.z.min);
            z_pref = z_pref.max(p.z.preferred);
            z_max = z_max.max(p.z.max);
        }

        let main = AxisMeasured::sanitized(
            main_min + total_gap,
            main_pref,
            if main_max_unbounded {
                Constraints::UNBOUNDED
            } else {
                main_max + total_gap
            },
        );
        let cross = AxisMeasured::sanitized(cross_min, cross_pref, cross_max);
        let z = AxisMeasured::sanitized(z_min, z_pref, z_max);
        self.axis.measured(main, cross, z)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, FlexItem>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        let n = children.len();
        if n == 0 {
            return LayoutEffect::Unchanged;
        }

        let main_bound = sanitize_non_negative(self.axis.main_of(bounds));
        let cross_size = sanitize_non_negative(self.axis.cross_of(bounds));
        let z_limit = sanitize_non_negative(bounds.z);
        let total_gap = self.gap * (n - 1) as f32;
        let available_main = (main_bound - total_gap).max(0.0);

        let mut passes = Vec::with_capacity(n);
        children.for_each(|&item, mut child| {
            let eff_align = item.align.unwrap_or(self.cross_align);
            let cross_range = if eff_align == CrossAlign::Stretch {
                [cross_size, cross_size]
            } else {
                [0.0, cross_size]
            };
            let child_c = self
                .axis
                .constraints([0.0, available_main], cross_range, [0.0, z_limit]);
            let raw = child.measure(child_c, ctx);
            let m = sanitize_measured(raw.min, raw.preferred, raw.max);
            let c_main = self.axis.main_measured(m);
            let c_cross = self.axis.cross_measured(m);
            let c_z = AxisMeasured::sanitized(m.min.z, m.preferred.z, m.max.z);
            passes.push(ChildPass {
                item,
                eff_align,
                min_main: c_main.min,
                pref_main: c_main.preferred,
                max_main: c_main.max,
                cross: c_cross,
                z: c_z,
                assigned_main: 0.0,
            });
        });

        allocate_main(available_main, &mut passes);

        let total_allocated_main: f32 = passes.iter().map(|p| p.assigned_main).sum();
        let dist = self
            .main_align
            .distribute(main_bound, total_allocated_main, n, self.gap);
        let mut cursor = dist.start_offset;
        let mut idx = 0usize;

        children.for_each(|_, mut child| {
            let p = &passes[idx];
            idx += 1;

            let (final_pref_cross, child_z) = if p.assigned_main < p.pref_main
                || (p.assigned_main - p.pref_main).abs() > EPSILON
            {
                let cross_range = if p.eff_align == CrossAlign::Stretch {
                    [cross_size, cross_size]
                } else {
                    [0.0, cross_size]
                };
                let refine_c = self.axis.constraints(
                    [p.assigned_main, p.assigned_main],
                    cross_range,
                    [0.0, z_limit],
                );
                let raw = child.measure(refine_c, ctx);
                let m = sanitize_measured(raw.min, raw.preferred, raw.max);
                (self.axis.cross_measured(m).preferred, m.preferred.z)
            } else {
                (p.cross.preferred, p.z.preferred)
            };

            let assigned_cross = if p.eff_align == CrossAlign::Stretch {
                cross_size
            } else {
                final_pref_cross
            };

            let cross_offset = match p.eff_align {
                CrossAlign::Start | CrossAlign::Stretch => 0.0,
                CrossAlign::Center => (cross_size - assigned_cross) * 0.5,
                CrossAlign::End => cross_size - assigned_cross,
            };

            let origin = self.axis.bounds(cursor, cross_offset, 0.0);
            let child_bounds = self.axis.bounds(p.assigned_main, assigned_cross, child_z);
            child.layout(
                Position {
                    bounds: child_bounds,
                    affine: Matrix4::new_translation(&Vector3::new(origin.x, origin.y, 0.0)),
                },
                ctx,
            );
            cursor += p.assigned_main + dist.gap;
        });

        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context) -> Draw {
        Draw::default()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::context::{BuildContext, Context};
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
    use matcha_better_tree::pass::{layout, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{Children, Dirty, Draw, LayoutEffect, MeasureChildren, Paint, View, Widget};
    use nalgebra::Matrix4;
    use render_interface::{
        MeshDescriptor, MeshSource, TextureDescriptor, TextureExtent, TextureSource,
    };

    use super::*;

    #[derive(Clone, Default)]
    struct ProbeLog {
        measures: Vec<Constraints>,
        layouts: Vec<Bounds>,
    }

    #[derive(Clone)]
    struct BoxLeaf {
        key: u64,
        min: Bounds,
        preferred: Bounds,
        max: Bounds,
        height_for_width: bool,
        log: Arc<Mutex<ProbeLog>>,
    }

    impl BoxLeaf {
        fn fixed(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<ProbeLog>>) {
            Self::ranged(
                key,
                Bounds::xy(w, h),
                Bounds::xy(w, h),
                Bounds::xy(w, h),
            )
        }

        fn ranged(
            key: u64,
            min: Bounds,
            preferred: Bounds,
            max: Bounds,
        ) -> (Self, Arc<Mutex<ProbeLog>>) {
            let log = Arc::new(Mutex::new(ProbeLog::default()));
            (
                Self {
                    key,
                    min,
                    preferred,
                    max,
                    height_for_width: false,
                    log: Arc::clone(&log),
                },
                log,
            )
        }

        fn wrapping(key: u64) -> (Self, Arc<Mutex<ProbeLog>>) {
            let log = Arc::new(Mutex::new(ProbeLog::default()));
            (
                Self {
                    key,
                    min: Bounds::xy(20.0, 20.0),
                    preferred: Bounds::xy(100.0, 20.0),
                    max: Bounds::xy(200.0, 20.0),
                    height_for_width: true,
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
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            BoxLeafWidget { view: self.clone() }
        }
    }

    impl Widget for BoxLeafWidget {
        type V = BoxLeaf;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            let changed = self.view.min != view.min
                || self.view.preferred != view.preferred
                || self.view.max != view.max
                || self.view.height_for_width != view.height_for_width;
            self.view = view.clone();
            if changed {
                Dirty::LAYOUT | Dirty::RENDER
            } else {
                Dirty::empty()
            }
        }

        fn measure(&self, c: Constraints, _children: MeasureChildren<'_>, _ctx: &mut Context) -> Measured {
            self.view.log.lock().expect("lock").measures.push(c);
            if self.view.height_for_width {
                // Models area-preserving wrapped text: area = 2000 when width is bounded.
                let width = if c.x[1].is_finite() {
                    c.x[1].max(20.0)
                } else {
                    100.0
                };
                let height = (2000.0 / width).ceil();
                return Measured::new(
                    Bounds::xy(20.0, height),
                    Bounds::xy(width, height),
                    Bounds::xy(200.0, height),
                );
            }
            Measured::new(self.view.min, self.view.preferred, self.view.max)
        }

        fn layout(&mut self, bounds: Bounds, _children: Children<'_>, _ctx: &mut Context) -> LayoutEffect {
            self.view.log.lock().expect("lock").layouts.push(bounds);
            LayoutEffect::Unchanged
        }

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
        child: Flex,
        measured_out: Arc<Mutex<Option<Measured>>>,
    }

    struct MeasureProbeWidget {
        constraints: Constraints,
        measured_out: Arc<Mutex<Option<Measured>>>,
    }

    impl View for MeasureProbeParent {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureProbeWidget {
                constraints: self.constraints,
                measured_out: Arc::clone(&self.measured_out),
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    impl Widget for MeasureProbeWidget {
        type V = MeasureProbeParent;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.constraints = view.constraints;
            self.measured_out = Arc::clone(&view.measured_out);
            Dirty::LAYOUT
        }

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

        fn render(&self, _bounds: Bounds, _ctx: &mut Context) -> Draw {
            Draw::default()
        }
    }

    fn run_layout_and_render(view: &impl View, bounds: Bounds) -> render_interface::Scene {
        let mut tree = Tree::new();
        let mut services = Services::new();
        let env = FrameEnv::default().with_viewport_size([bounds.x, bounds.y]);
        tree.update(view, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        render::render(&mut tree, env, &mut services).expect("render succeeds")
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
    fn empty_flex_measures_zero_and_layouts_cleanly() {
        let out = Arc::new(Mutex::new(None));
        let probe = MeasureProbeParent {
            constraints: Constraints::from_max_size([300.0, 200.0]),
            child: row().gap(12.0).key(1).label("empty"),
            measured_out: Arc::clone(&out),
        };
        let scene = run_layout_and_render(&probe, Bounds::xy(300.0, 200.0));
        assert_eq!(*out.lock().expect("lock"), Some(Measured::exact(Bounds::default())));
        assert!(scene.phases[0].objects.is_empty());
    }

    #[test]
    fn row_and_column_measure_aggregates_min_pref_max_and_unbounded() {
        let (a, _) = BoxLeaf::ranged(1, Bounds::xy(10.0, 20.0), Bounds::xy(30.0, 40.0), Bounds::xy(50.0, 60.0));
        let (b, _) = BoxLeaf::ranged(2, Bounds::xy(15.0, 10.0), Bounds::xy(25.0, 50.0), Bounds::xy(35.0, 80.0));

        // Fixed (grow=0, shrink=0) children cannot grow or shrink in layout, so main min/pref/max all equal sum(pref) + gap.
        let out_fixed = Arc::new(Mutex::new(None));
        let fixed_probe = MeasureProbeParent {
            constraints: Constraints::unbounded(),
            child: row().gap(10.0).child(a.clone()).child(b.clone()),
            measured_out: Arc::clone(&out_fixed),
        };
        run_layout_and_render(&fixed_probe, Bounds::xy(200.0, 200.0));
        assert_eq!(
            *out_fixed.lock().expect("lock"),
            Some(Measured::new(
                Bounds::xy(65.0, 20.0),
                Bounds::xy(65.0, 50.0),
                Bounds::xy(65.0, 80.0),
            ))
        );

        // Expand(w > 0) contributes 0 to main_min and makes main_max UNBOUNDED; column flips axes.
        let out_grow = Arc::new(Mutex::new(None));
        let grow_probe = MeasureProbeParent {
            constraints: Constraints::unbounded(),
            child: column()
                .gap(5.0)
                .child_with(a, FlexItem::default().grow(1.0))
                .expand(b, 2.0),
            measured_out: Arc::clone(&out_grow),
        };
        run_layout_and_render(&grow_probe, Bounds::xy(200.0, 200.0));
        assert_eq!(
            *out_grow.lock().expect("lock"),
            Some(Measured::new(
                Bounds::xy(15.0, 45.0),
                Bounds::xy(30.0, 95.0),
                Bounds::xy(50.0, Constraints::UNBOUNDED),
            ))
        );
    }

    #[test]
    fn measure_finite_max_content_grow_reports_finite_main_max() {
        let (a, _) = BoxLeaf::ranged(1, Bounds::xy(10.0, 10.0), Bounds::xy(20.0, 10.0), Bounds::xy(40.0, 10.0));
        let (b, _) = BoxLeaf::ranged(2, Bounds::xy(10.0, 10.0), Bounds::xy(30.0, 15.0), Bounds::xy(60.0, 20.0));

        let out_finite = Arc::new(Mutex::new(None));
        let finite_probe = MeasureProbeParent {
            constraints: Constraints::unbounded(),
            child: row()
                .gap(5.0)
                .child_with(a.clone(), FlexItem::default().grow(1.0))
                .child_with(b, FlexItem::default().grow(2.0)),
            measured_out: Arc::clone(&out_finite),
        };
        run_layout_and_render(&finite_probe, Bounds::xy(200.0, 100.0));
        assert_eq!(
            *out_finite.lock().expect("lock"),
            Some(Measured::new(
                Bounds::xy(55.0, 10.0),
                Bounds::xy(55.0, 15.0),
                Bounds::xy(105.0, 20.0),
            ))
        );

        // When a growing Content child itself has UNBOUNDED max, Flex reports UNBOUNDED main_max.
        let (unbounded_child, _) = BoxLeaf::ranged(
            3,
            Bounds::xy(10.0, 10.0),
            Bounds::xy(30.0, 10.0),
            Bounds::xy(Constraints::UNBOUNDED, 10.0),
        );
        let out_unbounded = Arc::new(Mutex::new(None));
        let unbounded_probe = MeasureProbeParent {
            constraints: Constraints::unbounded(),
            child: row()
                .child_with(a, FlexItem::default().grow(1.0))
                .child_with(unbounded_child, FlexItem::default().grow(1.0)),
            measured_out: Arc::clone(&out_unbounded),
        };
        run_layout_and_render(&unbounded_probe, Bounds::xy(200.0, 100.0));
        assert_eq!(
            out_unbounded.lock().expect("lock").map(|m| m.max.x),
            Some(Constraints::UNBOUNDED)
        );
    }

    #[test]
    fn measure_non_growing_unbounded_child_reports_preferred_max() {
        let (unbounded_child, _) = BoxLeaf::ranged(
            1,
            Bounds::xy(10.0, 10.0),
            Bounds::xy(35.0, 20.0),
            Bounds::xy(Constraints::UNBOUNDED, 20.0),
        );
        let out = Arc::new(Mutex::new(None));
        let probe = MeasureProbeParent {
            constraints: Constraints::unbounded(),
            child: row().child(unbounded_child),
            measured_out: Arc::clone(&out),
        };
        run_layout_and_render(&probe, Bounds::xy(200.0, 100.0));
        assert_eq!(
            *out.lock().expect("lock"),
            Some(Measured::new(
                Bounds::xy(35.0, 10.0),
                Bounds::xy(35.0, 20.0),
                Bounds::xy(35.0, 20.0),
            ))
        );
    }

    #[test]
    fn measure_shrink_zero_vs_positive_controls_main_min() {
        let (leaf, _) = BoxLeaf::ranged(
            1,
            Bounds::xy(10.0, 20.0),
            Bounds::xy(50.0, 20.0),
            Bounds::xy(100.0, 20.0),
        );

        let out_no_shrink = Arc::new(Mutex::new(None));
        run_layout_and_render(
            &MeasureProbeParent {
                constraints: Constraints::unbounded(),
                child: row().child(leaf.clone()),
                measured_out: Arc::clone(&out_no_shrink),
            },
            Bounds::xy(200.0, 100.0),
        );
        assert_eq!(
            out_no_shrink.lock().expect("lock").map(|m| m.min.x),
            Some(50.0)
        );

        let out_shrink = Arc::new(Mutex::new(None));
        run_layout_and_render(
            &MeasureProbeParent {
                constraints: Constraints::unbounded(),
                child: row().child_with(leaf, FlexItem::default().shrink(1.0)),
                measured_out: Arc::clone(&out_shrink),
            },
            Bounds::xy(200.0, 100.0),
        );
        assert_eq!(
            out_shrink.lock().expect("lock").map(|m| m.min.x),
            Some(10.0)
        );
    }

    #[test]
    fn measure_finite_main_max_wrapping_child_reports_wrapped_cross_size() {
        let (fixed, _) = BoxLeaf::fixed(1, 20.0, 10.0);
        let (wrap, _) = BoxLeaf::wrapping(2);

        // Under finite x: [0, 70], fixed takes 20 and expand(wrap) gets 50 -> wrapped height = ceil(2000/50) = 40.
        let out_bounded = Arc::new(Mutex::new(None));
        run_layout_and_render(
            &MeasureProbeParent {
                constraints: Constraints::new([0.0, 70.0], [0.0, 200.0], [0.0, 0.0]),
                child: row().child(fixed.clone()).expand(wrap.clone(), 1.0),
                measured_out: Arc::clone(&out_bounded),
            },
            Bounds::xy(70.0, 200.0),
        );
        assert_eq!(
            *out_bounded.lock().expect("lock"),
            Some(Measured::new(
                Bounds::xy(20.0, 40.0),
                Bounds::xy(70.0, 40.0),
                Bounds::xy(Constraints::UNBOUNDED, 40.0),
            ))
        );

        // Under UNBOUNDED main, wrap measures unconstrained -> width=100, height=20.
        let out_unbounded = Arc::new(Mutex::new(None));
        run_layout_and_render(
            &MeasureProbeParent {
                constraints: Constraints::new([0.0, Constraints::UNBOUNDED], [0.0, 200.0], [0.0, 0.0]),
                child: row().child(fixed).expand(wrap, 1.0),
                measured_out: Arc::clone(&out_unbounded),
            },
            Bounds::xy(200.0, 200.0),
        );
        assert_eq!(
            *out_unbounded.lock().expect("lock"),
            Some(Measured::new(
                Bounds::xy(20.0, 20.0),
                Bounds::xy(120.0, 20.0),
                Bounds::xy(Constraints::UNBOUNDED, 20.0),
            ))
        );
    }

    #[test]
    fn main_align_variants_and_gap_in_row() {
        let (a, log_a) = BoxLeaf::fixed(1, 20.0, 10.0);
        let (b, log_b) = BoxLeaf::fixed(2, 30.0, 10.0);

        let cases = [
            (MainAlign::Start, 10.0, (0.0, 0.0), (30.0, 0.0)),
            (MainAlign::Center, 10.0, (20.0, 0.0), (50.0, 0.0)),
            (MainAlign::End, 10.0, (40.0, 0.0), (70.0, 0.0)),
            (MainAlign::SpaceBetween, 10.0, (0.0, 0.0), (70.0, 0.0)),
            (MainAlign::SpaceAround, 0.0, (12.5, 0.0), (57.5, 0.0)),
            (MainAlign::SpaceEvenly, 0.0, (50.0 / 3.0, 0.0), (50.0 / 3.0 * 2.0 + 20.0, 0.0)),
        ];

        for (align, gap, exp_a, exp_b) in cases {
            let scene = run_layout_and_render(
                &row()
                    .gap(gap)
                    .main_align(align)
                    .child(a.clone())
                    .child(b.clone()),
                Bounds::xy(100.0, 50.0),
            );
            let (ax, ay, ta) = object_xy(&scene, 0);
            let (bx, by, tb) = object_xy(&scene, 1);
            assert_eq!(ta, 1);
            assert_eq!(tb, 2);
            assert!((ax - exp_a.0).abs() < 1e-4 && (ay - exp_a.1).abs() < 1e-4, "{align:?}: a=({ax},{ay})");
            assert!((bx - exp_b.0).abs() < 1e-4 && (by - exp_b.1).abs() < 1e-4, "{align:?}: b=({bx},{by})");
        }
        assert_eq!(log_a.lock().expect("lock").layouts.last(), Some(&Bounds::xy(20.0, 10.0)));
        assert_eq!(log_b.lock().expect("lock").layouts.last(), Some(&Bounds::xy(30.0, 10.0)));
    }

    #[test]
    fn cross_align_start_center_end_stretch_and_item_override() {
        let (a, log_a) = BoxLeaf::fixed(1, 20.0, 10.0);
        let (b, log_b) = BoxLeaf::fixed(2, 20.0, 30.0);
        let (c, log_c) = BoxLeaf::fixed(3, 20.0, 20.0);
        let (d, log_d) = BoxLeaf::fixed(4, 20.0, 10.0);

        let view = row()
            .cross_align(CrossAlign::Center)
            .child_with(a, FlexItem::default().align(CrossAlign::Start))
            .child(b)
            .child_with(c, FlexItem::default().align(CrossAlign::End))
            .child_with(d, FlexItem::default().align(CrossAlign::Stretch));

        let scene = run_layout_and_render(&view, Bounds::xy(200.0, 100.0));
        assert_eq!(object_xy(&scene, 0), (0.0, 0.0, 1));
        assert_eq!(object_xy(&scene, 1), (20.0, 35.0, 2));
        assert_eq!(object_xy(&scene, 2), (40.0, 80.0, 3));
        assert_eq!(object_xy(&scene, 3), (60.0, 0.0, 4));

        assert_eq!(log_a.lock().expect("lock").layouts[0], Bounds::xy(20.0, 10.0));
        assert_eq!(log_b.lock().expect("lock").layouts[0], Bounds::xy(20.0, 30.0));
        assert_eq!(log_c.lock().expect("lock").layouts[0], Bounds::xy(20.0, 20.0));
        assert_eq!(log_d.lock().expect("lock").layouts[0], Bounds::xy(20.0, 100.0));
    }

    #[test]
    fn water_filling_grow_caps_at_max_and_redistributes_to_expand() {
        // Available = 200, gap = 0.
        // A: Content { grow: 1.0 }, pref=20, max=40 (headroom=20)
        // B: Content { grow: 1.0 }, pref=20, max=80 (headroom=60)
        // C: Expand(1.0), pref=10, max=30 (Expand is NOT capped by child.max!)
        // Base = 20 + 20 + 0 = 40 -> delta = 160.
        // Iter 1: shares = 53.33 each -> A hits 40 (+20, frozen), B gets +53.33 (73.33), C gets +53.33 (53.33). Remaining = 33.33.
        // Iter 2: B & C share 33.33 -> 16.67 each -> B hits 80 (+6.67, frozen), C gets +16.67 (70.0). Remaining = 10.0.
        // Iter 3: C gets +10.0 -> 80.0.
        // Final: A=40, B=80, C=80.
        let (a, log_a) = BoxLeaf::ranged(1, Bounds::xy(10.0, 10.0), Bounds::xy(20.0, 10.0), Bounds::xy(40.0, 10.0));
        let (b, log_b) = BoxLeaf::ranged(2, Bounds::xy(10.0, 10.0), Bounds::xy(20.0, 10.0), Bounds::xy(80.0, 10.0));
        let (c, log_c) = BoxLeaf::ranged(3, Bounds::xy(10.0, 10.0), Bounds::xy(10.0, 10.0), Bounds::xy(30.0, 10.0));

        let view = row()
            .child_with(a, FlexItem::default().grow(1.0))
            .child_with(b, FlexItem::default().grow(1.0))
            .expand(c, 1.0);

        let scene = run_layout_and_render(&view, Bounds::xy(200.0, 50.0));
        let wa = log_a.lock().expect("lock").layouts[0].x;
        let wb = log_b.lock().expect("lock").layouts[0].x;
        let wc = log_c.lock().expect("lock").layouts[0].x;
        assert!((wa - 40.0).abs() < 1e-3, "wa={wa}");
        assert!((wb - 80.0).abs() < 1e-3, "wb={wb}");
        assert!((wc - 80.0).abs() < 1e-3, "wc={wc}");
        assert!((object_xy(&scene, 1).0 - 40.0).abs() < 1e-3);
        assert!((object_xy(&scene, 2).0 - 120.0).abs() < 1e-3);
    }

    #[test]
    fn water_filling_shrink_stops_at_min_and_redistributes() {
        // Available = 80, gap = 0.
        // A: shrink=1.0, min=50, pref=60 (can shrink 10)
        // B: shrink=1.0, min=10, pref=60 (can shrink 50)
        // Base = 120 -> deficit = 40.
        // Iter 1: shares = 20 each -> A hits min=50 (-10, frozen), B shrinks -20 (40). Remaining deficit = 10.
        // Iter 2: B shrinks -10 -> 30.
        // Final: A=50, B=30.
        let (a, log_a) = BoxLeaf::ranged(1, Bounds::xy(50.0, 10.0), Bounds::xy(60.0, 10.0), Bounds::xy(100.0, 10.0));
        let (b, log_b) = BoxLeaf::ranged(2, Bounds::xy(10.0, 10.0), Bounds::xy(60.0, 10.0), Bounds::xy(100.0, 10.0));

        let view = row()
            .child_with(a, FlexItem::default().shrink(1.0))
            .child_with(b, FlexItem::default().shrink(1.0));

        run_layout_and_render(&view, Bounds::xy(80.0, 50.0));
        let wa = log_a.lock().expect("lock").layouts[0].x;
        let wb = log_b.lock().expect("lock").layouts[0].x;
        assert!((wa - 50.0).abs() < 1e-3, "wa={wa}");
        assert!((wb - 30.0).abs() < 1e-3, "wb={wb}");
    }

    #[test]
    fn height_for_width_remeasures_when_assigned_main_differs_from_initial_pref() {
        // Case 1: Single-child wrapping now wraps directly in Pass 1 at available_main = 50 -> no Pass 2 needed!
        let (single_wrap, log_single) = BoxLeaf::wrapping(1);
        run_layout_and_render(&row().expand(single_wrap, 1.0), Bounds::xy(50.0, 200.0));
        {
            let log = log_single.lock().expect("lock");
            assert_eq!(log.measures.len(), 1);
            assert_eq!(log.measures[0].x, [0.0, 50.0]);
            assert_eq!(log.layouts[0], Bounds::xy(50.0, 40.0));
        }

        // Case 2: Two-child [fixed(20), expand(wrap)] in 70px -> Pass 1 measures wrap at [0, 70] (pref=70, h=29),
        // assigned_main = 50 differs from 70 -> Pass 2 re-measures at [50, 50] -> height = 40!
        let (fixed, _) = BoxLeaf::fixed(2, 20.0, 10.0);
        let (pair_wrap, log_pair) = BoxLeaf::wrapping(3);
        run_layout_and_render(
            &row().child(fixed).expand(pair_wrap, 1.0),
            Bounds::xy(70.0, 200.0),
        );
        let log = log_pair.lock().expect("lock");
        assert_eq!(log.measures.len(), 2);
        assert_eq!(log.measures[0].x, [0.0, 70.0]);
        assert_eq!(log.measures[1].x, [50.0, 50.0]);
        assert_eq!(log.layouts[0], Bounds::xy(50.0, 40.0));
    }

    #[test]
    fn column_layout_and_z_index_paint_order() {
        let (a, _) = BoxLeaf::fixed(1, 20.0, 30.0);
        let (b, _) = BoxLeaf::fixed(2, 40.0, 50.0);
        let (c, _) = BoxLeaf::fixed(3, 10.0, 10.0);

        // Declaration order: a (z=5), b (z=-1), c (z=5).
        // Layout positions follow declaration order; paint order follows (z, declaration_index): b, a, c.
        let view = column()
            .gap(10.0)
            .cross_align(CrossAlign::Center)
            .child_with_z(a, FlexItem::default(), 5)
            .child_with_z(b, FlexItem::default(), -1)
            .child_with_z(c, FlexItem::default(), 5);

        let scene = run_layout_and_render(&view, Bounds::xy(100.0, 200.0));
        // Paint index 0 = b, y = 30 + 10 = 40, x = (100 - 40)/2 = 30
        assert_eq!(object_xy(&scene, 0), (30.0, 40.0, 2));
        // Paint index 1 = a, y = 0, x = (100 - 20)/2 = 40
        assert_eq!(object_xy(&scene, 1), (40.0, 0.0, 1));
        // Paint index 2 = c, y = 30 + 10 + 50 + 10 = 100, x = (100 - 10)/2 = 45
        assert_eq!(object_xy(&scene, 2), (45.0, 100.0, 3));
    }

    #[test]
    fn view_update_avoids_spurious_dirty_and_tracks_property_changes() {
        let (a, log_a) = BoxLeaf::fixed(1, 20.0, 20.0);
        let mut tree = Tree::new();
        let mut services = Services::new();
        let env = FrameEnv::default().with_viewport_size([200.0, 100.0]);

        let v1 = row().gap(10.0).child(a.clone());
        tree.update(&v1, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        assert_eq!(log_a.lock().expect("lock").measures.len(), 1);
        let s1 = render::render(&mut tree, env, &mut services).expect("render");
        assert_eq!(object_xy(&s1, 0), (0.0, 0.0, 1));

        // Identical view -> Flex layout cache stays valid, child is not re-measured.
        let v2 = row().gap(10.0).child(a.clone());
        tree.update(&v2, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        assert_eq!(log_a.lock().expect("lock").measures.len(), 1);

        // Changed main_align -> Dirty::LAYOUT -> Flex layout re-runs and repositions child.
        let v3 = row().gap(10.0).main_align(MainAlign::End).child(a.clone());
        tree.update(&v3, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        let s3 = render::render(&mut tree, env, &mut services).expect("render");
        assert_eq!(object_xy(&s3, 0), (180.0, 0.0, 1));
        assert_eq!(log_a.lock().expect("lock").layouts.len(), 1);

        // Changed cross_align to Stretch -> child bounds change -> child layout re-runs.
        let v4 = row()
            .gap(10.0)
            .main_align(MainAlign::End)
            .cross_align(CrossAlign::Stretch)
            .child(a);
        tree.update(&v4, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        assert_eq!(log_a.lock().expect("lock").layouts.len(), 2);
        assert_eq!(log_a.lock().expect("lock").layouts[1], Bounds::xy(20.0, 100.0));
    }

    #[test]
    fn flex_sizing_and_item_sanitization_and_key_label() {
        assert_eq!(FlexSizing::default(), FlexSizing::fixed());
        assert_eq!(FlexSizing::grow(-2.0), FlexSizing::fixed());
        assert_eq!(FlexSizing::shrink(f32::NAN), FlexSizing::fixed());
        assert_eq!(FlexSizing::flexible(f32::INFINITY, 2.5), FlexSizing::Content { grow: 0.0, shrink: 2.5 });
        assert_eq!(FlexSizing::expand(-1.0), FlexSizing::Expand(0.0));

        let item = FlexItem::default()
            .shrink(2.0)
            .grow(3.0)
            .align(CrossAlign::End);
        assert_eq!(item.sizing, FlexSizing::Content { grow: 3.0, shrink: 2.0 });
        assert_eq!(item.align, Some(CrossAlign::End));

        let expanded = item.expand(4.0);
        assert_eq!(expanded.sizing, FlexSizing::Expand(4.0));
        assert_eq!(expanded.shrink(1.5).sizing, FlexSizing::Content { grow: 0.0, shrink: 1.5 });

        let view = row().key(42).label("toolbar");
        assert_eq!(View::key(&view), Some(42));
        assert_eq!(View::label(&view), Some("toolbar"));
    }

    #[test]
    fn expand_weights_and_unshrinkable_overflow() {
        let (a, log_a) = BoxLeaf::fixed(1, 10.0, 10.0);
        let (b, log_b) = BoxLeaf::fixed(2, 10.0, 10.0);
        let view = row().gap(20.0).expand(a, 1.0).expand(b, 3.0);
        run_layout_and_render(&view, Bounds::xy(100.0, 40.0));
        // Available main after gap = 80 -> 20 and 60
        assert!((log_a.lock().expect("lock").layouts[0].x - 20.0).abs() < 1e-4);
        assert!((log_b.lock().expect("lock").layouts[0].x - 60.0).abs() < 1e-4);

        // Overflow with unshrinkable children centers negatively.
        let (c, _) = BoxLeaf::fixed(3, 60.0, 10.0);
        let (d, _) = BoxLeaf::fixed(4, 60.0, 10.0);
        let overflow_scene = run_layout_and_render(
            &row().main_align(MainAlign::Center).child(c).child(d),
            Bounds::xy(100.0, 40.0),
        );
        assert_eq!(object_xy(&overflow_scene, 0), (-10.0, 0.0, 3));
        assert_eq!(object_xy(&overflow_scene, 1), (50.0, 0.0, 4));
    }

    #[test]
    fn unbounded_expand_preferred_width_matches_proportional_layout_and_stretch_refines_z() {
        // Equal-weight Expand children of natural widths 90 and 10 must propose 180 under
        // unbounded main constraints so layout at preferred bounds allocates 90 each (no wrap).
        let (wide, _) = BoxLeaf::fixed(1, 90.0, 10.0);
        let (narrow, _) = BoxLeaf::fixed(2, 10.0, 10.0);
        let out = Arc::new(Mutex::new(None));
        let probe = MeasureProbeParent {
            constraints: Constraints::unbounded(),
            child: row().expand(wide, 1.0).expand(narrow, 1.0),
            measured_out: Arc::clone(&out),
        };
        run_layout_and_render(&probe, Bounds::xy(300.0, 50.0));
        assert_eq!(out.lock().expect("lock").expect("measured").preferred.x, 180.0);

        // Width-dependent Z child under CrossAlign::Stretch must receive refined Z in layout.
        #[derive(Clone)]
        struct WidthDependentZLeaf {
            layouts: Arc<Mutex<Vec<Bounds>>>,
        }
        impl View for WidthDependentZLeaf {
            type ChildData = ();
            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                self.clone()
            }
        }
        impl Widget for WidthDependentZLeaf {
            type V = Self;
            fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
                self.layouts = Arc::clone(&view.layouts);
                Dirty::empty()
            }
            fn measure(
                &self,
                constraints: Constraints,
                _children: MeasureChildren<'_, ()>,
                _ctx: &mut Context<'_>,
            ) -> Measured {
                let z = if constraints.max_x() <= 80.0 { 2.0 } else { 1.0 };
                Measured::new(
                    Bounds::new(0.0, 10.0, z),
                    Bounds::new(constraints.max_x().min(100.0), 10.0, z),
                    Bounds::new(Constraints::UNBOUNDED, 10.0, z),
                )
            }
            fn layout(
                &mut self,
                bounds: Bounds,
                _children: Children<'_, ()>,
                _ctx: &mut Context<'_>,
            ) -> LayoutEffect {
                self.layouts.lock().expect("lock").push(bounds);
                LayoutEffect::Unchanged
            }
            fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
                Draw::default()
            }
        }

        let z_layouts = Arc::new(Mutex::new(Vec::new()));
        let (fixed_20, _) = BoxLeaf::fixed(3, 20.0, 10.0);
        let stretched_row = row()
            .cross_align(CrossAlign::Stretch)
            .child(fixed_20)
            .expand(
                WidthDependentZLeaf {
                    layouts: Arc::clone(&z_layouts),
                },
                1.0,
            );
        run_layout_and_render(&stretched_row, Bounds::new(100.0, 40.0, 5.0));
        assert_eq!(
            *z_layouts.lock().expect("lock"),
            vec![Bounds::new(80.0, 40.0, 2.0)]
        );
    }
}
