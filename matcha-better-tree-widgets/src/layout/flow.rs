//! Shared layout for linear, wrapping and overlaid children.
//! Internally all geometry is in priority order (item, run, plane).
use super::{FlexItem, FlexSizing};
use crate::metrics::{
    Axis3, AxisMeasured, Distribution, ItemAlign, sanitize_bounds, sanitize_limit,
    sanitize_measured, sanitize_non_negative,
};
use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{Children, LayoutEffect, MeasureChildren};
use nalgebra::{Matrix4, Vector3};
use std::ops::Range;

const EPSILON: f32 = 1e-4;

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Flow {
    order: [Axis3; 3],
    count: usize,
    gap: [f32; 3],
    align: [ItemAlign; 3],
    distribution: [Distribution; 3],
}

impl Flow {
    pub fn new(axes: &[Axis3]) -> Self {
        let mut order = [Axis3::X, Axis3::Y, Axis3::Z];
        for (i, &axis) in axes.iter().enumerate() {
            let slot = order.iter().position(|&a| a == axis).unwrap();
            assert!(slot >= i, "flow axes must be distinct");
            order[i..=slot].rotate_right(1);
        }
        let mut align = [ItemAlign::Start; 3];
        if !axes.is_empty() {
            align[0] = ItemAlign::Stretch;
        }
        Self {
            order,
            count: axes.len(),
            gap: [0.; 3],
            align,
            distribution: [Distribution::Start; 3],
        }
    }

    fn slot(&self, axis: Axis3) -> usize {
        self.order.iter().position(|&a| a == axis).unwrap()
    }

    pub fn set_align(&mut self, axis: Axis3, align: ItemAlign) {
        self.align[self.slot(axis)] = align;
    }

    pub fn set_distribution(&mut self, axis: Axis3, distribution: Distribution) {
        self.distribution[self.slot(axis)] = distribution;
    }

    pub fn set_gap(&mut self, axis: Axis3, gap: f32) {
        self.gap[self.slot(axis)] = sanitize_non_negative(gap);
    }

    pub fn primary(&self) -> Axis3 {
        self.order[0]
    }
    pub fn secondary(&self) -> Axis3 {
        self.order[1]
    }
    pub fn set_all_gaps(&mut self, gap: f32) {
        self.gap = [sanitize_non_negative(gap); 3];
    }

    fn xyz<T: Copy>(&self, values: [T; 3]) -> [T; 3] {
        let mut out = values;
        for (axis, v) in self.order.into_iter().zip(values) {
            out[axis as usize] = v;
        }
        out
    }

    fn bounds(&self, values: [f32; 3]) -> Bounds {
        let [x, y, z] = self.xyz(values);
        Bounds::new(x, y, z)
    }

    fn constraints(&self, values: [[f32; 2]; 3]) -> Constraints {
        let [x, y, z] = self.xyz(values);
        Constraints::new(x, y, z)
    }

    fn project(&self, m: Measured) -> [AxisMeasured; 3] {
        let m = sanitize_measured(m.min, m.preferred, m.max);
        self.order.map(|a| match a {
            Axis3::X => AxisMeasured::new(m.min.x, m.preferred.x, m.max.x),
            Axis3::Y => AxisMeasured::new(m.min.y, m.preferred.y, m.max.y),
            Axis3::Z => AxisMeasured::new(m.min.z, m.preferred.z, m.max.z),
        })
    }

    fn measured(&self, dims: [AxisMeasured; 3]) -> Measured {
        sanitize_measured(
            self.bounds(dims.map(|d| d.min)),
            self.bounds(dims.map(|d| d.preferred)),
            self.bounds(dims.map(|d| d.max)),
        )
    }
}

struct ChildPass {
    sizing: FlexSizing,
    align: ItemAlign,
    main: AxisMeasured,
    cross: AxisMeasured,
    depth: AxisMeasured,
    assigned_main: f32,
    origin: [f32; 3],
}

fn range(align: ItemAlign, size: f32) -> [f32; 2] {
    if align == ItemAlign::Stretch {
        [size, size]
    } else {
        [0., size]
    }
}

fn place(align: ItemAlign, space: f32, natural: f32) -> (f32, f32) {
    match align {
        ItemAlign::Start => (0., natural),
        ItemAlign::Center => ((space - natural) * 0.5, natural),
        ItemAlign::End => (space - natural, natural),
        ItemAlign::Stretch => (0., space),
    }
}

// Greedy breaks never split a single oversized item (or run).
fn groups(
    count: usize,
    limit: f32,
    gap: f32,
    size: impl Fn(usize) -> f32,
) -> impl Iterator<Item = Range<usize>> {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == count {
            return None;
        }
        let mut end = start + 1;
        let mut used = size(start);
        while end < count {
            let next = used + gap + size(end);
            if next > limit + EPSILON {
                break;
            }
            used = next;
            end += 1;
        }
        let group = start..end;
        start = end;
        Some(group)
    })
}

fn overlay(a: AxisMeasured, b: AxisMeasured) -> AxisMeasured {
    AxisMeasured::new(
        a.min.max(b.min),
        a.preferred.max(b.preferred),
        a.max.max(b.max),
    )
}
fn sum(sizes: impl Iterator<Item = AxisMeasured>, gap: f32) -> AxisMeasured {
    sizes
        .reduce(|a, b| {
            AxisMeasured::sanitized(
                a.min + gap + b.min,
                a.preferred + gap + b.preferred,
                a.max + gap + b.max,
            )
        })
        .unwrap_or(AxisMeasured::exact(0.))
}

struct Run {
    items: Range<usize>,
    height: AxisMeasured,
    depth: AxisMeasured,
}

fn main_extent(passes: &[ChildPass], gap: f32, wrapped: bool) -> AxisMeasured {
    let mut min: f32 = 0.;
    let mut max = 0.;
    let mut preferred: f32 = 0.;
    for p in passes {
        let (lo, hi) = match p.sizing {
            FlexSizing::Content { grow, shrink } => (
                if shrink > 0. || wrapped {
                    p.main.min
                } else {
                    p.main.preferred
                },
                if grow > 0. || wrapped {
                    p.main.max
                } else {
                    p.main.preferred
                },
            ),
            FlexSizing::Expand(w) => (0., if w > 0. { f32::INFINITY } else { 0. }),
        };
        min = if wrapped { min.max(lo) } else { min + lo };
        max += hi;
        preferred += p.assigned_main;
    }
    let gaps = gap * passes.len().saturating_sub(1) as f32;
    AxisMeasured::sanitized(
        if wrapped { min } else { min + gaps },
        preferred + gaps,
        max + gaps,
    )
}

fn allocate_run(items: &mut [ChildPass], limit: f32, gap: f32) {
    if limit.is_finite() {
        let gaps = gap * items.len().saturating_sub(1) as f32;
        allocate_main((limit - gaps).max(0.), items);
    } else {
        let mut unit: f32 = 0.;
        for p in items.iter() {
            if let FlexSizing::Expand(w) = p.sizing
                && w > 0.
            {
                unit = unit.max(p.main.preferred / w);
            }
        }
        for p in items {
            p.assigned_main = match p.sizing {
                FlexSizing::Expand(w) => unit * sanitize_non_negative(w),
                _ => p.main.preferred,
            };
        }
    }
}
impl Flow {
    pub fn measure<P>(
        &self,
        c: Constraints,
        mut children: MeasureChildren<'_, P>,
        ctx: &mut Context,
        item: impl Fn(&P) -> FlexItem,
    ) -> Measured {
        self.resolve(c, &mut children, ctx, item, false).0
    }

    pub fn layout<P>(
        &self,
        bounds: Bounds,
        mut children: Children<'_, P>,
        ctx: &mut Context,
        item: impl Fn(&P) -> FlexItem,
    ) -> LayoutEffect {
        let c = Constraints::from_max_bounds(sanitize_bounds(bounds));
        let (_, passes) = self.resolve(c, children.as_measure(), ctx, item, true);
        let mut passes = passes.into_iter();
        children.for_each(|_, mut child| {
            let p = passes.next().expect("one placement per child");
            child.layout(
                Position {
                    bounds: self.bounds([p.main.preferred, p.cross.preferred, p.depth.preferred]),
                    affine: Matrix4::new_translation(&Vector3::from(self.xyz(p.origin))),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn resolve<P>(
        &self,
        c: Constraints,
        children: &mut MeasureChildren<'_, P>,
        ctx: &mut Context,
        item: impl Fn(&P) -> FlexItem,
        layout: bool,
    ) -> (Measured, Vec<ChildPass>) {
        let n = children.len();
        if n == 0 {
            return (Measured::default(), vec![]);
        }
        let ranges = self.order.map(|a| [c.x, c.y, c.z][a as usize]);
        let limits = ranges.map(|r| sanitize_limit(r[1]));
        let [width, height, depth] = limits;
        let gap = self.gap[0];
        let wrapped = self.count >= 2;
        let main_offer = if self.count == 1 {
            (width - gap * (n - 1) as f32).max(0.)
        } else {
            width
        };
        let cross_offer = |align| {
            if wrapped {
                [0., Constraints::UNBOUNDED]
            } else if layout {
                range(align, height)
            } else {
                [0., height]
            }
        };
        let depth_offer = if self.count == 3 {
            [0., Constraints::UNBOUNDED]
        } else if layout {
            range(self.align[2], depth)
        } else {
            ranges[2]
        };
        let mut passes = Vec::with_capacity(n);
        children.for_each(|data, mut child| {
            let settings = item(data);
            let align = settings.align.unwrap_or(self.align[1]);
            let offer = self.constraints([[0., main_offer], cross_offer(align), depth_offer]);
            let [main, cross, depth] = self.project(child.measure(offer, ctx));
            passes.push(ChildPass {
                sizing: settings.sizing,
                align,
                main,
                cross,
                depth,
                assigned_main: 0.,
                origin: [0.; 3],
            });
        });

        let zero = AxisMeasured::exact(0.);
        if self.count == 0 {
            let mut extent = [zero; 3];
            for p in &mut passes {
                let mut dims = [p.main, p.cross, p.depth];
                let align = [self.align[0], p.align, self.align[2]];
                for i in 0..3 {
                    extent[i] = overlay(extent[i], dims[i]);
                    if layout {
                        (p.origin[i], dims[i].preferred) =
                            place(align[i], limits[i], dims[i].preferred);
                    }
                }
                [p.main, p.cross, p.depth] = dims;
            }
            return (self.measured(extent), passes);
        }

        // Freeze run membership before applying grow/shrink. Expand participates
        // at its natural size here and at zero basis during allocation.
        let run = |items| Run {
            items,
            height: zero,
            depth: zero,
        };
        let mut single = run(0..n);
        let mut multiple;
        let runs = if wrapped {
            multiple = groups(n, width, gap, |i| passes[i].main.preferred)
                .map(run)
                .collect::<Vec<_>>();
            multiple.as_mut_slice()
        } else {
            std::slice::from_mut(&mut single)
        };

        for line in runs.iter() {
            allocate_run(&mut passes[line.items.clone()], width, gap);
        }
        if width.is_finite() {
            let mut iter = passes.iter_mut();
            children.for_each(|_, mut child| {
                let p = iter.next().unwrap();
                let assigned = p.assigned_main;
                if assigned < p.main.preferred || (assigned - p.main.preferred).abs() > EPSILON {
                    let offer = self.constraints([
                        range(self.align[0], assigned),
                        cross_offer(p.align),
                        depth_offer,
                    ]);
                    let [main, cross, depth] = self.project(child.measure(offer, ctx));
                    if self.align[0] != ItemAlign::Stretch {
                        // A child can report its intrinsic size even under a
                        // smaller offer. Alignment must respect the allocated slot.
                        p.main.preferred = main.preferred.min(assigned);
                    }
                    p.cross = cross;
                    p.depth = depth;
                }
            });
        }

        let extent = self.finish_runs(runs, &mut passes, limits, layout);
        (extent, passes)
    }

    // Work only on measured geometry from here on. No child callbacks.
    fn finish_runs(
        &self,
        runs: &mut [Run],
        passes: &mut [ChildPass],
        limits: [f32; 3],
        layout: bool,
    ) -> Measured {
        let [gap, line_gap, plane_gap] = self.gap;
        let [width, height, depth] = limits;
        let wrapped = self.count >= 2;
        let zero = AxisMeasured::exact(0.);
        let mut main = main_extent(passes, gap, wrapped);
        if wrapped {
            main.preferred = 0.;
        }
        for line in runs.iter_mut() {
            let items = &mut passes[line.items.clone()];
            let used = items.iter().map(|p| p.assigned_main).sum::<f32>();
            if wrapped {
                main.preferred = main.preferred.max(used + gap * (items.len() - 1) as f32);
            }
            let dist = self.distribution[0].distribute(width, used, items.len(), gap);
            let mut cursor = dist.start_offset;
            for p in items {
                line.height = overlay(line.height, p.cross);
                line.depth = overlay(line.depth, p.depth);
                if layout {
                    let (offset, size) = place(self.align[0], p.assigned_main, p.main.preferred);
                    p.origin[0] = cursor + offset;
                    p.main.preferred = size;
                    cursor += p.assigned_main + dist.gap;
                }
            }
        }

        if !wrapped {
            if layout {
                for p in passes {
                    (p.origin[1], p.cross.preferred) = place(p.align, height, p.cross.preferred);
                    (p.origin[2], p.depth.preferred) =
                        place(self.align[2], depth, p.depth.preferred);
                }
            }
            return self.measured([main, runs[0].height, runs[0].depth]);
        }

        // A plane always contains whole runs, with height determined by
        // the refined child measurements, and depth shared by all its runs.
        let planes = || {
            groups(
                runs.len(),
                if self.count == 3 {
                    height
                } else {
                    f32::INFINITY
                },
                line_gap,
                |i| runs[i].height.preferred,
            )
        };
        let mut cross = zero;
        let mut plane_count = 0;
        let mut total_depth = zero;
        for group in planes() {
            let plane = &runs[group];
            cross = overlay(cross, sum(plane.iter().map(|r| r.height), line_gap));
            let d = plane.iter().map(|r| r.depth).fold(zero, overlay);
            total_depth = if plane_count == 0 {
                d
            } else {
                sum([total_depth, d].into_iter(), plane_gap)
            };
            plane_count += 1;
        }
        if self.count == 3 {
            // Changing the run-axis allocation can move whole runs between
            // planes. Only the preferred size depends on the current breaks.
            cross.min = runs.iter().map(|r| r.height.min).fold(0., f32::max);
            cross.max = sum(runs.iter().map(|r| r.height), line_gap).max;
        }
        if layout {
            let dist = self.distribution[2].distribute(
                depth,
                total_depth.preferred - plane_gap * (plane_count - 1) as f32,
                plane_count,
                plane_gap,
            );
            let mut z = if self.count == 3 {
                dist.start_offset
            } else {
                0.
            };
            for group in planes() {
                let plane = &runs[group];
                let shared = if self.count == 3 {
                    plane.iter().map(|r| r.depth.preferred).fold(0., f32::max)
                } else {
                    depth
                };
                let used = plane.iter().map(|r| r.height.preferred).sum();
                let lines = self.distribution[1].distribute(height, used, plane.len(), line_gap);
                let mut y = lines.start_offset;
                for r in plane {
                    let h = r.height.preferred;
                    for p in &mut passes[r.items.clone()] {
                        let (oy, sy) = place(p.align, h, p.cross.preferred);
                        let (oz, sz) = place(self.align[2], shared, p.depth.preferred);
                        p.origin[1] = y + oy;
                        p.origin[2] = z + oz;
                        p.cross.preferred = sy;
                        p.depth.preferred = sz;
                    }
                    y += h + lines.gap;
                }
                z += shared + dist.gap;
            }
        }
        self.measured([main, cross, total_depth])
    }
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
        p.assigned_main = match p.sizing {
            FlexSizing::Content { .. } => p.main.preferred,
            FlexSizing::Expand(_) => 0.0,
        };
    }

    let base_sum: f32 = passes.iter().map(|p| p.assigned_main).sum();
    let delta = available_main - base_sum;

    if delta == 0.0 || delta.is_nan() {
        return;
    }

    if passes.iter().all(|p| p.sizing == FlexSizing::fixed()) {
        return;
    }
    let growing = delta > 0.0;
    let mut slots: Vec<_> = passes
        .iter()
        .map(|p| {
            let (weight, headroom) = match p.sizing {
                FlexSizing::Content { grow, .. } if growing => {
                    (grow, p.main.max - p.main.preferred)
                }
                FlexSizing::Content { shrink, .. } => (shrink, p.main.preferred - p.main.min),
                FlexSizing::Expand(weight) if growing => (weight, f32::INFINITY),
                FlexSizing::Expand(_) => (0.0, 0.0),
            };
            let weight = sanitize_non_negative(weight);
            WaterSlot {
                weight,
                headroom,
                allocated: 0.0,
                frozen: weight <= 0.0 || headroom <= 0.0,
            }
        })
        .collect();
    water_fill(delta.abs(), &mut slots);
    for (p, slot) in passes.iter_mut().zip(slots) {
        if growing {
            p.assigned_main += slot.allocated;
        } else {
            p.assigned_main -= slot.allocated;
        }
    }
}

macro_rules! flow_builders {
    () => {
        /// Align each child within its allocated X extent.
        #[must_use]
        pub fn align_x(mut self, align: ItemAlign) -> Self {
            self.flow.set_align(Axis3::X, align);
            self
        }
        /// Distribute items, runs or planes on X. Ignored if X is inactive.
        #[must_use]
        pub fn distribution_x(mut self, d: Distribution) -> Self {
            self.flow.set_distribution(Axis3::X, d);
            self
        }
        /// Gap between items, runs or planes on X.
        #[must_use]
        pub fn gap_x(mut self, gap: f32) -> Self {
            self.flow.set_gap(Axis3::X, gap);
            self
        }

        /// Align each child within its allocated Y extent.
        #[must_use]
        pub fn align_y(mut self, align: ItemAlign) -> Self {
            self.flow.set_align(Axis3::Y, align);
            self
        }
        /// Distribute items, runs or planes on Y. Ignored if Y is inactive.
        #[must_use]
        pub fn distribution_y(mut self, d: Distribution) -> Self {
            self.flow.set_distribution(Axis3::Y, d);
            self
        }
        /// Gap between items, runs or planes on Y.
        #[must_use]
        pub fn gap_y(mut self, gap: f32) -> Self {
            self.flow.set_gap(Axis3::Y, gap);
            self
        }

        /// Align each child within its allocated Z extent.
        #[must_use]
        pub fn align_z(mut self, align: ItemAlign) -> Self {
            self.flow.set_align(Axis3::Z, align);
            self
        }
        /// Distribute items, runs or planes on Z. Ignored if Z is inactive.
        #[must_use]
        pub fn distribution_z(mut self, d: Distribution) -> Self {
            self.flow.set_distribution(Axis3::Z, d);
            self
        }
        /// Gap between items, runs or planes on Z.
        #[must_use]
        pub fn gap_z(mut self, gap: f32) -> Self {
            self.flow.set_gap(Axis3::Z, gap);
            self
        }
    };
}
pub(super) use flow_builders;
