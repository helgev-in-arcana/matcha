//! Flex-style layout containers: [`Container`], [`Row`], and [`Column`].

use std::marker::PhantomData;

use matcha_better_tree::{
    context::{BuildContext, Context},
    metrics::{Bounds, Constraints, Measured, Position},
    sizing::{AlignItems, Sizing},
    tree::reconcile::DeclContext,
    widget::{
        AnyView, Children, Draw, InputResult, LayoutResult, MeasureChildren, MouseRay,
        UpdateResult, View, Widget,
    },
};
use matcha_window::event::device_event::DeviceEvent;
use nalgebra::{Matrix4, Vector3};

use crate::bounds_max;

pub mod distribute;

/// Main-axis distribution of leftover space (CSS `justify-content` subset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JustifyContent {
    #[default]
    Start,
    End,
    Center,
    SpaceBetween,
    SpaceAround,
}

/// Line wrapping mode along the main axis (CSS `flex-wrap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Wrap {
    #[default]
    NoWrap,
    Wrap,
    WrapReverse,
}

/// Single-child container supporting box [`Sizing`] and `align_self` placement.
pub struct Container<V: View> {
    child: V,
    sizing: Sizing,
    key: Option<u64>,
}

impl<V: View> Container<V> {
    pub fn new(child: V) -> Self {
        Self {
            child,
            sizing: Sizing::default(),
            key: None,
        }
    }

    crate::sizing_builders!();

    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }
}

impl<V: View> View for Container<V> {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn children<'a>(&'a self, ctx: &mut DeclContext<'a>) {
        ctx.child(&self.child);
    }

    fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
        ContainerWidget {
            sizing: self.sizing,
            child_type: PhantomData::<fn() -> V>,
        }
    }
}

struct ContainerWidget<V> {
    sizing: Sizing,
    child_type: PhantomData<fn() -> V>,
}

impl<V: View> Widget for ContainerWidget<V> {
    type V = Container<V>;

    fn update(&mut self, view: &Self::V, _: &mut Context) -> UpdateResult {
        if self.sizing == view.sizing {
            return UpdateResult::empty();
        }
        self.sizing = view.sizing;
        UpdateResult::LAYOUT
    }

    fn sizing(&self) -> Sizing {
        self.sizing
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> bool {
        false
    }

    fn measure(
        &self,
        c: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        let inner = self.sizing.content_constraints(c);
        let mut content_min = Bounds::default();
        let mut content_pref = Bounds::default();
        let mut content_max = Bounds::default();
        children.for_each(|_, mut child| {
            let m = child.measure(inner, ctx);
            content_min = bounds_max(content_min, m.min);
            content_pref = bounds_max(content_pref, m.preferred);
            content_max = bounds_max(content_max, m.max);
        });
        let content = Measured::new(content_min, content_pref, content_max);
        self.sizing.measured(c, content)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> LayoutResult {
        let max_x = bounds.x.max(0.0);
        let max_y = bounds.y.max(0.0);
        let max_z = bounds.z.max(0.0);
        let child_c = Constraints::from_max_bounds(Bounds::new(max_x, max_y, max_z));
        let tight = Constraints::new([max_x, max_x], [max_y, max_y], [0.0, max_z]);
        children.for_each(|_, mut child| {
            let align = child.sizing().align_self.unwrap_or(AlignItems::Start);
            let measure_c = if align == AlignItems::Stretch {
                tight
            } else {
                child_c
            };
            let child_bounds = child.measure_size(measure_c, ctx);
            let origin = [
                align_offset(align, max_x, child_bounds.x),
                align_offset(align, max_y, child_bounds.y),
            ];
            let affine = Matrix4::new_translation(&Vector3::new(origin[0], origin[1], 0.0));
            child.layout(
                Position {
                    bounds: child_bounds,
                    affine,
                },
                ctx,
            );
        });
        LayoutResult::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StackAxis {
    Row,
    Column,
}

impl StackAxis {
    fn main_index(self) -> usize {
        match self {
            Self::Row => 0,
            Self::Column => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct StackConfig {
    gap: f32,
    justify: JustifyContent,
    align: AlignItems,
    reverse: bool,
    wrap: Wrap,
    align_content: JustifyContent,
    sizing: Sizing,
}

impl Default for StackConfig {
    fn default() -> Self {
        Self {
            gap: 0.0,
            justify: JustifyContent::default(),
            align: AlignItems::default(),
            reverse: false,
            wrap: Wrap::default(),
            align_content: JustifyContent::default(),
            sizing: Sizing::default(),
        }
    }
}

macro_rules! stack_widget {
    ($name:ident, $axis:expr) => {
        /// Horizontal or vertical flex stacking container accepting heterogeneous children.
        pub struct $name {
            children: Vec<Box<dyn AnyView>>,
            config: StackConfig,
            key: Option<u64>,
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            pub fn new() -> Self {
                Self {
                    children: Vec::new(),
                    config: StackConfig::default(),
                    key: None,
                }
            }

            /// Append a typed child view.
            pub fn child<V: View>(mut self, view: V) -> Self {
                self.children.push(Box::new(view));
                self
            }

            /// Append an already type-erased child view.
            pub fn child_dyn(mut self, view: Box<dyn AnyView>) -> Self {
                self.children.push(view);
                self
            }

            /// Append an iterator of type-erased children.
            pub fn children(mut self, children: impl IntoIterator<Item = Box<dyn AnyView>>) -> Self {
                self.children.extend(children);
                self
            }

            pub fn gap(mut self, gap: f32) -> Self {
                self.config.gap = gap;
                self
            }

            pub fn justify_content(mut self, justify: JustifyContent) -> Self {
                self.config.justify = justify;
                self
            }

            pub fn align_items(mut self, align: AlignItems) -> Self {
                self.config.align = align;
                self
            }

            pub fn reverse(mut self, reverse: bool) -> Self {
                self.config.reverse = reverse;
                self
            }

            pub fn wrap(mut self, wrap: Wrap) -> Self {
                self.config.wrap = wrap;
                self
            }

            pub fn align_content(mut self, align: JustifyContent) -> Self {
                self.config.align_content = align;
                self
            }

            crate::sizing_builders!(config.sizing);

            pub fn with_key(mut self, key: u64) -> Self {
                self.key = Some(key);
                self
            }
        }

        impl View for $name {
            type ChildData = ();

            fn key(&self) -> Option<u64> {
                self.key
            }

            fn children<'a>(&'a self, ctx: &mut DeclContext<'a>) {
                for child in &self.children {
                    ctx.child_dyn(child.as_ref());
                }
            }

            fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
                StackWidget::<Self> {
                    axis: $axis,
                    config: self.config,
                    view_type: PhantomData,
                }
            }
        }

        impl StackViewAccess for $name {
            fn config(&self) -> StackConfig {
                self.config
            }
        }
    };
}

trait StackViewAccess: View<ChildData = ()> {
    fn config(&self) -> StackConfig;
}

stack_widget!(Row, StackAxis::Row);
stack_widget!(Column, StackAxis::Column);

struct StackWidget<V> {
    axis: StackAxis,
    config: StackConfig,
    view_type: PhantomData<fn() -> V>,
}

impl<V: StackViewAccess> Widget for StackWidget<V> {
    type V = V;

    fn update(&mut self, view: &Self::V, _: &mut Context) -> UpdateResult {
        let next = view.config();
        if self.config == next {
            return UpdateResult::empty();
        }
        self.config = next;
        UpdateResult::LAYOUT
    }

    fn sizing(&self) -> Sizing {
        self.config.sizing
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> bool {
        false
    }

    fn measure(
        &self,
        c: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        let inner = self.config.sizing.content_constraints(c);
        let mut entries = Vec::with_capacity(children.len());
        children.for_each(|_, mut child| {
            entries.push((child.sizing().order, child.measure(inner, ctx)));
        });
        if entries.is_empty() {
            return self.config.sizing.measured(c, Measured::default());
        }

        let ordered = ordered_indices(entries.len(), |i| entries[i].0, self.config.reverse);
        let main = self.axis.main_index();
        let cross = 1 - main;
        let gap = self.config.gap.max(0.0);
        let bases: Vec<f32> = ordered
            .iter()
            .map(|&idx| axis_value(entries[idx].1.preferred, main))
            .collect();
        let limit = if main == 0 {
            inner.max_x()
        } else {
            inner.max_y()
        };
        let lines = break_lines(self.config.wrap, &bases, gap, limit);

        let content = match self.config.wrap {
            Wrap::NoWrap => {
                let gaps = gap * ordered.len().saturating_sub(1) as f32;
                let mut min_b = Bounds::default();
                let mut pref_b = Bounds::default();
                let mut max_b = Bounds::default();
                for &idx in &ordered {
                    let m = entries[idx].1;
                    min_b = accumulate_nowrap(min_b, m.min, main);
                    pref_b = accumulate_nowrap(pref_b, m.preferred, main);
                    max_b = accumulate_nowrap(max_b, m.max, main);
                }
                add_axis(&mut min_b, main, gaps);
                add_axis(&mut pref_b, main, gaps);
                add_axis(&mut max_b, main, gaps);
                Measured::new(min_b, pref_b, max_b)
            }
            Wrap::Wrap | Wrap::WrapReverse => {
                let mut pref = [0.0f32; 2];
                let mut pref_z = 0.0f32;
                let mut widest_child_min_main = 0.0f32;
                let mut max_child_min_z = 0.0f32;
                for &idx in &ordered {
                    let m = entries[idx].1;
                    widest_child_min_main =
                        widest_child_min_main.max(axis_value(m.min, main));
                    max_child_min_z = max_child_min_z.max(m.min.z);
                    pref_z = pref_z.max(m.preferred.z);
                }
                for line in &lines {
                    let line_main: f32 = bases[line.clone()].iter().sum::<f32>()
                        + gap * line.len().saturating_sub(1) as f32;
                    let line_cross = line
                        .clone()
                        .map(|pos| axis_value(entries[ordered[pos]].1.preferred, cross))
                        .fold(0.0, f32::max);
                    pref[main] = pref[main].max(line_main);
                    pref[cross] += line_cross;
                }
                pref[cross] += gap * lines.len().saturating_sub(1) as f32;
                let pref_bounds = Bounds::new(pref[0], pref[1], pref_z);
                let mut min_bounds = Bounds::new(pref[0], pref[1], max_child_min_z.min(pref_z));
                set_axis(&mut min_bounds, main, widest_child_min_main.min(pref[main]));
                Measured::new(min_bounds, pref_bounds, pref_bounds)
            }
        };

        self.config.sizing.measured(c, content)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> LayoutResult {
        let count = children.len();
        if count == 0 {
            return LayoutResult::Unchanged;
        }
        let main = self.axis.main_index();
        let cross = 1 - main;
        let gap = self.config.gap.max(0.0);
        let assigned = [bounds.x.max(0.0), bounds.y.max(0.0)];
        let assigned_z = bounds.z.max(0.0);
        let child_c = Constraints::from_max_bounds(Bounds::new(assigned[0], assigned[1], assigned_z));

        struct DeclChild {
            sizing: Sizing,
            measured: Measured,
        }

        let mut decl_children = Vec::with_capacity(count);
        children.for_each(|_, mut child| {
            let sizing = child.sizing();
            let measured = child.measure(child_c, ctx);
            decl_children.push(DeclChild { sizing, measured });
        });

        let ordered = ordered_indices(
            decl_children.len(),
            |i| decl_children[i].sizing.order,
            self.config.reverse,
        );
        let bases: Vec<f32> = ordered
            .iter()
            .map(|&idx| axis_value(decl_children[idx].measured.preferred, main))
            .collect();
        let lines = break_lines(self.config.wrap, &bases, gap, assigned[main]);

        let line_cross: Vec<f32> = lines
            .iter()
            .map(|line| {
                line.clone()
                    .map(|pos| axis_value(decl_children[ordered[pos]].measured.preferred, cross))
                    .fold(0.0, f32::max)
            })
            .collect();
        let cross_used: f32 =
            line_cross.iter().sum::<f32>() + gap * lines.len().saturating_sub(1) as f32;
        let cross_extra = (assigned[cross] - cross_used).max(0.0);
        let (mut cross_pos, extra_line_gap) =
            justify_offsets(self.config.align_content, cross_extra, lines.len());

        struct ChildPlan {
            resolved_main: f32,
            needs_remeasure: bool,
            line_extent: f32,
            align: AlignItems,
            main_pos: f32,
            cross_pos: f32,
            natural: Bounds,
        }

        let mut plans: Vec<Option<ChildPlan>> = std::iter::repeat_with(|| None)
            .take(decl_children.len())
            .collect();

        for (l, line) in lines.iter().enumerate() {
            let line_extent = if lines.len() == 1 {
                assigned[cross]
            } else {
                line_cross[l]
            };
            let gaps = gap * line.len().saturating_sub(1) as f32;
            let available_main = (assigned[main] - gaps).max(0.0);
            let items: Vec<distribute::Item> = line
                .clone()
                .map(|pos| {
                    let info = &decl_children[ordered[pos]];
                    distribute::Item {
                        base: axis_value(info.measured.preferred, main),
                        min: info
                            .sizing
                            .min_bound(main, assigned[main])
                            .unwrap_or_else(|| axis_value(info.measured.min, main)),
                        max: info
                            .sizing
                            .max_bound(main, assigned[main])
                            .unwrap_or(f32::INFINITY),
                        grow: info.sizing.grow,
                        shrink: info.sizing.shrink,
                    }
                })
                .collect();
            let resolved = distribute::distribute(&items, available_main);
            let used: f32 = resolved.iter().sum::<f32>() + gaps;
            let extra = (assigned[main] - used).max(0.0);
            let (mut main_pos, extra_gap) =
                justify_offsets(self.config.justify, extra, line.len());

            for (k, pos) in line.clone().enumerate() {
                let decl_idx = ordered[pos];
                let info = &decl_children[decl_idx];
                let align = info.sizing.align_self.unwrap_or(self.config.align);
                let resolved_main = resolved[k];
                let flexed = (resolved_main - items[k].base).abs() >= 0.01;
                plans[decl_idx] = Some(ChildPlan {
                    resolved_main,
                    needs_remeasure: flexed || align == AlignItems::Stretch,
                    line_extent,
                    align,
                    main_pos,
                    cross_pos,
                    natural: info.measured.preferred,
                });
                main_pos += resolved_main + gap + extra_gap;
            }
            cross_pos += line_extent + gap + extra_line_gap;
        }

        let mut decl_idx = 0;
        children.for_each(|_, mut child| {
            let plan = plans[decl_idx]
                .take()
                .expect("participating children count is stable within layout");
            decl_idx += 1;

            let settled = if plan.needs_remeasure {
                let mut lo = [0.0f32; 2];
                let mut hi = assigned;
                lo[main] = plan.resolved_main.max(0.0);
                hi[main] = plan.resolved_main.max(0.0);
                if plan.align == AlignItems::Stretch {
                    lo[cross] = plan.line_extent.max(0.0);
                    hi[cross] = plan.line_extent.max(0.0);
                }
                let measure_c = Constraints::new(
                    [lo[0], hi[0].max(lo[0])],
                    [lo[1], hi[1].max(lo[1])],
                    [0.0, assigned_z],
                );
                let mut b = child.measure_size(measure_c, ctx);
                set_axis(&mut b, main, plan.resolved_main);
                b
            } else {
                plan.natural
            };

            let mut origin = [0.0f32; 2];
            origin[main] = plan.main_pos;
            origin[cross] =
                plan.cross_pos + align_offset(plan.align, plan.line_extent, axis_value(settled, cross));
            child.layout(
                Position {
                    bounds: settled,
                    affine: Matrix4::new_translation(&Vector3::new(origin[0], origin[1], 0.0)),
                },
                ctx,
            );
        });
        LayoutResult::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

fn axis_value(bounds: Bounds, axis: usize) -> f32 {
    if axis == 0 { bounds.x } else { bounds.y }
}

fn set_axis(bounds: &mut Bounds, axis: usize, value: f32) {
    if axis == 0 {
        bounds.x = value;
    } else {
        bounds.y = value;
    }
}

fn add_axis(bounds: &mut Bounds, axis: usize, delta: f32) {
    if axis == 0 {
        bounds.x += delta;
    } else {
        bounds.y += delta;
    }
}

fn accumulate_nowrap(acc: Bounds, item: Bounds, main: usize) -> Bounds {
    if main == 0 {
        Bounds {
            x: acc.x + item.x,
            y: acc.y.max(item.y),
            z: acc.z.max(item.z),
        }
    } else {
        Bounds {
            x: acc.x.max(item.x),
            y: acc.y + item.y,
            z: acc.z.max(item.z),
        }
    }
}

fn ordered_indices(len: usize, order_of: impl Fn(usize) -> i32, reverse: bool) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..len).collect();
    indices.sort_by_key(|&i| (order_of(i), i));
    if reverse {
        indices.reverse();
    }
    indices
}

fn break_lines(
    wrap: Wrap,
    bases: &[f32],
    gap: f32,
    available: f32,
) -> Vec<std::ops::Range<usize>> {
    match wrap {
        Wrap::NoWrap => {
            if bases.is_empty() {
                Vec::new()
            } else {
                vec![0..bases.len()]
            }
        }
        Wrap::Wrap => distribute::split_lines(bases, gap, available),
        Wrap::WrapReverse => {
            let mut lines = distribute::split_lines(bases, gap, available);
            lines.reverse();
            lines
        }
    }
}

fn justify_offsets(justify: JustifyContent, extra: f32, n: usize) -> (f32, f32) {
    match justify {
        JustifyContent::Start => (0.0, 0.0),
        JustifyContent::End => (extra, 0.0),
        JustifyContent::Center => (extra / 2.0, 0.0),
        JustifyContent::SpaceBetween => {
            let per_gap = if n > 1 { extra / (n - 1) as f32 } else { 0.0 };
            (0.0, per_gap)
        }
        JustifyContent::SpaceAround => {
            let per_child = if n > 0 { extra / n as f32 } else { 0.0 };
            (per_child / 2.0, per_child)
        }
    }
}

fn align_offset(align: AlignItems, container_cross: f32, child_cross: f32) -> f32 {
    match align {
        AlignItems::Stretch | AlignItems::Start => 0.0,
        AlignItems::End => (container_cross - child_cross).max(0.0),
        AlignItems::Center => ((container_cross - child_cross) / 2.0).max(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn justify_offsets_compute_start_and_extra_gap() {
        assert_eq!(justify_offsets(JustifyContent::Start, 40.0, 3), (0.0, 0.0));
        assert_eq!(justify_offsets(JustifyContent::End, 40.0, 3), (40.0, 0.0));
        assert_eq!(justify_offsets(JustifyContent::Center, 40.0, 3), (20.0, 0.0));
        assert_eq!(
            justify_offsets(JustifyContent::SpaceBetween, 40.0, 3),
            (0.0, 20.0)
        );
        assert_eq!(
            justify_offsets(JustifyContent::SpaceBetween, 40.0, 1),
            (0.0, 0.0)
        );
        assert_eq!(
            justify_offsets(JustifyContent::SpaceAround, 60.0, 3),
            (10.0, 20.0)
        );
    }

    #[test]
    fn align_offset_aligns_along_cross_axis() {
        assert_eq!(align_offset(AlignItems::Start, 100.0, 30.0), 0.0);
        assert_eq!(align_offset(AlignItems::Stretch, 100.0, 30.0), 0.0);
        assert_eq!(align_offset(AlignItems::End, 100.0, 30.0), 70.0);
        assert_eq!(align_offset(AlignItems::Center, 100.0, 30.0), 35.0);
    }
}
