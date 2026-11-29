//! Flex-style layout containers: [`Container`], [`Row`], and [`Column`].

use std::marker::PhantomData;

use matcha_better_tree::{
    context::{BuildContext, Context},
    metrics::{Bounds, Constraints, Measured, Position},
    tree::reconcile::DeclContext,
    widget::{
        AnyView, Children, Draw, InputEffect, LayoutEffect, MeasureChildren, MouseRay,
        Dirty, View, Widget,
    },
};
use matcha_window::event::device_event::DeviceEvent;
use nalgebra::{Matrix4, Vector3};

use crate::bounds_max;
use crate::sizing::{AlignItems, Sizing};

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

    fn update(&mut self, view: &Self::V, _: &mut Context) -> Dirty {
        if self.sizing == view.sizing {
            return Dirty::empty();
        }
        self.sizing = view.sizing;
        Dirty::LAYOUT
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
        InputEffect::default()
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
        _bounds: Bounds,
        _children: Children<'_>,
        _ctx: &mut Context,
    ) -> LayoutEffect {
        todo!("Container/Stack layout needs child properties on parent")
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
            pub fn children(
                mut self,
                children: impl IntoIterator<Item = Box<dyn AnyView>>,
            ) -> Self {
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
                    ctx.child(child.as_ref());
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

    fn update(&mut self, view: &Self::V, _: &mut Context) -> Dirty {
        let next = view.config();
        if self.config == next {
            return Dirty::empty();
        }
        self.config = next;
        Dirty::LAYOUT
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
        InputEffect::default()
    }

    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> bool {
        false
    }

    fn measure(
        &self,
        _c: Constraints,
        _children: MeasureChildren<'_>,
        _ctx: &mut Context,
    ) -> Measured {
        todo!("Flex measure needs child properties on parent")
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_>,
        _ctx: &mut Context,
    ) -> LayoutEffect {
        todo!("Flex layout needs child properties on parent")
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

fn break_lines(wrap: Wrap, bases: &[f32], gap: f32, available: f32) -> Vec<std::ops::Range<usize>> {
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
        assert_eq!(
            justify_offsets(JustifyContent::Center, 40.0, 3),
            (20.0, 0.0)
        );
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
