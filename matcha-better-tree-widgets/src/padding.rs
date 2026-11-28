//! Fixed padding around a single declared child.

use std::marker::PhantomData;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::sizing::Sizing;
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, Draw, InputResult, LayoutResult, MeasureChildren, MouseRay, UpdateResult, View,
    Widget,
};
use matcha_window::event::device_event::DeviceEvent;
use nalgebra::{Matrix4, Vector3};

use crate::{Sides, bounds_max};

/// Insets the child by the given logical pixels. The padding itself is transparent to input.
pub struct Padding<V> {
    child: V,
    sides: Sides,
    sizing: Sizing,
    key: Option<u64>,
}

impl<V: View> Padding<V> {
    pub fn new(child: V, sides: Sides) -> Self {
        Self {
            child,
            sides,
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

impl<V: View> View for Padding<V> {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn children<'a>(&'a self, ctx: &mut DeclContext<'a>) {
        ctx.child(&self.child);
    }

    fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
        PaddingWidget {
            sides: self.sides,
            sizing: self.sizing,
            child_type: PhantomData::<fn() -> V>,
        }
    }
}

struct PaddingWidget<V> {
    sides: Sides,
    sizing: Sizing,
    child_type: PhantomData<fn() -> V>,
}

impl<V> PaddingWidget<V> {
    fn inner_constraints(&self, max_x: f32, max_y: f32, z: [f32; 2]) -> Constraints {
        Constraints {
            x: [0.0, (max_x - (self.sides.left + self.sides.right)).max(0.0)],
            y: [0.0, (max_y - (self.sides.top + self.sides.bottom)).max(0.0)],
            z,
        }
    }
}

impl<V: View> Widget for PaddingWidget<V> {
    type V = Padding<V>;

    fn update(&mut self, view: &Self::V, _: &mut Context) -> UpdateResult {
        if self.sides == view.sides && self.sizing == view.sizing {
            return UpdateResult::empty();
        }
        self.sides = view.sides;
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
        let own = self.sizing.content_constraints(c);
        let inner = self.inner_constraints(own.x[1], own.y[1], own.z);
        // A newly declared child may overlap its predecessor while that child is exiting.
        let mut content_min = Bounds::default();
        let mut content_pref = Bounds::default();
        let mut content_max = Bounds::default();
        children.for_each(|_, mut child| {
            let m = child.measure(inner, ctx);
            content_min = bounds_max(content_min, m.min);
            content_pref = bounds_max(content_pref, m.preferred);
            content_max = bounds_max(content_max, m.max);
        });
        let pad_bounds = |b: Bounds| Bounds {
            x: b.x + self.sides.left + self.sides.right,
            y: b.y + self.sides.top + self.sides.bottom,
            z: b.z,
        };
        let padded = Measured::new(
            pad_bounds(content_min),
            pad_bounds(content_pref),
            pad_bounds(content_max),
        );
        self.sizing.measured(c, padded)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> LayoutResult {
        let inner = self.inner_constraints(bounds.x, bounds.y, [0.0, bounds.z]);
        let affine = Matrix4::new_translation(&Vector3::new(self.sides.left, self.sides.top, 0.0));
        children.for_each(|_, mut child| {
            let bounds = child.measure_size(inner, ctx);
            child.layout(Position { bounds, affine }, ctx);
        });
        LayoutResult::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}
