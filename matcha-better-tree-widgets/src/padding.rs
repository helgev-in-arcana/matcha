//! Fixed padding around a single declared child.

use std::marker::PhantomData;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Point, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{Children, Draw, InputResult, UpdateResult, View, Widget};
use matcha_window::event::device_event::DeviceEvent;
use nalgebra::{Matrix4, Vector3};

use crate::Sides;

/// Insets the child by the given physical pixels. The padding itself is transparent to input.
pub struct Padding<V> {
    child: V,
    sides: Sides,
    key: Option<u64>,
}

impl<V: View> Padding<V> {
    pub fn new(child: V, sides: Sides) -> Self {
        Self {
            child,
            sides,
            key: None,
        }
    }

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

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        ctx.child(&self.child);
        PaddingWidget {
            sides: self.sides,
            child_type: PhantomData::<fn() -> V>,
        }
    }
}

struct PaddingWidget<V> {
    sides: Sides,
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

    fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
        ctx.child(&view.child);
        if self.sides == view.sides {
            return UpdateResult::empty();
        }
        self.sides = view.sides;
        UpdateResult::LAYOUT
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn is_inside(&self, _: Bounds, _: Point, _: &mut Context) -> bool {
        false
    }

    fn measure(&self, c: Constraints, mut children: Children<'_>, ctx: &mut Context) -> Bounds {
        let inner = self.inner_constraints(c.x[1], c.y[1], c.z);
        // A newly declared child may overlap its predecessor while that child is exiting.
        let mut content = Bounds::default();
        children.for_each(|_, mut child| {
            let size = child.measure(inner, ctx);
            content.x = content.x.max(size.x);
            content.y = content.y.max(size.y);
            content.z = content.z.max(size.z);
        });
        Bounds {
            x: (content.x + self.sides.left + self.sides.right).clamp(c.x[0], c.x[1]),
            y: (content.y + self.sides.top + self.sides.bottom).clamp(c.y[0], c.y[1]),
            z: content.z.clamp(c.z[0], c.z[1]),
        }
    }

    fn layout(&self, bounds: Bounds, mut children: Children<'_>, ctx: &mut Context) {
        let inner = self.inner_constraints(bounds.x, bounds.y, [0.0, bounds.z]);
        let affine = Matrix4::new_translation(&Vector3::new(self.sides.left, self.sides.top, 0.0));
        children.for_each(|_, mut child| {
            let bounds = child.measure(inner, ctx);
            child.layout(Position { bounds, affine }, ctx);
        });
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}
