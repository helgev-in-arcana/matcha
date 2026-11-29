//! Fixed-size drawing and layout widgets for `matcha-better-tree`.

use matcha_better_tree::{
    metrics::{Bounds, Constraints},
    widget::Paint,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::{TextureSource, unit_quad};

pub mod color_rect;
pub mod image;
pub mod layout;
pub mod padding;
pub mod sizing;

pub use color_rect::ColorRect;
pub use image::{Image, ObjectFit};
pub use layout::{Column, Container, JustifyContent, Row, Wrap};
pub use matcha_better_tree::{metrics::Measured, widget::AnyView};
pub use padding::Padding;
pub use sizing::{AlignItems, Length, Sizing};

/// Generate fluent CSS box-sizing builder methods forwarding to a widget's [`Sizing`] field.
#[macro_export]
macro_rules! sizing_builders {
    () => {
        $crate::sizing_builders!(sizing);
    };
    ($($field:ident).+) => {
        /// Replace all box sizing hints at once.
        pub fn sizing(mut self, sizing: $crate::Sizing) -> Self {
            self.$($field).+ = sizing;
            self
        }

        pub fn width(mut self, v: $crate::Length) -> Self {
            self.$($field).+.width = v;
            self
        }

        pub fn height(mut self, v: $crate::Length) -> Self {
            self.$($field).+.height = v;
            self
        }

        pub fn min_width(mut self, v: $crate::Length) -> Self {
            self.$($field).+.min_width = v;
            self
        }

        pub fn min_height(mut self, v: $crate::Length) -> Self {
            self.$($field).+.min_height = v;
            self
        }

        pub fn max_width(mut self, v: $crate::Length) -> Self {
            self.$($field).+.max_width = v;
            self
        }

        pub fn max_height(mut self, v: $crate::Length) -> Self {
            self.$($field).+.max_height = v;
            self
        }

        pub fn aspect_ratio(mut self, ratio: f32) -> Self {
            self.$($field).+.aspect_ratio = Some(ratio);
            self
        }

        pub fn grow(mut self, weight: f32) -> Self {
            self.$($field).+.grow = weight;
            self
        }

        pub fn shrink(mut self, weight: f32) -> Self {
            self.$($field).+.shrink = weight;
            self
        }

        pub fn align_self(mut self, align: $crate::AlignItems) -> Self {
            self.$($field).+.align_self = Some(align);
            self
        }

        pub fn order(mut self, order: i32) -> Self {
            self.$($field).+.order = order;
            self
        }
    };
}

/// Edge widths in logical pixels.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Sides {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

impl Sides {
    pub fn all(width: f32) -> Self {
        Self {
            top: width,
            right: width,
            bottom: width,
            left: width,
        }
    }
}

fn fixed_bounds(size: [f32; 2], constraints: Constraints) -> Bounds {
    constraints.clamp(Bounds::xy(size[0], size[1]))
}

pub(crate) fn bounds_max(a: Bounds, b: Bounds) -> Bounds {
    Bounds {
        x: a.x.max(b.x),
        y: a.y.max(b.y),
        z: a.z.max(b.z),
    }
}

fn quad(texture: TextureSource, offset: [f32; 2], size: [f32; 2]) -> Paint {
    Paint {
        mesh: unit_quad(),
        texture,
        transform: Matrix4::new_translation(&Vector3::new(offset[0], offset[1], 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(size[0], size[1], 1.0)),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    }
}
