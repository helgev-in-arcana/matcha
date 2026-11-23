//! Fixed-size drawing and layout widgets for `matcha-better-tree`.

use matcha_better_tree::{
    metrics::{Bounds, Constraints},
    widget::Color,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::{TextureSource, unit_quad};

pub mod color_rect;
pub mod image;
pub mod padding;

pub use color_rect::ColorRect;
pub use image::{Image, ObjectFit};
pub use padding::Padding;

/// Edge widths in physical pixels.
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
    Bounds {
        x: size[0].clamp(constraints.x[0], constraints.x[1]),
        y: size[1].clamp(constraints.y[0], constraints.y[1]),
        z: 0.0,
    }
}

fn quad(texture: TextureSource, offset: [f32; 2], size: [f32; 2]) -> Color {
    Color {
        mesh: unit_quad(),
        texture,
        transform: Matrix4::new_translation(&Vector3::new(offset[0], offset[1], 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(size[0], size[1], 1.0)),
        opacity: 1.0,
    }
}
