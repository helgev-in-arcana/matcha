//! Visual presentation primitives, brushes, shapes, images, text, clipping, and procedural canvases.
//!
//! Keeping visual data types and rendering helpers decoupled from layout and interaction
//! modules allows widgets to share a pure, composable [`Visual`] vocabulary over
//! `render-interface` without pulling in layout negotiation or input state machines.

mod canvas;
mod color;
mod image;
mod paint;
pub(crate) mod resources;
mod shape;
mod surface;
pub(crate) mod text;
mod visual;

pub use canvas::{Canvas, CanvasVisual};
pub use color::Color;
pub use image::{ContentFit, Image, ImageData, ImageError, ImageVisual};
pub use paint::{Border, Brush, ColorStop, LinearGradient};
pub use shape::{CornerRadius, Shape2D, ShapeStyle};
pub use surface::{Clip, Graphic, ModelExt, Surface};
pub use text::{
    ContentWidths, FontFamily, FontStyle, FontWeight, GenericFamily, LineHeight, Text,
    TextAffinity, TextAlign, TextCursor, TextEngine, TextLayout, TextRect, TextSpan, TextStyle,
    TextVisual, TextWrap,
};
pub use visual::{EmptyVisual, PaintSink, Visual};
