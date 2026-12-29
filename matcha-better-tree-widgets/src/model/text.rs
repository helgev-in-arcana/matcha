//! Text styling, Parley shaping/layout, CPU glyph rasterization, and text widgets.
//!
//! Splitting typography descriptors (`style`), Parley shaping and editing layouts (`engine`),
//! cached swash rasterization (`raster`), and visual/widget integration (`widget`) keeps text
//! measurement and hit-testing pure, GPU-independent, and decoupled from layout and interaction
//! modules.

mod cache;
mod engine;
mod raster;
mod style;
mod widget;

pub(crate) use cache::{CachedLayout, LayoutKey};
pub(crate) use raster::build_text_paint;
pub(crate) use style::TextContent;
pub use engine::{
    ContentWidths, GenericFamily, TextAffinity, TextCursor, TextEngine, TextLayout, TextRect,
};
pub use style::{
    FontFamily, FontStyle, FontWeight, LineHeight, TextAlign, TextSpan, TextStyle, TextWrap,
};
pub use widget::{Text, TextVisual};
