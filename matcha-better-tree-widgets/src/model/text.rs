//! Text styling, Parley shaping/layout, CPU glyph rasterization, and text widgets.
//!
//! Splitting typography descriptors (`style`), Parley shaping and editing layouts (`engine`),
//! cached swash rasterization (`raster`), and visual/widget integration (`widget`) keeps text
//! measurement and hit-testing pure, GPU-independent, and decoupled from layout and interaction
//! modules.

use matcha_better_tree::metrics::{Bounds, Measured};

use crate::metrics::{sanitize_bounds, sanitize_limit, sanitize_measured, sanitize_non_negative};

mod cache;
mod engine;
mod raster;
mod style;
mod widget;

pub(crate) use cache::{CachedLayout, FontVersions, LayoutKey};
pub(crate) use raster::build_text_paint;
pub(crate) use style::TextContent;
pub use engine::{
    ContentWidths, GenericFamily, TextAffinity, TextCursor, TextEngine, TextLayout, TextRect,
};
pub use style::{
    FontFamily, FontStyle, FontWeight, LineHeight, TextAlign, TextSpan, TextStyle, TextWrap,
};
pub use widget::{Text, TextVisual};

/// Translate shaped text into the sizing contract used by text leaves and control labels.
impl TextLayout {
    pub(crate) fn measure_unwrapped(
        &mut self,
        align: TextAlign,
        max_lines: Option<usize>,
    ) -> Measured {
        self.break_lines(None, align, max_lines);
        let [w, h] = self.size();
        Measured::exact(sanitize_bounds(Bounds::xy(w, h)))
    }

    pub(crate) fn measure_wrapped(
        &mut self,
        max_x: f32,
        align: TextAlign,
        max_lines: Option<usize>,
    ) -> Measured {
        let limit = sanitize_limit(max_x);
        self.break_lines(limit.is_finite().then_some(limit), align, max_lines);
        let [w, h] = self.size().map(sanitize_non_negative);
        let widths = self.content_widths();
        let min = sanitize_non_negative(widths.min).min(w);
        let max = sanitize_non_negative(widths.max).max(w);
        sanitize_measured(Bounds::xy(min, h), Bounds::xy(w, h), Bounds::xy(max, h))
    }
}
