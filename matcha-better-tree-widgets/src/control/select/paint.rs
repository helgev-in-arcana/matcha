//! Shared typography, shape, masked painting, and vector glyph helpers for [`Select`](super::Select).

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::{Draw, Mask, Paint};

use crate::metrics::sanitize_non_negative;
use crate::model::{
    Color, FontFamily, LineHeight, ShapeStyle, TextAlign, TextEngine, TextStyle, TextVisual,
    TextWrap, Visual,
};

use super::super::icon::build_mitered_polyline_paint;
use super::super::style::paint_visual_at;

#[must_use]
pub fn select_text_style(font_size: f32, color: Color) -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(sanitize_non_negative(font_size))
        .color(color)
        .line_height(LineHeight::font_size_relative(1.35))
}

#[must_use]
pub fn measure_single_line_text(engine: &TextEngine, text: &str, style: &TextStyle) -> [f32; 2] {
    let mut layout = engine.shape_plain(text, style);
    layout.break_lines(None, TextAlign::Start, None);
    layout.size()
}

#[must_use]
pub fn rounded_box_shape(
    radius: f32,
    fill: Color,
    border_width: f32,
    border_color: Color,
) -> ShapeStyle {
    let mut shape = ShapeStyle::rounded(radius);
    if !fill.is_transparent() {
        shape = shape.fill(fill);
    }
    if border_width > 0.0 && !border_color.is_transparent() {
        shape = shape.stroke(border_width, border_color);
    }
    shape
}

pub fn paint_visual_at_masked(
    visual: &impl Visual,
    size: Bounds,
    offset: [f32; 2],
    mask: Option<&Mask>,
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let start = out.color.len();
    paint_visual_at(visual, size, offset, ctx, out);
    if let Some(mask) = mask {
        for paint in &mut out.color[start..] {
            paint.mask = Some(mask.clone());
        }
    }
}

/// Paints a vertically centered, single-line ellipsized label inside a horizontal slot.
#[allow(clippy::too_many_arguments)]
pub fn paint_single_line_label(
    label: &str,
    font_size: f32,
    color: Color,
    origin: [f32; 2],
    avail_w: f32,
    slot_h: f32,
    mask: Option<&Mask>,
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    if label.is_empty() || avail_w <= 0.0 || slot_h <= 0.0 || color.is_transparent() {
        return;
    }
    let text_style = select_text_style(font_size, color);
    let text_h = {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        measure_single_line_text(&engine, label, &text_style)[1]
    }
    .min(slot_h);
    let text_y = origin[1] + ((slot_h - text_h) * 0.5).max(0.0);
    let visual = TextVisual::new(label)
        .style(text_style)
        .wrap(TextWrap::NoWrap)
        .max_lines(1)
        .ellipsis(true);
    paint_visual_at_masked(
        &visual,
        Bounds::xy(avail_w, text_h.max(1.0)),
        [origin[0], text_y],
        mask,
        ctx,
        out,
    );
}

/// Tessellates a crisp, non-overlapping 2-segment mitered V-chevron pointing down when
/// closed (`open == false`) or flipped upward when open (`open == true`).
pub fn build_trigger_chevron_paint(
    box_size: f32,
    origin: [f32; 2],
    open: bool,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !box_size.is_finite() || box_size <= 0.0 {
        return None;
    }
    let (p0, p1, p2) = if open {
        (
            [origin[0] + box_size * 0.20, origin[1] + box_size * 0.65],
            [origin[0] + box_size * 0.50, origin[1] + box_size * 0.35],
            [origin[0] + box_size * 0.80, origin[1] + box_size * 0.65],
        )
    } else {
        (
            [origin[0] + box_size * 0.20, origin[1] + box_size * 0.35],
            [origin[0] + box_size * 0.50, origin[1] + box_size * 0.65],
            [origin[0] + box_size * 0.80, origin[1] + box_size * 0.35],
        )
    };
    let half_w = (box_size * 0.075).clamp(0.75, 1.5);
    build_mitered_polyline_paint([p0, p1, p2], half_w, origin, box_size, color, ctx)
}

/// Tessellates a crisp, non-overlapping 2-segment mitered checkmark glyph inside a
/// `box_size x box_size` square offset by `origin`.
pub fn build_checkmark_paint(
    box_size: f32,
    origin: [f32; 2],
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !box_size.is_finite() || box_size <= 0.0 {
        return None;
    }
    let p0 = [origin[0] + box_size * 0.18, origin[1] + box_size * 0.52];
    let p1 = [origin[0] + box_size * 0.40, origin[1] + box_size * 0.74];
    let p2 = [origin[0] + box_size * 0.82, origin[1] + box_size * 0.28];
    let half_w = (box_size * 0.075).clamp(0.8, 2.0);
    build_mitered_polyline_paint([p0, p1, p2], half_w, origin, box_size, color, ctx)
}
