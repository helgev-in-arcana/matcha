//! Shared measurement and painting for control labels.
use std::sync::{Arc, Mutex, PoisonError};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Measured};
use matcha_better_tree::widget::{Dirty, Draw, Mask, NextPoll, PollEffect, WidgetState};

use nalgebra::{Matrix4, Vector3};

use crate::metrics::{sanitize_bounds, sanitize_limit, sanitize_measured, sanitize_non_negative};
use crate::model::resources::solid_mask_source;
use crate::model::text::{TextContent, build_text_paint};
use crate::model::{TextAlign, TextEngine, TextLayout, TextStyle, TextWrap};

/// Controls that draw their own labels establish the baseline during layout.
/// Until that first layout there's no geometry to invalidate.
pub(super) fn layout_font_changes(previous: &mut Option<(u64, u64)>, ctx: &Context<'_>) -> Dirty {
    if let Some(version) = previous
        && let Some(engine) = ctx.resource::<TextEngine>()
    {
        let current = engine.version();
        if *version != current {
            *version = current;
            return Dirty::LAYOUT | Dirty::RENDER;
        }
    }
    Dirty::empty()
}

/// A label may mount before the text engine exists. Its first measurement
/// establishes the baseline without scheduling an extra layout.
pub(super) struct LabelFontVersion(Mutex<Option<(u64, u64)>>);

impl LabelFontVersion {
    pub fn new(ctx: &Context<'_>) -> Self {
        let version = ctx.resource::<TextEngine>().map(|engine| engine.version());
        Self(Mutex::new(version))
    }

    pub fn for_measure(&self, ctx: &mut Context<'_>) -> Arc<TextEngine> {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let mut version = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        version.get_or_insert_with(|| engine.version());
        engine
    }

    pub fn changed(&mut self, ctx: &Context<'_>) -> bool {
        let Some(engine) = ctx.resource::<TextEngine>() else {
            return false;
        };
        let current = engine.version();
        let version = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        version.replace(current).is_some_and(|old| old != current)
    }

    pub fn poll(&mut self, state: WidgetState, ctx: &Context<'_>) -> PollEffect {
        if self.changed(ctx) {
            state.effect(Dirty::LAYOUT | Dirty::RENDER, NextPoll::Wait)
        } else {
            state.default_effect()
        }
    }
}

#[must_use]
pub(super) fn measure_wrapped_text(
    engine: &TextEngine,
    text: &str,
    style: &TextStyle,
    max_x: f32,
) -> Measured {
    if text.is_empty() {
        return Measured::exact(Bounds::default());
    }
    measure_wrapped(engine.shape_plain(text, style), max_x)
}

pub(super) fn measure_wrapped(mut shaped: TextLayout, max_x: f32) -> Measured {
    let clean_max_x = sanitize_limit(max_x);
    let hint_w = clean_max_x.is_finite().then_some(clean_max_x);
    shaped.break_lines(hint_w, TextAlign::Start, None);
    let [raw_w, raw_h] = shaped.size();
    let pref_w = sanitize_non_negative(raw_w);
    let pref_h = sanitize_non_negative(raw_h);
    let cw = shaped.content_widths();
    let min_x = sanitize_non_negative(cw.min).min(pref_w);
    let max_w = sanitize_non_negative(cw.max).max(pref_w);
    sanitize_measured(
        Bounds::xy(min_x, pref_h),
        Bounds::xy(pref_w, pref_h),
        Bounds::xy(max_w, pref_h),
    )
}

#[must_use]
pub(super) fn text_style_same_layout(a: &TextStyle, b: &TextStyle) -> bool {
    a.family() == b.family()
        && a.fallback_families() == b.fallback_families()
        && a.size().to_bits() == b.size().to_bits()
        && a.weight() == b.weight()
        && a.style() == b.style()
        && a.height() == b.height()
        && a.spacing().to_bits() == b.spacing().to_bits()
}

pub(super) fn measure_single_line(
    engine: &TextEngine,
    text: &str,
    style: &TextStyle,
    align: TextAlign,
) -> Measured {
    let mut shaped = engine.shape_plain_with_wrap(text, style, TextWrap::NoWrap);
    shaped.break_lines(None, align, None);
    let [w, h] = shaped.size();
    Measured::exact(sanitize_bounds(Bounds::xy(w, h)))
}

/// Shapes, ellipsizes, vertically centers, and clips a single line of text to `rect` (`[x, y, w, h]`).
pub(super) fn paint_clipped_single_line_text(
    text: &str,
    style: &TextStyle,
    align: TextAlign,
    rect: [f32; 4],
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let [x, y, w, h] = rect;
    if text.is_empty() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return;
    }

    let engine = ctx.get_or_init_resource(TextEngine::new);
    let content = TextContent::Plain(text.to_owned());
    let layout = if let Some(ellipsized) = engine.shape_ellipsized(
        &content,
        style,
        w,
        TextWrap::NoWrap,
        align,
        Some(1),
        Some(h),
    ) {
        ellipsized
    } else {
        let mut layout = engine.shape_content(&content, style, TextWrap::NoWrap);
        layout.break_lines(Some(w), align, Some(1));
        layout
    };

    let Some(mut paint) = build_text_paint(&layout, 1.0, ctx) else {
        return;
    };
    let text_h = layout.size()[1];
    let offset_y = y + ((h - text_h) * 0.5).max(0.0);
    let translation = Matrix4::new_translation(&Vector3::new(x, offset_y, 0.0));
    paint.transform = translation * paint.transform;
    paint.mask = Some(Mask {
        mesh: render_interface::unit_quad(),
        mask: solid_mask_source(),
        transform: Matrix4::new_translation(&Vector3::new(x, y, 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0)),
    });
    out.color.push(paint);
}
